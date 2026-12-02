"""规划与执行：
    BaselinePlanner  —— 普通机械臂：过渡点人工示教（不会碰）；料框内按视觉 6D 位姿直接接近吸附点，不检查干涉
    TrajOptPlanner   —— 轨迹优化：吸附点和普通机械臂相同，只优化进出料框的轨迹（转角/逆解分支/接近锥角/短直线 + RRT）
    SmartPlanner     —— 智能机械臂：料况分析 + 吸附面/位置/转角候选筛选 + 避障规划 + 分段直线接近/提升
"""
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from . import config as C
from .grasp import (Grasp, is_covered, vision_grasps, expand_candidates, evaluate, attach_for, GRASP_MARGIN, cartesian_path,
                    magnet_contact)
from .kinematics import IKSolver
from .collision import CollisionChecker

R_DOWN = np.diag([1.0, -1.0, -1.0])


class PlanCancelled(Exception):
    """规划过程中被外部（界面按钮）中断。"""


def _poll(cancel):
    if cancel is not None and cancel():
        raise PlanCancelled()


@dataclass
class Segment:
    name: str
    qs: np.ndarray                   # (N, 6) 关节路径点
    attached: object = None          # 附着的工件（抓取后）
    ignore_part: int = None
    in_bin: bool = False             # 料框内的精细动作（接近/抓取/提升），统计安全距离时不计
    release: bool = False            # 段结束时电磁铁断电（工件落进周转箱）


@dataclass
class PickResult:
    method: str
    part: int = -1
    success: bool = False
    reason: str = ""
    segments: list = field(default_factory=list)
    candidates: list = field(default_factory=list)
    vision: list = field(default_factory=list)
    plan_time: float = 0.0
    grip_ok: bool = True             # 电磁铁是否真的吸住了工件（用工件真实位姿判断）
    grip_info: str = ""
    note: str = ""                   # 补充说明（轨迹优化方案：选中的转角/偏斜/逆解构型）
    # 执行评估
    collisions: list = field(default_factory=list)   # [(pos, 运动侧名称, 障碍物名称, 段名)]
    min_clearance: float = C.QUERY_MARGIN
    path_len: float = 0.0
    motion_time: float = 0.0
    tcp_path: np.ndarray = None


# ---------------------------------------------------------------------------
# 采样规划：RRT-Connect + 捷径平滑
# ---------------------------------------------------------------------------
def rrt_connect(cc, qa, qb, attached=None, rng=None, step=0.25, max_iter=3000, timeout=10.0, res=0.015,
                margin=C.SAFETY_MARGIN, cancel=None):
    rng = rng or np.random.default_rng(0)
    lo, hi = C.PLAN_LIMITS[:, 0], C.PLAN_LIMITS[:, 1]
    free_edge = lambda a, b: cc.segment_free(a, b, attached, margin=margin, res=res)
    if free_edge(qa, qb):
        return [qa, qb]
    trees = [([qa], [-1]), ([qb], [-1])]
    t0 = time.time()

    def extend(tree, q):
        nodes, parents = tree
        arr = np.asarray(nodes)
        i = int(np.argmin(np.linalg.norm(arr - q, axis=1)))
        d = q - nodes[i]
        n = np.linalg.norm(d)
        new = q if n <= step else nodes[i] + d * (step / n)
        if not free_edge(nodes[i], new):
            return None, False
        nodes.append(new)
        parents.append(i)
        return len(nodes) - 1, n <= step

    def path_to(tree, i):
        nodes, parents = tree
        out = []
        while i != -1:
            out.append(nodes[i])
            i = parents[i]
        return out

    for it in range(max_iter):
        _poll(cancel)
        if time.time() - t0 > timeout:
            break
        q_rand = trees[1][0][0] if rng.random() < 0.1 else rng.uniform(lo, hi)
        ia, _ = extend(trees[0], q_rand)
        if ia is not None:
            q_new = trees[0][0][ia]
            while True:                     # connect：另一棵树朝新节点一直延伸
                ib, reached = extend(trees[1], q_new)
                if ib is None:
                    break
                if reached:
                    pa, pb = path_to(trees[0], ia), path_to(trees[1], ib)
                    path = pa[::-1] + pb
                    if trees[0][0][0] is not qa:
                        path = path[::-1]
                    return path
        trees.reverse()
    return None


def shortcut(cc, path, attached=None, iters=120, rng=None, res=0.015, margin=C.SAFETY_MARGIN, cancel=None):
    rng = rng or np.random.default_rng(1)
    path = list(path)
    for _ in range(iters):
        _poll(cancel)
        if len(path) <= 2:
            break
        i, j = sorted(rng.choice(len(path), 2, replace=False))
        if j - i < 2:
            continue
        if cc.segment_free(path[i], path[j], attached, margin=margin, res=res):
            path = path[:i + 1] + path[j:]
    return path


# ---------------------------------------------------------------------------
# 轨迹：加密 + 时间参数化 + 执行评估
# ---------------------------------------------------------------------------
def densify(qs, res=0.008):
    out = [np.asarray(qs[0], float)]
    for a, b in zip(qs[:-1], qs[1:]):
        n = max(1, int(np.ceil(np.abs(b - a).max() / res)))
        for t in np.linspace(0, 1, n + 1)[1:]:
            out.append(a + t * (b - a))
    return np.array(out)


def time_parameterize(qs, dt=0.02):
    """按关节限速计算段时长，并用五次多项式 S 曲线做起停平滑；返回按 dt 采样的关节序列。"""
    qs = np.asarray(qs)
    if len(qs) < 2:
        return qs
    vmax = C.JOINT_VEL_LIMITS * C.VEL_SCALE
    seg_t = np.max(np.abs(np.diff(qs, axis=0)) / vmax, axis=1)
    cum = np.concatenate([[0], np.cumsum(seg_t)])
    T = max(cum[-1] * 1.875, 0.3)                 # 五次曲线峰值速度为平均的 1.875 倍
    ts = np.arange(0, T + dt, dt) / T
    ts = np.clip(ts, 0, 1)
    s = 10 * ts ** 3 - 15 * ts ** 4 + 6 * ts ** 5
    u = s * cum[-1]
    return np.column_stack([np.interp(u, cum, qs[:, j]) for j in range(6)])


def evaluate_execution(scene, cc, res):
    """沿加密轨迹逐点检测：真实穿透（dist<0）记为碰撞事件；同时统计最小安全距离、TCP 路径长度。"""
    tcp, events, min_clear, t_total = [], [], C.QUERY_MARGIN, 0.0
    in_collision = False
    for seg in res.segments:
        dense = densify(seg.qs, 0.006)
        t_total += len(time_parameterize(seg.qs)) * 0.02
        for q in dense:
            cs = cc.contacts(q, seg.attached, seg.ignore_part)
            tcp.append(scene.data.site_xpos[scene.tcp_site].copy())
            pen = [c for c in cs if c[0] < 0]
            if not seg.in_bin and cs:
                min_clear = min(min_clear, min(c[0] for c in cs))
            if pen and not in_collision:
                c = min(pen, key=lambda c: c[0])
                events.append((c[3], scene.geom_label(c[1]), scene.geom_label(c[2]), seg.name))
            in_collision = bool(pen)
        if seg.release and seg.attached is not None:
            scene.place_in_tote(seg.attached.part)
    res.collisions = events
    res.min_clearance = min_clear
    res.tcp_path = np.array(tcp)
    res.path_len = float(np.sum(np.linalg.norm(np.diff(res.tcp_path, axis=0), axis=1)))
    res.motion_time = t_total
    return res


def check_grip(scene, res, g):
    """按工件真实位姿判断电磁铁能否吸住，结果写入 res。"""
    ok, face, cov, ang = magnet_contact(scene, g.part, g.pos, g.R)
    res.grip_ok = ok
    res.grip_info = f"{face or '无贴合平面'} 覆盖率 {cov:.0%} 夹角 {ang:.1f}°"
    return ok


def drop_attachment(segs):
    """没吸住：后续动作照常执行，但工件留在原地。"""
    for s in segs:
        s.attached, s.release = None, False
    return segs


# ---------------------------------------------------------------------------
def _rz(yaw):
    return np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])


class _Base:
    def __init__(self, scene, seed=0):
        self.s = scene
        self.ik = IKSolver(scene)
        self.cc = CollisionChecker(scene)
        self.rng = np.random.default_rng(seed)
        self.vrng = np.random.default_rng(seed + 7919)   # 视觉噪声单独一个随机源：同一堆料各方案拿到相同的视觉吸附点
        # 人工示教的固定点位：料框上方、成品料箱上方（现场调试时人工确认过不会碰）
        self.q_bin = self.ik.solve(np.array([*C.BIN_CENTER, C.SAFE_Z_BIN]), R_DOWN, C.HOME_Q)
        self.q_tab = self.ik.solve(np.array([*C.PLACE_TABLE_CENTER, C.SAFE_Z_TABLE]), R_DOWN, C.HOME_Q)
        scene.set_q(C.HOME_Q)
        self.cancel = None          # 界面可设置：返回 True 时规划立即中断（抛出 PlanCancelled）

    def check_cancel(self):
        _poll(self.cancel)

    def place_poses(self, att):
        """放料位姿候选：工具竖直向下，对准周转箱的下一个空格位，绕竖直轴转到工件长边沿 y，
        工件最低点离箱底 5 mm。返回两种转向（相差 180°）。"""
        xy, z_floor = self.s.tote_slot()
        if att is None:
            return [(np.array([*xy, z_floor + 0.08]), R_DOWN)]
        R_rel, p_rel = att.T
        a = R_DOWN @ R_rel[:, 0]
        yaw0 = np.pi / 2 - np.arctan2(a[1], a[0])
        out = []
        for yaw in (yaw0, yaw0 + np.pi):
            R = _rz(yaw) @ R_DOWN
            lo, hi = C.PART_BOUNDS
            corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            pc = (R @ (p_rel[:, None] + R_rel @ corners.T)).T      # 工件角点相对 TCP（世界方向）
            center = R @ (p_rel + R_rel @ ((lo + hi) / 2))          # 工件中心相对 TCP
            pos = np.array([*(xy - center[:2]), z_floor + 0.005 - pc[:, 2].min()])
            out.append((pos, R))
        return out

    def place_path(self, att, q_ref, attached_check=False):
        """放料：箱口上方 -> 直线下降到放料位姿。返回 (下降段关节路径, 放料位姿)；不可达返回 None。"""
        for p_place, R_place in self.place_poses(att):
            q_place = self.ik.solve(p_place, R_place, q_ref, n_random=3)
            if q_place is None:
                continue
            up = cartesian_path(self.ik, q_place, p_place, p_place + np.array([0, 0, C.PLACE_APPROACH_DIST]), R_place)
            if up is None:
                continue
            down = up[::-1]
            if attached_check and not all(self.cc.is_free(q, attached=att, margin=GRASP_MARGIN) for q in down):
                continue
            return down
        return None


class BaselinePlanner(_Base):
    """普通机械臂（现场常见做法）：
    原点、料框上方、成品料箱上方都是人工示教的点位，这些路径不会碰；
    只有料框里这一段按视觉给出的 6D 位姿执行——从料框上方直接移动到预吸附点（沿吸附方向后退 15 cm），
    直线接近吸附点，吸附后沿原方向退回。不检查吸盘/机械臂/工件会不会碰到框壁或其他工件，
    工件越歪，吸附方向越斜，越容易撞框。"""
    name = "普通机械臂"

    def plan_pick(self, q_now):
        t0 = time.time()
        s = self.s
        vis = vision_grasps(s, self.vrng)
        res = PickResult(method="baseline", vision=vis)
        if not vis:
            res.reason = "料框已空"
            return res
        g = vis[0]
        res.part = g.part
        approach = g.R[:, 2]
        p_pre = g.pos - approach * C.PRE_GRASP_DIST
        q_g = self.ik.solve(g.pos, g.R, self.q_bin, n_random=3)
        appr = cartesian_path(self.ik, q_g, g.pos, p_pre, g.R) if q_g is not None else None
        if appr is None:
            res.reason = "不可达"
            res.plan_time = time.time() - t0
            return res
        appr = appr[::-1]                     # 预吸附点 -> 吸附点
        att = attach_for(s, g.part, q_g) if check_grip(s, res, g) else None
        p0, R0 = s.part_pose(g.part)
        down = self.place_path(att, self.q_tab)
        s.set_part_pose(g.part, p0, R0)
        if down is None:
            res.reason = "放料点不可达"
            res.plan_time = time.time() - t0
            return res
        back = appr[::-1]
        res.segments = [
            Segment("示教路径到料框上方", np.array([q_now, self.q_bin])),
            Segment("按视觉位姿移动到预吸附点", np.array([self.q_bin, appr[0]]), in_bin=True),
            Segment("直线接近吸附点", np.array(appr), ignore_part=g.part, in_bin=True),
            Segment("吸附后沿原方向退回", np.array(back), attached=att, in_bin=True),
            Segment("回到料框上方示教点", np.array([back[-1], self.q_bin]), attached=att, in_bin=True),
            Segment("示教路径到料箱上方", np.array([self.q_bin, C.HOME_Q, self.q_tab, down[0]]), attached=att),
            Segment("直线下降放料", np.array(down), attached=att, in_bin=True, release=att is not None),
            Segment("抬起", np.array(down[::-1])),
            Segment("示教路径返回原点", np.array([down[0], self.q_tab, C.HOME_Q])),
        ]
        if att is None:
            drop_attachment(res.segments)
        res.plan_time = time.time() - t0
        res.success = True
        return res


class SmartPlanner(_Base):
    """智能机械臂：料况分析 -> 候选扩展与筛选 -> 打分 -> 避障规划。"""
    name = "智能机械臂"

    def __init__(self, scene, seed=0, evaluate_all=False, max_feasible=3):
        super().__init__(scene, seed)
        self.evaluate_all = evaluate_all
        self.max_feasible = max_feasible
        # 示教点也作为规划的过渡点：料框上方 -> 原点（立柱内侧）-> 料箱上方
        self.vias = [q for q in (self.q_bin, C.HOME_Q.copy(), self.q_tab) if q is not None]

    def plan_joint(self, qa, qb, attached=None, margin=C.SAFETY_MARGIN, timeout=10.0):
        """关节空间避障规划：先试直连，再试经过固定过渡点，最后用 RRT-Connect 搜索；结果做捷径平滑。"""
        cc = self.cc
        from itertools import combinations
        options = []
        n = len(self.vias)
        for k in range(0, n + 1):
            for idx in combinations(range(n), k):
                for order in (idx, idx[::-1]) if k > 1 else (idx,):
                    options.append([qa] + [self.vias[i] for i in order] + [qb])
        plen = lambda p: sum(np.linalg.norm(b - a) for a, b in zip(p[:-1], p[1:]))
        options.sort(key=plen)
        for path in options:
            self.check_cancel()
            if all(cc.segment_free(a, b, attached, margin=margin, res=0.015) for a, b in zip(path[:-1], path[1:])):
                return path
        path = rrt_connect(cc, qa, qb, attached=attached, rng=self.rng, margin=margin, timeout=timeout,
                           cancel=self.cancel)
        if path is None:
            return None
        return shortcut(cc, path, attached=attached, iters=200, rng=self.rng, margin=margin, cancel=self.cancel)

    def plan_pick(self, q_now):
        t0 = time.time()
        s, cc = self.s, self.cc
        vis = vision_grasps(s, self.vrng)
        res = PickResult(method="smart", vision=vis)
        if not vis:
            res.reason = "料框已空"
            return res
        covered = {}
        feasible = []

        def try_motion():
            """按得分从高到低给可行候选做完整运动规划，成功返回 True；规划不通的候选标记淘汰。"""
            feasible.sort(key=lambda c: -c.score)
            while feasible:
                g = feasible.pop(0)
                segs = self._plan_motion(q_now, g)
                if segs is not None:
                    res.part, res.segments, res.success = g.part, segs, True
                    g.reason = "选中"
                    if not check_grip(s, res, g):
                        drop_attachment(segs)
                    return True
                g.status, g.reason = "rejected", "无避障路径"
            return False

        for g in vis:                               # 视觉顺序：高的先评估
            for c in expand_candidates(g):
                self.check_cancel()
                evaluate(s, self.ik, cc, c, C.HOME_Q, covered)
                res.candidates.append(c)
                if c.status == "ok":
                    feasible.append(c)
            # 攒够几个可行候选就先试规划；都不通再继续看下一个工件
            if not self.evaluate_all and len(feasible) >= self.max_feasible and try_motion():
                break
        if not res.success:
            try_motion()
        if not res.success:
            res.reason = "无可行抓取（需拨料或人工处理）"
        s.set_q(q_now)
        res.plan_time = time.time() - t0
        return res

    def _plan_motion(self, q_now, g):
        s, cc, ik = self.s, self.cc, self.ik
        q_pre = g.approach_path[0]
        p1 = self.plan_joint(q_now, q_pre)
        if p1 is None:
            return None

        att = attach_for(s, g.part, g.q_grasp)
        p0, R0 = s.part_pose(g.part)
        q_lift = g.lift_path[-1]
        down = self.place_path(att, q_lift, attached_check=True)
        p2 = self.plan_joint(q_lift, down[0], attached=att) if down is not None else None
        s.set_part_pose(g.part, p0, R0)
        if p2 is None:
            return None

        # 放料后返回原点（放料点上方先抬起）
        up = down[::-1]
        p3 = self.plan_joint(up[-1], C.HOME_Q, timeout=C.TRAJ_RRT_TIMEOUT)
        if p3 is None:
            return None
        return [
            Segment("避障移动到预吸附点", np.array(p1)),
            Segment("直线接近吸附点", np.array(g.approach_path), ignore_part=g.part, in_bin=True),
            Segment("吸附后竖直提升", np.array(g.lift_path), attached=att, in_bin=True),
            Segment("避障转运到料箱上方", np.array(p2), attached=att),
            Segment("直线下降放料", np.array(down), attached=att, in_bin=True, release=True),
            Segment("抬起", np.array(up)),
            Segment("避障返回原点", np.array(p3)),
        ]


class TrajOptPlanner(SmartPlanner):
    """轨迹优化：吸附点固定为视觉给的那个（和普通机械臂完全相同），不换吸附点，
    只优化机械臂怎么进去、怎么出来：
      1. 利用多余自由度：电磁铁绕法向转角 × 逆解分支（肘部/手腕构型），挑手腕和小臂离框壁远的；
      2. 接近方向允许在法向周围 5° 锥角内偏斜（电磁铁浮动补偿范围内）；
      3. 只有最后 3 cm 沿法向直线贴上去，前面从料框上方用 RRT-Connect 避障规划进去；
      4. 吸住后沿法向退 2 cm，再规划退出料框、转运到料箱。
    先规划后运动：某个工件的视觉吸附点没有无碰撞轨迹时跳过它，按视觉顺序试下一个工件；
    所有视觉吸附点都不通时，再按顺序试各工件的其他吸附面（allow_regrasp=True 时）。"""
    name = "轨迹优化"

    def __init__(self, scene, seed=0, allow_regrasp=True):
        super().__init__(scene, seed)
        self.allow_regrasp = allow_regrasp   # 视觉吸附点全都不通时，是否改用工件的其他吸附面（第 2 级）
        self.progress = None                 # 界面可设置：progress(文字)，规划时实时显示正在检查哪个工件

    def _tool_poses(self, g):
        """以视觉吸附点为中心，生成 (偏斜角, 转角) 组合的工具姿态，偏斜为 0 的排在前面。"""
        a = g.R[:, 2]
        ref = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
        e1 = np.cross(a, ref); e1 /= np.linalg.norm(e1)
        e2 = np.cross(a, e1)
        tilts = [None] + [np.cos(t) * e1 + np.sin(t) * e2
                          for t in np.linspace(0, 2 * np.pi, C.TRAJ_CONE_DIRS, endpoint=False)]
        out = []
        for axis in tilts:
            Rt = np.eye(3) if axis is None else Rotation.from_rotvec(np.radians(C.TRAJ_CONE_DEG) * axis).as_matrix()
            for yaw in np.arange(0, 360, C.TRAJ_YAW_STEP_DEG):
                R = Rt @ g.R @ Rotation.from_euler("z", yaw, degrees=True).as_matrix()
                out.append((0.0 if axis is None else C.TRAJ_CONE_DEG, float(yaw), R))
        return out

    def _report(self, text):
        if self.progress is not None:
            self.progress(text)

    def _alt_grasps(self, g):
        """工件上除视觉吸附点以外的其他吸附点（其他朝上的平面、面上其他位置），
        去掉吸附面太小的；转角由 _plan_grasp 自己枚举，所以每个 (面, 位置) 只保留一个。"""
        out, seen = [], set()
        for c in expand_candidates(g):
            key = (c.face, c.spot)
            if key in seen or c.cover < C.MAGNET_MIN_COVER:
                continue
            if c.face == g.face and np.allclose(c.spot, (0.0, 0.0)):
                continue                               # 这就是视觉吸附点，第 1 级已经试过
            seen.add(key)
            out.append(c)
        out.sort(key=lambda c: c.tilt_deg)            # 越平的面越好吸
        return out

    def plan_pick(self, q_now):
        """先规划、后运动。机械臂在找到一条从头到尾都不碰撞的完整方案之前不会动。
          第 1 级：按视觉输出的顺序逐个工件，只用视觉给的那个吸附点（不换点）；不通就试下一个工件。
          第 2 级：所有工件的视觉吸附点都不通时，按同样顺序试每个工件的其他吸附面/位置（换吸附点）。
          第 3 级：全都不通才报告“需要拨料”。"""
        t0 = time.time()
        s = self.s
        vis = vision_grasps(s, self.vrng)
        res = PickResult(method="trajopt", vision=vis)
        if not vis:
            res.reason = "料框已空"
            return res
        n = len(vis)
        skipped = []
        end1 = time.time() + C.TRAJ_L1_BUDGET
        for i, g in enumerate(vis):                                    # 第 1 级：视觉吸附点
            if time.time() > end1:
                skipped.append(f"其余 {n - i} 个工件未评估（第 1 级规划时间用完）")
                break
            self._report(f"视觉吸附点：part{g.part}（第 {i + 1}/{n} 个工件）")
            why = self._plan_grasp(q_now, g, res, end1)
            if res.success:
                break
            skipped.append(f"part{g.part} {why}")
        level2 = 0
        if not res.success and self.allow_regrasp:                     # 第 2 级：换吸附面
            end2 = time.time() + C.TRAJ_L2_BUDGET
            alts = []
            for g in vis:
                if not is_covered(s, g.part):                          # 被压住的工件换吸附点也吸不起来
                    alts += self._alt_grasps(g)
            alts.sort(key=lambda c: (round(c.tilt_deg / 15), -c.pos[2]))   # 越平、越高的吸附面越先试
            for j, c in enumerate(alts):
                if time.time() > end2:
                    break
                self._report(f"换吸附点：part{c.part} {c.face}（第 {j + 1}/{len(alts)} 个候选）")
                self._plan_grasp(q_now, c, res, end2)
                level2 += 1
                if res.success:
                    break
        notes = []
        if skipped:
            notes.append("视觉吸附点不通，跳过：" + "；".join(skipped))
        if res.success and level2:
            notes.append(f"所有视觉吸附点都不通，改吸 part{res.part} 的其他吸附面（试了 {level2} 个吸附点）")
        if res.note:
            notes.append(res.note)
        res.note = "\n      ".join(notes)
        if not res.success:
            res.part = -1
            res.reason = (f"料框里 {n} 个工件，视觉吸附点和其他吸附面都没有无碰撞轨迹（需要拨料或人工处理）"
                          if self.allow_regrasp else
                          f"料框里 {n} 个工件的视觉吸附点都没有无碰撞轨迹（需换吸附点或拨料）")
        s.set_q(q_now)
        res.plan_time = time.time() - t0
        return res

    def _plan_grasp(self, q_now, g, res, deadline):
        """固定吸附点 g：枚举吸附位姿并规划。成功时写入 res 并返回 ""，失败返回原因说明。"""
        s, cc, ik = self.s, self.cc, self.ik
        q_ref = self.q_bin if self.q_bin is not None else C.HOME_Q
        deadline = min(deadline, time.time() + C.TRAJ_PART_BUDGET)

        # 1) 枚举吸附位姿（转角 × 偏斜 × 逆解分支），检查吸附位姿本身和最后 3 cm 直线接近
        poses = []
        why = {}
        best_zero = -np.inf          # 不偏斜时，各吸附位姿里“最浅的穿透”（正数 = 没穿透）
        for tilt, yaw, R in self._tool_poses(g):
            self.check_cancel()
            if time.time() > deadline:
                why["规划超时"] = 1
                break
            if tilt > 0 and len(poses) >= 2 * C.TRAJ_MAX_TRIES:
                break                                  # 不偏斜就已经有足够多的可行位姿，不再试偏斜方向
            if tilt > 0 and not poses and best_zero < -C.TRAJ_HOPELESS_PEN:
                break                                  # 所有转角都深深插进框壁/邻件，偏 5° 也救不回来
            cand = Grasp(part=g.part, pos=g.pos.copy(), R=R, face=g.face, yaw_deg=yaw, tilt_deg=tilt)
            res.candidates.append(cand)
            cand.status, cand.reason = "rejected", "不可达"
            for k_ik, q_g in enumerate(ik.solve_all(g.pos, R, q_ref, n_random=4)):
                cs = cc.contacts(q_g, ignore_part=g.part)
                d_min = min([c[0] for c in cs], default=C.QUERY_MARGIN)
                if tilt == 0:
                    best_zero = max(best_zero, d_min)
                if d_min < GRASP_MARGIN:
                    cand.reason = "吸附位姿本身碰撞"
                    continue
                back = cartesian_path(ik, q_g, g.pos, g.pos - R[:, 2] * C.TRAJ_APPROACH_SHORT, R, n=5)
                if back is None or not all(cc.is_free(q, ignore_part=g.part, margin=GRASP_MARGIN) for q in back):
                    cand.reason = "短接近段碰撞"
                    continue
                clear = min([c[0] for c in cs], default=C.QUERY_MARGIN)
                cost = -4.0 * min(clear, 0.03) + 0.02 * tilt + 0.05 * np.linalg.norm(q_g - q_ref)
                poses.append((cost, cand, q_g, back[::-1], k_ik))
                cand.status, cand.reason = "ok", "可行"
            why[cand.reason] = why.get(cand.reason, 0) + 1
        s.set_q(q_now)
        poses.sort(key=lambda x: x[0])

        # 2) 对最好的几个吸附位姿做完整规划：进入料框 -> 短直线接近 -> 吸附 -> 退 2 cm -> 规划退出并转运
        for cost, cand, q_g, appr, k_ik in poses[:C.TRAJ_MAX_TRIES]:
            if time.time() > deadline:
                why["规划超时"] = 1
                break
            segs = self._plan_fixed(q_now, g.part, cand, q_g, appr, deadline)
            if segs is not None:
                res.part, res.segments, res.success = g.part, segs, True
                cand.reason = "选中"
                cand.q_grasp = q_g
                res.note = (f"转角 {cand.yaw_deg:.0f}°，接近方向偏斜 {cand.tilt_deg:.0f}°，"
                            f"逆解第 {k_ik + 1} 组，可行吸附位姿 {len(poses)} 个")
                if not check_grip(s, res, cand):
                    drop_attachment(segs)
                return ""
            cand.status, cand.reason = "rejected", "无避障路径"
        n_pose = sum(v for k, v in why.items() if k != "规划超时")
        if not poses:
            main = max(why, key=why.get)
            return f"吸附点无解（{n_pose} 种转角/偏斜都不行，主要原因：{main}）"
        return f"吸附点无解（{len(poses)} 个可行吸附位姿都找不到无碰撞路径）"

    def _plan_fixed(self, q_now, part, cand, q_g, appr, deadline=None):
        s, ik = self.s, self.ik
        m = C.TRAJ_BIN_MARGIN
        deadline = deadline or time.time() + C.TRAJ_PART_BUDGET
        tmo = lambda: max(0.2, min(C.TRAJ_RRT_TIMEOUT, deadline - time.time()))   # RRT 不能超过剩余时间
        p1 = self.plan_joint(q_now, appr[0], margin=m, timeout=tmo())
        if p1 is None:
            return None
        att = attach_for(s, part, q_g)
        p0, R0 = s.part_pose(part)
        try:
            back = cartesian_path(ik, q_g, cand.pos, cand.pos - cand.R[:, 2] * C.TRAJ_RETREAT, cand.R, n=4)
            if back is None or not all(self.cc.is_free(q, attached=att, margin=GRASP_MARGIN) for q in back):
                return None
            down = self.place_path(att, back[-1], attached_check=True)
            if down is None:
                return None
            p2 = self.plan_joint(back[-1], down[0], attached=att, margin=m, timeout=tmo())
        finally:
            s.set_part_pose(part, p0, R0)
        if p2 is None:
            return None
        up = down[::-1]
        p3 = self.plan_joint(up[-1], C.HOME_Q, timeout=tmo())
        if p3 is None:
            return None
        return [
            Segment("避障进入料框到近吸附点", np.array(p1)),
            Segment("短直线接近吸附点", np.array(appr), ignore_part=part, in_bin=True),
            Segment("吸附后沿法向退出", np.array(back), attached=att, in_bin=True),
            Segment("避障退出料框并转运", np.array(p2), attached=att),
            Segment("直线下降放料", np.array(down), attached=att, in_bin=True, release=True),
            Segment("抬起", np.array(up)),
            Segment("避障返回原点", np.array(p3)),
        ]
