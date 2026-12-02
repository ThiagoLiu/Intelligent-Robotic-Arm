"""吸附点：模拟外部视觉软件输出 + 智能方案的候选扩展、料况分析、可行性评估与打分。

末端是电磁铁：吸盘面必须贴合工件的一个平面，并且吸附面有足够大的面积落在该平面上
（不能悬空、不能压在孔上），否则吸不住。工件是法兰座（底板 + 凸台），可用的平面有：
凸台顶面（带中心孔）、底板上表面（凸台四周）、底板底面、四个窄侧面（太窄，吸不住）。
"""
from dataclasses import dataclass, field

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

from . import config as C
from .scene import ENV, PART
from .collision import Attached

GRASP_MARGIN = 0.003   # 料框内（接近/吸附/提升）允许更贴近，但不能穿透


# ---------------------------------------------------------------------------
# 工件平面模型（工件局部坐标）
# ---------------------------------------------------------------------------
@dataclass
class Face:
    name: str
    n: np.ndarray            # 外法向
    c: np.ndarray            # 平面中心
    u: np.ndarray            # 面内坐标轴（u x v = n）
    v: np.ndarray
    rect: tuple = None       # 矩形半尺寸 (hu, hv)
    disk: float = None       # 圆面半径
    holes: tuple = ()        # 孔/凸台占位 [(cu, cv, r)]
    spots: tuple = ((0.0, 0.0),)   # 智能方案在此面上尝试的吸附位置 (u, v)

    def inside(self, uv):
        u, v = uv[:, 0], uv[:, 1]
        ok = (np.abs(u) <= self.rect[0]) & (np.abs(v) <= self.rect[1]) if self.rect is not None \
            else (u ** 2 + v ** 2 <= self.disk ** 2)
        for cu, cv, r in self.holes:
            ok &= (u - cu) ** 2 + (v - cv) ** 2 > r ** 2
        return ok


def _faces():
    hx, hy, hz = C.PLATE_HALF
    bx, by = C.BOLT_XY
    bolts = tuple((sx * bx, sy * by, C.BOLT_R) for sx in (-1, 1) for sy in (-1, 1))
    X, Y, Z = np.eye(3)
    sx_off = hx - C.MAGNET_R + 0.004                          # 底板上表面：凸台两侧
    return [
        Face("boss_top", Z, np.array([0, 0, hz + C.BOSS_H]), X, Y, disk=C.BOSS_R,
             holes=((0, 0, C.BORE_R),)),
        Face("plate_top", Z, np.array([0, 0, hz]), X, Y, rect=(hx, hy),
             holes=((0, 0, C.BOSS_R),) + bolts,
             spots=((sx_off, 0.03), (sx_off, -0.03), (-sx_off, 0.03), (-sx_off, -0.03))),
        Face("plate_bottom", -Z, np.array([0, 0, -hz]), X, -Y, rect=(hx, hy), holes=bolts,
             spots=((0, 0), (0.05, 0), (-0.05, 0))),
        Face("side_x+", X, np.array([hx, 0, 0]), Y, Z, rect=(hy, hz)),
        Face("side_x-", -X, np.array([-hx, 0, 0]), -Y, Z, rect=(hy, hz)),
        Face("side_y+", Y, np.array([0, hy, 0]), -X, Z, rect=(hx, hz)),
        Face("side_y-", -Y, np.array([0, -hy, 0]), X, Z, rect=(hx, hz)),
    ]


FACES = _faces()
FACE_BY_NAME = {f.name: f for f in FACES}


def _disk_samples(r, n_ring=8):
    pts = [(0.0, 0.0)]
    for k in range(1, n_ring + 1):
        rr = r * k / n_ring
        m = 6 * k
        for j in range(m):
            a = 2 * np.pi * j / m
            pts.append((rr * np.cos(a), rr * np.sin(a)))
    return np.array(pts)


MAGNET_SAMPLES = _disk_samples(C.MAGNET_R)


def coverage(face, uv_center):
    """吸盘中心落在面内坐标 uv_center 时，吸附面落在该平面上的面积比例。"""
    return float(face.inside(MAGNET_SAMPLES + np.asarray(uv_center)).mean())


def magnet_contact(scene, part, pos, R):
    """用工件“真实”位姿判断电磁铁能否吸住：与某个平面夹角 ≤ 允许值、贴合、且覆盖率足够。
    返回 (ok, face_name, cover, angle_deg)。"""
    p, Rp = scene.part_pose(part)
    a = -R[:, 2]                                       # 吸盘面外法向（朝工件方向的反方向）
    best = (False, "", 0.0, 90.0)
    for f in FACES:
        n = Rp @ f.n
        ang = np.degrees(np.arccos(np.clip(np.dot(a, n), -1, 1)))
        if ang > 25:
            continue
        c = p + Rp @ f.c
        if abs(np.dot(pos - c, n)) > 0.008:            # 吸盘面没有贴到这个平面
            continue
        d = pos - c
        uv = np.array([np.dot(d, Rp @ f.u), np.dot(d, Rp @ f.v)])
        cov = coverage(f, uv)
        ok = cov >= C.MAGNET_MIN_COVER and ang <= C.MAGNET_MAX_ANGLE_DEG
        if (ok, cov) > (best[0], best[2]):
            best = (ok, f.name, cov, ang)
    return best


# ---------------------------------------------------------------------------
@dataclass
class Grasp:
    part: int
    pos: np.ndarray          # TCP（吸盘面中心）目标位置
    R: np.ndarray            # TCP 目标姿态（第 3 列 = 接近方向 = -平面法向）
    face: str = ""
    spot: tuple = (0.0, 0.0)
    yaw_deg: float = 0.0
    tilt_deg: float = 0.0    # 吸附面法向与竖直方向的夹角
    cover: float = 1.0       # 按视觉估计的吸附覆盖率
    est: tuple = None        # 视觉估计的工件位姿 (p, R)
    # ---- 评估结果 ----
    status: str = "pending"  # ok / rejected
    reason: str = ""
    score: float = -np.inf
    q_grasp: np.ndarray = None
    approach_path: list = field(default_factory=list)   # 预吸附 -> 吸附
    lift_path: list = field(default_factory=list)       # 吸附 -> 提升
    clearance: float = 0.0


def _tool_rot(n, u, yaw_deg=0.0):
    """工具姿态：z 轴 = -n（压向平面），x 轴取面内方向 u 再绕 z 转 yaw。"""
    z = -n / np.linalg.norm(n)
    x = u - np.dot(u, z) * z
    x /= np.linalg.norm(x)
    R = np.column_stack([x, np.cross(z, x), z])
    if yaw_deg:
        R = R @ Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
    return R


def _noisy(pos, R, rng):
    pos = pos + rng.normal(scale=C.VISION_NOISE_POS, size=3)
    dR = Rotation.from_rotvec(np.deg2rad(C.VISION_NOISE_ROT_DEG) * rng.normal(size=3) / np.sqrt(3)).as_matrix()
    return pos, dR @ R


def vision_grasps(scene, rng):
    """模拟外部视觉软件：工件模型上示教了吸附点（凸台顶面中心、底板底面中心），
    每个工件输出其中最朝上的那个，沿平面法向接近；按高度排序。
    同时返回带噪声的工件位姿估计（智能方案用它扩展候选）。"""
    out = []
    taught = [FACE_BY_NAME[n] for n in C.VISION_TAUGHT_FACES]
    for i in np.nonzero(scene.active)[0]:
        if not scene.in_bin(i):
            continue                    # 相机只拍料框：已经放进周转箱或掉出料框的工件不会出现在视觉结果里
        p, Rp = scene.part_pose(i)
        f = max(taught, key=lambda f: (Rp @ f.n)[2])
        pos, R = _noisy(p + Rp @ f.c, _tool_rot(Rp @ f.n, Rp @ f.u), rng)
        g = Grasp(part=int(i), pos=pos, R=R, face=f.name)
        # 视觉的工件位姿估计 = 真实位姿 + 与吸附点相同的误差
        g.est = (pos - (p + Rp @ f.c) + p, R @ _tool_rot(Rp @ f.n, Rp @ f.u).T @ Rp)
        g.tilt_deg = float(np.degrees(np.arccos(np.clip(-R[2, 2], -1, 1))))
        g.cover = coverage(f, (0.0, 0.0))
        out.append(g)
    out.sort(key=lambda g: -g.pos[2])
    return out


def is_covered(scene, part):
    """压料检测：从工件多点向上打射线，碰到其他工件说明被压住。"""
    m, d = scene.model, scene.data
    mujoco.mj_kinematics(m, d)
    p, R = scene.part_pose(part)
    geomid = np.zeros(1, dtype=np.int32)
    hx, hy, _ = C.PLATE_HALF
    for a in (0.0, 0.75, -0.75):
        for b in (0.0, 0.65, -0.65):
            start = p + R @ np.array([a * hx, b * hy, 0.0])
            dist = mujoco.mj_ray(m, d, start, np.array([0, 0, 1.0]), None, 1, scene.part_body[part], geomid)
            g = geomid[0]
            if 0 <= dist < C.COVER_RAY_LEN and g >= 0 and scene.geom_part[g] >= 0 \
                    and scene.active[scene.geom_part[g]]:
                return True
    return False


def wall_distance(pos):
    ix, iy = C.BIN_INNER / 2
    return min(ix - abs(pos[0] - C.BIN_CENTER[0]), iy - abs(pos[1] - C.BIN_CENTER[1]))


def expand_candidates(g):
    """智能方案：根据视觉估计的工件位姿，枚举所有朝上的平面、面上的多个吸附位置、电磁铁转角。"""
    p, Rp = g.est
    out = []
    cos_max = np.cos(np.radians(C.MAX_FACE_TILT_DEG))
    for f in FACES:
        n = Rp @ f.n
        if n[2] < cos_max:
            continue
        for spot in f.spots:
            pos = p + Rp @ (f.c + spot[0] * f.u + spot[1] * f.v)
            cov = coverage(f, spot)
            tilt = float(np.degrees(np.arccos(np.clip(n[2], -1, 1))))
            for yaw in C.YAW_ANGLES_DEG:
                out.append(Grasp(part=g.part, pos=pos.copy(), R=_tool_rot(n, Rp @ f.u, yaw), face=f.name,
                                 spot=spot, yaw_deg=float(yaw), tilt_deg=tilt, cover=cov))
    return out


def attach_for(scene, part, q_grasp):
    """计算工件相对 TCP 的位姿，用于吸附后的碰撞检测和动画。"""
    p_t, R_t = scene.tcp_pose(q_grasp)
    p_p, R_p = scene.part_pose(part)
    return Attached(part, (R_t.T @ R_p, R_t.T @ (p_p - p_t)), p_p.copy())


def cartesian_path(ik, q_start, p0, p1, R, n=12):
    """直线运动：沿直线逐点求逆解（从上一个解出发，保证连续）。"""
    qs = [q_start]
    q = q_start
    for t in np.linspace(0, 1, n)[1:]:
        q = ik.solve_near(p0 + t * (p1 - p0), R, q)
        if q is None or np.abs(q - qs[-1]).max() > 0.35:
            return None
        qs.append(q)
    return qs


def evaluate(scene, ik, cc, g, q_ref, covered_cache):
    """对一个候选吸附点做完整的可行性检查并打分。结果写回 g。"""
    def reject(reason):
        g.status, g.reason, g.score = "rejected", reason, -np.inf
        return g

    if g.cover < C.MAGNET_MIN_COVER:
        return reject("吸附面太小")
    if covered_cache.setdefault(g.part, is_covered(scene, g.part)):
        return reject("被压住")
    approach = g.R[:, 2]
    q_g = ik.solve(g.pos, g.R, q_ref, n_random=3)
    if q_g is None:
        return reject("不可达")
    cs = cc.contacts(q_g, ignore_part=g.part)
    bad = [c for c in cs if c[0] < GRASP_MARGIN]
    if bad:
        obst = scene.geom_cat[bad[0][2]]
        return reject("吸盘碰框壁/货架" if obst == ENV else "吸盘碰相邻工件")
    clear = min([c[0] for c in cs], default=C.QUERY_MARGIN)

    # 接近段：预吸附点 -> 吸附点（反向求解，再翻转）
    p_pre = g.pos - approach * C.PRE_GRASP_DIST
    back = cartesian_path(ik, q_g, g.pos, p_pre, g.R)
    if back is None:
        return reject("接近路径不连续")
    approach_path = back[::-1]
    if not cc.is_free(approach_path[0], margin=C.SAFETY_MARGIN):
        return reject("预吸附点不安全")
    for q in approach_path:
        if not cc.is_free(q, ignore_part=g.part, margin=GRASP_MARGIN):
            return reject("接近路径碰撞")

    # 提升段：吸着工件竖直向上
    att = attach_for(scene, g.part, q_g)
    p0, R0 = scene.part_pose(g.part)
    lift = cartesian_path(ik, q_g, g.pos, g.pos + np.array([0, 0, C.LIFT_DIST]), g.R)
    ok, why = lift is not None, "提升路径不连续"
    if ok:
        for q in lift:
            if not cc.is_free(q, attached=att, margin=GRASP_MARGIN):
                ok, why = False, "提升路径碰撞"
                break
        if ok and not cc.is_free(lift[-1], attached=att, margin=C.SAFETY_MARGIN):
            ok, why = False, "提升终点不安全"
    scene.set_part_pose(g.part, p0, R0)
    scene.set_q(q_ref)
    mujoco.mj_kinematics(scene.model, scene.data)
    if not ok:
        return reject(why)

    g.status, g.reason = "ok", "可行"
    g.q_grasp, g.approach_path, g.lift_path, g.clearance = q_g, approach_path, lift, clear
    g.score = (2.0 * g.pos[2] + 4.0 * min(clear, 0.03) + 0.3 * min(wall_distance(g.pos), 0.1)
               + 0.3 * g.cover - 0.25 * np.radians(g.tilt_deg) - 0.03 * np.linalg.norm(q_g - q_ref))
    return g
