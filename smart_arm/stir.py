"""拨料：所有工件都找不到不碰撞的吸附方案时（多是立着/斜靠框壁、只有窄侧面朝上），
电磁铁断电，在料框里离框底约 8 cm 的高度横扫一趟，把立着的工件推倒，再物理仿真到静止，然后重新拍照规划。

机械臂在仿真里按运动学驱动（每个物理步直接设定关节角和速度），工件是真实的刚体动力学，被吸盘推动、翻倒、落定。
"""
import numpy as np
import mujoco

from . import config as C
from .collision import CollisionChecker
from .grasp import cartesian_path

R_DOWN = np.diag([1.0, -1.0, -1.0])


def plan_stir(planner, k):
    """规划第 k 次拨料的关节路径：料框上方示教点 -> 横扫起点上方 -> 竖直下降 -> 横扫 -> 竖直抬起 -> 示教点。
    横扫方向每次交替（沿长边 / 沿短边），并挑一条下降处没有工件挡着、全程不碰框壁货架的线。返回 (关节路径, 说明)。"""
    s, ik = planner.s, planner.ik
    env = CollisionChecker(s, see_parts=False)          # 拨料本来就要碰工件，只检查框壁、货架等固定物
    full = CollisionChecker(s)
    cx, cy = C.BIN_CENTER
    ix, iy = C.BIN_INNER / 2 - C.STIR_WALL_GAP
    zt = C.SAFE_Z_BIN
    q_bin = planner.q_bin
    # 横扫线：优先穿过还留在料框里的工件（每次拨料轮流对准不同的工件），最后补几条中线
    lines = []
    act = [s.part_pose(i)[0][:2] for i in range(s.n_parts) if s.active[i]]
    order = act[k % len(act):] + act[:k % len(act)] if act else []
    shift = (0.0, 0.05, -0.05)[k % 3]                 # 连续拨料时每次横向错开一点，不重复扫同一条线
    for px, py in order:
        ox = float(np.clip(px - cx + shift, -ix, ix))
        oy = float(np.clip(py - cy + shift, -iy, iy))
        along_x = [((cx - ix, cy + oy), (cx + ix, cy + oy)), ((cx + ix, cy + oy), (cx - ix, cy + oy))]
        along_y = [((cx + ox, cy - iy), (cx + ox, cy + iy)), ((cx + ox, cy + iy), (cx + ox, cy - iy))]
        lines += (along_x + along_y) if k % 2 == 0 else (along_y + along_x)
    for off in (0.0, 0.12, -0.12):
        lines += [((cx - ix, cy + off), (cx + ix, cy + off)), ((cx + off, cy - iy), (cx + off, cy + iy))]
    best = None
    for h in C.STIR_HEIGHTS:                 # 从低往高找：越低越能推倒工件，但太低小臂会碰到近侧框壁
      z = C.BIN_FLOOR_T + h
      for a, b in lines:
          planner.check_cancel()                 # 界面按钮可以随时打断
          if abs(a[0] - cx) > C.BIN_INNER[0] / 2 - 0.05 or abs(a[1] - cy) > C.BIN_INNER[1] / 2 - 0.05:
              continue
          pts = [np.array([cx, cy, zt]), np.array([*a, zt]), np.array([*a, z]), np.array([*b, z]), np.array([*b, zt])]
          qs, ok = [q_bin], True
          for p0, p1 in zip(pts[:-1], pts[1:]):
              n = max(4, int(np.linalg.norm(p1 - p0) / 0.02))
              seg = cartesian_path(ik, qs[-1], p0, p1, R_DOWN, n=n)
              if seg is None:
                  ok = False
                  break
              qs += seg[1:]
          if not ok or not all(env.is_free(q, margin=0.005) for q in qs):
              continue
          # 下降那一段尽量别正好砸在工件上（砸下去会把工件弹飞）
          n_down = sum(1 for q in qs if full.min_dist(q) < 0.0)
          if best is None or n_down < best[0]:
              best = (n_down, qs + [q_bin], f"离框底 {h * 100:.0f} cm，从 ({a[0]:.2f}, {a[1]:.2f}) 扫到 ({b[0]:.2f}, {b[1]:.2f})")
              if n_down == 0:
                  break
      if best is not None:
          break
    s.set_q(planner.q_bin)
    mujoco.mj_kinematics(s.model, s.data)
    if best is None:
        return None, "找不到不碰框壁的拨料路线"
    return best[1], best[2]


def run_stir(scene, qs, frame_cb=None, abort=lambda: False, dt=0.02):
    """沿关节路径执行拨料并做物理仿真；之后机械臂停在终点，让工件落定。
    frame_cb(t) 每一帧调用一次（界面刷新、按速度倍率休眠）。返回是否被中断。"""
    from .planner import time_parameterize
    m, d = scene.model, scene.data
    nsub = max(1, int(round(dt / m.opt.timestep)))
    samples = time_parameterize(np.asarray(qs), dt)
    d.qvel[:] = 0
    prev = samples[0]
    for q in samples:
        if abort():
            return True
        v = (q - prev) / dt
        for i in range(nsub):
            d.qpos[scene.qadr] = prev + (q - prev) * (i + 1) / nsub
            d.qvel[scene.dadr] = v
            mujoco.mj_step(m, d)
        prev = q
        if frame_cb:
            frame_cb()
    # 机械臂停住，工件继续落定
    part_v = lambda: np.abs(np.concatenate([d.qvel[a:a + 6] for a in scene.part_dadr])).max()
    for k in range(int(C.STIR_SETTLE_TIME / dt)):
        if abort():
            return True
        for _ in range(nsub):
            d.qpos[scene.qadr] = prev
            d.qvel[scene.dadr] = 0
            mujoco.mj_step(m, d)
        if frame_cb:
            frame_cb()
        if k > 10 and part_v() < 0.02:
            break
    # 收尾：机械臂回到终点、速度清零；落到料框外的工件视为无效
    for i in range(scene.n_parts):
        if not scene.active[i]:
            continue
        p, _ = scene.part_pose(i)
        if abs(p[0] - C.BIN_CENTER[0]) > C.BIN_INNER[0] / 2 or abs(p[1] - C.BIN_CENTER[1]) > C.BIN_INNER[1] / 2:
            scene.park_part(i)
    d.qvel[:] = 0
    scene.set_q(prev)
    mujoco.mj_forward(m, d)
    return False
