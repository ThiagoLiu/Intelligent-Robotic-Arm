"""可视化：在 3D 场景中绘制 TCP 轨迹线、关键点、候选吸附点、碰撞点；实时动画；离线截图。"""
import numpy as np
import mujoco

from . import config as C
from .planner import time_parameterize

RED = (0.92, 0.15, 0.12, 1.0)
RED_DIM = (0.92, 0.25, 0.20, 0.55)
GREEN = (0.10, 0.78, 0.30, 1.0)
GREEN_DIM = (0.10, 0.78, 0.30, 0.35)
GOLD = (1.00, 0.80, 0.05, 1.0)
GRAY = (0.5, 0.5, 0.5, 0.6)
BLUE = (0.15, 0.45, 0.95, 1.0)

# MuJoCo 的屏幕字体只支持 ASCII，3D 窗口里的标注用英文
REASON_EN = {
    "吸附面太小": "face too small", "吸附位姿本身碰撞": "pose collides", "短接近段碰撞": "short approach collide", "被压住": "covered", "不可达": "unreachable",
    "吸盘碰框壁/货架": "magnet-wall", "吸盘碰相邻工件": "magnet-part",
    "接近路径不连续": "approach-ik", "预吸附点不安全": "pre-pick unsafe",
    "接近路径碰撞": "approach collide", "提升路径不连续": "lift-ik", "提升路径碰撞": "lift collide",
    "提升终点不安全": "lift unsafe", "无避障路径": "no path", "可行": "ok", "选中": "SELECTED",
}


SEG_EN = {
    "示教路径到料框上方": "taught: above bin", "按视觉位姿移动到预吸附点": "move to pre-pick (vision 6D pose)",
    "吸附后沿原方向退回": "magnet ON + retreat along approach", "回到料框上方示教点": "back to taught point above bin",
    "示教路径到料箱上方": "taught: above tote", "示教路径返回原点": "taught: return home",
    "避障移动到预吸附点": "planned move to pre-pick", "直线接近吸附点": "linear approach",
    "吸附后竖直提升": "magnet ON + vertical lift", "避障转运到料箱上方": "planned transfer to tote",
    "直线下降放料": "linear place into tote, magnet OFF", "抬起": "retract", "避障返回原点": "planned return home", "竖直抬起": "vertical lift out of bin", "沿吸附方向退出": "retreat along tool axis",
    "避障进入料框到近吸附点": "planned entry to 3 cm pre-pick", "短直线接近吸附点": "short linear approach (3 cm)",
    "吸附后沿法向退出": "magnet ON + 2 cm retreat", "避障退出料框并转运": "planned exit + transfer",
}


def default_camera():
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.55, -0.25, 0.55]
    cam.distance = 3.7
    cam.azimuth = -35
    cam.elevation = -24
    return cam


class Overlay:
    """持久的绘图元素集合，每帧写入 mjvScene。"""

    def __init__(self):
        self.lines = []      # (pts(N,3), rgba, width)
        self.spheres = []    # (pos, radius, rgba)
        self.arrows = []     # (a, b, rgba, width)

    def clear(self):
        self.lines.clear(); self.spheres.clear(); self.arrows.clear()

    def add_trail(self, rgba, width=0.006):
        self.lines.append(([], rgba, width))
        return self.lines[-1][0]

    def add_sphere(self, pos, r, rgba):
        self.spheres.append((np.asarray(pos, float).copy(), r, rgba))

    def add_arrow(self, a, b, rgba, width=0.006):
        self.arrows.append((np.asarray(a, float), np.asarray(b, float), rgba, width))

    def add_candidates(self, candidates, selected_part=None):
        for c in candidates:
            if c.reason == "选中":
                rgba, w = GOLD, 0.012
            elif c.status == "ok":
                rgba, w = GREEN, 0.005
            else:
                rgba, w = RED_DIM, 0.004
            a = c.pos - c.R[:, 2] * 0.12
            self.add_arrow(a, c.pos, rgba, w)
            self.add_sphere(c.pos, 0.008 if c.reason != "选中" else 0.015, rgba)

    # ------------------------------------------------------------------
    def draw(self, scn):
        def new_geom():
            if scn.ngeom >= scn.maxgeom:
                return None
            g = scn.geoms[scn.ngeom]
            scn.ngeom += 1
            return g

        z3, eye = np.zeros(3), np.eye(3).flatten()
        for pts, rgba, width in self.lines:
            if len(pts) < 2:
                continue
            P = np.asarray(pts)
            step = max(1, len(P) // 500)
            P = np.vstack([P[::step], P[-1]])
            for a, b in zip(P[:-1], P[1:]):
                if np.linalg.norm(b - a) < 1e-6:
                    continue
                g = new_geom()
                if g is None:
                    return
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, z3, z3, eye, np.array(rgba, np.float32))
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, a, b)
        for a, b, rgba, width in self.arrows:
            g = new_geom()
            if g is None:
                return
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, z3, z3, eye, np.array(rgba, np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, a, b)
        for pos, r, rgba in self.spheres:
            g = new_geom()
            if g is None:
                return
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([r, r, r]), pos, eye, np.array(rgba, np.float32))


def animate(viewer, scene, cc, result, overlay, trail_rgba, speed=1.0, status=None, paused=lambda: False,
            dt=0.02, abort=lambda: False, progress=None):
    """在交互窗口里播放一次取件：TCP 画轨迹线，实时检测穿透并打红点。返回检测到的碰撞次数。
    overlay 可以是一个 Overlay 或列表，轨迹和碰撞点画在第一个上。
    speed 可以是数值或返回数值的函数（播放中可调速）；abort() 为真时立即停止；
    progress（dict）里实时写入当前段 "seg" 和是否被中止 "aborted"。"""
    import time
    overlays = overlay if isinstance(overlay, (list, tuple)) else [overlay]
    overlay = overlays[0]
    trail = overlay.add_trail(trail_rgba)
    n_hits, in_col, last_text = 0, False, None
    progress = {} if progress is None else progress
    progress["aborted"] = False
    for seg in result.segments:
        progress["seg"] = seg
        samples = time_parameterize(seg.qs, dt)
        for q in samples:
            if not viewer.is_running():
                return n_hits
            while paused() and viewer.is_running() and not abort():
                time.sleep(0.05)
                viewer.sync()
            if abort():
                progress["aborted"] = True
                return n_hits
            t0 = time.time()
            cs = cc.contacts(q, seg.attached, seg.ignore_part)
            mujoco.mj_forward(scene.model, scene.data)
            trail.append(scene.data.site_xpos[scene.tcp_site].copy())
            pen = [c for c in cs if c[0] < 0]
            if pen and not in_col:
                n_hits += 1
                overlay.add_sphere(min(pen, key=lambda c: c[0])[3], 0.03, RED)
            in_col = bool(pen)
            with viewer.lock():
                viewer.user_scn.ngeom = 0
                for ov in overlays:
                    ov.draw(viewer.user_scn)
            if status and (seg.name, n_hits) != last_text:      # 文字只在变化时刷新（set_texts 较慢）
                last_text = (seg.name, n_hits)
                viewer.set_texts(status(seg, n_hits))
            viewer.sync()
            sp = speed() if callable(speed) else speed
            time.sleep(max(0.0, dt / sp - (time.time() - t0)))
        if seg.release and seg.attached is not None:
            scene.place_in_tote(seg.attached.part)
    return n_hits


def render_image(scene, overlay, path=None, width=1400, height=900, cam=None):
    """离线渲染一张图（不弹窗），用于报告。"""
    r = mujoco.Renderer(scene.model, height, width)
    mujoco.mj_forward(scene.model, scene.data)
    r.update_scene(scene.data, camera=cam or default_camera())
    overlay.draw(r.scene)
    img = r.render()
    r.close()
    if path:
        from PIL import Image
        Image.fromarray(img).save(path)
    return img


def tcp_polyline(scene, cc, result):
    """不播放动画，直接计算一次取件的 TCP 轨迹（用于离线出图）。"""
    pts, hits, in_col = [], [], False
    for seg in result.segments:
        for q in time_parameterize(seg.qs):
            cs = cc.contacts(q, seg.attached, seg.ignore_part)
            pts.append(scene.data.site_xpos[scene.tcp_site].copy())
            pen = [c for c in cs if c[0] < 0]
            if pen and not in_col:
                hits.append(min(pen, key=lambda c: c[0])[3])
            in_col = bool(pen)
        if seg.release and seg.attached is not None:
            scene.place_in_tote(seg.attached.part)
    return np.array(pts), hits
