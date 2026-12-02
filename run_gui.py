"""带按钮的交互演示：3D 窗口 + 控制面板。

用法：
    .venv\\Scripts\\python run_gui.py
    .venv\\Scripts\\python run_gui.py --seed 7 --picks 3

控制面板按钮：
    普通方案开始   —— 恢复到同一堆料，普通机械臂连续取件（红色轨迹）
    轨迹优化开始   —— 吸附点和普通方案完全相同，只优化进出料框的轨迹（橙色轨迹）
    智能方案开始   —— 恢复到同一堆料，智能机械臂连续取件（绿色轨迹）
    暂停 / 继续    —— 暂停或继续当前运动（3D 窗口里按空格也可以）
    回到原点       —— 停止当前任务；机械臂先竖直抬出料框，再避障回到原点
    加速 / 减速    —— 播放倍速 ×1.5 / ÷1.5（0.25x ~ 16x）
    换一堆料       —— 按“料堆种子”重新生成散乱堆料

3D 窗口操作：鼠标左键旋转、右键平移、滚轮缩放。
"""
import argparse
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk
from types import SimpleNamespace

import numpy as np
import mujoco
import mujoco.viewer

from smart_arm import config as C
from smart_arm.scene import Scene
from smart_arm.planner import BaselinePlanner, TrajOptPlanner, SmartPlanner, Segment, R_DOWN, PlanCancelled
from smart_arm.collision import CollisionChecker
from smart_arm.grasp import cartesian_path
from smart_arm.stir import plan_stir, run_stir
from smart_arm.visualizer import Overlay, animate, default_camera, RED, RED_DIM, GREEN, GREEN_DIM, SEG_EN

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SPEED_MIN, SPEED_MAX, SPEED_STEP = 0.25, 16.0, 1.5
METHODS = {
    "baseline": ("普通机械臂", "BASELINE (taught points + vision 6D pose)", RED, RED_DIM),
    "trajopt": ("轨迹优化", "TRAJ-OPT (same pick point, optimized path)", (1.0, 0.6, 0.1, 1.0), (1.0, 0.6, 0.1, 0.5)),
    "smart": ("智能机械臂", "SMART (perception + planning)", GREEN, GREEN_DIM),
}


class Controller:
    """仿真线程：持有 MuJoCo 场景和 3D 窗口，按面板发来的命令执行。"""

    def __init__(self, seed, picks, speed):
        self.cmds = queue.Queue()
        self.logs = queue.Queue()
        self.seed, self.picks = seed, picks
        self.speed = speed
        self.paused = False
        self.abort = False
        self.quit = False
        self.busy = False
        self.current = None                    # 正在执行的命令
        self.status = {"task": "空闲", "pick": "", "seg": "", "hits": 0, "magnet": "断电", "result": "-"}
        self.held = None                       # 中途停止时电磁铁上还吸着的工件
        self.trails = {}                       # 方法 -> 该方法轨迹在 main_ov.lines 中的下标范围
        self.main_ov, self.cand_ov = Overlay(), Overlay()
        self.thread = threading.Thread(target=self._run, daemon=True)

    # ------------------------------------------------------------------ 面板调用
    def send(self, *cmd):
        """面板按钮命令。新命令会打断当前任务（包括正在规划的任务）；
        连续多次点击只保留最后一次，正在回原点时再点“回到原点”不重复执行。"""
        if cmd[0] in ("start", "home", "newpile"):
            self.paused = False
            if self.busy and cmd[0] == "home" and self.current == cmd:
                return
            while True:                         # 丢掉还没开始执行的旧命令
                try:
                    self.cmds.get_nowait()
                except queue.Empty:
                    break
            if self.busy:
                self.abort = True               # 打断当前任务（运动或规划），再执行新命令
        self.cmds.put(cmd)

    def _cancelled(self):
        return self.abort or self.quit

    def log(self, msg):
        print(msg)
        self.logs.put(msg)

    # ------------------------------------------------------------------ 仿真线程
    def _run(self):
        self.scene = Scene()
        self._new_pile(self.seed)
        self.judge = CollisionChecker(self.scene)
        self.mover = SmartPlanner(self.scene, self.seed)     # 用于“回到原点”的避障规划
        self.mover.cancel = self._cancelled

        def key_cb(key):
            if key == 32:
                self.paused = not self.paused

        with mujoco.viewer.launch_passive(self.scene.model, self.scene.data, key_callback=key_cb,
                                          show_left_ui=False, show_right_ui=False) as viewer:
            self.viewer = viewer
            cam = default_camera()
            viewer.cam.lookat[:] = cam.lookat
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = cam.distance, cam.azimuth, cam.elevation
            self._text("READY", "press a START button in the control panel")
            while viewer.is_running() and not self.quit:
                try:
                    cmd = self.cmds.get(timeout=0.05)
                except queue.Empty:
                    self._redraw()
                    continue
                self.abort = False
                self.busy = True
                self.current = cmd
                try:
                    if cmd[0] == "start":
                        self._run_method(cmd[1])
                    elif cmd[0] == "home":
                        self._go_home()
                    elif cmd[0] == "newpile":
                        self._new_pile(cmd[1])
                        self.main_ov.clear(); self.cand_ov.clear(); self.trails.clear()
                        self._text("READY", f"new pile, seed {cmd[1]}")
                finally:
                    self.current = None
                    self.busy = False
                    if not self.status["task"].startswith("暂停"):
                        self.status["task"] = "空闲"
        self.quit = True

    def _new_pile(self, seed):
        self.seed = seed
        self.scene.generate_pile(seed)
        self.snap = self.scene.snapshot()
        self.held = None
        self.status.update(magnet="断电", hits=0, seg="", pick="")
        self.log(f"堆料种子 {seed}：料框内共 {int(self.scene.active.sum())} 个工件")

    def _redraw(self):
        with self.viewer.lock():
            self.viewer.user_scn.ngeom = 0
            self.main_ov.draw(self.viewer.user_scn)
            self.cand_ov.draw(self.viewer.user_scn)
        self.viewer.sync()

    def _text_planning(self, left, right):
        """规划过程中刷新 3D 窗口文字：规划时求逆解会临时改动关节角，刷新画面前先换回规划前的真实姿态，
        否则窗口里会看到机械臂在各种试算姿态之间乱跳。"""
        d = self.scene.data
        tmp = d.qpos.copy()
        d.qpos[:] = self._plan_saved
        mujoco.mj_forward(self.scene.model, d)
        self.viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right))
        self.viewer.sync()
        d.qpos[:] = tmp
        mujoco.mj_forward(self.scene.model, d)

    def _text(self, left, right):
        self.viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right))
        self.viewer.sync()

    def _play(self, result, color, label, pick_txt):
        """播放一段运动；返回 (碰撞次数, 是否被中止)。"""
        prog = {}

        def status(seg, hits):
            self.status.update(seg=seg.name, hits=hits,
                               magnet="吸住工件" if seg.attached is not None else "断电")
            return [(None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                     f"{label}\n{pick_txt}\nsegment\nspeed",
                     f"{SEG_EN.get(seg.name, seg.name)}\ncollisions: {hits}\n"
                     f"magnet: {'HOLDING' if seg.attached is not None else 'off'}\n{self.speed:.2f}x")]

        hits = animate(self.viewer, self.scene, self.judge, result, [self.main_ov, self.cand_ov], color,
                       speed=lambda: self.speed, status=status, paused=lambda: self.paused,
                       abort=lambda: self.abort or self.quit, progress=prog)
        seg = prog.get("seg")
        aborted = prog.get("aborted", False)
        # 中途停下且这一段正吸着工件：记下来，回原点时继续带着
        self.held = seg.attached if (aborted and seg is not None and seg.attached is not None) else None
        return hits, aborted

    def _run_method(self, key):
        name, label, color, dim = METHODS[key]
        s = self.scene
        s.restore(self.snap)                      # 每次开始都回到同一堆料，方便对比
        self.held = None
        # 本方法的旧轨迹清掉；另一种方法的轨迹变淡保留，方便对比
        self.trails.pop(key, None)
        self.main_ov.clear()
        for k, lst in self.trails.items():
            for pts in lst:
                self.main_ov.lines.append((pts, METHODS[k][3], 0.006))
        start = len(self.main_ov.lines)
        planner = {"baseline": lambda: BaselinePlanner(s, self.seed),
                   "trajopt": lambda: TrajOptPlanner(s, self.seed),
                   "smart": lambda: SmartPlanner(s, self.seed, evaluate_all=True)}[key]()
        planner.cancel = self._cancelled
        if hasattr(planner, "progress"):              # 轨迹优化：规划时实时显示正在检查哪个工件
            def progress(text):
                self.status["task"] = f"{name}：规划中 —— {text}"
                self._text_planning(f"{label}\n{pick_txt}", "planning: " + text.split("（")[0].replace("视觉吸附点", "vision point")
                           .replace("换吸附点", "other face"))
            planner.progress = progress
        self.log(f"== {name}开始（{self.picks} 次取件）==")
        total_hits, ok = 0, 0
        k, stirs = 0, 0
        while k < self.picks:
            if self.abort:
                break
            pick_txt = f"pick {k + 1}/{self.picks}"
            self.status.update(task=f"{name}：规划中（点任意按钮可中断）", pick=f"{k + 1}/{self.picks}", seg="", hits=0)
            self._text(f"{label}\n{pick_txt}", "planning...")
            q0 = s.get_q()
            saved = s.data.qpos.copy()
            self._plan_saved = saved
            try:
                res = planner.plan_pick(q0)
            except PlanCancelled:
                s.data.qpos[:] = saved          # 规划中途被打断：恢复机械臂和工件状态
                mujoco.mj_forward(s.model, s.data)
                self.log(f"  [{name}] 第{k + 1}次：规划已中断")
                break
            self.cand_ov.clear()
            self.cand_ov.add_candidates(res.candidates)
            if self.abort:
                break
            if not res.success:
                self.log(f"  [{name}] 第{k + 1}次：失败 —— {res.reason}")
                if res.note:
                    self.log(f"      {res.note}")
                if res.part >= 0:                     # 普通机械臂：这个工件够不着，跳过
                    s.park_part(res.part)
                    k += 1
                    continue
                if res.reason == "料框已空":
                    self.status["result"] = "料框已空"
                    break
                # 没有任何工件能安全吸取：拨料后重新拍照规划（连续最多 STIR_MAX 次）
                if stirs >= C.STIR_MAX:
                    self.status["result"] = f"拨料 {stirs} 次后仍没有可安全吸取的工件，请人工处理"
                    self.log(f"  [{name}] 拨料 {stirs} 次后仍没有可安全吸取的工件，请人工处理")
                    self._text(f"{label}\n{pick_txt}", "NO SAFE PICK after stirring\nmanual help needed")
                    break
                stirs += 1
                if not self._stir(name, label, pick_txt, stirs):
                    break
                continue
            stirs = 0
            self.status["task"] = f"{name}：运动中"
            hits, aborted = self._play(res, color, label, pick_txt)
            total_hits += hits
            if aborted:
                self.log(f"  [{name}] 第{k + 1}次：已停止")
                break
            if res.grip_ok and s.active[res.part] and not s.in_bin(res.part):
                # 自检：工件已经被搬出料框，却还标记为“在料框里”——状态不一致，按放进周转箱处理
                self.log(f"  [{name}] 警告：part{res.part} 已搬出料框但状态未更新，已修正")
                s.place_in_tote(res.part)
            ok += int(hits == 0 and res.grip_ok)
            grip = "吸住" if res.grip_ok else "没吸住（工件留在料框）"
            self.log(f"  [{name}] 第{k + 1}次：工件 part{res.part}，{grip}，碰撞 {hits} 次，规划耗时 {res.plan_time:.2f}s")
            self.status["result"] = f"第{k + 1}次：part{res.part} {grip}，碰撞 {hits} 次"
            if res.note:
                self.log(f"      {res.note}")
            k += 1
        self.trails[key] = [pts for pts, _, _ in self.main_ov.lines[start:]]
        self.cand_ov.clear()
        if not (self.abort or self.quit):
            self.log(f"== {name}结束：吸住且无碰撞 {ok}/{self.picks} 次，碰撞总数 {total_hits} ==")
            self._text(f"{label}\nDONE", f"clean picks {ok}/{self.picks}\ncollisions {total_hits}")

    def _stir(self, name, label, pick_txt, n):
        """拨料：电磁铁断电在料框里横扫一趟，物理仿真到工件落定。返回 False 表示被中断或无法拨料。"""
        s = self.scene
        self.status.update(task=f"{name}：拨料（第 {n} 次）", seg="拨料", magnet="断电")
        self._text(f"{label}\n{pick_txt}", f"no safe pick -> STIRRING #{n}")
        saved = s.data.qpos.copy()
        try:
            qs, info = plan_stir(self.mover, n)
        except PlanCancelled:
            s.data.qpos[:] = saved
            mujoco.mj_forward(s.model, s.data)
            return False
        s.data.qpos[:] = saved                        # 规划时改动过关节角：恢复真实姿态再开始动
        mujoco.mj_forward(s.model, s.data)
        if qs is None:
            self.log(f"  [{name}] 无法拨料：{info}，请人工处理")
            self.status["result"] = f"无法拨料（{info}），请人工处理"
            return False
        self.log(f"  [{name}] 没有可安全吸取的工件 → 第 {n} 次拨料：{info}")
        # 先从当前位置（原点）沿示教路径到料框上方
        lead = [s.get_q(), self.mover.q_bin]
        qs = [*lead, *qs[1:], C.HOME_Q]
        trail = self.main_ov.add_trail((0.6, 0.3, 0.9, 1.0), 0.005)

        def frame():
            trail.append(s.data.site_xpos[s.tcp_site].copy())
            with self.viewer.lock():
                self.viewer.user_scn.ngeom = 0
                self.main_ov.draw(self.viewer.user_scn)
            self.viewer.sync()
            while self.paused and not self._cancelled():
                time.sleep(0.05)
                self.viewer.sync()
            time.sleep(0.02 / self.speed)

        aborted = run_stir(s, qs, frame_cb=frame, abort=self._cancelled)
        if aborted:
            return False
        self.status["result"] = f"第 {n} 次拨料完成，料框里还有 {int(s.active.sum())} 个工件，重新规划"
        return True

    def _go_home(self):
        """回到原点（和现场回零逻辑一致，不依赖长时间搜索）：
        在料框里：先沿工具轴反方向原路退出，再竖直抬到料框上方示教点高度，然后走示教路径回原点；
        在别处：先竖直抬高，再用避障规划回原点（最多 2 秒），规划不出来就直接关节插补回去。
        规划过程中点其他按钮会立即中断。"""
        s = self.scene
        q_start = s.get_q()
        if np.abs(q_start - C.HOME_Q).max() < 1e-3:
            self.log("已在原点")
            return
        self.log("回到原点" + ("（电磁铁仍吸着工件）" if self.held is not None else ""))
        self.status.update(task="回到原点", pick="")
        self._text("RETURN HOME", "planning...")
        att = self.held
        ik, mv = self.mover.ik, self.mover
        saved = s.data.qpos.copy()
        segs = []
        q = q_start
        p, R = s.tcp_pose(q)
        ix, iy = C.BIN_INNER / 2 + 0.05
        in_bin = (abs(p[0] - C.BIN_CENTER[0]) < ix and abs(p[1] - C.BIN_CENTER[1]) < iy
                  and p[2] < C.SAFE_Z_BIN - 0.02)
        try:
            if in_bin:
                back = cartesian_path(ik, q, p, p - R[:, 2] * 0.10, R, n=8)      # 沿工具轴原路退 10 cm
                if back is not None:
                    segs.append(Segment("沿吸附方向退出", np.array(back), attached=att))
                    q, p = back[-1], p - R[:, 2] * 0.10
                up = cartesian_path(ik, q, p, np.array([p[0], p[1], C.SAFE_Z_BIN]), R)
                if up is not None:
                    segs.append(Segment("竖直抬起", np.array(up), attached=att))
                    q = up[-1]
                tail = [q] + ([mv.q_bin] if mv.q_bin is not None else []) + [C.HOME_Q]
                segs.append(Segment("示教路径返回原点", np.array(tail), attached=att))
            else:
                if p[2] < C.SAFE_Z_TABLE - 0.02:
                    up = cartesian_path(ik, q, p, np.array([p[0], p[1], C.SAFE_Z_TABLE]), R)
                    if up is not None:
                        segs.append(Segment("竖直抬起", np.array(up), attached=att))
                        q = up[-1]
                path = mv.plan_joint(q, C.HOME_Q, attached=att, margin=C.TRAJ_BIN_MARGIN, timeout=2.0)
                segs.append(Segment("避障返回原点", np.array(path if path is not None else [q, C.HOME_Q]),
                                    attached=att))
        except PlanCancelled:
            return
        finally:
            s.data.qpos[:] = saved          # 求逆解/碰撞检查会改动关节和工件位姿：恢复后再播放
            mujoco.mj_forward(s.model, s.data)
        self._play(SimpleNamespace(segments=segs), (0.2, 0.5, 1.0, 1.0), "RETURN HOME", "")
        self.held = att
        if not self._cancelled():
            self._text("HOME", "magnet: HOLDING" if att is not None else "")


def build_panel(ctl, root):
    root.title("CS620 控制面板")
    root.attributes("-topmost", True)
    root.geometry("+20+40")
    style = ttk.Style(root)
    style.configure("Big.TButton", font=("Microsoft YaHei", 12), padding=8)
    style.configure("TLabel", font=("Microsoft YaHei", 10))
    f = ttk.Frame(root, padding=10)
    f.pack(fill="both", expand=True)

    def btn(text, cmd, r, c, rowspan=1):
        b = ttk.Button(f, text=text, command=cmd, style="Big.TButton")
        b.grid(row=r, column=c, rowspan=rowspan, sticky="nsew", padx=4, pady=4)
        return b

    btn("▶ 普通方案开始", lambda: ctl.send("start", "baseline"), 0, 0)
    btn("▶ 轨迹优化开始", lambda: ctl.send("start", "trajopt"), 0, 1)
    btn("▶ 智能方案开始", lambda: ctl.send("start", "smart"), 0, 2)

    def toggle_pause():
        ctl.paused = not ctl.paused
    pause_btn = btn("⏸ 暂停", toggle_pause, 1, 0, rowspan=2)
    btn("⌂ 回到原点", lambda: ctl.send("home"), 1, 1, rowspan=2)

    def set_speed(f_):
        ctl.speed = float(np.clip(ctl.speed * f_, SPEED_MIN, SPEED_MAX))
    btn("⏩ 加速", lambda: set_speed(SPEED_STEP), 1, 2)
    btn("⏪ 减速", lambda: set_speed(1 / SPEED_STEP), 2, 2)

    opt = ttk.Frame(f)
    opt.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(8, 2))
    ttk.Label(opt, text="取件次数").pack(side="left")
    picks = tk.IntVar(value=ctl.picks)
    ttk.Spinbox(opt, from_=1, to=10, width=4, textvariable=picks,
                command=lambda: setattr(ctl, "picks", picks.get())).pack(side="left", padx=(4, 12))
    ttk.Label(opt, text="料堆种子").pack(side="left")
    seed = tk.IntVar(value=ctl.seed)
    ttk.Spinbox(opt, from_=0, to=9999, width=6, textvariable=seed).pack(side="left", padx=4)
    ttk.Button(opt, text="换一堆料", command=lambda: ctl.send("newpile", seed.get())).pack(side="left", padx=4)

    status = ttk.Label(f, text="", justify="left", font=("Microsoft YaHei", 10))
    status.grid(row=4, column=0, columnspan=3, sticky="w", pady=(8, 4))
    logbox = tk.Text(f, width=58, height=12, font=("Microsoft YaHei", 9), state="disabled")
    logbox.grid(row=5, column=0, columnspan=3, sticky="nsew")
    for c in range(3):
        f.columnconfigure(c, weight=1)

    def poll():
        try:
            ctl.picks = max(1, int(picks.get()))
        except (tk.TclError, ValueError):
            pass
        st = ctl.status
        task = st["task"] if not ctl.paused else f"暂停（{st['task']}）"
        status.config(text=f"状态：{task}\n上次结果：{st['result']}\n取件：{st['pick'] or '-'}    当前动作：{st['seg'] or '-'}\n"
                           f"本次碰撞：{st['hits']}    电磁铁：{st['magnet']}    速度：{ctl.speed:.2f}x")
        pause_btn.config(text="▶ 继续" if ctl.paused else "⏸ 暂停")
        while not ctl.logs.empty():
            logbox.config(state="normal")
            logbox.insert("end", ctl.logs.get() + "\n")
            logbox.see("end")
            logbox.config(state="disabled")
        if ctl.quit or not ctl.thread.is_alive():
            root.destroy()
            return
        root.after(100, poll)

    def on_close():
        ctl.quit = True
        ctl.abort = True
        root.after(300, root.destroy)
    root.protocol("WM_DELETE_WINDOW", on_close)
    poll()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3, help="堆料随机种子")
    ap.add_argument("--picks", type=int, default=2, help="每次点击“开始”的取件次数")
    ap.add_argument("--speed", type=float, default=1.5, help="初始播放倍速")
    args = ap.parse_args()
    ctl = Controller(args.seed, args.picks, args.speed)
    ctl.thread.start()
    root = tk.Tk()
    build_panel(ctl, root)
    root.mainloop()
    ctl.quit = True
    ctl.thread.join(timeout=3)


if __name__ == "__main__":
    main()
