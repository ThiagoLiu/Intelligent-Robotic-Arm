"""交互演示：同一堆料，先看“普通机械臂”（红色轨迹），再看“智能机械臂”（绿色轨迹）。

用法：
    .venv\\Scripts\\python run_demo.py                 # 默认随机种子 3，普通和智能各取 2 次
    .venv\\Scripts\\python run_demo.py --seed 7 --picks 3 --speed 2
    .venv\\Scripts\\python run_demo.py --mode smart     # 只看智能方案
    .venv\\Scripts\\python run_demo.py --mode all       # 普通(红) / 轨迹优化(橙，同一吸附点) / 智能(绿)

3D 窗口操作：鼠标左键旋转、右键平移、滚轮缩放；空格键 暂停/继续。
图例：红线=普通机械臂 TCP 轨迹，红球=发生碰撞的位置；绿线=智能机械臂 TCP 轨迹；
      金色箭头=选中的吸附点，绿色箭头=可行候选，暗红箭头=被淘汰的候选。
"""
import argparse
import sys
import time

import mujoco
import mujoco.viewer

from smart_arm import config as C
from smart_arm.scene import Scene
from smart_arm.planner import BaselinePlanner, TrajOptPlanner, SmartPlanner
from smart_arm.collision import CollisionChecker
from smart_arm.visualizer import (Overlay, animate, default_camera, RED, GREEN, RED_DIM, SEG_EN)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3, help="堆料随机种子（同一种子=同一堆料）")
    ap.add_argument("--picks", type=int, default=2, help="每种方案取件次数")
    ap.add_argument("--speed", type=float, default=1.5, help="播放倍速")
    ap.add_argument("--mode", choices=["both", "all", "baseline", "trajopt", "smart"], default="both",
                    help="both=普通+智能；all=普通+轨迹优化+智能")
    ap.add_argument("--auto-close", action="store_true", help="播放完自动关闭窗口")
    args = ap.parse_args()

    scene = Scene()
    scene.generate_pile(args.seed)
    snap = scene.snapshot()
    print(f"堆料种子 {args.seed}：料框内共 {int(scene.active.sum())} 个工件")

    state = {"paused": False}

    def key_cb(key):
        if key == 32:
            state["paused"] = not state["paused"]

    main_ov, cand_ov = Overlay(), Overlay()
    judge = CollisionChecker(scene)       # 播放时用“看得到一切”的检测器判定碰撞
    with mujoco.viewer.launch_passive(scene.model, scene.data, key_callback=key_cb,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        cam = default_camera()
        viewer.cam.lookat[:] = cam.lookat
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = cam.distance, cam.azimuth, cam.elevation
        viewer.sync()
        time.sleep(1.0)

        def run(planner, label, color):
            scene.restore(snap)
            totals = {"hits": 0, "ok": 0}
            for k in range(args.picks):
                if not viewer.is_running():
                    return totals
                viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                  f"{label}\npick {k + 1}/{args.picks}", "planning..."))
                viewer.sync()
                res = planner.plan_pick(C.HOME_Q.copy())
                cand_ov.clear()
                cand_ov.add_candidates(res.candidates)
                if not res.success:
                    print(f"  [{planner.name}] 第{k + 1}次：失败 —— {res.reason}")
                    if res.part >= 0:
                        scene.park_part(res.part)
                    if res.part < 0:          # 料框已空 / 没有任何可行抓取
                        break
                    continue

                def status(seg, hits, k=k, res=res):
                    n_ok = sum(c.status == "ok" for c in res.candidates)
                    right = f"{SEG_EN.get(seg.name, seg.name)}\ncollisions: {hits}"
                    if res.candidates:
                        right += f"\ncandidates ok/total: {n_ok}/{len(res.candidates)}"
                    right += "\nmagnet: " + ("HOLDING" if seg.attached is not None else ("MISSED" if not res.grip_ok else "off"))
                    return [(None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                             f"{label}\npick {k + 1}/{args.picks}\nsegment", right)]

                hits = animate(viewer, scene, judge, res, [main_ov, cand_ov], color, args.speed,
                               status=status, paused=lambda: state["paused"])
                totals["hits"] += hits
                totals["ok"] += int(hits == 0 and res.grip_ok)
                totals["miss"] = totals.get("miss", 0) + int(not res.grip_ok)
                rej = {}
                for c in res.candidates:
                    if c.status != "ok":
                        rej[c.reason] = rej.get(c.reason, 0) + 1
                extra = f"，候选 {len(res.candidates)} 个，淘汰原因 {rej}" if res.candidates else ""
                grip = "吸住" if res.grip_ok else "没吸住（工件留在料框）"
                print(f"  [{planner.name}] 第{k + 1}次：工件 part{res.part}，{grip}（{res.grip_info}），碰撞 {hits} 次，"
                      f"规划耗时 {res.plan_time:.2f}s{extra}")
                if res.note:
                    print(f"      {res.note}")
            return totals

        summary = {}
        plan = []
        if args.mode in ("both", "all", "baseline"):
            plan.append(("普通机械臂（红色轨迹）", BaselinePlanner(scene, args.seed), "BASELINE (taught points + vision 6D pose)", RED, RED_DIM))
        if args.mode in ("all", "trajopt"):
            plan.append(("轨迹优化（橙色轨迹，吸附点同普通机械臂）", TrajOptPlanner(scene, args.seed),
                         "TRAJ-OPT (same pick point, optimized path)", (1.0, 0.6, 0.1, 1.0), (1.0, 0.6, 0.1, 0.5)))
        if args.mode in ("both", "all", "smart"):
            plan.append(("智能机械臂（绿色轨迹）", SmartPlanner(scene, args.seed, evaluate_all=True),
                         "SMART (perception + planning)", GREEN, GREEN))
        for title, planner, label, color, dim in plan:
            if not viewer.is_running():
                break
            print(f"== {title} ==")
            n0 = len(main_ov.lines)
            summary[planner.name] = run(planner, label, color)
            for i in range(n0, len(main_ov.lines)):        # 轨迹变淡，保留做对比
                pts, _, w = main_ov.lines[i]
                main_ov.lines[i] = (pts, dim, w)
            time.sleep(1.0)
        cand_ov.clear()
        print("== 汇总 ==")
        for k, v in summary.items():
            print(f"  {k}：吸住且无碰撞 {v['ok']}/{args.picks} 次，没吸住 {v.get('miss', 0)} 次，碰撞总数 {v['hits']}")
        en = {"普通机械臂": "BASELINE", "轨迹优化": "TRAJ-OPT", "智能机械臂": "SMART"}
        lines = [f"{en[k]}: clean picks {v['ok']}/{args.picks}, missed {v.get('miss', 0)}, collisions {v['hits']}"
                 for k, v in summary.items()]
        print("关闭 3D 窗口即可退出。")
        t_end, shown = time.time(), False
        while viewer.is_running() and not (args.auto_close and time.time() - t_end > 2):
            with viewer.lock():
                viewer.user_scn.ngeom = 0
                main_ov.draw(viewer.user_scn)
            if not shown:
                shown = True
                viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, "RESULT", "\n".join(lines)))
            viewer.sync()
            time.sleep(0.05)


if __name__ == "__main__":
    main()
