"""批量对比实验（无窗口）：多组随机堆料，普通机械臂 / 轨迹优化（同一吸附点）/ 智能机械臂（电磁铁吸取机加件），输出 CSV、统计图和轨迹对比截图。

用法：
    .venv\\Scripts\\python run_experiment.py                  # 默认 5 组堆料，每组各取 2 次
    .venv\\Scripts\\python run_experiment.py --trials 20 --picks 5
结果保存在 results\\ 目录。
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

from smart_arm import config as C
from smart_arm.scene import Scene
from smart_arm.planner import BaselinePlanner, TrajOptPlanner, SmartPlanner, evaluate_execution, time_parameterize
from smart_arm.collision import CollisionChecker
from smart_arm.visualizer import Overlay, render_image, tcp_polyline, RED, GREEN

ORANGE = (1.0, 0.6, 0.1, 1.0)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

METHODS = [("baseline", "普通机械臂", "#d9534f"), ("trajopt", "轨迹优化(同一吸附点)", "#f0ad4e"),
           ("smart", "智能机械臂", "#2e9d55")]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def run_sequence(scene, planner, picks):
    judge = CollisionChecker(scene)          # 统一的“裁判”：看得到所有物体
    rows = []
    for k in range(picks):
        res = planner.plan_pick(C.HOME_Q.copy())
        row = dict(pick=k + 1, part=res.part, planned=res.success, reason=res.reason,
                   plan_time=res.plan_time, collisions=0, obstacles="", clean=False, grip_ok=False,
                   grip_info=res.grip_info, note=res.note,
                   min_clearance_mm=np.nan, path_len=np.nan, motion_time=np.nan,
                   n_candidates=len(res.candidates),
                   n_feasible=sum(c.status == "ok" for c in res.candidates))
        if res.success:
            evaluate_execution(scene, judge, res)      # 内部会把工件放进周转箱
            row.update(collisions=len(res.collisions),
                       obstacles=";".join(sorted({e[2] for e in res.collisions})),
                       grip_ok=res.grip_ok,
                       clean=len(res.collisions) == 0 and res.grip_ok,
                       min_clearance_mm=res.min_clearance * 1000,
                       path_len=res.path_len, motion_time=res.motion_time)
        elif res.part >= 0:
            scene.park_part(res.part)
        else:
            rows.append(row)
            break
        rows.append(row)
    return rows


def snapshot_compare(seed, path):
    """同一堆料，第一抓：红=普通机械臂，橙=轨迹优化（同一吸附点），绿=智能机械臂，叠在一张图里。"""
    scene = Scene()
    scene.generate_pile(seed)
    snap = scene.snapshot()
    ov = Overlay()
    b = BaselinePlanner(scene, seed)
    rb = b.plan_pick(C.HOME_Q.copy())
    if rb.success:
        pts, hits = tcp_polyline(scene, b.cc, rb)
        ov.lines.append((list(pts), RED, 0.007))
        for h in hits:
            ov.add_sphere(h, 0.03, RED)
    scene.restore(snap)
    t = TrajOptPlanner(scene, seed, allow_regrasp=False)
    rt = t.plan_pick(C.HOME_Q.copy())
    if rt.success:
        pts, _ = tcp_polyline(scene, t.cc, rt)
        ov.lines.append((list(pts), ORANGE, 0.007))
    scene.restore(snap)
    s = SmartPlanner(scene, seed, evaluate_all=True)
    rs = s.plan_pick(C.HOME_Q.copy())
    ov.add_candidates(rs.candidates)
    if rs.success:
        pts, _ = tcp_polyline(scene, s.cc, rs)
        ov.lines.append((list(pts), GREEN, 0.007))
    scene.restore(snap)
    scene.set_q(C.HOME_Q)
    render_image(scene, ov, path)
    # 料框特写：看清同一吸附点下，普通（红）直线斜插进去碰撞，轨迹优化（橙）绕开框壁
    import mujoco
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [*C.BIN_CENTER, 0.30]
    cam.distance, cam.azimuth, cam.elevation = 1.3, -90, -58
    ov_bin = Overlay()
    ov_bin.lines = [l for l in ov.lines]
    ov_bin.spheres = list(ov.spheres)
    render_image(scene, ov_bin, path.replace(".png", "_bin.png"), cam=cam)
    return rb, rs


def plot_summary(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    methods = METHODS
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))

    def sel(m):
        return [r for r in rows if r["method"] == m]

    # 1 成功取件且无碰撞 / 吸附失败
    ax = axes[0]
    xx = np.arange(len(methods))
    ok = [100 * np.mean([r["clean"] for r in sel(m)]) if sel(m) else 0 for m, *_ in methods]
    hit = [100 * np.mean([r["collisions"] > 0 for r in sel(m)]) if sel(m) else 0 for m, *_ in methods]
    gu = [100 * np.mean([not r["planned"] for r in sel(m)]) if sel(m) else 0 for m, *_ in methods]
    w = 0.27
    ax.bar(xx - w, ok, w, color=[c for *_, c in methods], label="吸住且无碰撞")
    ax.bar(xx, hit, w, color="#7a1f1f", label="发生碰撞")
    ax.bar(xx + w, gu, w, color="#999999", label="放弃（无安全方案）")
    for i in range(len(methods)):
        for dx, v in ((-w, ok[i]), (0, hit[i]), (w, gu[i])):
            ax.text(i + dx, v + 1, f"{v:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(xx, [n for _, n, _ in methods])
    ax.legend(fontsize=8)
    ax.set_ylim(0, 115); ax.set_title("每次取件结果")

    # 2 平均每次抓取碰撞数
    ax = axes[1]
    vals = [np.mean([r["collisions"] for r in sel(m)]) if sel(m) else 0 for m, *_ in methods]
    ax.bar([n for _, n, _ in methods], vals, color=[c for *_, c in methods])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center")
    ax.set_title("平均每次取件碰撞次数")

    # 3 碰撞对象（示教路径不会碰，碰撞都发生在料框里）
    ax = axes[2]
    names = ["料框壁", "相邻工件", "其他"]
    yy = np.arange(len(names))
    shown = [m for m in methods if any(r["collisions"] for r in sel(m[0]))] or methods[:1]
    h = 0.8 / len(shown)
    for mi, (m, name, col) in enumerate(shown):
        cats = dict.fromkeys(names, 0)
        for r in sel(m):
            for o in filter(None, r["obstacles"].split(";")):
                cats["料框壁" if o.startswith("bin") else "相邻工件" if o.startswith("part") else "其他"] += 1
        ax.bar(yy + (mi - (len(shown) - 1) / 2) * h, list(cats.values()), h, color=col, label=name)
    ax.set_xticks(yy, names)
    ax.legend(fontsize=8)
    ax.set_title("碰到了什么（次数；没列出的方案为 0）")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def plot_joint_curves(seed, path):
    """智能方案一次取件的六轴关节角曲线。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    scene = Scene()
    scene.generate_pile(seed)
    s = SmartPlanner(scene, seed)
    res = s.plan_pick(C.HOME_Q.copy())
    if not res.success:
        return
    fig, ax = plt.subplots(figsize=(11, 4))
    t0, bounds = 0.0, []
    allq = []
    for seg in res.segments:
        q = time_parameterize(seg.qs)
        allq.append(q)
        bounds.append((t0, seg.name))
        t0 += len(q) * 0.02
    Q = np.vstack(allq)
    t = np.arange(len(Q)) * 0.02
    for j in range(6):
        ax.plot(t, np.rad2deg(Q[:, j]), label=f"J{j + 1}")
    for tb, name in bounds:
        ax.axvline(tb, color="gray", lw=0.6, ls=":")
        ax.text(tb + 0.05, ax.get_ylim()[1] * 0.95, name, fontsize=7, rotation=90, va="top")
    ax.set_xlabel("时间 (s)"); ax.set_ylabel("关节角 (°)")
    ax.set_title("智能机械臂一次取件的关节轨迹")
    ax.legend(ncol=6, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=5, help="堆料组数")
    ap.add_argument("--picks", type=int, default=2, help="每组每种方案取件次数")
    ap.add_argument("--seed0", type=int, default=100)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    rows = []
    t_start = time.time()
    for t in range(args.trials):
        seed = args.seed0 + t
        scene = Scene()
        scene.generate_pile(seed)
        snap = scene.snapshot()
        for method, planner in (("baseline", BaselinePlanner(scene, seed)), ("trajopt", TrajOptPlanner(scene, seed, allow_regrasp=False)),
                                ("smart", SmartPlanner(scene, seed))):
            scene.restore(snap)
            for r in run_sequence(scene, planner, args.picks):
                r.update(method=method, seed=seed)
                rows.append(r)
        parts = []
        for m, name, _ in METHODS:
            rs = [r for r in rows if r["seed"] == seed and r["method"] == m]
            parts.append(f"{name} 成功 {sum(r['clean'] for r in rs)}/{len(rs)} 碰撞 {sum(r['collisions'] for r in rs)} "
                         f"没吸住 {sum(r['planned'] and not r['grip_ok'] for r in rs)}")
        print(f"[{t + 1}/{args.trials}] 种子 {seed}：" + " | ".join(parts))

    keys = ["method", "seed", "pick", "part", "planned", "grip_ok", "grip_info", "clean", "collisions", "obstacles", "reason", "note",
            "plan_time", "min_clearance_mm", "path_len", "motion_time", "n_candidates", "n_feasible"]
    with open(os.path.join(OUT, "experiment.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print("\n================ 汇总 ================")
    for m, name, _ in METHODS:
        rs = [r for r in rows if r["method"] == m]
        done = [r for r in rs if r["planned"]]
        print(f"{name}: 取件尝试 {len(rs)} 次 | 吸住且无碰撞 {sum(r['clean'] for r in rs)} 次 "
              f"({100 * np.mean([r['clean'] for r in rs]):.0f}%) | 没吸住 {sum(r['planned'] and not r['grip_ok'] for r in rs)} 次 | "
              f"碰撞总数 {sum(r['collisions'] for r in rs)} | "
              f"平均路径 {np.nanmean([r['path_len'] for r in done]):.2f} m | "
              f"平均运动时间 {np.nanmean([r['motion_time'] for r in done]):.1f} s | "
              f"平均规划 {np.mean([r['plan_time'] for r in rs]):.2f} s")
    for m, name, _ in METHODS:
        gave_up = [r for r in rows if r["method"] == m and not r["planned"] and r["reason"] != "料框已空"]
        if gave_up:
            print(f"{name}主动放弃 {len(gave_up)} 次（没有不碰撞的方案，交给换点/拨料/人工，而不是硬撞）")

    plot_summary(rows, os.path.join(OUT, "comparison.png"))
    snapshot_compare(args.seed0, os.path.join(OUT, f"trajectory_seed{args.seed0}.png"))
    plot_joint_curves(args.seed0, os.path.join(OUT, "joint_curves.png"))
    print(f"\n结果已保存到 {OUT}（experiment.csv / comparison.png / trajectory_seed{args.seed0}.png / joint_curves.png）"
          f"，总耗时 {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
