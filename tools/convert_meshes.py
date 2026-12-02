"""把官方 elite_robots_description 中 CS620 的网格转换为 MuJoCo 可用的格式（只需运行一次）。

    visual/*.dae   -> assets/cs620/visual/<link>_<k>.stl   （按材质颜色拆分，保留官方配色）
    collision/*.stl -> assets/cs620/collision/<link>_<k>.stl （CoACD 凸分解，MuJoCo 碰撞只支持凸体）

用法：.venv\Scripts\python tools\convert_meshes.py
"""
import json
import os

import numpy as np
import trimesh
import coacd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "Elite_Robots_CS_ROS2_Description-humble", "meshes", "cs620")
DST = os.path.join(ROOT, "assets", "cs620")
LINKS = ["base", "shoulder", "upperarm", "forearm", "wrist1", "wrist2", "wrist3"]


def main():
    os.makedirs(os.path.join(DST, "visual"), exist_ok=True)
    os.makedirs(os.path.join(DST, "collision"), exist_ok=True)
    manifest = {}
    for link in LINKS:
        sc = trimesh.load(os.path.join(SRC, "visual", f"{link}.dae"), force="scene")
        by_color = {}
        for node in sc.graph.nodes_geometry:
            T, gname = sc.graph[node]
            g = sc.geometry[gname].copy()
            g.apply_transform(T)
            try:
                rgb = tuple(np.round(np.asarray(g.visual.material.main_color[:3]) / 255.0, 2))
            except Exception:
                rgb = (0.8, 0.8, 0.8)
            by_color.setdefault(rgb, []).append(g)
        vis = []
        for k, (rgb, gs) in enumerate(by_color.items()):
            m = trimesh.util.concatenate(gs)
            fn = f"{link}_{k}.stl"
            m.export(os.path.join(DST, "visual", fn))
            vis.append({"file": fn, "rgb": [float(c) for c in rgb]})

        cm = trimesh.load(os.path.join(SRC, "collision", f"{link}.stl"), force="mesh")
        parts = coacd.run_coacd(coacd.Mesh(cm.vertices, cm.faces), threshold=0.06,
                                max_convex_hull=8, preprocess_resolution=40)
        col = []
        for k, (v, f) in enumerate(parts):
            h = trimesh.Trimesh(v, f).convex_hull
            fn = f"{link}_{k}.stl"
            h.export(os.path.join(DST, "collision", fn))
            col.append(fn)
        manifest[link] = {"visual": vis, "collision": col}
        print(f"{link}: 外观 {len(vis)} 个材质，碰撞凸包 {len(col)} 个")
    with open(os.path.join(DST, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)


if __name__ == "__main__":
    main()
