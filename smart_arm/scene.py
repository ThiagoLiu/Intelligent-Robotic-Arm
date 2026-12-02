"""虚拟场景：CS620（官方网格）+ 电磁铁 + 料框 + 货架 + 立柱 + 放料工位（工作台 + 周转箱）+ 随机散乱堆料。

碰撞分组（MuJoCo contype / conaffinity 位掩码）：
    机器人/夹爪   contype=1 conaffinity=0   -> 只与“环境”和“工件”碰撞，不做自碰撞
    环境(料框等)  contype=2 conaffinity=1   -> 与机器人、工件碰撞
    工件          contype=2 conaffinity=3   -> 与机器人、环境、其他工件碰撞
"""
import json
import os

import numpy as np
import mujoco

from . import config as C

ROBOT, GRIPPER, ENV, PART = 0, 1, 2, 3

ENV_RGBA = "0.55 0.58 0.62 1"
BIN_RGBA = "0.20 0.45 0.75 1"
SHELF_RGBA = "0.85 0.55 0.15 1"
FRAME_RGBA = "0.28 0.30 0.34 1"
TOTE_RGBA = "0.16 0.36 0.30 1"     # 墨绿色塑料周转箱
TOTE_RIM = "0.20 0.44 0.37 1"


def _box(name, pos, half, rgba, cls="env"):
    return (f'<geom name="{name}" class="{cls}" type="box" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" '
            f'size="{half[0]:.4f} {half[1]:.4f} {half[2]:.4f}" rgba="{rgba}"/>')


def _env_xml():
    g = []
    # 机器人底座（不参与碰撞）
    h = C.PEDESTAL_HEIGHT
    g.append(f'<geom name="pedestal" class="visual" type="box" pos="0 0 {h/2}" size="0.16 0.16 {h/2}" rgba="{ENV_RGBA}"/>')

    # 料框
    cx, cy = C.BIN_CENTER
    ix, iy = C.BIN_INNER / 2
    t, wh, ft = C.BIN_WALL_T, C.BIN_WALL_H, C.BIN_FLOOR_T
    bin_g = [
        _box("bin_floor", (0, 0, ft / 2), (ix + t, iy + t, ft / 2), BIN_RGBA),
        _box("bin_wall_xn", (-ix - t / 2, 0, wh / 2), (t / 2, iy + t, wh / 2), BIN_RGBA),
        _box("bin_wall_xp", (ix + t / 2, 0, wh / 2), (t / 2, iy + t, wh / 2), BIN_RGBA),
        _box("bin_wall_yn", (0, -iy - t / 2, wh / 2), (ix, t / 2, wh / 2), BIN_RGBA),
        _box("bin_wall_yp", (0, iy + t / 2, wh / 2), (ix, t / 2, wh / 2), BIN_RGBA),
    ]
    bin_body = f'<body name="bin" pos="{cx} {cy} 0">' + "".join(bin_g) + "</body>"

    # 货架：4 根立柱 + 2 层隔板，前沿悬在料框上方
    x0, x1 = C.SHELF_X
    sy = C.SHELF_Y
    top = C.SHELF_LEVELS[-1] + 0.05
    for i, (px, py) in enumerate([(x0 + 0.03, sy), (x0 + 0.03, -sy), (x1 - 0.03, sy), (x1 - 0.03, -sy)]):
        g.append(f'<geom name="shelf_post{i}" class="env" type="cylinder" pos="{px} {py} {top/2}" '
                 f'size="{C.SHELF_POST_R} {top/2}" rgba="{SHELF_RGBA}"/>')
    for i, z in enumerate(C.SHELF_LEVELS):
        g.append(_box(f"shelf_board{i}", ((x0 + x1) / 2, 0, z), ((x1 - x0) / 2, sy + 0.03, 0.015), SHELF_RGBA))

    # 立柱
    px, py = C.COLUMN_POS
    g.append(f'<geom name="column" class="env" type="cylinder" pos="{px} {py} {C.COLUMN_H/2}" '
             f'size="{C.COLUMN_R} {C.COLUMN_H/2}" rgba="{SHELF_RGBA}"/>')

    # 放料工位：钢制工作台（台面 + 4 条腿 + 下横撑）+ 塑料周转箱
    tx, ty = C.PLACE_TABLE_CENTER
    sx, sy2 = C.PLACE_TABLE_SIZE / 2
    th = C.PLACE_TABLE_H
    g.append(_box("place_table", (tx, ty, th - 0.015), (sx, sy2, 0.015), "0.66 0.68 0.70 1"))
    for i, (lx, ly) in enumerate([(sx - 0.03, sy2 - 0.03), (sx - 0.03, -sy2 + 0.03),
                                  (-sx + 0.03, sy2 - 0.03), (-sx + 0.03, -sy2 + 0.03)]):
        g.append(_box(f"place_table_leg{i}", (tx + lx, ty + ly, (th - 0.03) / 2), (0.02, 0.02, (th - 0.03) / 2),
                      FRAME_RGBA))
        g.append(f'<geom class="visual" type="cylinder" pos="{tx + lx} {ty + ly} 0.01" size="0.03 0.01" rgba="0.1 0.1 0.1 1"/>')
    for sgn in (-1, 1):
        g.append(_box(f"place_table_rail{sgn + 1}", (tx, ty + sgn * (sy2 - 0.03), 0.12), (sx - 0.05, 0.015, 0.015),
                      FRAME_RGBA))
    ix, iy = C.TOTE_INNER / 2
    t, wh, ft = C.TOTE_WALL_T, C.TOTE_WALL_H, C.TOTE_FLOOR_T
    lip = 0.012
    tote = [
        _box("tote_floor", (0, 0, ft / 2), (ix + t, iy + t, ft / 2), TOTE_RGBA),
        _box("tote_wall_xn", (-ix - t / 2, 0, ft + wh / 2), (t / 2, iy + t, wh / 2), TOTE_RGBA),
        _box("tote_wall_xp", (ix + t / 2, 0, ft + wh / 2), (t / 2, iy + t, wh / 2), TOTE_RGBA),
        _box("tote_wall_yn", (0, -iy - t / 2, ft + wh / 2), (ix, t / 2, wh / 2), TOTE_RGBA),
        _box("tote_wall_yp", (0, iy + t / 2, ft + wh / 2), (ix, t / 2, wh / 2), TOTE_RGBA),
    ]
    zt = ft + wh - 0.008
    for sgn in (-1, 1):   # 箱口翻边、外侧加强筋、短边把手孔（外观）
        tote.append(_box(f"tote_lip_x{sgn}", (sgn * (ix + t + lip / 2), 0, zt), (lip / 2, iy + t + lip, 0.008), TOTE_RIM, "visual"))
        tote.append(_box(f"tote_lip_y{sgn}", (0, sgn * (iy + t + lip / 2), zt), (ix + t, lip / 2, 0.008), TOTE_RIM, "visual"))
        tote.append(_box(f"tote_handle{sgn}", (sgn * (ix + t + 0.0005), 0, ft + wh - 0.045), (t / 2, 0.06, 0.018),
                         "0.06 0.07 0.08 1", "visual"))
        for k in (-1, 0, 1):
            tote.append(_box(f"tote_rib_y{sgn}{k}", (k * ix * 0.6, sgn * (iy + t + 0.003), ft + wh / 2),
                             (0.006, 0.003, wh / 2 - 0.01), TOTE_RIM, "visual"))
    g.append(f'<body name="tote" pos="{tx} {ty} {th}">' + "".join(tote) + "</body>")

    # 3D 相机（仅外观）
    g.append(f'<geom name="camera3d" class="visual" type="box" pos="{cx} {cy} 2.05" size="0.12 0.05 0.04" rgba="0.1 0.1 0.1 1"/>')
    return "".join(g) + bin_body


ASSET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "cs620")
# 官方网格文件名 -> 本模型中的 body
MESH_LINKS = {"base": "base_link", "shoulder": "shoulder_link", "upperarm": "upper_arm_link",
              "forearm": "forearm_link", "wrist1": "wrist_1_link", "wrist2": "wrist_2_link",
              "wrist3": "wrist_3_link"}


def _load_manifest():
    with open(os.path.join(ASSET_DIR, "manifest.json"), encoding="utf-8") as f:
        return json.load(f)


def _mesh_assets(man):
    out = []
    for link, item in man.items():
        for v in item["visual"]:
            out.append(f'<mesh name="v_{v["file"][:-4]}" file="visual/{v["file"]}"/>')
        for c in item["collision"]:
            out.append(f'<mesh name="c_{c[:-4]}" file="collision/{c}"/>')
    return "".join(out)


def _link_geoms(man, link):
    """官方外观网格（按原厂配色）+ 凸分解后的碰撞体（隐藏在第 3 组）。"""
    item = man[link]
    g = []
    for v in item["visual"]:
        r, gg, b = v["rgb"]
        g.append(f'<geom class="visual" type="mesh" mesh="v_{v["file"][:-4]}" rgba="{r} {gg} {b} 1" material="robot"/>')
    for c in item["collision"]:
        g.append(f'<geom class="robot" type="mesh" mesh="c_{c[:-4]}" group="3" rgba="0.2 0.6 1 0.3"/>')
    return "".join(g)


def _robot_xml(man):
    q = "0.70710678 0.70710678 0 0"
    qn = "0.70710678 -0.70710678 0 0"
    L = lambda k: _link_geoms(man, k)
    ah, mh = C.ADAPTER_H, C.MAGNET_H
    return f"""
<body name="base_link" pos="0 0 {C.PEDESTAL_HEIGHT}">
  {L("base")}
  <body name="shoulder_link" pos="0 0 {C.CS620_D1}">
    <joint name="shoulder_pan_joint" range="{C.JOINT_LIMITS[0,0]} {C.JOINT_LIMITS[0,1]}"/>
    {L("shoulder")}
    <body name="upper_arm_link" quat="{q}">
      <joint name="shoulder_lift_joint" range="{C.JOINT_LIMITS[1,0]} {C.JOINT_LIMITS[1,1]}"/>
      {L("upperarm")}
      <body name="forearm_link" pos="{C.CS620_A2} 0 0">
        <joint name="elbow_joint" range="{C.JOINT_LIMITS[2,0]} {C.JOINT_LIMITS[2,1]}"/>
        {L("forearm")}
        <body name="wrist_1_link" pos="{C.CS620_A3} 0 {C.CS620_D4}">
          <joint name="wrist_1_joint" range="{C.JOINT_LIMITS[3,0]} {C.JOINT_LIMITS[3,1]}"/>
          {L("wrist1")}
          <body name="wrist_2_link" pos="0 {-C.CS620_D5} 0" quat="{q}">
            <joint name="wrist_2_joint" range="{C.JOINT_LIMITS[4,0]} {C.JOINT_LIMITS[4,1]}"/>
            {L("wrist2")}
            <body name="wrist_3_link" pos="0 {C.CS620_D6} 0" quat="{qn}">
              <joint name="wrist_3_joint" range="{C.JOINT_LIMITS[5,0]} {C.JOINT_LIMITS[5,1]}"/>
              {L("wrist3")}
              <!-- 电磁铁末端：连接盘 + 线圈壳体 + 吸盘面 + 接线盒 -->
              <geom name="g_adapter" class="robot" type="cylinder" pos="0 0 {ah/2}" size="{C.ADAPTER_R} {ah/2}" material="adapter"/>
              <geom name="g_magnet" class="robot" type="cylinder" pos="0 0 {ah + mh/2}" size="{C.MAGNET_R} {mh/2}" material="magnet"/>
              <geom class="visual" type="cylinder" pos="0 0 {ah + mh - 0.004}" size="{C.MAGNET_R + 0.0005} 0.004" material="pole"/>
              <geom class="visual" type="cylinder" pos="0 0 {ah + mh - 0.004}" size="{C.MAGNET_R * 0.55} 0.0045" rgba="0.75 0.2 0.15 1"/>
              <geom name="g_jbox" class="robot" type="box" pos="{C.MAGNET_R + 0.012} 0 {ah + 0.025}" size="0.014 0.018 0.02" material="magnet"/>
              <site name="tcp" pos="0 0 {C.TCP_Z}" size="0.006" rgba="1 0 0 1"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </body>
</body>"""


def _part_xml(i):
    """钢制法兰座：底板 + 凸台（参与碰撞），孔和倒角只做外观。"""
    hx, hy, hz = C.PLATE_HALF
    bh = C.BOSS_H / 2
    plate_vol = 8 * hx * hy * hz
    boss_vol = np.pi * C.BOSS_R ** 2 * C.BOSS_H
    ztop = hz + C.BOSS_H
    holes = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = sx * C.BOLT_XY[0], sy * C.BOLT_XY[1]
            holes.append(f'<geom class="visual" type="cylinder" pos="{x} {y} 0" size="{C.BOLT_R} {hz + 0.0004}" material="hole"/>')
    return (f'<body name="part{i}" pos="{-5 - i * 0.3} 5 0.2"><freejoint name="part{i}_free"/>'
            f'<geom name="part{i}" class="part" type="box" size="{hx} {hy} {hz}" mass="{plate_vol * C.STEEL_DENSITY:.3f}" material="steel"/>'
            f'<geom name="part{i}_boss" class="part" type="cylinder" pos="0 0 {hz + bh}" size="{C.BOSS_R} {bh}" '
            f'mass="{boss_vol * C.STEEL_DENSITY:.3f}" material="steel_m"/>'
            f'<geom class="visual" type="cylinder" pos="0 0 {ztop - 0.002}" size="{C.BORE_R} 0.0025" material="hole"/>'
            f'<geom class="visual" type="cylinder" pos="0 0 {ztop}" size="{C.BOSS_R - 0.004} 0.0004" material="steel_face"/>'
            + "".join(holes) + '</body>')


def build_xml(n_parts=C.N_PARTS):
    man = _load_manifest()
    parts = "".join(_part_xml(i) for i in range(n_parts))
    return f"""
<mujoco model="cs620_bin_picking">
  <compiler angle="radian" autolimits="true" meshdir="{ASSET_DIR.replace(os.sep, '/')}"/>
  <option timestep="0.002" gravity="0 0 -9.81" cone="elliptic" impratio="5"/>
  <size memory="40M"/>
  <visual>
    <global offwidth="1600" offheight="1000" azimuth="-130" elevation="-28"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.92 0.92 0.92" rgb2="0.82 0.82 0.84" width="512" height="512"/>
    <texture type="skybox" builtin="gradient" rgb1="0.80 0.86 0.92" rgb2="0.97 0.97 0.98" width="512" height="3072"/>
    <material name="floor" texture="grid" texrepeat="8 8" reflectance="0.05"/>
    <material name="robot" specular="0.4" shininess="0.5"/>
    <material name="steel" rgba="0.60 0.62 0.66 1" specular="0.9" shininess="0.8" reflectance="0.15"/>
    <material name="steel_m" rgba="0.70 0.72 0.75 1" specular="1" shininess="0.9" reflectance="0.2"/>
    <material name="steel_face" rgba="0.80 0.82 0.85 1" specular="1" shininess="1"/>
    <material name="hole" rgba="0.12 0.12 0.13 1"/>
    <material name="adapter" rgba="0.55 0.57 0.60 1" specular="0.7" shininess="0.6"/>
    <material name="magnet" rgba="0.15 0.16 0.18 1" specular="0.3" shininess="0.3"/>
    <material name="pole" rgba="0.72 0.74 0.76 1" specular="1" shininess="0.9"/>
    {_mesh_assets(man)}
  </asset>
  <default>
    <joint axis="0 0 1" damping="5" armature="0.1"/>
    <default class="robot"><geom contype="1" conaffinity="0" margin="{C.QUERY_MARGIN}" gap="{C.QUERY_MARGIN}" density="800"/></default>
    <default class="env"><geom contype="2" conaffinity="1"/></default>
    <default class="part"><geom contype="2" conaffinity="3" margin="{C.QUERY_MARGIN}" gap="{C.QUERY_MARGIN}" friction="0.6 0.02 0.001"/></default>
    <default class="visual"><geom contype="0" conaffinity="0" mass="0"/></default>
  </default>
  <worldbody>
    <light pos="0.5 -0.5 3.5" dir="0 0 -1" directional="true" diffuse="0.6 0.6 0.6" castshadow="true"/>
    <light pos="-1.5 -2 2.5" dir="0.5 0.6 -0.6" directional="true" diffuse="0.25 0.25 0.25" castshadow="false"/>
    <geom name="floor" class="env" type="plane" size="4 4 0.05" material="floor"/>
    <camera name="overview" pos="2.75 -2.35 2.25" xyaxes="0.65 0.76 0 -0.38 0.33 0.86"/>
    <camera name="side" pos="0.9 -2.9 1.3" xyaxes="1 0 0 0 0.25 0.97"/>
    {_env_xml()}
    {_robot_xml(man)}
    {parts}
  </worldbody>
</mujoco>"""


class Scene:
    """封装 MuJoCo 模型/数据，提供机器人关节、工件位姿、堆料生成等操作。"""

    def __init__(self, n_parts=C.N_PARTS):
        self.n_parts = n_parts
        self.model = mujoco.MjModel.from_xml_string(build_xml(n_parts))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.joint_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in C.JOINT_NAMES]
        self.qadr = np.array([m.jnt_qposadr[j] for j in self.joint_ids])
        self.dadr = np.array([m.jnt_dofadr[j] for j in self.joint_ids])
        self.tcp_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.part_body = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"part{i}") for i in range(n_parts)])
        self.part_qadr = np.array([m.jnt_qposadr[m.body_jntadr[b]] for b in self.part_body])
        self.part_dadr = np.array([m.jnt_dofadr[m.body_jntadr[b]] for b in self.part_body])

        # 几何体分类
        robot_root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.geom_cat = np.full(m.ngeom, -1, dtype=int)
        self.geom_part = np.full(m.ngeom, -1, dtype=int)
        for gi in range(m.ngeom):
            if m.geom_contype[gi] == 0 and m.geom_conaffinity[gi] == 0:
                continue  # 纯外观
            b = m.geom_bodyid[gi]
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gi) or ""
            if self._is_descendant(b, robot_root):
                self.geom_cat[gi] = GRIPPER if name.startswith("g_") else ROBOT
            elif b in self.part_body:
                self.geom_cat[gi] = PART
                self.geom_part[gi] = int(np.where(self.part_body == b)[0][0])
            else:
                self.geom_cat[gi] = ENV
        self.active = np.ones(n_parts, dtype=bool)   # 是否仍在料框中
        self.n_placed = 0                            # 已放进周转箱的工件数
        self.set_q(C.HOME_Q)

    def _is_descendant(self, b, root):
        m = self.model
        while b > 0:
            if b == root:
                return True
            b = m.body_parentid[b]
        return False

    def geom_label(self, gi):
        name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gi)
        if name:
            return name
        return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[gi]) or f"geom{gi}"

    # ------------------------------------------------------------------ 机器人
    def set_q(self, q):
        self.data.qpos[self.qadr] = q
        self.data.qvel[self.dadr] = 0

    def get_q(self):
        return self.data.qpos[self.qadr].copy()

    def forward(self):
        mujoco.mj_kinematics(self.model, self.data)

    def tcp_pose(self, q=None):
        if q is not None:
            self.set_q(q)
            self.forward()
        d = self.data
        return d.site_xpos[self.tcp_site].copy(), d.site_xmat[self.tcp_site].reshape(3, 3).copy()

    # ------------------------------------------------------------------ 工件
    def part_pose(self, i):
        a = self.part_qadr[i]
        pos = self.data.qpos[a:a + 3].copy()
        quat = self.data.qpos[a + 3:a + 7].copy()
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, quat)
        return pos, R.reshape(3, 3)

    def set_part_pose(self, i, pos, R):
        a = self.part_qadr[i]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.asarray(R, float).reshape(9))
        self.data.qpos[a:a + 3] = pos
        self.data.qpos[a + 3:a + 7] = quat
        self.data.qvel[self.part_dadr[i]:self.part_dadr[i] + 6] = 0

    def place_in_tote(self, i):
        """电磁铁断电：工件落到周转箱底（摆正为平放，保持当前的 xy 和朝向），之后不再参与取件。"""
        p, R = self.part_pose(i)
        layer = self.n_placed // len(C.TOTE_SLOTS)
        yaw = np.arctan2(R[1, 0], R[0, 0])
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
        hz = C.PLATE_HALF[2]
        if R[2, 2] >= 0:          # 凸台朝上：底板贴箱底
            Rn, z = Rz, hz
        else:                     # 底板朝上：凸台着地
            Rn, z = Rz @ np.diag([1.0, -1.0, -1.0]), hz + C.BOSS_H
        self.set_part_pose(i, np.array([p[0], p[1], C.TOTE_FLOOR_Z + layer * C.TOTE_LAYER_H + z]), Rn)
        self.active[i] = False
        self.n_placed += 1

    def tote_slot(self):
        """下一个放料格位的世界坐标 xy 和箱底高度。"""
        k = self.n_placed
        sx, sy = C.TOTE_SLOTS[k % len(C.TOTE_SLOTS)]
        z = C.TOTE_FLOOR_Z + (k // len(C.TOTE_SLOTS)) * C.TOTE_LAYER_H
        return np.array([C.PLACE_TABLE_CENTER[0] + sx, C.PLACE_TABLE_CENTER[1] + sy]), z

    def in_bin(self, i):
        """工件是否真的在料框里（相机只拍料框，框外的东西视觉看不到）。"""
        p, _ = self.part_pose(i)
        ix, iy = C.BIN_INNER / 2
        return (abs(p[0] - C.BIN_CENTER[0]) <= ix and abs(p[1] - C.BIN_CENTER[1]) <= iy
                and p[2] < C.BIN_WALL_H + 0.10)

    def park_part(self, i):
        """把工件移出场景（已被取走）。"""
        self.set_part_pose(i, np.array([-5.0 - 0.3 * i, 5.0, 0.2]), np.eye(3))
        self.active[i] = False

    # ------------------------------------------------------------------ 堆料
    def generate_pile(self, seed, n=None):
        """让工件从料框上方随机掉落，物理仿真到静止，形成散乱料况。"""
        rng = np.random.default_rng(seed)
        n = self.n_parts if n is None else n
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        self.active[:] = False
        self.n_placed = 0
        for i in range(self.n_parts):
            self.park_part(i)
        # 分层网格投放（每层 3x2 个位置 + 随机扰动），避免初始互相穿透
        slots = [(sx, sy) for sx in (-0.17, 0.0, 0.17) for sy in (-0.11, 0.11)]
        for i in range(n):
            layer, k = divmod(i, len(slots))
            if k == 0:
                order = rng.permutation(len(slots))
            sx, sy = slots[order[k]]
            pos = np.array([C.BIN_CENTER[0] + sx + rng.uniform(-0.04, 0.04),
                            C.BIN_CENTER[1] + sy + rng.uniform(-0.03, 0.03),
                            0.12 + 0.14 * layer + rng.uniform(0, 0.03)])
            quat = rng.normal(size=4)
            quat /= np.linalg.norm(quat)
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, quat)
            self.set_part_pose(i, pos, R.reshape(3, 3))
            self.active[i] = True
        q_home = C.HOME_Q.copy()
        for step in range(3000):
            self.set_q(q_home)
            mujoco.mj_step(m, d)
            if step > 600 and step % 100 == 0 and np.abs(d.qvel[self.part_dadr[0]:]).max() < 1e-3:
                break
        # 掉出料框的工件视为无效
        for i in range(n):
            p, _ = self.part_pose(i)
            if abs(p[0] - C.BIN_CENTER[0]) > C.BIN_INNER[0] / 2 or abs(p[1] - C.BIN_CENTER[1]) > C.BIN_INNER[1] / 2:
                self.park_part(i)
        d.qvel[:] = 0
        self.set_q(q_home)
        mujoco.mj_forward(m, d)

    def snapshot(self):
        return self.data.qpos.copy(), self.active.copy(), self.n_placed

    def restore(self, snap):
        qpos, active, self.n_placed = snap
        self.data.qpos[:] = qpos
        self.data.qvel[:] = 0
        self.active[:] = active
        mujoco.mj_forward(self.model, self.data)
