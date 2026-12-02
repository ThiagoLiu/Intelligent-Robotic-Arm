"""碰撞检测：基于 MuJoCo 碰撞管线，支持“附着工件”、忽略目标工件等规则。"""
import numpy as np
import mujoco

from . import config as C
from .scene import ROBOT, GRIPPER, ENV, PART


class Attached:
    """被电磁铁吸住的工件：记录工件相对 TCP 的位姿，以及原始位置（用于“拖离料堆”判断）。"""

    def __init__(self, part, T_tcp_part, origin):
        self.part = part
        self.T = T_tcp_part          # (R 3x3, p 3)
        self.origin = origin


class CollisionChecker:
    def __init__(self, scene, see_parts=True):
        self.s = scene
        self.n_checks = 0
        self.see_parts = see_parts      # False：只认识固定障碍物（料框/货架/立柱），看不到料堆

    # ------------------------------------------------------------------
    def apply(self, q, attached=None):
        """设置关节角（以及附着工件位姿），更新运动学。"""
        s = self.s
        s.set_q(q)
        mujoco.mj_kinematics(s.model, s.data)
        if attached is not None:
            p_t = s.data.site_xpos[s.tcp_site]
            R_t = s.data.site_xmat[s.tcp_site].reshape(3, 3)
            R_rel, p_rel = attached.T
            s.set_part_pose(attached.part, p_t + R_t @ p_rel, R_t @ R_rel)
            mujoco.mj_kinematics(s.model, s.data)

    def contacts(self, q, attached=None, ignore_part=None):
        """返回 [(dist, geom_a, geom_b, pos)]：机器人/附着工件 与 环境/工件 之间、距离小于查询距离的接触。"""
        s, m, d = self.s, self.s.model, self.s.data
        self.apply(q, attached)
        mujoco.mj_collision(m, d)
        self.n_checks += 1
        if d.ncon == 0:
            return []
        att = attached.part if attached is not None else -1
        cat, gpart = s.geom_cat, s.geom_part
        con = d.contact
        g1 = np.array(con.geom1[:d.ncon])
        g2 = np.array(con.geom2[:d.ncon])
        dist = np.array(con.dist[:d.ncon])
        mov = (cat == ROBOT) | (cat == GRIPPER)
        if att >= 0:
            mov = mov.copy()
            mov[gpart == att] = True
        m1, m2 = mov[g1], mov[g2]
        keep = m1 != m2                                   # 只要“运动侧-静止侧”的接触
        a = np.where(m1, g1, g2)                          # 运动侧
        b = np.where(m1, g2, g1)                          # 静止侧
        pb = gpart[b]
        keep &= ~((cat[b] == PART) & ~s.active[np.maximum(pb, 0)])
        if not self.see_parts:
            keep &= cat[b] != PART
        if ignore_part is not None:                       # 电磁铁贴上目标工件是正常的（浮动补偿内的压入也算）
            keep &= ~((pb == ignore_part) & (cat[a] == GRIPPER) & (dist > -C.TARGET_PEN_TOL))
        if att >= 0:
            p, _ = s.part_pose(att)
            if np.linalg.norm(p - attached.origin) < C.DRAG_IGNORE_DIST:
                keep &= ~((gpart[a] == att) & (cat[b] == PART))   # 刚提起时与料堆的接触
        idx = np.nonzero(keep)[0]
        return [(dist[k], a[k], b[k], con.pos[k].copy()) for k in idx]

    def min_dist(self, q, attached=None, ignore_part=None):
        cs = self.contacts(q, attached, ignore_part)
        return min([c[0] for c in cs], default=C.QUERY_MARGIN)

    def is_free(self, q, attached=None, ignore_part=None, margin=C.SAFETY_MARGIN):
        return self.min_dist(q, attached, ignore_part) >= margin

    def segment_free(self, qa, qb, attached=None, ignore_part=None, margin=C.SAFETY_MARGIN, res=0.03):
        n = max(2, int(np.ceil(np.abs(qb - qa).max() / res)) + 1)
        for t in np.linspace(0, 1, n)[1:]:
            if not self.is_free(qa + t * (qb - qa), attached, ignore_part, margin):
                return False
        return True
