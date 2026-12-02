"""运动学：基于 MuJoCo 雅可比的阻尼最小二乘逆解（DLS-IK），多初值求解。"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

from . import config as C


def rot_error(R_target, R_cur):
    """姿态误差（旋转向量）。用解析式计算，比 scipy 快一个数量级；接近 180° 时退回 scipy。"""
    R = R_target @ R_cur.T
    w = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = np.linalg.norm(w)
    c = 0.5 * (R[0, 0] + R[1, 1] + R[2, 2] - 1.0)
    if s < 1e-9:
        if c > 0:
            return w
        return Rotation.from_matrix(R).as_rotvec()
    if c < -0.99:
        return Rotation.from_matrix(R).as_rotvec()
    return w * (np.arctan2(s, c) / s)


class IKSolver:
    def __init__(self, scene):
        self.s = scene
        self.jacp = np.zeros((3, scene.model.nv))
        self.jacr = np.zeros((3, scene.model.nv))

    def fk(self, q):
        return self.s.tcp_pose(q)

    def _solve_from(self, pos, R, q0, iters=150, tol_p=5e-4, tol_r=2e-3):
        s, m, d = self.s, self.s.model, self.s.data
        q = q0.copy()
        lo, hi = C.PLAN_LIMITS[:, 0], C.PLAN_LIMITS[:, 1]
        for _ in range(iters):
            s.set_q(q)
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            p_cur = d.site_xpos[s.tcp_site]
            R_cur = d.site_xmat[s.tcp_site].reshape(3, 3)
            ep = pos - p_cur
            er = rot_error(R, R_cur)
            if np.linalg.norm(ep) < tol_p and np.linalg.norm(er) < tol_r:
                return q
            mujoco.mj_jacSite(m, d, self.jacp, self.jacr, s.tcp_site)
            J = np.vstack([self.jacp[:, s.dadr], self.jacr[:, s.dadr]])
            e = np.concatenate([ep, er])
            lam = 0.05
            dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e)
            n = np.abs(dq).max()
            if n > 0.3:
                dq *= 0.3 / n
            q = np.clip(q + dq, lo, hi)
        return None

    def solve(self, pos, R, q_ref, n_random=6, rng=None):
        """多初值求逆解，返回与参考姿态最接近的解；无解返回 None。"""
        rng = rng or np.random.default_rng(0)
        seeds = [np.asarray(q_ref, float), C.HOME_Q.copy()]
        for _ in range(n_random):
            seeds.append(q_ref + rng.normal(scale=0.6, size=6))
        best, best_cost = None, np.inf
        for q0 in seeds:
            q0 = np.clip(q0, C.PLAN_LIMITS[:, 0], C.PLAN_LIMITS[:, 1])
            q = self._solve_from(pos, R, q0)
            if q is None:
                continue
            cost = np.sum(((q - q_ref) * np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.3])) ** 2)
            if cost < best_cost:
                best, best_cost = q, cost
            if best_cost < 0.05:
                break
        return best

    def solve_all(self, pos, R, q_ref, n_random=10, rng=None, min_diff=0.4):
        """多初值求逆解，返回所有互不相同的解（不同的肘部/手腕构型），按离参考姿态由近到远排序。"""
        rng = rng or np.random.default_rng(0)
        q_ref = np.asarray(q_ref, float)
        seeds = [q_ref, C.HOME_Q.copy()]
        for flip in ([1, 1, -1, 1, 1, 1], [1, 1, 1, 1, -1, 1], [1, 1, -1, 1, -1, 1]):   # 肘部/手腕翻转
            seeds.append(q_ref * np.array(flip))
        for _ in range(n_random):
            seeds.append(q_ref + rng.normal(scale=1.0, size=6))
        sols = []
        for q0 in seeds:
            q = self._solve_from(pos, R, np.clip(q0, C.PLAN_LIMITS[:, 0], C.PLAN_LIMITS[:, 1]))
            if q is not None and all(np.abs(q - o).max() > min_diff for o in sols):
                sols.append(q)
        w = np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.3])
        sols.sort(key=lambda q: np.sum(((q - q_ref) * w) ** 2))
        return sols

    def solve_near(self, pos, R, q_prev):
        """连续路径用：只从上一个解出发求解，保证关节连续。"""
        return self._solve_from(pos, R, q_prev, iters=60)
