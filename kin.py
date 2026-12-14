"""공식 SO-101 모델로 정기구학/역기구학 (실물 팔 좌표 = 모델 좌표, 받침 바닥 중심이 원점, 앞 +x, 왼쪽 +y)."""
import os
from pathlib import Path

import mujoco
import numpy as np

import paths

M = mujoco.MjModel.from_xml_path(paths.MODEL_XML)
D = mujoco.MjData(M)
SITE = M.site("gripperframe").id
LO, HI = M.jnt_range[:5, 0], M.jnt_range[:5, 1]
DOWN = np.array([0, 0, -1.0])
JAW_BELOW_SITE = 0.0065


def fk(q5, grip=0.8):
    D.qpos[:5], D.qpos[5] = q5, grip
    mujoco.mj_kinematics(M, D)
    mujoco.mj_comPos(M, D)
    R = D.site_xmat[SITE].reshape(3, 3)
    return D.site_xpos[SITE].copy(), R[:, 0].copy(), R[:, 2].copy()


def approach(p, tilt):
    sh = M.body("shoulder").pos
    r = np.array([p[0] - sh[0], p[1] - sh[1], 0.0])
    r /= np.linalg.norm(r)
    return np.sin(tilt) * r + np.cos(tilt) * DOWN, np.array([-r[1], r[0], 0.0])


def ik(target, tilt_deg, q0=None, lateral=True, iters=300, roll=None):
    """손끝(사이트)을 target에, 접근 방향을 수직에서 tilt만큼 팔 쪽으로 기울이고, 집게는 좌우로 닫히게.
    roll(rad)을 주면 손목 회전을 그 값에 고정한다 (0 = 집게가 앞뒤로 벌어짐)."""
    a, lat = approach(target, np.radians(tilt_deg))
    q = np.array(q0 if q0 is not None else [np.arctan2(-target[1], target[0]), 0.3, 0.3, 1.0, 0.0], float)
    if roll is not None:
        q[4], lateral = roll, False
    jp, jr = np.zeros((3, M.nv)), np.zeros((3, M.nv))
    for _ in range(iters):
        p, ax, z = fk(q)
        e = np.concatenate([target - p, 0.2 * (np.cross(ax, a) + (np.cross(z, lat) if lateral else 0))])
        if np.linalg.norm(e[:3]) < 0.002 and np.linalg.norm(e[3:]) < 0.02:
            return q, True
        mujoco.mj_jacSite(M, D, jp, jr, SITE)
        J = np.vstack([jp[:, :5], 0.2 * jr[:, :5]])
        if roll is not None:
            J[:, 4] = 0
        q =np.clip(q + np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e), -0.15, 0.15), LO, HI)
    return q, False
