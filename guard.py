"""꺾이면 안 되는 자세만 막는 안전 검사 (넓게 뭉뚱그려 막으면 집게가 책상에 닿지 못하므로).
각도를 뭉뚱그려 좁히는 대신, 보내려는 자세마다 실제 모양으로 세 가지만 확인한다:
  1. 관절 범위: 이 팔을 보정할 때 손으로 끝까지 돌려 잰 실제 범위 (data/so101_calib.json, from LeRobot) 에서 MARGIN_DEG 안쪽
  2. 자기 몸끼리: 이웃하지 않은 부품 사이 거리 >= SELF_MM (공식 모델의 충돌 모양, 볼록 껍질이라 약간 넉넉하게 잡힘)
  3. 책상: 움직이는 부품의 가장 낮은 점 >= DESK_MM (집게 손가락 포함, 실제 메시 꼭짓점으로 계산)
실행: python -X utf8 guard.py  -> 알려진 자세 4개 점검 + 속도 측정
"""
import json
import math
import os
from pathlib import Path

import mujoco
import numpy as np

import paths

HERE = Path(__file__).parent
JOINTS = ("pan", "lift", "elbow", "wrist", "roll")
SIGN = {1: 1, 2: 1, 3: 1, 4: -1, 5: 1, 6: 1}           # arm.py 와 같음
STEP_DEG = 360.0 / 4096
MARGIN_DEG = 4.0          # 실제 끝에서 이만큼은 남김 (끝에 박으면 모터가 계속 밀어서 뜨거워짐)
SELF_MM = 4.0
DESK_MM = 3.0
# 모터 힘: 시뮬에서 중력이 거는 힘. 팔을 든 기본 자세(실물에서 몇 분씩 버팀) = 어깨 0.44 / 팔꿈치 0.38 N·m.
# 책상 높이로 앞 36 cm 넘게 뻗으면 어깨 0.58~0.85 N·m. 한도 = NEUTRAL 의 약 1.25배.
LIFT_NM, ELBOW_NM = 0.55, 0.50


def calib_limits():
    """보정 파일의 모터 값 범위 -> 모델 각도(도) 범위. 2047 = 0도."""
    paths.need_calib()
    cal = json.loads(paths.CALIB.read_text(encoding="utf-8"))
    out = {}
    for i, j in enumerate(JOINTS, start=1):
        a = SIGN[i] * (cal[str(i)]["min"] - 2047) * STEP_DEG
        b = SIGN[i] * (cal[str(i)]["max"] - 2047) * STEP_DEG
        out[j] = (min(a, b), max(a, b))
    return out


class Guard:
    def __init__(self, margin_deg=MARGIN_DEG, self_mm=SELF_MM, desk_mm=DESK_MM):
        cwd = os.getcwd()
        os.chdir(HERE)                                   # 한글 경로 회피
        try:
            self.M = mujoco.MjModel.from_xml_path("model/so101_new_calib.xml")
        finally:
            os.chdir(cwd)
        self.D = mujoco.MjData(self.M)
        self.real = calib_limits()
        self.margin, self.self_m, self.desk_m = margin_deg, self_mm / 1000, desk_mm / 1000
        self.lift_nm, self.elbow_nm = LIFT_NM, ELBOW_NM
        # 모델 범위와 실제 범위 중 더 좁은 쪽
        self.lim = {}
        for i, j in enumerate(JOINTS):
            lo, hi = np.degrees(self.M.jnt_range[i])
            self.lim[j] = (max(lo, self.real[j][0]) + margin_deg, min(hi, self.real[j][1]) - margin_deg)
        M = self.M
        col = [g for g in range(M.ngeom) if M.geom_group[g] == 3]                 # 충돌용 모양
        body = M.geom_bodyid
        chain = {b: M.body_parentid[b] for b in range(M.nbody)}
        adjacent = lambda a, b: a == b or chain[a] == b or chain[b] == a
        self.pairs = [(a, b) for k, a in enumerate(col) for b in col[k + 1:] if not adjacent(body[a], body[b])]
        # 받침(base)에 붙은 것끼리는 안 움직이니 뺌
        base = M.body("base").id
        self.pairs = [(a, b) for a, b in self.pairs if not (body[a] == base and body[b] == base)]
        self.names = {g: M.body(body[g]).name for g in col}
        # 책상 검사용: 움직이는 부품(어깨 위쪽)의 메시 꼭짓점
        self.verts = []
        for g in col:
            if body[g] in (base, M.body("shoulder").id):
                continue
            mid = M.geom_dataid[g]
            v0, nv = M.mesh_vertadr[mid], M.mesh_vertnum[mid]
            V = M.mesh_vert[v0:v0 + nv]
            if len(V) > 400:                              # 가장 낮은 점만 필요 -> 볼록 껍질 꼭짓점이면 충분
                gadr, gnum = M.mesh_graphadr[mid], 0
                V = V[:: max(1, len(V) // 400)] if gadr < 0 else V
            self.verts.append((g, np.ascontiguousarray(V)))
        self.ft = np.zeros(6)

    def set(self, q_deg, grip01=1.0):
        self.D.qpos[:5] = [math.radians(q_deg[j]) for j in JOINTS]
        self.D.qpos[5] = -0.17 + 1.6 * grip01
        mujoco.mj_kinematics(self.M, self.D)

    def check(self, q_deg, grip01=1.0):
        """-> (ok, 이유 또는 '', 정보 dict: 가장 가까운 자기 몸 거리 mm, 책상 위 높이 mm)"""
        for j in JOINTS:
            lo, hi = self.lim[j]
            if not (lo - 1e-6 <= q_deg[j] <= hi + 1e-6):
                return False, f"{j} {q_deg[j]:.0f}도: 실제 범위 {lo:.0f}~{hi:.0f} 밖", {}
        self.set(q_deg, grip01)
        dmin, who = 1.0, None
        for a, b in self.pairs:
            d = mujoco.mj_geomDistance(self.M, self.D, a, b, 0.05, self.ft)
            if d < dmin:
                dmin, who = d, (self.names[a], self.names[b])
        zmin, zwho = 1.0, None
        for g, V in self.verts:
            z = (V @ self.D.geom_xmat[g].reshape(3, 3)[2]) + self.D.geom_xpos[g][2]
            k = float(z.min())
            if k < zmin:
                zmin, zwho = k, self.names[g]
        info = {"self_mm": dmin * 1000, "self_pair": who, "desk_mm": zmin * 1000, "desk_part": zwho}
        if dmin < self.self_m:
            return False, f"몸끼리 닿음: {who[0]} - {who[1]} ({dmin * 1000:.0f} mm)", info
        if zmin < self.desk_m:
            return False, f"책상에 닿음: {zwho} ({zmin * 1000:.0f} mm)", info
        self.D.qvel[:] = 0
        mujoco.mj_forward(self.M, self.D)                  # 중력이 관절에 거는 힘 (정지 상태)
        info["lift_nm"], info["elbow_nm"] = float(abs(self.D.qfrc_bias[1])), float(abs(self.D.qfrc_bias[2]))
        if info["lift_nm"] > self.lift_nm:
            return False, f"너무 멀리 뻗음: 어깨 모터 힘 {info['lift_nm']:.2f} N·m (한도 {self.lift_nm:.2f})", info
        if info["elbow_nm"] > self.elbow_nm:
            return False, f"너무 멀리 뻗음: 팔꿈치 모터 힘 {info['elbow_nm']:.2f} N·m (한도 {self.elbow_nm:.2f})", info
        return True, "", info

    def clamp(self, q_deg):
        return {j: float(np.clip(q_deg[j], *self.lim[j])) for j in JOINTS}


if __name__ == "__main__":
    import time
    G = Guard()
    print("실제로 잰 범위(도):", {j: tuple(round(x) for x in v) for j, v in G.real.items()})
    print("모델 범위(도):     ", {j: tuple(round(float(x)) for x in np.degrees(G.M.jnt_range[i])) for i, j in enumerate(JOINTS)})
    print("쓰는 범위(도):     ", {j: tuple(round(x) for x in v) for j, v in G.lim.items()})
    print("검사하는 부품 쌍:", len(G.pairs), " 책상 검사 부품:", len(G.verts))
    poses = {"NEUTRAL": dict(pan=0, lift=-5, elbow=-30, wrist=35, roll=0), "REST": dict(pan=0, lift=0, elbow=-90, wrist=0, roll=0),
             "sleep(real)": dict(pan=0, lift=-93.7, elbow=94.1, wrist=50.4, roll=0), "rest+5cm": dict(pan=0, lift=-92.1, elbow=74.6, wrist=64.9, roll=0),
             "straight up": dict(pan=0, lift=-90, elbow=0, wrist=0, roll=0), "into desk": dict(pan=0, lift=60, elbow=0, wrist=60, roll=0),
             "self hit": dict(pan=0, lift=-95, elbow=-90, wrist=90, roll=0)}
    for n, q in poses.items():
        ok, why, info = G.check(q)
        print(f"{n:12s} {'OK ' if ok else 'NO '} {why:40s} self {info.get('self_mm', 0):6.1f} mm {str(info.get('self_pair')):38s} desk {info.get('desk_mm', 0):6.1f} mm {info.get('desk_part')}")
    t = time.time()
    for _ in range(200):
        G.check(poses["NEUTRAL"])
    print(f"검사 1번 {1000 * (time.time() - t) / 200:.2f} ms")
