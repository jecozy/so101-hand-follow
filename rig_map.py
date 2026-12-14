"""자세 지도 : 집게 끝이 갈 수 있는 모든 자리를 시뮬레이션으로 미리 계산해 둠.

  python -X utf8 rig_map.py            지도를 계산해서 data/pose_map.npz 로 저장 (몇 분)
  python -X utf8 rig_map.py --show     저장된 지도를 글자 그림으로

지도 = (받침 회전축에서 끝까지의 수평 거리 r, 끝 높이 z) 마다
  pmin, pmax : 그 자리에 닿을 수 있는 집게 숙임 각도의 범위 (관절 범위 안, 몸끼리·책상과 안 닿음)
  pbest      : 그 범위에서 관절이 가장 여유 있는 각도 (주변 자리와 부드럽게 이어지게 다듬음)
닿을 수 없는 자리는 NaN. 좌우(어깨 회전)는 어디나 같아서 r 과 z 만 있으면 됨.
리깅(rig.ArmMap)은 손이 준 '점'만 받고, 자세(허리를 얼마나 세우고 집게를 얼마나 숙일지)는 이 지도에서 꺼냄."""
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FILE = HERE / "data" / "pose_map.npz"
R = np.arange(0.06, 0.4201, 0.01)                  # 수평 거리 (m)
Z = np.arange(0.008, 0.3331, 0.0125)               # 끝 높이 (m). 0.8 cm = 집게가 책상에 닿는 높이 (가장 낮은 곳이 책상 위 0~2 mm)
PITCH = np.arange(-20.0, 95.1, 5.0)                # 숙임 각도 (도; 0 = 수평, 90 = 똑바로 아래)
MARGIN = math.radians(6.0)                         # 관절은 범위 끝에서 이만큼은 떨어져 있어야 '닿는다'고 침


def build():
    import rig
    from guard import Guard
    g = Guard()
    amap = rig.ArmMap(g.lim)
    seed = np.radians([rig.HOME[j] for j in rig.JOINTS])
    ok = np.zeros((len(R), len(Z), len(PITCH)), bool)
    score = np.full(ok.shape, np.nan)
    t0, n_solve, n_guard = time.time(), 0, 0
    for i, r in enumerate(R):
        for k, z in enumerate(Z):
            tip = np.array([rig.SH[0] + r, rig.SH[1], z])
            for m, p in enumerate(PITCH):
                q, _ = amap.solve_tip(tip, float(p), 0.0, seed)
                n_solve += 1
                wp, t_, _, ang = rig._fk(q)
                if np.linalg.norm(t_ - tip) > 0.002 or abs(math.degrees(ang) - p) > 2.0:
                    continue
                room = np.minimum(q[1:4] - amap.lo[1:4], amap.hi[1:4] - q[1:4])       # 어깨 들기·팔꿈치·손목 굽힘의 여유
                if room.min() < MARGIN:
                    continue
                qd = {j: float(math.degrees(v)) for j, v in zip(rig.JOINTS, q)}
                good = True
                for roll in (0.0, 90.0):                                              # 집게를 돌려도, 벌려도 책상·몸에 안 닿나
                    info = g.check(dict(qd, roll=roll), 1.0)[2]
                    n_guard += 1
                    if info.get("desk_mm", 99) < -0.5 or info.get("self_mm", 99) < 3.0:      # 책상에 닿는 것까지는 됨, 파고드는 건 안 됨
                        good = False
                        break
                if good:
                    ok[i, k, m] = True
                    score[i, k, m] = float(room.min())
        if i % 6 == 0:
            print(f"  r = {r * 100:.0f} cm 까지 ({time.time() - t0:.0f} 초)", flush=True)
    pmin = np.full((len(R), len(Z)), np.nan)
    pmax = np.full_like(pmin, np.nan)
    pbest = np.full_like(pmin, np.nan)
    for i in range(len(R)):
        for k in range(len(Z)):
            idx = np.where(ok[i, k])[0]
            if len(idx) == 0:
                continue
            # 이어진 가장 긴 구간만 (중간에 끊긴 각도 범위는 넘어갈 수 없음)
            runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
            run = max(runs, key=len)
            pmin[i, k], pmax[i, k] = PITCH[run[0]], PITCH[run[-1]]
            pbest[i, k] = PITCH[run[int(np.nanargmax(score[i, k, run]))]]
    # 다듬기: 이웃 자리와 부드럽게 (닿는 범위 안에서만)
    best = pbest.copy()
    for _ in range(12):
        sm = best.copy()
        for i in range(len(R)):
            for k in range(len(Z)):
                if np.isnan(best[i, k]):
                    continue
                nb = [best[a, b] for a, b in ((i - 1, k), (i + 1, k), (i, k - 1), (i, k + 1)) if 0 <= a < len(R) and 0 <= b < len(Z) and not np.isnan(best[a, b])]
                if nb:
                    sm[i, k] = 0.5 * best[i, k] + 0.5 * float(np.mean(nb))
        lo = np.minimum(pmin + 5, (pmin + pmax) / 2)
        hi = np.maximum(pmax - 5, (pmin + pmax) / 2)
        best = np.clip(sm, lo, hi)
    np.savez(FILE, R=R, Z=Z, pmin=pmin, pmax=pmax, pbest=best, pbest_raw=pbest, built=time.time())
    print(f"저장: {FILE}  (자리 {len(R) * len(Z)} 곳 x 각도 {len(PITCH)} 가지 = 계산 {n_solve} 번, 충돌 검사 {n_guard} 번, {time.time() - t0:.0f} 초)")
    print(f"닿을 수 있는 자리 {int(np.sum(~np.isnan(best)))} / {best.size}")


class PoseMap:
    """저장된 지도에서 꺼내 쓰기. look(r, z) -> (pmin, pmax, pbest, r_가까운닿는곳, z_가까운닿는곳)"""

    def __init__(self, path=FILE):
        d = np.load(path)
        self.R, self.Z = d["R"], d["Z"]
        self.pmin, self.pmax, self.pbest = d["pmin"], d["pmax"], d["pbest"]
        self.valid = ~np.isnan(self.pbest)
        vi, vk = np.where(self.valid)
        self.vpts = np.c_[self.R[vi], self.Z[vk]]
        self.vidx = np.c_[vi, vk]

    def _cell(self, r, z):
        fi = float(np.clip((r - self.R[0]) / (self.R[1] - self.R[0]), 0, len(self.R) - 1.001))
        fk = float(np.clip((z - self.Z[0]) / (self.Z[1] - self.Z[0]), 0, len(self.Z) - 1.001))
        return int(fi), int(fk), fi - int(fi), fk - int(fk)

    def look(self, r, z):
        i, k, a, b = self._cell(r, z)
        corners = [(i, k, (1 - a) * (1 - b)), (i + 1, k, a * (1 - b)), (i, k + 1, (1 - a) * b), (i + 1, k + 1, a * b)]
        good = [(ci, ck, w) for ci, ck, w in corners if self.valid[ci, ck] and w > 1e-6]
        inside = self.R[0] <= r <= self.R[-1] and self.Z[0] - 0.004 <= z <= self.Z[-1]
        if not good or not inside or sum(w for _, _, w in good) < 0.45:   # 닿을 수 없는 자리: 가장 가까운 닿는 자리로
            j = int(np.argmin((self.vpts[:, 0] - r) ** 2 + (self.vpts[:, 1] - z) ** 2))
            ci, ck = self.vidx[j]
            return float(self.pmin[ci, ck]), float(self.pmax[ci, ck]), float(self.pbest[ci, ck]), float(self.R[ci]), float(self.Z[ck])
        ws = sum(w for _, _, w in good)
        f = lambda arr: float(sum(arr[ci, ck] * w for ci, ck, w in good) / ws)
        return f(self.pmin), f(self.pmax), f(self.pbest), float(r), float(z)


def show():
    m = PoseMap()
    print("닿을 수 있는 자리마다 가장 편한 집게 숙임 각도 (도). 가로 = 받침에서 앞으로 거리 cm, 세로 = 높이 cm (위가 높음). . = 못 닿음")
    print("       " + "".join("%4.0f" % (r * 100) for r in m.R[::2]))
    for k in range(len(m.Z) - 1, -1, -2):
        print("%5.1f  " % (m.Z[k] * 100) + "".join("   ." if not m.valid[i, k] else "%4.0f" % m.pbest[i, k] for i in range(0, len(m.R), 2)))
    k0 = 0
    ground = [m.R[i] for i in range(len(m.R)) if m.valid[i, k0]]
    if ground:
        print("바닥(높이 %.1f cm)에 닿는 범위: 받침에서 %.0f ~ %.0f cm. 그때 필요한 숙임 각도:" % (m.Z[k0] * 100, min(ground) * 100, max(ground) * 100))
        print("   " + "  ".join("%.0fcm: %.0f~%.0f도(편한 각도 %.0f)" % (m.R[i] * 100, m.pmin[i, k0], m.pmax[i, k0], m.pbest[i, k0]) for i in range(0, len(m.R), 3) if m.valid[i, k0]))


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    import os
    os.chdir(HERE)
    if "--show" not in sys.argv:
        build()
    show()
