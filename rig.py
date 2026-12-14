"""손 -> 로봇팔 리깅 (2026-11-26, 버전은 RIG_VERSION).

두 부분으로 나뉨. 둘 다 카메라나 모터를 직접 만지지 않아서, 실시간 프로그램과 녹화 다시 돌리기(rig_replay.py)가 똑같은 코드를 씀.

1) HandRig: 두 카메라의 손 점 21개(픽셀) + MediaPipe 3D 손 -> 손 자세 (로봇 축, m / 도)
     wrist / tips / palm : 손목, 엄지·검지 끝 가운데, 손바닥 가운데의 위치 (상대 위치: 원점은 의미 없음, 움직인 양만 씀)
     pitch               : 손이 아래로 숙인 각도 (옆 카메라에서 직접 잼; 0 = 수평, 90 = 똑바로 아래)
     u, b                : 엄지·검지 U 가 향하는 방향 / U 를 가로지르는 방향
     gap_m, jaw          : 엄지-검지 간격, 집게 열림 0..1
2) ArmMap: 손 자세 -> 관절 목표. 사람 팔처럼 연결함:
     손목 위치      -> 로봇 손목 관절 위치 (어깨 회전·어깨 들기·팔꿈치 3개로 정확히 풂)
     손 숙임 각도   -> 손목 굽힘 관절
     U 가로 방향    -> 손목 회전 관절 (집게가 벌어지는 방향)
     엄지-검지 간격 -> 집게
   연결(클러치)한 순간의 실제 팔 자세가 기준. 팔이 못 가는 곳으로 손이 나가면 기준점을 같이 밀어서, 손이 돌아오면 바로 따라옴.
"""
import math

import mujoco
import numpy as np

import kin

RIG_VERSION = "w12"
JOINTS = ("pan", "lift", "elbow", "wrist", "roll")
WB = kin.M.body("wrist").id                      # 손목 굽힘 관절이 있는 자리
SH = kin.M.body("shoulder").pos[:2].copy()       # 어깨 회전축 (위에서 본 위치)
UB, LB = kin.M.body("upper_arm").id, kin.M.body("lower_arm").id


def _plane(q):
    """관절 각도 -> 팔이 놓인 세로 면 안에서 어깨 들기 축 S, 팔꿈치 E, 손목 W 의 (앞으로 거리, 높이) + 옆으로 벗어난 거리"""
    kin.fk(np.asarray(q, float))
    r = np.array([math.cos(-q[0]), math.sin(-q[0])])           # 어깨 회전 +값 = 오른쪽으로 돎
    lat = np.array([-r[1], r[0]])
    f = lambda b: np.array([(kin.D.xpos[b][:2] - SH) @ r, kin.D.xpos[b][2]])
    return f(UB), f(LB), f(WB), float((kin.D.xpos[WB][:2] - SH) @ lat)


def _calibrate():
    """모델에서 팔 길이와 각도 기준을 잼 (두 마디 팔: 어깨 들기 -> 팔꿈치 -> 손목 관절)"""
    ang = lambda v: math.atan2(v[1], v[0])
    S, E, Wp, lat = _plane([0, 0, 0, 0, 0])
    a0, b0 = ang(E - S), ang(Wp - E)
    S1, E1, W1, _ = _plane([0, 0.1, 0, 0, 0])
    S2, E2, W2, _ = _plane([0, 0, 0.1, 0, 0])
    wrap = lambda x: (x + math.pi) % (2 * math.pi) - math.pi
    kin.fk(np.zeros(5))
    r0 = np.array([1.0, 0.0])
    pitch = lambda q: (lambda ax: math.atan2(-ax[2], float(ax[:2] @ r0)))(kin.fk(np.array(q, float))[1])
    s4 = round(wrap(pitch([0, 0, 0, 0.1, 0]) - pitch([0, 0, 0, 0, 0])) / 0.1)
    wp0, tip0, _, ang0 = None, None, None, None
    kin.fk(np.zeros(5))
    wp0, tip0 = kin.D.xpos[WB].copy(), kin.D.site_xpos[kin.SITE].copy()
    off_r, off_z = float(tip0[0] - wp0[0]), float(tip0[2] - wp0[2])
    Lg = math.hypot(off_r, off_z)                              # 손목 관절에서 집게 끝까지
    dg = math.atan2(-off_z, off_r) - pitch([0, 0, 0, 0, 0])    # 집게 끝 방향과 숙임 각도의 차이
    return dict(Lg=Lg, dg=dg, s4=s4, S=S, L1=float(np.linalg.norm(E - S)), L2=float(np.linalg.norm(Wp - E)), lat=lat, a0=a0, b0=b0,
                s1=round(wrap(ang(E1 - S1) - a0) / 0.1), s2=round(wrap(ang(W1 - E1) - b0) / 0.1),
                s3=round(wrap(ang(W2 - E2) - b0) / 0.1))


GEO = _calibrate()

DEFAULT = {
    # ---- HandRig
    "palm_cm": 8.1,                # 손목 주름 ~ 가운데 손가락 뿌리 길이 (config.json palm_cm 으로 바꿈)
    "px_min_cutoff": 3.5, "px_beta": 0.12,       # 픽셀 흔들림 거르기 (One-Euro)
    "z_min_cutoff": 2.0, "z_beta": 0.08,
    "pitch_min_cutoff": 1.5, "pitch_beta": 0.04,
    "u_smooth": 0.5,
    "scale_win": 15,               # (예전 방식) 1 px = 몇 m 인지: 최근 몇 장의 가운데값
    "scale_mode": "flat",          # flat = 8.1 cm / 최근 손바닥 길이(px)의 큰 쪽 5% 지점 (손바닥이 납작할 때). model = 예전 (3D 손 맞춤, 흔들림)
    "top_scale0": None, "up_scale0": None,       # 지난번에 찾은 축척 (m/px): 위 화면, 옆 화면 높이 방향
    "top_cam_height_m": 0.65,      # 위 카메라 렌즈의 책상 위 높이. 손끝 높이에 맞춰 위 화면 축척을 고침 (None = 예전: 손바닥 높이의 축척 그대로)
    "jump_px": 90.0,               # 한 장 사이에 이보다 크게 튀면 그 움직임은 버림 (다른 손/잘못 잡음)
    "side_max_age_s": 0.4,
    "side_up": [1.0, 0.0],         # 책상 맞춤이 없을 때 옆 화면에서 '위' 방향
    "pitch_from": "tips",          # 옆 화면에서 손목 -> tips(손끝 가운데) / palm(가운데 손가락 뿌리)
    "gap_from": "2d",              # 2d = 위 화면에서 잰 간격, 3d = MediaPipe 3D 손에서 잰 간격
    "gap_closed_m": 0.022, "gap_open_m": 0.070,
    "lost_s": 0.5,
    "side_plane": "none",          # none = 옆 화면의 높이 방향 줄만 씀, file = side_desk.json 의 책상 맞춤을 뺌 (카메라를 옮기면 틀려짐)
    "floor_pct": 2.0, "floor_min_n": 40,         # 책상 높이 = 손끝이 가장 낮았던 줄 (아래 2% 지점), 이만큼 모이면 씀
    "floor_px0": None,             # 지난번에 찾은 책상 줄 (있으면 처음부터 씀)
    "floor_cell_px": 60, "floor_cell_min_n": 10,  # 위 화면을 이 크기 구역으로 나눠, 구역마다 손끝이 가장 낮았던 줄을 모음
    "floor_plane0": None,          # 지난번에 찾은 책상 면 [a, b, c, u0, v0] (줄 = a*(u-u0)/100 + b*(v-v0)/100 + c)
    "floor_cells0": None,          # 지난번까지 찾은 구역들 [[u, v, 가장 낮았던 줄], ...] (이어서 씀)
    # ---- ArmMap
    "z_point": "mid",              # 높이 = 엄지·검지 가운데 (thumb = 예전처럼 엄지 끝). 앞뒤·좌우는 그대로 엄지 (집게질해도 안 움찔)
    "anchor": "thumb",             # thumb = 집게 끝을 엄지 끝에 연결 (기본: 집게질해도 엄지는 거의 안 움직임). tips = 두 손끝 가운데. split / wrist = 예전 방식
    "thumb_z_tau_s": 0.3,          # 엄지 높이: 손목 높이로 빠르게 따라가고, (엄지 - 손목) 차이는 이 시간에 걸쳐 반영. 2026-12-08: 1.0 -> 0.3 (손가락만 들면 1초 넘게 늦던 것)
    "palm_tilt_offset_deg": 35.0,  # 집게 각도 = 손바닥(손목->손가락 뿌리) 기울기 + 이만큼
    "xy_deadband_m": 0.002, "z_deadband_m": 0.005,    # 이 안쪽으로 흔들리는 건 목표를 안 바꿈 (가만히 있을 때 팔이 안 떨리게)
    "use_map": True,               # 자세 지도(data/pose_map.npz)로 집게 숙임을 정함. 지도가 없으면 예전 방식
    "wrist_follow": False,         # True = 손목 꺾기를 따라감 (그 자리에서 가능한 범위 안에서만). False = 팔이 편한 각도를 스스로 고름
    "pitch_deadband_deg": 2.0,     # 손 각도가 이만큼 안쪽으로 흔들리는 건 무시 (가만히 있을 때 몸이 안 떨리게)
    "settle_pitch_turn": 0.5,      # 연결할 때의 각도 차이: 손목을 1도 꺾을 때마다 0.5도 줄임
    "wbox_x": [0.02, 0.27], "wbox_y": [-0.24, 0.24], "wbox_z": [0.045, 0.30],   # 로봇 손목 관절이 다니는 범위 (m)
    "wbox_rmin": 0.10,             # 손목 관절은 어깨 회전축에서 이만큼은 떨어져 있음 (너무 접힌 자세를 피함)
    "z_mode": "abs",               # abs = 손끝이 책상에서 뜬 높이 그대로 (손이 책상에 닿으면 집게도 닿음), rel = 연결한 순간부터 변한 만큼
    "desk_tip_m": 0.008,           # 손끝이 책상에 닿았을 때 집게 끝(가운데 점) 높이
    "z_rate_mps": 0.45,            # 집게 끝 높이가 바뀌는 최대 빠르기 (연결 순간 툭 떨어지지 않게)
    "gain": 1.0,                   # 손 1 cm -> 로봇 몇 cm
    "pitch_mode": "abs",           # abs = 손 각도 그대로, rel = 연결한 순간부터 변한 만큼
    "pitch_offset_deg": 0.0,
    "pitch_range": [-20.0, 95.0],
    "pitch_rate_dps": 140.0, "roll_rate_dps": 160.0,
    "follow_roll": True,
    "box_x": [0.08, 0.40], "box_y": [-0.34, 0.34], "box_z_max": 0.31, "box_r": 0.42,     # 집게 끝이 일하는 범위 (m, 받침 기준). 안쪽 세부는 자세 지도가 정함
    "settle_z": 0.5,               # 연결할 때의 높이 차이: 손이 1 cm 움직일 때마다 0.5 cm 씩 줄임 (손이 가만히면 팔도 가만히)
    "settle_tau_s": 1.5,           # 2026-12-08: 남은 높이 차이(멈춤 구간 0.5 cm + 연결 때 차이)를 시간으로도 천천히 없앰 (1.5초에 약 63%). 0 = 끔
    "settle_pitch_dpm": 150.0,     # 연결할 때의 각도 차이: 손이 1 m 움직이면 150도 줄임 (20 cm 에 30도)
    "slip_m": 0.015,               # 팔이 이만큼 넘게 못 따라가면 기준점을 같이 밂
    "tip_floor_m": 0.005,          # 집게 끝이 책상 아래로 가지 않게 (책상 = 0)
    "sag_gain": 1.5, "sag_max_m": 0.03,          # 처짐 보정 (실물): 1초에 차이의 1.5배만큼 올림, 최대 3 cm. 0 = 끔
    "ik_iters": 6,
    "limit_margin_deg": 10.0,      # 팔꿈치·손목은 범위 끝에서 이만큼 떨어진 자세를 먼저 고름
    "joint_rate_dps": 140.0,       # 관절 속도 한도 (guarded_follow.py 의 RATE_TICKS 와 같게). 2026-11-26: 88 -> 140
}


class OneEuro:
    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.mc, self.beta, self.dc, self.x, self.dx, self.t = min_cutoff, beta, d_cutoff, None, 0.0, None

    def __call__(self, x, t):
        if self.x is None or t <= self.t:
            self.x, self.t = x, t
            return x
        dt = t - self.t
        a = lambda c: 1.0 / (1.0 + 1.0 / (2 * math.pi * c * dt))
        dx = (x - self.x) / dt
        self.dx += a(self.dc) * (dx - self.dx)
        self.x += a(self.mc + self.beta * abs(self.dx)) * (x - self.x)
        self.t = t
        return self.x


def _arr(v):
    return None if v is None else np.asarray(v, float)


def hand_u(W, fwd, left):
    """MediaPipe 3D 손 (x 화면 오른쪽, y 화면 아래, z 카메라에서 멀어짐 = 책상 쪽) -> 로봇 축의 U 방향 u, 가로 방향 b"""
    to_r = lambda v: np.array([v[:2] @ fwd, v[:2] @ left, -v[2]])
    u = to_r((W[4] + W[8]) / 2 - (W[2] + W[5]) / 2)
    u /= np.linalg.norm(u) + 1e-9
    b = to_r(W[5] - W[2])
    b -= (b @ u) * u
    b /= np.linalg.norm(b) + 1e-9
    return u, b


def side_tilt(direction, up):
    horiz = np.array([-up[1], up[0]])
    return math.degrees(math.atan2(-float(direction @ up), abs(float(direction @ horiz))))


class HandRig:
    ANCHORS = {"wrist": [0], "tips": [4, 8], "palm": [0, 5, 9, 13, 17], "thumb": [4], "knuckle": [5, 9], "index": [8]}

    def __init__(self, params=None):
        self.P = dict(DEFAULT, **(params or {}))
        self.floor_hist, self.floor_px = [], self.P.get("floor_px0")
        self.floor_plane, self.floor_cells, self.floor_n = self.P.get("floor_plane0"), 0, 0
        self.floor_res = []                                   # 면에서 벗어난 양 [[u, v, px], ...] (닿았던 구역만)
        self.floor_fixed = None                               # 2026-12-08: 옆 화면 검은 띠로 잰 책상 줄 (있으면 이것 + touch_off)
        self.touch_off, self.touch_hist = None, []            # 손끝이 책상에 닿을 때 띠보다 몇 px 위인가 (가장 낮았던 곳에서 배움)
        self.floor_pts = [list(map(float, c)) for c in (self.P.get("floor_cells0") or [])]
        if self.floor_pts:
            self._fit_floor()
        self.reset()

    def reset(self):
        P = self.P
        self.f_px = {k: [OneEuro(P["px_min_cutoff"], P["px_beta"]) for _ in range(2)] for k in self.ANCHORS}
        self.f_z = {k: OneEuro(P["z_min_cutoff"], P["z_beta"]) for k in self.ANCHORS}
        self.f_pitch = {k: OneEuro(P["pitch_min_cutoff"], P["pitch_beta"]) for k in ("tips", "palm")}
        self.prev_px, self.pos = {}, {k: np.zeros(3) for k in self.ANCHORS}
        self.scales, self.side_scales = [], []
        if not hasattr(self, "palm_top"):                      # 손이 사라져도 이어 씀
            self.palm_top, self.palm_side, self.up_k = [], [], []
            self.palm_top_z, self.z_ref = [], None                # 손바닥 길이를 잰 장면의 손바닥 높이, 그 대표값
            self.m_top, self.m_up = self.P.get("top_scale0"), self.P.get("up_scale0")
        self.z_known = False                                     # 지난 장면의 높이(pos z)가 책상 기준으로 맞나
        self.u = self.b = None
        self.pitch = {"tips": None, "palm": None}
        self.jaw_lock, self.jaw_open_t = False, None             # 손이 사라졌다 오면 잠금도 풂
        self.last_t = None

    def _pinch_model(self):
        """real/stereo_follow/pinch_model.json (5초마다 바뀌었나 확인, 새로 학습하면 다시 켜지 않아도 씀)"""
        import time as _t
        now = _t.monotonic()
        if now - getattr(self, "pm_check", -99.0) > 5.0:
            self.pm_check = now
            try:
                import pinch_model
                mt = pinch_model.MODEL.stat().st_mtime
                if mt != getattr(self, "pm_mtime", None):
                    self.pm_mtime, self.pm = mt, pinch_model.load()
            except Exception:
                self.pm = None
        return getattr(self, "pm", None)

    def floor_at(self, uv):
        """위 화면의 uv 자리에서 책상이 옆 화면의 어느 줄인지 (검은 띠 > 면 > 한 줄 > None)"""
        if self.floor_fixed is not None:
            return self.floor_fixed + (self.touch_off if self.touch_off is not None else self.P.get("strip_touch_px", 15.0))
        if self.floor_plane is not None:
            a, b, c, u0, v0 = self.floor_plane
            f = a * (uv[0] - u0) / 100 + b * (uv[1] - v0) / 100 + c
            if self.floor_res:                                # 가까운 구역의 실제 값 쪽으로 부드럽게 당김
                R = np.asarray(self.floor_res)
                d2 = (R[:, 0] - uv[0]) ** 2 + (R[:, 1] - uv[1]) ** 2
                w = 1.0 / (d2 + 40.0 ** 2)
                f += float((w * R[:, 2]).sum() / w.sum()) * math.exp(-float(d2.min()) / 150.0 ** 2)
            return f
        return self.floor_px

    @staticmethod
    def _desk_level(c):
        """한 구역에서 읽힌 손끝 줄 값들 -> 책상 줄. 값이 가장 많이 몰린 '가장 낮은 봉우리' (손이 닿아 있던 높이).
        봉우리가 없거나 아래 3% 지점보다 12 px 넘게 위면 (손이 떠 있기만 했던 구역) 그만큼까지만."""
        c = np.sort(np.asarray(c, float))
        p3 = float(np.percentile(c, 3))
        if len(c) < 25:
            return p3
        edges = np.arange(c[0] - 1.5, c[-1] + 4.5, 3.0)                # 3 px 칸
        hist, _ = np.histogram(c, edges)
        sm = np.convolve(hist, [0.25, 0.5, 0.25], mode="same")
        peak = None
        for i in range(len(sm)):                                       # 아래에서부터: 충분히 큰 첫 봉우리
            if sm[i] >= 0.6 * sm.max() and sm[i] >= sm[max(i - 1, 0)] and sm[i] >= sm[min(i + 1, len(sm) - 1)]:
                peak = float((edges[i] + edges[i + 1]) / 2)
                break
        if peak is None:
            return p3
        return float(min(peak, p3 + 12.0))

    def _fit_floor(self):
        """구역마다 가장 낮았던 줄 -> 면. 손이 떠 있기만 했던 구역(면보다 한참 위)은 빼고 다시 맞춤."""
        P = self.P
        cell = P["floor_cell_px"]
        best = {(int(p[0] // cell), int(p[1] // cell)): p for p in self.floor_pts}       # 지금까지 찾은 구역
        if self.floor_hist:
            H = np.asarray(self.floor_hist, float)
            keys = np.floor(H[:, :2] / cell).astype(int)
            for k in {tuple(x) for x in keys}:
                m = (keys[:, 0] == k[0]) & (keys[:, 1] == k[1])
                if m.sum() >= P["floor_cell_min_n"]:
                    c = H[m, 2]
                    low = c <= np.percentile(c, 20)
                    new = [float(H[m, 0][low].mean()), float(H[m, 1][low].mean()), self._desk_level(c)]
                    if k not in best or m.sum() >= 30:                                # 이번에 충분히 본 구역: 지금 본 값을 그대로 믿음
                        best[k] = new
                    elif new[2] < best[k][2]:                                         # 조금만 본 구역: 더 낮을 때만 절반씩
                        best[k] = [new[0], new[1], 0.5 * best[k][2] + 0.5 * new[2]]
        self.floor_pts = pts = list(best.values())
        self.floor_cells = len(pts)
        if len(pts) < 3:
            return
        pts = np.array(pts)
        u0, v0 = pts[:, 0].mean(), pts[:, 1].mean()
        X = np.column_stack(((pts[:, 0] - u0) / 100, (pts[:, 1] - v0) / 100, np.ones(len(pts))))
        keep = pts[:, 2] < pts[:, 2].min() + 60                      # 처음: 가장 낮은 구역에서 60 px 넘게 뜬 구역은 뺌
        coef = None
        for limit in (40.0, 25.0, 16.0, 16.0):                       # 면보다 16 px(약 2.5 cm) 넘게 높은 구역만 '떠 있던 구역'으로 뺌
            if keep.sum() < 3:
                return
            A = X[keep]
            coef = np.linalg.solve(A.T @ A + np.diag([0.3, 0.3, 0.0]), A.T @ pts[keep, 2])   # 안 가 본 방향의 기울기는 0 쪽으로
            keep = (pts[:, 2] - X @ coef) < limit
        if coef is not None and keep.sum() >= 3:
            self.floor_plane = [float(coef[0]), float(coef[1]), float(coef[2]), float(u0), float(v0)]
            self.floor_cells = int(keep.sum())
            res = pts[:, 2] - X @ coef
            self.floor_res = [[float(p[0]), float(p[1]), float(r)] for p, r, k in zip(pts, res, keep) if k]

    def _desk_known(self):
        """desk height is trusted only after fingertips touched it in a few places (or the dark strip is seen):
        before that the 'floor' is just the lowest hover, and the gripper would run several cm too low"""
        return self.floor_fixed is not None or self.floor_cells >= self.P.get("floor_min_cells", 3)

    def _depth_k(self, z):
        """위 화면 축척 고침: 손바닥 높이 z_ref 에서 잰 m_top 을 높이 z 의 점에 맞춤 (카메라에서 먼 점일수록 1 px 가 더 큼)"""
        D = self.P.get("top_cam_height_m")
        if D is None or self.z_ref is None or not self.z_known or self.P["scale_mode"] != "flat":
            return 1.0
        return float(np.clip((D - float(z)) / max(D - self.z_ref, 0.05), 0.7, 1.4))

    def _scale(self, L, W, hist):
        """1 px 가 몇 m 인지. 3D 손이 있으면 손이 기울어도 맞음 (손 전체 21점을 화면에 맞춰 봄), 없으면 손바닥 길이로."""
        m = None
        if W is not None:
            X, Y = W[:, :2] - W[:, :2].mean(0), L - L.mean(0)
            s = float((X * Y).sum() / ((X * X).sum() + 1e-12))                 # 모델 1 m 당 px
            model_palm = float(np.linalg.norm(W[9] - W[0]))
            if s > 50 and model_palm > 0.03:
                m = self.P["palm_cm"] / 100 / model_palm / s
        if m is None:
            m = self.P["palm_cm"] / 100 / max(float(np.linalg.norm(L[0] - L[9])), 1.0)
        hist.append(m)
        del hist[:-int(self.P["scale_win"])]
        return float(np.median(hist))

    def update(self, o):
        """o: t, top (21x2 px | None), top_w (21x3 m | None), side, side_w, side_age (s), fwd (화면에서 로봇 앞 방향),
        desk (side_desk.json 내용 | None), engaged. 반환: 손 자세 dict | None (위 카메라에 손이 없을 때)."""
        P, t = self.P, float(o["t"])
        L = _arr(o.get("top"))
        if L is None:
            if self.last_t is not None and t - self.last_t > P["lost_s"]:
                self.reset()
            return None
        self.last_t = t
        W = _arr(o.get("top_w"))
        fwd = _arr(o.get("fwd")) if o.get("fwd") is not None else np.array([0.0, -1.0])
        left = np.array([fwd[1], -fwd[0]])
        m_px = self._scale(L, W, self.scales)
        if P["scale_mode"] == "flat":
            self.palm_top.append(float(np.linalg.norm(L[9] - L[0])))
            del self.palm_top[:-900]
            if len(self.palm_top_z) != len(self.palm_top) - 1:        # 'f' 키로 palm_top 을 비웠을 때
                self.palm_top_z = [None] * (len(self.palm_top) - 1)
            self.palm_top_z = (self.palm_top_z + [float(self.pos["palm"][2]) if self.z_known else None])[-900:]
            if len(self.palm_top) >= 60:
                p95 = float(np.percentile(self.palm_top, 95))
                self.m_top = P["palm_cm"] / 100 / p95
                # m_top 은 손바닥이 가장 길게(가깝게) 보인 장면의 높이에서 맞는 축척 -> 그 장면들의 손바닥 높이 (가운데값)
                zs = [z for p, z in zip(self.palm_top, self.palm_top_z) if z is not None and p >= 0.97 * p95]
                if len(zs) >= 3:
                    self.z_ref = float(np.median(zs))
            if self.m_top:
                m_px = float(self.m_top)
        S = _arr(o.get("side")) if (o.get("side") is not None and float(o.get("side_age", 9)) < P["side_max_age_s"]) else None
        desk = o.get("desk") or {}
        up = np.asarray(desk.get("up", P["side_up"]), float)
        plane = _arr(desk.get("plane"))
        m_side = self._scale(S, _arr(o.get("side_w")), self.side_scales) if S is not None else None
        if S is not None and P["scale_mode"] == "flat":
            # 높이 축척: 손바닥(8.1 cm)이 위 화면에서 짧게 보이는 만큼이 높이 차이 -> 옆 화면에서 그 높이가 몇 px 인지
            lp = P["palm_cm"] / 100
            d_h = float(np.linalg.norm(L[9] - L[0])) * m_px
            dz_px = abs(float((S[9] - S[0]) @ up))
            if d_h < 0.82 * lp and dz_px > 8:
                self.up_k.append(dz_px / math.sqrt(lp * lp - d_h * d_h))
                del self.up_k[:-900]
                if len(self.up_k) >= 80:
                    self.m_up = 1.0 / float(np.median(self.up_k))
            if P.get("side_scale", "palm") == "palm":
                # 2026-12-08: 옆 화면 높이 축척 = 8.1 cm / 옆 화면 손바닥 길이(최근 큰 쪽 10% 지점).
                # 위의 m_up 추정은 오늘 기록에서 0.6 -> 2 mm/px 로 떠돌아 손 높이가 실제의 2~3배로 나왔음.
                self.palm_side.append(float(np.linalg.norm(S[9] - S[0])))
                del self.palm_side[:-900]
                if len(self.palm_side) >= 30:
                    m_side = lp / float(np.percentile(self.palm_side, 90)) * float(P.get("side_scale_k", 1.0))
                    # side_scale_k: 아는 높이(아크릴 통 18 mm)로 맞춘 배율. 옆 화면 손바닥은 비스듬해 짧게 보여 높이가 작게 나옴
                elif self.m_up:
                    m_side = float(self.m_up)
            elif self.m_up:
                m_side = float(self.m_up)

        use_plane = plane is not None and P["side_plane"] == "file"
        coord = lambda idx: float((S[idx].mean(0) - (np.append(L[idx].mean(0), 1.0) @ plane if use_plane else 0.0)) @ up)
        if S is not None and self.floor_fixed is not None:    # 띠 기준: 손끝이 띠보다 가장 낮게 있던 만큼 = 닿았을 때의 차이
            self.touch_hist.append(coord([4, 8]) - self.floor_fixed)
            del self.touch_hist[:-8000]
            if len(self.touch_hist) >= P["floor_min_n"]:
                est = float(np.percentile(self.touch_hist[-3000:], P["floor_pct"]))
                self.touch_off = est if self.touch_off is None else min(self.touch_off, est)
        if S is not None and self.floor_fixed is None:        # 책상: 손끝은 책상 아래로 못 가므로 가장 낮았던 곳이 책상
            tu = L[[4, 8]].mean(0)
            self.floor_hist.append((float(tu[0]), float(tu[1]), coord([4, 8])))
            del self.floor_hist[:-8000]
            self.floor_n += 1
            if len(self.floor_hist) >= P["floor_min_n"]:
                est = float(np.percentile([h[2] for h in self.floor_hist[-3000:]], P["floor_pct"]))
                self.floor_px = est if self.floor_px is None else min(self.floor_px, est)
                if self.floor_n % 20 == 0:
                    self._fit_floor()
        for k, idx in self.ANCHORS.items():
            raw = L[idx].mean(0)
            px = np.array([self.f_px[k][0](raw[0], t), self.f_px[k][1](raw[1], t)])
            if k in self.prev_px:
                d = px - self.prev_px[k]
                if np.linalg.norm(d) < P["jump_px"]:
                    self.pos[k][:2] += np.array([d @ fwd, d @ left]) * m_px * self._depth_k(self.pos[k][2])
            self.prev_px[k] = px
            if S is not None:
                self.pos[k][2] = self.f_z[k]((coord(idx) - (self.floor_at(raw) or 0.0)) * m_side, t)

        if S is not None:
            side_palm = float(np.linalg.norm(S[9] - S[0]))
            for k, tip in (("tips", S[[4, 8]].mean(0)), ("palm", S[9])):
                d = tip - S[0]
                if np.linalg.norm(d) > 0.6 * side_palm:
                    self.pitch[k] = self.f_pitch[k](side_tilt(d, up), t)
        src = "side"
        if W is not None:
            u, b = hand_u(W, fwd, left)
            a = P["u_smooth"]
            self.u = u if self.u is None else self.u + a * (u - self.u)
            self.b = b if self.b is None else self.b + a * (b - self.b)
            self.u, self.b = self.u / np.linalg.norm(self.u), self.b / np.linalg.norm(self.b)
        pitch = self.pitch[P["pitch_from"]]
        if S is None and pitch is None and self.u is not None:
            pitch, src = math.degrees(math.asin(float(np.clip(-self.u[2], -1, 1)))), "top"

        dt_h = 0.04 if getattr(self, "t_prev", None) is None else float(np.clip(t - self.t_prev, 1e-3, 0.3))
        self.t_prev = t
        thumb = self.pos["thumb"].copy()
        tilt_palm = None
        if S is not None:
            # 엄지(또는 엄지·검지 가운데) 높이 = 손목 높이 (덜 흔들림) + 천천히 평균 낸 (그 점 - 손목)
            zp = "tips" if P.get("z_point", "mid") == "mid" else "thumb"
            off = float(self.pos[zp][2] - self.pos["wrist"][2])
            if getattr(self, "th_off", None) is None:
                self.th_off = off
            self.th_off += (off - self.th_off) * dt_h / (P["thumb_z_tau_s"] + dt_h)
            d_k = float(np.linalg.norm(L[[5, 9]].mean(0) - L[0])) * m_px
            dz_k = float(self.pos["wrist"][2] - self.pos["knuckle"][2])
            if not hasattr(self, "f_tilt_palm"):
                self.f_tilt_palm = OneEuro(P["pitch_min_cutoff"], P["pitch_beta"])
            tilt_palm = self.f_tilt_palm(math.degrees(math.atan2(dz_k, max(d_k, 1e-4))), t)
        if getattr(self, "th_off", None) is not None:
            fused = float(self.pos["wrist"][2] + self.th_off)             # 손목 기준 (덜 흔들림, 공중에서 씀)
            low = float(min(self.pos["thumb"][2], self.pos["index"][2]))   # 두 손끝 중 낮은 쪽 (책상에 닿는 쪽)
            w = float(np.clip((low - 0.015) / 0.025, 0.0, 1.0))            # 1.5 cm 아래 = 낮은 쪽 그대로, 4 cm 위 = 손목 기준
            thumb[2] = (1 - w) * low + w * fused
        tilt, hand_len = None, None
        if S is not None:
            d_h = float(np.linalg.norm(L[[4, 8]].mean(0) - L[0])) * m_px
            dz = float(self.pos["wrist"][2] - self.pos["tips"][2])            # 손목이 손끝보다 높은 만큼
            hand_len = math.hypot(d_h, dz)
            if hand_len > 0.04:
                if not hasattr(self, "f_tilt"):
                    self.f_tilt = OneEuro(P["pitch_min_cutoff"], P["pitch_beta"])
                tilt = self.f_tilt(math.degrees(math.atan2(dz, d_h)), t)
        self.z_known = S is not None and self._desk_known()
        gap2d = float(np.linalg.norm(L[8] - L[4]) * m_px * self._depth_k(self.pos["tips"][2]))
        gap3d = None
        if W is not None:
            gap3d = float(np.linalg.norm(W[8] - W[4]) * P["palm_cm"] / 100 / max(float(np.linalg.norm(W[9] - W[0])), 0.03))
        gap = gap3d if (P["gap_from"] == "3d" and gap3d is not None) else gap2d
        # 2026-12-08: 손이 기울면 위 화면에서 손끝 두 점이 떨어져 보여 쥐고 있어도 3~4 cm 로 읽힘 (옆 화면은 0.6~1.3 cm).
        # 위 화면에서 손바닥이 평소보다 짧게 보이는 만큼 옆 화면 간격을 섞음.
        gap_side, top_q = None, None
        if S is not None and m_side:
            gap_side = float(np.linalg.norm(S[8] - S[4]) * m_side)
        if len(self.palm_top) >= 30:
            top_q = float(np.linalg.norm(L[9] - L[0])) / float(np.percentile(self.palm_top, 95))
        if P.get("gap_mix_side", True) and gap_side is not None and top_q is not None and P["gap_from"] != "3d":
            w_top = float(np.clip((top_q - 0.65) / 0.2, 0.0, 1.0))           # 0.85 넘게 평평 = 위 화면만, 0.65 아래 = 옆 화면만
            gap = w_top * gap2d + (1 - w_top) * min(gap2d, gap_side)       # 옆 화면은 줄이는 쪽으로만 (옆 화면도 가끔 튐)
        jaw = float(np.clip((gap - P["gap_closed_m"]) / (P["gap_open_m"] - P["gap_closed_m"]), 0, 1))
        # 2026-12-08: 쥠/폄 판별기 (선택 기능, 이 저장소에는 없음: pinch_model=True 이고 pinch_model.py 가 있을 때만). 있으면 잠금 대신 이걸로 쥠을 정함
        p_closed = None
        pm = self._pinch_model() if P.get("pinch_model", False) else None
        if pm is not None:
            p_closed = pm.p_closed(L, S)
            if p_closed is not None:
                self.p_hist = (getattr(self, "p_hist", []) + [p_closed])[-4:]     # 마지막 4장면 평균 (한 장면 튐 무시)
                pa = float(np.mean(self.p_hist))
                if pa > P.get("pinch_on", 0.6):
                    self.jaw_lock = True
                elif pa < P.get("pinch_off", 0.35):
                    self.jaw_lock = False
                if self.jaw_lock:
                    jaw = 0.0
        # 잠금: 한 번 닫히면 (간격 < gap_lock_close_m) 확실히 벌릴 때까지 (> gap_lock_open_m 가 0.3초) 닫힌 채로
        if P.get("gap_lock", True) and p_closed is None:
            if gap < P.get("gap_lock_close_m", 0.025):
                self.jaw_lock, self.jaw_open_t = True, None
            elif getattr(self, "jaw_lock", False):
                if gap > P.get("gap_lock_open_m", 0.040):                 # 2026-12-14: 0.045 -> 0.040 (synthetic test: a 4.5 cm gap read 4.0-4.5 cm, so the lock never opened)
                    self.jaw_open_t = self.jaw_open_t or t
                    if t - self.jaw_open_t >= P.get("gap_lock_open_s", 0.3):
                        self.jaw_lock = False
                else:
                    self.jaw_open_t = None
            if getattr(self, "jaw_lock", False):
                jaw = 0.0
        r = lambda v, n=4: None if v is None else [round(float(x), n) for x in v]
        return {"t": t, "v": RIG_VERSION, "engaged": bool(o.get("engaged")),
                "wrist": r(self.pos["wrist"]), "tips": r(self.pos["tips"]), "palm": r(self.pos["palm"]), "thumb": r(thumb),
                "tilt_palm": None if tilt_palm is None else round(float(tilt_palm), 1),
                "z_ok": S is not None, "h_ok": S is not None and self._desk_known(),
                "floor_px": None if self.floor_px is None else round(float(self.floor_at(L[[4, 8]].mean(0))), 1),
                "floor_cells": self.floor_cells, "floor_is_plane": self.floor_plane is not None, "pitch": None if pitch is None else round(float(pitch), 1),
                "pitch_palm": None if self.pitch["palm"] is None else round(float(self.pitch["palm"]), 1), "pitch_src": src,
                "u": r(self.u, 3), "b": r(self.b, 3), "gap_m": round(gap, 4), "gap2d_m": round(gap2d, 4), "gap_side_m": None if gap_side is None else round(gap_side, 4), "jaw_lock": bool(getattr(self, "jaw_lock", False)), "p_closed": None if p_closed is None else round(p_closed, 3),
                "gap3d_m": None if gap3d is None else round(gap3d, 4), "jaw": round(jaw, 3),
                "tilt": None if tilt is None else round(float(tilt), 1), "hand_len": None if hand_len is None else round(hand_len, 4),
                "m_per_px": round(m_px, 6), "m_per_px_side": None if m_side is None else round(m_side, 6)}


# ---------------------------------------------------------------- 팔 쪽
def _fk(q):
    """q: 관절 5개 rad -> 손목 관절 위치, 집게 끝, 집게 축, 숙임 각도(rad; 팔이 향한 쪽 기준, 아래로 +)"""
    tip, ax, _ = kin.fk(q)
    wp = kin.D.xpos[WB].copy()
    r = wp[:2] - SH
    n = np.linalg.norm(r)
    r = r / n if n > 1e-4 else np.array([math.cos(q[0]), -math.sin(q[0])])
    return wp, tip, ax, math.atan2(-ax[2], float(ax[:2] @ r))


def jaw_roll(q_deg, u, b, roll_now, lim, window=48.0):
    """집게가 벌어지는 방향이 손 U 의 가로 방향 b 와 가장 나란해지는 손목 회전(도). 지금 값 근처에서만 찾음 (집게는 180도 돌려도 같음)."""
    base = [q_deg[j] for j in JOINTS[:4]]
    xg = kin.fk(np.radians(base + [roll_now]))[1]
    uh, gh = float(np.hypot(u[0], u[1])), float(np.hypot(xg[0], xg[1]))
    w = min(1.0, uh / 0.5) * min(1.0, gh / 0.5)
    d = (math.atan2(xg[1], xg[0]) - math.atan2(u[1], u[0])) * w if uh > 1e-3 and gh > 1e-3 else 0.0
    c, s = math.cos(d), math.sin(d)
    bb = np.array([c * b[0] - s * b[1], s * b[0] + c * b[1], b[2]])
    best, br = -1.0, roll_now
    for r in np.arange(max(lim[0], roll_now - window), min(lim[1], roll_now + window) + 0.1, 4.0):
        v = abs(float(kin.fk(np.radians(base + [r]))[2] @ bb)) - 0.0012 * abs(r - roll_now)
        if v > best:
            best, br = v, float(r)
    return br


class ArmMap:
    def __init__(self, limits_deg, params=None):
        """limits_deg: {관절: (최소, 최대)} 도 (보정된 실제 범위)"""
        self.P = dict(DEFAULT, **(params or {}))
        try:                                                  # 팔이 책상을 직접 짚어서 잰 높이 (desk_probe.py). 있으면 그 값을 책상 높이로
            import json as _json
            from pathlib import Path as _Path
            touch = float(_json.loads((_Path(__file__).resolve().parent / "data" / "desk_probe.json").read_text(encoding="utf-8"))["touch_m"])
            if "desk_tip_m" not in (params or {}):
                self.P["desk_tip_m"] = touch - 0.0015         # 처음 닿는 높이보다 1.5 mm 더: 살짝 눌러서 확실히 닿게
            if "tip_floor_m" not in (params or {}):
                self.P["tip_floor_m"] = touch - 0.003
        except Exception:
            pass
        self.lim = {j: (float(limits_deg[j][0]), float(limits_deg[j][1])) for j in JOINTS}
        self.lo = np.radians([self.lim[j][0] for j in JOINTS])
        self.hi = np.radians([self.lim[j][1] for j in JOINTS])
        self.jp, self.jr = np.zeros((3, kin.M.nv)), np.zeros((3, kin.M.nv))
        self.reset()

    def reset(self):
        self.h0 = None
        self.z_bias = 0.0                                     # 처짐 보정으로 올린 높이 (guarded_follow 가 넣음)

    def solve(self, wp_target, pitch_deg, roll_deg, q_seed):
        """손목 관절을 wp_target 에 (관절 3개), 집게 숙임을 pitch_deg 로 (손목 굽힘), 회전은 roll_deg. 반환: q(rad 5), 못 간 거리 m"""
        q = np.array(q_seed, float)
        q[4] = float(np.clip(math.radians(roll_deg), self.lo[4], self.hi[4]))
        # 1) 공식으로 바로 풂 (두 마디 팔). 못 닿는 곳은 닿는 범위의 가장 가까운 곳으로. 반복 계산과 달리 끝까지 뻗어도 안 멈춤
        g, wrap = GEO, (lambda x: (x + math.pi) % (2 * math.pi) - math.pi)
        v = np.asarray(wp_target[:2], float) - SH
        rr = math.sqrt(max(float(v @ v) - g["lat"] ** 2, 1e-6))
        best = None
        for side in (1, -1):                                   # 팔이 목표 쪽을 봄 / 등지고 머리 위로 넘김
            pan = wrap(-(math.atan2(v[1], v[0]) - math.atan2(g["lat"], side * rr)))
            X, Z = side * rr - g["S"][0], float(wp_target[2]) - g["S"][1]
            Dm = float(np.clip(math.hypot(X, Z), abs(g["L1"] - g["L2"]) + 0.01, g["L1"] + g["L2"] - 0.006))
            gam = math.atan2(Z, X)
            c1 = float(np.clip((g["L1"] ** 2 + Dm ** 2 - g["L2"] ** 2) / (2 * g["L1"] * Dm), -1, 1))
            for sign in (1, -1):                               # 팔꿈치가 위로 / 아래로 꺾이는 답
                al = gam + sign * math.acos(c1)
                be = math.atan2(Dm * math.sin(gam) - g["L1"] * math.sin(al), Dm * math.cos(gam) - g["L1"] * math.cos(al))
                lift = wrap(al - g["a0"]) / g["s1"]
                elbow = wrap(be - g["b0"] - g["s2"] * lift) / g["s3"]
                cand = np.array([pan, lift, elbow])
                over = float(np.sum(np.maximum(0, self.lo[:3] - cand) + np.maximum(0, cand - self.hi[:3])))
                cost = over * 10 + float(np.abs(cand - q_seed[:3]).sum())
                if best is None or cost < best[0]:             # 범위 안이고 지금 자세에 가까운 답
                    best = (cost, cand)
        q[:3] = np.clip(best[1], self.lo[:3], self.hi[:3])
        # 2) 관절 범위에 걸려 조금 어긋난 경우만 몇 번 다듬음
        for _ in range(int(self.P["ik_iters"])):
            wp = _fk(q)[0]
            e = wp_target - wp
            n = float(np.linalg.norm(e))
            if n < 5e-4:
                break
            mujoco.mj_jacBody(kin.M, kin.D, self.jp, self.jr, WB)
            J = self.jp[:, :3]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(3), e * min(1.0, 0.05 / n))
            q[:3] = np.clip(q[:3] + np.clip(dq, -0.15, 0.15), self.lo[:3], self.hi[:3])
        want = math.radians(pitch_deg)
        for _ in range(3):
            ang = _fk(q)[3]
            err = (want - ang + math.pi) % (2 * math.pi) - math.pi
            if abs(err) < 1e-3:
                break
            q2 = q.copy()
            q2[3] += 0.01
            slope = ((_fk(q2)[3] - ang + math.pi) % (2 * math.pi) - math.pi) / 0.01
            if abs(slope) < 0.2:
                break
            q[3] = float(np.clip(q[3] + err / slope, self.lo[3], self.hi[3]))
        return q, float(np.linalg.norm(wp_target - _fk(q)[0]))

    def _pose_map(self):
        """자세 지도 (rig_map.py 가 만든 파일). 없으면 None -> 예전 방식으로 계산"""
        if not hasattr(self, "_pm"):
            try:
                import rig_map
                self._pm = rig_map.PoseMap()
            except Exception:
                self._pm = None
        return self._pm

    def solve_tip(self, tip_target, pitch_deg, roll_deg, q_seed):
        """집게 끝을 tip_target 에, 숙임을 pitch_deg 로. 손목->끝 벡터는 숙임·회전만으로 정해지므로 손목 자리를 바로 계산해서 solve() 에 넘김."""
        q = np.array(q_seed, float)
        q[4] = float(np.clip(math.radians(roll_deg), self.lo[4], self.hi[4]))
        wrap = lambda x: (x + math.pi) % (2 * math.pi) - math.pi
        q[3] += wrap(math.radians(pitch_deg) - _fk(q)[3]) / GEO["s4"]          # 관절 범위와 상관없이, 원하는 각도일 때의 모양
        wp, tip = _fk(q)[:2]
        r = np.array([math.cos(-q[0]), math.sin(-q[0])])
        lat = np.array([-r[1], r[0]])
        off_r, off_z, c_tip = float((tip - wp)[:2] @ r), float(tip[2] - wp[2]), float((tip[:2] - SH) @ lat)
        v = np.asarray(tip_target[:2], float) - SH
        rr = math.sqrt(max(float(v @ v) - c_tip ** 2, 1e-6))
        ang = math.atan2(v[1], v[0]) - math.atan2(c_tip, rr)                  # 팔이 향하는 방향 (집게 끝이 목표를 지나도록)
        r2 = np.array([math.cos(ang), math.sin(ang)])
        lat2 = np.array([-r2[1], r2[0]])
        wp_t = np.append(SH + (rr - off_r) * r2 + GEO["lat"] * lat2, float(tip_target[2]) - off_z)
        return self.solve(wp_t, pitch_deg, roll_deg, q_seed)

    def _step_split(self, pose, q_meas_deg, dt):
        """몸 = 손목 위치만, 손목 굽힘 = 손목 높이 - 손끝 높이, 회전 = U 가로 방향. 서로 영향을 주지 않음."""
        P = self.P
        aw, at = np.asarray(pose["wrist"], float), np.asarray(pose["tips"], float)
        h_ok = bool(pose.get("h_ok"))
        if self.h0 is None:                                   # 연결한 순간: 지금 실제 팔 자세에서 그대로 시작
            q0 = np.radians([q_meas_deg[j] for j in JOINTS])
            wp, tip, _, ang = _fk(q0)
            self.h0, self.q, self.r0 = aw.copy(), q0, wp.copy()
            self.w_cmd = wp.copy()                            # 내보내는 손목 관절 자리
            self.tz_cmd = float(tip[2])                       # 내보내는 집게 끝 높이
            self.t0_hand, self.t0_arm = float(at[2]), float(tip[2])
            self.pitch_out = float(np.clip(math.degrees(ang), *P["pitch_range"]))
            self.pitch_c, self.roll_c = self.pitch_out, float(q_meas_deg["roll"])
            self.dzw = self.dzt = None                        # 연결할 때의 높이 차이 (손목, 손끝): 손이 움직이는 만큼 줄어듦
            self.slipped, self.a_prev, self.dp = np.zeros(3), aw.copy(), 0.0
            self.tip_cmd = tip.copy()
        travel = float(np.linalg.norm(aw - self.a_prev))
        self.a_prev = aw.copy()
        lim = math.radians(P["joint_rate_dps"]) * dt * 0.8 + math.radians(0.5)

        # ---- 1) 손목 관절 목표: 손목이 움직인 만큼 (높이는 책상 기준 + 연결할 때의 차이)
        target = self.r0 + P["gain"] * (aw - self.h0)
        if h_ok:
            zw = P["gain"] * max(float(aw[2]), 0.0)
            if self.dzw is None:
                self.dzw = float(self.w_cmd[2] - zw)
            self.dzw -= float(np.sign(self.dzw)) * min(abs(self.dzw), P["settle_z"] * travel)
            target[2] = zw + self.dzw
        raw = target.copy()
        target[0] = float(np.clip(target[0], *P["wbox_x"]))
        target[1] = float(np.clip(target[1], *P["wbox_y"]))
        target[2] = float(np.clip(target[2], *P["wbox_z"]))
        rv = target[:2] - SH
        rn = float(np.linalg.norm(rv))
        if rn < P["wbox_rmin"]:                               # 받침에 너무 가까움: 바깥으로
            target[:2] = SH + (rv / rn if rn > 1e-4 else np.array([1.0, 0.0])) * P["wbox_rmin"]
        qf, _ = self.solve(target, self.pitch_out, self.roll_c, self.q)
        reached = _fk(qf)[0]
        e = target - reached
        n = float(np.linalg.norm(e))
        over = raw - target
        if n > P["slip_m"]:                                   # 팔이 못 가는 만큼도 기준점을 밀어 둠
            over = over + e * (1 - P["slip_m"] / n)
        if np.abs(over).max() > 1e-6:
            self.h0[:2] += over[:2] / P["gain"]
            self.slipped[:2] += over[:2] / P["gain"]
            if h_ok:
                self.dzw -= float(over[2])
            else:
                self.h0[2] += over[2] / P["gain"]
        # 관절이 따라올 수 있는 만큼만, 곧은 길로
        q = self.q
        for f in (1.0, 0.6, 0.35, 0.2, 0.1, 0.04):
            w_try = self.w_cmd + f * (reached - self.w_cmd)
            qc, _ = self.solve(w_try + [0, 0, self.z_bias], self.pitch_out, self.roll_c, self.q)
            if float(np.abs(qc[:3] - self.q[:3]).max()) <= lim:
                break
        self.w_cmd, q = w_try, qc

        # ---- 2) 집게 끝 높이: 손끝이 책상에서 뜬 높이 (+ 연결할 때의 차이). 책상에 닿으면 바로 맞춤
        if h_ok:
            zt = P["desk_tip_m"] + P["gain"] * max(float(at[2]), 0.0)
            if self.dzt is None:
                self.dzt = float(self.tz_cmd - zt)
            self.dzt -= float(np.sign(self.dzt)) * min(abs(self.dzt), P["settle_z"] * travel)
            if zt + self.dzt < P["tip_floor_m"]:
                self.dzt = P["tip_floor_m"] - zt
            if float(at[2]) <= 0.004 and self.dzt > 0:
                self.dzt = max(0.0, self.dzt - 0.25 * dt)
            tz = zt + self.dzt
        else:
            tz = self.t0_arm + P["gain"] * (float(at[2]) - self.t0_hand)
        tz = max(tz, P["tip_floor_m"])
        self.tz_cmd += float(np.clip(tz - self.tz_cmd, -P["z_rate_mps"] * dt, P["z_rate_mps"] * dt))

        # ---- 3) 손목 굽힘: (손목 높이 - 집게 끝 높이) 가 그렇게 되도록 하는 각도. 몸은 건드리지 않음
        sarg = float(np.clip((self.w_cmd[2] - self.tz_cmd) / GEO["Lg"], -1.0, 1.0))
        want = math.degrees(math.asin(sarg) - GEO["dg"])
        tip_now = _fk(q)[1]                                    # 지금 각도일 때의 실제 끝 높이로 한 번 더 다듬음 (집게 회전에 따른 차이)
        c = max(math.cos(math.radians(self.pitch_out) + GEO["dg"]), 0.3)
        want_fine = self.pitch_out + math.degrees((float(tip_now[2]) - self.z_bias - self.tz_cmd) / (GEO["Lg"] * c))
        if abs(want_fine - want) < 12:
            want = want_fine
        want = float(np.clip(want, *P["pitch_range"]))
        self.pitch_c = want
        self.pitch_out += float(np.clip(want - self.pitch_out, -P["pitch_rate_dps"] * dt, P["pitch_rate_dps"] * dt))
        # ---- 4) 손목 회전: U 가로 방향
        if P["follow_roll"] and pose.get("u") is not None:
            qd = {j: math.degrees(v) for j, v in zip(JOINTS, q)}
            want_r = jaw_roll(qd, np.asarray(pose["u"]), np.asarray(pose["b"]), self.roll_c, self.lim["roll"])
            self.roll_c += float(np.clip(want_r - self.roll_c, -P["roll_rate_dps"] * dt, P["roll_rate_dps"] * dt))
        q, _ = self.solve(self.w_cmd + [0, 0, self.z_bias], self.pitch_out, self.roll_c, q)
        wp, tip, _, ang = _fk(q)
        for _ in range(4):                                    # 손목 굽힘으로 원하는 끝 높이를 못 만들면 (관절 범위 끝), 모자란 만큼 손목 관절을 올림
            short = (self.tz_cmd + self.z_bias) - float(tip[2])
            if short < 0.002:
                break
            self.w_cmd[2] += short
            if self.dzw is not None:
                self.dzw += short
            else:
                self.h0[2] -= short / P["gain"]
            q, _ = self.solve(self.w_cmd + [0, 0, self.z_bias], self.pitch_out, self.roll_c, q)
            wp, tip, _, ang = _fk(q)
        self.q, self.tip_cmd = q, tip.copy()
        hp = pose.get("pitch")
        return {"q": {j: float(math.degrees(v)) for j, v in zip(JOINTS, q)}, "jaw": float(pose["jaw"]),
                "info": {"target": [round(float(tip[0]), 4), round(float(tip[1]), 4), round(float(self.tz_cmd + self.z_bias), 4)],
                         "wrist_target": [round(float(v), 4) for v in target], "wrist": [round(float(v), 4) for v in wp],
                         "tip": [round(float(v), 4) for v in tip], "miss_m": round(n, 4),
                         "pitch_cmd": round(self.pitch_c, 1), "pitch_got": round(math.degrees(ang), 1),
                         "pitch_hand": None if hp is None else round(float(hp), 1),
                         "roll_cmd": round(self.roll_c, 1), "z_abs": h_ok,
                         "dz": None if self.dzt is None else round(self.dzt, 4), "dzw": None if self.dzw is None else round(self.dzw, 4),
                         "dpitch": None, "pitch_fix": 0.0, "slipped": [round(float(v), 4) for v in self.slipped]}}

    def step(self, pose, q_meas_deg, dt):
        """pose: HandRig.update 결과, q_meas_deg: 지금 실제 관절 각도(도). 반환: None (따라가지 않음) | {q: 관절 목표(도), jaw, info}"""
        P = self.P
        if pose is None or not pose.get("engaged"):
            self.h0 = None
            return None
        if P["anchor"] == "split":
            return self._step_split(pose, q_meas_deg, dt)
        a = np.asarray(pose[P["anchor"]], float)
        if self.h0 is None:
            self.a_hold = a.copy()
        d_xy = a[:2] - self.a_hold[:2]                        # 작은 흔들림 무시: 이 폭을 넘은 만큼만 따라감
        n_xy = float(np.linalg.norm(d_xy))
        if n_xy > P["xy_deadband_m"]:
            self.a_hold[:2] += d_xy * (1 - P["xy_deadband_m"] / n_xy)
        d_z = float(a[2] - self.a_hold[2])
        if abs(d_z) > P["z_deadband_m"]:
            self.a_hold[2] += d_z - math.copysign(P["z_deadband_m"], d_z)
        if float(a[2]) <= 0.004 and self.a_hold[2] > a[2]:    # 책상에 닿을 때는 무시 구간 없이 바로 내려감
            self.a_hold[2] = max(float(a[2]), 0.0)
        tau = float(P.get("settle_tau_s", 0) or 0)
        k_t = min(1.0, dt / tau) if tau > 0 else 0.0           # 손이 멈춰 있어도 남은 차이를 천천히 없앰 (빠르게 떨리는 건 여전히 걸러짐)
        self.a_hold[2] += (float(a[2]) - self.a_hold[2]) * k_t
        a = self.a_hold.copy()
        if self.h0 is None:                                   # 연결한 순간: 지금 실제 팔 자세가 기준
            q0 = np.radians([q_meas_deg[j] for j in JOINTS])
            wp, tip, _, ang = _fk(q0)
            self.h0, self.q = a.copy(), q0
            self.r0 = wp if P["anchor"] == "wrist" else tip
            self.off = tip - wp
            self.pitch_c, self.roll_c = math.degrees(ang), float(q_meas_deg["roll"])
            self.pitch0_arm, self.pitch0_hand = self.pitch_c, pose.get("pitch")
            self.slipped = np.zeros(3)
            self.z_cmd = float(self.r0[2])
            self.dp = 0.0                                     # 손 각도에서 벗어난 양 (도)
            self.pitch_out = float(np.clip(self.pitch_c, *P["pitch_range"]))   # 실제로 내보내는 숙임 각도
            self.tip_cmd = tip.copy()                         # 실제로 내보내는 집게 끝 자리 (손 자리를 곧은 길로 따라감)
            self.dpm = None                                   # 연결할 때 지금 각도 - 지도의 편한 각도 (손이 움직이는 만큼 줄어듦)
            self.dz = None                                    # 연결할 때 팔 높이 - 손 높이 (손이 움직이는 만큼 줄어듦)
            self.dpitch = None                                # 연결할 때 팔 각도 - 손 각도
            self.a_prev = a.copy()
        travel = float(np.linalg.norm(a - self.a_prev))       # 이번 걸음에 손이 움직인 거리
        self.a_prev = a.copy()
        target = self.r0 + P["gain"] * (a - self.h0)
        if not pose.get("h_ok"):                              # desk height unknown (start, or side camera briefly lost): side z is absolute px x a changing scale
            self.h0[2] = a[2]                                 # -> keep the height being sent now (do not fall back to the height at engage)
            target[2] = self.z_cmd
        z_abs = P["z_mode"] == "abs" and P["anchor"] in ("tips", "thumb") and bool(pose.get("h_ok"))
        if z_abs:                                             # 손끝이 책상에서 뜬 높이 + (연결할 때의 차이, 점점 줄어듦)
            z_hand = P["desk_tip_m"] + P["gain"] * max(float(a[2]), 0.0)
            if self.dz is None:
                self.dz = float(self.tip_cmd[2] - z_hand)     # 지금 팔 높이에서 그대로 시작
            self.dz -= float(np.sign(self.dz)) * min(abs(self.dz), P["settle_z"] * travel)
            self.dz -= self.dz * k_t                          # 시간으로도 줄임
            if z_hand + self.dz < P["tip_floor_m"]:           # 책상에 막힘: 막힌 만큼은 바로 없앰 (손이 닿으면 집게도 닿게)
                self.dz = P["tip_floor_m"] - z_hand
            if float(a[2]) <= 0.004 and self.dz > 0:          # 손끝이 책상에 닿았는데 집게가 떠 있으면 빨리 내려 맞춤
                self.dz = max(0.0, self.dz - 0.25 * dt)
            target[2] = z_hand + self.dz
        self.z_cmd += float(np.clip(target[2] - self.z_cmd, -P["z_rate_mps"] * dt, P["z_rate_mps"] * dt))
        target[2] = self.z_cmd
        # 일하는 범위 밖으로 나간 목표는 범위 끝에 두고, 넘친 만큼 기준점을 밀어 둠 (손이 돌아오면 바로 반응)
        raw = target.copy()
        target[0] = float(np.clip(target[0], *P["box_x"]))
        target[1] = float(np.clip(target[1], *P["box_y"]))
        target[2] = float(min(target[2], P["box_z_max"]))
        v = target - np.array([SH[0], SH[1], GEO["S"][1]])
        n_v = float(np.linalg.norm(v))
        if n_v > P["box_r"]:                                  # beyond reach: shorten the horizontal part only, keep the height
            h = float(np.linalg.norm(v[:2]))
            h_max = math.sqrt(max(P["box_r"] ** 2 - float(v[2]) ** 2, 0.0))
            if h > 1e-6:
                target[:2] = SH + v[:2] * (h_max / h)
        over = raw - target
        if abs(over[0]) > 1e-6 or abs(over[1]) > 1e-6:
            self.h0[:2] += over[:2] / P["gain"]
            self.slipped[:2] += over[:2] / P["gain"]
        if abs(over[2]) > 1e-6:
            self.z_cmd = float(target[2])
            if not z_abs:
                self.h0[2] += over[2] / P["gain"]
        if P.get("hand_pitch_src", "tilt") == "tilt" and pose.get("tilt") is not None:
            # 2026-12-08: 손목->손끝 기울기 (위+옆 카메라). 손바닥 기울기는 5초 안에서도 50~80도씩 튀어 불안정했음.
            # 손을 완전히 세우면 70~79도로 읽힘 -> 집게 90도(수직)가 되게 1.25배
            hp = pose["tilt"] * P.get("hand_pitch_gain", 1.25) + P.get("hand_pitch_offset_deg", 0.0)
        elif P["anchor"] == "thumb" and pose.get("tilt_palm") is not None:               # 손바닥 기울기 + 고정값 (집게질해도 안 변함)
            hp = pose["tilt_palm"] + P["palm_tilt_offset_deg"]
        else:                                                 # 손목 -> 손끝 방향의 기울기 (없으면 옆 화면에서 읽은 각도)
            hp = pose.get("tilt") if pose.get("tilt") is not None else pose.get("pitch")
        if hp is not None:
            hand_pitch = float(np.clip(hp + P["pitch_offset_deg"], *P["pitch_range"]))
            if self.dpitch is None:
                self.dpitch = self.pitch_c - hand_pitch       # 지금 팔 각도에서 그대로 시작
                self.hp_prev, self.hp_hold = hand_pitch, hand_pitch
            if abs(hand_pitch - self.hp_hold) > P["pitch_deadband_deg"]:          # 2도 안쪽 흔들림은 무시
                self.hp_hold = hand_pitch - math.copysign(P["pitch_deadband_deg"], hand_pitch - self.hp_hold)
            turn = abs(self.hp_hold - self.hp_prev)           # 손목을 꺾은 양
            self.hp_prev = self.hp_hold
            self.dpitch -= float(np.sign(self.dpitch)) * min(abs(self.dpitch), P["settle_pitch_dpm"] * travel + P["settle_pitch_turn"] * turn)
            want = float(np.clip(self.hp_hold + self.dpitch, *P["pitch_range"]))
            self.pitch_c += float(np.clip(want - self.pitch_c, -P["pitch_rate_dps"] * dt, P["pitch_rate_dps"] * dt))
        if P["follow_roll"] and pose.get("u") is not None:
            qd = {j: math.degrees(v) for j, v in zip(JOINTS, self.q)}
            want = jaw_roll(qd, np.asarray(pose["u"]), np.asarray(pose["b"]), self.roll_c, self.lim["roll"])
            self.roll_c += float(np.clip(want - self.roll_c, -P["roll_rate_dps"] * dt, P["roll_rate_dps"] * dt))

        if P["anchor"] == "wrist":
            q, miss = self.solve(target, self.pitch_c, self.roll_c, self.q)
            wp, tip = _fk(q)[:2]
            if tip[2] < P["tip_floor_m"]:                     # 집게 끝이 책상 아래면 손목을 그만큼 올림
                q, miss = self.solve(target + [0, 0, P["tip_floor_m"] - tip[2]], self.pitch_c, self.roll_c, q)
                wp, tip = _fk(q)[:2]
            reached = wp
        else:                                                 # 집게 끝을 목표에
            target = np.array([target[0], target[1], max(target[2], P["tip_floor_m"]) + self.z_bias])
            lim = math.radians(P["joint_rate_dps"]) * dt * 0.8 + math.radians(0.5)     # 이번 걸음에 관절이 갈 수 있는 각도

            def trial(tip_t, pt):
                qc, _ = self.solve_tip(tip_t, pt, self.roll_c, self.q)
                return qc, float(np.linalg.norm(tip_t - _fk(qc)[1])), float(np.abs(qc[:4] - self.q[:4]).max())

            def roomy(qc):                                      # 팔꿈치·손목이 범위 끝에서 떨어져 있나 (끝에 몰린 자세는 조금만 움직여도 막힘)
                m = math.radians(P["limit_margin_deg"])
                return bool(np.all(qc[2:4] > self.lo[2:4] + m) and np.all(qc[2:4] < self.hi[2:4] - m))

            pm = self._pose_map() if P["use_map"] else None
            moved = False
            q = self.q
            if pm is not None:
                # 1) 지도: 그 자리에서 닿는 각도 범위와 편한 각도. 못 닿는 자리면 가장 가까운 닿는 자리로
                rv = target[:2] - SH
                rn = max(float(np.linalg.norm(rv)), 1e-6)
                lo_g, hi_g, best_g, r2, z2 = pm.look(rn, float(target[2] - self.z_bias))
                reached = np.array([SH[0] + rv[0] / rn * r2, SH[1] + rv[1] / rn * r2, z2 + self.z_bias])
                if getattr(self, "dpm", None) is None:
                    self.dpm = self.pitch_out - best_g          # 연결할 때: 지금 각도에서 그대로 시작
                self.dpm -= float(np.sign(self.dpm)) * min(abs(self.dpm), P["settle_pitch_dpm"] * travel)
                want_p = (self.pitch_c if (P["wrist_follow"] and hp is not None) else best_g + self.dpm)
                goal = float(np.clip(want_p, min(lo_g + 2, hi_g), max(hi_g - 2, lo_g)))
                q_goal = self.solve_tip(reached, goal, self.roll_c, self.q)[0]
                # 2) 위치: 곧은 길로, 관절이 따라올 수 있는 만큼만. 각도는 지나가는 자리마다 닿는 범위 안으로
                for f in (1.0, 0.6, 0.35, 0.2, 0.1, 0.04):
                    tip_try = self.tip_cmd + f * (reached - self.tip_cmd)
                    lo_t, hi_t, _, _, _ = pm.look(float(np.linalg.norm(tip_try[:2] - SH)), float(tip_try[2] - self.z_bias))
                    p_try = float(np.clip(self.pitch_out, min(lo_t + 1, hi_t), max(hi_t - 1, lo_t)))
                    qc, miss_c, jump = trial(tip_try, p_try)
                    if jump <= lim and miss_c < 0.004:
                        self.tip_cmd, self.pitch_out, q, moved = tip_try, p_try, qc, True
                        break
                # 3) 각도: 목표 각도 쪽으로, 닿고 관절이 따라올 수 있는 걸음만
                p_before = self.pitch_out
                if abs(goal - self.pitch_out) > 0.3:
                    lo_c, hi_c, _, _, _ = pm.look(float(np.linalg.norm(self.tip_cmd[:2] - SH)), float(self.tip_cmd[2] - self.z_bias))
                    step_to = self.pitch_out + float(np.clip(goal - self.pitch_out, -P["pitch_rate_dps"] * dt, P["pitch_rate_dps"] * dt))
                    step_to = float(np.clip(step_to, min(lo_c + 1, hi_c), max(hi_c - 1, lo_c)))
                    for f in (1.0, 0.5, 0.25, 0.1):
                        pt = self.pitch_out + f * (step_to - self.pitch_out)
                        qc = self.solve_tip(self.tip_cmd, pt, self.roll_c, q)[0]
                        if float(np.linalg.norm(self.tip_cmd - _fk(qc)[1])) < 0.004 and float(np.abs(qc[:4] - self.q[:4]).max()) <= lim * 1.5:
                            self.pitch_out, q = pt, qc
                            moved = moved or abs(pt - p_before) > 0.05     # 0 걸음은 진행이 아님 (아니면 4) 빠져나오기가 영영 안 돎)
                            break
            else:
                # 1) 손이 가리키는 자리에 닿을 수 있나 + 손 각도에 가장 가까운 '여유 있게 닿는' 각도
                goal, q_goal, reached, tight, best_miss = None, None, None, None, 9.0
                for dp in (0, 5, -5, 10, -10, 15, -15, 20, -20, 30, -30, 40, -40, 50, -50, 60, -60):
                    qc, miss_c, _ = trial(target, self.pitch_c + dp)
                    if miss_c < 0.003:
                        if roomy(qc):
                            goal, q_goal, reached = self.pitch_c + dp, qc, target
                            break
                        if tight is None:
                            tight = (self.pitch_c + dp, qc)
                    if miss_c < best_miss:
                        best_miss, best_q = miss_c, qc
                if goal is None and tight is not None:              # 여유 있는 답이 없으면 겨우 닿는 답이라도
                    (goal, q_goal), reached = tight, target
                if reached is None:
                    reached = _fk(best_q)[1]
                if q_goal is None:                                  # 닿는 답이 없음: 가장 가까이 가는 자세라도 목표 자세로 (끼지 않게)
                    q_goal = best_q
                # 2) 위치: 명령 자리를 목표 쪽으로, 관절이 따라올 수 있는 만큼만 (곧은 길 위에서). 지금 각도로 닿는 걸음만
                for f in (1.0, 0.6, 0.35, 0.2, 0.1, 0.04):
                    tip_try = self.tip_cmd + f * (reached - self.tip_cmd)
                    qc, miss_c, jump = trial(tip_try, self.pitch_out)
                    if jump <= lim and miss_c < 0.004:
                        self.tip_cmd, q, moved = tip_try, qc, True
                        break
                # 3) 각도: 목표 각도 쪽으로, 역시 닿고 관절이 따라올 수 있는 걸음만
                if goal is not None and abs(goal - self.pitch_out) > 0.3:
                    step_to = self.pitch_out + float(np.clip(goal - self.pitch_out, -P["pitch_rate_dps"] * dt, P["pitch_rate_dps"] * dt))
                    for f in (1.0, 0.5, 0.25, 0.1):
                        pt = self.pitch_out + f * (step_to - self.pitch_out)
                        qc = self.solve_tip(self.tip_cmd, pt, self.roll_c, q)[0]
                        if float(np.linalg.norm(self.tip_cmd - _fk(qc)[1])) < 0.004 and float(np.abs(qc[:4] - self.q[:4]).max()) <= lim * 1.5:
                            self.pitch_out, q, moved = pt, qc, True
                            break
            # 4) 둘 다 막힘: 목표 자세 쪽으로 관절을 조금씩 직접 옮겨 빠져나옴. 집게 끝이 책상 아래로 가는 걸음은 안 감
            if not moved and q_goal is not None:
                qn = self.q.copy()
                qn[:4] += np.clip(q_goal[:4] - self.q[:4], -lim, lim)
                wp_n, tip_n, _, ang_n = _fk(qn)
                if tip_n[2] >= P["tip_floor_m"] - 0.002:
                    q, self.tip_cmd = qn, tip_n.copy()
                    self.pitch_out = float(np.clip(math.degrees(ang_n), *P["pitch_range"]))
            self.dp = self.pitch_out - self.pitch_c
            wp, tip = _fk(q)[:2]
        e = target - reached
        n = float(np.linalg.norm(e))
        if n > P["slip_m"]:                                   # 팔이 못 가는 만큼 기준점을 밀어 둠 -> 손이 돌아오면 바로 반응
            shift = e * (1 - P["slip_m"] / n) / P["gain"]
            if z_abs:
                shift[2] = 0.0                                # 높이는 책상 기준이라 밀지 않음
            self.h0 += shift
            self.slipped += shift
        self.q = q
        ang = _fk(q)[3]
        return {"q": {j: float(math.degrees(v)) for j, v in zip(JOINTS, q)}, "jaw": float(pose["jaw"]),
                "info": {"target": [round(float(v), 4) for v in target], "wrist": [round(float(v), 4) for v in wp],
                         "tip": [round(float(v), 4) for v in tip], "miss_m": round(n, 4),
                         "pitch_cmd": round(self.pitch_c, 1), "pitch_got": round(math.degrees(ang), 1),
                         "roll_cmd": round(self.roll_c, 1), "z_abs": z_abs, "dz": None if self.dz is None else round(self.dz, 4),
                         "dpitch": None if self.dpitch is None else round(self.dpitch, 1), "pitch_fix": round(getattr(self, "dp", 0.0), 1), "slipped": [round(float(v), 4) for v in self.slipped]}}


# ---------------------------------------------------------------- 기본 자세 / 접는 자세로 가는 길
HOME = dict(pan=0.0, lift=-30.0, elbow=64.0, wrist=14.0, roll=0.0)       # 기본 자세: 집게 끝이 받침 앞 25 cm, 높이 3 cm
FOLD = dict(pan=0.0, lift=-92.0, elbow=86.0, wrist=56.0, roll=0.0)       # 재울 때 접는 자세


def way_home(q0, lim, fold=False):
    """지금 자세 q0(도) -> 지나갈 자세들: 1) 집게 끝이 낮으면 그 자리에서 곧게 위로 12 cm 까지 2) 팔 모양만 기본으로 3) 어깨 회전 0  (fold 면 4) 접기)"""
    way = []
    amap = ArmMap(lim)
    q = np.radians([q0[j] for j in JOINTS])
    wp, tip, _, ang = _fk(q)
    if tip[2] < 0.10 and np.hypot(tip[0], tip[1]) > 0.12:
        for z in np.arange(tip[2] + 0.02, 0.121, 0.02):
            qn, _ = amap.solve_tip(np.array([tip[0], tip[1], z]), math.degrees(ang), q0["roll"], q)
            if np.linalg.norm(_fk(qn)[1] - [tip[0], tip[1], z]) > 0.01 or np.abs(qn - q).max() > math.radians(35):
                break                              # 그 각도로는 더 못 올림: 여기까지만
            q = qn
            way.append({j: float(math.degrees(v)) for j, v in zip(JOINTS, q)})
    way.append(dict(HOME, pan=way[-1]["pan"] if way else q0["pan"]))
    way.append(dict(HOME))
    if fold:
        way.append(dict(FOLD))
    return way


def path_points(q0, way, step=2.0):
    """자세 사이를 관절 각도로 곧게 이어 촘촘히 (step 도 간격)"""
    out, cur = [], dict(q0)
    for w in way:
        n = max(1, int(max(abs(w[j] - cur[j]) for j in JOINTS) / step))
        for k in range(1, n + 1):
            out.append({j: cur[j] + (w[j] - cur[j]) * k / n for j in JOINTS})
        cur = w
    return out
