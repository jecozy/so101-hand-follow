"""Two-camera hand tracker for the SO-101 hand follow.

    python track.py

Top camera (looking down at the desk) + side camera (looking at the hand from the side).
MediaPipe finds the 21 hand points in both images; rig.HandRig turns them into a hand pose
(fingertip position and height, hand tilt, U direction of thumb + index, pinch gap).
The pose is written to data/state.json every frame; follow.py reads it and drives the arm (or the virtual arm).

Use: hold the thumb + index tip still for 0.7 s over the desk = connect (clutch). Move = the arm moves the same
distance from where it is. Pinch = gripper. Hand gone = disconnect.
Keys in the window: q = quit, f = find the desk height again, c = measure the side camera 'up' again (side_up = auto).
"""
import json
import math
import sys
import threading
import time

import paths  # noqa: F401  (sets the working folder first)

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import mediapipe as mp
    mp.solutions.hands
except (ImportError, AttributeError):
    sys.exit("mediapipe 0.10.21 이 필요해요:  pip install -r requirements.txt")

import rig

OUT = paths.DATA
DESK = OUT / "side_desk.json"                 # side camera 'up' direction (only when side_up = auto)
FLOOR = OUT / "rig_floor.json"                # desk height in the side image, learned from the fingertips (reused for 12 h)
DIRS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
ENGAGE_STILL_S, ENGAGE_STILL_PX, LOST_S = 0.7, 12, 0.5


def font(size):
    for f in (r"C:\Windows\Fonts\malgunbd.ttf", "/System/Library/Fonts/AppleSDGothicNeo.ttc",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


FONT = font(16)


class OneEuro:
    def __init__(self, mc, beta, dc=1.0):
        self.mc, self.beta, self.dc, self.x, self.dx, self.t = mc, beta, dc, None, 0.0, None

    @staticmethod
    def _a(c, dt):
        r = 2 * math.pi * c * dt
        return r / (r + 1)

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.t = x, t
            return x
        dt = max(t - self.t, 1e-3)
        self.t = t
        dx = (x - self.x) / dt
        self.dx += self._a(self.dc, dt) * (dx - self.dx)
        self.x += self._a(self.mc + self.beta * abs(self.dx), dt) * (x - self.x)
        return self.x


class Gate:
    """A big jump in one frame is accepted only after it stays there for `frames` frames (hand-detection flicker)."""
    def __init__(self):
        self.ok, self.cand, self.n = None, None, 0

    def __call__(self, x, thr, frames):
        if self.ok is None or abs(x - self.ok) <= thr:
            self.ok, self.n = x, 0
            return x
        self.n = self.n + 1 if self.cand is not None and abs(x - self.cand) <= thr else 1
        self.cand = x
        if self.n >= frames:
            self.ok, self.n = x, 0
        return self.ok


def open_cam(i, w, h):
    cap = cv2.VideoCapture(i, cv2.CAP_MSMF if sys.platform == "win32" else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    if not cap.isOpened():
        cap.release()
        return None
    for _ in range(5):
        cap.read()
    return cap


class SideCam(threading.Thread):
    """Reads the side camera in its own thread. self.latest = seen, t, L (21x2 px), W (21x3 m), pinch, palm_px."""

    def __init__(self, index, w, h):
        super().__init__(daemon=True)
        self.index, self.w, self.h = index, w, h
        self.cap = open_cam(index, w, h)
        self.hands = mp.solutions.hands.Hands(max_num_hands=1, model_complexity=0,
                                              min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.latest, self.frame, self.stop = {"seen": False, "t": 0.0}, None, False
        self.ok_t = time.time() if self.cap is not None else 0.0

    @property
    def connected(self):
        return self.cap is not None and time.time() - self.ok_t < 1.5

    def run(self):
        last_try = 0.0
        while not self.stop:
            if self.cap is None or time.time() - self.ok_t > 3.0:     # unplugged / not there yet: retry every 2 s
                if time.time() - last_try < 2.0:
                    time.sleep(0.1)
                    continue
                last_try = time.time()
                if self.cap is not None:
                    self.cap.release()
                self.frame, self.cap = None, open_cam(self.index, self.w, self.h)
                if self.cap is not None:
                    self.ok_t = time.time()
                continue
            self.cap.grab()
            ok, f = self.cap.retrieve()
            if not ok:
                time.sleep(0.02)
                continue
            self.ok_t = time.time()
            rr = self.hands.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            r, rw = rr.multi_hand_landmarks, getattr(rr, "multi_hand_world_landmarks", None)
            out = {"seen": False, "t": time.time()}
            if r:
                L = np.array([[p.x * self.w, p.y * self.h] for p in r[0].landmark])
                out.update(seen=True, L=L, pinch=L[[4, 8]].mean(0), palm_px=float(np.linalg.norm(L[0] - L[9])),
                           W=np.array([[p.x, p.y, p.z] for p in rw[0].landmark]) if rw else None)
            self.latest, self.frame = out, f
            time.sleep(0.005)


class DeskStrip:
    """Optional (config desk_strip): a dark strip lying on a white desk, seen by the side camera = height 0."""

    def __init__(self):
        self.t, self.good_t, self.hist, self.y, self.x, self.away, self.line = 0.0, 0.0, [], None, None, None, None

    @staticmethod
    def find(img):
        h, w = img.shape[:2]
        g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
        k, up = max(2, int(round(2 * h / 360))), max(6, int(round(12 * h / 360)))
        y0, y1 = int(h * 0.3), int(h * 0.95)
        d = g[y0 + k:y1 + k] - g[y0 - k:y1 - k]
        xs, ys = [], []
        for x in range(2, w - 2, max(2, w // 120)):
            j = int(d[:, x].argmax())
            yj = y0 + j
            if d[j, x] < 40 or yj + 2 * k >= h or g[yj + 2 * k, x] < 190:
                continue
            seg = g[max(yj - up, 0):yj + 1, x]
            if g[yj + 2 * k, x] - seg.min() < 70:
                continue
            xs.append(x)
            ys.append(max(yj - up, 0) + int(seg.argmin()))
        if len(xs) < 10:
            return None
        xs, ys = np.array(xs, float), np.array(ys, float)
        keep = np.abs(ys - np.median(ys)) <= max(4.0, 6 * h / 480)
        for _ in range(2):
            if keep.sum() < 10:
                return None
            a_, b_ = np.polyfit(xs[keep], ys[keep], 1)
            keep = np.abs(ys - (a_ * xs + b_)) <= max(3.0, 4 * h / 480)
        if keep.sum() < 10 or (xs[keep].max() - xs[keep].min()) < 0.3 * w or abs(a_) > 0.15:
            return None
        return (float(a_), float(b_)), (int(xs[keep].min()), int(xs[keep].max()))

    def at(self, x=None):
        if self.line is None:
            return None
        return self.line[0] * float((self.x[0] + self.x[1]) / 2 if x is None else x) + self.line[1]

    def update(self, img, now):
        if img is None or now - self.t < 0.5:
            return self.y
        self.t = now
        r = self.find(img)
        yc = None if r is None else r[0][0] * (r[1][0] + r[1][1]) / 2 + r[0][1]
        if r is not None and self.y is not None and abs(yc - self.y) > 10:
            self.away = self.away or now
            if now - self.away < 8:
                return self.y
            self.hist = []
        self.away = None
        if r is not None:
            self.hist = (self.hist + [r[0]])[-5:]
            H = np.array(self.hist)
            self.line, self.x, self.good_t = (float(np.median(H[:, 0])), float(np.median(H[:, 1]))), r[1], now
            self.y = self.at()
        elif now - self.good_t > 30:
            self.y, self.x, self.line, self.hist = None, None, None, []
        return self.y


class UpCalib:
    """side_up = auto: measure which way is 'up' in the side image. Rest the joined fingertips on the desk,
    hold 0.5 s, then lift them straight up ~5 cm and hold 1 s."""

    def __init__(self):
        self.base, self.base_s, self.lift_s = None, [], []

    def step(self, now, top_px, side_px, gap_m):
        if gap_m >= 0.03:                                     # fingertips must stay together
            self.base, self.base_s, self.lift_s = None, [], []
            return None
        if self.base is None:
            self.base_s = [v for v in self.base_s + [(now, top_px.copy(), side_px.copy())] if now - v[0] < 0.75]
            if len(self.base_s) >= 4 and now - self.base_s[0][0] > 0.45:
                pts = np.array([v[1] for v in self.base_s])
                if np.ptp(pts, axis=0).max() < 6 and np.ptp([v[2] for v in self.base_s], axis=0).max() < 8:
                    self.base = (np.median(pts, axis=0), np.median([v[2] for v in self.base_s], axis=0))
            return None
        if np.linalg.norm(top_px - self.base[0]) > 30:        # moved sideways: start again
            self.base, self.base_s, self.lift_s = None, [], []
            return None
        lift = side_px - self.base[1]
        if np.linalg.norm(lift) < 14:
            self.lift_s = []
            return None
        self.lift_s = [v for v in self.lift_s + [(now, lift)] if now - v[0] <= 1.0]
        if len(self.lift_s) >= 6 and now - self.lift_s[0][0] >= 0.55:
            L = np.array([v[1] for v in self.lift_s])
            m = np.median(L, axis=0)
            if np.percentile(np.linalg.norm(L - m, axis=1), 80) < max(4.5, np.linalg.norm(m) * 0.10):
                return (m / np.linalg.norm(m)).tolist()
        return None

    def text(self):
        return ("1. 엄지·검지 끝을 붙여 책상에 대고 잠깐 멈추세요" if self.base is None else
                "2. 그대로 손끝을 곧게 5 cm 들어 1초 멈추세요")


def load_up(cfg):
    if cfg["side_up"] in DIRS:
        return list(DIRS[cfg["side_up"]])
    try:
        up = json.loads(DESK.read_text(encoding="utf-8"))["up"]
        if np.shape(up) == (2,) and abs(np.linalg.norm(up) - 1) < 0.01:
            return up
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def text_lines(img_bgr, lines, x=6, y=6):
    im = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(im)
    for i, (t, c) in enumerate(lines):
        dr.text((x, y + 22 * i), t, font=FONT, fill=c, stroke_width=2, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def main():
    cfg = paths.config()
    W, H = cfg["camera_size"]
    a, b = int(cfg["cams"][0]), int(cfg["cams"][1])
    ca = open_cam(a, W, H)
    if ca is None:
        sys.exit(f"위 카메라 {a}번을 열 수 없어요. python cam_check.py 로 번호를 확인하고 config.json 의 cams 를 고치세요.")
    side = SideCam(b, W, H)
    if side.cap is None:
        print(f"옆 카메라 {b}번을 못 열었어요 - 꽂으면 저절로 다시 붙어요", flush=True)
    side.start()
    up = load_up(cfg)
    upcal = None if up else UpCalib()
    strip = DeskStrip() if cfg.get("desk_strip") else None

    floor0 = cells0 = top0 = up0 = None
    try:
        fl = json.loads(FLOOR.read_text(encoding="utf-8"))
        if time.time() - fl["t"] < 12 * 3600 and fl.get("cams") == [a, b] and fl.get("size") == [W, H]:
            floor0, cells0, top0, up0 = float(fl["floor_px"]), fl.get("cells"), fl.get("m_top"), fl.get("m_up")
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if floor0 is not None:
        print("지난번 책상 높이를 이어 써요 (카메라를 옮겼으면 창에서 f)", flush=True)
    rig_params = {k: v for k, v in (cfg.get("rig") or {}).items() if k != "lost"}
    hrig = rig.HandRig(dict(rig_params, palm_cm=cfg["palm_cm"], top_cam_height_m=float(cfg["top_cam_height_cm"]) / 100, floor_px0=floor0, floor_cells0=cells0,
                            top_scale0=top0, up_scale0=up0))
    hands = mp.solutions.hands.Hands(max_num_hands=1, model_complexity=0,
                                     min_detection_confidence=0.6, min_tracking_confidence=0.6)
    draw = mp.solutions.drawing_utils
    fu, fv, gu, gv = OneEuro(3.5, 0.12), OneEuro(3.5, 0.12), Gate(), Gate()
    hist, wrist_hist, engaged, fwd, seen_t = [], [], False, None, 0.0
    floor_saved, n, fps, t_fps = None, 0, 0.0, time.time()
    win = "SO-101 hand follow - track (q = quit)"
    print(f"위 카메라 {a}번, 옆 카메라 {b}번. 손끝을 0.7초 멈추면 연결, q = 끝", flush=True)

    while True:
        ca.grab()
        ok, fa = ca.retrieve()
        if not ok:
            time.sleep(0.02)
            continue
        now = time.time()
        sd, fb = side.latest, side.frame
        side_ok = bool(sd.get("seen")) and now - sd["t"] < 0.4
        mpr = hands.process(cv2.cvtColor(fa, cv2.COLOR_BGR2RGB))
        res, wres = mpr.multi_hand_landmarks, getattr(mpr, "multi_hand_world_landmarks", None)
        L = mid = None
        if res:
            L = np.array([[p.x * W, p.y * H] for p in res[0].landmark])
            raw = L[[4, 8]].mean(0)
            mid = np.array([fu(gu(raw[0], 0.15 * W, 3), now), fv(gv(raw[1], 0.15 * W, 3), now)])
            wrist_hist = (wrist_hist + [L[0].copy()])[-600:]
            seen_t = now
            hist = [h for h in hist + [(now, mid.copy())] if now - h[0] < ENGAGE_STILL_S + 0.3]
            palm_px = float(np.linalg.norm(L[0] - L[9]))
            gap_m = float(np.linalg.norm(L[8] - L[4])) * cfg["palm_cm"] / 100 / max(palm_px, 1.0)
            if upcal is not None:
                engaged, hist = False, []
                if side_ok:
                    got = upcal.step(now, raw, sd["pinch"], gap_m)
                    if got:
                        up, upcal = got, None
                        DESK.write_text(json.dumps({"up": up, "t": now}), encoding="utf-8")
                        print("옆 카메라 '위' 방향 저장:", np.round(up, 2).tolist(), flush=True)
            if not engaged and upcal is None:
                pts = np.array([h[1] for h in hist if now - h[0] <= ENGAGE_STILL_S])
                if (hist and now - hist[0][0] >= ENGAGE_STILL_S and len(pts) > 4
                        and np.linalg.norm(pts - pts.mean(0), axis=1).max() < ENGAGE_STILL_PX):
                    engaged = True
                    if cfg["top_forward"] in DIRS:
                        new_fwd = np.array(DIRS[cfg["top_forward"]], float)
                    else:
                        # the edge the arm comes in from = where the person is -> robot forward is the opposite way
                        edge = None
                        if len(wrist_hist) >= 15:
                            mu, mv = np.mean(wrist_hist, axis=0)
                            dist = {(1.0, 0.0): mu, (-1.0, 0.0): W - mu, (0.0, 1.0): mv, (0.0, -1.0): H - mv}
                            order = sorted(dist, key=dist.get)
                            if dist[order[1]] - dist[order[0]] > 40:
                                edge = order[0]
                        if edge is not None:
                            new_fwd = np.array(edge)
                        elif fwd is not None:
                            new_fwd = fwd
                        else:
                            d = L[9] - L[0]
                            new_fwd = np.array([np.sign(d[0]), 0.0]) if abs(d[0]) > abs(d[1]) else np.array([0.0, np.sign(d[1])])
                    if fwd is None or tuple(new_fwd) != tuple(fwd):
                        print("로봇 앞쪽 = 위 카메라 화면의", [k for k, v in DIRS.items() if tuple(new_fwd) == v][0],
                              "쪽 (틀리면 config.json top_forward 를 up/down/left/right 로)", flush=True)
                    fwd = new_fwd
                    print("연결", flush=True)
        elif now - seen_t > LOST_S:
            if engaged:
                print("손 사라짐", flush=True)
            engaged, hist = False, []

        top_W = np.array([[p.x, p.y, p.z] for p in wres[0].landmark]) if (res and wres) else None
        obs = {"t": now, "top": L, "top_w": top_W,
               "side": sd.get("L") if side_ok else None, "side_w": sd.get("W") if side_ok else None,
               "side_age": now - sd["t"], "fwd": None if fwd is None else fwd.tolist(),
               "desk": {"up": up} if up else None, "engaged": bool(engaged and upcal is None)}
        if strip is not None:
            sy = strip.update(fb, now)
            if sy is not None and side_ok:
                sy = strip.at(float(sd["pinch"][0]))
            hrig.floor_fixed = None if (sy is None or not up) else float(np.array([0.0, sy]) @ np.asarray(up))
        pose = hrig.update(obs)
        if hrig.floor_px is not None and (hrig.floor_px, hrig.floor_plane) != floor_saved and n % 20 == 0:
            floor_saved = (hrig.floor_px, hrig.floor_plane)
            try:
                tmp = FLOOR.with_suffix(".tmp")
                tmp.write_text(json.dumps({"floor_px": float(hrig.floor_px), "cells": hrig.floor_pts, "t": now,
                                           "m_top": hrig.m_top, "m_up": hrig.m_up,
                                           "cams": [a, b], "size": [W, H]}), encoding="utf-8")
                tmp.replace(FLOOR)
            except OSError:
                pass
        n += 1
        if now - t_fps > 2:
            fps, n, t_fps = n / (now - t_fps), 0, now
        try:
            tmp = OUT / "state.tmp.json"
            tmp.write_text(json.dumps({"t": now, "fps": round(fps, 1), "mode": "top", "seen": bool(res),
                                       "engaged": bool(engaged), "side_seen": side_ok, "side_cam": side.connected,
                                       "desk_cal": upcal is not None, "rig": pose}, ensure_ascii=False), encoding="utf-8")
            tmp.replace(paths.STATE)
        except OSError:                                       # the follower is reading it right now: skip one frame
            pass

        # ---- window: top camera above, side camera below
        va = fa.copy()
        if res:
            draw.draw_landmarks(va, res[0], mp.solutions.hands.HAND_CONNECTIONS)
            cv2.line(va, tuple(int(v) for v in L[4]), tuple(int(v) for v in L[8]), (255, 0, 255), 3)
            cv2.circle(va, tuple(int(v) for v in mid), 9, (0, 255, 255), 2)
        if fwd is not None:
            cv2.arrowedLine(va, (60, 120), tuple(int(v) for v in np.array([60, 120]) + fwd * 45), (0, 230, 255), 4, tipLength=0.35)
        vb = fb.copy() if fb is not None else np.zeros_like(fa)
        if side_ok:
            Ls = sd["L"]
            for i0, i1 in ((0, 5), (5, 8), (0, 2), (2, 4), (0, 9), (0, 17)):
                cv2.line(vb, tuple(int(v) for v in Ls[i0]), tuple(int(v) for v in Ls[i1]), (255, 255, 255), 2)
            cv2.circle(vb, tuple(int(v) for v in sd["pinch"]), 8, (0, 255, 255), 2)
        if up:
            cv2.arrowedLine(vb, (40, H - 40), tuple(int(v) for v in np.array([40, H - 40]) + np.asarray(up) * 45),
                            (0, 200, 0), 3, tipLength=0.35)
        if strip is not None and strip.line is not None:
            cv2.line(vb, (0, int(strip.at(0))), (W, int(strip.at(W))), (0, 220, 255), 1)
        view = np.vstack([cv2.resize(va, (480, 360)), cv2.resize(vb, (480, 360))])
        if upcal is not None:
            title, color = "옆 카메라 방향 맞추는 중: " + upcal.text(), (0, 255, 255)
        elif not side.connected:
            title, color = f"옆 카메라({b}번) 연결 안 됨", (255, 90, 90)
        elif engaged:
            title, color = "따라가는 중 (손 이동 = 팔 이동, 엄지·검지 간격 = 집게)", (120, 255, 120)
        elif res:
            title, color = "손끝을 0.7초 가만히 = 연결", (255, 220, 120)
        else:
            title, color = "위 카메라 화면에 손을 넣으세요", (200, 200, 255)
        lines = [(title, color)]
        if pose:
            lines.append((f"엄지-검지 {pose['gap_m'] * 100:4.1f} cm -> 집게 {pose['jaw'] * 100:3.0f}% 열림", (255, 255, 255)))
            if pose.get("h_ok"):
                lines.append((f"손끝 높이 {pose['tips'][2] * 100:4.1f} cm (책상 = 0)", (140, 255, 200)))
            else:
                lines.append(("책상 높이 찾는 중: 손끝으로 책상을 여기저기 짚어 주세요", (255, 220, 120)))
        if res and (min(L[0]) < 20 or L[0][0] > W - 20 or L[0][1] > H - 20):
            lines.append(("손목이 화면 끝에 걸렸어요: 손목까지 화면 안에 보이게 하세요", (255, 90, 90)))
        lines.append((f"{fps:4.1f} fps   노란 화살표 = 로봇 앞쪽   f = 책상 높이 다시", (200, 200, 200)))
        view = text_lines(view, lines)
        view = text_lines(view, [("옆 카메라" + ("" if side_ok else " - 손 안 보임"), (255, 150, 255))], y=364)
        cv2.imshow(win, view)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("f"):
            hrig.floor_hist.clear()
            hrig.floor_px = hrig.floor_plane = None
            hrig.touch_off, hrig.touch_hist = None, []
            hrig.floor_cells, floor_saved, hrig.floor_pts, hrig.floor_res = 0, None, [], []
            hrig.palm_top, hrig.palm_side, hrig.up_k, hrig.m_top, hrig.m_up = [], [], [], None, None
            try:
                FLOOR.unlink()
            except OSError:
                pass
            print("책상 높이 다시 찾는 중", flush=True)
        if k == ord("c") and cfg["side_up"] not in DIRS:
            up, upcal = None, UpCalib()
    side.stop = True
    side.join(timeout=1.0)
    if side.cap is not None:
        side.cap.release()
    ca.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
