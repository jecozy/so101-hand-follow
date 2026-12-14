"""SO-101 follower driven by the hand tracker (track.py must be running).

    python follow.py --sim       virtual arm only: no serial port is opened
    python follow.py             real arm, read-only check (voltage, temperature, positions); nothing moves
    python follow.py --enable    real arm follows the hand (config run_seconds, default 1 h)

Per cycle: rig.ArmMap turns the hand pose into joint targets (hand wrist -> robot wrist joint, hand tilt -> wrist flex,
U of thumb + index -> wrist roll, pinch -> gripper), anchored to the arm's measured pose when the hand connects.
Goals are sent as small steps relative to the measured position (capped lead, capped torque, servo speed limit).
Hand gone for 1 s -> fold slowly to the rest pose, close the gripper, torque off; a new hand wakes it again.
Any fault (missing reply, over 65 C) stops: the servos keep holding the current position with capped torque.
Support the arm before switching its power off.
"""
import argparse
import json
import math
import time

import paths

import numpy as np

import rig
from arm import Arm, CAL, NAMES, _pkt
from guard import Guard, JOINTS

TORQUE_CAP = 800              # servo torque limit register 48 (0..1000)
GRIP_TORQUE = 500             # the gripper overheats when it keeps squeezing at more
GRIP_HOLD = 30                # a gripper blocked by an object presses only this many ticks past where it stopped
MAX_LEAD = 250                # a goal is never more than ~22 degrees away from the measured position
RATE_TICKS = 1600             # ~140 deg/s command rate
SERVO_SPEED = 3200            # servo's own speed limit, above the command rate so it adds no lag
HOT_C = 65


class StopMotion(Exception):
    pass


class Bus:
    def __init__(self, port):
        self.arm = Arm(port)
        self.arm.s.write_timeout = 0.12

    def read(self, i, address, size):
        packet = self.arm._tx(i, 2, [address, size], 6 + size)
        if (len(packet) != 6 + size or packet[:4] != bytes((255, 255, i, size + 2))
                or sum(packet[2:]) % 256 != 255):
            raise StopMotion(f"모터 {i}: 응답 없음 또는 손상 (전원, 케이블, 모터 ID 확인)")
        return packet[5:-1], packet[4]

    @staticmethod
    def _row(b, err):
        word = lambda k: int.from_bytes(b[k:k + 2], "little")
        row = dict(pos=word(16), torque=b[0], limit=word(8), volt=b[22] / 10,
                   temp=b[23], current=word(29) & 0x7fff, load=word(20) & 1023, err=err)
        if row["pos"] > 4095:
            raise StopMotion("위치 응답 범위 밖")
        return row

    def _snapshot_sync(self):
        """All six servos in one request (sync read): a few ms instead of ~40 ms."""
        ids, size = list(NAMES), 31
        s = self.arm.s
        s.reset_input_buffer()
        s.write(_pkt(254, 0x82, [40, size] + ids))
        raw = s.read(len(ids) * (6 + size))
        rows = {}
        for k, i in enumerate(ids):
            packet = raw[k * (6 + size):(k + 1) * (6 + size)]
            if (len(packet) != 6 + size or packet[:4] != bytes((255, 255, i, size + 2))
                    or sum(packet[2:]) % 256 != 255):
                raise StopMotion(f"모터 {i}: 한꺼번에 읽기 응답 누락 또는 손상")
            rows[i] = self._row(packet[5:-1], packet[4])
        return rows

    def snapshot(self):
        if getattr(self, "sync_ok", None) is not False:
            try:
                rows = self._snapshot_sync()
                self.sync_ok, self.sync_fail = True, 0
                return rows
            except StopMotion:
                self.sync_fail = getattr(self, "sync_fail", 0) + 1
                if self.sync_fail >= 5:
                    self.sync_ok = False
                    print("한꺼번에 읽기 안 됨: 하나씩 읽기로 바꿈", flush=True)
        rows = {}
        for i in NAMES:
            b, err = self.read(i, 40, 31)
            rows[i] = self._row(b, err)
        return rows

    def sync(self, address, values, width):
        params = [address, width]
        for i, value in values.items():
            params += [i, *int(value).to_bytes(width, "little")]
        self.arm.s.write(_pkt(254, 0x83, params))

    def verified(self, address, values, width):
        self.sync(address, values, width)
        for i, expected in values.items():
            value, err = self.read(i, address, width)
            if err or int.from_bytes(value, "little") != expected:
                raise StopMotion(f"모터 {i}: 레지스터 {address} 설정 확인 실패")


class SimBus:
    """Virtual arm (--sim): follows goals with a little lag at the same speed limit. Opens no port."""
    START = dict(pan=0, lift=-29.6, elbow=64.4, wrist=14.3, roll=0)

    def __init__(self):
        self.pos = {i: float(Arm.to_p(i, math.radians(self.START[j]))) for i, j in enumerate(JOINTS, 1)}
        self.pos[6] = float(CAL["6"]["max"])
        self.goal, self.reg, self.t = dict(self.pos), {}, time.monotonic()
        self.arm = type("NoPort", (), {"close": staticmethod(lambda: None)})()

    def _advance(self):
        now = time.monotonic()
        dt, self.t = now - self.t, now
        for i in self.pos:
            step = (self.goal[i] - self.pos[i]) * min(1.0, dt / 0.06)
            self.pos[i] += float(np.clip(step, -RATE_TICKS * dt, RATE_TICKS * dt))

    def snapshot(self):
        time.sleep(0.015)
        self._advance()
        return {i: dict(pos=int(round(p)), torque=self.reg.get((40, i), 0), limit=self.reg.get((48, i), 0), volt=5.0,
                        temp=30, current=0, load=0, err=0) for i, p in self.pos.items()}

    def read(self, i, address, size):
        value = int(round(self.pos[i])) if address == 56 else int(self.reg.get((address, i), 0))
        return value.to_bytes(size, "little"), 0

    def sync(self, address, values, width):
        for i, v in values.items():
            self.reg[(address, i)] = int(v)
            if address == 42:
                self.goal[i] = float(v)

    verified = sync


def faults(rows):
    return [f'{i}번 모터 과열 {r["temp"]}°C' for i, r in rows.items() if r["temp"] >= HOT_C]


def angles_of(ticks):
    return {j: math.degrees(Arm.to_q(i, ticks[i])) for i, j in enumerate(JOINTS, 1)}


def grip_of(ticks):
    return float(np.clip((ticks[6] - CAL["6"]["min"]) / (CAL["6"]["max"] - CAL["6"]["min"]), 0, 1))


class FeedbackGuard:
    """Each goal moves at most RATE_TICKS/s and stays within MAX_LEAD of the measured position."""
    def __init__(self, positions):
        self.goal = dict(positions)
        self.g_hist = []

    def step(self, rows, desired, dt):
        step = min(MAX_LEAD, max(1, int(RATE_TICKS * dt)))
        out = {}
        for i, row in rows.items():
            pos, old = row["pos"], self.goal[i]
            nxt = old + int(np.clip(desired[i] - old, -step, step))
            out[i] = int(np.clip(nxt, pos - MAX_LEAD, pos + MAX_LEAD))
        if 6 in rows:                                      # gripper stopped by an object while closing: press only a little
            now, p6 = time.monotonic(), rows[6]["pos"]
            h = self.g_hist
            h.append((now, p6))
            while h and now - h[0][0] > 0.25:
                h.pop(0)
            stalled = len(h) > 3 and now - h[0][0] > 0.2 and max(v for _, v in h) - min(v for _, v in h) < 6
            if stalled and out[6] < p6 - GRIP_HOLD:
                out[6] = p6 - GRIP_HOLD
        return out


LAST = {"seen": False}
_LAST_POSE = {"pose": None, "t": 0.0}


def read_state():
    for _ in range(4):
        try:
            state = json.loads(paths.STATE.read_text("utf-8"))
            break
        except (ValueError, OSError):
            time.sleep(.003)
    else:
        raise StopMotion("손 추적 상태를 읽을 수 없어요 (track.py 가 켜져 있나요?)")
    if not 0 <= time.time() - float(state.get("t", 0)) <= .8 or state.get("mode") != "top":
        raise StopMotion("손 추적이 멈췄어요 (track.py 창 확인)")
    LAST.update(seen=bool(state.get("seen")))
    return state


def rig_sample():
    """Hand pose from track.py, or None when not connected / while the side camera is being set up."""
    try:
        state = read_state()
    except StopMotion:
        LAST["seen"] = False                               # tracker gone: do not let a stale 'hand seen' keep the arm up
        if time.time() - _LAST_POSE["t"] < 0.3:            # one missed read: keep the last pose
            return _LAST_POSE["pose"]
        raise
    pose = state.get("rig")
    if state.get("desk_cal") or pose is None or not pose.get("engaged"):
        pose = None
    _LAST_POSE.update(pose=pose, t=time.time())
    return pose


def jaw_range():
    """gripper ticks: (fully closed, fully open, lowest value that may be sent)"""
    lo, hi = CAL["6"]["min"], CAL["6"]["max"]
    return lo, hi, lo


class RigFollower:
    """rig.ArmMap: hand pose + measured ticks -> motor goals. config.json 'rig' is re-read every second."""
    def __init__(self, guard):
        self.guard, self.map, self.info, self.t = guard, None, None, None
        self.params_t, self.params = 0.0, {}
        self.tip_prev = None

    def _params(self):
        if time.monotonic() - self.params_t > 1.0:
            self.params_t = time.monotonic()
            try:
                self.params = dict(paths.config().get("rig") or {})
            except SystemExit:
                pass
        return self.params

    def target(self, pose, ticks):
        now = time.monotonic()
        dt, self.t = (0.03 if self.t is None else min(now - self.t, 0.2)), now
        params = self._params()
        if self.map is None:
            self.map = rig.ArmMap(self.guard.lim, params)
        self.map.P.update(params)
        out = self.map.step(pose, angles_of(ticks), dt)
        if out is None:
            self.info, self.tip_prev = None, None
            self.map.z_bias = 0.0
            return None
        self.info = out["info"]
        # sag correction: if the real tip (encoders) is lower than commanded while nearly still, lift the target slowly
        P = self.map.P
        q_now = angles_of(ticks)
        tip_real = rig._fk(np.radians([q_now[j] for j in JOINTS]))[1]
        tip_cmd = np.asarray(self.info["tip"])
        speed = 9.0 if self.tip_prev is None else float(np.linalg.norm(tip_cmd - self.tip_prev)) / max(dt, 1e-3)
        self.tip_prev = tip_cmd
        if P.get("sag_gain", 0) > 0 and speed < 0.04:
            err = float(tip_cmd[2] - self.map.z_bias - tip_real[2])
            self.map.z_bias = float(np.clip(self.map.z_bias + P["sag_gain"] * err * dt, 0.0, P["sag_max_m"]))
        target = {i: Arm.to_p(i, math.radians(out["q"][j])) for i, j in enumerate(JOINTS, 1)}
        g_lo, g_hi, g_floor = jaw_range()
        target[6] = int(round(g_lo + out["jaw"] * (g_hi - g_lo)))
        return {i: int(np.clip(v, g_floor if i == 6 else CAL[str(i)]["min"], CAL[str(i)]["max"])) for i, v in target.items()}


class HomeMove:
    """Slow way back to the folded rest pose (rig.way_home): next(dt) -> next joint goal (deg) or None when there."""
    SPEED = 40.0

    def __init__(self, q_now, lim):
        self.pts = rig.path_points(q_now, rig.way_home(q_now, lim, fold=True), step=1.0)
        self.k = 0.0

    def next(self, dt):
        self.k += self.SPEED * dt
        i = int(self.k)
        return None if i >= len(self.pts) else self.pts[i]


def near_fold(q, tol=15.0):
    return all(abs(q[j] - rig.FOLD[j]) < tol for j in ("lift", "elbow", "wrist"))


class Rest:
    """Folded, gripper closed, torque off. A connected hand turns torque back on from the current position."""
    SETTLE_S = 2.5

    def __init__(self):
        self.on, self.arrive_t, self.final = False, None, None
        self.jaw = jaw_range()[0] + 60

    def arrived(self, bus, positions, goal, now):
        if self.on:
            return True
        if self.arrive_t is None:
            self.arrive_t = now
        close = goal is not None and all(abs(positions[i] - goal[i]) < 40 for i in goal)
        if close or now - self.arrive_t > self.SETTLE_S:
            bus.sync(40, dict.fromkeys(NAMES, 0), 1)
            self.on, self.arrive_t = True, None
            print("쉬는 중: 집게 닫고 힘 뺌", flush=True)
        return self.on

    def wake(self, bus, torque_map):
        rows = bus.snapshot()
        positions = {i: r["pos"] for i, r in rows.items()}
        bus.verified(42, positions, 2)
        bus.verified(40, dict.fromkeys(NAMES, 1), 1)
        bus.verified(48, torque_map, 2)
        self.on, self.arrive_t = False, None
        print("손 연결: 힘 다시 줌", flush=True)
        return positions


def run(bus, enable, seconds, sim=False):
    rows = bus.snapshot()
    already_held = all(r["torque"] == 1 for r in rows.values())
    problems = faults(rows)
    if problems:
        raise StopMotion("시작 검사: " + ", ".join(problems))
    guard = Guard()
    positions = {i: r["pos"] for i, r in rows.items()}
    if not enable:
        q = angles_of(positions)
        print("모터 6개 응답 정상. 전압 %.1f V, 최고 온도 %d °C" % (min(r["volt"] for r in rows.values()),
                                                         max(r["temp"] for r in rows.values())))
        print("지금 관절 각도(도): " + ", ".join(f"{j} {q[j]:+.0f}" for j in JOINTS) + f", 집게 {grip_of(positions) * 100:.0f}% 열림")
        print("읽기만 했어요 (아무것도 안 움직임). 따라가기: python follow.py --enable")
        return
    anchor = RigFollower(guard)
    view = None
    if sim:
        from sim_view import SimView
        view = SimView(angles_of, grip_of)
    print(f"연결 방식: rig {rig.RIG_VERSION}{'  [가상 팔]' if sim else ''}", flush=True)
    for attempt in range(30):                                # wait up to 3 s for the tracker
        try:
            rig_sample()
            break
        except StopMotion:
            if attempt == 29:
                raise
            time.sleep(0.1)
    controller = FeedbackGuard(positions)
    torque_map = {i: (GRIP_TORQUE if i == 6 else TORQUE_CAP) for i in NAMES}
    bus.verified(42, positions, 2)
    bus.verified(46, dict.fromkeys(NAMES, SERVO_SPEED), 2)
    bus.verified(48, torque_map, 2)
    last = time.monotonic()
    end = last + seconds
    lost_t, homer, had_hand, following = last, None, False, False
    rest = Rest()
    try:
        if not already_held and near_fold(angles_of(positions)):
            rest.on = True                                   # a folded, relaxed arm stays relaxed until a hand connects
            print("쉬는 자세에서 시작: 손이 연결되면 힘을 줌", flush=True)
        else:
            bus.verified(40, dict.fromkeys(NAMES, 1), 1)
        bus.verified(48, torque_map, 2)                      # some firmware resets the torque limit on enable
        print(f"{'가상 팔' if sim else '실물 팔'} 따라가기 시작 ({seconds:g}초). 멈추기: Ctrl+C", flush=True)
        while time.monotonic() < end:
            rows = bus.snapshot()
            now = time.monotonic()
            issues = faults(rows)
            if issues:
                raise StopMotion(", ".join(issues))
            positions = {i: r["pos"] for i, r in rows.items()}
            try:
                sample = rig_sample()
            except StopMotion:
                sample = None
            desired = anchor.target(sample, positions)
            goal = None
            lost_mode = anchor._params().get("lost", "home")
            if desired is not None or LAST.get("seen"):
                lost_t, homer = now, None
            if desired is not None:
                had_hand = True
            if desired is not None and rest.on:
                positions = rest.wake(bus, torque_map)
                controller.goal = dict(positions)
            if desired is None and lost_mode == "home" and had_hand and now - lost_t > 1.0 and not rest.on:
                if homer is None:
                    homer = HomeMove(angles_of(positions), guard.lim)
                    print("손 없음: 쉬는 자세로 접음", flush=True)
                q_next = homer.next(now - last) if homer != "done" else None
                if q_next is None:
                    homer = "done"
                    desired = dict(rest.final or controller.goal)
                    if rest.arrived(bus, positions, desired, now):
                        desired = None
                else:
                    desired = {i: int(np.clip(Arm.to_p(i, math.radians(q_next[j])), CAL[str(i)]["min"], CAL[str(i)]["max"]))
                               for i, j in enumerate(JOINTS, 1)}
                    desired[6] = rest.jaw
                    rest.final = dict(desired)
            if desired is None and rest.on:
                following = False
            elif desired is None:
                if following:                                # cancel a pending move once, then hold that point
                    controller.goal = dict(positions)
                    bus.verified(42, positions, 2)
                following = False
            else:
                goal = controller.step(rows, desired, now - last)
                bus.sync(42, goal, 2)
                controller.goal = goal
                following = True
            if view and not view.show(positions, anchor.info):
                break
            last = now
            time.sleep(.002)
    except KeyboardInterrupt:
        print("Ctrl+C: 멈춤", flush=True)
    finally:
        failed = []
        for i in NAMES:                                      # each axis on its own, so one missing servo cannot block the rest
            try:
                data, _ = bus.read(i, 56, 2)
                pos = int.from_bytes(data, "little")
                if pos > 4095:
                    raise StopMotion("위치 오류")
                bus.verified(42, {i: pos}, 2)
                bus.verified(48, {i: TORQUE_CAP}, 2)
            except Exception:
                failed.append(i)
        if failed:
            print("정지 확인 안 된 모터:", failed, "- 팔을 받치고 전원을 끄세요", flush=True)
        elif not sim:
            print("멈춤: 지금 자리를 제한된 힘으로 붙잡고 있어요. 전원을 끄기 전에 팔을 받치세요.", flush=True)


def main():
    ap = argparse.ArgumentParser(description="SO-101 hand follow - arm side")
    ap.add_argument("--enable", action="store_true", help="실물 팔이 손을 따라감")
    ap.add_argument("--sim", action="store_true", help="모터 없이 가상 팔로 (포트를 열지 않음)")
    ap.add_argument("--seconds", type=float, default=None)
    args = ap.parse_args()
    cfg = paths.config()
    seconds = args.seconds if args.seconds is not None else float(cfg.get("run_seconds", 3600))
    if not args.sim and not cfg.get("port"):
        from serial.tools import list_ports
        found = [p.device for p in list_ports.comports()]
        raise SystemExit("config.json 에 팔 포트(port)를 적어 주세요. 지금 보이는 포트: " + (", ".join(found) or "없음"))
    bus = SimBus() if args.sim else Bus(cfg["port"])
    try:
        run(bus, args.enable or args.sim, seconds, sim=args.sim)
    except StopMotion as exc:
        print("멈춤:", exc, flush=True)
        raise SystemExit(2)
    finally:
        bus.arm.close()


if __name__ == "__main__":
    main()
