"""SO-101 follower (Feetech STS3215 bus): read / write servo registers, motor ticks <-> model joint angles.

Motor value 2047 = the middle of the calibrated range = joint angle 0 of the official MuJoCo model
(so101_new_calib.xml). LeRobot calibration writes that homing offset into each servo, using the middle pose
you hold by hand during calibration, so the accuracy of that pose sets the zero of each joint.
model angle (rad) = SIGN[joint] * (ticks - 2047) * 2pi / 4096
"""
import json
import math
import time

import serial

import paths

paths.need_calib()
CAL = json.loads(paths.CALIB.read_text(encoding="utf-8"))
NAMES = {1: "shoulder_pan", 2: "shoulder_lift", 3: "elbow_flex", 4: "wrist_flex", 5: "wrist_roll", 6: "gripper"}
STEP = 2 * math.pi / 4096
SIGN = {1: 1, 2: 1, 3: 1, 4: -1, 5: 1, 6: 1}   # checked on a stock SO-101 with a webcam


def _pkt(i, inst, params):
    body = [i, len(params) + 2, inst] + params
    return bytes([0xFF, 0xFF] + body + [(~sum(body)) & 0xFF])


class Arm:
    def __init__(self, port):
        try:
            self.s = serial.Serial(port, 1_000_000, timeout=0.05)
        except serial.SerialException as e:
            raise SystemExit(f"팔 포트 {port} 를 열 수 없어요 (config.json 의 port 확인, 다른 프로그램이 쓰는 중인지 확인): {e}")

    def close(self):
        self.s.close()

    def _tx(self, i, inst, params, n=6):
        self.s.reset_input_buffer()
        self.s.write(_pkt(i, inst, params))
        time.sleep(0.004)
        return self.s.read(n)

    def read(self, i, addr, n=2):
        r = self._tx(i, 2, [addr, n], 6 + n)
        if len(r) < 6 + n:
            return None
        return r[5] if n == 1 else r[5] | r[6] << 8

    # gripper uses another zero: model -0.17 rad (-10 deg) = fully closed = calibrated minimum
    GRIP_CLOSED = CAL["6"]["min"]

    @classmethod
    def to_q(cls, i, p):
        if i == 6:
            return (p - cls.GRIP_CLOSED) * STEP - 0.1745
        return SIGN[i] * (p - 2047) * STEP

    @classmethod
    def to_p(cls, i, q):
        if i == 6:
            return int(round(cls.GRIP_CLOSED + (q + 0.1745) / STEP))
        return int(round(2047 + q / STEP / SIGN[i]))
