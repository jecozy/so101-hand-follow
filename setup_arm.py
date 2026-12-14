"""One-time arm setup: copy your LeRobot calibration and build the pose map.

    python setup_arm.py                       find the follower calibration in the usual LeRobot folder
    python setup_arm.py path/to/my_arm.json   use this calibration file

1. Calibrate the follower with LeRobot first (lerobot-calibrate --robot.type=so101_follower ...). That writes the
   homing offsets into the servos (middle of each range = 2047) and saves a json with range_min / range_max.
2. This script converts that json to data/so101_calib.json (joint ranges for the safety checks).
3. Then it computes data/pose_map.npz: for every reachable spot, which gripper tilt the arm can hold there
   without hitting itself or the desk (a few minutes, once per calibration).
Nothing moves and no serial port is opened.
"""
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import paths

ORDER = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def candidates():
    env = os.environ.get
    roots = [env("HF_LEROBOT_CALIBRATION"), env("HF_LEROBOT_HOME"), env("LEROBOT_HOME"),
             env("HF_HOME") and os.path.join(env("HF_HOME"), "lerobot"),
             env("XDG_CACHE_HOME") and os.path.join(env("XDG_CACHE_HOME"), "huggingface", "lerobot"),
             str(Path.home() / ".cache" / "huggingface" / "lerobot")]
    out = []
    for r in filter(None, roots):
        for pat in ("**/robots/so101_follower/*.json", "**/robots/so_follower/*.json", "**/so101_follower/*.json"):
            out += glob.glob(os.path.join(r, pat), recursive=True)
    return sorted(set(out), key=os.path.getmtime, reverse=True)


def convert(src):
    d = json.loads(Path(src).read_text(encoding="utf-8"))
    if all(k in d for k in ORDER):                                 # LeRobot format
        out = {}
        for i, name in enumerate(ORDER, 1):
            j = d[name]
            if int(j.get("id", i)) != i:
                sys.exit(f"{name} 의 모터 ID 가 {j.get('id')} 이에요. 이 프로그램은 1~6 순서(어깨 회전=1 ... 집게=6)를 써요.")
            if int(j.get("drive_mode", 0)) != 0:
                sys.exit(f"{name} drive_mode 가 0 이 아니에요. 기본 SO-101 조립(drive_mode 0)만 확인했어요.")
            out[str(i)] = {"min": int(j["range_min"]), "max": int(j["range_max"]), "homing_offset": int(j.get("homing_offset", 0))}
    elif all(str(i) in d for i in range(1, 7)):                    # already this format
        out = {str(i): {"min": int(d[str(i)]["min"]), "max": int(d[str(i)]["max"])} for i in range(1, 7)}
    else:
        sys.exit(f"{src}: LeRobot SO-101 보정 파일 형식이 아니에요 (shoulder_pan ... gripper 항목이 필요).")
    for i in range(1, 6):                                          # 2047 must lie inside every arm joint's range
        lo, hi = out[str(i)]["min"], out[str(i)]["max"]
        if not lo < 2047 < hi:
            sys.exit(f"모터 {i}: 범위 {lo}..{hi} 안에 가운데 값 2047 이 없어요. LeRobot 보정을 다시 해 주세요 "
                     "(보정할 때 팔을 각 관절 범위의 가운데에 두어야 해요).")
    if out["6"]["max"] - out["6"]["min"] < 400:
        sys.exit("집게 범위가 너무 좁아요. LeRobot 보정에서 집게를 끝까지 열고 닫았는지 확인해 주세요.")
    return out


def main():
    src = paths.ARGS[0] if paths.ARGS else (paths.config().get("lerobot_calibration") or None)
    if not src:
        found = candidates()
        if not found:
            sys.exit("LeRobot 보정 파일을 못 찾았어요. 경로를 직접 주세요:  python setup_arm.py C:/.../my_follower.json")
        src = found[0]
    if not Path(src).is_file():
        sys.exit(f"보정 파일이 없어요: {src}")
    print("보정 파일:", src)
    cal = convert(src)
    paths.CALIB.write_text(json.dumps(cal, indent=1), encoding="utf-8")
    print("저장:", paths.CALIB)
    for i, name in enumerate(ORDER, 1):
        print(f"  {i} {name:14s} {cal[str(i)]['min']:5d} .. {cal[str(i)]['max']:5d}")
    print("자세 지도 계산 중 (몇 분)...", flush=True)
    r = subprocess.run([sys.executable, "-X", "utf8", "rig_map.py"], cwd=str(paths.HERE))
    if r.returncode:
        sys.exit("자세 지도 계산 실패")
    print("준비 끝. 다음: python cam_check.py -> config.json 의 cams, palm_cm 확인 -> python track.py + python follow.py --sim")


if __name__ == "__main__":
    main()
