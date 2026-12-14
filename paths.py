"""Where everything lives, and the user's config.json.

All files the programs write go into data/ (calibration copy, desk fit, pose map, live state).
config.json is created from config.example.json on first use and is the only file a user edits.
"""
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARGS = [os.path.abspath(a) if not a.startswith("-") and os.path.exists(a) else a for a in sys.argv[1:]]   # before chdir
for _s in (sys.stdout, sys.stderr):        # Korean messages on any console code page
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
DATA = HERE / "data"
DATA.mkdir(exist_ok=True)
os.chdir(HERE)                             # model paths are relative (works from any folder / drive)
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")   # Windows: opening a camera 23-75 s -> 0-6 s
CALIB = DATA / "so101_calib.json"          # made by setup_arm.py from the LeRobot calibration file
STATE = DATA / "state.json"                # tracker -> follower, rewritten every frame
CONFIG = HERE / "config.json"
EXAMPLE = HERE / "config.example.json"
MODEL_XML = "model/so101_new_calib.xml"    # relative to HERE (MuJoCo cannot open some non-ASCII absolute paths)

DEFAULTS = {
    "port": "",                            # Windows: COM3, COM7 ... / Linux: /dev/ttyACM0 / macOS: /dev/tty.usbmodem...
    "lerobot_calibration": "",             # path to the follower's LeRobot calibration json (empty = search the usual folder)
    "cams": [0, 1],                        # [top camera index, side camera index]
    "camera_size": [640, 480],
    "top_cam_height_cm": 65,               # top camera lens height above the desk (+-15 cm is fine)
    "palm_cm": 8.1,                        # YOUR hand: wrist crease -> base of the middle finger, in cm
    "top_forward": "down",                 # robot forward in the top image: auto / up / down / left / right
    "side_up": "up",                       # which way is 'up' in the side image: up (camera upright) / down / left / right / auto (measure)
    "desk_strip": False,                   # True = a dark strip lying on a white desk in the side view marks height 0
    "run_seconds": 3600,
    "rig": {"lost": "home"},               # overrides of rig.py DEFAULT, e.g. {"gain": 0.8}; lost = home | hold
}


def config():
    if not CONFIG.exists() and EXAMPLE.exists():
        shutil.copyfile(EXAMPLE, CONFIG)
    cfg = json.loads(json.dumps(DEFAULTS))
    if CONFIG.exists():
        try:
            for k, v in json.loads(CONFIG.read_text(encoding="utf-8")).items():
                if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                    cfg[k].update(v)
                elif not k.startswith("_"):
                    cfg[k] = v
        except ValueError as e:
            raise SystemExit(f"config.json 을 읽을 수 없어요 (JSON 형식 오류): {e}")
    return cfg


def need_calib():
    if not CALIB.exists():
        sys.exit("팔 보정 파일이 없어요. 먼저 실행:  python setup_arm.py")
