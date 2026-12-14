# SO-101 손 따라하기 (웹캠 2대)

> **제코지** — AI를 세상 밖으로 꺼내기 · [YouTube @jecozy](https://www.youtube.com/@jecozy) · [Instagram @jecozy_](https://www.instagram.com/jecozy_)
>
> 이 코드로 해 보셨다면 영상이나 사진에 태그해 주세요. 궁금한 점은 Issues에 남겨 주세요.

웹캠 2대로 손을 보고, LeRobot SO-101 팔로워 팔이 손을 그대로 따라 움직여요.
리더 팔도, 학습도 필요 없어요. 엄지·검지 끝 = 집게, 손을 움직인 만큼 = 팔 끝이 움직이는 만큼.

- 위 카메라: 책상을 내려다보며 손의 앞뒤·좌우 위치, 손 방향(U 모양), 엄지·검지 간격을 읽어요.
- 옆 카메라: 손을 옆에서 보며 손끝 높이와 손 숙임 각도를 읽어요.
- `track.py`(손 추적) → `data/state.json` → `follow.py`(팔 움직이기). 먼저 가상 팔(`--sim`)로 연습할 수 있어요.

## 준비물
- SO-101 팔로워 1대. LeRobot으로 보정이 끝나 있어야 해요 (모터 ID 1~6, 기본 조립).
- USB 웹캠 2대. 가능하면 서로 다른 USB 포트에 꽂으세요 (한 허브에 두 대를 고해상도로 꽂으면 한 대가 안 나올 수 있어요).
- Python 3.10 ~ 3.12 (mediapipe 0.10.21 때문에 3.13은 안 돼요). Windows에서 확인했어요.

## 설치
```
python -m venv venv
venv\Scripts\activate            (macOS / Linux: source venv/bin/activate)
pip install -r requirements.txt
python setup_arm.py              LeRobot 보정 파일을 찾아 복사하고 자세 지도를 계산 (1분쯤, 팔은 안 움직여요)
```
보정 파일을 못 찾으면 직접 경로를 주세요: `python setup_arm.py C:/.../my_follower.json`
(LeRobot 기본 위치: `~/.cache/huggingface/lerobot/calibration/robots/so_follower/` 또는 `so101_follower/`)

## 카메라 놓기 (정확도의 대부분이 여기서 정해져요)
- **위 카메라**: 책상 위 약 50~80 cm에서 **똑바로 아래**를 보게. 화면의 가장자리가 로봇의 앞 방향과 나란하게 두세요 (비스듬히 돌아가면 방향이 섞여요). 손목까지 손 전체가 화면에 보여야 해요. 렌즈 높이를 재서 `top_cam_height_cm`에 적으세요 (±15 cm 정도 틀려도 괜찮아요).
- **옆 카메라**: 책상 높이 근처에서 **수평으로, 똑바로 세워서** 손을 옆에서 보게. 책상 면과 손끝이 함께 보여야 해요. 위에서 비스듬히 내려다보면 높이가 작게 읽혀요. 카메라를 90° 돌려 달았으면 `side_up`을 `left`/`right`로 (모르면 `auto` 후 창의 안내대로).
- **손 놓는 곳**: 로봇 옆, 로봇과 **같은 책상 면** 위. 손 높이 0 = 책상이라서 손끝이 책상에 닿으면 집게도 책상에 닿아요.
- 배경은 단순하게, 손처럼 보이는 물건(장갑, 손 그림)은 치우세요. 조명은 고르게.

시뮬레이션으로 잰 허용 범위:
| 항목 | 괜찮은 범위 | 벗어나면 |
|---|---|---|
| 위 카메라 기울기 | 똑바로 아래 ±10° | 10°마다 그 방향 움직임이 5~10% 작아짐 |
| 위 카메라 높이 | 55 cm 이상 | 낮으면 손이 화면 밖으로 자주 나감 |
| 앉은 방향 | 화면 가장자리와 나란히 | 비스듬한 각도만큼 방향이 틀어짐 (45°까지) |
| 옆 카메라 거리 | 50~80 cm | 30 cm면 높이가 2 cm쯤 작게 읽힘 |
| 옆 카메라 높이 | 책상 위 25 cm 이하 | 40 cm면 높이가 1~2 cm 작게 읽힘 |
| 옆 카메라 돌림 | `side_up`과 ±10° 안 | 90° 틀리면 집게가 책상에 9 cm 못 미침 |
| `palm_cm` | 실제 손 ±5% | ±15%면 움직임이 -15% / +19% |

## config.json (처음 실행하면 config.example.json에서 만들어져요)
| 항목 | 뜻 |
|---|---|
| `port` | 팔 USB 포트. Windows `COM3` 같은 값, Linux `/dev/ttyACM0`. 비워 두면 보이는 포트 목록을 알려줘요 |
| `cams` | `[위, 옆]` 카메라 번호. `python cam_check.py`로 확인 |
| `palm_cm` | **내 손** 손목 주름 ~ 가운데 손가락 뿌리 길이(cm). 움직임 크기가 이 값에 비례해요 |
| `top_cam_height_cm` | 위 카메라 렌즈의 책상 위 높이 |
| `top_forward` | 위 카메라 화면에서 로봇 앞쪽: `up`/`down`/`left`/`right` (기본 `down`). `auto`도 있지만 화면 왼쪽·오른쪽에 앉으면 90° 틀릴 수 있어서 **직접 정하세요** |
| `side_up` | 옆 카메라 화면의 위쪽: `up`(똑바로 세움) / `down` / `left` / `right` / `auto`(측정) |
| `rig` | 세부 조정 (`rig.py`의 DEFAULT 값을 덮어씀). 예: `"gain": 0.8` = 손 1 cm → 팔 0.8 cm |

## 처음 맞추기 (가상 팔로)
1. 창 두 개: `python track.py`, 그리고 다른 창에서 `python follow.py --sim`
2. 엄지·검지 끝을 모아 **책상을 천천히, 서너 군데 이상 짚어 주세요** (일할 범위 전체). 그전에는 높이를 따라가지 않아요. 화면에 "손끝 높이 0.0 cm"가 나오면 책상 높이를 배운 거예요 (12시간 기억, 카메라를 옮겼으면 `f`).
3. 엄지·검지 끝을 **0.7초 가만히** = 연결. 손을 움직이면 가상 팔이 같은 만큼 움직여요. 엄지·검지 간격 = 집게.
4. **방향 확인**: 손을 로봇 앞쪽으로 밀면 팔도 앞으로 가야 해요. 반대거나 90° 틀리면 `top_forward`를 고치세요. 노란 화살표 = 로봇 앞쪽.
5. 손을 빼면 0.5초 뒤 연결이 끊기고, 1초 뒤 팔이 쉬는 자세로 천천히 접혀요.

## 실물 팔
```
python follow.py              읽기만: 모터 6개 응답, 전압, 온도, 지금 각도 (아무것도 안 움직임)
python follow.py --enable     따라가기 (config run_seconds 동안, Ctrl+C = 멈춤)
```
- 처음에는 팔 주변을 비우고, 손을 **천천히** 움직이며 각 관절 방향이 맞는지 보세요. 특히 **손목을 숙였을 때 집게도 같은 쪽으로 숙는지** 확인하세요 (손목 방향은 기본 조립 SO-101 한 대에서 확인했어요).
- 안전장치: 모터 힘 한도(집게는 더 낮게), 한 번에 가는 거리·속도 한도, 65 °C 넘으면 멈춤, 응답이 없으면 멈춤, 손 추적이 끊기면 1초 뒤 접기.
- 멈춘 뒤에는 지금 자리를 약한 힘으로 붙잡고 있어요. **전원을 끄기 전에 팔을 손으로 받치세요.**

## 문제 해결
- 팔이 반대로/옆으로 감 → `top_forward`
- 높이가 이상함, 책상에 안 닿거나 파고듦 → `side_up` 확인, 창에서 `f` 후 책상 다시 짚기. 집게가 책상 위에 몇 mm 떠 있으면 `"rig": {"desk_tip_m": 0.005}`처럼 낮추기 (기본 0.008)
- 팔이 손보다 덜/더 움직임 → `palm_cm`, `top_cam_height_cm` 확인. 그래도 다르면 `rig.gain`
- 카메라가 안 열림/느림 → `python cam_check.py`, 다른 USB 포트, 다른 프로그램이 카메라를 쓰는지 확인
- "손목이 화면 끝에 걸렸어요" → 손목까지 위 카메라에 보이게
- 집게가 안 열림 → 엄지·검지를 확실히 벌리기 (닫힌 뒤에는 4 cm 넘게 0.3초 벌려야 열려요)

## English (short)
Two-webcam hand following for a LeRobot SO-101 follower: no leader arm, no training.
Top camera looks straight down (image edges square to the robot), side camera is level at desk height.
`pip install -r requirements.txt`, `python setup_arm.py` (uses your LeRobot calibration), set `cams`, `palm_cm`,
`top_cam_height_cm`, `top_forward` in config.json, run `python track.py` + `python follow.py --sim`.
Touch the desk with joined fingertips to learn its height, hold the pinch still 0.7 s to connect, pinch = gripper.
Real arm: `python follow.py` (read-only check), then `python follow.py --enable`. Support the arm before power-off.
UI messages are in Korean.

## 라이선스
MIT (LICENSE). 자유롭게 쓰고 고치고 나눠도 돼요. 출처(이 저장소)만 남겨 주세요.

## 만든 곳 / 출처
- SO-101 MuJoCo 모델(`model/`): TheRobotStudio [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) `Simulation/SO101`, Apache License 2.0. 라이선스 전문은 `model/LICENSE`.
- 손 인식: Google MediaPipe Hands. 물리·기구학: MuJoCo.
