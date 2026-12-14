"""Show every camera this PC can open, with its index, so you can fill config.json "cams": [top, side].

    python cam_check.py          (any key = close)
"""
import sys

import paths  # noqa: F401

import cv2
import numpy as np


def main(maxi=6):
    tiles = []
    for i in range(maxi):
        cap = cv2.VideoCapture(i, cv2.CAP_MSMF if sys.platform == "win32" else cv2.CAP_ANY)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        f = None
        for _ in range(10):
            ok, fr = cap.read()
            f = fr if ok else f
        cap.release()
        if f is None:
            continue
        f = cv2.resize(f, (480, 360))
        cv2.rectangle(f, (0, 0), (150, 44), (0, 0, 0), -1)
        cv2.putText(f, f"cam {i}", (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        tiles.append(f)
        print(f"카메라 {i}번: 열림")
    if not tiles:
        sys.exit("열리는 카메라가 없어요 (USB, 다른 프로그램이 쓰는 중인지 확인)")
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[k:k + 2]) for k in range(0, len(tiles), 2)])
    print('위에서 책상을 보는 카메라 번호, 옆에서 보는 카메라 번호를 config.json "cams": [위, 옆] 에 적으세요.')
    cv2.imshow("cameras (any key = close)", grid)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
