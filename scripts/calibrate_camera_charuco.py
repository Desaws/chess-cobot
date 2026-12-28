from __future__ import annotations

import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Калибровка камеры по ChArUco.")
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path,
                        default=Path("config/camera_intrinsics.json"))
    parser.add_argument("--squares-x", type=int, default=12)
    parser.add_argument("--squares-y", type=int, default=12)
    parser.add_argument("--square-len", type=float, default=0.035)
    parser.add_argument("--marker-len", type=float, default=0.024)
    parser.add_argument("--dict-name", type=str, default="DICT_4X4_50")
    args = parser.parse_args()

    dictionary = cv2.aruco.getPredefinedDictionary(
        getattr(cv2.aruco, args.dict_name))
    board = cv2.aruco.CharucoBoard(
        (args.squares_x, args.squares_y),
        args.square_len,
        args.marker_len,
        dictionary,
    )
    detector = cv2.aruco.CharucoDetector(board)

    all_corners: list[np.ndarray] = []
    all_ids: list[np.ndarray] = []
    image_size: tuple[int, int] | None = None

    paths = sorted(
        list(args.images_dir.glob("*.png")) +
        list(args.images_dir.glob("*.jpg"))
    )
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        image_size = (img.shape[1], img.shape[0])
        corners, ids, _, _ = detector.detectBoard(img)
        if ids is not None and len(ids) >= 6:
            all_corners.append(corners)
            all_ids.append(ids)

    if image_size is None or len(all_corners) < 3:
        raise RuntimeError(
            "Недостаточно валидных кадров с ChArUco для калибровки.")

    obj_points, img_points = board.matchImagePoints(all_corners, all_ids)
    rms, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(
        obj_points, img_points, image_size, None, None
    )

    payload = {
        "rms_reprojection_error_px": float(rms),
        "image_size": [image_size[0], image_size[1]],
        "camera_matrix": camera_matrix.tolist(),
        "dist_coeffs": dist_coeffs.flatten().tolist(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"Сохранено в {args.out}, RMS={rms:.4f} px, кадров={len(all_corners)}")


if __name__ == "__main__":
    main()
