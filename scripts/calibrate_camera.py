from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np

from chess_arm.adapters.pi5.picamera_source import PiCameraConfig, PiCameraSource


def _resolve_aruco_dict(name: str):
    if not hasattr(cv2, "aruco"):
        raise RuntimeError(
            "В установленном OpenCV отсутствует модуль cv2.aruco (нужен opencv-contrib-python)."
        )
    attr = getattr(cv2.aruco, name, None)
    if attr is None:
        raise ValueError(f"Неизвестный словарь ArUco: {name}")
    return cv2.aruco.getPredefinedDictionary(attr)


def _board_corners_mm(squares_x: int, squares_y: int, square_size_mm: float) -> np.ndarray:
    """Координаты 4 внешних углов доски в системе стола (mm): a1, h1, h8, a8."""
    w = squares_x * square_size_mm
    h = squares_y * square_size_mm
    return np.array(
        [
            [0.0, 0.0],
            [w, 0.0],
            [w, h],
            [0.0, h],
        ],
        dtype=np.float64,
    )


def _compute_rmse_mm(homography: np.ndarray, src_pts: np.ndarray, dst_pts: np.ndarray) -> float:
    projected = cv2.perspectiveTransform(
        src_pts.reshape(-1, 1, 2), homography).reshape(-1, 2)
    err = np.linalg.norm(projected - dst_pts, axis=1)
    return float(np.sqrt(np.mean(err ** 2)))


def _select_marker_centers(
    corners: list[np.ndarray],
    ids: np.ndarray | None,
    marker_ids: list[int] | None,
) -> tuple[np.ndarray, list[int]]:
    if ids is None or len(corners) == 0:
        raise RuntimeError("Маркеры ArUco не обнаружены.")

    flat_ids = [int(x) for x in ids.reshape(-1)]
    by_id: dict[int, np.ndarray] = {}
    for marker_id, corner in zip(flat_ids, corners):
        if marker_id not in by_id:
            by_id[marker_id] = corner.reshape(-1, 2).mean(axis=0)

    if marker_ids is not None:
        if len(marker_ids) != 4:
            raise ValueError(
                "--marker-ids должен содержать ровно 4 ID (a1, h1, h8, a8).")
        missing = [mid for mid in marker_ids if mid not in by_id]
        if missing:
            raise RuntimeError(
                f"Не найдены запрошенные маркеры ArUco: {missing}")
        centers = np.array([by_id[mid]
                           for mid in marker_ids], dtype=np.float64)
        return centers, list(marker_ids)

    if len(by_id) < 4:
        raise RuntimeError(
            f"Недостаточно уникальных маркеров ArUco (найдено: {len(by_id)}, нужно >= 4)."
        )
    ordered_ids = sorted(by_id.keys())[:4]
    centers = np.array([by_id[mid] for mid in ordered_ids], dtype=np.float64)
    return centers, ordered_ids


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Калибровка гомографии камеры и шахматного стола.")
    parser.add_argument("--image", type=Path, default=None,
                        help="Путь к готовому кадру.")
    parser.add_argument("--out", type=Path,
                        default=Path("artifacts/calibration.json"))
    parser.add_argument("--dictionary", default="DICT_4X4_50")
    parser.add_argument("--squares-x", type=int, default=8)
    parser.add_argument("--squares-y", type=int, default=8)
    parser.add_argument("--square-size-mm", type=float, default=45.0)
    parser.add_argument("--origin-x-mm", type=float, default=150.0)
    parser.add_argument("--origin-y-mm", type=float, default=-175.0)
    parser.add_argument("--board-z-mm", type=float, default=0.0)
    parser.add_argument("--safe-z-mm", type=float, default=120.0)
    parser.add_argument("--max-rmse-mm", type=float, default=3.5)
    parser.add_argument(
        "--marker-ids",
        type=int,
        nargs=4,
        default=None,
        metavar=("ID_A1", "ID_H1", "ID_H8", "ID_A8"),
        help="Явные ID четырёх угловых маркеров в порядке a1, h1, h8, a8.",
    )
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--no-picamera2", action="store_true")
    args = parser.parse_args()

    if args.image is not None:
        img = cv2.imread(str(args.image))
        if img is None:
            raise FileNotFoundError(f"Не удалось прочитать кадр: {args.image}")
    else:
        cam = PiCameraSource(
            PiCameraConfig(
                fallback_device_index=args.device_index,
                prefer_picamera2=not args.no_picamera2,
            )
        )
        cam.open()
        try:
            frame = cam.read_frame()
            img = frame.image
        finally:
            cam.close()

    dictionary = _resolve_aruco_dict(args.dictionary)
    detector = cv2.aruco.ArucoDetector(
        dictionary, cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(img)
    centers, used_ids = _select_marker_centers(corners, ids, args.marker_ids)

    board_pts = _board_corners_mm(
        args.squares_x, args.squares_y, args.square_size_mm)
    board_pts[:, 0] += args.origin_x_mm
    board_pts[:, 1] += args.origin_y_mm

    homography, mask = cv2.findHomography(
        centers, board_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0
    )
    if homography is None:
        raise RuntimeError("Не удалось вычислить матрицу гомографии.")

    rmse_mm = _compute_rmse_mm(homography, centers, board_pts)
    if rmse_mm > args.max_rmse_mm:
        raise RuntimeError(
            f"Калибровка не прошла порог качества: RMSE={rmse_mm:.2f} мм > {args.max_rmse_mm:.2f} мм."
        )

    payload = {
        "created_at_unix": time.time(),
        "dictionary": args.dictionary,
        "marker_ids_order": used_ids,
        "markers_detected": int(0 if ids is None else len(ids)),
        "rmse_mm": round(rmse_mm, 3),
        "square_size_mm": args.square_size_mm,
        "origin_x_mm": args.origin_x_mm,
        "origin_y_mm": args.origin_y_mm,
        "board_z_mm": args.board_z_mm,
        "safe_z_mm": args.safe_z_mm,
        "homography_px_to_board_mm": homography.tolist(),
        "inliers": int(mask.sum()) if mask is not None else int(len(centers)),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2,
                        ensure_ascii=False), encoding="utf-8")
    print(
        f"[OK] Калибровка сохранена в {args.out} "
        f"(ids={used_ids}, RMSE={rmse_mm:.2f} мм)"
    )


if __name__ == "__main__":
    main()
