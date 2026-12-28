from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from chess_arm.core.calibration import BoardCalibration, CameraIntrinsics, WorkspaceEnvelope


def _load_intrinsics(path: Path | None) -> CameraIntrinsics | None:
    if path is None or not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return CameraIntrinsics(
        camera_matrix=np.array(data["camera_matrix"], dtype=np.float64),
        dist_coeffs=np.array(data["dist_coeffs"], dtype=np.float64),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Привязка пикселей доски к координатам робота.")
    parser.add_argument("--pairs", type=Path, required=True,
                        help="JSON с pixel_pts и robot_pts_mm.")
    parser.add_argument("--intrinsics", type=Path, default=None)
    parser.add_argument("--board-z-mm", type=float, default=0.0)
    parser.add_argument("--out", type=Path,
                        default=Path("config/robot_calibration.json"))
    args = parser.parse_args()

    payload = json.loads(args.pairs.read_text(encoding="utf-8"))
    pixel_pts = [(float(u), float(v)) for u, v in payload["pixel_pts"]]
    robot_pts_mm = [(float(x), float(y)) for x, y in payload["robot_pts_mm"]]

    intrinsics = _load_intrinsics(args.intrinsics)
    envelope_raw = payload.get("envelope")
    envelope = WorkspaceEnvelope(
        **envelope_raw) if envelope_raw else WorkspaceEnvelope()

    calib, rmse_mm = BoardCalibration.fit_from_pairs(
        pixel_pts=pixel_pts,
        robot_pts_mm=robot_pts_mm,
        board_z_mm=args.board_z_mm,
        envelope=envelope,
        intrinsics=intrinsics,
    )
    calib.save(args.out)
    print(f"Калибровка сохранена в {args.out}, RMSE={rmse_mm:.3f} мм")


if __name__ == "__main__":
    main()
