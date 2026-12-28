from __future__ import annotations

import argparse
import json as std_json
from pathlib import Path
import cv2
from pydantic import json
import numpy as np


def generate_fixtures(
    out_dir: Path,
    *,
    squares_x: int = 8,
    squares_y: int = 8,
    dictionary_name: str = "DICT_4X4_250",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    dict_id = getattr(cv2.aruco, dictionary_name)
    dictionary = cv2.aruco.getPredefinedDictionary(dict_id)

    needed_markers = (squares_x * squares_y + 1) // 2
    if dictionary.bytesList.shape[0] < needed_markers:
        raise ValueError(
            f"Словарь {dictionary_name} содержит {dictionary.bytesList.shape[0]} маркеров, "
            f"а для доски {squares_x}x{squares_y} нужно ~{needed_markers}."
        )

    board = cv2.aruco.CharucoBoard(
        (squares_x, squares_y), 0.035, 0.024, dictionary
    )

    metadata = {
        "dictionary_name": dictionary_name,
        "squares_x": squares_x,
        "squares_y": squares_y,
        "square_length_m": 0.035,
        "marker_length_m": 0.0245,
    }

    (out_dir / "board_config.charuco.json").write_text(
        std_json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    canvas = board.generateImage((960, 960), marginSize=40, borderBits=1)

    bgr = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    cv2.imwrite(str(out_dir / "01_charuco_clean.png"), bgr)

    h, w = bgr.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_m = cv2.getRotationMatrix2D(center, -7.5, 0.94)
    rotated = cv2.warpAffine(bgr, rot_m, (w, h), borderValue=(220, 220, 220))
    cv2.imwrite(str(out_dir / "02_charuco_rotated.png"), rotated)

    occluded = rotated.copy()
    ycrcb = np.full_like(occluded, (140, 150, 105))
    skin_patch = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    cv2.ellipse(
        occluded,
        (int(w * 0.55), int(h * 0.45)),
        (180, 95),
        -25,
        0,
        360,
        (int(skin_patch[0, 0, 0]), int(
            skin_patch[0, 0, 1]), int(skin_patch[0, 0, 2])),
        -1,
    )
    cv2.imwrite(str(out_dir / "03_charuco_hand_intrusion.png"), occluded)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Генерация синтетических кадров ChArUco.")
    parser.add_argument("--out", type=Path,
                        default=Path("tests/fixtures/charuco"))
    parser.add_argument("--squares-x", type=int, default=8)
    parser.add_argument("--squares-y", type=int, default=8)
    parser.add_argument("--dict-name", type=str, default="DICT_4X4_250")
    args = parser.parse_args()
    generate_fixtures(
        args.out,
        squares_x=args.squares_x,
        squares_y=args.squares_y,
        dictionary_name=args.dict_name,
    )
    print(f"Фикстуры сохранены в {args.out}")


if __name__ == "__main__":
    main()
