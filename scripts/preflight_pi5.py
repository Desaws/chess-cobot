from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import yaml


def _check_calibration(path: Path, max_rmse_mm: float) -> tuple[bool, str]:
    if not path.exists():
        return False, f"Файл не найден: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))
    rmse = float(data.get("rmse_mm", 999.0))
    if rmse > max_rmse_mm:
        return False, f"RMSE={rmse:.2f} мм превышает лимит {max_rmse_mm:.2f} мм"
    if "homography_px_to_board_mm" not in data:
        return False, "Отсутствует матрица homography_px_to_board_mm"
    return True, f"OK (markers={data.get('markers_detected')}, RMSE={rmse:.2f} мм)"


def _check_stockfish(binary_path: str) -> tuple[bool, str]:
    resolved = shutil.which(binary_path) or (
        binary_path if Path(binary_path).exists() else None)
    if not resolved:
        return False, f"Бинарник не найден: {binary_path} (будет fallback на IdleEngine)"
    return True, f"OK ({resolved})"


def _check_serial_port(port: str) -> tuple[bool, str]:
    p = Path(port)
    if not p.exists():
        return False, f"Порт не найден: {port}"
    return True, f"OK ({port} доступен)"


def _check_camera() -> tuple[bool, str]:
    try:
        import picamera2  # type: ignore[import-not-found]  # noqa: F401
        return True, "OK (picamera2 установлена)"
    except ImportError:
        pass
    try:
        import cv2  # type: ignore[import-not-found]  # noqa: F401
        return True, "OK (fallback на OpenCV VideoCapture)"
    except ImportError:
        return False, "Не найдены ни picamera2, ни cv2"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Предполётная проверка окружения Pi 5.")
    parser.add_argument("--config", type=Path,
                        default=Path("config/profiles/pi5_live.yaml"))
    parser.add_argument("--max-rmse-mm", type=float, default=3.5)
    args = parser.parse_args()

    if not args.config.exists():
        print(f"[FAIL] Конфиг не найден: {args.config}")
        return 1

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    cal_path = Path(cfg.get("calibration", {}).get(
        "path", "artifacts/calibration.json"))
    port = str(cfg.get("arm", {}).get("port", "/dev/ttyUSB0"))
    sf_bin = str(cfg.get("engine", {}).get(
        "binary_path", "/usr/games/stockfish"))

    checks = [
        ("calibration", *_check_calibration(cal_path, args.max_rmse_mm)),
        ("serial_port", *_check_serial_port(port)),
        ("camera", *_check_camera()),
        ("stockfish", *_check_stockfish(sf_bin)),
    ]

    failed = 0
    for name, ok, msg in checks:
        status = "OK" if ok else "FAIL"
        print(f"[{status:4s}] {name:12s}: {msg}")
        if not ok and name != "stockfish":
            failed += 1

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
