from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Предполётная проверка окружения.")
    parser.add_argument("--stockfish", type=Path,
                        default=Path("/usr/games/stockfish"))
    parser.add_argument("--config", type=Path,
                        default=Path("config/profiles/mock_dev.yaml"))
    args = parser.parse_args()

    checks: list[tuple[str, bool, str]] = []

    sf_path = shutil.which(str(args.stockfish)) or (
        str(args.stockfish) if args.stockfish.exists() else None)
    checks.append(
        ("Stockfish UCI", sf_path is not None, sf_path or "не найден"))

    checks.append(("Профиль конфига", args.config.exists(), str(args.config)))

    for mod in ("chess", "cv2", "numpy", "fastapi", "yaml"):
        try:
            __import__(mod)
            checks.append((f"Модуль {mod}", True, "ok"))
        except Exception as exc:
            checks.append((f"Модуль {mod}", False, str(exc)))

    intrinsics = Path("config/camera_intrinsics.json")
    robot_calib = Path("config/robot_calibration.json")
    checks.append(("Оптика ChArUco", intrinsics.exists(), str(intrinsics)))
    checks.append(
        ("Калибровка робота", robot_calib.exists(), str(robot_calib)))

    ok_all = True
    for name, ok, detail in checks:
        status = "OK" if ok else "WARN/FAIL"
        print(f"[{status}] {name}: {detail}")
        if name in ("Профиль конфига", "Модуль chess", "Модуль cv2", "Модуль numpy") and not ok:
            ok_all = False

    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
