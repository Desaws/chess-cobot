from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def validate_jsonl(path: Path, *, board_z_mm: float = 0.0, min_clearance_mm: float = 0.0) -> list[str]:
    errors: list[str] = []
    gripper_closed = False

    lines = path.read_text(encoding="utf-8").splitlines()
    for line_no, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        rec = json.loads(raw)
        step = rec.get("step", {})
        action = step.get("action")
        speed = float(step.get("speed_mm_s", 0.0))
        if speed <= 0:
            errors.append(f"Строка {line_no}: некорректная скорость {speed}.")

        pose = step.get("pose")
        if pose is not None:
            z = float(pose["z_mm"])
            if z < board_z_mm + min_clearance_mm:
                errors.append(
                    f"Строка {line_no} ({step.get('tag')}): z={z:.2f} ниже порога {board_z_mm + min_clearance_mm:.2f}."
                )

        if action == "grip":
            if gripper_closed:
                errors.append(f"Строка {line_no}: повторный grip без release.")
            gripper_closed = True
        elif action == "release":
            if not gripper_closed:
                errors.append(
                    f"Строка {line_no}: release при открытом схвате.")
            gripper_closed = False

    if gripper_closed:
        errors.append(
            "Конец траектории: схват остался зажатым после последнего шага.")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Проверка JSONL-траектории манипулятора.")
    parser.add_argument("jsonl_path", type=Path)
    parser.add_argument("--board-z-mm", type=float, default=0.0)
    parser.add_argument("--min-clearance-mm", type=float, default=0.0)
    args = parser.parse_args()

    errors = validate_jsonl(
        args.jsonl_path,
        board_z_mm=args.board_z_mm,
        min_clearance_mm=args.min_clearance_mm,
    )
    if errors:
        for err in errors:
            print(f"[FAIL] {err}")
        return 1
    print(f"[OK] Траектория {args.jsonl_path} прошла проверку.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
