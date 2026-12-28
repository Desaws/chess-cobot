from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
from pathlib import Path
import numpy as np
import pytest

from chess_arm.adapters.mock.replay_camera import ReplayCamera


def _fixtures_dir(tmp_path: Path) -> Path:
    repo_fixtures = Path(__file__).resolve().parent / "fixtures" / "charuco"
    if repo_fixtures.exists() and any(repo_fixtures.iterdir()):
        return repo_fixtures

    gen_path = Path(__file__).resolve(
    ).parents[1] / "scripts" / "generate_charuco_fixtures.py"
    if not gen_path.exists():
        pytest.skip(
            "Отсутствуют фикстуры tests/fixtures/charuco и генератор скрипта.")

    spec = importlib.util.spec_from_file_location(
        "generate_charuco_fixtures", gen_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_dir = tmp_path / "charuco"
    mod.generate_fixtures(out_dir, squares_x=8, squares_y=8,
                          dictionary_name="DICT_4X4_50")
    return out_dir


def _load_fixture_meta(fx_dir: Path) -> dict:
    for name in ("board_config.charuco.json", "metadata.json", "config.json"):
        path = fx_dir / name
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _load_pipeline(meta: dict):
    modules = (
        "chess_arm.adapters.vision_charuco",
        "chess_arm.vision.charuco_pipeline",
        "chess_arm.adapters.vision.charuco_pipeline",
    )
    for module_name in modules:
        try:
            mod = importlib.import_module(module_name)
        except ImportError:
            continue

        cls = getattr(mod, "ChArUcoVisionPipeline", None) or getattr(
            mod, "CharucoVisionPipeline", None)
        if cls is None:
            continue

        cfg_cls = getattr(mod, "ChArUcoBoardConfig", None)
        sig = inspect.signature(cls.__init__)
        params = [p for name, p in sig.parameters.items() if name != "self"]
        if not params:
            return cls()

        if cfg_cls is not None:
            cfg_sig = inspect.signature(cfg_cls.__init__)
            cfg_kwargs = {}
            for key in (
                "dictionary_name",
                "squares_x",
                "squares_y",
                "square_length_m",
                "marker_length_m",
                "min_charuco_corners",
            ):
                if key in cfg_sig.parameters and key in meta:
                    cfg_kwargs[key] = meta[key]
            cfg_kwargs.setdefault(
                "dictionary_name", "DICT_4X4_50") if "dictionary_name" in cfg_sig.parameters else None
            cfg_kwargs.setdefault(
                "squares_x", 8) if "squares_x" in cfg_sig.parameters else None
            cfg_kwargs.setdefault(
                "squares_y", 8) if "squares_y" in cfg_sig.parameters else None
            try:
                return cls(cfg_cls(**cfg_kwargs))
            except TypeError:
                return cls(cfg_cls())

        pytest.skip(
            "Конструктор ChArUcoVisionPipeline требует конфиг без доступного класса.")

    pytest.skip("Класс ChArUcoVisionPipeline не найден в текущем пакете.")


def _run_pipeline(pipeline, frame):
    for method_name in (
        "analyze",
        "analyze_frame",
        "process_frame",
        "detect",
        "detect_board",
        "read_board",
        "infer",
        "run",
    ):
        fn = getattr(pipeline, method_name, None)
        if not callable(fn):
            continue
        try:
            return fn(frame)
        except TypeError:
            image = getattr(frame, "image_bgr", None)
            if image is None:
                image = getattr(frame, "image", None)
            if image is not None:
                return fn(image)
            raise

    public_methods = [m for m in dir(pipeline) if not m.startswith("_")]
    pytest.fail(
        f"У {type(pipeline).__name__} не найден метод обработки кадра. "
        f"Доступные публичные атрибуты: {public_methods}"
    )


def _make_occluded_frame(frame):
    h, w = frame.height, frame.width
    zeros = np.zeros((h, w, 3), dtype=np.uint8)
    if hasattr(frame, "image_bgr"):
        return frame.__class__(
            frame_id=frame.frame_id + 1,
            timestamp_ms=getattr(frame, "timestamp_ms", 0) + 1,
            image_bgr=zeros,
            width=w,
            height=h,
        )
    return frame.__class__(
        frame_id=frame.frame_id + 1,
        width=w,
        height=h,
        image=zeros,
    )


def test_charuco_fixtures_replay_and_pipeline(tmp_path: Path) -> None:
    fx_dir = _fixtures_dir(tmp_path)
    meta = _load_fixture_meta(fx_dir)
    cam = ReplayCamera.from_directory(fx_dir)
    cam.open()
    try:
        frame = cam.read_frame()
    finally:
        cam.close()

    assert frame.width > 0 and frame.height > 0

    pipeline = _load_pipeline(meta)
    obs_clean = _run_pipeline(pipeline, frame)
    assert obs_clean is not None
    assert obs_clean.homography_ok is True, (
        f"homography_ok=False, warnings={obs_clean.warnings}, meta={meta}"
    )
    assert len(obs_clean.cells) == 64

    occluded_frame = _make_occluded_frame(frame)
    obs_occluded = _run_pipeline(pipeline, occluded_frame)
    assert obs_occluded.homography_ok is False or any(
        cell.confidence < 0.45 for cell in obs_occluded.cells.values()
    )
