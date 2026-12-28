from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
import cv2
import numpy as np

from chess_arm.domain.models import Frame


@dataclass(frozen=True)
class ReplayFrameItem:
    image_path: Path
    timestamp_ms: int = 0


class ReplayCamera:
    def __init__(
        self,
        items: list[ReplayFrameItem] | None = None,
        *,
        loop: bool = False,
        fallback_size: tuple[int, int] = (800, 800),
    ) -> None:
        self.items = list(items or [])
        self.loop = loop
        self.fallback_size = fallback_size
        self._index = 0
        self._frame_id = 0
        self._opened = False

    @classmethod
    def from_directory(cls, directory: Path, *, loop: bool = False) -> "ReplayCamera":
        paths = sorted(
            list(directory.glob("*.png"))
            + list(directory.glob("*.jpg"))
            + list(directory.glob("*.jpeg"))
        )
        items = [ReplayFrameItem(image_path=p, timestamp_ms=i * 100)
                 for i, p in enumerate(paths)]
        return cls(items=items, loop=loop)

    def open(self) -> None:
        self._opened = True
        self._index = 0

    def read_frame(self, timeout_ms: int = 1000) -> Frame:
        _ = timeout_ms
        if not self._opened:
            self.open()

        self._frame_id += 1
        now_ms = int(time.time() * 1000)

        if not self.items:
            w, h = self.fallback_size
            blank = np.zeros((h, w, 3), dtype=np.uint8)
            return Frame(
                frame_id=self._frame_id,
                timestamp_ms=now_ms,
                image_bgr=blank,
                width=w,
                height=h,
            )

        if self._index >= len(self.items):
            if self.loop:
                self._index = 0
            else:
                raise StopIteration("Кадры в ReplayCamera закончились.")

        item = self.items[self._index]
        self._index += 1

        image = cv2.imread(str(item.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(
                f"Не удалось прочитать кадр: {item.image_path}")

        h, w = image.shape[:2]
        ts = item.timestamp_ms if item.timestamp_ms > 0 else now_ms
        return Frame(
            frame_id=self._frame_id,
            timestamp_ms=ts,
            image_bgr=image,
            width=w,
            height=h,
        )

    def close(self) -> None:
        self._opened = False
