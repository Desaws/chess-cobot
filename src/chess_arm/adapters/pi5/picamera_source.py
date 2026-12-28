from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np


@dataclass(frozen=True)
class CameraFrame:
    frame_id: int
    width: int
    height: int
    image: np.ndarray
    timestamp_s: float


@dataclass(frozen=True)
class PiCameraConfig:
    width: int = 960
    height: int = 720
    fps: int = 15
    read_timeout_s: float = 2.0
    fallback_device_index: int = 0
    prefer_picamera2: bool = True


class PiCameraSource:
    def __init__(self, config: PiCameraConfig | None = None) -> None:
        self.config = config or PiCameraConfig()
        self._picam = None
        self._cap = None
        self._frame_id = 0
        self._backend: str | None = None

    def open(self) -> None:
        if self._backend is not None:
            return

        if self.config.prefer_picamera2:
            try:
                # type: ignore[import-not-found]
                from picamera2 import Picamera2

                picam = Picamera2()
                cam_cfg = picam.create_video_configuration(
                    main={"size": (self.config.width,
                                   self.config.height), "format": "RGB888"}
                )
                picam.configure(cam_cfg)
                picam.start()
                self._picam = picam
                self._backend = "picamera2"
                return
            except ImportError:
                pass

        import cv2  # type: ignore[import-not-found]

        cap = cv2.VideoCapture(self.config.fallback_device_index)
        if not cap.isOpened():
            raise RuntimeError(
                f"Не удалось открыть камеру (picamera2 недоступна, device={self.config.fallback_device_index})."
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.config.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.config.height))
        cap.set(cv2.CAP_PROP_FPS, float(self.config.fps))
        self._cap = cap
        self._backend = "opencv"

    def read_frame(self) -> CameraFrame:
        if self._backend is None:
            raise RuntimeError("PiCameraSource не открыт. Вызовите open().")

        deadline = time.monotonic() + self.config.read_timeout_s
        while time.monotonic() < deadline:
            if self._backend == "picamera2" and self._picam is not None:
                arr = self._picam.capture_array()
                if arr is not None and arr.size > 0:
                    self._frame_id += 1
                    h, w = arr.shape[:2]
                    return CameraFrame(
                        frame_id=self._frame_id,
                        width=int(w),
                        height=int(h),
                        image=arr,
                        timestamp_s=time.monotonic(),
                    )
            elif self._backend == "opencv" and self._cap is not None:
                ok, frame = self._cap.read()
                if ok and frame is not None and frame.size > 0:
                    self._frame_id += 1
                    h, w = frame.shape[:2]
                    return CameraFrame(
                        frame_id=self._frame_id,
                        width=int(w),
                        height=int(h),
                        image=frame,
                        timestamp_s=time.monotonic(),
                    )
            time.sleep(0.01)

        raise TimeoutError(
            f"Таймаут чтения кадра ({self.config.read_timeout_s:.2f} с) в backend={self._backend}."
        )

    def close(self) -> None:
        if self._picam is not None:
            try:
                self._picam.stop()
                self._picam.close()
            finally:
                self._picam = None
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None
        self._backend = None
