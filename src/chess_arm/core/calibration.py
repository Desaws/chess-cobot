from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import cv2
import numpy as np

from chess_arm.domain.models import Pose3D


@dataclass(frozen=True)
class WorkspaceEnvelope:
    min_radius_mm: float = 90.0
    max_radius_mm: float = 460.0
    min_z_mm: float = -5.0
    max_z_mm: float = 280.0


@dataclass
class CameraIntrinsics:
    camera_matrix: np.ndarray  # 3x3
    dist_coeffs: np.ndarray    # (N,)

    def undistort_point(self, u_px: float, v_px: float) -> tuple[float, float]:
        pts = np.array([[[u_px, v_px]]], dtype=np.float64)
        und = cv2.undistortPoints(
            pts, self.camera_matrix, self.dist_coeffs, P=self.camera_matrix)
        return float(und[0, 0, 0]), float(und[0, 0, 1])


@dataclass
class BoardCalibration:
    homography_px_to_mm: np.ndarray  # 3x3
    board_z_mm: float
    envelope: WorkspaceEnvelope
    intrinsics: CameraIntrinsics | None = None

    def pixel_to_robot(self, u_px: float, v_px: float, z_mm: float | None = None) -> Pose3D:
        if self.intrinsics is not None:
            u_px, v_px = self.intrinsics.undistort_point(u_px, v_px)

        vec = np.array([u_px, v_px, 1.0], dtype=np.float64)
        mapped = self.homography_px_to_mm @ vec
        if abs(mapped[2]) < 1e-9:
            raise ValueError("Вырожденное преобразование калибровки.")
        x_mm = float(mapped[0] / mapped[2])
        y_mm = float(mapped[1] / mapped[2])
        target_z = self.board_z_mm if z_mm is None else float(z_mm)
        pose = Pose3D(x_mm=x_mm, y_mm=y_mm, z_mm=target_z)
        self.validate_pose(pose)
        return pose

    def validate_pose(self, pose: Pose3D) -> None:
        radius = float(np.hypot(pose.x_mm, pose.y_mm))
        if not (self.envelope.min_radius_mm <= radius <= self.envelope.max_radius_mm):
            raise ValueError(
                f"Точка ({pose.x_mm:.1f}, {pose.y_mm:.1f}) вне радиуса манипулятора: r={radius:.1f} мм."
            )
        if not (self.envelope.min_z_mm <= pose.z_mm <= self.envelope.max_z_mm):
            raise ValueError(
                f"Высота z={pose.z_mm:.1f} мм вне допустимого диапазона.")

    @classmethod
    def fit_from_pairs(
        cls,
        pixel_pts: list[tuple[float, float]],
        robot_pts_mm: list[tuple[float, float]],
        board_z_mm: float = 0.0,
        envelope: WorkspaceEnvelope | None = None,
        intrinsics: CameraIntrinsics | None = None,
    ) -> tuple["BoardCalibration", float]:
        if len(pixel_pts) < 4 or len(pixel_pts) != len(robot_pts_mm):
            raise ValueError(
                "Нужно минимум 4 согласованные пары точек (px, mm).")

        prepared_px = (
            [intrinsics.undistort_point(u, v) for u, v in pixel_pts]
            if intrinsics is not None
            else pixel_pts
        )
        src = np.array(prepared_px, dtype=np.float64)
        dst = np.array(robot_pts_mm, dtype=np.float64)

        H, _ = cv2.findHomography(src, dst)
        if H is None:
            raise RuntimeError("Не удалось построить матрицу калибровки.")

        calib = cls(
            homography_px_to_mm=H,
            board_z_mm=board_z_mm,
            envelope=envelope or WorkspaceEnvelope(),
            intrinsics=intrinsics,
        )
        errors = []
        for (u, v), (rx, ry) in zip(pixel_pts, robot_pts_mm):
            pred = calib.pixel_to_robot(u, v, z_mm=board_z_mm)
            errors.append((pred.x_mm - rx) ** 2 + (pred.y_mm - ry) ** 2)
        rmse_mm = float(np.sqrt(np.mean(errors)))
        return calib, rmse_mm

    def save(self, path: Path) -> None:
        payload: dict[str, object] = {
            "board_z_mm": self.board_z_mm,
            "homography_px_to_mm": self.homography_px_to_mm.tolist(),
            "envelope": self.envelope.__dict__,
        }
        if self.intrinsics is not None:
            payload["intrinsics"] = {
                "camera_matrix": self.intrinsics.camera_matrix.tolist(),
                "dist_coeffs": self.intrinsics.dist_coeffs.tolist(),
            }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BoardCalibration":
        data = json.loads(path.read_text(encoding="utf-8"))
        intrinsics = None
        if "intrinsics" in data and data["intrinsics"] is not None:
            intrinsics = CameraIntrinsics(
                camera_matrix=np.array(
                    data["intrinsics"]["camera_matrix"], dtype=np.float64),
                dist_coeffs=np.array(
                    data["intrinsics"]["dist_coeffs"], dtype=np.float64),
            )
        return cls(
            homography_px_to_mm=np.array(
                data["homography_px_to_mm"], dtype=np.float64),
            board_z_mm=float(data["board_z_mm"]),
            envelope=WorkspaceEnvelope(**data["envelope"]),
            intrinsics=intrinsics,
        )
