from __future__ import annotations

from dataclasses import dataclass
import chess
import cv2
import numpy as np

from chess_arm.domain.models import BoardObservation, CellPrediction, Frame


@dataclass(frozen=True)
class ArUcoBoardConfig:
    dictionary_name: str = "DICT_4X4_50"
    # Порядок ID углов: [a1, h1, h8, a8] (или [tl, tr, br, bl] после учёта ориентации)
    corner_ids: tuple[int, int, int, int] = (0, 1, 2, 3)
    warped_size_px: int = 800
    cell_margin_ratio: float = 0.15


class ArUcoVisionPipeline:
    def __init__(
        self,
        config: ArUcoBoardConfig,
        empty_reference_warped: np.ndarray | None = None,
        occupancy_diff_threshold: float = 22.0,
    ) -> None:
        self.config = config
        self.empty_reference_warped = empty_reference_warped
        self.occupancy_diff_threshold = occupancy_diff_threshold

        dict_id = getattr(cv2.aruco, config.dictionary_name)
        self._dictionary = cv2.aruco.getPredefinedDictionary(dict_id)
        self._params = cv2.aruco.DetectorParameters()
        self._detector = cv2.aruco.ArucoDetector(
            self._dictionary, self._params)

    def compute_homography(self, image_bgr: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._detector.detectMarkers(gray)
        if ids is None or len(ids) < 4:
            return None, None

        id_to_center: dict[int, np.ndarray] = {}
        for marker_corners, marker_id in zip(corners, ids.flatten()):
            pts = marker_corners.reshape(4, 2)
            id_to_center[int(marker_id)] = pts.mean(axis=0)

        if not all(cid in id_to_center for cid in self.config.corner_ids):
            return None, None

        src_pts = np.array(
            [id_to_center[cid] for cid in self.config.corner_ids],
            dtype=np.float32,
        )
        s = float(self.config.warped_size_px)
        dst_pts = np.array(
            [[0.0, s], [s, s], [s, 0.0], [0.0, 0.0]],  # a1, h1, h8, a8
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(
            image_bgr, matrix, (self.config.warped_size_px, self.config.warped_size_px))
        return matrix, warped

    def analyze(self, frame: Frame) -> BoardObservation:
        image = frame.image_bgr
        assert isinstance(image, np.ndarray)
        matrix, warped = self.compute_homography(image)
        if matrix is None or warped is None:
            return BoardObservation(
                frame_id=frame.frame_id,
                homography_ok=False,
                cells={},
                warnings=("aruco_homography_failed",),
            )

        gray_warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        ref_gray = (
            cv2.cvtColor(self.empty_reference_warped, cv2.COLOR_BGR2GRAY)
            if self.empty_reference_warped is not None
            else None
        )

        cell_px = self.config.warped_size_px / 8.0
        margin = cell_px * self.config.cell_margin_ratio
        cells: dict[str, CellPrediction] = {}

        for sq_idx, sq_name in enumerate(chess.SQUARE_NAMES):
            file_i = chess.square_file(sq_idx)
            rank_i = chess.square_rank(sq_idx)
            row_from_top = 7 - rank_i
            col = file_i

            x0 = int(col * cell_px + margin)
            x1 = int((col + 1) * cell_px - margin)
            y0 = int(row_from_top * cell_px + margin)
            y1 = int((row_from_top + 1) * cell_px - margin)

            patch = gray_warped[y0:y1, x0:x1]
            if ref_gray is not None:
                diff = float(np.mean(
                    np.abs(patch.astype(np.float32) - ref_gray[y0:y1, x0:x1].astype(np.float32))))
                occupancy = min(
                    1.0, max(0.0, diff / (self.occupancy_diff_threshold * 1.8)))
                conf = min(
                    1.0, 0.55 + abs(diff - self.occupancy_diff_threshold) / 100.0)
            else:
                # Запасной режим без эталона пустой доски: локальный контраст граней
                edges = cv2.Canny(patch, 60, 160)
                ratio = float(np.count_nonzero(edges)) / max(1, edges.size)
                occupancy = min(1.0, ratio * 8.0)
                conf = 0.6

            cells[sq_name] = CellPrediction(
                square=sq_name,
                occupancy=occupancy,
                piece_label=None,
                confidence=conf,
            )

        return BoardObservation(frame_id=frame.frame_id, homography_ok=True, cells=cells)

    def detect_hand_intrusion(self, frame: Frame) -> bool:
        image = frame.image_bgr
        assert isinstance(image, np.ndarray)
        # Быстрая эвристика для оффлайн-прогона: резкий рост светлых/кожных областей над доской
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
        ratio = float(np.count_nonzero(mask)) / max(1, mask.size)
        return ratio > 0.18
