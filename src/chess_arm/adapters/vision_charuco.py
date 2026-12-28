from __future__ import annotations

from dataclasses import dataclass
import chess
import cv2
import numpy as np

from chess_arm.domain.models import BoardObservation, CellPrediction, Frame


@dataclass(frozen=True)
class ChArUcoBoardConfig:
    dictionary_name: str = "DICT_4X4_50"
    squares_x: int = 12
    squares_y: int = 12
    square_length_m: float = 0.035
    marker_length_m: float = 0.024
    # Координаты 4 углов рабочей шахматной зоны внутри системы ChArUco (в метрах)
    board_corners_xy_m: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ] = (
        (0.07, 0.35),   # a1
        (0.35, 0.35),   # h1
        (0.35, 0.07),   # h8
        (0.07, 0.07),   # a8
    )
    min_charuco_corners: int = 6
    warped_size_px: int = 800
    cell_margin_ratio: float = 0.15


class ChArUcoVisionPipeline:
    def __init__(
        self,
        config: ChArUcoBoardConfig,
        camera_matrix: np.ndarray | None = None,
        dist_coeffs: np.ndarray | None = None,
        empty_reference_warped: np.ndarray | None = None,
        occupancy_diff_threshold: float = 22.0,
    ) -> None:
        self.config = config
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        self.empty_reference_warped = empty_reference_warped
        self.occupancy_diff_threshold = occupancy_diff_threshold

        dict_id = getattr(cv2.aruco, config.dictionary_name)
        self._dictionary = cv2.aruco.getPredefinedDictionary(dict_id)
        self._board = cv2.aruco.CharucoBoard(
            (config.squares_x, config.squares_y),
            config.square_length_m,
            config.marker_length_m,
            self._dictionary,
        )
        params = cv2.aruco.CharucoParameters()
        if camera_matrix is not None:
            params.cameraMatrix = camera_matrix
        if dist_coeffs is not None:
            params.distCoeffs = dist_coeffs
        self._detector = cv2.aruco.CharucoDetector(self._board, params)

    def _undistort_if_calibrated(self, image_bgr: np.ndarray) -> np.ndarray:
        if self.camera_matrix is None or self.dist_coeffs is None:
            return image_bgr
        return cv2.undistort(image_bgr, self.camera_matrix, self.dist_coeffs)

    def compute_homography(
        self, image_bgr: np.ndarray
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        undistorted = self._undistort_if_calibrated(image_bgr)
        gray = cv2.cvtColor(undistorted, cv2.COLOR_BGR2GRAY)

        charuco_corners, charuco_ids, _, _ = self._detector.detectBoard(gray)
        if charuco_ids is None or len(charuco_ids) < self.config.min_charuco_corners:
            return None, None

        ids_flat = charuco_ids.flatten()
        obj_corners = self._board.getChessboardCorners()
        obj_pts = obj_corners[ids_flat, :2].astype(np.float32)
        img_pts = charuco_corners.reshape(-1, 2).astype(np.float32)

        # Перевод координат ChArUco (м) -> пиксели кадра
        h_board_to_px, mask = cv2.findHomography(
            obj_pts, img_pts, cv2.RANSAC, 3.0)
        if h_board_to_px is None or mask is None or int(mask.sum()) < self.config.min_charuco_corners:
            return None, None

        src_board = np.array(self.config.board_corners_xy_m,
                             dtype=np.float32).reshape(-1, 1, 2)
        src_px = cv2.perspectiveTransform(
            src_board, h_board_to_px).reshape(4, 2)

        s = float(self.config.warped_size_px)
        dst_px = np.array(
            [[0.0, s], [s, s], [s, 0.0], [0.0, 0.0]],  # a1, h1, h8, a8
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(src_px, dst_px)
        warped = cv2.warpPerspective(
            undistorted,
            matrix,
            (self.config.warped_size_px, self.config.warped_size_px),
        )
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
                warnings=("charuco_homography_failed",),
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
                diff = float(
                    np.mean(
                        np.abs(
                            patch.astype(np.float32)
                            - ref_gray[y0:y1, x0:x1].astype(np.float32)
                        )
                    )
                )
                occupancy = min(
                    1.0, max(0.0, diff / (self.occupancy_diff_threshold * 1.8)))
                conf = min(
                    1.0, 0.55 + abs(diff - self.occupancy_diff_threshold) / 100.0)
            else:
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
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
        ratio = float(np.count_nonzero(mask)) / max(1, mask.size)
        return ratio > 0.18
