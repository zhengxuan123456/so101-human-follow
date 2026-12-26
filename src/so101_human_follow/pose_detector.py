from __future__ import annotations

import math
import logging
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from .config import PoseSettings
from .pose_math import PoseFeatures

# 保留原导入路径。旧版 CLI、控制台和离线测试共用同一组视觉实现。
from .perception.observation import PoseDetection
from .perception.faces import (
    HEAD_MIN_CONFIDENCE, _HeadObservation, _VerifiedHeadTracker, _YuNetFaceVerifier,
    _head_box_iou, _pose_head, _reliable_point, _select_head, face_candidates, select_target,
)
from .perception.landmarks import body_channels, hand_channels, select_hand
from .perception.fusion import fuse_channels

LOGGER = logging.getLogger(__name__)


class MediaPipePoseDetector:
    """Thin wrapper around the current MediaPipe Tasks Pose Landmarker API."""

    def __init__(self, settings: PoseSettings):
        self.settings = settings
        self.model_path = Path(settings.model_path)
        self.hand_model_path = Path(settings.hand_model_path)
        self.face_model_path = (
            Path(settings.face_model_path) if settings.face_model_path is not None
            else self.model_path.with_name("blaze_face_short_range.tflite")
        )
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "MediaPipe is not installed. Use an isolated clone of the lerobot environment, then run "
                "'python -m pip install -r requirements-vision.txt'."
            ) from exc

        self.mp = mp
        pose_options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            # The arm-mounted camera often sees printed people/robots in the
            # background.  Asking MediaPipe for two poses made those posters a
            # hard "multiple people" fault and dropped every control channel.
            # This controller follows one operator, so keep only the strongest
            # pose candidate.
            num_poses=1,
            min_pose_detection_confidence=settings.min_detection_confidence,
            min_pose_presence_confidence=settings.min_presence_confidence,
            min_tracking_confidence=settings.min_tracking_confidence,
            output_segmentation_masks=False,
        )
        hand_options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.hand_model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            # Follow one dominant hand.  With two hands enabled, a hand-only
            # frame could be rejected as ambiguous even though one hand was
            # large and close to the camera.
            num_hands=1,
            min_hand_detection_confidence=settings.hand_min_detection_confidence,
            min_hand_presence_confidence=settings.hand_min_presence_confidence,
            min_tracking_confidence=settings.hand_min_tracking_confidence,
        )
        self._failures = set()
        self.pose_landmarker = self._load("pose", self.model_path,
            mp.tasks.vision.PoseLandmarker.create_from_options, pose_options)
        self.hand_landmarker = self._load("hand", self.hand_model_path,
            mp.tasks.vision.HandLandmarker.create_from_options, hand_options)
        self.face_detector = None
        if self.face_model_path.is_file():
            try:
                face_options = mp.tasks.vision.FaceDetectorOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(self.face_model_path)),
                    running_mode=mp.tasks.vision.RunningMode.VIDEO,
                    min_detection_confidence=HEAD_MIN_CONFIDENCE,
                )
                self.face_detector = mp.tasks.vision.FaceDetector.create_from_options(face_options)
            except Exception as exc:
                LOGGER.warning("Face detector unavailable; using reliable pose head points: %s", exc)
        else:
            LOGGER.warning(
                "Face model missing: %s; using reliable pose head points. Run: python scripts/download_face_model.py",
                self.face_model_path,
            )
        verifier = None
        if self.face_detector is not None:
            verifier_path = (
                Path(settings.face_verifier_model_path) if settings.face_verifier_model_path is not None
                else self.model_path.with_name("face_detection_yunet_2026may.onnx")
            )
            if verifier_path.is_file():
                try:
                    verifier = _YuNetFaceVerifier(
                        verifier_path, settings.face_verifier_score_threshold, settings.face_verifier_min_iou,
                    )
                except Exception as exc:
                    LOGGER.warning("Face verifier unavailable; independent face tracking blocked: %s", exc)
            else:
                LOGGER.warning(
                    "Face verifier missing: %s; independent face tracking blocked. Run: python scripts/download_face_verifier.py",
                    verifier_path,
                )
        self._head_tracker = _VerifiedHeadTracker(verifier)
        self.last_timestamp_ms = -1

        if self.face_detector is None:
            self._failures.add("face")
        if all(v is None for v in (self.pose_landmarker, self.hand_landmarker, self.face_detector)):
            raise RuntimeError("姿态、手势和人脸模型均不可用，请检查本地模型。")
        self.preferred_box = None

    def _load(self, channel, path, factory, options):
        try:
            if not path.is_file():
                raise FileNotFoundError(path.name)
            return factory(options)
        except Exception as exc:
            self._failures.add(channel)
            LOGGER.warning("vision channel unavailable | channel=%s cause=%s", channel, type(exc).__name__)
            return None

    def _read(self, channel, model, image, timestamp_ms, convert, default):
        if model is None:
            return default
        try:
            value = convert(model.detect_for_video(image, timestamp_ms))
        except Exception as exc:
            if channel not in self._failures:
                LOGGER.warning("vision inference failed | channel=%s cause=%s", channel, type(exc).__name__)
            self._failures.add(channel)
            return default
        if channel in self._failures:
            self._failures.remove(channel)
            LOGGER.info("vision channel recovered | channel=%s", channel)
        return value

    def detect(self, frame_bgr: np.ndarray) -> PoseDetection:
        import cv2

        timestamp_ms = int(time.monotonic() * 1000)
        timestamp_ms = max(timestamp_ms, self.last_timestamp_ms + 1)
        self.last_timestamp_ms = timestamp_ms

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb = np.ascontiguousarray(frame_rgb)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=frame_rgb)

        aspect = frame_bgr.shape[1] / frame_bgr.shape[0]
        count, body = self._read("pose", self.pose_landmarker, image, timestamp_ms,
            lambda r: (len(r.pose_landmarks), body_channels(r, self.settings, aspect)),
            (0, ((), PoseFeatures(0., 0., 0., .5), frozenset())))
        hand = self._read("hand", self.hand_landmarker, image, timestamp_ms,
            lambda r: hand_channels(r, body[0], self.settings, aspect),
            ((), None, None, frozenset()))
        faces = self._read("face", self.face_detector, image, timestamp_ms,
            lambda r: face_candidates(r, frame_bgr.shape), ())
        if "face" in self._failures and self.face_detector is not None:
            # MediaPipe 的视频推理器报错后不能复用已关闭的原生句柄。
            try:
                self.face_detector.close()
            except Exception:
                LOGGER.warning("Face detector cleanup failed", exc_info=True)
            self.face_detector = None
        candidate = select_target(faces, body[0], self.preferred_box)
        head = self._head_tracker.update(frame_bgr, candidate, timestamp_ms / 1000.0)
        return fuse_channels(count, body, hand, faces, head, self.settings.min_landmark_visibility,
                             tuple(sorted(self._failures)), timestamp_ms / 1000.0)

    def _select_hand(self, result, pose_landmarks, aspect_ratio):
        return select_hand(self.settings, result, pose_landmarks, aspect_ratio)

    def close(self) -> None:
        try:
            try:
                self._head_tracker.close()
            finally:
                if self.face_detector is not None:
                    self.face_detector.close()
        finally:
            try:
                if self.hand_landmarker is not None:
                    self.hand_landmarker.close()
            finally:
                if self.pose_landmarker is not None:
                    self.pose_landmarker.close()


def orient_camera_frame(
    frame_bgr: np.ndarray,
    *,
    rotation_degrees: float = 0.0,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
) -> np.ndarray:
    """Apply configured image-plane mount correction before visual inference."""

    import cv2

    output = frame_bgr
    if flip_horizontal and flip_vertical:
        output = cv2.flip(output, -1)
    elif flip_horizontal:
        output = cv2.flip(output, 1)
    elif flip_vertical:
        output = cv2.flip(output, 0)
    angle = float(rotation_degrees) % 360.0
    if min(angle, 360.0 - angle) < 1e-6:
        return output
    height, width = output.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    return cv2.warpAffine(
        output,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def annotate_frame(
    frame_bgr: np.ndarray,
    detection: PoseDetection,
    status_lines: Sequence[str],
    *,
    face_target: tuple[float, float] | None = None,
) -> np.ndarray:
    import cv2

    output = frame_bgr.copy()
    height, width = output.shape[:2]
    for left, top, right, bottom in detection.body_boxes:
        cv2.rectangle(output, (int(left*width), int(top*height)),
                      (int(right*width), int(bottom*height)), (85, 185, 210), 1)
    if detection.landmarks:
        connections = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
                       (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
                       (27, 29), (28, 30), (29, 31), (30, 32))
        for start, end in connections:
            if (max(start, end) >= len(detection.landmarks)
                    or not _reliable_point(detection.landmarks[start], 0.5)
                    or not _reliable_point(detection.landmarks[end], 0.5)):
                continue
            a = detection.landmarks[start]
            b = detection.landmarks[end]
            cv2.line(
                output,
                (int(a.x * width), int(a.y * height)),
                (int(b.x * width), int(b.y * height)),
                (40, 220, 40),
                3,
                cv2.LINE_AA,
            )
        for index in detection.visible_joints or (11, 12, 13, 14, 15, 16):
            if index >= len(detection.landmarks) or not _reliable_point(detection.landmarks[index], 0.5):
                continue
            point = detection.landmarks[index]
            cv2.circle(
                output,
                (int(point.x * width), int(point.y * height)),
                5,
                (0, 180, 255),
                -1,
                cv2.LINE_AA,
            )

    if detection.hand_landmarks:
        hand_connections = (
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
        )
        for start, end in hand_connections:
            if (max(start, end) >= len(detection.hand_landmarks)
                    or not _reliable_point(detection.hand_landmarks[start], 0.0)
                    or not _reliable_point(detection.hand_landmarks[end], 0.0)):
                continue
            a = detection.hand_landmarks[start]
            b = detection.hand_landmarks[end]
            cv2.line(
                output,
                (int(a.x * width), int(a.y * height)),
                (int(b.x * width), int(b.y * height)),
                (255, 150, 30),
                2,
                cv2.LINE_AA,
            )
        for point in detection.hand_landmarks:
            if not _reliable_point(point, 0.0):
                continue
            cv2.circle(
                output,
                (int(point.x * width), int(point.y * height)),
                3,
                (255, 220, 40),
                -1,
                cv2.LINE_AA,
            )

    if (detection.head_box is not None and len(detection.head_box) == 4
            and all(math.isfinite(value) for value in detection.head_box)
            and detection.head_confidence >= HEAD_MIN_CONFIDENCE):
        left, top, right, bottom = detection.head_box
        if 0.0 <= left < right <= 1.0 and 0.0 <= top < bottom <= 1.0:
            cv2.rectangle(output, (int(left * width), int(top * height)),
                          (int(right * width), int(bottom * height)), (255, 210, 40), 2, cv2.LINE_AA)
            cv2.putText(output, f"head {detection.head_source or ''} {detection.head_confidence:.2f}",
                        (int(left * width), max(16, int(top * height) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 210, 40), 1, cv2.LINE_AA)

    target = face_target if face_target is not None else detection.head_center
    if (target is not None and len(target) == 2
            and all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in target)):
        x, y = target
        cv2.drawMarker(
            output, (width // 2, height // 2), (160, 160, 160),
            cv2.MARKER_CROSS, markerSize=16, thickness=1, line_type=cv2.LINE_AA,
        )
        cv2.drawMarker(
            output, (int(x * width), int(y * height)), (255, 235, 40),
            cv2.MARKER_CROSS, markerSize=22, thickness=2, line_type=cv2.LINE_AA,
        )

    y = 26
    for line in status_lines:
        cv2.putText(
            output,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            output,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )
        y += 24
    return output

