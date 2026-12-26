from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Sequence

from ..pose_math import Landmark

import logging
from pathlib import Path

import numpy as np

LOGGER = logging.getLogger("so101_human_follow.pose_detector")
HEAD_MIN_CONFIDENCE = 0.55
_HEAD_POINTS = (0, 2, 5, 7, 8, 9, 10)
_FACE_VERIFY_INTERVAL_S = 0.25
_FACE_CONFIRM_FRAMES = 3
_FACE_CONFIRM_SPAN_S = 0.12
_FACE_FRAME_MAX_GAP_S = 0.35


@dataclass(frozen=True)
class _HeadObservation:
    center: tuple[float, float] | None = None
    box: tuple[float, float, float, float] | None = None
    confidence: float = 0.0
    source: str | None = None
    track_id: str | None = None
    verified: bool = False
    state: str = ""


def _reliable_point(point: Landmark, min_confidence: float) -> bool:
    return (
        all(math.isfinite(value) for value in (point.x, point.y, point.visibility, point.presence))
        and min(point.visibility, point.presence) >= min_confidence
        and 0.0 <= point.x <= 1.0 and 0.0 <= point.y <= 1.0
    )


def _pose_head(landmarks: Sequence[Landmark]) -> _HeadObservation:
    """Recover a head target from reliable facial points even without arm channels."""
    points = [landmarks[index] for index in _HEAD_POINTS
              if index < len(landmarks) and _reliable_point(landmarks[index], HEAD_MIN_CONFIDENCE)]
    if len(points) < 2:
        return _HeadObservation()
    left, right = min(p.x for p in points), max(p.x for p in points)
    top, bottom = min(p.y for p in points), max(p.y for p in points)
    if max(right - left, bottom - top) < 0.015:
        return _HeadObservation()
    pad_x = max(0.015, (right - left) * 0.35)
    pad_y = max(0.015, (bottom - top) * 0.55, (right - left) * 0.45)
    return _HeadObservation(
        (sum(p.x for p in points) / len(points), sum(p.y for p in points) / len(points)),
        (max(0.0, left - pad_x), max(0.0, top - pad_y),
         min(1.0, right + pad_x), min(1.0, bottom + pad_y)),
        min(min(p.visibility, p.presence) for p in points), "pose", verified=True, state="pose",
    )


def face_candidates(face_result, image_shape: Sequence[int]) -> tuple[_HeadObservation, ...]:
    """保留所有合格的人脸框，姓名匹配不依赖骨架。"""
    if len(image_shape) < 2 or min(image_shape[:2]) <= 0:
        return ()
    height, width = image_shape[:2]
    candidates: list[tuple[float, _HeadObservation]] = []
    for detection in getattr(face_result, "detections", ()):
        box = getattr(detection, "bounding_box", None)
        try:
            score = max(float(category.score) for category in detection.categories)
            x, y = float(box.origin_x) / width, float(box.origin_y) / height
            w, h = float(box.width) / width, float(box.height) / height
        except (AttributeError, TypeError, ValueError, OverflowError):
            continue
        if (not all(math.isfinite(value) for value in (x, y, w, h, score))
                or not HEAD_MIN_CONFIDENCE <= score <= 1.0 or w <= 0.0 or h <= 0.0):
            continue
        left, top, right, bottom = max(0.0, x), max(0.0, y), min(1.0, x + w), min(1.0, y + h)
        visible_area = max(0.0, right - left) * max(0.0, bottom - top)
        if (min(right - left, bottom - top) < 0.035
                or visible_area < 0.0025 or visible_area < w * h * 0.5):
            continue
        candidates.append((visible_area, _HeadObservation(
            ((left + right) / 2.0, (top + bottom) / 2.0),
            (left, top, right, bottom), score, "face",
        )))
    return tuple(c for _, c in sorted(candidates, key=lambda item: item[0], reverse=True))


def _select_head(face_result, image_shape, landmarks):
    return select_target(face_candidates(face_result, image_shape), landmarks)


def select_target(faces, landmarks, preferred_box=None):
    fallback = _pose_head(landmarks)
    if not faces:
        return fallback
    # 姓名是低频观察，不能解除实时检测的多人歧义，也不能让标定跟随小背景人脸。
    selected = _primary_face(faces, fallback)
    if preferred_box is not None and len(faces) > 1 and selected.source == "face":
        matches = [c for c in faces if _head_box_iou(c.box, preferred_box) >= .5]
        if len(matches) == 1 and matches[0] != selected:
            return _HeadObservation(source="ambiguous")
    return selected


def _primary_face(faces, fallback):
    candidates = [((c.box[2]-c.box[0])*(c.box[3]-c.box[1]), c) for c in faces]
    # Associate with the body's reliable head only when that face is large enough
    # to be plausible. A tiny face printed on a poster must not beat a nearby user.
    if fallback.center is not None:
        x, y = fallback.center
        associated = []
        for area, candidate in candidates:
            left, top, right, bottom = candidate.box
            pad_x, pad_y = max(0.03, (right - left) * 0.15), max(0.03, (bottom - top) * 0.15)
            if (area >= candidates[0][0] * 0.3
                    and left - pad_x <= x <= right + pad_x and top - pad_y <= y <= bottom + pad_y):
                associated.append(candidate)
        if associated:
            return min(associated, key=lambda candidate: math.dist(candidate.center, fallback.center))
    if len(candidates) > 1 and candidates[0][0] < candidates[1][0] * 1.8:
        return _HeadObservation(source="ambiguous")
    return candidates[0][1]


def _head_box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union > 0.0 else 0.0


class _YuNetFaceVerifier:
    """Check a BlazeFace proposal using an independent, local ROI detector."""

    def __init__(self, path: Path, score_threshold: float = 0.5, min_iou: float = 0.3):
        import cv2

        # Starting values were checked against two offline screenshots. They
        # are configurable, not a guarantee for every pose or installation.
        self.score_threshold = score_threshold
        self.min_iou = min_iou
        self.detector = cv2.FaceDetectorYN.create(str(path), "", (320, 320), score_threshold, 0.3, 5000)

    def verify(self, frame_bgr: np.ndarray, proposal: _HeadObservation) -> bool:
        import cv2

        if self.detector is None or proposal.box is None or frame_bgr.ndim != 3:
            return False
        height, width = frame_bgr.shape[:2]
        left, top, right, bottom = proposal.box
        if (min(height, width) <= 0 or not all(math.isfinite(value) for value in proposal.box)
                or not 0.0 <= left < right <= 1.0 or not 0.0 <= top < bottom <= 1.0):
            return False
        w, h = right - left, bottom - top
        x1, y1 = max(0, int((left - w * .25) * width)), max(0, int((top - h * .25) * height))
        x2, y2 = min(width, int((right + w * .25) * width)), min(height, int((bottom + h * .25) * height))
        if x2 <= x1 or y2 <= y1:
            return False
        roi = cv2.resize(frame_bgr[y1:y2, x1:x2], (320, 320))
        _, faces = self.detector.detect(roi)
        if faces is None:
            return False
        for row in faces:
            if (len(row) < 15 or not np.isfinite(row).all() or row[-1] < self.score_threshold
                    or row[2] <= 0.0 or row[3] <= 0.0):
                continue
            mapped = (
                (x1 + float(row[0]) * (x2 - x1) / 320) / width,
                (y1 + float(row[1]) * (y2 - y1) / 320) / height,
                (x1 + float(row[0] + row[2]) * (x2 - x1) / 320) / width,
                (y1 + float(row[1] + row[3]) * (y2 - y1) / 320) / height,
            )
            if _head_box_iou(proposal.box, mapped) >= self.min_iou:
                return True
        return False

    def close(self) -> None:
        self.detector = None


class _VerifiedHeadTracker:
    """Require independent verification and fresh consecutive observations."""

    def __init__(self, verifier: _YuNetFaceVerifier | None):
        self.verifier = verifier
        self._sequence = 0
        self.reset()

    def reset(self) -> None:
        self._last: _HeadObservation | None = None
        self._last_at: float | None = None
        self._first_at = 0.0
        self._frames = 0
        self._track_id: str | None = None
        self._verified_at: float | None = None
        self._verified_box: tuple[float, float, float, float] | None = None
        self._track_confirmed = False
        self._association_wait_reason: str | None = None

    def _association_gap(self, now: float) -> float:
        return now - self._last_at if self._last_at is not None else 0.0

    def _pause_association(self, reason: str, now: float) -> None:
        # Retain only the last accepted spatial association, never a rejected
        # frame or its coordinates. Each recovery frame must be verified anew.
        if self._association_wait_reason is None:
            LOGGER.info("face track transition | reason=%s old_track=%s new_track=%s gap_s=%.3f",
                        reason, self._track_id, self._track_id, self._association_gap(now))
        self._association_wait_reason = reason
        self._frames, self._first_at = 0, 0.0
        self._verified_at, self._verified_box = None, None

    def _discard_association(self, reason: str, now: float) -> None:
        if self._track_confirmed:
            LOGGER.info("face track transition | reason=%s old_track=%s new_track=%s gap_s=%.3f",
                        reason, self._track_id, None, self._association_gap(now))
        self.reset()

    @staticmethod
    def _blocked(candidate: _HeadObservation, state: str) -> _HeadObservation:
        return _HeadObservation(confidence=candidate.confidence, source=candidate.source, state=state)

    def update(self, frame: np.ndarray, candidate: _HeadObservation, now: float) -> _HeadObservation:
        if candidate.source != "face":
            # A single missed detection must not discard a confirmed spatial
            # track. Never expose its old coordinates, or extend its lifetime
            # using an empty frame. Reacquisition still needs independent
            # verification and three new, consecutive observations.
            if (candidate.source != "ambiguous" and self._track_confirmed
                    and self._last_at is not None and math.isfinite(now)
                    and 0.0 < now - self._last_at <= _FACE_FRAME_MAX_GAP_S):
                self._pause_association("face_missing", now)
                # Fresh reliable pose points remain usable by the ordinary
                # companion fallback, but never inherit an independent face ID.
                if candidate.source == "pose":
                    return replace(candidate, track_id=None)
                return self._blocked(candidate, "confirming")
            self._discard_association("ambiguous" if candidate.source == "ambiguous" else "face_gap_expired", now)
            return replace(candidate, state="ambiguous") if candidate.source == "ambiguous" else candidate
        if (candidate.center is None or candidate.box is None
                or len(candidate.center) != 2 or len(candidate.box) != 4
                or not all(math.isfinite(value) for value in (*candidate.center, *candidate.box))
                or not all(0.0 <= value <= 1.0 for value in candidate.center)
                or not 0.0 <= candidate.box[0] < candidate.box[2] <= 1.0
                or not 0.0 <= candidate.box[1] < candidate.box[3] <= 1.0):
            self._discard_association("invalid_candidate", now)
            return self._blocked(candidate, "unverified")
        if self.verifier is None:
            self._discard_association("verifier_unavailable", now)
            return self._blocked(candidate, "unavailable")
        if not math.isfinite(now) or (self._last_at is not None and now <= self._last_at):
            self._discard_association("invalid_timestamp", now)
            return self._blocked(candidate, "unverified")
        continuous = bool(
            self._last is not None and self._last_at is not None
            and now - self._last_at <= _FACE_FRAME_MAX_GAP_S
            and math.dist(candidate.center, self._last.center) <= 0.12
            and _head_box_iou(candidate.box, self._last.box) > 0.1
        )
        if not continuous:
            old_track = self._track_id if self._track_confirmed else None
            gap = self._association_gap(now)
            self.reset()
            self._sequence += 1
            self._track_id = f"face-{self._sequence}"
            self._first_at = now
            if old_track is not None:
                LOGGER.info("face track transition | reason=%s old_track=%s new_track=%s gap_s=%.3f",
                            "face_gap_expired" if gap > _FACE_FRAME_MAX_GAP_S else "spatial_jump",
                            old_track, self._track_id, gap)
        verify_due = bool(
            self._verified_at is None or now - self._verified_at >= _FACE_VERIFY_INTERVAL_S
            or self._verified_box is None or _head_box_iou(candidate.box, self._verified_box) < 0.4
            or self._association_wait_reason is not None
        )
        if verify_due:
            try:
                accepted = self.verifier.verify(frame, candidate)
            except Exception as exc:
                LOGGER.warning("Face verification failed; independent face tracking disabled: %s", exc)
                self.verifier.close()
                self.verifier = None
                self._discard_association("verifier_failed", now)
                return self._blocked(candidate, "unavailable")
            if not accepted:
                if continuous and self._track_confirmed:
                    # A single recheck miss is not proof that a different person
                    # appeared. Keep a bounded internal association, with no
                    # public target until fresh independent confirmation passes.
                    self._pause_association("reverification_failed", now)
                else:
                    self.reset()
                return self._blocked(candidate, "unverified")
            self._verified_at, self._verified_box = now, candidate.box
        accepted_gap = self._association_gap(now)
        self._last, self._last_at = candidate, now
        if self._frames == 0:
            self._first_at = now
        self._frames += 1
        if self._frames < _FACE_CONFIRM_FRAMES or now - self._first_at + 1e-9 < _FACE_CONFIRM_SPAN_S:
            return _HeadObservation(confidence=candidate.confidence, source="face",
                                    track_id=self._track_id, state="confirming")
        if not self._track_confirmed:
            LOGGER.info("face track transition | reason=confirmed old_track=%s new_track=%s gap_s=%.3f",
                        None, self._track_id, accepted_gap)
        elif self._association_wait_reason is not None:
            LOGGER.info("face track transition | reason=reconfirmed old_track=%s new_track=%s gap_s=%.3f",
                        self._track_id, self._track_id, accepted_gap)
        if self._association_wait_reason is not None:
            self._association_wait_reason = None
        self._track_confirmed = True
        return replace(candidate, track_id=self._track_id, verified=True, state="verified")

    def close(self) -> None:
        self.reset()
        if self.verifier is not None:
            self.verifier.close()
            self.verifier = None
