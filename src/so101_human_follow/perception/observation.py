from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol, Sequence

from ..pose_math import Landmark, PoseFeatures

import numpy as np

Box = tuple[float, float, float, float]

@dataclass(frozen=True)
class PoseDetection:
    features: PoseFeatures | None
    landmarks: tuple[Landmark, ...]
    people_count: int
    reason: str
    hand_landmarks: tuple[Landmark, ...] = ()
    hand_label: str | None = None
    valid_features: frozenset[str] = frozenset()
    head_center: tuple[float, float] | None = None
    head_box: tuple[float, float, float, float] | None = None
    head_confidence: float = 0.0
    head_source: str | None = None
    head_track_id: str | None = None
    head_verified: bool = False
    head_state: str = ""
    # people_count 保留旧接口的骨架数。显示人数用独立的场景估计值。
    face_boxes: tuple[Box, ...] = ()
    body_boxes: tuple[Box, ...] = ()
    visible_joints: tuple[int, ...] = ()
    failed_channels: tuple[str, ...] = ()
    search_hint_x: float | None = None
    captured_at: float | None = None
    body_captured_at: float | None = None

    @property
    def scene_count(self) -> int:
        return max(self.people_count, len(self.face_boxes), len(self.body_boxes),
                   int(self.head_center is not None and self.head_verified))

    @property
    def has_face(self) -> bool:
        return bool(self.face_boxes or self.head_source == "face" and self.head_center is not None)


class Detector(Protocol):
    """替换实时模型时只需实现此接口，无需导入机械臂代码。"""
    def detect(self, frame_bgr: np.ndarray) -> PoseDetection: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class FrameObservation:
    """单调时钟下的一次相机采集。原图仅驻留本机内存，默认不对外发布。"""
    camera_session: int
    sequence: int
    captured_at: float
    processed_at: float
    detection: PoseDetection
    image_bgr: np.ndarray | None = field(repr=False, compare=False)

    def fresh(self, now: float, session: int) -> bool:
        return self.camera_session == session and 0 <= now - self.captured_at <= .25


@dataclass(frozen=True)
class RobotSample:
    """来自外部实测反馈的数据，不能用目标位置代替。"""
    measured_at: float
    positions: tuple[tuple[str, float], ...]


def pair_feedback(frame: FrameObservation, samples: Sequence[RobotSample], *,
                  max_skew_s: float = .05) -> RobotSample | None:
    """为回放或学习接口查找最近的实测值。时间差太大时保留缺失。"""
    usable = (s for s in samples if math.isfinite(s.measured_at) and s.positions
              and all(math.isfinite(v) for _, v in s.positions))
    nearest = min(usable, key=lambda s: abs(s.measured_at-frame.captured_at), default=None)
    if nearest and abs(nearest.measured_at-frame.captured_at) <= max_skew_s:
        return nearest
    return None
