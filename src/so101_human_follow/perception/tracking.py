"""Local visual track IDs, independent of head verification and motor commands.

Use motion prediction, camera motion compensation and conservative, one-to-one
overlap matching. A track ID only joins slow recognizer output to current boxes.
It never supplies a missing face, authorizes calibration or establishes a name.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .faces import _head_box_iou
from .observation import Box


def unique_index(box: Box, candidates: tuple[Box, ...], minimum=.45) -> int | None:
    scores = sorted(((_head_box_iou(box, other), i) for i, other in enumerate(candidates)), reverse=True)
    if not scores or scores[0][0] < minimum:
        return None
    if len(scores) > 1 and scores[0][0] - scores[1][0] < .18:
        return None
    return scores[0][1]


def _shift(box, dx, dy):
    x1, y1, x2, y2 = box
    return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)


@dataclass(frozen=True)
class _Track:
    number: int
    box: Box
    vx: float = 0.
    vy: float = 0.


class FaceTracks:
    """短期空间关联。遮挡、相交、长间隔后必须重新确认姓名。"""

    def __init__(self):
        self._sequence = 0
        self._last = ()
        self._time = None
        self._gray = None
        self._hint = None

    def _camera_shift(self, frame):
        import cv2
        previous = self._gray
        self._gray = cv2.cvtColor(cv2.resize(frame, (160, 120)), cv2.COLOR_BGR2GRAY)
        if previous is None or not self._last:
            return 0., 0.
        # 只使用背景纹理估计腕部相机平移，排除上帧脸部区域。
        mask = np.full_like(previous, 255)
        for track in self._last:
            a, b, c, d = track.box
            mask[int(b*120):int(d*120)+1, int(a*160):int(c*160)+1] = 0
        pts = cv2.goodFeaturesToTrack(previous, 45, .025, 7, mask=mask)
        if pts is None or len(pts) < 8:
            return 0., 0.
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(previous, self._gray, pts, None,
                                                 winSize=(13, 13), maxLevel=2)
        if moved is None or ok is None or int(ok.sum()) < 8:
            return 0., 0.
        offsets = (moved-pts).reshape(-1, 2)[ok.ravel() == 1]
        translation = np.median(offsets, axis=0)
        inliers = np.linalg.norm(offsets-translation, axis=1) < 2.
        if inliers.mean() < .65 or np.linalg.norm(translation) > 22:
            return 0., 0.
        return float(translation[0]/160), float(translation[1]/120)

    def update(self, frame, boxes: tuple[Box, ...], now: float):
        gap = now - self._time if self._time is not None else 1.
        if not 0 < gap <= .35:
            self._last = ()
            self._gray = None
        self._time = now
        dx, dy = self._camera_shift(frame)
        projected = tuple(_shift(t.box, dx+t.vx*gap, dy+t.vy*gap) for t in self._last)
        current = []
        for i, box in enumerate(boxes):
            j = unique_index(box, projected)
            if (j is None or unique_index(projected[j], boxes) != i
                    or any(_head_box_iou(box, b) > .15 for k,b in enumerate(boxes) if i != k)):
                self._sequence += 1
                track = _Track(self._sequence, box)
            else:
                last = self._last[j]
                def speed(axis, shift, old):
                    delta = (box[axis]+box[axis+2]-last.box[axis]-last.box[axis+2]) / 2
                    return max(-.65, min(.65, .6*old + .4*(delta-shift)/gap))
                track = _Track(last.number, box, speed(0, dx, last.vx), speed(1, dy, last.vy))
            current.append(track)
        self._last = tuple(current)
        return tuple(t.number for t in current)

    def hint(self, detection, now):
        # 短时速度预测只决定原有搜索的起始方向。多目标和歧义使记忆失效。
        if detection.scene_count > 1 or detection.head_source == "ambiguous":
            self._hint = None
        elif detection.head_verified and detection.head_source == "face" and detection.head_center:
            speed = self._last[0].vx if len(self._last) == 1 else 0.
            self._hint = now, detection.head_center[0], speed
        if detection.search_hint_x is not None:
            return detection.search_hint_x
        if not detection.has_face and self._hint:
            at, x, velocity = self._hint
            if 0 < now-at <= .8 and math.isfinite(x):
                return max(0., min(1., x+velocity*min(.3, now-at)))
        return None
