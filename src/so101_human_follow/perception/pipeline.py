"""同一条本机视觉管线可消费摄像头、离线视频或模拟器提供的 BGR 帧。"""
from __future__ import annotations

import numpy as np

from .observation import Detector, PoseDetection
from .runtime import AuxiliaryVision, LocalNames, LocalPeople


class VisionPipeline:
    """每个视频会话一个实例，关闭后丢弃关联信息。这里不持有机械臂或网页对象。"""

    def __init__(self, detector: Detector, people: LocalPeople, session: int, *, body_factory=None):
        self.detector = detector
        self.people = people
        self._auxiliary = AuxiliaryVision(people, session, body_factory=body_factory)
        self._names = LocalNames()

    def process(self, frame: np.ndarray, captured_at: float) -> tuple[np.ndarray, PoseDetection, LocalNames]:
        # 上一帧的优先关注只用于检查是否存在冲突，不能解除多目标歧义。
        if hasattr(self.detector, "preferred_box"):
            names = self._names.current(captured_at, self.people.generation)
            preferred = [f.box for f in names if f.preferred]
            self.detector.preferred_box = preferred[0] if len(preferred) == 1 else None
        detection = self.detector.detect(frame)
        # 相机可在下一次读取时复用缓冲区。留一份只读原图给异步检测和本机观测。
        snapshot = frame.copy()
        snapshot.setflags(write=False)
        detection, self._names = self._auxiliary.enrich(snapshot, detection, captured_at)
        return snapshot, detection, self._names

    def close(self) -> None:
        try:
            self._auxiliary.close()
        finally:
            self.detector.close()
