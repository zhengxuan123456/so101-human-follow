"""独立的人体区域检测。框只提示哪里可能有人，不代表已确认人脸或身份。"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import cv2
import numpy as np


LOGGER = logging.getLogger(__name__)
MODEL_NAME = "rtmdet-nano-person.onnx"
MODEL_SHA256 = "b8585adb6d1352796f6e86337e09c3459b830645a7e7192d9381670bea2facbd"
_SIZE = 320
_BGR_MEAN = np.array([103.53, 116.28, 123.675], dtype=np.float32)
_BGR_STD = np.array([57.375, 57.12, 58.395], dtype=np.float32)
_MIN_SCORE = 0.50
_Box = tuple[float, float, float, float]


def _normalized(boxes, width: int, height: int) -> tuple[_Box, ...]:
    """裁剪画面外和填充区的框，按可见面积从大到小排列。"""
    result = []
    for box in boxes:
        if not np.isfinite(box).all():
            continue
        x1, y1, x2, y2 = map(float, box)
        x1, x2 = max(0.0, x1 / width), min(1.0, x2 / width)
        y1, y2 = max(0.0, y1 / height), min(1.0, y2 / height)
        if x2 - x1 >= 0.025 and y2 - y1 >= 0.05:
            result.append((x1, y1, x2, y2))
    return tuple(sorted(result, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True))


class BodyDetector:
    """每个视觉工作线程创建一个实例。仅使用本机资源，不访问相机和机械臂。"""

    def __init__(self, models_dir: Path):
        self.backend = "unavailable"
        self._net = None
        self._hog = None
        self._warned = False
        model = Path(models_dir) / MODEL_NAME
        try:
            if model.is_file():
                if model.stat().st_size != 4_012_393 or hashlib.sha256(model.read_bytes()).hexdigest() != MODEL_SHA256:
                    raise ValueError("invalid RTMDet-nano digest")
                self._net = cv2.dnn.readNetFromONNX(str(model))
                self.backend = "rtmdet-nano"
                return
        except (AttributeError, OSError, ValueError, cv2.error) as exc:
            LOGGER.warning("vision_body_model_unavailable error=%s", type(exc).__name__)
        # OpenCV 自带的 HOG 更偏向直立、完整的人体，只作模型缺失时的降级方案。
        try:
            hog = cv2.HOGDescriptor()
            hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            self._hog = hog
            self.backend = "hog"
        except (AttributeError, cv2.error) as exc:
            LOGGER.warning("vision_body_hog_unavailable error=%s", type(exc).__name__)

    def detect(self, frame_bgr: np.ndarray) -> tuple[_Box, ...]:
        """返回当前帧中人体的归一化 (left, top, right, bottom)，从不沿用上帧框。"""
        if (not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3
                or frame_bgr.shape[2] != 3 or frame_bgr.dtype != np.uint8 or not frame_bgr.size):
            return ()
        try:
            if self._net is not None:
                return self._detect_rtmdet(frame_bgr)
            if self._hog is not None:
                return self._detect_hog(frame_bgr)
        except (cv2.error, ValueError, TypeError, IndexError) as exc:
            # 个别 OpenCV 版本在 NMS 无候选框时会报 Gather 异常。
            # 只丢弃本帧，保留后端以便下一帧重试，避免反复写日志。
            if not self._warned:
                LOGGER.warning("vision_body_frame_skipped backend=%s error=%s", self.backend, type(exc).__name__)
                self._warned = True
        return ()

    def _detect_rtmdet(self, frame: np.ndarray) -> tuple[_Box, ...]:
        # 与官方 rtmpose-ort/rtmdet-nano/pipeline.json 保持一致，等比缩放，
        # 只在右侧和底部补 114，按 BGR 通道标准化。end2end.onnx 已含 NMS。
        height, width = frame.shape[:2]
        ratio = _SIZE / max(height, width)
        w, h = max(1, round(width * ratio)), max(1, round(height * ratio))
        image = np.full((_SIZE, _SIZE, 3), 114, dtype=np.float32)
        image[:h, :w] = cv2.resize(frame, (w, h))
        image -= _BGR_MEAN
        image /= _BGR_STD
        self._net.setInput(cv2.dnn.blobFromImage(image))
        detections, labels = self._net.forward(("dets", "labels"))
        rows = np.asarray(detections).reshape(-1, 5)
        labels = np.asarray(labels).reshape(-1)
        if len(labels) != len(rows):
            return ()
        keep = (labels == 0) & (rows[:, 4] >= _MIN_SCORE) & (rows[:, 4] <= 1.0)
        return _normalized(rows[keep, :4], w, h)

    def _detect_hog(self, frame: np.ndarray) -> tuple[_Box, ...]:
        height, width = frame.shape[:2]
        scale = min(1.0, 480.0 / max(width, height))
        w, h = round(width * scale), round(height * scale)
        if w < 64 or h < 128:
            return ()
        small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA) if scale < 1.0 else frame
        rects, _ = self._hog.detectMultiScale(
            small, hitThreshold=0.25, winStride=(8, 8), padding=(8, 8), scale=1.08,
        )
        return _normalized(((x, y, x + dx, y + dy) for x, y, dx, dy in rects), w, h)
