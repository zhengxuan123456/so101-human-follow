"""Run the vision module without the web server, a camera or any motor adapters."""
from __future__ import annotations

import threading
import unittest
from types import SimpleNamespace

import numpy as np

from so101_human_follow.perception.observation import PoseDetection
from so101_human_follow.perception.pipeline import VisionPipeline


class OfflineDetector:
    __slots__ = ("closed", "result")

    def __init__(self):
        self.closed = False
        self.result = PoseDetection(None, (), 0, "no person")

    def detect(self, frame):
        return self.result

    def close(self):
        self.closed = True


class VisionPipelineTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((64, 64, 3), dtype=np.uint8)
        self.people = SimpleNamespace(enabled=False, generation=0, models=None)
        self.detector = OfflineDetector()

    def test_any_detector_preserves_capture_and_isolated_image(self):
        self.detector.result = PoseDetection(None, (), 0, "face", face_boxes=((.1,.1,.3,.4),))
        pipe = VisionPipeline(self.detector, self.people, 1)
        try:
            snap, d, names = pipe.process(self.frame, 5.3)
            self.frame.fill(255)
            self.assertFalse(snap.flags.writeable)
            self.assertEqual(snap.max(), 0)
            self.assertEqual(d.captured_at, 5.3)
            self.assertEqual(d.scene_count, 1)
            self.assertFalse(names.faces)
        finally:
            pipe.close()
        self.assertTrue(self.detector.closed)

    def test_slow_background_inference_keeps_latest_frame_only(self):
        started, release, processed = threading.Event(), threading.Event(), threading.Event()
        seen = []
        class Slow:
            backend = "fake"
            def detect(self, frame):
                seen.append(int(frame[0,0,0]))
                if len(seen) == 1:
                    started.set()
                    release.wait(4)
                else:
                    processed.set()
                return ()
        pipe = VisionPipeline(self.detector, self.people, 1, body_factory=lambda _: Slow())
        try:
            pipe.process(self.frame, 1.)
            self.assertTrue(started.wait(2))
            for i in (1, 2, 3):
                self.frame.fill(i)
                pipe.process(self.frame, 1. + .3*i)
            self.assertEqual(seen, [0])
            release.set()
            self.assertTrue(processed.wait(2))
            self.assertEqual(seen, [0, 3])
        finally:
            release.set()
            pipe.close()
