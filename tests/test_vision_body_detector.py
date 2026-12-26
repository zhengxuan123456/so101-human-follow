"""人体候选框的离线契约测试。全程不打开摄像头或串口。"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from so101_human_follow.perception.body_detector import BodyDetector, MODEL_NAME


class BodyDetectorTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.detector = BodyDetector(self.folder)

    def test_missing_model_falls_back_to_hog_and_ignores_small_frames(self):
        self.assertEqual(self.detector.backend, "hog")
        self.assertEqual(self.detector.detect(np.zeros((180, 240, 3), np.uint8)), ())
        self.detector._hog = Mock()
        for image in (None, np.zeros((360, 480)), np.zeros((12, 12, 3), np.uint8),
                      np.zeros((0, 32, 3), np.uint8), np.zeros((256, 256, 3), np.float32)):
            self.assertEqual(self.detector.detect(image), ())
        self.detector._hog.detectMultiScale.assert_not_called()

    def test_corrupt_model_never_loaded(self):
        (self.folder / MODEL_NAME).write_bytes(b"invalid")
        with patch.object(cv2.dnn, "readNetFromONNX") as read_net, self.assertLogs(level="WARNING"):
            detector = BodyDetector(self.folder)
        read_net.assert_not_called()
        self.assertEqual(detector.backend, "hog")

    def test_hog_rectangles_scale_to_original_image_and_clip(self):
        self.detector._hog = Mock()
        self.detector._hog.detectMultiScale.return_value = ([(-4, 12, 244, 420)], [0.7])
        boxes = self.detector.detect(np.zeros((1200, 2400, 3), np.uint8))
        self.assertEqual(boxes, ((0.0, 0.05, 0.5, 1.0),))

    def test_rtmdet_screening_and_unnormalizing_letterbox(self):
        net = self.detector._net = Mock()
        frame = np.zeros((240, 480, 3), np.uint8)
        frame[:, :] = (30, 80, 200)
        rows = [
            [0, 0, 200, 80, 0.32], [80, 16, 240, 144, 0.78],
            [0, 0, 120, 140, 0.99], [120, 190, 310, 310, 0.9],
            [np.nan, 10, 150, 135, 0.99], [-10, -10, 320, 310, 0.8],
        ]
        net.forward.return_value = (np.array([rows]), np.array([[0, 0, 1, 0, 0, 0]]))
        boxes = self.detector.detect(frame)
        self.assertEqual(boxes, ((0.0, 0.0, 1.0, 1.0), (0.25, 0.1, 0.75, 0.9)))
        blob = net.setInput.call_args.args[0]
        self.assertEqual(blob.shape, (1, 3, 320, 320))
        self.assertAlmostEqual(float(blob[0, 0, 1, 1]), (30 - 103.53) / 57.375, places=5)
        self.assertAlmostEqual(float(blob[0, 2, 210, 20]), (114 - 123.675) / 58.395, places=5)
        self.assertTrue((frame == (30, 80, 200)).all())

    def test_failure_returns_no_stale_boxes_then_recovers(self):
        net = self.detector._net = Mock()
        frame = np.zeros((480, 240, 3), np.uint8)
        good = (np.array([[[16, 0, 144, 320, 0.85]]]), np.array([[0]]))
        net.forward.side_effect = [good, cv2.error("NMS"), good]
        self.assertEqual(self.detector.detect(frame), ((0.1, 0.0, 0.9, 1.0),))
        with self.assertLogs(level="WARNING"):
            self.assertEqual(self.detector.detect(frame), ())
        self.assertEqual(self.detector.detect(frame), ((0.1, 0.0, 0.9, 1.0),))

    def test_local_rtmdet_smoke(self):
        models = Path(__file__).resolve().parents[1] / "models"
        if not (models / MODEL_NAME).is_file():
            self.skipTest("Optional RTMDet-nano weights not downloaded")
        detector = BodyDetector(models)
        self.assertEqual(detector.backend, "rtmdet-nano")
        self.assertEqual(detector.detect(np.zeros((480, 640, 3), np.uint8)), ())
        self.assertFalse(detector._warned)


if __name__ == "__main__":
    unittest.main()
