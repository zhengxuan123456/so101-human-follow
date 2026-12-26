"""Offline gallery, ambiguity and restart checks. No real faces or camera."""
from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from so101_human_follow.perception import identity as ident


BOX = (.12, .14, .29, .33)
FAR = (.63, .17, .77, .36)
A, B, UNKNOWN = np.eye(128, dtype=np.float32)[:3]
FRAME = np.zeros((240, 320, 3), np.uint8)
MODELS = Path(__file__).resolve().parents[1] / "models"


class IdentityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "private" / "people.sqlite3"
        encoder = patch.object(ident, "_Encoder")
        self.extract = encoder.start().return_value.extract
        self.addCleanup(encoder.stop)
        self.extract.return_value = [(BOX, A)]
        self.service = ident.IdentityService(MODELS, self.db)

    def add(self, name="甲", feature=A):
        self.extract.return_value = [(BOX, feature)]
        return self.service.enroll(name, FRAME)["people"][-1]

    def match(self, start=0.):
        return [self.service.observe(FRAME, start + t) for t in (0., .2, .4)]

    def test_never_writes_or_extracts_without_explicit_enrollment(self):
        self.assertEqual(self.service.status(), {"available": True, "reason": "", "people": []})
        self.assertEqual(self.match(), [(), (), ()])
        with self.assertRaises(ValueError):
            self.service.delete("missing")
        self.assertFalse(self.db.exists())
        self.extract.assert_not_called()

    def test_status_restart_delete_and_prefer(self):
        first = self.add()
        self.assertEqual(set(first), {"id", "name", "samples", "preferred"})
        self.assertEqual(self.add("  甲  ")["samples"], 2)
        second = self.add("乙", B)
        self.service.prefer(first["id"])
        status = self.service.prefer(second["id"])
        self.assertEqual([p["preferred"] for p in status["people"]], [False, True])
        self.service = ident.IdentityService(MODELS, self.db)
        self.assertEqual(self.service.status(), status)
        self.assertTrue(self.match()[-1][0].preferred)
        self.assertFalse(self.service.prefer(None)["people"][1]["preferred"])
        with self.assertRaises(ValueError):
            self.service.prefer("missing")
        self.service.delete(second["id"])
        with sqlite3.connect(self.db) as db:
            rows = db.execute("SELECT person_id, length(vector) FROM samples").fetchall()
        db.close()
        self.assertEqual(rows, [(first["id"], 512)] * 2)
        self.assertIsNone(self.match()[-1][0].name)
        self.assertFalse(self.service.delete(first["id"])["people"])

    def test_name_and_enrollment_quality(self):
        for name in ("", " ", "<script>", "a" * 33, None):
            with self.assertRaises(ValueError):
                self.service.enroll(name, FRAME)
        for faces in ([], [(BOX, A), (FAR, B)], [(BOX, None)]):
            self.extract.return_value = faces
            with self.assertRaises(ValueError):
                self.service.enroll("甲", FRAME)
        self.assertFalse(self.db.exists())

    def test_reject_wrong_person_and_alias(self):
        self.add()
        with self.assertRaises(ValueError):
            self.add("甲", B)
        with self.assertRaises(ValueError):
            self.add("乙", A)
        self.assertEqual(len(self.service.status()["people"]), 1)

    def test_reject_mismatched_verified_observation(self):
        for wrong in (FAR, (0., 0., 1., 1.), (.1, .2, float("nan"), .3)):
            with self.assertRaises(ValueError):
                self.service.enroll("甲", FRAME, expected_box=wrong)
        self.assertFalse(self.db.exists())

    def test_recheck_camera_after_inference_before_inserting_name_or_sample(self):
        def invalidated():
            self.extract.assert_called_with(FRAME, enroll=True)
            raise RuntimeError("camera disconnected")

        for count in (0, 1):
            self.extract.reset_mock()
            with self.assertRaisesRegex(RuntimeError, "camera disconnected"):
                self.service.enroll("甲", FRAME, expected_box=BOX, validate=invalidated)
            status = self.service.status()
            self.assertTrue(status["available"])
            self.assertEqual(sum(p["samples"] for p in status["people"]), count)
            self.assertEqual(self.service.enroll("甲", FRAME, expected_box=BOX)["people"][0]["samples"], count + 1)

    def test_distinct_hits_confirm_and_unknown_face_is_unknown(self):
        user = self.add()
        self.extract.return_value = [(BOX, A), (FAR, UNKNOWN)]
        a, b, c = self.match()
        self.assertIsNone(a[0].name)
        self.assertIsNone(b[0].name)
        self.assertEqual(c[0], ident.FaceMatch(BOX, "甲", user["id"], False))
        self.assertEqual(c[1], ident.FaceMatch(FAR))
        self.extract.return_value = [(BOX, UNKNOWN)]
        self.assertEqual(self.service.observe(FRAME, .6)[0], ident.FaceMatch(BOX))

    def test_two_known_faces_switch_order_without_switching_names(self):
        self.add()
        self.add("乙", B)
        self.extract.return_value = [(BOX, A), (FAR, B)]
        self.match()
        self.extract.return_value = [(FAR, B), (BOX, A)]
        self.assertEqual([m.name for m in self.service.observe(FRAME, .6)], ["乙", "甲"])

    def test_duplicate_identity_in_one_frame_cannot_confirm(self):
        self.add()
        self.extract.return_value = [(BOX, A), (FAR, A)]
        self.assertEqual(self.match()[-1], (ident.FaceMatch(BOX), ident.FaceMatch(FAR)))

    def test_similar_gallery_names_require_margin(self):
        self.add()
        self.add("乙", B)
        self.extract.return_value = [(BOX, ident._normalize(A + .98 * B))]
        self.assertIsNone(self.match()[-1][0].person_id)

    def test_fresh_observations_only(self):
        self.add()
        self.service.observe(FRAME, 10.)
        for t in (10., 10., 9., float("nan")):
            self.assertEqual(self.service.observe(FRAME, t), ())
        self.assertIsNone(self.service.observe(FRAME, 10.1)[0].name)
        self.assertEqual(self.service.observe(FRAME, 10.2)[0].name, "甲")
        self.assertIsNone(self.service.observe(FRAME, 13.)[0].name)
        self.match(13.2)
        self.extract.return_value = [(FAR, A)]
        self.assertIsNone(self.service.observe(FRAME, 14.)[0].name)
        self.match(14.2)
        self.service.reset()
        self.assertIsNone(self.service.observe(FRAME, 0.)[0].name)

    def test_missing_models_allow_deletion(self):
        user = self.add()
        with patch.object(ident, "_Encoder", side_effect=FileNotFoundError):
            service = ident.IdentityService(MODELS, self.db)
        self.assertFalse(service.status()["available"])
        self.assertEqual(service.observe(FRAME, .1), ())
        with self.assertRaises(ValueError):
            service.enroll("乙", FRAME)
        self.assertFalse(service.delete(user["id"])["people"])

    def test_database_failure_is_not_treated_as_empty(self):
        self.db.parent.mkdir()
        self.db.write_bytes(b"invalid")
        self.assertFalse(self.service.status()["available"])
        with self.assertRaises(ValueError):
            self.add()
        self.assertEqual(self.db.read_bytes(), b"invalid")


@unittest.skipUnless((MODELS / ident._MODEL).is_file() and
                     (MODELS / "face_detection_yunet_2026may.onnx").is_file(), "optional face models")
class ModelSmokeTests(unittest.TestCase):
    def test_artificial_frame_runs_yunet_and_sface(self):
        # Synthetic noise and five artificial landmarks test network compatibility.
        # This does not measure real-world identity accuracy.
        encoder = ident._Encoder(MODELS)
        self.assertEqual(encoder.extract(FRAME), [])
        row = np.array([20, 20, 140, 160, 58, 75, 123, 75, 90, 110,
                        69, 140, 110, 140, .98], dtype=np.float32)
        self.assertIsNone(encoder._feature(FRAME, row, True))
        image = np.random.default_rng(42).integers(0, 256, FRAME.shape, dtype=np.uint8)
        vector = encoder._feature(image, row, True)
        self.assertEqual(vector.shape, (128,))
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1., places=5)
        self.assertIsNone(encoder._feature(image, row * .5, True))
        # Simulate the detector's box only. Real SFace computes every embedding,
        # and the real matching pipeline must re-identify through the database.
        encoder.detector = Mock()
        encoder.detector.detect.return_value = (1, np.asarray([row]))
        with tempfile.TemporaryDirectory() as tmp, patch.object(ident, "_Encoder", return_value=encoder):
            service = ident.IdentityService(MODELS, Path(tmp) / "gallery.sqlite3")
            service.enroll("示例", image)
            for t in (.1, .3, .5):
                match = service.observe(image, t)[0]
            self.assertEqual(match.name, "示例")


if __name__ == "__main__":
    unittest.main()
