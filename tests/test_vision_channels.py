"""Regression tests for the real MediaPipe adapter with independently failing native tasks."""
import unittest
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import test_head_detection as fixtures
import test_autonomous_companion as companion

from so101_human_follow.pose_math import Landmark
from so101_human_follow.pose_detector import PoseDetection
from so101_human_follow.perception.faces import face_candidates, select_target
from so101_human_follow.perception.tracking import FaceTracks
from so101_human_follow.perception.observation import FrameObservation, RobotSample, pair_feedback
from so101_human_follow.perception.runtime import AuxiliaryVision, LocalNames, NamedFace
from so101_human_follow.web_engine import ControlError

BOX = (.33, .2, .64, .64)
FRAME = np.zeros((480, 640, 3), np.uint8)


class IndependentInputs(unittest.TestCase):
    def setUp(self):
        self.f = fixtures.HeadDetectorIntegrationTest()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.f.pose_path.with_name("face_detection_yunet_2026may.onnx").touch()

    def detector(self):
        with patch("so101_human_follow.pose_detector._YuNetFaceVerifier",
                   return_value=NS(verify=Mock(return_value=True), close=Mock())):
            return self.f.make_detector()

    def confirmed(self, d):
        with patch("so101_human_follow.pose_detector.time.monotonic", side_effect=[1., 1.07, 1.14]):
            for _ in range(3):
                value = d.detect(FRAME)
        return value

    def test_face_and_pose_counts_do_not_contradict_each_other(self):
        pose = self.confirmed(self.detector())
        self.assertTrue(pose.head_verified)
        self.assertEqual(pose.scene_count, 1)
        self.assertEqual(pose.people_count, 0)
        self.assertNotIn("no person", pose.reason)
        self.assertFalse(pose.valid_features)

    def test_missing_hand_and_pose_files_allow_independent_face_preview(self):
        self.f.settings = replace(self.f.settings, model_path=self.f.directory/"missing_pose",
                                  hand_model_path=self.f.directory/"missing_hand")
        result = self.confirmed(self.detector())
        self.assertTrue(result.head_verified)
        self.assertEqual(set(result.failed_channels), {"pose", "hand"})

    def test_native_task_exceptions_never_terminate_face_stream_and_recover(self):
        d = self.detector()
        self.f.hand.detect_for_video.side_effect = RuntimeError()
        self.f.pose.detect_for_video.side_effect = RuntimeError()
        failed = self.confirmed(d)
        self.assertEqual(set(failed.failed_channels), {"pose", "hand"})
        self.assertTrue(failed.head_verified)
        self.f.hand.detect_for_video.side_effect = None
        self.f.pose.detect_for_video.side_effect = None
        self.assertFalse(d.detect(FRAME).failed_channels)

    def test_partial_wrist_or_knee_not_an_arm_command(self):
        points = [Landmark(.3, .4, visibility=.02)] * 33
        points[16] = points[25] = Landmark(.1, .3)
        self.f.pose.detect_for_video.return_value = NS(pose_landmarks=[points])
        result = self.confirmed(self.detector())
        self.assertTrue(result.head_verified)
        self.assertEqual(result.visible_joints, (16, 25))
        self.assertIsNone(result.features)

    def test_body_only_provides_search_hint_not_verified_head(self):
        points = [Landmark(.3, .4, visibility=.02)] * 33
        points[11], points[12] = Landmark(.1, .3), Landmark(.3, .3)
        self.f.pose.detect_for_video.return_value = NS(pose_landmarks=[points])
        self.f.face.detect_for_video.return_value = NS(detections=[])
        result = self.detector().detect(FRAME)
        self.assertAlmostEqual(result.search_hint_x, .2)
        self.assertFalse(result.head_verified)
        self.assertIsNone(result.head_center)

    def test_hand_features_survive_failure_of_pose_detector(self):
        d = self.detector()
        self.f.pose.detect_for_video.side_effect = ValueError()
        self.f.face.detect_for_video.return_value = NS(detections=[])
        hand = [Landmark(.15+.02*i, .6-.01*i) for i in range(21)]
        self.f.hand.detect_for_video.return_value = NS(hand_landmarks=[hand], handedness=[])
        result = d.detect(FRAME)
        self.assertIn("hand_open", result.valid_features)
        self.assertIn("hand_roll", result.valid_features)
        self.assertFalse(result.head_verified)
        self.assertEqual(result.failed_channels, ("pose",))

    def test_preferred_name_does_not_override_ambiguous_scene(self):
        boxes = face_candidates(NS(detections=[fixtures.face(100), fixtures.face(390)]), FRAME.shape)
        self.assertEqual(select_target(boxes, (), boxes[1].box).source, "ambiguous")


class VisionBridge(unittest.TestCase):
    def setUp(self):
        self.case = companion.AutonomousCompanionTest()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        self.e = self.case.engine
        self.f = self.case.f
        self.operator = self.f.client_id
        self.e._people = Mock(generation=1, enabled=True)
        self.e._people.status.return_value = dict(available=True, reason="", people=[])
        self.e._people.change.side_effect = lambda *args, validate: validate()
        d = replace(self.e._detection, face_boxes=(BOX,))
        self.e._vision_frame = FrameObservation(0, 1, self.f.clock, self.f.clock, d, FRAME)
        self.e._local_names = LocalNames(1, self.f.clock, (NamedFace(1, "本地样本", True, BOX),))

    def test_owner_only_and_no_identity_in_ordinary_status_or_cloud_context(self):
        with self.assertRaises(ControlError):
            self.e.vision_status("other")
        self.assertEqual(self.e.vision_status(self.operator)["name"], "本地样本")
        for status in (self.e.agentic_observation(True), self.e.status(self.operator)):
            self.assertNotIn("本地样本", repr(status))
        self.e._people.generation = 2
        self.assertIsNone(self.e.vision_status(self.operator)["name"])

    def test_no_enrollment_when_camera_stale_or_moving(self):
        self.e.enroll_face(self.operator, "测试", self.e.vision_status(self.operator)["capture_token"])
        self.e._people.change.assert_called_once()
        self.f.clock += .26
        self.assertIsNone(self.e.vision_status(self.operator)["name"])
        with self.assertRaises(ControlError):
            self.e.enroll_face(self.operator, "测试", self.e.vision_status(self.operator)["capture_token"])
        self.e._armed = True
        with self.assertRaises(ControlError):
            self.e.prefer_face(self.operator, "x")
        self.assertFalse(self.f.writes)

    def test_consent_is_bound_to_continuous_visible_track(self):
        token = self.e.vision_status(self.operator)["capture_token"]
        self.assertTrue(token)
        self.e._update_tracking(PoseDetection(None, (), 0, "no person"), self.f.clock,
                                captured_at=self.f.clock)
        with self.assertRaises(ControlError):
            self.e.enroll_face(self.operator, "测试", token)
        self.e._people.change.assert_not_called()

    def test_exception_in_close_hand_detector_does_not_clear_distance_stop(self):
        from so101_human_follow.agent_actions import VisualProximity
        d = self.e._vision_frame.detection
        self.e._visual_proximity = VisualProximity("TOO_CLOSE", "test")
        self.e._update_tracking(replace(d, failed_channels=("hand",)), self.f.clock)
        self.assertEqual(self.e._visual_proximity.state, "TOO_CLOSE")
        self.e._update_tracking(d, self.f.clock)
        self.assertEqual(self.e._visual_proximity.state, "SAFE")

    def test_reject_multiple_or_pose_only_enrollment(self):
        frame = self.e._vision_frame
        for change in (dict(face_boxes=(BOX, BOX)), dict(head_source="pose"), dict(head_verified=False)):
            self.e._vision_frame = replace(frame, detection=replace(frame.detection, **change))
            with self.assertRaises(ControlError):
                self.e.enroll_face(self.operator, "测试", self.e.vision_status(self.operator)["capture_token"])
        self.e._people.change.assert_not_called()

    def test_observation_requires_explicit_image_and_timestamp_alignment(self):
        frame = self.e._vision_frame
        old = RobotSample(self.f.clock-.3, (("elbow", 10.),))
        live = RobotSample(self.f.clock-.02, (("elbow", 8.),))
        self.assertIsNone(pair_feedback(frame, [old]))
        self.e._vision_feedback.extend((old, live))
        obs, sample = self.e.local_observation(self.operator)
        self.assertIsNone(obs.image_bgr)
        self.assertEqual(sample, live)
        raw = self.e.local_observation(self.operator, with_image=True)[0]
        self.assertFalse(np.shares_memory(raw.image_bgr, FRAME))
        self.e._camera_session += 1
        self.assertIsNone(self.e.local_observation(self.operator))

    def test_body_hint_chooses_only_first_authorized_search_direction(self):
        self.case.enable()
        update = self.f.frame
        def inject(**kwargs):
            update(**kwargs)
            self.e._detection = replace(self.e._detection, search_hint_x=.2)
        self.f.frame = inject
        self.case.run_until_writes(face=False)
        self.assertLess(self.f.positions[companion.YAW], 0.)
        self.assertNotIn(companion.PITCH, self.f.writes[-1])

    def test_no_search_grant_or_unknown_distance_remain_respected(self):
        self.case.enable(search=False)
        for _ in range(20):
            self.case.tick(face=False, proximity="UNKNOWN")
        self.assertFalse(self.f.writes)


class VisualTracks(unittest.TestCase):
    def test_track_forgets_name_on_gap_and_crossing(self):
        t = FaceTracks()
        a, b = (.05, .2, .25, .5), (.7, .2, .9, .5)
        ids = t.update(FRAME, (a,b), 1.)
        self.assertEqual(t.update(FRAME, (b,a), 1.1), ids[::-1])
        self.assertFalse(set(ids) & set(t.update(FRAME, (a,a), 1.2)))
        self.assertFalse(set(ids) & set(t.update(FRAME, (a,b), 2.0)))

    def test_body_hints_expire_and_do_not_create_real_targets(self):
        aux = AuxiliaryVision(Mock(enabled=False, generation=0), 1)
        aux._submit = Mock()
        aux._bodies = (1., (BOX,))
        empty = PoseDetection(None, (), 0, "no person")
        result, _ = aux.enrich(FRAME, empty, 1.1)
        self.assertEqual(result.scene_count, 1)
        self.assertIsNone(result.head_center)
        self.assertFalse(result.head_verified)
        self.assertFalse(result.valid_features)
        self.assertEqual(aux.enrich(FRAME, empty, 1.4)[0].scene_count, 0)

    def test_replaced_face_never_reuses_pending_name(self):
        aux = AuxiliaryVision(Mock(enabled=True, generation=1), 1)
        aux._submit = Mock()
        base = PoseDetection(None, (), 0, "face", face_boxes=(BOX,))
        aux.enrich(FRAME, base, 1.)
        aux._names = LocalNames(1, 1., (NamedFace(1, "本地样本", False, BOX),))
        self.assertTrue(aux.enrich(FRAME, base, 1.05)[1].faces)
        self.assertFalse(aux.enrich(FRAME, replace(base, face_boxes=()), 1.12)[1].faces)
        self.assertFalse(aux.enrich(FRAME, base, 1.18)[1].faces)
