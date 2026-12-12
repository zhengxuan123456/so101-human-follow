"""Continuous body scheduling with field-like perception changes, never hardware."""
import math
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

import test_gaze_integration as fixture
from so101_human_follow.gaze_controller import GazeCalibration, ImageGazeController
from so101_human_follow.pose_detector import PoseDetection
from so101_human_follow.pose_math import Landmark, PoseFeatures


YAW, PITCH = fixture.YAW, fixture.PITCH
SHOULDER, ELBOW = "shoulder_lift.pos", "elbow_flex.pos"
ROLL, GRIPPER = "wrist_roll.pos", "gripper.pos"


class CompanionBaselineEngineTest(unittest.TestCase):
    def setUp(self):
        self.f = fixture.GazeIntegrationTest()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.engine = self.f.engine
        self.f.positions.update({YAW: -62.047729, SHOULDER: -51.209341, ELBOW: 5.096978,
                                 PITCH: -98.128456, ROLL: 32.897903, GRIPPER: 79.668874})
        reference = {**self.f.positions, SHOULDER: -37.030859, ELBOW: -0.766802, ROLL: 32.829200}
        pitch = self.f.positions[PITCH] + 1.05 * self.f.positions[SHOULDER] + 1.02 * self.f.positions[ELBOW]
        # Start visibly off-centre. Images continue responding to every joint
        # command, including any imperfect shoulder/elbow compensation.
        self.anchor = np.array([0.67, 0.50]) - self.f.matrix @ [self.f.positions[YAW], pitch]
        calibration = GazeCalibration(self.f.matrix[:, :1], reference,
                                      self.engine._gaze_metadata_locked(), mode="horizontal")
        self.reference = dict(calibration.reference_positions)
        self.engine._gaze_calibration = calibration
        self.engine._gaze_controller = ImageGazeController(calibration)
        self.engine._gaze_state = "ready"
        self.engine._range_current = dict(self.f.positions)
        self.samples = []
        self.entries = []
        self.last_control = 0.0
        self.frame()

    def frame(self, *, distance="SLOW", attention="confirming", hands=False, people=1):
        positions = self.f.positions
        pitch = positions[PITCH] + 1.05 * positions[SHOULDER] + 1.02 * positions[ELBOW]
        x, y = map(float, self.anchor + self.f.matrix @ [positions[YAW], pitch])
        aspect = self.engine.config.camera.width / self.engine.config.camera.height
        size = {"SAFE": 0.32, "SLOW": 0.45, "TOO_CLOSE": 0.63}.get(distance)
        box = None if size is None else (x - size / aspect / 2, y - 0.14,
                                        x + size / aspect / 2, y + 0.14)
        channels = frozenset({"hand_open", "hand_roll"}) if hands else frozenset()
        phase = self.f.clock * 3.0
        features = PoseFeatures(0, 0, 0, 0.5, hand_open=0.5 + 0.45 * math.sin(phase),
                                hand_roll=0.35 * math.sin(phase * 0.9)) if hands else None
        points = []
        if hands:
            cx = 0.40 + 0.04 * math.sin(phase)
            points = [Landmark(cx, 0.65)] * 21
            points[5], points[17] = Landmark(cx - 0.03, 0.65), Landmark(cx + 0.03, 0.65)
        detection = PoseDetection(
            features, (), people, "multiple people" if people > 1 else "face replay",
            hand_landmarks=tuple(points), hand_label="Right" if hands else None,
            valid_features=channels, head_center=(x, y) if box is not None else None,
            head_box=box, head_confidence=0.90 if box is not None else 0,
            head_source="ambiguous" if people > 1 else "face" if box is not None else None,
            head_track_id=self.f.target_id if box is not None else None,
            head_verified=attention == "verified", head_state=attention,
        )
        self.engine._update_tracking(detection, self.f.clock, captured_at=self.f.clock - 0.01)
        self.assertEqual(self.engine._visual_proximity.state,
                         "UNKNOWN" if people > 1 or size is None else distance)

    def enable(self, *, allow_search=False):
        self.engine.set_companion(client_id=self.f.client_id, enabled=True, autonomous=True,
                                  allow_unoccupied_idle=allow_search, expected_epoch=self.engine._epoch)

    def tick(self, *, fresh=True, **perception):
        self.f.clock += 0.1
        self.engine.heartbeat(self.f.client_id)
        if fresh:
            self.frame(**perception)
        self.engine._hold_agent_if_pending()
        self.engine._poll_companion(self.f.clock)
        self.last_control = self.engine._send_agent_if_due(self.f.clock, self.last_control)
        self.samples.append(dict(self.f.positions))
        entry = self.engine._companion_body_reference
        if entry is not None:
            self.entries.append(dict(entry))

    @staticmethod
    def excursion(samples, joint):
        values = [pose[joint] for pose in samples]
        return max(values) - min(values)

    def assert_envelope(self):
        self.assertTrue(self.entries)
        entry = self.entries[0]
        self.assertTrue(all(item == entry for item in self.entries), "baseline must not rebase")
        self.assertEqual(self.engine._gaze_calibration.reference_positions, self.reference)
        for pose in self.samples:
            for joint, cap in ((SHOULDER, 25), (ELBOW, 30), (PITCH, 6), (ROLL, 6)):
                self.assertLessEqual(abs(pose[joint] - self.reference[joint]), cap + 1e-8)
            pitch = (pose[PITCH] - entry[PITCH] + 1.05 * (pose[SHOULDER] - entry[SHOULDER])
                     + 1.02 * (pose[ELBOW] - entry[ELBOW]))
            self.assertLessEqual(abs(pitch), 6.0 + 1e-8)

    def test_slow_unverified_start_captures_once_and_moves_body_without_agent_plan(self):
        self.enable()
        with patch.object(self.engine, "_start_agent_plan", wraps=self.engine._start_agent_plan) as start:
            for _ in range(100):
                self.tick(distance="SLOW", attention="unverified")
            self.assertEqual(start.call_count, 0, "baseline cannot occupy the semantic Agent writer")
        self.assertIsNotNone(self.engine._companion_body_reference)
        self.assertGreater(self.excursion(self.samples, SHOULDER), 0.8)
        self.assertGreater(self.excursion(self.samples, ELBOW), 0.8)
        self.assertIsNone(self.engine._agent_plan)
        self.assert_envelope()

    def test_safe_slow_and_attention_rechecks_do_not_starve_baseline(self):
        self.enable()
        with patch.object(self.engine, "_start_agent_plan", wraps=self.engine._start_agent_plan) as start:
            for index in range(220):
                # No continuous second satisfies the old SAFE+verified gate.
                self.tick(distance="SAFE" if index % 5 == 0 else "SLOW",
                          attention=("verified" if index % 7 == 0 else
                                     "confirming" if index % 2 else "unverified"))
            self.assertEqual(start.call_count, 0)
        self.assertGreater(self.excursion(self.samples, SHOULDER), 1.0)
        self.assertGreater(self.excursion(self.samples, ELBOW), 1.0)
        self.assertIsNotNone(self.engine._companion_client)
        self.assert_envelope()

    def test_continuously_changing_hand_controls_its_axes_without_stopping_body(self):
        self.frame(distance="SAFE", attention="verified", hands=True)
        self.enable()
        for index in range(160):
            self.tick(distance="SAFE" if index % 2 else "SLOW", attention="verified", hands=True)
        self.assertGreater(self.excursion(self.samples, SHOULDER), 1.0)
        self.assertGreater(self.excursion(self.samples, ELBOW), 1.0)
        self.assertGreater(self.excursion(self.samples, ROLL), 1.0)
        self.assertGreater(self.excursion(self.samples, GRIPPER), 1.0)
        self.assertTrue(any({SHOULDER, ELBOW, ROLL, GRIPPER} <= set(write) for write in self.f.writes))
        self.assertIsNone(self.engine._agent_plan)
        self.assert_envelope()

    def test_pending_voice_and_voice_plan_preempt_body_then_resume_same_entry(self):
        self.enable()
        for _ in range(40):
            self.tick(distance="SLOW", attention="confirming")
        self.assertIsNotNone(self.engine._companion_body_reference)
        entry = dict(self.engine._companion_body_reference)
        self.engine._user_interaction_pending = lambda: True
        count = len(self.f.writes)
        for _ in range(10):
            self.tick(distance="SLOW", attention="unverified")
        self.assertEqual(len(self.f.writes), count)
        self.engine._start_agent_plan([{"name": "open_gripper", "arguments": {}}],
                                      client_id=self.f.client_id, submitted_epoch=self.engine._epoch)
        self.engine._user_interaction_pending = lambda: False
        first = len(self.f.writes)
        voice_body = {joint: self.f.positions[joint] for joint in (SHOULDER, ELBOW)}
        voice_joints = {joint for frame in self.engine._agent_plan.keyframes for joint in frame.active_joints}
        voice_phase = self.engine._companion_motion._expression_phase
        for _ in range(120):
            self.tick(distance="SLOW", attention="confirming")
            # Voice gestures may intentionally include elbow/pitch companions.
            # Baseline phase pauses and leaves unrequested body axes unchanged.
            for joint, value in voice_body.items():
                if joint not in voice_joints:
                    self.assertAlmostEqual(self.f.positions[joint], value)
            self.assertEqual(self.engine._companion_motion._expression_phase, voice_phase)
            if self.engine._agent_plan is None:
                break
        self.assertIsNone(self.engine._agent_plan)
        self.assertTrue(self.f.writes[first:])
        resumed = len(self.samples)
        for _ in range(80):
            self.tick(distance="SLOW", attention="unverified")
        self.assertGreater(self.excursion(self.samples[resumed:], SHOULDER), 0.4)
        self.assertEqual(self.engine._companion_body_reference, entry)
        self.assert_envelope()

    def test_close_unknown_ambiguous_stale_and_stop_have_no_new_motion_writes(self):
        self.enable()
        for _ in range(30):
            self.tick()
        self.assertIsNotNone(self.engine._companion_body_reference)
        entry = dict(self.engine._companion_body_reference)
        for perception in ({"distance": "TOO_CLOSE"}, {"distance": "UNKNOWN"}, {"people": 2}):
            count = len(self.f.writes)
            for _ in range(6):
                self.tick(**perception)
            self.assertEqual(len(self.f.writes), count, perception)
            for _ in range(12):
                self.tick(distance="SLOW", attention="unverified")
            self.assertEqual(self.engine._companion_body_reference, entry)
        self.f.clock += 0.4
        count = len(self.f.writes)
        for _ in range(6):
            self.tick(fresh=False)
        self.assertEqual(len(self.f.writes), count)
        self.engine.disarm("operator STOP")
        count = len(self.f.writes)
        for _ in range(30):
            self.tick(distance="SAFE", attention="verified", hands=True)
        self.assertEqual(len(self.f.writes), count)
        self.assertIsNone(self.engine._companion_body_reference)
        self.assertIsNone(self.engine._companion_client)
        self.assertIsNone(self.engine._agent_plan)

    def test_too_close_arriving_during_encoder_read_blocks_the_packet(self):
        self.enable()
        for _ in range(30):
            self.tick(distance="SLOW", attention="unverified")
        self.assertIsNotNone(self.engine._companion_body_reference)
        self.assertGreater(self.excursion(self.samples, SHOULDER), 0.2)
        read = self.engine._robot.read_calibration_observation
        count = len(self.f.writes)

        def close_during_read():
            observation = read()
            self.frame(distance="TOO_CLOSE", attention="unverified")
            return observation

        with patch.object(self.engine._robot, "read_calibration_observation", side_effect=close_during_read):
            self.tick(distance="SLOW", attention="unverified")
        self.assertEqual(len(self.f.writes), count)

    def test_safety_wait_diagnostics_include_the_actual_block_cause_and_scale(self):
        self.enable()
        for _ in range(30):
            self.tick(distance="SLOW", attention="unverified")
        self.assertIsNotNone(self.engine._companion_body_reference)
        with self.assertLogs("so101_human_follow.control", level="INFO") as logs:
            for _ in range(15):
                self.tick(distance="TOO_CLOSE", attention="unverified")
        output = "\n".join(logs.output)
        self.assertIn("companion activity |", output)
        self.assertIn("body_cause=proximity_too_close", output)
        self.assertIn("proximity=TOO_CLOSE", output)
        self.assertIn("sizes=", output)
        self.assertIn("frame_age_s=", output)

    def test_search_permission_does_not_allow_motion_with_unknown_visual_scale(self):
        self.frame(distance="UNKNOWN", attention="unavailable")
        self.enable(allow_search=True)
        for _ in range(20):
            self.tick(distance="UNKNOWN", attention="unavailable")
        self.assertFalse(self.f.writes)
        self.assertIsNone(self.engine._companion_body_reference)
        for _ in range(30):
            self.tick(distance="SLOW", attention="unverified")
        self.assertIsNotNone(self.engine._companion_body_reference)
        self.assertTrue(self.f.writes)
        entry = dict(self.engine._companion_body_reference)
        count = len(self.f.writes)
        for _ in range(20):
            self.tick(distance="UNKNOWN", attention="unavailable")
        self.assertEqual(len(self.f.writes), count)
        self.assertEqual(self.engine._companion_body_reference, entry)

    def test_safe_to_slow_in_adapter_read_rejects_the_precomputed_safe_packet(self):
        self.enable()
        for _ in range(30):
            self.tick(distance="SLOW", attention="unverified")
        self.assertIsNotNone(self.engine._companion_body_reference)
        send = self.engine._robot.send_agent_targets
        count = len(self.f.writes)

        def closer_during_adapter_read(*args, **kwargs):
            self.frame(distance="SLOW", attention="unverified")
            return send(*args, **kwargs)

        with patch.object(self.engine._robot, "send_agent_targets", side_effect=closer_during_adapter_read):
            self.tick(distance="SAFE", attention="unverified")
        self.assertEqual(len(self.f.writes), count)
        self.assertEqual(self.engine._companion_write_rejection, "proximity_profile_changed")
        for _ in range(10):
            self.tick(distance="SLOW", attention="unverified")
        self.assertGreater(len(self.f.writes), count, "the next SLOW profile should resume with bounded targets")
        self.assert_envelope()

    def test_small_config_caps_and_asymmetric_motor_feedback_do_not_accumulate_goals(self):
        caps = {joint.removesuffix(".pos"): 6.0 for joint in self.f.positions}
        caps.update(shoulder_lift=0.1, elbow_flex=0.1)
        self.engine.config = replace(self.engine.config, robot=replace(
            self.engine.config.robot, max_relative_target=caps))
        read = self.engine._robot.read_calibration_observation
        packets = []

        def lagging_send(targets, active, fixed, *, before_write, verify_calibrated_raw=False, raw_guard_joints=()):
            self.assertTrue(verify_calibrated_raw)
            observed = dict(read()["positions"])
            if before_write(observed):
                goals = {joint: float(targets[joint]) for joint in active}
                # Record exactly what the engine sent, before any adapter cap.
                packets.append((observed, goals))
                self.f.writes.append(goals)
                for joint, goal in goals.items():
                    if joint == ELBOW:
                        continue  # one body motor never acknowledges movement
                    if joint == SHOULDER:
                        current = self.f.positions[joint]
                        self.f.positions[joint] += max(-0.02, min(0.02, goal - current))
                    else:
                        self.f.positions[joint] = goal
            return dict(self.f.positions), observed

        self.enable()
        with patch.object(self.engine._robot, "send_agent_targets", side_effect=lagging_send):
            for _ in range(180):
                self.tick(distance="SLOW", attention="unverified")
        self.assertGreater(len(packets), 50, "a capped body cannot repeatedly reject the entire packet")
        self.assertIsNotNone(self.engine._companion_body_reference)
        entry = self.engine._companion_body_reference
        for observed, goals in packets:
            for joint in (SHOULDER, ELBOW):
                if joint in goals:
                    self.assertLessEqual(abs(goals[joint] - observed[joint]), 0.1 + 1e-8)
        self.assertLessEqual(self.excursion(self.samples, SHOULDER), 0.2 + 1e-8)
        self.assertEqual(self.f.positions[ELBOW], entry[ELBOW])
        self.assertNotEqual(self.engine._companion_write_rejection, "horizontal_feedback_limit")
        self.assert_envelope()


if __name__ == "__main__":
    unittest.main()
