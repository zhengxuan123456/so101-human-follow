"""Opted-in continuous body sessions and unchanged legacy search behavior."""
import unittest
from dataclasses import replace
from unittest.mock import patch

import test_gaze_integration as fixture
from so101_human_follow.agent_actions import VisualProximity
from so101_human_follow.gaze_controller import GazeCalibration, GazeResult, ImageGazeController
from so101_human_follow.web_engine import ControlError

YAW, PITCH = fixture.YAW, fixture.PITCH
SHOULDER, ELBOW = "shoulder_lift.pos", "elbow_flex.pos"
ROLL, GRIPPER = "wrist_roll.pos", "gripper.pos"


class AutonomousCompanionTest(unittest.TestCase):
    def setUp(self):
        self.f = fixture.GazeIntegrationTest()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.engine = self.f.engine
        # Isolate the continuous baseline from semantic style selection, which
        # has separate policy integration tests.
        skill_patch = patch.object(self.engine._companion_skills, "choose", return_value=None)
        skill_patch.start()
        self.addCleanup(skill_patch.stop)
        self.calibration = GazeCalibration(self.f.matrix[:, :1], self.f.positions,
                                          self.engine._gaze_metadata_locked(), mode="horizontal")
        self.engine._gaze_calibration = self.calibration
        self.engine._gaze_controller = ImageGazeController(self.calibration)
        self.engine._gaze_state = "ready"
        self.engine._save_gaze_calibration(self.calibration)

    def enable(self, *, autonomous=True, search=True):
        return self.engine.set_companion(
            client_id=self.f.client_id, enabled=True, autonomous=autonomous,
            allow_unoccupied_idle=search, expected_epoch=self.engine._epoch,
        )

    def tick(self, dt=0.1, *, face=True, proximity="SAFE"):
        self.f.clock += dt
        self.engine.heartbeat(self.f.client_id)
        self.f.frame(missing=not face)
        self.engine._visual_proximity = VisualProximity(proximity, "fake distance")
        self.engine._hold_agent_if_pending()
        self.engine._poll_companion(self.f.clock)

    def run_until_writes(self, *, face=True):
        for _ in range(30):
            self.tick(face=face)
            if self.f.writes:
                return
        self.fail(self.engine._companion_reason)

    def test_explicit_autonomy_flag_is_cached_and_invalid_types_rejected(self):
        self.assertFalse(self.engine.companion_status()["companion"]["autonomous"])
        self.enable()
        self.assertTrue(self.engine.companion_status()["companion"]["autonomous"])
        for value in ("true", 1, None):
            with self.subTest(value=value), self.assertRaises(ControlError):
                self.engine.set_companion(client_id=self.f.client_id, enabled=True, autonomous=value,
                                          allow_unoccupied_idle=True, expected_epoch=self.engine._epoch)

    def test_no_search_permission_holds_yaw_while_fresh_scene_keeps_body_active(self):
        self.enable(search=False)
        for _ in range(30):
            self.tick(face=False)
        self.assertTrue(self.f.writes)
        self.assertTrue(all(command[YAW] == 0.0 for command in self.f.writes))
        self.assertGreater(abs(self.f.positions[SHOULDER]), 0.5)
        self.assertTrue(all(PITCH not in command for command in self.f.writes))
        self.assertNotEqual(self.engine._companion_state, "searching")

    def test_safe_scene_keeps_body_active_during_search_and_attention_rest_without_rebasing(self):
        self.enable()
        self.run_until_writes(face=False)
        motion, bounds = self.engine._companion_motion, dict(self.engine._companion_motion.gaze_bounds)
        body_reference = dict(self.engine._companion_body_reference)
        count = len(self.f.writes)
        shoulders, states, rest_body_movements = [], set(), []
        for _ in range(240):
            before, writes = dict(self.f.positions), len(self.f.writes)
            self.tick(face=False)
            shoulders.append(self.f.positions[SHOULDER])
            states.add(self.engine._companion_state)
            if self.engine._companion_state == "body_idle":
                self.assertTrue(all(command[YAW] == before[YAW] for command in self.f.writes[writes:]))
                rest_body_movements.append(abs(self.f.positions[SHOULDER] - before[SHOULDER]))
        self.assertTrue({"body_idle", "searching"} <= states)
        self.assertTrue(any(delta > 0.001 for delta in rest_body_movements), "attention rest must not stop body activity")
        self.assertGreater(len(self.f.writes), count)
        self.assertGreater(max(shoulders) - min(shoulders), 4.0)
        self.assertIs(self.engine._companion_motion, motion)
        self.assertEqual(motion.gaze_bounds, bounds)
        self.assertEqual(self.engine._companion_body_reference, body_reference)
        for command in self.f.writes:
            self.assertNotIn(PITCH, command)
            low, high = bounds[YAW]
            self.assertTrue(low <= command[YAW] <= high)

    def test_unknown_scale_holds_autonomous_body_and_yaw_until_fresh_safe_scene_returns(self):
        self.enable()
        self.run_until_writes()
        motion = self.engine._companion_motion
        body_reference = dict(self.engine._companion_body_reference)
        count = len(self.f.writes)
        for _ in range(30):
            self.tick(face=False, proximity="UNKNOWN")
        self.assertEqual(len(self.f.writes), count)
        self.assertEqual(self.engine._companion_state, "waiting_scale")
        self.assertEqual(self.engine._companion_body_reference, body_reference)
        for _ in range(20):
            self.tick(face=False)
        self.assertGreater(len(self.f.writes), count)
        self.assertIs(self.engine._companion_motion, motion)
        self.assertEqual(self.engine._companion_body_reference, body_reference)

    def test_legacy_search_still_stops_after_one_episode(self):
        self.enable(autonomous=False)
        for _ in range(230):
            self.tick(face=False)
        self.assertEqual(self.engine._companion_state, "search_timeout")
        count = len(self.f.writes)
        for _ in range(20):
            self.tick(face=False)
        self.assertEqual(len(self.f.writes), count)

    def test_reliable_face_reacquires_attention_while_body_idle_continues(self):
        self.enable(search=False)
        self.run_until_writes(face=False)
        for _ in range(20):
            self.tick(face=False)
        self.assertEqual(self.engine._companion_state, "body_idle")
        self.assertTrue(all(command[YAW] == 0.0 for command in self.f.writes))
        count = len(self.f.writes)
        # Put the same target in view at the current actual yaw.
        self.f.anchor[0] = 0.5 - self.f.matrix[0, 0] * self.f.positions[YAW]
        for _ in range(15):
            self.tick()
        self.assertEqual(self.engine._companion_state, "moving")
        self.assertIsNone(self.engine._companion_search_at)
        self.assertGreater(len(self.f.writes), count)

    def test_stop_clears_autonomy_and_timers_cannot_reactivate_it(self):
        self.enable()
        self.run_until_writes(face=False)
        self.engine.disarm("operator pressed STOP")
        self.engine._hold_agent_if_pending()
        count = len(self.f.writes)
        for _ in range(250):
            self.tick(face=False)
        self.assertIsNone(self.engine._companion_client)
        self.assertFalse(self.engine._companion_autonomous)
        self.assertEqual(len(self.f.writes), count)
        self.assertNotIn(PITCH, self.f.hold_joints[-1])

    def test_lost_lease_blocks_autonomous_cycles(self):
        self.enable()
        self.run_until_writes(face=False)
        count = len(self.f.writes)
        self.f.clock += self.engine.lease_timeout_s + 1
        self.f.frame(missing=True)
        self.engine._poll_companion(self.f.clock)
        self.assertEqual(len(self.f.writes), count)

    def test_ambiguous_scene_too_close_or_unknown_scale_never_starts_autonomy(self):
        self.enable()
        for proximity, people, state in (("TOO_CLOSE", 0, "lost"), ("SAFE", 2, "ambiguous"),
                                          ("UNKNOWN", 0, "unverified")):
            self.f.clock += 0.2
            self.engine.heartbeat(self.f.client_id)
            self.f.frame(missing=True)
            self.engine._detection = replace(self.engine._detection, people_count=people, head_state=state)
            self.engine._visual_proximity = VisualProximity(proximity, "fake distance")
            self.engine._poll_companion(self.f.clock)
        self.assertFalse(self.f.writes)

    def test_autonomous_expression_selected_axes_and_hold_omit_id4_and_gripper(self):
        self.enable()
        self.f.anchor[0] = 0.5
        self.f.anchor[1] = 0.5
        self.run_until_writes()
        for _ in range(50):
            self.tick()
        motion = self.engine._companion_motion
        self.assertEqual(set(motion.active_joints), {YAW, SHOULDER, ELBOW, ROLL, GRIPPER})
        self.assertTrue(any(abs(command.get(SHOULDER, 0)) > 0.01 for command in self.f.writes))
        for command in self.f.writes:
            self.assertTrue(set(command) <= {YAW, SHOULDER, ELBOW, ROLL, GRIPPER})
            for joint in (SHOULDER, ELBOW):
                low, high = self.engine.agent_joint_limits()[joint]
                self.assertTrue(low <= command[joint] <= high)
        self.engine.set_companion(client_id=self.f.client_id, enabled=False, allow_unoccupied_idle=False,
                                  expected_epoch=self.engine._epoch)
        self.engine._hold_agent_if_pending()
        self.assertEqual(set(self.f.hold_joints[-1]), {YAW, SHOULDER, ELBOW, ROLL, GRIPPER})

    def test_excluded_body_axis_degrades_to_yaw_and_available_hands(self):
        self.engine.config = replace(self.engine.config, robot=replace(
            self.engine.config.robot, agent_excluded_joints=(PITCH, SHOULDER)))
        self.enable()
        self.run_until_writes()
        self.assertEqual(set(self.engine._companion_motion.active_joints), {YAW, ROLL, GRIPPER})
        self.assertTrue(all(set(command) <= {YAW, ROLL, GRIPPER} for command in self.f.writes))

    def test_voice_plan_preserves_session_and_original_motion_envelope(self):
        self.enable()
        self.run_until_writes()
        motion = self.engine._companion_motion
        bounds = dict(motion.gaze_bounds)
        self.engine._start_agent_plan([{"name": "open_gripper", "arguments": {}}],
                                     client_id=self.f.client_id, submitted_epoch=self.engine._epoch)
        self.assertIs(self.engine._companion_motion, motion)
        self.assertTrue(self.engine._companion_autonomous)
        self.assertEqual(self.engine._companion_client, self.f.client_id)
        self.engine._complete_agent_plan_locked()
        for _ in range(30):
            self.tick()
        self.assertIs(self.engine._companion_motion, motion)
        self.assertEqual(motion.gaze_bounds, bounds)
        self.assertEqual(self.engine._companion_state, "moving")

    def test_voice_completion_does_not_enable_an_off_session(self):
        self.engine._start_agent_plan([{"name": "open_gripper", "arguments": {}}],
                                     client_id=self.f.client_id, submitted_epoch=self.engine._epoch)
        self.engine._complete_agent_plan_locked()
        for _ in range(30):
            self.tick()
        self.assertIsNone(self.engine._companion_client)
        self.assertFalse(self.engine._companion_autonomous)
        self.assertFalse(self.f.writes)

    def test_soft_fault_clears_autonomy_and_never_automatically_restarts(self):
        self.enable()
        self.run_until_writes()
        result = GazeResult((0.0, 0.0), "fault", "fake stalled feedback", fault_code="stalled")
        with patch.object(self.engine._gaze_controller, "update", return_value=result):
            self.tick()
        self.assertFalse(self.engine._companion_autonomous)
        self.assertIsNone(self.engine._companion_client)
        self.assertTrue(self.engine._gaze_ready_locked())
        count = len(self.f.writes)
        for _ in range(250):
            self.tick(face=False)
        self.assertEqual(len(self.f.writes), count)


if __name__ == "__main__":
    unittest.main()
