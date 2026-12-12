"""Hand channels, continuous policy and guarded plans on a fake serial owner."""
import unittest
from dataclasses import replace
from unittest.mock import patch

import test_gaze_integration as fixture
from so101_human_follow.agent_actions import VisualProximity
from so101_human_follow.gaze_controller import GazeCalibration, GazeResult, ImageGazeController
from so101_human_follow.pose_math import Landmark, PoseFeatures

YAW, PITCH = fixture.YAW, fixture.PITCH
ROLL, GRIPPER = "wrist_roll.pos", "gripper.pos"
SHOULDER, ELBOW = "shoulder_lift.pos", "elbow_flex.pos"


class _CompanionEngineFixture(unittest.TestCase):
    def setUp(self):
        self.f = fixture.GazeIntegrationTest()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.engine = self.f.engine
        self.f.anchor[:] = (0.5, 0.5)
        self.f.frame()
        calibration = GazeCalibration(self.f.matrix[:, :1], self.f.positions,
                                      self.engine._gaze_metadata_locked(), mode="horizontal")
        self.engine._gaze_calibration = calibration
        self.engine._gaze_controller = ImageGazeController(calibration)
        self.engine._gaze_state = "ready"
        self.engine._save_gaze_calibration(calibration)
        self.skills = patch.object(self.engine._companion_skills, "choose", return_value=None)
        self.skills.start()
        self.addCleanup(self.skills.stop)

    def enable(self, *, autonomous=True):
        self.engine.set_companion(client_id=self.f.client_id, enabled=True, autonomous=autonomous,
                                  allow_unoccupied_idle=False, expected_epoch=self.engine._epoch)

    def frame(self, *, openness=None, roll=None, face=True, valid=None, label="Right", proximity="SAFE"):
        self.f.frame(missing=not face)
        channels = ({"hand_open"} if openness is not None else set()) | ({"hand_roll"} if roll is not None else set())
        features = PoseFeatures(0.0, 0.0, 0.0, 0.5,
                                hand_open=0.0 if openness is None else openness,
                                hand_roll=0.0 if roll is None else roll)
        self.engine._detection = replace(
            self.engine._detection, features=features,
            hand_landmarks=(Landmark(0.6, 0.6),) * 21 if channels else (), hand_label=label if channels else None,
            valid_features=frozenset(channels if valid is None else valid),
        )
        self.engine._visual_proximity = VisualProximity(proximity, "fake visual distance")

    def tick(self, **kwargs):
        self.f.clock += 0.1
        self.engine.heartbeat(self.f.client_id)
        self.frame(**kwargs)
        self.engine._hold_agent_if_pending()
        self.engine._poll_companion(self.f.clock)

    def warm(self, **kwargs):
        self.enable()
        for _ in range(12):
            self.tick(**kwargs)
        self.assertTrue(self.f.writes, self.engine._companion_reason)


class CompanionHandEngineTest(_CompanionEngineFixture):
    def test_hand_open_and_roll_drive_only_available_axes_without_id4(self):
        self.warm(openness=0.7, roll=0.0)
        before = dict(self.f.positions)
        for _ in range(18):
            self.tick(openness=1.0, roll=0.5)
        self.assertGreater(self.f.positions[GRIPPER], before[GRIPPER])
        self.assertGreater(self.f.positions[ROLL], before[ROLL])
        self.assertLessEqual(abs(self.f.positions[ROLL] - self.engine._gaze_calibration.reference_positions[ROLL]), 6.0)
        self.assertTrue(all(PITCH not in command for command in self.f.writes))
        self.assertEqual(self.engine._companion_state, "moving")

    def test_legacy_horizontal_stays_face_only_even_when_a_hand_is_visible(self):
        self.enable(autonomous=False)
        for _ in range(20):
            self.tick(openness=1.0, roll=0.5)
        self.assertTrue(self.f.writes)
        self.assertTrue(all(set(command) == {YAW} for command in self.f.writes))

    def test_invalid_or_unmarked_hand_channels_are_held(self):
        self.warm(openness=0.5, roll=0.0)
        before = dict(self.f.positions)
        for _ in range(5):
            self.tick(openness=float("nan"), roll=2.0)
        self.assertEqual(self.f.positions[GRIPPER], before[GRIPPER])
        self.assertEqual(self.f.positions[ROLL], before[ROLL])
        for _ in range(5):
            self.tick(openness=1.0, roll=0.8, valid=())
        self.assertEqual(self.f.positions[GRIPPER], before[GRIPPER])
        self.assertEqual(self.f.positions[ROLL], before[ROLL])
        self.assertIsNotNone(self.engine._companion_client)

    def test_hand_lost_uses_raw_hold_for_only_hand_axes_then_face_continues(self):
        self.warm(openness=0.9, roll=0.3)
        before = dict(self.f.positions)
        self.tick()
        self.assertEqual(set(self.f.hold_joints[-1]), {ROLL, GRIPPER})
        self.assertEqual(self.f.positions[GRIPPER], before[GRIPPER])
        self.assertEqual(self.f.positions[ROLL], before[ROLL])
        count = len(self.f.writes)
        self.tick()
        self.assertGreater(len(self.f.writes), count)
        self.assertEqual(self.engine._companion_state, "moving")

    def test_hand_loss_during_adapter_snapshot_cannot_send_precomputed_hand_goals(self):
        self.warm(openness=0.6, roll=0.0)
        original = self.engine._robot.send_agent_targets
        count = len(self.f.writes)

        def lose_hand(targets, active, fixed, **kwargs):
            # Model the real adapter: it snapshots goals before before_write.
            copied = dict(targets)
            self.frame()
            return original(copied, active, fixed, **kwargs)

        with patch.object(self.engine._robot, "send_agent_targets", side_effect=lose_hand):
            self.tick(openness=1.0, roll=0.5)
        self.assertEqual(len(self.f.writes), count)
        self.assertEqual(set(self.f.hold_joints[-1]), {ROLL, GRIPPER})
        self.assertIsNotNone(self.engine._companion_client)

    def test_hand_and_body_remain_active_while_gaze_direction_is_observed(self):
        self.warm(openness=0.5, roll=0.0)
        count = len(self.f.writes)
        before = dict(self.f.positions)
        result = GazeResult((0.0, 0.0), "observing_target", "Hold the gaze goal while observing.")
        with patch.object(self.engine._gaze_controller, "update", return_value=result):
            for _ in range(5):
                self.tick(openness=1.0, roll=0.5)
        commands = self.f.writes[count:]
        self.assertTrue(commands)
        self.assertTrue(all(set(command) <= {YAW, SHOULDER, ELBOW, ROLL, GRIPPER} for command in commands))
        self.assertTrue(all(command[YAW] == before[YAW] for command in commands))
        self.assertGreater(self.f.positions[GRIPPER], before[GRIPPER])
        self.assertGreater(self.f.positions[ROLL], before[ROLL])
        self.assertGreater(abs(self.f.positions[SHOULDER] - before[SHOULDER]), 0.1)
        self.assertIsNotNone(self.engine._companion_client)

    def test_absent_hand_keeps_body_active_and_yaw_held_during_gaze_observation(self):
        self.warm()
        count = len(self.f.writes)
        before = dict(self.f.positions)
        result = GazeResult((0.0, 0.0), "observing_target", "Hold the gaze goal while observing.")
        with patch.object(self.engine._gaze_controller, "update", return_value=result):
            for _ in range(5):
                self.tick()
        commands = self.f.writes[count:]
        self.assertTrue(commands)
        self.assertTrue(all(command[YAW] == before[YAW] for command in commands))
        self.assertTrue(all(command.get(ROLL, before[ROLL]) == before[ROLL]
                            and command.get(GRIPPER, before[GRIPPER]) == before[GRIPPER] for command in commands))
        self.assertGreater(abs(self.f.positions[SHOULDER] - before[SHOULDER]), 0.1)
        self.assertGreater(abs(self.f.positions[ELBOW] - before[ELBOW]), 0.1)
        self.assertTrue(all(PITCH not in command for command in commands))

    def test_face_loss_ambiguity_and_proximity_still_block_hand_commands(self):
        self.warm(openness=0.5, roll=0.0)
        count = len(self.f.writes)
        self.tick(openness=1.0, roll=0.8, face=False)
        self.assertEqual(len(self.f.writes), count)
        self.tick(openness=1.0, roll=0.8, proximity="TOO_CLOSE")
        self.assertEqual(len(self.f.writes), count)
        self.f.clock += 0.1
        self.engine.heartbeat(self.f.client_id)
        self.frame(openness=1.0, roll=0.8)
        self.engine._detection = replace(self.engine._detection, people_count=2)
        self.engine._poll_companion(self.f.clock)
        self.assertEqual(len(self.f.writes), count)

    def test_serial_feedback_failure_does_not_fall_through_to_hand_targets(self):
        self.warm(openness=0.5, roll=0.0)
        count = len(self.f.writes)
        with patch.object(self.engine._robot, "read_calibration_observation", side_effect=RuntimeError("no packet")):
            self.tick(openness=1.0, roll=0.8)
        self.assertEqual(len(self.f.writes), count)
        self.assertIsNone(self.engine._companion_client)

    def test_excluded_hand_axis_degrades_independently(self):
        self.engine.config = replace(self.engine.config, robot=replace(
            self.engine.config.robot, agent_excluded_joints=(PITCH, ROLL)))
        self.warm(openness=0.7, roll=0.0)
        for _ in range(5):
            self.tick(openness=1.0, roll=0.7)
        self.assertIn(GRIPPER, self.engine._companion_motion.active_joints)
        self.assertNotIn(ROLL, self.engine._companion_motion.active_joints)
        self.assertTrue(all(ROLL not in command and PITCH not in command for command in self.f.writes))


class CompanionSemanticSkillEngineTest(_CompanionEngineFixture):

    def start_guarded_skill(self, *, excluded=(PITCH,)):
        from so101_human_follow.companion_skills import SKILLS
        self.engine.config = replace(self.engine.config, robot=replace(
            self.engine.config.robot, agent_excluded_joints=excluded))
        self.warm()
        # Automatic policy now changes a continuous profile's style. Start an
        # explicit guarded plan to keep exercising the plan's existing safety
        # gates without assuming the policy dispatches Agent keyframes.
        self.engine._start_agent_plan(
            SKILLS["first_seen"].actions(), client_id=self.f.client_id,
            submitted_epoch=self.engine._epoch, companion_skill_track=self.f.target_id,
        )
        self.assertIsNotNone(self.engine._agent_plan)

    def test_real_policy_changes_style_without_occupying_agent_while_body_moves(self):
        self.skills.stop()
        self.enable()
        styles, shoulders, elbows = set(), [], []
        for _ in range(80):
            self.tick()
            styles.add(self.engine._companion_expression_style)
            shoulders.append(self.f.positions[SHOULDER])
            elbows.append(self.f.positions[ELBOW])
            self.assertIsNone(self.engine._agent_plan)
            self.assertIsNone(self.engine._agent_companion_skill_track)
        self.assertGreater(len(styles), 1)
        self.assertGreater(max(shoulders) - min(shoulders), 4.0)
        self.assertGreater(max(elbows) - min(elbows), 4.0)
        self.assertTrue(self.engine._companion_motion.continuous_expression)
        self.assertTrue(all(PITCH not in command for command in self.f.writes))

    def test_guarded_plan_omits_excluded_id4_from_active_and_fixed_writes(self):
        self.start_guarded_skill()
        self.assertEqual(self.engine._agent_companion_skill_track, self.f.target_id)
        self.assertTrue(all(PITCH not in frame.active_joints for frame in self.engine._agent_plan.keyframes))
        self.assertNotIn(PITCH, self.f.hold_joints[-1])
        original = self.engine._robot.send_agent_targets
        fixed_writes = []

        def record(targets, active, fixed, **kwargs):
            fixed_writes.append(dict(fixed))
            return original(targets, active, fixed, **kwargs)

        with patch.object(self.engine._robot, "send_agent_targets", side_effect=record):
            for _ in range(6):
                self.f.clock += 0.1
                self.engine.heartbeat(self.f.client_id)
                self.frame()
                self.engine._send_agent_if_due(self.f.clock, 0.0)
        self.assertTrue(fixed_writes)
        self.assertTrue(all(PITCH not in fixed for fixed in fixed_writes))

    def test_automatic_skill_yields_to_hand_without_disabling_face_session(self):
        self.start_guarded_skill()
        count = len(self.f.writes)
        self.f.clock += 0.1
        self.engine.heartbeat(self.f.client_id)
        self.frame(openness=1.0, roll=0.2)
        self.engine._send_agent_if_due(self.f.clock, 0.0)
        self.assertIsNone(self.engine._agent_plan)
        self.assertIsNotNone(self.engine._companion_client)
        self.assertTrue(self.engine._agent_raw_hold_pending)
        self.assertNotIn(PITCH, self.engine._agent_pending_hold_joints)
        self.assertEqual(len(self.f.writes), count)

    def test_automatic_skill_rechecks_face_in_the_actual_write_gate(self):
        self.start_guarded_skill()
        original = self.engine._robot.send_agent_targets
        count = len(self.f.writes)

        def lose_face(*args, **kwargs):
            self.frame(face=False)
            return original(*args, **kwargs)

        with patch.object(self.engine._robot, "send_agent_targets", side_effect=lose_face):
            for _ in range(5):
                self.f.clock += 0.1
                self.engine.heartbeat(self.f.client_id)
                self.frame()
                self.engine._send_agent_if_due(self.f.clock, 0.0)
                if self.engine._agent_plan is None:
                    break
        self.assertIsNone(self.engine._agent_plan)
        self.assertEqual(len(self.f.writes), count)
        self.assertIsNotNone(self.engine._companion_client)

    def test_voice_plan_clears_automatic_source_and_remains_camera_independent(self):
        self.start_guarded_skill(excluded=())
        self.engine._cancel_agent_plan("explicit voice preemption")
        self.engine._hold_agent_if_pending()
        self.engine._preview_state = "STOPPED"
        self.engine._start_agent_plan([{"name": "open_gripper", "arguments": {}},
                                      {"name": "nod", "arguments": {"amplitude": 0.2}}],
                                     client_id=self.f.client_id, submitted_epoch=self.engine._epoch)
        self.assertIsNone(self.engine._agent_companion_skill_track)
        self.assertIsNotNone(self.engine._agent_plan)
        self.assertTrue(any(PITCH in frame.active_joints for frame in self.engine._agent_plan.keyframes))

    def test_config_can_enable_id4_in_a_bounded_automatic_skill(self):
        self.start_guarded_skill(excluded=())
        plan = self.engine._agent_plan
        self.assertTrue(any(PITCH in frame.active_joints for frame in plan.keyframes))
        reference = self.engine._gaze_calibration.reference_positions
        self.assertTrue(all(abs(frame.targets[PITCH] - reference[PITCH]) <= 6 for frame in plan.keyframes))
        self.assertIn(PITCH, self.f.hold_joints[-1])
        self.engine._cancel_agent_plan("test cancellation")
        self.engine._hold_agent_if_pending()
        self.assertIn(PITCH, self.f.hold_joints[-1])

    def test_auto_skill_does_not_accumulate_beyond_camera_geometry_margin(self):
        from so101_human_follow.agent_actions import RESPONSE_GESTURES
        self.enable()
        for _ in range(12):
            self.tick()
        self.engine.config = replace(self.engine.config, robot=replace(self.engine.config.robot, agent_excluded_joints=()))
        self.f.positions[PITCH] = 5.0
        self.engine._range_current = dict(self.f.positions)
        self.frame()
        template = next(item for item in RESPONSE_GESTURES if item.name == "attentive_lift")
        reference = dict(self.engine._gaze_calibration.reference_positions)
        with patch("so101_human_follow.agent_actions._response_template", return_value=template):
            self.engine._start_agent_plan(
                [{"name": "perform_response_gesture", "arguments": {"category": "neutral", "amplitude": 0.15}}],
                client_id=self.f.client_id, submitted_epoch=self.engine._epoch, companion_skill_track=self.f.target_id,
            )
        plan = self.engine._agent_plan
        self.assertIsNotNone(plan)
        self.assertTrue(all(abs(frame.targets[PITCH] - reference[PITCH]) <= 6.0
                            for frame in plan.keyframes))
        self.assertAlmostEqual(plan.keyframes[-1].targets[PITCH], 5.0)
        self.assertEqual(dict(self.engine._gaze_calibration.reference_positions), reference)
        self.assertIsNotNone(self.engine._companion_client)

    def test_auto_skill_yields_when_face_moves_to_the_horizontal_edge_before_write(self):
        self.start_guarded_skill()
        original = self.engine._robot.send_agent_targets
        count = len(self.f.writes)

        def face_at_edge(*args, **kwargs):
            self.engine._detection = replace(self.engine._detection, head_center=(0.9, 0.5))
            return original(*args, **kwargs)

        with patch.object(self.engine._robot, "send_agent_targets", side_effect=face_at_edge):
            for _ in range(5):
                self.f.clock += 0.1
                self.engine.heartbeat(self.f.client_id)
                self.frame()
                self.engine._send_agent_if_due(self.f.clock, 0.0)
                if self.engine._agent_plan is None:
                    break
        self.assertIsNone(self.engine._agent_plan)
        self.assertEqual(len(self.f.writes), count)
        self.assertIsNotNone(self.engine._companion_client)


if __name__ == "__main__":
    unittest.main()
