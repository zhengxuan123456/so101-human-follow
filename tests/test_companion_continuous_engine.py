"""Continuous social motion arbitration on a fake serial owner, never hardware."""
import unittest
from dataclasses import replace
from unittest.mock import patch

from so101_human_follow.agent_actions import AgentKeyframe, AgentMotionPlan, VisualProximity
from so101_human_follow.gaze_controller import GazeCalibration, ImageGazeController
from so101_human_follow.web_engine import ControlError
from test_companion_hand_engine import _CompanionEngineFixture, YAW, PITCH, ROLL, GRIPPER

SHOULDER, ELBOW = "shoulder_lift.pos", "elbow_flex.pos"


class ContinuousCompanionEngineTest(_CompanionEngineFixture):
    def start_skill(self, **hand):
        self.warm(**hand)
        self.engine._start_agent_plan([{"name": "perform_response_gesture", "arguments": {
            "category": "neutral", "amplitude": 0.6, "speed": "slow", "_companion": True,
        }}], client_id=self.f.client_id, submitted_epoch=self.engine._epoch,
            companion_skill_track=self.f.target_id)

    def agent_tick(self, **frame):
        self.f.clock += 0.1
        self.engine.heartbeat(self.f.client_id)
        self.frame(**frame)
        self.engine._send_agent_if_due(self.f.clock, 0.0)

    def test_large_coordinated_plan_stays_inside_original_geometry_envelope(self):
        self.start_skill()
        reference = self.engine._gaze_calibration.reference_positions
        frames = self.engine._agent_plan.keyframes
        self.assertGreater(max(abs(frame.targets[SHOULDER] - reference[SHOULDER]) for frame in frames), 5)
        for frame in frames:
            self.assertNotIn(YAW, frame.active_joints)
            self.assertLessEqual(abs(frame.targets[PITCH] - reference[PITCH]), 6)
            self.assertLessEqual(abs(frame.targets[ROLL] - reference[ROLL]), 6)
            pitch = (frame.targets[PITCH] - reference[PITCH]
                     + 1.05 * (frame.targets[SHOULDER] - reference[SHOULDER])
                     + 1.02 * (frame.targets[ELBOW] - reference[ELBOW]))
            self.assertLessEqual(abs(pitch), 2.0 + 1e-8)

    def test_common_scale_fits_all_phases_without_breaking_opposed_body_motion(self):
        self.warm()
        current = dict(self.f.positions)
        current[PITCH] = 5.0
        targets = {**current, SHOULDER: current[SHOULDER] + 8,
                   ELBOW: current[ELBOW] - 8 * 1.05 / 1.02, PITCH: 7.0}
        plan = AgentMotionPlan("coordinated", (
            AgentKeyframe("tilt", targets, hold_s=0.1, active_joints=(SHOULDER, ELBOW, PITCH)),
            AgentKeyframe("restore", current, hold_s=0.1, active_joints=(SHOULDER, ELBOW, PITCH)),
        ))
        # The session reference stays fixed when fitting a later posture.
        fitted = self.engine._bound_companion_plan_locked(plan, current, self.engine.agent_joint_limits())
        first = fitted.keyframes[0].targets
        self.assertAlmostEqual(first[PITCH], 6.0)
        self.assertAlmostEqual(first[SHOULDER] - current[SHOULDER], 4.0)
        self.assertAlmostEqual(1.05 * (first[SHOULDER] - current[SHOULDER])
                               + 1.02 * (first[ELBOW] - current[ELBOW]), 0.0)
        self.assertEqual(fitted.keyframes[-1].targets, current)

    def test_stationary_visible_hand_allows_body_but_keeps_hand_axes_owned_by_user(self):
        self.start_skill(openness=0.5, roll=0.0)
        self.assertEqual(set(self.engine._agent_companion_hand_axes), {ROLL, GRIPPER})
        self.assertFalse(set(self.f.hold_joints[-1]) & {ROLL, GRIPPER})
        self.assertTrue(all(not set(frame.active_joints) & {ROLL, GRIPPER}
                            for frame in self.engine._agent_plan.keyframes))
        original = self.engine._robot.send_agent_targets
        fixed_writes = []

        def capture(targets, active, fixed, **kwargs):
            fixed_writes.append(dict(fixed))
            return original(targets, active, fixed, **kwargs)

        with patch.object(self.engine._robot, "send_agent_targets", side_effect=capture):
            for _ in range(6):
                self.agent_tick(openness=0.5, roll=0.0)
        self.assertTrue(fixed_writes)
        self.assertTrue(all(not set(fixed) & {ROLL, GRIPPER} for fixed in fixed_writes))
        self.assertIsNotNone(self.engine._agent_plan)
        self.engine._cancel_agent_plan("yield")
        self.engine._hold_agent_if_pending()
        self.assertFalse(set(self.f.hold_joints[-1]) & {ROLL, GRIPPER})

    def test_camera_budget_edge_selects_inward_body_stroke_and_keeps_original_origin(self):
        self.warm()
        reference = self.engine._gaze_calibration.reference_positions
        self.f.positions[SHOULDER] = reference[SHOULDER] + 12.0
        self.f.positions[ELBOW] = reference[ELBOW] - 12.0 * 1.05 / 1.02
        self.engine._range_current = dict(self.f.positions)
        self.frame()
        self.engine._start_agent_plan([{"name": "perform_response_gesture", "arguments": {
            "category": "neutral", "amplitude": 0.6, "_companion": True,
        }}], client_id=self.f.client_id, submitted_epoch=self.engine._epoch,
            companion_skill_track=self.f.target_id)
        frames = self.engine._agent_plan.keyframes
        self.assertLess(min(frame.targets[SHOULDER] for frame in frames), reference[SHOULDER] + 6)
        self.assertAlmostEqual(frames[-1].targets[SHOULDER], reference[SHOULDER] + 12)
        for frame in frames:
            self.assertLessEqual(abs(frame.targets[SHOULDER] - reference[SHOULDER]), 12)

    def test_adapter_relative_caps_cannot_turn_a_valid_pair_into_an_invalid_pitch_goal(self):
        self.warm()
        caps = {joint.removesuffix(".pos"): 6.0 for joint in self.f.positions}
        caps["elbow_flex"] = 1.0
        self.engine.config = replace(self.engine.config, robot=replace(
            self.engine.config.robot, max_relative_target=caps))
        observed = {**self.f.positions, SHOULDER: 5.0, ELBOW: 0.0}
        planned = {**observed, SHOULDER: 8.0, ELBOW: -8 * 1.05 / 1.02}
        self.assertTrue(self.engine._companion_pose_valid_locked(observed))
        self.assertTrue(self.engine._companion_pose_valid_locked(planned))
        self.assertFalse(self.engine._companion_capped_pose_valid_locked(
            observed, planned, (SHOULDER, ELBOW), {}))

    def test_slow_hand_changes_accumulate_and_preempt_an_automatic_skill(self):
        self.start_skill(openness=0.5, roll=0.0)
        self.agent_tick(openness=0.54, roll=0.0)
        self.assertIsNotNone(self.engine._agent_plan)
        count = len(self.f.writes)
        self.agent_tick(openness=0.59, roll=0.0)
        self.assertIsNone(self.engine._agent_plan)
        self.assertEqual(len(self.f.writes), count)
        self.assertIsNotNone(self.engine._companion_client)

    def test_voice_pending_cancels_autonomy_without_scheduling_another_skill(self):
        self.start_skill()
        self.engine._user_interaction_pending = lambda: True
        self.agent_tick()
        self.assertIsNone(self.engine._agent_plan)
        epoch = self.engine._epoch
        for _ in range(15):
            self.tick()
        self.assertEqual(self.engine._epoch, epoch)
        self.assertIsNone(self.engine._agent_plan)

    def test_asymmetric_body_stall_cancels_before_another_automatic_write(self):
        self.start_skill()
        reference = self.engine._gaze_calibration.reference_positions
        self.f.positions[SHOULDER] = reference[SHOULDER] + 6.0
        self.f.positions[ELBOW] = reference[ELBOW]
        # Let the serial-owner snapshot expose one moving axis and one stalled.
        self.engine._range_current = dict(self.f.positions)
        count = len(self.f.writes)
        self.agent_tick()
        self.assertIsNone(self.engine._agent_plan)
        self.assertEqual(len(self.f.writes), count)
        self.assertTrue(self.engine._agent_raw_hold_pending)

    def test_asymmetric_pitch_is_rechecked_at_actual_write_snapshot(self):
        self.start_skill()
        original = self.engine._robot.send_agent_targets
        count = len(self.f.writes)

        def stalled_axis(*args, **kwargs):
            self.f.positions[SHOULDER] = 7.0
            return original(*args, **kwargs)

        with patch.object(self.engine._robot, "send_agent_targets", side_effect=stalled_axis):
            for _ in range(4):
                self.agent_tick()
                if self.engine._agent_plan is None:
                    break
        self.assertIsNone(self.engine._agent_plan)
        self.assertEqual(len(self.f.writes), count)

    def test_safety_stop_holds_all_enabled_axes_and_cannot_restart(self):
        self.start_skill(openness=0.5, roll=0.0)
        self.engine.disarm("operator pressed STOP")
        self.engine._hold_agent_if_pending()
        self.assertTrue({ROLL, GRIPPER} <= set(self.f.hold_joints[-1]))
        count = len(self.f.writes)
        for _ in range(30):
            self.tick(openness=0.5, roll=0.0)
        self.assertEqual(len(self.f.writes), count)
        self.assertIsNone(self.engine._agent_plan)

    def test_companion_close_guard_rejects_new_voice_but_not_independent_voice(self):
        self.warm()
        self.frame(proximity="TOO_CLOSE")
        with self.assertRaisesRegex(ControlError, "过近"):
            self.engine._start_agent_plan([{"name": "open_gripper", "arguments": {}}],
                                         client_id=self.f.client_id, submitted_epoch=self.engine._epoch)
        self.engine._disable_companion_locked()
        self.engine._preview_state = "STOPPED"
        self.engine._start_agent_plan([{"name": "open_gripper", "arguments": {}}],
                                     client_id=self.f.client_id, submitted_epoch=self.engine._epoch)
        self.assertIsNotNone(self.engine._agent_plan)

    def test_fresh_too_close_cancels_voice_at_actual_write_gate(self):
        self.warm()
        self.engine._start_agent_plan([{"name": "open_gripper", "arguments": {}}],
                                     client_id=self.f.client_id, submitted_epoch=self.engine._epoch)
        original = self.engine._robot.send_agent_targets
        count = len(self.f.writes)

        def close_during_read(*args, **kwargs):
            self.engine._visual_proximity = VisualProximity("TOO_CLOSE", "fresh person close")
            return original(*args, **kwargs)

        with patch.object(self.engine._robot, "send_agent_targets", side_effect=close_during_read):
            for _ in range(4):
                self.agent_tick()
                if self.engine._agent_plan is None:
                    break
        self.assertIsNone(self.engine._agent_plan)
        self.assertEqual(len(self.f.writes), count)
        self.assertTrue(self.engine._agent_raw_hold_pending)

    def test_safe_slow_flicker_keeps_baseline_without_starting_an_agent_plan(self):
        self.skills.stop()
        self.enable()
        samples = []
        for index in range(40):
            self.tick(proximity="SAFE" if index % 2 else "SLOW")
            self.assertIsNone(self.engine._agent_plan)
            samples.append(dict(self.f.positions))
        self.tick(proximity="SLOW")
        self.assertIn("肩肘", self.engine._companion_reason)
        self.assertIn(self.engine._body_feedback["state"], {"moving", "holding", "commanded"})
        self.assertGreater(max(pose[SHOULDER] for pose in samples)
                           - min(pose[SHOULDER] for pose in samples), 0.5)
        for _ in range(25):
            self.tick(proximity="SAFE")
            self.assertIsNone(self.engine._agent_plan)
        self.assertIsNotNone(self.engine._companion_body_reference)

    def test_slow_and_close_cancellation_have_specific_safety_causes_and_no_new_write(self):
        self.start_skill()
        count = len(self.f.writes)
        with self.assertLogs("so101_human_follow.control", level="INFO") as logs:
            self.agent_tick(proximity="SLOW")
        self.assertIsNone(self.engine._agent_plan)
        self.assertIn("cause=proximity_slow", "\n".join(logs.output))
        self.assertIn("距离偏近", self.engine._agent_motion_error)
        self.assertNotIn("proximity_slow", self.engine._agent_motion_error)
        self.assertEqual(len(self.f.writes), count)
        self.engine._hold_agent_if_pending()
        for _ in range(12):
            self.tick()
        self.engine._start_agent_plan([{"name": "perform_response_gesture", "arguments": {
            "category": "neutral", "amplitude": 0.6, "_companion": True,
        }}], client_id=self.f.client_id, submitted_epoch=self.engine._epoch,
            companion_skill_track=self.f.target_id)
        count = len(self.f.writes)
        self.agent_tick(proximity="TOO_CLOSE")
        self.assertIsNone(self.engine._agent_plan)
        self.assertEqual(len(self.f.writes), count)
        self.assertTrue(self.engine._agent_raw_hold_pending)

    def test_automatic_guard_reports_distinct_frame_identity_hand_and_pose_causes(self):
        self.start_skill()
        guard = lambda: self.engine._companion_skill_block_reason_locked(
            self.f.clock, self.f.target_id, self.f.client_id)
        self.assertIsNone(guard())
        frame_at = self.engine._companion_frame_at
        self.engine._companion_frame_at = self.f.clock - 0.3
        self.assertEqual(guard(), "frame_stale")
        self.engine._companion_frame_at = frame_at
        detection = self.engine._detection
        self.engine._detection = replace(detection, head_track_id="another-face")
        self.assertEqual(guard(), "face_changed")
        self.engine._detection = detection
        self.frame(openness=1.0, roll=0.1)
        self.assertEqual(guard(), "hand_priority")
        self.frame()
        self.engine._range_current = {**self.engine._range_current, SHOULDER: 7.0, ELBOW: 0.0}
        self.assertEqual(guard(), "pose_margin")

    def test_field_entry_near_negative_net_pitch_budget_keeps_a_visible_inward_body_stroke(self):
        self.warm()
        reference = {YAW: -41.724403387220946, PITCH: -98.12845597618035,
                     SHOULDER: -37.03085904920768, ELBOW: -0.7668019846639567,
                     ROLL: 32.82915091096598, GRIPPER: 50.0}
        entry = {YAW: -58.429561200923786, PITCH: -98.12845597618035,
                 SHOULDER: -47.539616346955796, ELBOW: 4.285069914298603,
                 ROLL: 36.7480233757305, GRIPPER: 64.96688741721854}
        self.f.positions.update(entry)
        self.engine._range_current = dict(entry)
        calibration = GazeCalibration(self.f.matrix[:, :1], reference,
                                      self.engine._gaze_metadata_locked(), mode="horizontal")
        self.engine._gaze_calibration = calibration
        self.engine._gaze_controller = ImageGazeController(calibration)
        self.engine._companion_motion = None
        self.enable()
        self.f.anchor[:] = (0.5, 0.5)
        pitch = entry[PITCH] + 1.05 * entry[SHOULDER] + 1.02 * entry[ELBOW]
        self.f.anchor -= self.f.matrix @ [entry[YAW], pitch]
        for _ in range(12):
            self.tick()
        body_entry = dict(self.engine._companion_body_reference)
        self.engine._start_agent_plan([{"name": "perform_response_gesture", "arguments": {
            "category": "neutral", "amplitude": 0.6, "_companion": True,
        }}], client_id=self.f.client_id, submitted_epoch=self.engine._epoch,
            companion_skill_track=self.f.target_id)
        frames = self.engine._agent_plan.keyframes
        self.assertGreaterEqual(max(abs(frame.targets[SHOULDER] - entry[SHOULDER]) for frame in frames), 4)
        for frame in frames:
            pitch = (frame.targets[PITCH] - body_entry[PITCH]
                     + 1.05 * (frame.targets[SHOULDER] - body_entry[SHOULDER])
                     + 1.02 * (frame.targets[ELBOW] - body_entry[ELBOW]))
            self.assertLessEqual(abs(pitch), 6.0 + 1e-12)

    def test_hand_roll_targets_leave_feedback_settling_room_inside_original_guard(self):
        self.warm(openness=0.5, roll=0.0)
        reference = dict(self.engine._gaze_calibration.reference_positions)
        send = self.engine._robot.send_agent_targets
        samples = []
        overshoot = [0.12]

        def settling_send(targets, active, fixed, **kwargs):
            count = len(self.f.writes)
            actual, observed = send(targets, active, fixed, **kwargs)
            if len(self.f.writes) != count and ROLL in active:
                offset = targets[ROLL] - reference[ROLL]
                self.f.positions[ROLL] = targets[ROLL] + (overshoot[0] if offset >= 0 else -overshoot[0])
                samples.append(self.f.positions[ROLL] - reference[ROLL])
                actual = dict(self.f.positions)
            return actual, observed

        first = len(self.f.writes)
        with patch.object(self.engine._robot, "send_agent_targets", side_effect=settling_send):
            for direction, error in ((0.5, 0.12), (-0.5, 0.15)):
                overshoot[0] = error
                for _ in range(35):
                    self.tick(openness=0.5, roll=direction)
                    self.assertIsNotNone(self.engine._companion_client)
        commands = [write[ROLL] - reference[ROLL] for write in self.f.writes[first:] if ROLL in write]
        self.assertGreater(max(commands), 5.4)
        self.assertLess(min(commands), -5.4)
        self.assertTrue(all(abs(command) <= 5.5 for command in commands))
        self.assertTrue(all(abs(sample) <= 5.65 + 1e-12 for sample in samples))
        self.assertEqual(self.engine._gaze_calibration.reference_positions, reference)
        self.assertEqual(self.engine._companion_motion._limits[ROLL],
                         (reference[ROLL] - 6.0, reference[ROLL] + 6.0))

    def test_roll_feedback_outside_original_six_unit_guard_still_stops(self):
        self.warm(openness=0.5, roll=0.0)
        reference = self.engine._gaze_calibration.reference_positions[ROLL]
        self.f.positions[ROLL] = reference + 6.01
        count = len(self.f.writes)
        self.tick(openness=0.5, roll=0.5)
        self.assertIsNone(self.engine._companion_client)
        self.assertEqual(self.engine._gaze_fault_code, "relative_limit")
        self.assertEqual(len(self.f.writes), count)

    def test_body_pose_wait_reason_persists_while_face_tracking_continues(self):
        self.warm()
        reference = dict(self.engine._gaze_calibration.reference_positions)
        self.f.positions[SHOULDER] = reference[SHOULDER] - 12.427
        self.f.positions[ELBOW] = reference[ELBOW] + 12.427 * 1.05 / 1.02
        self.engine._range_current = dict(self.f.positions)
        with self.assertRaises(ControlError):
            self.engine._start_agent_plan([{"name": "perform_response_gesture", "arguments": {
                "category": "neutral", "amplitude": 0.6, "_companion": True,
            }}], client_id=self.f.client_id, submitted_epoch=self.engine._epoch,
                companion_skill_track=self.f.target_id)
        first = len(self.f.writes)
        for _ in range(15):
            self.tick()
            self.assertIn("已到本轮活动范围", self.engine._companion_reason)
            self.assertIn("肩肘保持", self.engine._companion_reason)
            self.assertNotIn("重新设置", self.engine._companion_reason)
            self.assertEqual(self.engine._companion_state, "moving")
            self.assertIsNotNone(self.engine._companion_client)
            self.assertFalse(self.engine._gaze_status_locked()["calibrating"])
        self.assertTrue(any(YAW in command for command in self.f.writes[first:]))
        self.assertEqual(self.engine._gaze_calibration.reference_positions, reference)
        self.tick(proximity="TOO_CLOSE")
        self.assertNotIn("身体动作等待", self.engine._companion_reason)
        self.assertEqual(self.engine._companion_state, "too_close")

    def test_departed_but_globally_valid_field_pose_gets_a_fresh_fixed_body_entry(self):
        reference = dict(self.engine._gaze_calibration.reference_positions)
        self.f.positions.update({SHOULDER: reference[SHOULDER] - 14.178,
                                 ELBOW: reference[ELBOW] + 5.864,
                                 ROLL: reference[ROLL] + 0.069})
        pitch = self.f.positions[PITCH] + 1.05 * self.f.positions[SHOULDER] + 1.02 * self.f.positions[ELBOW]
        self.f.anchor -= self.f.matrix @ [self.f.positions[YAW], pitch]
        self.enable()
        self.assertIsNone(self.engine._companion_body_reference)
        for _ in range(12):
            self.tick()
        body_entry = dict(self.engine._companion_body_reference)
        self.assertAlmostEqual(body_entry[SHOULDER] - reference[SHOULDER], -14.178)
        self.assertAlmostEqual(body_entry[ELBOW] - reference[ELBOW], 5.864)
        self.engine._start_agent_plan([{"name": "perform_response_gesture", "arguments": {
            "category": "neutral", "amplitude": 0.6, "_companion": True,
        }}], client_id=self.f.client_id, submitted_epoch=self.engine._epoch,
            companion_skill_track=self.f.target_id)
        frames = self.engine._agent_plan.keyframes
        self.assertGreater(max(frame.targets[SHOULDER] for frame in frames)
                           - min(frame.targets[SHOULDER] for frame in frames), 4.0)
        for frame in frames:
            self.assertTrue(self.engine._companion_pose_valid_locked(frame.targets))
            self.assertLessEqual(abs(frame.targets[SHOULDER] - reference[SHOULDER]), 25)
            self.assertLessEqual(abs(frame.targets[ELBOW] - reference[ELBOW]), 30)
            self.assertLessEqual(abs(frame.targets[PITCH] - reference[PITCH]), 6)
            self.assertLessEqual(abs(frame.targets[ROLL] - reference[ROLL]), 6)
        self.assertEqual(self.engine._companion_body_reference, body_entry)
        self.assertEqual(self.engine._gaze_calibration.reference_positions, reference)

    def test_body_entry_requires_fresh_serial_observation_and_allows_slow(self):
        self.enable()
        self.assertIsNone(self.engine._companion_body_reference)
        read = self.engine._robot.read_calibration_observation

        def expired_read():
            observation = read()
            self.f.clock += 0.3
            return observation

        with patch.object(self.engine._robot, "read_calibration_observation", side_effect=expired_read):
            for _ in range(12):
                self.tick(proximity="SLOW")
        self.assertIsNone(self.engine._companion_body_reference)
        self.assertFalse(any(SHOULDER in write or ELBOW in write for write in self.f.writes))
        for _ in range(12):
            self.tick(proximity="SLOW")
        self.assertIsNotNone(self.engine._companion_body_reference)

    def test_old_global_shoulder_limit_prevents_body_capture(self):
        reference = dict(self.engine._gaze_calibration.reference_positions)
        self.f.positions[SHOULDER] = reference[SHOULDER] + 25.01
        self.f.positions[ELBOW] = reference[ELBOW] - 25.01 * 1.05 / 1.02
        self.enable()
        for _ in range(12):
            self.tick()
        self.assertIsNone(self.engine._companion_body_reference)
        self.assertFalse(any(SHOULDER in write or ELBOW in write for write in self.f.writes))
        self.assertEqual(self.engine._gaze_calibration.reference_positions, reference)

    def test_raw_outside_calibration_does_not_establish_body_entry(self):
        self.enable()
        read = self.engine._robot.read_calibration_observation

        def clipped_read():
            observation = read()
            observation["clipped_joints"] = (SHOULDER,)
            return observation

        with patch.object(self.engine._robot, "read_calibration_observation", side_effect=clipped_read):
            for _ in range(12):
                self.tick()
        self.assertIsNone(self.engine._companion_body_reference)
        self.assertIsNone(self.engine._companion_client)
        self.assertFalse(self.f.writes)

    def test_metadata_change_prevents_body_capture(self):
        self.enable()
        self.engine.config = replace(self.engine.config, camera=replace(
            self.engine.config.camera, flip_horizontal=not self.engine.config.camera.flip_horizontal))
        for _ in range(12):
            self.tick()
        self.assertIsNone(self.engine._companion_body_reference)
        self.assertFalse(self.f.writes)

    def test_voice_completion_and_cancellation_do_not_rebase_body_entry(self):
        self.warm()
        entry = dict(self.engine._companion_body_reference)
        self.engine._start_agent_plan([{"name": "open_gripper", "arguments": {}}],
                                      client_id=self.f.client_id, submitted_epoch=self.engine._epoch)
        for _ in range(120):
            self.agent_tick()
            if self.engine._agent_plan is None:
                break
        self.assertIsNone(self.engine._agent_plan)
        for _ in range(12):
            self.tick()
        self.assertEqual(self.engine._companion_body_reference, entry)
        self.engine._start_agent_plan([{"name": "close_gripper", "arguments": {}}],
                                      client_id=self.f.client_id, submitted_epoch=self.engine._epoch)
        self.engine._cancel_agent_plan_locked("test voice cancelled")
        self.engine._hold_agent_if_pending()
        for _ in range(12):
            self.tick()
        self.assertEqual(self.engine._companion_body_reference, entry)
        self.engine.disarm("operator STOP")
        self.assertIsNone(self.engine._companion_body_reference)
        for _ in range(12):
            self.tick()
        self.assertIsNone(self.engine._companion_body_reference)
        self.assertIsNone(self.engine._agent_plan)

    def test_new_explicit_start_replaces_entry_only_after_new_encoder_read(self):
        self.warm()
        entry = dict(self.engine._companion_body_reference)
        self.f.positions[SHOULDER] = entry[SHOULDER] + 2.0
        self.f.positions[ELBOW] = entry[ELBOW] - 2.0 * 1.05 / 1.02
        self.enable()
        self.assertIsNone(self.engine._companion_body_reference)
        for _ in range(12):
            self.tick()
        self.assertAlmostEqual(self.engine._companion_body_reference[SHOULDER], entry[SHOULDER] + 2.0)
        captured = dict(self.engine._companion_body_reference)
        self.engine._stop_companion_motion_locked(reset=True)
        self.engine._hold_agent_if_pending()
        for _ in range(12):
            self.tick()
        self.assertEqual(self.engine._companion_body_reference, captured)

    def test_tiny_capped_body_boundary_keeps_yaw_and_holds_only_body_once(self):
        from test_body_recovery import observation
        self.warm()
        self.engine._robot.read_body_feedback_observation = lambda **_: observation(
            self.f.positions, self.f.positions, self.f.clock)
        entry = dict(self.engine._companion_body_reference)
        caps = {joint.removesuffix(".pos"): 6.0 for joint in self.f.positions}
        caps["elbow_flex"] = 1.0
        self.engine.config = replace(self.engine.config, robot=replace(
            self.engine.config.robot, max_relative_target=caps))
        self.f.positions.update({SHOULDER: 5.0, ELBOW: 0.0})
        targets = {YAW: self.f.positions[YAW], SHOULDER: 8.0, ELBOW: -8.0 * 1.05 / 1.02}
        first_write, first_hold = len(self.f.writes), len(self.f.hold_joints)
        with patch.object(self.engine._companion_motion, "step", return_value=targets):
            for _ in range(3):
                self.tick()
                self.assertEqual(self.engine._companion_state, "moving")
        commands = self.f.writes[first_write:]
        body = [command for command in commands if {SHOULDER, ELBOW} & set(command)]
        self.assertEqual(body, [{SHOULDER: 5.0, ELBOW: 0.0}])
        commands = [command for command in commands if command not in body]
        self.assertEqual(len(commands), 3)
        self.assertTrue(all(YAW in command and SHOULDER not in command and ELBOW not in command
                            for command in commands))
        self.assertEqual(self.f.hold_joints[first_hold:], [])
        self.assertEqual(self.engine._companion_body_reference, entry)

    def test_global_pose_failure_during_write_cannot_degrade_to_yaw_only(self):
        self.warm()
        send = self.engine._robot.send_agent_targets
        count = len(self.f.writes)

        def global_pose_changes_during_read(*args, **kwargs):
            self.f.positions[SHOULDER] = 25.01
            return send(*args, **kwargs)

        with patch.object(self.engine._robot, "send_agent_targets", side_effect=global_pose_changes_during_read):
            self.tick()
        self.assertEqual(len(self.f.writes), count)
        self.assertEqual(self.engine._companion_write_rejection, "gaze_pose_margin")
        self.assertTrue(self.engine._agent_raw_hold_pending)

    def test_local_body_failure_during_write_holds_body_then_continues_yaw(self):
        from test_body_recovery import observation
        self.warm()
        self.engine._robot.read_body_feedback_observation = lambda **_: observation(
            self.f.positions, self.f.positions, self.f.clock)
        entry = dict(self.engine._companion_body_reference)
        send = self.engine._robot.send_agent_targets
        count, first_hold = len(self.f.writes), len(self.f.hold_joints)
        changed = [False]

        def local_pose_changes_during_read(*args, **kwargs):
            if not changed[0]:
                changed[0] = True
                self.f.positions[SHOULDER] = entry[SHOULDER] + 13.0
                self.f.positions[ELBOW] = entry[ELBOW] - 13.0 * 1.05 / 1.02
            return send(*args, **kwargs)

        with patch.object(self.engine._robot, "send_agent_targets", side_effect=local_pose_changes_during_read):
            self.tick()
            self.assertEqual(self.f.writes[count:], [{SHOULDER: self.f.positions[SHOULDER],
                                                     ELBOW: self.f.positions[ELBOW]}])
            self.tick()
            self.tick()
        commands = self.f.writes[count:]
        commands = [command for command in commands if not {SHOULDER, ELBOW} & set(command)]
        self.assertEqual(len(commands), 2)
        self.assertTrue(all(YAW in command and SHOULDER not in command and ELBOW not in command
                            for command in commands))
        self.assertEqual(self.f.hold_joints[first_hold:], [])
        self.assertEqual(self.engine._companion_body_reference, entry)

    def test_pose_margin_off_or_unknown_power_never_reenergizes_body_on_following_tick(self):
        from test_body_recovery import BODY, observation
        self.warm()
        entry = dict(self.engine._companion_body_reference)
        self.f.positions.update({SHOULDER: entry[SHOULDER] + 13.0,
                                 ELBOW: entry[ELBOW] - 13.0 * 1.05 / 1.02})
        for proof in ("off", "unknown"):
            with self.subTest(proof=proof):
                self.engine._companion_write_rejection = None
                def read(**_):
                    value = observation(self.f.positions, self.f.positions, self.f.clock)
                    if proof == "unknown":
                        value.pop("motor_feedback")
                    else:
                        for joint in BODY:
                            value["motor_feedback"][joint]["torque_enabled"] = False
                    return value
                self.engine._robot.read_body_feedback_observation = read
                count, first_hold = len(self.f.writes), len(self.f.hold_joints)
                with self.assertLogs("so101_human_follow.control", level="INFO") as logs:
                    self.tick(); self.tick()
                self.assertIn('"event":"body_hold_skipped"', "\n".join(logs.output))
                self.assertTrue(all(not set(BODY) & set(w) for w in self.f.writes[count:]))
                self.assertEqual(self.f.hold_joints[first_hold:], [])

    def test_pose_changes_in_final_write_gate_and_torque_off_never_write_a_body_hold(self):
        from test_body_recovery import BODY, observation
        self.warm()
        entry = dict(self.engine._companion_body_reference)
        def read(**_):
            value = observation(self.f.positions, self.f.positions, self.f.clock)
            for joint in BODY:
                value["motor_feedback"][joint]["torque_enabled"] = False
            return value
        self.engine._robot.read_body_feedback_observation = read
        send = self.engine._robot.send_agent_targets
        first = [True]
        def drift_before_gate(*args, **kwargs):
            if first[0]:
                first[0] = False
                self.f.positions[SHOULDER] = entry[SHOULDER] + 13.0
                self.f.positions[ELBOW] = entry[ELBOW] - 13.0 * 1.05 / 1.02
            return send(*args, **kwargs)
        count, holds = len(self.f.writes), len(self.f.hold_joints)
        with patch.object(self.engine._robot, "send_agent_targets", side_effect=drift_before_gate):
            with self.assertLogs("so101_human_follow.control", level="INFO") as logs:
                self.tick(); self.tick(); self.tick()
        self.assertIn('"event":"body_hold_skipped"', "\n".join(logs.output))
        self.assertTrue(all(not set(BODY) & set(w) for w in self.f.writes[count:]))
        self.assertEqual(self.f.hold_joints[holds:], [])


if __name__ == "__main__":
    unittest.main()
