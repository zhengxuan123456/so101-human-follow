"""Companion runtime checks with fake capture/serial clocks and no hardware."""
import unittest
from dataclasses import replace
from unittest.mock import patch

import test_gaze_integration as fixture
from so101_human_follow.agent_actions import VisualProximity
from so101_human_follow.gaze_controller import GazeCalibration, GazeResult, ImageGazeController


YAW, PITCH = fixture.YAW, fixture.PITCH


class CompanionRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.f = fixture.GazeIntegrationTest()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.engine = self.f.engine
        calibration = GazeCalibration(self.f.matrix[:, :1], self.f.positions,
                                      self.engine._gaze_metadata_locked(), mode="horizontal")
        self.engine._gaze_calibration = calibration
        self.engine._gaze_controller = ImageGazeController(calibration)
        self.engine._gaze_state = "ready"
        self.engine._save_gaze_calibration(calibration)

    def enable(self, search=False):
        return self.engine.set_companion(
            client_id=self.f.client_id, enabled=True, allow_unoccupied_idle=search,
            expected_epoch=self.engine._epoch,
        )

    def moving(self):
        self.enable()
        for _ in range(45):
            self.f.tick()
            if self.f.writes:
                return
        self.fail(self.engine._companion_reason)

    def test_start_stop_and_state_changes_are_logged_without_client_identifier(self):
        with self.assertLogs("so101_human_follow.control", level="INFO") as logged:
            self.enable()
            self.engine._log_companion_state_locked()
            self.engine._log_companion_state_locked()
            self.engine.set_companion(client_id=self.f.client_id, enabled=False, allow_unoccupied_idle=False,
                                      expected_epoch=self.engine._epoch)
        lines = [item.getMessage() for item in logged.records]
        self.assertTrue(any("companion enabled" in line for line in lines))
        self.assertTrue(any("companion disabled" in line for line in lines))
        self.assertEqual(sum("companion state |" in line for line in lines), 2)
        self.assertNotIn(self.f.client_id, "\n".join(lines))

    def test_cached_companion_status_does_not_renew_lease_or_read_serial(self):
        self.enable()
        heartbeat, epoch = self.engine._operator_heartbeat, self.engine._epoch
        with patch.object(self.engine, "heartbeat", side_effect=AssertionError("heartbeat called")), \
                patch.object(self.engine, "disarm", side_effect=AssertionError("disarm called")), \
                patch.object(self.engine._robot, "read_calibration_observation", side_effect=AssertionError("serial read")):
            status = self.engine.companion_status()
        self.assertTrue(status["companion"]["enabled"])
        self.assertTrue(status["lease_active"])
        self.assertTrue(status["robot_connected"])
        self.assertEqual((self.engine._operator_heartbeat, self.engine._epoch), (heartbeat, epoch))
        self.assertNotIn(self.f.client_id, repr(status))

    def test_new_capture_arriving_during_slow_read_is_used_with_the_actual_current_clock(self):
        self.moving()
        original = self.engine._robot.read_calibration_observation
        writes = len(self.f.writes)

        def delayed():
            observation = original()
            self.f.clock += 0.30
            self.f.frame()
            return observation

        with patch.object(self.engine._robot, "read_calibration_observation", side_effect=delayed), \
                patch.object(self.engine._gaze_controller, "update", wraps=self.engine._gaze_controller.update) as update:
            self.f.tick()
        self.assertGreater(len(self.f.writes), writes)
        self.assertIsNotNone(self.engine._companion_client)
        self.assertEqual(self.engine._gaze_controller._last_frame, self.engine._companion_frame_at)
        self.assertEqual(update.call_args.args[3], self.f.clock)

    def test_slow_read_without_new_capture_cannot_send_a_goal(self):
        self.moving()
        original = self.engine._robot.read_calibration_observation
        writes = len(self.f.writes)

        def delayed():
            observation = original()
            self.f.clock += 0.30
            return observation

        with patch.object(self.engine._robot, "read_calibration_observation", side_effect=delayed):
            self.f.tick()
        self.assertEqual(len(self.f.writes), writes)
        self.assertEqual(self.engine._companion_write_rejection, "target_changed_during_read")
        self.assertTrue(self.engine._agent_raw_hold_pending)

    def test_stop_or_epoch_change_during_read_cannot_send_a_goal(self):
        self.moving()
        original = self.engine._robot.read_calibration_observation
        writes = len(self.f.writes)

        def changed():
            observation = original()
            self.engine._epoch += 1
            return observation

        with patch.object(self.engine._robot, "read_calibration_observation", side_effect=changed):
            self.f.tick()
        self.assertEqual(len(self.f.writes), writes)
        self.assertEqual(self.engine._companion_write_rejection, "control_changed_during_read")

    def test_before_write_uses_original_calculation_frame_even_if_a_new_capture_arrives(self):
        self.moving()
        original = self.engine._robot.send_agent_targets
        writes = len(self.f.writes)

        def delayed(*args, **kwargs):
            self.f.clock += 0.30
            self.f.frame()
            return original(*args, **kwargs)

        with patch.object(self.engine._robot, "send_agent_targets", side_effect=delayed):
            self.f.tick()
        self.assertEqual(len(self.f.writes), writes)
        self.assertEqual(self.engine._companion_write_rejection, "used_frame_stale")

    def test_before_write_stop_is_logged_and_no_goal_is_sent(self):
        self.moving()
        original = self.engine._robot.send_agent_targets
        writes = len(self.f.writes)

        def stopped(*args, **kwargs):
            self.engine._motion_stop.set()
            return original(*args, **kwargs)

        with self.assertLogs("so101_human_follow.control", level="WARNING") as logged, \
                patch.object(self.engine._robot, "send_agent_targets", side_effect=stopped):
            self.f.tick()
        self.assertEqual(len(self.f.writes), writes)
        self.assertTrue(any("cause=control_changed_before_write" in line for line in logged.output))

    def missing_face(self, *, confirming=False):
        self.f.clock += 0.20
        self.engine.heartbeat(self.f.client_id)
        self.f.frame(missing=True)
        self.engine._detection = replace(self.engine._detection, people_count=1, reason="body visible",
                                         head_state="confirming" if confirming else "searching")
        self.engine._visual_proximity = VisualProximity("SAFE", "fake distance checked")

    def test_horizontal_body_without_face_can_search_only_when_explicitly_enabled(self):
        self.enable(search=True)
        self.missing_face()
        self.assertEqual(self.engine._companion_view_locked(self.f.clock)[0], "searching")
        self.engine._companion_allow_search = False
        self.assertEqual(self.engine._companion_view_locked(self.f.clock)[0], "waiting_face")
        self.engine._companion_allow_search = True
        self.missing_face(confirming=True)
        self.assertEqual(self.engine._companion_view_locked(self.f.clock)[0], "waiting_face")

    def test_horizontal_search_stops_at_the_existing_eight_second_deadline(self):
        self.enable(search=True)
        for _ in range(46):
            self.missing_face()
            self.engine._hold_agent_if_pending()
            self.engine._poll_companion(self.f.clock)
        self.assertEqual(self.engine._companion_state, "search_timeout")
        self.assertTrue(self.f.writes)
        self.assertTrue(all(set(command) == {YAW} for command in self.f.writes))

    def test_locked_encoder_does_not_allow_runtime_goals_to_wind_up_past_one_unit(self):
        actual = dict(self.f.positions)

        def locked(targets, active, fixed, *, before_write, **kwargs):
            if before_write(actual):
                self.f.writes.append(dict(targets))
            sent = {**actual, **targets}
            return sent, dict(actual)

        self.engine._robot.send_agent_targets = locked
        self.enable()
        for _ in range(65):
            self.f.tick()
        self.assertTrue(self.f.writes)
        self.assertTrue(all(set(command) == {YAW} for command in self.f.writes))
        self.assertLessEqual(max(abs(command[YAW] - actual[YAW]) for command in self.f.writes), 1.000001)

    def test_relative_limit_preserves_calibration_and_requires_manual_restart(self):
        self.moving()
        calibration = self.engine._gaze_calibration
        saved = self.f.gaze_path.read_bytes()
        motion = self.engine._companion_motion
        original = motion.step

        def reaches_limit(*args, **kwargs):
            targets = original(*args, **kwargs)
            motion._gaze_limit_reason = "底座已达到本次跟随的相对范围"
            return targets

        with patch.object(motion, "step", side_effect=reaches_limit):
            self.f.tick()
        self.assertIsNone(self.engine._companion_client)
        self.assertEqual(self.engine._companion_state, "range_blocked")
        self.assertIs(self.engine._gaze_calibration, calibration)
        self.assertTrue(self.engine._gaze_ready_locked())
        self.assertEqual(self.f.gaze_path.read_bytes(), saved)
        writes = len(self.f.writes)
        for _ in range(8):
            self.f.tick()
        self.assertEqual(len(self.f.writes), writes)
        self.assertTrue(all(PITCH not in command for command in self.f.writes))

    def check_soft_runtime_fault_preserves_calibration(self, code):
        self.moving()
        calibration = self.engine._gaze_calibration
        controller = self.engine._gaze_controller
        saved, writes = self.f.gaze_path.read_bytes(), len(self.f.writes)
        controller._fault, controller._fault_code = ("fault", "fake runtime fault"), code
        result = GazeResult((0.0, 0.0), "fault", "fake runtime fault", fault_code=code)
        with patch.object(controller, "update", return_value=result):
            self.f.tick()
        self.assertIsNone(self.engine._companion_client)
        self.assertEqual(self.engine._gaze_state, "holding")
        self.assertEqual(self.engine._gaze_fault_code, code)
        self.assertTrue(self.engine._gaze_ready_locked())
        self.assertIs(self.engine._gaze_calibration, calibration)
        self.assertEqual(self.f.gaze_path.read_bytes(), saved)
        self.assertEqual(len(self.f.writes), writes)
        for _ in range(5):
            self.f.tick()
        self.assertEqual(len(self.f.writes), writes)
        self.assertIsNotNone(controller._fault)
        with patch.object(controller, "reset_feedback", wraps=controller.reset_feedback) as reset:
            self.enable()
        self.assertTrue(any(call.kwargs.get("clear_fault") is True for call in reset.call_args_list))
        self.assertIsNone(controller._fault)
        self.assertIsNone(self.engine._gaze_fault_code)
        self.engine.disarm("test STOP after explicit re-enable")
        for _ in range(5):
            self.f.tick()
        self.assertIsNone(self.engine._companion_client)
        self.assertEqual(len(self.f.writes), writes)

    def test_stalled_runtime_fault_preserves_calibration_and_only_explicit_enable_can_reset_it(self):
        self.check_soft_runtime_fault_preserves_calibration("stalled")

    def test_nonconverging_runtime_fault_preserves_calibration_and_only_explicit_enable_can_reset_it(self):
        self.check_soft_runtime_fault_preserves_calibration("not_converging")

    def test_confirmed_divergence_keeps_the_stricter_calibration_invalidation(self):
        self.moving()
        result = GazeResult((0.0, 0.0), "fault", "confirmed opposite response", fault_code="diverging")
        with patch.object(self.engine._gaze_controller, "update", return_value=result):
            self.f.tick()
        self.assertIn(b'"invalidated": true', self.f.gaze_path.read_bytes())
        self.assertFalse(self.engine._gaze_ready_locked())

    def test_unresolved_target_observation_holds_without_new_targets_and_preserves_calibration(self):
        self.moving()
        calibration, writes = self.engine._gaze_calibration, len(self.f.writes)
        result = GazeResult((0.0, 0.0), "observing_target",
                            "Target motion remains unverified; hold and restart following to recheck.")
        with patch.object(self.engine._gaze_controller, "update", return_value=result):
            for _ in range(3):
                self.f.tick()
        self.assertEqual(len(self.f.writes), writes)
        self.assertIs(self.engine._gaze_calibration, calibration)
        self.assertTrue(self.engine._gaze_ready_locked())
        self.assertEqual(self.engine._gaze_fault_code, "target_observation_unresolved")
        self.assertIn("继续观察", self.engine._companion_reason)


if __name__ == "__main__":
    unittest.main()
