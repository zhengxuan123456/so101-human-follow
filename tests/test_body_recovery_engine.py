import copy
import unittest
from unittest.mock import patch

import test_companion_baseline_engine as fixture
from test_body_recovery import observation
from so101_human_follow.body_recovery import BODY
from so101_human_follow.web_engine import ControlCommand, ControlError


class BodyRecoveryEngineTest(unittest.TestCase):
    def setUp(self):
        self.b = fixture.CompanionBaselineEngineTest()
        self.b.setUp()
        self.addCleanup(self.b.doCleanups)
        self.engine = self.b.engine
        self.b.enable()
        for _ in range(12): self.b.tick(distance="SAFE", attention="verified")
        self.goals = {j: self.b.f.positions[j] for j in BODY}
        m, now = self.engine._body_monitor, self.b.f.clock
        m.reset()
        pending = {j: self.b.f.positions[j] + (2.5 if i == 0 else -2.5) for i, j in enumerate(BODY)}
        m.update(now - 3.1, self.b.f.positions, pending)
        self.engine._body_feedback = m.update(now, self.b.f.positions, pending)
        self.engine._body_fault_diagnostics = {"original_fault": "retained"}
        self.reads = 0
        def read(**kwargs):
            self.reads += 1
            result = observation(self.b.f.positions, self.goals, self.b.f.clock)
            result["positions"] = dict(self.b.f.positions)
            return result
        self.engine._robot.read_body_feedback_observation = read
        original = self.engine._robot.send_agent_targets
        def send(*args, **kwargs):
            result = original(*args, **kwargs)
            self.goals.update({j: result[0][j] for j in BODY})
            return result
        self.engine._robot.send_agent_targets = send

    def begin(self):
        epoch = self.engine._epoch
        return self.engine._begin_body_recovery(ControlCommand("companion_body_recovery",
            {"expected_epoch": epoch}, client_id=self.b.f.client_id, submitted_epoch=epoch))

    def tick(self):
        self.b.f.clock += .1
        self.engine.heartbeat(self.b.f.client_id)
        self.b.frame(distance="SAFE", attention="verified")
        return self.engine._poll_body_recovery(self.b.f.clock)

    def test_public_request_is_queued_and_does_not_read_or_clear_fault(self):
        def submit(name, payload, **kwargs):
            self.assertEqual(name, "companion_body_recovery")
            self.assertTrue(self.engine._body_recovery_view_locked()["active"])
            self.assertEqual(self.reads, 0)
            self.assertEqual(self.engine._body_feedback["state"], "stalled")
            return self.engine._execute_command(ControlCommand(name, payload,
                client_id=kwargs["client_id"], submitted_epoch=self.engine._epoch))
        with patch.object(self.engine, "submit", side_effect=submit):
            result = self.engine.request_companion_body_recovery(client_id=self.b.f.client_id,
                expected_epoch=self.engine._epoch)
        self.assertTrue(result["ok"])
        self.assertEqual(self.reads, 0)
        self.assertEqual(self.engine._body_feedback["state"], "stalled")

    def test_verified_round_trip_clears_only_current_fault_and_preserves_first_evidence(self):
        self.begin()
        for _ in range(85):
            self.tick()
            if self.engine._body_recovery_context is None: break
        self.assertEqual(self.engine._body_recovery_status["state"], "complete",
                         self.engine._body_recovery_status)
        self.assertNotEqual(self.engine._body_feedback["state"], "stalled")
        self.assertEqual(self.engine._body_fault_diagnostics, {"original_fault": "retained"})
        self.assertIsNone(self.engine._companion_motion)

    def test_missing_hardware_proof_cannot_clear_fault_or_generate_a_probe(self):
        self.begin()
        self.engine._robot.read_body_feedback_observation = lambda **_: {"positions": dict(self.b.f.positions)}
        before = len(self.b.f.writes)
        self.tick()
        self.assertEqual(self.engine._body_recovery_status["state"], "failed")
        self.assertEqual(self.engine._body_feedback["state"], "stalled")
        self.assertEqual(len(self.b.f.writes), before)

    def test_stop_during_the_read_cancels_without_writing_or_clearing(self):
        self.begin()
        reader = self.engine._robot.read_body_feedback_observation
        def stop(**kwargs):
            value = reader(**kwargs)
            self.engine.disarm("test STOP")
            self.stop_hold = (self.engine._agent_hold_pending, self.engine._agent_pending_hold_joints)
            return value
        self.engine._robot.read_body_feedback_observation = stop
        before = len(self.b.f.writes)
        self.tick()
        self.assertEqual(self.engine._body_recovery_status["state"], "cancelled")
        self.assertEqual(self.engine._body_feedback["state"], "stalled")
        self.assertEqual(len(self.b.f.writes), before)
        self.assertEqual((self.engine._agent_hold_pending, self.engine._agent_pending_hold_joints), self.stop_hold)

    def test_priority_preemption_and_stale_epoch_preserve_fault(self):
        with self.assertRaises(ControlError):
            self.engine.request_companion_body_recovery(client_id=self.b.f.client_id,
                expected_epoch=self.engine._epoch - 1)
        self.begin()
        self.engine._user_interaction_pending = lambda: True
        before = self.reads
        self.tick()
        self.assertEqual(self.reads, before)
        self.assertEqual(self.engine._body_recovery_status["state"], "cancelled")
        self.assertEqual(self.engine._body_feedback["state"], "stalled")

    def test_new_agent_owner_is_never_held_by_the_previous_recovery(self):
        self.begin()
        new_plan = object()
        self.engine._agent_plan = new_plan
        self.engine._epoch += 1
        before = len(self.b.f.writes)
        self.tick()
        self.assertEqual(self.engine._body_recovery_status["state"], "cancelled")
        self.assertIs(self.engine._agent_plan, new_plan)
        self.assertFalse(self.engine._agent_hold_pending)
        self.assertEqual(len(self.b.f.writes), before)

    def test_recovery_lead_respects_the_lower_configured_pair_cap(self):
        caps = self.engine.config.robot.max_relative_target
        if not isinstance(caps, dict):
            self.skipTest("fixture must expose per-joint relative caps")
        caps["shoulder_lift"] = 1.0
        caps["elbow_flex"] = 1.5
        self.begin()
        self.assertEqual(self.engine._body_recovery.max_lead, 1.0)

    def test_failed_initial_power_proof_never_queues_a_goal_hold_on_the_next_tick(self):
        for fault in ("torque", "status", "missing"):
            with self.subTest(fault=fault):
                self.begin()
                normal = self.engine._robot.read_body_feedback_observation
                def bad(**kwargs):
                    value = normal(**kwargs)
                    if fault == "torque": value["motor_feedback"][BODY[0]]["torque_enabled"] = False
                    elif fault == "status": value["motor_diagnostics"][BODY[0]]["status_raw"] = 4
                    else: value.pop("motor_feedback")
                    return value
                self.engine._robot.read_body_feedback_observation = bad
                before = len(self.b.f.writes)
                self.tick()
                self.engine._hold_agent_if_pending()
                self.assertFalse(self.engine._agent_hold_pending)
                self.assertEqual(len(self.b.f.writes), before)
                self.assertEqual(self.engine._body_feedback["state"], "stalled")
                self.engine._robot.read_body_feedback_observation = normal

    def test_mid_probe_off_alarm_or_missing_proof_is_not_reenergized_by_a_goal_hold(self):
        reader = self.engine._robot.read_body_feedback_observation
        for fault in ("off", "alarm", "missing"):
            with self.subTest(fault=fault):
                self.begin(); self.tick(); self.tick()
                def bad(**kwargs):
                    value = reader(**kwargs)
                    if fault == "off": value["motor_feedback"][BODY[0]]["torque_enabled"] = False
                    elif fault == "alarm": value["motor_diagnostics"][BODY[0]]["status_raw"] = 4
                    else: value.pop("motor_feedback")
                    return value
                self.engine._robot.read_body_feedback_observation = bad
                before = len(self.b.f.writes)
                self.tick()
                self.engine._hold_agent_if_pending()
                self.assertEqual(len(self.b.f.writes), before)
                self.assertEqual(self.engine._body_feedback["state"], "stalled")
                for _ in range(2):
                    self.b.tick(distance="SAFE", attention="verified")
                self.assertTrue(all(not set(BODY) & set(w) for w in self.b.f.writes[before:]))
                self.assertFalse(self.engine._agent_hold_pending)
                self.assertFalse(self.engine._body_hold_pending)
                self.engine._robot.read_body_feedback_observation = reader

    def test_fresh_initial_proof_is_consumed_once_and_first_tick_cannot_issue_a_goal(self):
        self.begin()
        before = len(self.b.f.writes)
        self.tick()
        self.assertEqual(self.reads, 1)
        self.assertEqual(len(self.b.f.writes), before)
        self.assertEqual(self.engine._body_recovery.phase, "outbound")
        self.tick()
        self.assertGreater(len(self.b.f.writes), before)

    def test_replayed_prewrite_proof_cannot_authorize_failure_hold(self):
        self.begin(); self.tick(); self.tick()
        sample = observation(self.b.f.positions, self.goals,
                             self.engine._body_recovery.last_valid_proof_at)
        sample["positions"] = dict(self.b.f.positions)
        self.engine._robot.read_body_feedback_observation = lambda **_: sample
        before = len(self.b.f.writes)
        self.tick()
        self.assertEqual(self.engine._body_recovery_status["state"], "failed")
        self.assertEqual(self.engine._body_feedback["state"], "stalled")
        self.assertEqual(len(self.b.f.writes), before)
        self.assertFalse(self.engine._agent_hold_pending)

    def assert_preemption_after_probe_cannot_issue_old_hold(self, change):
        self.begin(); self.tick(); self.tick()
        self.assertTrue(self.engine._body_recovery_context["may_have_written"])
        self.assertTrue(self.engine._body_recovery_context["hold_allowed"])
        before = len(self.b.f.writes)
        change()
        self.tick()
        self.engine._hold_agent_if_pending()
        self.assertEqual(self.engine._body_recovery_status["state"], "cancelled")
        self.assertEqual(self.engine._body_feedback["state"], "stalled")
        self.assertEqual(len(self.b.f.writes), before)
        self.assertEqual(self.engine._body_fault_diagnostics, {"original_fault": "retained"})

    def test_pending_text_or_voice_preemption_never_sends_a_previous_recovery_hold(self):
        self.assert_preemption_after_probe_cannot_issue_old_hold(
            lambda: setattr(self.engine, "_user_interaction_pending", lambda: True))

    def test_camera_session_change_never_sends_a_previous_recovery_hold(self):
        self.assert_preemption_after_probe_cannot_issue_old_hold(
            lambda: setattr(self.engine, "_camera_session", self.engine._camera_session + 1))

    def test_face_identity_change_never_sends_a_previous_recovery_hold(self):
        self.assert_preemption_after_probe_cannot_issue_old_hold(
            lambda: setattr(self.b.f, "target_id", "new-person"))

    def test_first_fault_hold_skips_the_disabled_axis_and_preserves_fault(self):
        reader = self.engine._robot.read_body_feedback_observation
        def shoulder_off(**kwargs):
            value = reader(**kwargs)
            value["motor_feedback"][BODY[0]]["torque_enabled"] = False
            return value
        self.engine._robot.read_body_feedback_observation = shoulder_off
        self.engine._body_hold_pending = True
        self.b.f.clock += .1
        self.engine.heartbeat(self.b.f.client_id)
        self.b.frame(distance="SAFE", attention="verified")
        before = len(self.b.f.writes)
        self.engine._poll_companion(self.b.f.clock)
        writes = self.b.f.writes[before:]
        self.assertTrue(writes)
        self.assertTrue(all(BODY[0] not in w for w in writes))
        self.assertTrue(any(BODY[1] in w for w in writes))
        self.assertEqual(self.engine._body_feedback["state"], "stalled")


if __name__ == "__main__": unittest.main()
