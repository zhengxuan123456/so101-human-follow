"""Accepted endpoint supervision on the existing fake serial owner; no hardware.

The trajectory's planning feedback is controlled at its seam here. Its motion
math is covered separately; these checks exercise the real engine's adapter
gate, write acknowledgement, priority handling and next-tick monitor contract.
"""
from contextlib import contextmanager
from copy import deepcopy
from unittest.mock import patch

from test_companion_hand_engine import _CompanionEngineFixture, SHOULDER, ELBOW
from test_body_recovery import observation as hardware_observation

BODY = (SHOULDER, ELBOW)
RATIO = 1.05 / 1.02


class BodyNominalEngineTest(_CompanionEngineFixture):
    def setUp(self):
        super().setUp()
        self.warm()

    @contextmanager
    def endpoint_proposal(self, nominal, *, reason="endpoint_feedback", close_hardware=False):
        motion = self.engine._companion_motion
        original = motion.step
        def proposal(*args, **kwargs):
            targets = original(*args, **kwargs)
            pending = motion._pending_expression_write
            self.assertIsNotNone(pending, "a planned endpoint still needs the real SDK acknowledgement")
            pending["feedback"].update(nominal_targets=dict(nominal), waiting_reason=reason)
            if close_hardware:
                # Emulate an acknowledged compensated endpoint whose hardware
                # Goal is already close, while its nominal pose is unfinished.
                targets.update({SHOULDER: self.f.positions[SHOULDER] + .01,
                                ELBOW: self.f.positions[ELBOW] - .01 * RATIO})
                pending["targets"] = {joint: targets[joint] for joint in BODY}
            return targets
        with patch.object(motion, "step", side_effect=proposal):
            yield motion

    def nominal(self, amount=1.0):
        return {SHOULDER: self.f.positions[SHOULDER] + amount,
                ELBOW: self.f.positions[ELBOW] - amount * RATIO}

    def accept_endpoint(self):
        nominal = self.nominal()
        with self.endpoint_proposal(nominal):
            self.tick()
        self.assertEqual(self.engine._body_last_nominal_targets, nominal)
        return nominal

    def test_only_complete_acknowledged_endpoint_submits_nominal_reference(self):
        nominal = self.nominal()
        with self.endpoint_proposal(nominal, reason=None):
            self.tick()
        self.assertEqual(self.engine._body_last_nominal_targets, {})
        with self.endpoint_proposal(nominal):
            self.tick()
        self.assertEqual(self.engine._body_last_nominal_targets, nominal)
        self.assertEqual(set(self.engine._body_last_targets), set(BODY))

    def test_rejected_write_preserves_previous_endpoint_and_never_commits_candidate(self):
        previous = self.accept_endpoint()
        candidate = self.nominal(1.4)
        before = len(self.f.writes)
        # The adapter returns observations after refusal, without executing the
        # before_write hook. Such a return is not an SDK acknowledgement.
        with self.endpoint_proposal(candidate), patch.object(self.engine._robot, "send_agent_targets",
                side_effect=lambda *a, **kw: (dict(self.f.positions), dict(self.f.positions))):
            self.tick()
        self.assertEqual(len(self.f.writes), before)
        self.assertEqual(self.engine._body_last_nominal_targets, previous)
        self.assertNotEqual(previous, candidate)

    def test_sdk_clamp_writes_actual_goal_but_discards_unaccepted_nominal_reference(self):
        self.accept_endpoint()
        candidate = self.nominal(1.4)
        send = self.engine._robot.send_agent_targets
        def clamp(*args, **kwargs):
            sent, measured = send(*args, **kwargs)
            sent = dict(sent)
            sent[SHOULDER] -= .01
            self.f.positions[SHOULDER] = sent[SHOULDER]
            return sent, measured
        with self.endpoint_proposal(candidate), patch.object(self.engine._robot, "send_agent_targets", side_effect=clamp):
            self.tick()
        self.assertEqual(self.engine._body_last_nominal_targets, {})
        self.assertAlmostEqual(self.engine._body_last_targets[SHOULDER], self.f.positions[SHOULDER])
        self.assertFalse(self.engine._companion_motion.trajectory_feedback["write_accepted"])

    def body_power_proof(self, powered=BODY):
        def read(**_):
            goals = {joint: self.engine._body_last_targets.get(joint, self.f.positions[joint]) for joint in BODY}
            value = hardware_observation(self.f.positions, goals, self.f.clock)
            for joint in BODY:
                value["motor_feedback"][joint]["torque_enabled"] = joint in powered
            return value
        self.engine._robot.read_body_feedback_observation = read

    def drift_outside_body_envelope(self):
        self.f.positions[SHOULDER] += 13.0
        self.f.positions[ELBOW] -= 13.0 * RATIO

    def test_filtered_body_with_actual_powered_hold_clears_replaced_references(self):
        self.accept_endpoint()
        candidate = self.nominal(1.4)
        self.body_power_proof()
        self.drift_outside_body_envelope()
        held = {joint: self.f.positions[joint] for joint in BODY}
        before = len(self.f.writes)
        with self.endpoint_proposal(candidate):
            self.tick()
        body_writes = [write for write in self.f.writes[before:] if set(BODY) & set(write)]
        self.assertEqual(body_writes, [held])
        self.assertEqual(self.engine._body_last_nominal_targets, {})
        self.assertEqual(self.engine._body_last_targets, {})
        self.assertNotEqual(self.engine._body_last_nominal_targets, candidate)

    def test_filtered_body_without_hold_retains_previous_ack_for_next_tick_supervision(self):
        previous = self.accept_endpoint()
        hardware = dict(self.engine._body_last_targets)
        candidate = self.nominal(1.4)
        self.drift_outside_body_envelope()
        before = len(self.f.writes)
        with self.endpoint_proposal(candidate):
            self.tick()
        self.assertEqual(self.engine._body_last_targets, hardware)
        self.assertEqual(self.engine._body_last_nominal_targets, previous)
        self.assertTrue(all(not set(BODY) & set(write) for write in self.f.writes[before:]))
        with patch.object(self.engine._body_monitor, "update", wraps=self.engine._body_monitor.update) as monitor:
            self.tick()
        active = [call for call in monitor.call_args_list if len(call.args) >= 3 and call.args[2]]
        self.assertTrue(active)
        self.assertEqual(active[0].args[2], hardware)
        self.assertEqual(active[0].kwargs["nominal_targets"], previous)

    def test_partial_powered_hold_preserves_off_partner_ack_and_nominal_supervision(self):
        previous = self.accept_endpoint()
        hardware = dict(self.engine._body_last_targets)
        candidate = self.nominal(1.4)
        self.body_power_proof(powered=(SHOULDER,))
        self.drift_outside_body_envelope()
        held = self.f.positions[SHOULDER]
        before = len(self.f.writes)
        with self.endpoint_proposal(candidate):
            self.tick()
        body_writes = [write for write in self.f.writes[before:] if set(BODY) & set(write)]
        self.assertEqual(body_writes, [{SHOULDER: held}])
        self.assertEqual(self.engine._body_last_targets, {ELBOW: hardware[ELBOW]})
        self.assertEqual(self.engine._body_last_nominal_targets, {ELBOW: previous[ELBOW]})
        with patch.object(self.engine._body_monitor, "update", wraps=self.engine._body_monitor.update) as monitor:
            self.tick()
        active = [call for call in monitor.call_args_list if len(call.args) >= 3 and call.args[2]]
        self.assertTrue(active)
        self.assertEqual(active[0].args[2], {ELBOW: hardware[ELBOW]})
        self.assertEqual(active[0].kwargs["nominal_targets"], {ELBOW: previous[ELBOW]})

    def test_monitor_receives_previous_sdk_ack_before_the_next_endpoint_candidate(self):
        previous = self.accept_endpoint()
        previous_hardware = dict(self.engine._body_last_targets)
        candidate = self.nominal(1.4)
        samples = []
        update = self.engine._body_monitor.update
        def capture(*args, **kwargs):
            # The engine retains and updates its acknowledged maps in place.
            # Record their values at the observation, before the later write.
            samples.append((deepcopy(args), deepcopy(kwargs)))
            return update(*args, **kwargs)
        with self.endpoint_proposal(candidate), patch.object(self.engine._body_monitor, "update",
                side_effect=capture):
            self.tick()
        active_calls = [(args, kwargs) for args, kwargs in samples if kwargs.get("active", True)
                        and len(args) >= 3 and args[2]]
        self.assertTrue(active_calls)
        self.assertEqual(active_calls[0][0][2], previous_hardware)
        self.assertEqual(active_calls[0][1]["nominal_targets"], previous)
        self.assertEqual(self.engine._body_last_nominal_targets, candidate)

    def assert_priority_clears_reference(self, action):
        self.accept_endpoint()
        action()
        self.assertEqual(self.engine._body_last_targets, {})
        self.assertEqual(self.engine._body_last_nominal_targets, {})

    def test_pending_voice_or_text_clears_reference(self):
        def priority():
            self.engine._user_interaction_pending = lambda: True
            self.tick()
        self.assert_priority_clears_reference(priority)

    def test_pause_clears_reference(self):
        self.assert_priority_clears_reference(lambda: self.engine.set_companion(
            client_id=self.f.client_id, enabled=False, allow_unoccupied_idle=False,
            expected_epoch=self.engine._epoch))

    def test_stop_clears_reference(self):
        self.assert_priority_clears_reference(lambda: self.engine.disarm("offline STOP"))

    def test_new_explicit_session_clears_reference_before_its_first_write(self):
        self.assert_priority_clears_reference(self.enable)

    def test_nominal_nonresponse_latches_fault_while_hardware_goal_is_already_close(self):
        nominal = self.nominal()
        frozen = {joint: self.f.positions[joint] for joint in BODY}
        send = self.engine._robot.send_agent_targets
        def frozen_send(*args, **kwargs):
            result = send(*args, **kwargs)
            self.f.positions.update(frozen)
            return result
        with self.endpoint_proposal(nominal, close_hardware=True), patch.object(
                self.engine._robot, "send_agent_targets", side_effect=frozen_send):
            for _ in range(36):
                self.tick()
                if self.engine._body_feedback["state"] == "stalled":
                    break
        feedback = self.engine._body_feedback
        self.assertEqual(feedback["state"], "stalled")
        for joint in BODY:
            detail = feedback["per_joint"][joint]
            self.assertEqual(detail["reason_code"], "nominal_no_progress")
            self.assertEqual(detail["nominal_target"], nominal[joint])
            self.assertLess(abs(detail["target"] - frozen[joint]), .6)


if __name__ == "__main__":
    import unittest
    unittest.main()
