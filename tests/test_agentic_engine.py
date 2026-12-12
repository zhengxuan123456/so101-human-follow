"""Exercise graph-to-controller gates and honest encoder feedback without hardware."""
import unittest
import json

import test_companion_baseline_engine as fixture
from so101_human_follow.agentic_runtime import AgenticRuntime
from types import SimpleNamespace

S, E = "shoulder_lift.pos", "elbow_flex.pos"


class AgenticEngineTests(unittest.TestCase):
    def setUp(self):
        self.b = fixture.CompanionBaselineEngineTest()
        self.b.setUp()
        self.addCleanup(self.b.doCleanups)
        self.engine = self.b.engine
        self.b.enable()
        for _ in range(8):
            self.b.tick(distance="SAFE", attention="verified")

    def decision(self, **changes):
        scene = self.engine.agentic_observation()
        value = {k: scene[k] for k in ("epoch", "companion_session", "camera_session", "target_id", "observed_at")}
        value.update(decision_id="offline-decision-1", behavior="curious", intensity=.8,
                     duration_s=4., expires_at=self.b.f.clock + 4., source="local")
        value.update(changes)
        return value

    def test_cached_observation_is_passive_and_image_is_opt_in_and_fresh(self):
        lease = self.engine._operator_heartbeat
        writes = len(self.b.f.writes)
        self.engine._latest_jpeg = b"offline-image"
        scene = self.engine.agentic_observation()
        self.assertNotIn("frame_jpeg", scene)
        self.assertEqual(self.engine.agentic_observation(True)["frame_jpeg"], b"offline-image")
        self.b.f.clock += .3
        self.assertNotIn("frame_jpeg", self.engine.agentic_observation(True))
        self.assertEqual(self.engine._operator_heartbeat, lease)
        self.assertEqual(len(self.b.f.writes), writes)

    def test_behavior_only_changes_intention_then_controller_executes(self):
        writes = len(self.b.f.writes)
        self.assertTrue(self.engine.apply_agentic_behavior(self.decision()))
        self.assertEqual(len(self.b.f.writes), writes)
        self.b.tick(distance="SAFE", attention="verified")
        self.assertEqual(self.engine._companion_motion._behavior, "curious")
        self.assertNotIn("wrist_flex.pos", self.b.f.writes[-1])
        self.b.assert_envelope()

    def test_late_decisions_cannot_cross_stop_or_new_companion_session(self):
        old = self.decision()
        self.engine.disarm("offline stop")
        self.assertFalse(self.engine.apply_agentic_behavior(old))
        self.b.frame(distance="SAFE", attention="verified")
        self.b.enable()
        self.assertFalse(self.engine.apply_agentic_behavior(old))
        for _ in range(8):
            self.b.tick(distance="SAFE", attention="verified")
        current = self.decision()
        self.assertTrue(self.engine.apply_agentic_behavior(current))
        self.engine.set_companion(client_id=self.b.f.client_id, enabled=False,
                                  allow_unoccupied_idle=False, expected_epoch=self.engine._epoch)
        self.b.enable()
        self.assertFalse(self.engine.apply_agentic_behavior(current))

    def test_safety_identity_user_priority_and_expiry_reject_decisions(self):
        for changes in ({"epoch": -1}, {"camera_session": 8}, {"target_id": "another"},
                        {"expires_at": self.b.f.clock}, {"observed_at": self.b.f.clock - 2},
                        {"intensity": float("nan")}, {"duration_s": 99}, {"behavior": []},
                        {"epoch": False}, {"source": "arbitrary"}):
            with self.subTest(changes=changes):
                self.assertFalse(self.engine.apply_agentic_behavior(self.decision(**changes)))
        self.engine._user_interaction_pending = lambda: True
        self.assertFalse(self.engine.apply_agentic_behavior(self.decision()))
        self.engine._user_interaction_pending = lambda: False
        self.b.frame(distance="TOO_CLOSE")
        self.assertFalse(self.engine.apply_agentic_behavior(self.decision()))

    def test_frozen_body_is_latched_and_held_while_other_channels_continue(self):
        from test_body_recovery import observation
        original = self.engine._robot.send_agent_targets
        frozen = {j: self.b.f.positions[j] for j in (S, E)}
        held = []
        self.engine._robot.read_body_feedback_observation = lambda **_: observation(
            self.b.f.positions, self.engine._body_last_targets, self.b.f.clock)

        def send(*args, **kwargs):
            before = len(self.b.f.writes)
            result = original(*args, **kwargs)
            if len(self.b.f.writes) > before and set(args[1]) == {S, E} and all(
                    abs(args[0][j] - frozen[j]) < 1e-9 for j in (S, E)):
                held.append(dict(self.b.f.writes[-1]))
            self.b.f.positions.update(frozen)
            return result

        self.engine._robot.send_agent_targets = send
        for _ in range(100):
            self.b.tick(distance="SAFE", attention="verified", hands=True)
            if self.engine._body_feedback["state"] == "stalled":
                break
        self.assertEqual(self.engine._body_feedback["state"], "stalled")
        self.assertEqual(held, [frozen], "only freshly verified powered axes receive current-position Goals")
        after = len(self.b.f.writes)
        for _ in range(12):
            self.b.tick(distance="SAFE", attention="verified", hands=True)
        self.assertGreater(len(self.b.f.writes), after)
        self.assertTrue(all(not {S, E} & set(w) for w in self.b.f.writes[after:]))
        self.assertEqual(self.engine.companion_status()["companion"]["body_feedback"]["state"], "stalled")

    def test_adapter_rejection_never_becomes_a_successful_command(self):
        self.engine._body_last_targets.clear()
        last_send = self.engine._last_send_time
        self.engine._robot.send_agent_targets = lambda *a, **kw: (dict(self.b.f.positions), dict(self.b.f.positions))
        self.b.tick(distance="SAFE", attention="verified")
        self.assertFalse(self.engine._body_last_targets)
        self.assertEqual(self.engine._last_send_time, last_send)

    def test_real_graph_and_controller_cooperate_without_cloud_or_extra_motor_writer(self):
        runtime = AgenticRuntime(self.engine.agentic_observation, self.engine.apply_agentic_behavior,
                                 SimpleNamespace(agentic_model_available=lambda: False))
        behaviors = set()
        before = len(self.b.f.writes)
        for _ in range(190):
            runtime._tick()
            self.b.tick(distance="SLOW", attention="verified")
            decision = runtime.status()["last_decision"]
            if decision:
                behaviors.add(decision["behavior"])
        self.assertGreaterEqual(len(behaviors), 2)
        self.assertGreater(len(self.b.f.writes), before)
        self.assertGreater(self.b.excursion(self.b.samples, S), 2.0)
        self.assertGreater(self.b.excursion(self.b.samples, E), 2.0)
        self.assertNotEqual(self.engine._body_feedback["state"], "stalled")
        self.assertFalse(runtime.status()["vision_enabled"])
        self.assertIsNone(self.engine._agent_plan)
        self.b.assert_envelope()

    def test_expired_or_revoked_behavior_returns_to_local_profile(self):
        self.assertTrue(self.engine.apply_agentic_behavior(self.decision(behavior="rest", duration_s=2.,
                                                                        expires_at=self.b.f.clock + 2.)))
        self.b.tick(distance="SAFE", attention="verified")
        self.assertEqual(self.engine._companion_motion.active_behavior, "rest")
        for _ in range(23):
            self.b.tick(distance="SAFE", attention="verified")
        self.assertEqual(self.engine._companion_motion.active_behavior, "attend")
        self.assertIsNone(self.engine._agentic_decision)

    def test_telemetry_does_not_label_unselected_axis_measurements_as_sent_goals(self):
        self.engine._companion_activity_log_at = None
        with self.assertLogs("so101_human_follow.control", level="INFO") as captured:
            self.engine._log_companion_activity_locked(self.b.f.clock, state="moving",
                                                       active_joints=("shoulder_pan.pos",),
                                                       targets=dict(self.b.f.positions))
        record = next(line for line in captured.output if '"event":"companion_feedback"' in line)
        payload = json.loads(record.split("robot_event ", 1)[1])
        self.assertEqual(set(payload["sent_targets"]), {"shoulder_pan.pos"})
        self.assertIn(S, payload["measured_positions"])


if __name__ == "__main__":
    unittest.main()
