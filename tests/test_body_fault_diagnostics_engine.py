"""Capture the failed hardware goal before a hold, without real motor I/O."""
import unittest

import test_companion_baseline_engine as fixture
from test_body_recovery import observation as hardware_observation

S, E = "shoulder_lift.pos", "elbow_flex.pos"


class BodyFaultDiagnosticEngineTest(unittest.TestCase):
    def setUp(self):
        self.b = fixture.CompanionBaselineEngineTest()
        self.b.setUp()
        self.addCleanup(self.b.doCleanups)
        self.engine = self.b.engine
        self.b.enable()
        for _ in range(8):
            self.b.tick(distance="SAFE", attention="verified")
        self.events = []
        self.held_goals = []
        original_send = self.engine._robot.send_agent_targets
        frozen = {joint: self.b.f.positions[joint] for joint in (S, E)}

        def send(*args, **kwargs):
            before = len(self.b.f.writes)
            result = original_send(*args, **kwargs)
            if len(self.b.f.writes) > before and set(args[1]) == {S, E} and all(
                    abs(args[0][joint] - frozen[joint]) < 1e-9 for joint in (S, E)):
                self.events.append("hold")
                self.held_goals.append(dict(self.b.f.writes[-1]))
            self.b.f.positions.update(frozen)
            return result

        self.engine._robot.send_agent_targets = send

    def observation(self, *, joints, diagnostics):
        self.assertEqual(joints, (S, E))
        self.assertTrue(diagnostics)
        self.events.append("read")
        value = hardware_observation(self.b.f.positions, self.engine._body_last_targets, self.b.f.clock)
        for joint in joints:
            value["motor_diagnostics"][joint]["load_raw"] = 37
        return value

    def reach_fault(self):
        for _ in range(100):
            self.b.tick(distance="SAFE", attention="verified", hands=True)
            if self.engine._body_feedback["state"] == "stalled":
                break
        self.assertEqual(self.engine._body_feedback["state"], "stalled")

    def test_fault_reads_once_before_hold_and_keeps_evidence_until_new_session(self):
        self.engine._robot.read_body_feedback_observation = self.observation
        self.reach_fault()
        self.assertLess(self.events.index("read"), self.events.index("hold", self.events.index("read")))
        self.assertEqual(len(self.held_goals), 1)
        self.assertEqual(self.held_goals[0], {joint: self.b.f.positions[joint] for joint in (S, E)})
        snapshot = self.engine.companion_status()["companion"]["body_fault_diagnostics"]
        self.assertIsNone(snapshot["read_error"])
        self.assertEqual(snapshot["feedback"]["state"], "stalled")
        for joint in (S, E):
            self.assertEqual(snapshot["motor_feedback"][joint]["goal_position"], snapshot["last_sent_targets"][joint])
        snapshot["motor_feedback"][S]["torque_enabled"] = False
        self.assertTrue(self.engine._body_fault_diagnostics["motor_feedback"][S]["torque_enabled"])
        after = len(self.b.f.writes)
        for _ in range(12):
            self.b.tick(distance="SAFE", attention="verified", hands=True)
        self.assertEqual(self.events.count("read"), 1)
        self.assertTrue(all(not {S, E} & set(target) for target in self.b.f.writes[after:]))
        self.engine.set_companion(client_id=self.b.f.client_id, enabled=False,
                                  allow_unoccupied_idle=False, expected_epoch=self.engine._epoch)
        self.assertIsNotNone(self.engine._body_fault_diagnostics)
        self.b.enable()
        self.assertIsNone(self.engine._body_fault_diagnostics)

    def test_unknown_power_proof_skips_goal_hold_on_this_and_following_ticks_and_retains_fault(self):
        def unavailable(**_):
            self.events.append("read")
            raise OSError("offline register unavailable")

        self.engine._robot.read_body_feedback_observation = unavailable
        with self.assertLogs("so101_human_follow.control", level="INFO") as logs:
            self.reach_fault()
        self.assertIn('"event":"body_hold_skipped"', "\n".join(logs.output))
        self.assertNotIn("hold", self.events)
        self.assertIn("offline register unavailable", self.engine._body_fault_diagnostics["read_error"])
        self.assertEqual(self.engine._body_feedback["state"], "stalled")
        self.assertFalse(self.engine._body_hold_pending)
        after = len(self.b.f.writes)
        for _ in range(2):
            self.b.tick(distance="SAFE", attention="verified", hands=True)
        self.assertTrue(all(not {S, E} & set(target) for target in self.b.f.writes[after:]))
        self.assertEqual(self.events.count("read"), 1)
        self.assertEqual(self.engine._body_feedback["state"], "stalled")

    def test_stop_during_diagnostic_cannot_send_another_body_goal(self):
        stopped_at = []

        def stop_during_read(**kwargs):
            observation = self.observation(**kwargs)
            stopped_at.append(len(self.b.f.writes))
            self.engine.disarm("offline STOP during diagnostic")
            return observation

        self.engine._robot.read_body_feedback_observation = stop_during_read
        self.reach_fault()
        self.assertEqual(len(self.b.f.writes), stopped_at[0])
        self.assertTrue(self.engine._motion_stop.is_set())
        self.assertEqual(self.engine._body_feedback["state"], "stalled")


if __name__ == "__main__":
    unittest.main()
