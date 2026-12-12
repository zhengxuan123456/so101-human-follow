import copy
import unittest

from so101_human_follow.motion_feedback import BodyMotionMonitor


S, E = "shoulder_lift.pos", "elbow_flex.pos"


class BodyRecoveryMonitorTest(unittest.TestCase):
    def stalled(self):
        monitor = BodyMotionMonitor()
        monitor.update(0.0, {S: 0.0, E: 0.0}, {S: 3.0, E: -3.0})
        fault = monitor.update(3.1, {S: 0.0, E: 0.0}, {S: 3.0, E: -3.0})
        return monitor, fault

    def test_arrival_alone_never_clears_the_latch(self):
        monitor, _ = self.stalled()
        state = monitor.update(3.2, {S: 3.0, E: -3.0}, {S: 3.0, E: -3.0})
        self.assertEqual(state["stalled_joints"], [S, E])

    def test_verified_axis_recovers_without_clearing_the_other_axis(self):
        monitor, original = self.stalled()
        result = monitor.acknowledge_recovery((S,), verified_at=3.2)
        self.assertEqual(result["stalled_joints"], [E])
        self.assertNotIn(S, result["per_joint"])
        self.assertEqual(result["first_faults"], original["first_faults"])
        result = monitor.acknowledge_recovery((E,), verified_at=3.3)
        self.assertEqual(result["state"], "holding")
        self.assertEqual(result["reason_code"], "response_verified")
        self.assertEqual(result["stalled_joints"], [])
        self.assertEqual(len(result["recovery_history"]), 2)

    def test_recovered_axis_is_supervised_again_and_first_evidence_survives(self):
        monitor, original = self.stalled()
        monitor.acknowledge_recovery((S, E), verified_at=3.2)
        monitor.update(4.0, {S: 1.0}, {S: 4.0})
        failed_again = monitor.update(7.1, {S: 1.0}, {S: 4.0})
        self.assertEqual(failed_again["stalled_joints"], [S])
        self.assertEqual(failed_again["per_joint"][S]["observed_at"], 7.1)
        self.assertEqual(failed_again["first_faults"], original["first_faults"])

    def test_invalid_commits_are_atomic(self):
        for joints, timestamp in (((), 3.2), ((S, S), 3.2), ((S, "gripper.pos"), 3.2),
                                  ((S,), 3.0), ((S,), True), ((S,), float("nan")),
                                  (S, 3.2)):
            with self.subTest(joints=joints, timestamp=timestamp):
                monitor, original = self.stalled()
                with self.assertRaises(ValueError):
                    monitor.acknowledge_recovery(joints, verified_at=timestamp)
                self.assertEqual(monitor.update(3.2, {}, {}), original)

    def test_unfaulted_axis_cannot_be_accepted_as_a_recovery(self):
        monitor = BodyMotionMonitor()
        with self.assertRaises(ValueError):
            monitor.acknowledge_recovery((S,), verified_at=0.0)

    def test_returned_evidence_and_history_are_defensive_copies(self):
        monitor, original = self.stalled()
        result = monitor.acknowledge_recovery((S,), verified_at=3.2)
        expected = copy.deepcopy(result)
        result["first_faults"][S]["target"] = 999
        result["recovery_history"][0]["fault"]["target"] = 999
        self.assertEqual(monitor.update(3.3, {}, {}, active=False)["first_faults"], expected["first_faults"])
        self.assertEqual(monitor.update(3.4, {}, {})["recovery_history"], expected["recovery_history"])

    def test_new_explicit_session_resets_history(self):
        monitor, _ = self.stalled()
        monitor.acknowledge_recovery((S, E), verified_at=3.2)
        monitor.reset()
        state = monitor.update(0.0, {}, {})
        self.assertNotIn("first_faults", state)
        self.assertNotIn("recovery_history", state)


if __name__ == "__main__":
    unittest.main()
