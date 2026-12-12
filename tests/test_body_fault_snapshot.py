"""First body nonresponse evidence survives safety holds; no hardware IO."""
import copy
import json
import unittest

from so101_human_follow.motion_feedback import BodyMotionMonitor


SHOULDER, ELBOW = "shoulder_lift.pos", "elbow_flex.pos"


class BodyFaultSnapshotTest(unittest.TestCase):
    def setUp(self):
        self.monitor = BodyMotionMonitor()

    def fault(self):
        measured, targets = {SHOULDER: 0.0, ELBOW: 0.0}, {SHOULDER: 3.0, ELBOW: -3.0}
        self.monitor.update(0.0, measured, targets)
        return self.monitor.update(3.1, measured, targets)

    def test_pause_and_empty_goals_preserve_the_first_fault_evidence(self):
        failed = self.fault()
        original = copy.deepcopy(failed["per_joint"])
        self.assertEqual(failed["state"], "stalled")
        for joint, target in ((SHOULDER, 3.0), (ELBOW, -3.0)):
            detail = original[joint]
            self.assertEqual(detail["observed_at"], 3.1)
            self.assertEqual(detail["target"], target)
            self.assertEqual(detail["measured"], 0.0)
            self.assertEqual(detail["error"], target)
            self.assertEqual(detail["waiting_s"], 3.1)
            self.assertEqual(detail["displacement"], 0.0)
            self.assertFalse(detail["progress"])
        for now, active in ((3.2, False), (3.3, False), (8.0, True), (9.0, False)):
            with self.subTest(now=now, active=active):
                held = self.monitor.update(now, {}, {}, active=active)
                self.assertEqual(held["state"], "stalled")
                self.assertEqual(held["reason_code"], "body_no_progress")
                self.assertEqual(held["per_joint"], original)
                self.assertEqual(held["stalled_joints"], [SHOULDER, ELBOW])
                json.dumps(held, allow_nan=False)
        later = self.monitor.update(9.1, {SHOULDER: 3.0, ELBOW: -3.0},
                                    {SHOULDER: 3.0, ELBOW: -3.0})
        self.assertEqual(later["state"], "stalled")
        self.assertEqual(later["per_joint"], original,
                         "a later hold/arrival must not rewrite the failed command as a successful one")

    def test_mutating_returned_fault_dictionaries_cannot_corrupt_retained_evidence(self):
        failed = self.fault()
        original = copy.deepcopy(failed)
        failed["per_joint"][SHOULDER]["target"] = 999.0
        failed["per_joint"][ELBOW].clear()
        failed["stalled_joints"].clear()
        held = self.monitor.update(3.2, {}, {}, active=False)
        self.assertEqual(held, original)
        held["per_joint"].clear()
        self.assertEqual(self.monitor.update(3.3, {}, {}), original)

    def test_only_explicit_reset_clears_the_snapshot_and_stall_latch(self):
        self.fault()
        self.monitor.update(4.0, {}, {}, active=False)
        self.monitor.reset()
        held = self.monitor.update(0.0, {}, {}, active=False)
        self.assertEqual(held["state"], "holding")
        self.assertEqual(held["per_joint"], {})
        self.assertEqual(held["stalled_joints"], [])
        active = self.monitor.update(0.1, {SHOULDER: 0.0}, {SHOULDER: 3.0})
        self.assertEqual(active["state"], "commanded")
        self.assertNotIn("observed_at", active["per_joint"][SHOULDER],
                         "normal active detail fields retain their existing contract")

    def test_each_axis_keeps_its_first_fault_while_healthy_axes_report_current_progress(self):
        self.monitor.update(0.0, {SHOULDER: 0.0}, {SHOULDER: 3.0})
        first = self.monitor.update(3.1, {SHOULDER: 0.0}, {SHOULDER: 3.0})
        shoulder_fault = copy.deepcopy(first["per_joint"][SHOULDER])
        self.monitor.update(3.2, {ELBOW: 1.0}, {ELBOW: 3.0})
        progress = self.monitor.update(3.4, {ELBOW: 1.2}, {ELBOW: 3.0})
        self.assertEqual(progress["state"], "stalled")
        self.assertEqual(progress["stalled_joints"], [SHOULDER])
        self.assertEqual(progress["per_joint"][SHOULDER], shoulder_fault)
        self.assertEqual(progress["per_joint"][ELBOW]["measured"], 1.2)
        self.assertEqual(progress["per_joint"][ELBOW]["target"], 3.0)
        self.assertTrue(progress["per_joint"][ELBOW]["progress"])
        self.assertNotEqual(progress["per_joint"][ELBOW]["state"], "stalled")
        self.monitor.update(3.5, {ELBOW: 1.2}, {ELBOW: 6.0})
        second = self.monitor.update(6.5, {ELBOW: 1.2}, {ELBOW: 6.0})
        self.assertEqual(second["stalled_joints"], [SHOULDER, ELBOW])
        self.assertEqual(second["per_joint"][SHOULDER], shoulder_fault)
        self.assertEqual(second["per_joint"][ELBOW]["observed_at"], 6.5)
        self.assertEqual(second["per_joint"][ELBOW]["error"], 4.8)
        self.assertEqual(self.monitor.update(7.0, {}, {}, active=False)["per_joint"], second["per_joint"])

    def test_wrong_direction_gravity_motion_is_saved_as_nonprogress(self):
        self.monitor.update(0.0, {SHOULDER: 0.0}, {SHOULDER: 3.0})
        first = self.monitor.update(3.1, {SHOULDER: -0.5}, {SHOULDER: 3.0})
        detail = copy.deepcopy(first["per_joint"][SHOULDER])
        self.assertEqual(detail["displacement"], -0.5)
        self.assertEqual(detail["error"], 3.5)
        self.assertFalse(detail["progress"])
        later = self.monitor.update(4.0, {SHOULDER: -0.8}, {SHOULDER: 3.0})
        self.assertEqual(later["per_joint"][SHOULDER], detail)
        self.assertEqual(later["state"], "stalled")


if __name__ == "__main__":
    unittest.main()
