"""Nominal progress adds supervision; it never replaces hardware feedback."""
import unittest

from so101_human_follow.motion_feedback import BodyMotionMonitor


S, E = "shoulder_lift.pos", "elbow_flex.pos"


class NominalBodyMonitorTest(unittest.TestCase):
    def test_close_hardware_goal_does_not_hide_unfinished_nominal_pose(self):
        monitor = BodyMotionMonitor()
        for now in (0., 1., 2., 3.1):
            state = monitor.update(now, {S: 0.}, {S: .1}, nominal_targets={S: 1.})
        self.assertEqual(state["stalled_joints"], [S])
        self.assertEqual(state["per_joint"][S]["reason_code"], "nominal_no_progress")
        self.assertEqual(state["per_joint"][S]["target"], .1)
        self.assertEqual(state["per_joint"][S]["nominal_target"], 1.)

    def test_previous_loaded_response_cannot_hide_a_frozen_unfinished_endpoint(self):
        monitor = BodyMotionMonitor()
        monitor.update(0., {S: 0.}, {S: 2.4}, nominal_targets={S: 1.4})
        monitor.update(.2, {S: .4}, {S: 2.4}, nominal_targets={S: 1.4})
        for now in (.6, 1., 2., 3.3):
            state = monitor.update(now, {S: .4}, {S: 2.4}, nominal_targets={S: 1.4})
        self.assertEqual(state["stalled_joints"], [S])
        self.assertEqual(state["per_joint"][S]["reason_code"], "nominal_no_progress")

    def test_hardware_error_sign_jitter_cannot_restart_nominal_waiting_clock(self):
        monitor = BodyMotionMonitor()
        for index in range(34):
            state = monitor.update(index * .1, {S: 0.}, {S: .01 * (-1) ** index},
                                   nominal_targets={S: 1.})
        self.assertEqual(state["stalled_joints"], [S])

    def test_nominal_arrival_never_clears_a_latched_fault(self):
        monitor = BodyMotionMonitor()
        monitor.update(0., {S: 0.}, {S: .1}, nominal_targets={S: 1.})
        first = monitor.update(3.1, {S: 0.}, {S: .1}, nominal_targets={S: 1.})
        arrived = monitor.update(3.2, {S: 1.}, {S: 1.}, nominal_targets={S: 1.})
        self.assertEqual(arrived["per_joint"], first["per_joint"])
        self.assertEqual(arrived["first_faults"], first["first_faults"])

    def test_pause_clears_only_window_and_verified_recovery_is_still_required(self):
        monitor = BodyMotionMonitor()
        monitor.update(0., {S: 0.}, {S: .1}, nominal_targets={S: 1.})
        monitor.update(2.9, {S: 0.}, {S: .1}, nominal_targets={S: 1.})
        monitor.update(3., {}, {}, active=False)
        self.assertNotEqual(monitor.update(8., {S: 0.}, {S: .1}, nominal_targets={S: 1.})["state"], "stalled")
        failed = monitor.update(11.1, {S: 0.}, {S: .1}, nominal_targets={S: 1.})
        self.assertEqual(failed["state"], "stalled")
        monitor.update(11.2, {}, {}, active=False)
        monitor.acknowledge_recovery((S,), verified_at=11.3)
        self.assertNotEqual(monitor.update(20., {S: 0.}, {S: .1}, nominal_targets={S: 1.})["state"], "stalled")
        self.assertEqual(monitor.update(23.1, {S: 0.}, {S: .1}, nominal_targets={S: 1.})["state"], "stalled")

    def test_axes_are_independently_supervised(self):
        monitor = BodyMotionMonitor()
        for index in range(34):
            value = index * .1
            state = monitor.update(value, {S: value, E: 0.}, {S: value, E: .1},
                                   nominal_targets={S: value, E: 1.})
        self.assertEqual(state["stalled_joints"], [E])

    def test_nominal_input_must_match_accepted_axes_and_be_finite(self):
        for nominal in ({E: 1.}, {S: True}, {S: float("nan")}, {S: 1., E: 1.}, []):
            with self.subTest(nominal=nominal), self.assertRaises(ValueError):
                BodyMotionMonitor().update(0., {S: 0.}, {S: .1}, nominal_targets=nominal)

    def test_partial_checked_hold_keeps_supervision_for_the_other_outstanding_axis(self):
        monitor = BodyMotionMonitor()
        monitor.update(0., {S: 0., E: 0.}, {S: .1, E: .1}, nominal_targets={S: 1., E: -1.})
        for now in (1., 2., 3.1):
            state = monitor.update(now, {S: 0., E: 0.}, {E: .1}, nominal_targets={E: -1.})
        self.assertEqual(state["stalled_joints"], [E])


if __name__ == "__main__":
    unittest.main()
