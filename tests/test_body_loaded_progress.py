"""Loaded return supervision and demand timing; no serial or physical motion."""
import unittest

from so101_human_follow.motion_feedback import BodyMotionMonitor


S, E = "shoulder_lift.pos", "elbow_flex.pos"


class LoadedBodyProgressTest(unittest.TestCase):
    def sample(self, monitor, now, actual, goal):
        return monitor.update(now, {S: actual, E: -actual}, {S: goal, E: -goal})

    def proven_endpoint(self):
        monitor = BodyMotionMonitor()
        self.sample(monitor, 0., 0., 2.4)
        self.sample(monitor, .2, .4, 2.4)
        self.assertEqual(self.sample(monitor, .6, .4, 2.4)["state"], "holding")
        return monitor

    def test_constant_signed_load_can_return_then_start_a_new_cycle(self):
        monitor = self.proven_endpoint()
        responses = 0
        for index in range(1, 81):
            actual, goal = .4 - index * .025, 2.4 - index * .025
            state = self.sample(monitor, .6 + index * .1, actual, goal)
            self.assertNotEqual(state["state"], "stalled")
            responses += bool(state["per_joint"][S]["progress"])
        self.assertGreater(responses, 8)
        state = self.sample(monitor, 8.75, -1.6, .4005)
        self.assertNotEqual(state["state"], "stalled")
        self.assertLess(state["per_joint"][S]["waiting_s"], 3.)

    def test_new_demand_after_a_long_proven_hold_gets_the_original_three_seconds(self):
        monitor = self.proven_endpoint()
        self.assertEqual(self.sample(monitor, 10., .4, 2.4)["state"], "holding")
        state = self.sample(monitor, 10.1, .4, 2.6)
        self.assertEqual(state["state"], "commanded")
        self.assertEqual(state["per_joint"][S]["waiting_s"], 0.)
        self.assertNotEqual(self.sample(monitor, 13., .4, 2.6)["state"], "stalled")
        self.assertEqual(self.sample(monitor, 13.2, .4, 2.6)["state"], "stalled")

    def test_never_responding_axis_cannot_gain_time_by_goal_jitter(self):
        monitor = BodyMotionMonitor()
        for index in range(33):
            state = self.sample(monitor, index * .1, 0., 2.0 + .01 * (-1) ** index)
        self.assertEqual(state["state"], "stalled")
        self.assertFalse(state["per_joint"][S]["progress"])

    def test_constant_goal_gravity_sag_is_not_a_loaded_return(self):
        monitor = self.proven_endpoint()
        for index in range(1, 61):
            state = self.sample(monitor, .6 + index * .1, .4 - index * .03, 2.4)
            self.assertFalse(state["per_joint"][S]["progress"])
        self.assertEqual(state["state"], "stalled")

    def test_goal_retreat_does_not_hide_sag_outside_the_original_loaded_band(self):
        monitor = self.proven_endpoint()
        for index in range(1, 61):
            state = self.sample(monitor, .6 + index * .1,
                                .4 - index * .05, 2.4 - index * .01)
            if abs(state["per_joint"][S]["error"]) > monitor.settle_tolerance:
                self.assertFalse(state["per_joint"][S]["progress"])
        self.assertEqual(state["state"], "stalled")

    def test_previous_response_does_not_excuse_a_frozen_new_request_with_micro_reversals(self):
        monitor = self.proven_endpoint()
        for index in range(1, 61):
            goal = 2.7 + .01 * (-1) ** index
            state = self.sample(monitor, .6 + index * .1, .4, goal)
        self.assertEqual(state["state"], "stalled")
        self.assertFalse(state["per_joint"][S]["progress"])


if __name__ == "__main__":
    unittest.main()
