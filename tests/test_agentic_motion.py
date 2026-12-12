"""Executable body skills and measured-progress supervision, without hardware."""
import json
import math
import unittest

from so101_human_follow.companion import CompanionMotion
from so101_human_follow.motion_feedback import BodyMotionMonitor


YAW, SHOULDER, ELBOW = "shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos"
PITCH, ROLL, GRIPPER = "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"
BODY = (SHOULDER, ELBOW)
BEHAVIORS = ("attend", "greet", "listen", "curious", "stretch", "happy", "rest", "search")


class MeasuredBodyMotionTest(unittest.TestCase):
    def monitor(self, **kwargs):
        return BodyMotionMonitor(joints=BODY, **kwargs)

    def observe(self, monitor, now, shoulder, elbow, shoulder_goal=3.0, elbow_goal=-3.0, **kwargs):
        return monitor.update(now, {SHOULDER: shoulder, ELBOW: elbow},
                              {SHOULDER: shoulder_goal, ELBOW: elbow_goal}, **kwargs)

    def test_stationary_encoders_never_report_moving_and_latch_after_timeout(self):
        monitor = self.monitor()
        for index in range(31):
            status = self.observe(monitor, index / 10, 0.0, 0.0)
            self.assertNotEqual(status["state"], "moving")
        self.assertEqual(status["state"], "stalled")
        self.assertEqual(status["stalled_joints"], list(BODY))
        self.assertEqual(status["reason_code"], "body_no_progress")
        json.dumps(status, allow_nan=False)

    def test_one_moving_axis_cannot_hide_its_frozen_partner(self):
        monitor = self.monitor()
        for index in range(31):
            now = index / 10
            status = self.observe(monitor, now, now * 0.2, 0.0, shoulder_goal=now * 0.2 + 2.8)
        self.assertEqual(status["stalled_joints"], [ELBOW])
        self.assertNotEqual(status["per_joint"][SHOULDER]["state"], "stalled")

    def test_gravity_sag_in_the_wrong_direction_is_not_progress(self):
        monitor = self.monitor()
        for index in range(32):
            status = self.observe(monitor, index / 10, -index * 0.02, index * 0.02)
        self.assertEqual(status["stalled_joints"], list(BODY))
        self.assertFalse(any(detail["progress"] for detail in status["per_joint"].values()))

    def test_brief_progress_then_freeze_at_large_remaining_error_stalls(self):
        monitor = self.monitor()
        for index in range(51):
            progress = min(index * 0.02, 0.4)
            status = self.observe(monitor, index / 10, progress, -progress)
        self.assertEqual(status["stalled_joints"], list(BODY))

    def test_slow_small_commands_do_not_reuse_earlier_endpoint_acknowledgement(self):
        monitor = self.monitor()
        # First leg genuinely moves and settles inside the loaded allowance.
        self.observe(monitor, 0.0, 0.0, 0.0, 2.4, -2.4)
        self.observe(monitor, 0.2, 0.4, -0.4, 2.4, -2.4)
        settled = self.observe(monitor, 0.6, 0.4, -0.4, 2.4, -2.4)
        self.assertEqual(settled["state"], "holding")
        # Each command changes by less than the stable-target epsilon. The
        # cumulative change is still a new unresolved request, not a hold.
        for index in range(1, 42):
            goal = 2.4 + min(index, 20) * 0.01
            status = self.observe(monitor, 0.6 + index / 10, 0.4, -0.4, goal, -goal)
        self.assertEqual(status["stalled_joints"], list(BODY))

    def test_known_loaded_endpoint_can_hold_after_real_current_leg_progress(self):
        monitor = self.monitor()
        self.observe(monitor, 0.0, 0.0, 0.0, 4.0, -4.0)
        self.observe(monitor, 0.2, 1.95, -1.95, 4.0, -4.0)
        for index in range(1, 101):
            status = self.observe(monitor, 0.2 + index / 10, 1.95, -1.95, 4.0, -4.0)
        self.assertEqual(status["state"], "holding")
        self.assertEqual(status["stalled_joints"], [])
        self.assertTrue(all(detail["settled"] for detail in status["per_joint"].values()))

    def test_near_endpoint_without_ever_moving_does_not_pass_as_settled(self):
        monitor = self.monitor()
        self.observe(monitor, 0.0, 0.0, 0.0, 2.05, -2.05)
        status = self.observe(monitor, 3.1, 0.0, 0.0, 2.05, -2.05)
        self.assertEqual(status["stalled_joints"], list(BODY))

    def test_withdrawing_an_acknowledged_goal_inside_loaded_band_is_holding_not_moving(self):
        monitor = self.monitor()
        self.observe(monitor, 0.0, 0.0, 0.0, 4.0, -4.0)
        self.observe(monitor, 0.2, 1.95, -1.95, 4.0, -4.0)
        for index in range(1, 41):
            goal = 4.0 - index * 0.025
            status = self.observe(monitor, 0.2 + index / 10, 1.95, -1.95, goal, -goal)
            self.assertEqual(status["state"], "holding")
            self.assertFalse(any(detail["progress"] for detail in status["per_joint"].values()))
        self.assertEqual(status["stalled_joints"], [])

    def test_reversing_a_command_requires_new_encoder_progress(self):
        monitor = self.monitor()
        self.observe(monitor, 0.0, 0.0, 0.0)
        self.observe(monitor, 0.2, 1.0, -1.0)
        self.observe(monitor, 0.6, 1.0, -1.0, -2.0, 2.0)
        status = self.observe(monitor, 3.7, 1.0, -1.0, -2.0, 2.0)
        self.assertEqual(status["stalled_joints"], list(BODY))

    def test_pause_clears_observation_time_but_never_clears_latched_faults(self):
        monitor = self.monitor()
        self.observe(monitor, 0.0, 0.0, 0.0)
        self.observe(monitor, 2.9, 0.0, 0.0)
        self.observe(monitor, 10.0, 0.0, 0.0, active=False)
        self.assertEqual(self.observe(monitor, 20.0, 0.0, 0.0)["state"], "commanded")
        status = self.observe(monitor, 23.0, 0.0, 0.0)
        self.assertEqual(status["state"], "stalled")
        status = self.observe(monitor, 30.0, 0.0, 0.0, active=False)
        self.assertEqual(status["state"], "stalled")
        self.assertEqual(self.observe(monitor, 31.0, 3.0, -3.0)["state"], "stalled")
        monitor.reset()
        self.assertEqual(self.observe(monitor, 0.0, 3.0, -3.0)["state"], "holding")

    def test_only_successfully_sent_targets_are_evaluated(self):
        monitor = self.monitor()
        for now in (0.0, 1.0, 5.0):
            status = monitor.update(now, {SHOULDER: 0.0, ELBOW: 0.0}, {})
            self.assertEqual(status["state"], "idle")
        self.assertEqual(status["stalled_joints"], [])

    def test_invalid_feedback_fails_closed_instead_of_producing_nan_status(self):
        for value in (math.nan, math.inf, True, "2"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.observe(self.monitor(), 0.0, value, 0.0)
        monitor = self.monitor()
        self.observe(monitor, 1.0, 0.0, 0.0)
        for now in (-1.0, 0.0, math.nan, math.inf, True):
            with self.subTest(now=now), self.assertRaises(ValueError):
                self.observe(monitor, now, 0.0, 0.0)
        with self.assertRaises(ValueError):
            monitor.update(2.0, {}, {SHOULDER: 3.0})


class BodySkillMotionTest(unittest.TestCase):
    def setUp(self):
        self.initial = {YAW: -25.0, SHOULDER: -30.0, ELBOW: 4.0,
                        PITCH: -98.0, ROLL: 20.0, GRIPPER: 25.0}
        self.limits = {joint: (-100.0, 100.0) for joint in self.initial}
        self.limits[GRIPPER] = (0.0, 100.0)

    def motion(self, **changes):
        options = dict(face_only=True, gaze_axes=(YAW,), expressive=True,
                       hand_interaction=True, continuous_expression=True)
        options.update(changes)
        return CompanionMotion(self.initial, self.limits, **options)

    def step(self, motion, measured, **changes):
        options = dict(face_target=(0.5, 0.5), gaze_delta=(0.0, 0.0),
                       measured_positions=measured, max_command_lead=1.0)
        options.update(changes)
        return motion.step(0.05, **options)

    def test_slow_profile_crosses_realistic_loaded_deadband_with_fixed_bounded_lead(self):
        motion, measured = self.motion(), dict(self.initial)
        monitor = BodyMotionMonitor()
        last_sent = {}
        excursions = {joint: [] for joint in BODY}
        # Test breakaway on the outward leg. A symmetric 2.05 deadband requires
        # >4.1 total stroke for repeated reversals; field settling error alone
        # does not establish such a deadband, nor justify widening safe limits.
        for index in range(140):
            status = monitor.update(index * 0.05, measured, last_sent)
            self.assertNotEqual(status["state"], "stalled", status)
            targets = self.step(motion, measured, amplitude=0.6)
            for joint in BODY:
                error = targets[joint] - measured[joint]
                self.assertLessEqual(abs(error), 3.00000001)
                if abs(error) > 2.05:
                    measured[joint] += math.copysign(min(abs(error) - 2.05, 1.8 * 0.05), error)
                excursions[joint].append(measured[joint] - self.initial[joint])
            last_sent = {joint: targets[joint] for joint in BODY}
        for values in excursions.values():
            self.assertGreater(max(values) - min(values), 1.8)
        self.assertAlmostEqual(motion._continuous_stroke, 4.0)

    def test_rate_limited_loaded_encoders_complete_repeated_slow_cycles(self):
        motion, measured, monitor = self.motion(), dict(self.initial), BodyMotionMonitor()
        last_sent = {}
        observed_motion = []
        for index in range(840):
            status = monitor.update(index * 0.05, measured, last_sent)
            self.assertNotEqual(status["state"], "stalled", status)
            targets = self.step(motion, measured, amplitude=0.6)
            for joint in BODY:
                error = targets[joint] - measured[joint]
                # Finite velocity and low-pass servo response create lag;
                # encoder motion, rather than changing commands, must prove it.
                measured[joint] += max(-0.07, min(0.07, error * 0.25))
            observed_motion.append(measured[SHOULDER])
            last_sent = {joint: targets[joint] for joint in BODY}
        for cycle in range(3):
            values = observed_motion[cycle * 280:(cycle + 1) * 280]
            self.assertGreater(max(values) - min(values), 3.8)

    def test_frozen_pair_is_bounded_without_adaptive_goal_escalation(self):
        motion = self.motion()
        origin, bounds = dict(motion._origin), dict(motion._bounds)
        for _ in range(1600):
            targets = self.step(motion, self.initial)
            for joint in BODY:
                self.assertLessEqual(abs(targets[joint] - self.initial[joint]), 3.00000001)
            self.assertAlmostEqual(1.05 * (targets[SHOULDER] - self.initial[SHOULDER])
                                   + 1.02 * (targets[ELBOW] - self.initial[ELBOW]), 0.0, places=8)
        self.assertEqual(motion._origin, origin)
        self.assertEqual(motion._bounds, bounds)

    def test_all_skills_are_executable_distinct_and_geometry_bounded(self):
        signatures = []
        for behavior in BEHAVIORS:
            with self.subTest(behavior=behavior):
                motion, measured = self.motion(), dict(self.initial)
                motion.set_behavior(behavior)
                values = []
                for index in range(500):
                    old = dict(measured)
                    targets = self.step(motion, measured)
                    self.assertNotIn(PITCH, targets)
                    for joint in BODY:
                        self.assertLessEqual(abs(targets[joint] - old[joint]), 0.15000001)
                        self.assertLessEqual(abs(targets[joint] - self.initial[joint]), 8.00000001 * 1.05 / 1.02)
                        self.assertTrue(self.limits[joint][0] <= targets[joint] <= self.limits[joint][1])
                    net_pitch = 1.05 * (targets[SHOULDER] - self.initial[SHOULDER]) + 1.02 * (targets[ELBOW] - self.initial[ELBOW])
                    self.assertAlmostEqual(net_pitch, 0.0, places=8)
                    if index % 25 == 0:
                        values.append(round(targets[SHOULDER], 3))
                    measured.update(targets)
                signatures.append(tuple(values))
                self.assertGreater(max(values) - min(values), 0.1)
                self.assertEqual(motion.active_behavior, behavior)
        self.assertEqual(len(set(signatures)), len(BEHAVIORS))

    def test_skill_switch_and_cancel_resume_keep_session_origin_and_speed_limits(self):
        motion, measured = self.motion(), dict(self.initial)
        origin, bounds = dict(motion._origin), dict(motion._bounds)
        for index in range(300):
            if index % 30 == 0:
                phase = motion._expression_phase
                motion.set_behavior(BEHAVIORS[(index // 30) % len(BEHAVIORS)], 0.9)
                self.assertEqual(motion._expression_phase, phase)
            old = dict(measured)
            measured.update(self.step(motion, measured, amplitude=0.6))
            for joint in BODY:
                self.assertLessEqual(abs(measured[joint] - old[joint]), 0.09000001)
        phase = motion._expression_phase
        for _ in range(30):
            held = self.step(motion, measured, expression_active=False)
            self.assertEqual({joint: held[joint] for joint in BODY}, {joint: measured[joint] for joint in BODY})
            self.assertEqual(motion._expression_phase, phase)
        motion.resume_from(measured)
        resumed = self.step(motion, measured)
        for joint in BODY:
            self.assertLessEqual(abs(resumed[joint] - measured[joint]), 0.15000001)
        self.assertEqual(motion._origin, origin)
        self.assertEqual(motion._bounds, bounds)

    def test_body_pause_leaves_independent_gaze_and_hand_channels_working(self):
        motion, measured = self.motion(), dict(self.initial)
        for _ in range(20):
            targets = self.step(motion, measured, expression_active=False,
                                gaze_delta=(0.2, 0.0), hand_open=1.0, hand_roll=0.3)
            for joint in BODY:
                self.assertEqual(targets[joint], self.initial[joint])
            measured.update(targets)
        self.assertGreater(measured[YAW], self.initial[YAW])
        self.assertGreater(measured[GRIPPER], self.initial[GRIPPER])
        self.assertNotIn(PITCH, targets)

    def test_skill_parameters_reject_invalid_values_without_resetting_phase(self):
        motion = self.motion()
        for behavior, intensity in (("unknown", 1.0), (None, 1.0), ("attend", -0.1),
                                    ("happy", 1.01), ("rest", math.nan), ("listen", True)):
            with self.subTest(behavior=behavior, intensity=intensity), self.assertRaises(ValueError):
                motion.set_behavior(behavior, intensity)
        self.assertEqual(motion.active_behavior, "attend")
        self.assertEqual(motion._expression_phase, 0.0)


if __name__ == "__main__":
    unittest.main()
