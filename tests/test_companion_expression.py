"""Small horizontal companion expressions with simulated encoder feedback."""
import math
import unittest

from so101_human_follow.companion import CompanionMotion, CompanionRangeError


YAW = "shoulder_pan.pos"
SHOULDER = "shoulder_lift.pos"
ELBOW = "elbow_flex.pos"
WRIST = "wrist_flex.pos"
ROLL = "wrist_roll.pos"
GRIPPER = "gripper.pos"
BODY = (SHOULDER, ELBOW)


class CompanionExpressionTest(unittest.TestCase):
    def setUp(self):
        self.initial = {YAW: -30.0, SHOULDER: -35.0, ELBOW: 5.0,
                        WRIST: -98.0, ROLL: 20.0, GRIPPER: 22.0}
        self.limits = {joint: (-100.0, 100.0) for joint in self.initial}
        self.limits[GRIPPER] = (0.0, 100.0)

    def motion(self, *, expressive=True, initial=None, limits=None):
        return CompanionMotion(initial or self.initial, limits or self.limits,
                               face_only=True, gaze_axes=(YAW,), expressive=expressive)

    def step(self, motion, measured, **updates):
        args = dict(face_target=(0.5, 0.5), gaze_delta=(0.0, 0.0),
                    measured_positions=measured, max_command_lead=1.0)
        args.update(updates)
        return motion.step(0.05, **args)

    def test_default_horizontal_mode_still_uses_yaw_alone(self):
        motion = self.motion(expressive=False)
        self.assertEqual(motion.active_joints, (YAW,))
        for _ in range(60):
            self.assertEqual(set(self.step(motion, self.initial)), {YAW})

    def test_expression_uses_only_yaw_and_opposing_small_body_offsets(self):
        motion = self.motion()
        self.assertEqual(motion.active_joints, (YAW, *BODY))
        self.assertEqual(set(motion.gaze_bounds), {YAW})
        measured = dict(self.initial)
        excursions = {joint: [] for joint in BODY}
        for _ in range(220):
            targets = self.step(motion, measured)
            self.assertEqual(set(targets), {YAW, *BODY})
            for joint in BODY:
                self.assertLessEqual(abs(targets[joint] - measured[joint]), 0.050000001)
                self.assertLessEqual(abs(targets[joint] - self.initial[joint]), 1.500000001)
                excursions[joint].append(targets[joint] - self.initial[joint])
            self.assertLessEqual(abs(1.05 * excursions[SHOULDER][-1] + 1.02 * excursions[ELBOW][-1]), 0.055)
            measured.update(targets)
        for joint in BODY:
            self.assertGreater(max(excursions[joint]) - min(excursions[joint]), 1.0)
        self.assertNotIn(WRIST, motion.active_joints)
        self.assertNotIn(ROLL, motion.active_joints)
        self.assertNotIn(GRIPPER, motion.active_joints)

    def test_locked_body_encoders_limit_targets_to_half_a_unit(self):
        motion = self.motion()
        for _ in range(200):
            targets = self.step(motion, self.initial, gaze_delta=(0.3, 0.0))
            self.assertLessEqual(abs(targets[YAW] - self.initial[YAW]), 1.000000001)
            for joint in BODY:
                self.assertLessEqual(abs(targets[joint] - self.initial[joint]), 0.500000001)

    def test_edge_search_and_missing_face_cancel_body_goals_at_actual_position(self):
        for updates in (dict(face_target=(0.75, 0.5)),
                        dict(face_target=None, search=True), dict(face_target=None)):
            with self.subTest(updates=updates):
                motion = self.motion()
                for _ in range(10):
                    self.step(motion, self.initial)
                self.assertTrue(any(abs(motion._last_positions[j] - self.initial[j]) > 0.01 for j in BODY))
                targets = self.step(motion, self.initial, **updates)
                for joint in BODY:
                    self.assertEqual(targets[joint], self.initial[joint])
                self.assertNotIn(WRIST, targets)

    def test_invalid_or_unavailable_pair_degrades_to_horizontal_following(self):
        cases = (
            ({**self.initial, SHOULDER: math.nan}, self.limits),
            ({**self.initial, ELBOW: -101.0}, self.limits),
            ({key: value for key, value in self.initial.items() if key != ELBOW}, self.limits),
            (self.initial, {key: value for key, value in self.limits.items() if key != SHOULDER}),
            (self.initial, {**self.limits, ELBOW: (100.0, -100.0)}),
        )
        for initial, limits in cases:
            with self.subTest(initial=initial, limits=limits):
                motion = self.motion(initial=initial, limits=limits)
                self.assertEqual(motion.active_joints, (YAW,))
                self.assertEqual(set(self.step(motion, initial)), {YAW})

    def test_near_limit_pair_remains_inside_calibrated_and_original_session_bounds(self):
        initial = {**self.initial, SHOULDER: 99.8, ELBOW: -99.8}
        motion = self.motion(initial=initial)
        original_bounds = dict(motion._bounds)
        measured = dict(initial)
        for _ in range(90):
            targets = self.step(motion, measured)
            for joint in BODY:
                low, high = original_bounds[joint]
                self.assertLessEqual(low, targets[joint])
                self.assertLessEqual(targets[joint], high)
            measured.update(targets)
        motion.resume_from(measured)
        self.assertEqual(motion._bounds, original_bounds)

    def test_expression_requires_horizontal_paced_feedback_and_checks_active_encoders(self):
        with self.assertRaises(ValueError):
            CompanionMotion(self.initial, self.limits, expressive=True)
        with self.assertRaises(ValueError):
            CompanionMotion(self.initial, self.limits, face_only=True, expressive=True)
        with self.assertRaises(ValueError):
            self.motion().step(0.05, face_target=(0.5, 0.5))
        with self.assertRaises(ValueError):
            self.step(self.motion(), {**self.initial, ELBOW: math.nan})
        with self.assertRaises(CompanionRangeError):
            self.step(self.motion(), {**self.initial, ELBOW: 101.0})


if __name__ == "__main__":
    unittest.main()
