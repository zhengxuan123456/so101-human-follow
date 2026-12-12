"""Independent hand channels and bounded gaze composition, without hardware."""
import math
import unittest

from so101_human_follow.companion import CompanionMotion, CompanionRangeError


YAW, SHOULDER, ELBOW = "shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos"
WRIST, ROLL, GRIPPER = "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"


class CompanionHandInteractionTest(unittest.TestCase):
    def setUp(self):
        self.initial = {YAW: -25.0, SHOULDER: -30.0, ELBOW: 4.0,
                        WRIST: -98.0, ROLL: 20.0, GRIPPER: 25.0}
        self.limits = {joint: (-100.0, 100.0) for joint in self.initial}
        self.limits[GRIPPER] = (12.0, 78.0)

    def motion(self, **updates):
        args = dict(face_only=True, gaze_axes=(YAW,), hand_interaction=True)
        args.update(updates)
        return CompanionMotion(self.initial, self.limits, **args)

    def step(self, motion, measured=None, **updates):
        args = dict(face_target=(0.5, 0.5), gaze_delta=(0.0, 0.0),
                    measured_positions=self.initial if measured is None else measured,
                    max_command_lead=1.0)
        args.update(updates)
        return motion.step(0.05, **args)

    def test_default_horizontal_mode_ignores_hand_inputs(self):
        motion = self.motion(hand_interaction=False)
        targets = self.step(motion, hand_open=1.0, hand_roll=0.8)
        self.assertEqual(set(targets), {YAW})
        self.assertEqual(motion.hand_targets(0.05, measured_positions={}, hand_open=1.0), {})

    def test_open_close_reuses_range_margins_and_live_feedback(self):
        motion = self.motion()
        measured = dict(self.initial)
        for _ in range(35):
            targets = self.step(motion, measured, hand_open=1.0)
            self.assertLessEqual(abs(targets[GRIPPER] - measured[GRIPPER]), 3.00000001)
            measured.update(targets)
        self.assertAlmostEqual(measured[GRIPPER], 74.7)
        for _ in range(35):
            targets = self.step(motion, measured, hand_open=0.0)
            measured.update(targets)
        self.assertAlmostEqual(measured[GRIPPER], 15.3)
        inverted = self.motion(gripper_open_is_high=False)
        self.assertLess(self.step(inverted, hand_open=1.0)[GRIPPER], self.initial[GRIPPER])

    def test_first_roll_sample_is_neutral_and_mapping_direction_is_honored(self):
        for sign in (-1.0, 1.0):
            with self.subTest(sign=sign):
                motion = self.motion(hand_roll_gain=90.0, hand_roll_sign=sign)
                first = self.step(motion, hand_roll=0.4)
                self.assertEqual(first[ROLL], self.initial[ROLL])
                moved = self.step(motion, hand_roll=0.8)
                self.assertGreater(sign * (moved[ROLL] - self.initial[ROLL]), 0.0)
                self.assertEqual(motion.hand_active_joints, (ROLL,))

    def test_roll_wrap_does_not_command_a_full_rotation(self):
        motion = self.motion()
        self.step(motion, hand_roll=0.99)
        targets = self.step(motion, hand_roll=-0.99)
        self.assertAlmostEqual(targets[ROLL], self.initial[ROLL])
        targets = self.step(motion, hand_roll=-0.95)
        self.assertGreater(targets[ROLL], self.initial[ROLL])
        self.assertLessEqual(targets[ROLL] - self.initial[ROLL], 0.60000001)

    def test_roll_travel_speed_and_encoder_lead_remain_bounded(self):
        motion = self.motion()
        measured = dict(self.initial)
        self.step(motion, measured, hand_roll=0.0)
        for _ in range(50):
            targets = self.step(motion, measured, hand_roll=0.8)
            self.assertLessEqual(abs(targets[ROLL] - measured[ROLL]), 0.60000001)
            self.assertLessEqual(abs(targets[ROLL] - self.initial[ROLL]), 6.00000001)
            measured.update(targets)
        self.assertAlmostEqual(measured[ROLL], self.initial[ROLL] + 6.0)
        motion = self.motion()
        self.step(motion, hand_roll=0.0)
        for _ in range(40):
            targets = self.step(motion, hand_roll=0.8, hand_open=1.0)
            self.assertLessEqual(abs(targets[ROLL] - self.initial[ROLL]), 1.00000001)
            self.assertLessEqual(abs(targets[GRIPPER] - self.initial[GRIPPER]), 8.00000001)

    def test_loss_holds_actual_and_reacquisition_rebases_roll_without_jump(self):
        motion = self.motion()
        self.step(motion, hand_roll=0.0, hand_open=1.0)
        for _ in range(3):
            self.step(motion, hand_roll=0.5, hand_open=1.0)
        actual = {**self.initial, ROLL: 20.4, GRIPPER: 26.0}
        held = motion.hand_targets(0.05, measured_positions=actual)
        self.assertEqual(held, {ROLL: 20.4, GRIPPER: 26.0})
        self.assertFalse(motion.hand_active)
        self.assertEqual(motion.hand_active_joints, ())
        resumed = motion.hand_targets(0.05, measured_positions=actual, hand_roll=-0.7)
        self.assertEqual(resumed[ROLL], actual[ROLL])
        self.assertEqual(resumed[GRIPPER], actual[GRIPPER])

    def test_invalid_hand_values_hold_only_the_missing_channel(self):
        for invalid in (None, math.nan, math.inf, "open", {}, [], True, 2.0):
            with self.subTest(invalid=invalid):
                motion = self.motion()
                self.step(motion, hand_roll=0.0)
                targets = self.step(motion, hand_roll=invalid, hand_open=1.0)
                self.assertEqual(targets[ROLL], self.initial[ROLL])
                self.assertGreater(targets[GRIPPER], self.initial[GRIPPER])
                self.assertEqual(motion.hand_active_joints, (GRIPPER,))
                targets = self.step(motion, hand_roll=0.8, hand_open=invalid)
                self.assertEqual(targets[GRIPPER], self.initial[GRIPPER])

    def test_hand_targets_can_run_without_face_yaw_or_body_feedback(self):
        motion = self.motion(expressive=True)
        targets = motion.hand_targets(0.05, measured_positions={ROLL: 20.0, GRIPPER: 25.0},
                                      hand_roll=0.3, hand_open=1.0)
        self.assertEqual(set(targets), {ROLL, GRIPPER})
        self.assertNotIn(YAW, targets)
        self.assertNotIn(WRIST, targets)
        self.assertNotIn(SHOULDER, targets)

    def test_reliable_hand_pauses_expression_and_body_resumes_on_loss(self):
        motion = self.motion(expressive=True)
        for _ in range(20):
            targets = self.step(motion, hand_roll=0.1, hand_open=1.0)
            self.assertEqual(targets[SHOULDER], self.initial[SHOULDER])
            self.assertEqual(targets[ELBOW], self.initial[ELBOW])
        targets = self.step(motion)
        self.assertFalse(motion.hand_active)
        self.assertGreater(targets[SHOULDER], self.initial[SHOULDER])
        self.assertLess(targets[ELBOW], self.initial[ELBOW])

    def test_face_loss_and_search_keep_hand_interaction_without_id4(self):
        motion = self.motion(expressive=True)
        for search in (False, True):
            targets = self.step(motion, face_target=None, search=search, hand_open=1.0)
            self.assertGreater(targets[GRIPPER], self.initial[GRIPPER])
            self.assertEqual(targets[SHOULDER], self.initial[SHOULDER])
            self.assertNotIn(WRIST, targets)

    def test_unavailable_hand_axes_degrade_individually(self):
        for unavailable, remaining in ((ROLL, GRIPPER), (GRIPPER, ROLL)):
            with self.subTest(unavailable=unavailable):
                original = dict(self.limits)
                self.limits.pop(unavailable)
                motion = self.motion()
                self.assertNotIn(unavailable, motion.active_joints)
                self.assertIn(remaining, motion.active_joints)
                targets = self.step(motion, hand_open=1.0, hand_roll=0.0)
                self.assertEqual(set(targets), {YAW, remaining})
                self.limits = original

    def test_resume_and_invalid_feedback_do_not_replay_stale_roll_neutral(self):
        motion = self.motion()
        self.step(motion, hand_roll=0.1)
        actual = {**self.initial, ROLL: 22.0, GRIPPER: 30.0}
        bounds = dict(motion._bounds)
        motion.resume_from(actual)
        self.assertEqual(self.step(motion, actual, hand_roll=-0.6)[ROLL], 22.0)
        self.assertEqual(motion._bounds, bounds)
        with self.assertRaises(CompanionRangeError):
            motion.hand_targets(0.05, measured_positions={ROLL: 20.0, GRIPPER: 100.0}, hand_open=1.0)
        with self.assertRaises(ValueError):
            motion.hand_targets(0.05, measured_positions={ROLL: math.nan, GRIPPER: 25.0})

    def test_mode_and_mapping_validation_reject_invalid_inputs(self):
        for updates in (dict(hand_roll_gain=math.inf), dict(hand_roll_gain=0.0),
                        dict(hand_roll_sign=0.0), dict(hand_roll_sign=True)):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                self.motion(**updates)
        with self.assertRaises(ValueError):
            CompanionMotion(self.initial, self.limits, hand_interaction=True)
        with self.assertRaises(ValueError):
            self.motion().step(0.05, face_target=(0.5, 0.5))


if __name__ == "__main__":
    unittest.main()
