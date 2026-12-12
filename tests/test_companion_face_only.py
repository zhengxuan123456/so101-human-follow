"""Face-only motion composition, with encoder dictionaries and no hardware."""

import math
import unittest

from so101_human_follow.companion import CompanionMotion, CompanionRangeError


YAW = "shoulder_pan.pos"
PITCH = "wrist_flex.pos"
SHOULDER = "shoulder_lift.pos"
ELBOW = "elbow_flex.pos"
ROLL = "wrist_roll.pos"
GRIPPER = "gripper.pos"


class CompanionFaceOnlyTest(unittest.TestCase):
    def setUp(self):
        self.positions = {YAW: -3.0, PITCH: 5.0, SHOULDER: 10.0, ELBOW: -15.0,
                          ROLL: 4.0, GRIPPER: 50.0}
        self.limits = {joint: (-100.0, 100.0) for joint in self.positions}
        self.limits[GRIPPER] = (0.0, 100.0)

    def test_face_only_accepts_just_the_two_camera_axes(self):
        measured = {joint: self.positions[joint] for joint in (YAW, PITCH)}
        limits = {joint: self.limits[joint] for joint in measured}
        motion = CompanionMotion(measured, limits, face_only=True)
        self.assertEqual(motion.measured_positions(measured), measured)
        self.assertEqual(set(motion.gaze_bounds), {YAW, PITCH})
        targets = motion.step(0.05, face_target=(0.3, 0.7), gaze_delta=(0.2, -0.15), max_step=0.3)
        self.assertEqual(set(targets), {YAW, PITCH})
        self.assertAlmostEqual(targets[YAW], measured[YAW] + 0.2)
        self.assertAlmostEqual(targets[PITCH], measured[PITCH] - 0.15)

    def test_hand_inputs_never_add_gripper_or_body_targets(self):
        for hand in (None, 0.0, 0.5, 1.0, math.nan, math.inf, "open", {}, []):
            with self.subTest(hand=hand):
                motion = CompanionMotion(self.positions, self.limits, face_only=True)
                previous = {joint: self.positions[joint] for joint in (YAW, PITCH)}
                for _ in range(5):
                    targets = motion.step(0.05, face_target=(0.3, 0.7), gaze_delta=(0.2, -0.15),
                                          hand_open=hand, max_step=0.1)
                    self.assertEqual(set(targets), {YAW, PITCH})
                    for joint, target in targets.items():
                        self.assertLessEqual(abs(target - previous[joint]), 0.1 + 1e-12)
                    previous = targets
                    self.assertFalse(motion.gripper_active)
                self.assertEqual(motion.gripper_targets(0.05, hand, 1.0, 0.1), {})

    def test_missing_face_holds_even_with_hand_input_and_a_camera_correction(self):
        motion = CompanionMotion(self.positions, self.limits, face_only=True)
        motion.step(0.05, face_target=(0.4, 0.6), gaze_delta=(0.2, 0.2), hand_open=0.8)
        for hand in (None, 0.0, 1.0):
            self.assertEqual(motion.step(0.05, face_target=None, hand_open=hand,
                                         gaze_delta=(1.0, 1.0)), {})
            self.assertFalse(motion.gripper_active)

    def test_centered_face_does_not_generate_an_expressive_body_cycle(self):
        motion = CompanionMotion(self.positions, self.limits, face_only=True)
        expected = {joint: self.positions[joint] for joint in (YAW, PITCH)}
        for _ in range(180):
            targets = motion.step(0.05, face_target=(0.5, 0.5), hand_open=0.8, gaze_delta=(0.0, 0.0))
            self.assertEqual(targets, expected)
            self.assertFalse(motion.gripper_active)

    def test_unused_body_positions_do_not_enter_bounds_or_resume_compensation(self):
        initial = {**self.positions, SHOULDER: math.nan, ELBOW: -999.0, ROLL: math.inf, GRIPPER: math.nan}
        motion = CompanionMotion(initial, self.limits, face_only=True)
        current = {YAW: -1.0, PITCH: 2.0}
        self.assertEqual(motion.measured_positions(current), current)
        motion.resume_from(current)
        targets = motion.step(0.05, face_target=(0.5, 0.5), gaze_delta=(0.0, 0.0), hand_open=1.0)
        self.assertEqual(targets, current)
        self.assertEqual(set(targets), {YAW, PITCH}, "slew's cached positions must not leak body axes")

    def test_explicit_search_remains_bounded_to_the_camera_axes(self):
        for vertical in (False, True):
            with self.subTest(vertical=vertical):
                motion = CompanionMotion(self.positions, self.limits, face_only=True)
                previous = {joint: self.positions[joint] for joint in (YAW, PITCH)}
                for _ in range(100):
                    targets = motion.step(0.05, face_target=None, search=True, search_vertical=vertical,
                                          hand_open=1.0, max_step=0.1)
                    self.assertEqual(set(targets), {YAW, PITCH} if vertical else {YAW})
                    for joint, target in targets.items():
                        low, high = motion.gaze_bounds[joint]
                        self.assertTrue(low <= target <= high)
                        self.assertLessEqual(abs(target - previous[joint]), 0.1 + 1e-12)
                        previous[joint] = target
                    self.assertFalse(motion.gripper_active)

    def test_camera_axis_feedback_and_range_guards_remain_active(self):
        motion = CompanionMotion(self.positions, self.limits, face_only=True)
        with self.assertRaises(ValueError):
            motion.measured_positions({YAW: 0.0})
        with self.assertRaises(CompanionRangeError):
            motion.measured_positions({YAW: 0.0, PITCH: 100.1})
        blocked = CompanionMotion({**self.positions, YAW: -100.1}, self.limits, face_only=True)
        self.assertFalse(blocked.tracks_yaw)
        self.assertIn(YAW, blocked.blocked_joints)
        targets = blocked.step(0.05, face_target=(0.6, 0.4), gaze_delta=(0.2, 0.2))
        self.assertEqual(set(targets), {PITCH})

    def test_default_mode_preserves_body_and_gripper_composition(self):
        default = CompanionMotion(self.positions, self.limits)
        explicit = CompanionMotion(self.positions, self.limits, face_only=False)
        shoulder_samples = []
        for _ in range(100):
            inputs = dict(face_target=(0.5, 0.5), gaze_delta=(0.02, -0.02), hand_open=0.8, max_step=0.5)
            targets = default.step(0.05, **inputs)
            self.assertEqual(targets, explicit.step(0.05, **inputs))
            self.assertEqual(set(targets), {YAW, PITCH, SHOULDER, ELBOW, GRIPPER})
            shoulder_samples.append(targets[SHOULDER])
            self.assertTrue(default.gripper_active)
        self.assertGreater(max(shoulder_samples) - min(shoulder_samples), 1.0)

    def test_horizontal_face_only_never_caches_or_outputs_the_pitch_axis(self):
        motion = CompanionMotion({YAW: -3.0}, {YAW: (-100.0, 100.0)},
                                 face_only=True, gaze_axes=(YAW,))
        self.assertFalse(motion.tracks_pitch)
        self.assertEqual(set(motion.gaze_bounds), {YAW})
        for _ in range(50):
            targets = motion.step(0.05, face_target=(0.3, 0.7), gaze_delta=(0.2, 0.2),
                                  hand_open=1.0, max_step=0.1)
            self.assertEqual(set(targets), {YAW})
        motion.resume_from({YAW: -1.0, PITCH: math.nan, SHOULDER: math.nan})
        self.assertEqual(motion.measured_positions({YAW: -1.0}), {YAW: -1.0})
        self.assertEqual(set(motion.step(0.05, face_target=(0.5, 0.5), gaze_delta=(0.0, 0.0))), {YAW})
        self.assertEqual(set(motion.step(0.05, face_target=None, search=True, search_vertical=True)), {YAW})
        self.assertEqual(motion.step(0.05, face_target=None, hand_open=0.8), {})

    def test_invalid_camera_axis_selection_fails_explicitly(self):
        for axes in ((), (YAW, YAW), (SHOULDER,), [YAW]):
            with self.subTest(axes=axes), self.assertRaises(ValueError):
                CompanionMotion(self.positions, self.limits, face_only=True, gaze_axes=axes)
        with self.assertRaises(ValueError):
            CompanionMotion(self.positions, self.limits, gaze_axes=(YAW,))

    def horizontal_motion(self):
        return CompanionMotion({YAW: 0.0}, {YAW: (-100.0, 100.0)},
                               face_only=True, gaze_axes=(YAW,))

    def test_horizontal_pacing_keeps_one_goal_until_encoder_frees_budget(self):
        motion = self.horizontal_motion()
        inputs = dict(face_target=(0.8, 0.5), gaze_delta=(0.4, 0.0), max_command_lead=1.0)
        outputs = [motion.step(0.1, measured_positions={YAW: 0.0}, **inputs)[YAW] for _ in range(20)]
        self.assertAlmostEqual(outputs[-1], 1.0)
        self.assertTrue(all(abs(value) <= 1.0 for value in outputs))
        self.assertEqual(outputs[3:], [1.0] * len(outputs[3:]))
        target = motion.step(0.1, measured_positions={YAW: 0.3}, **inputs)
        self.assertAlmostEqual(target[YAW], 1.3)
        reverse = motion.step(0.1, measured_positions={YAW: 0.3},
                              **{**inputs, "gaze_delta": (-0.4, 0.0)})
        self.assertAlmostEqual(reverse[YAW], 0.9)

    def test_horizontal_slew_and_feedback_never_build_an_unsent_forward_integral(self):
        motion = self.horizontal_motion()
        inputs = dict(face_target=(0.8, 0.5), measured_positions={YAW: 0.0},
                      max_command_lead=1.0, max_step=0.02)
        for _ in range(5):
            result = motion.step(0.1, gaze_delta=(0.5, 0.0), **inputs)
        self.assertAlmostEqual(result[YAW], 0.1)
        result = motion.step(0.1, gaze_delta=(-0.5, 0.0), **inputs)
        self.assertAlmostEqual(result[YAW], 0.08, msg="reversal unloads the last emitted goal immediately")
        self.assertAlmostEqual(motion._yaw_trim, result[YAW])

    def test_horizontal_small_steps_accumulate_and_slow_amplitude_scales_only_yaw(self):
        normal, slow = self.horizontal_motion(), self.horizontal_motion()
        inputs = dict(face_target=(0.6, 0.5), gaze_delta=(0.02, 0.9),
                      measured_positions={YAW: 0.0}, max_command_lead=1.0)
        for _ in range(20):
            normal_goal = normal.step(0.1, amplitude=1.0, **inputs)
            slow_goal = slow.step(0.1, amplitude=0.6, **inputs)
            self.assertEqual(set(normal_goal), {YAW})
        self.assertAlmostEqual(normal_goal[YAW], 0.4)
        self.assertAlmostEqual(slow_goal[YAW], 0.24)

    def test_horizontal_explicit_search_retains_same_measured_lead_budget(self):
        motion = self.horizontal_motion()
        for _ in range(10):
            result = motion.step(0.1, face_target=None, search=True, search_vertical=True,
                                 measured_positions={YAW: 0.0}, max_command_lead=1.0)
            self.assertEqual(set(result), {YAW})
            self.assertLessEqual(abs(result[YAW]), 1.0)
        self.assertAlmostEqual(result[YAW], 1.0)

    def test_horizontal_pacing_rejects_partial_invalid_or_expanded_feedback_inputs(self):
        for updates in ({"measured_positions": {YAW: 0.0}}, {"max_command_lead": 1.0},
                        {"measured_positions": {YAW: math.nan}, "max_command_lead": 1.0},
                        {"measured_positions": {YAW: 0.0}, "max_command_lead": 1.21},
                        {"measured_positions": {YAW: 0.0}, "max_command_lead": True}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                self.horizontal_motion().step(0.1, face_target=(0.8, 0.5), **updates)

    def test_horizontal_verified_breakaway_allowance_still_stops_at_fixed_budget(self):
        motion = self.horizontal_motion()
        outputs = [motion.step(0.1, face_target=(0.8, 0.5), gaze_delta=(0.4, 0.0),
                               measured_positions={YAW: 0.0}, max_command_lead=1.15)[YAW]
                   for _ in range(20)]
        self.assertAlmostEqual(outputs[-1], 1.15)
        self.assertTrue(all(abs(value) <= 1.15 for value in outputs))
        self.assertLess(outputs[-1], 1.25)


if __name__ == "__main__":
    unittest.main()
