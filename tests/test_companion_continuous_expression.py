"""Continuous body profiles with simulated encoders; no camera or serial I/O."""
import math
import unittest

from so101_human_follow.companion import CompanionMotion


YAW, SHOULDER, ELBOW = "shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos"
PITCH, ROLL, GRIPPER = "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"
BODY = (SHOULDER, ELBOW)
RATIO = 1.05 / 1.02


class ContinuousExpressionTest(unittest.TestCase):
    def setUp(self):
        self.initial = {YAW: -25.0, SHOULDER: -30.0, ELBOW: 4.0,
                        PITCH: -98.0, ROLL: 20.0, GRIPPER: 25.0}
        self.limits = {joint: (-100.0, 100.0) for joint in self.initial}
        self.limits[GRIPPER] = (0.0, 100.0)

    def motion(self, *, initial=None, limits=None, **changes):
        options = dict(face_only=True, gaze_axes=(YAW,), expressive=True,
                       hand_interaction=True, continuous_expression=True)
        options.update(changes)
        return CompanionMotion(initial or self.initial, limits or self.limits, **options)

    def step(self, motion, measured, **changes):
        options = dict(face_target=(0.5, 0.5), gaze_delta=(0.0, 0.0),
                       measured_positions=measured, max_command_lead=1.0)
        options.update(changes)
        return motion.step(0.05, **options)

    def net_pitch(self, pose, origin=None):
        origin = origin or self.initial
        return 1.05 * (pose[SHOULDER] - origin[SHOULDER]) + 1.02 * (pose[ELBOW] - origin[ELBOW])

    def test_safe_cycle_is_visible_single_sided_compensated_and_returns_in_ten_seconds(self):
        motion, measured = self.motion(), dict(self.initial)
        samples = []
        for _ in range(400):
            targets = self.step(motion, measured)
            self.assertNotIn(PITCH, targets)
            self.assertEqual(targets[YAW], self.initial[YAW])
            for joint in BODY:
                self.assertLessEqual(abs(targets[joint] - measured[joint]), 3.0 * 0.05 + 1e-9)
            self.assertAlmostEqual(self.net_pitch(targets), 0.0, places=10)
            measured.update(targets)
            samples.append(measured[SHOULDER] - self.initial[SHOULDER])
        self.assertGreaterEqual(min(samples), -1e-9)
        self.assertAlmostEqual(max(samples), 8.0, places=7)
        self.assertAlmostEqual(samples[199], 0.0, places=7)
        self.assertAlmostEqual(samples[399], 0.0, places=7)

    def test_slow_scene_uses_a_four_unit_fourteen_second_cycle(self):
        motion, measured = self.motion(), dict(self.initial)
        offsets = []
        for _ in range(280):
            targets = self.step(motion, measured, amplitude=0.6)
            self.assertAlmostEqual(self.net_pitch(targets), 0.0, places=10)
            measured.update(targets)
            offsets.append(measured[SHOULDER] - self.initial[SHOULDER])
        self.assertAlmostEqual(max(offsets), 4.0, places=7)
        self.assertAlmostEqual(offsets[139], 4.0, places=7)
        self.assertAlmostEqual(offsets[-1], 0.0, places=7)

    def test_direction_and_stroke_use_the_pair_room_without_independent_clipping(self):
        cases = [
            ({**self.initial, SHOULDER: 99.5}, self.limits, -1, 8.0),
            (self.initial, {**self.limits, ELBOW: (3.1, 4.5)}, 1, 0.9 / RATIO),
        ]
        for initial, limits, direction, expected in cases:
            with self.subTest(initial=initial, limits=limits):
                motion, measured = self.motion(initial=initial, limits=limits), dict(initial)
                excursions = []
                for _ in range(200):
                    targets = self.step(motion, measured)
                    self.assertAlmostEqual(self.net_pitch(targets, initial), 0.0, places=10)
                    for joint in BODY:
                        self.assertTrue(limits[joint][0] <= targets[joint] <= limits[joint][1])
                    excursions.append(direction * (targets[SHOULDER] - initial[SHOULDER]))
                    measured.update(targets)
                self.assertGreaterEqual(min(excursions), -1e-9)
                self.assertAlmostEqual(max(excursions), expected, places=7)

    def test_face_loss_edges_search_and_hand_intent_do_not_suppress_the_body(self):
        for changes in (dict(face_target=None), dict(face_target=(0.9, 0.8)),
                        dict(face_target=None, search=True),
                        dict(hand_open=0.8, hand_roll=0.2, hand_priority_active=True)):
            with self.subTest(changes=changes):
                motion, measured = self.motion(), dict(self.initial)
                for _ in range(60):
                    targets = self.step(motion, measured, **changes)
                    self.assertNotIn(PITCH, targets)
                    measured.update(targets)
                self.assertGreater(abs(measured[SHOULDER] - self.initial[SHOULDER]), 3.0)
                if changes.get("hand_open") is not None:
                    self.assertEqual(set(motion.hand_active_joints), {ROLL, GRIPPER})

    def test_expression_activity_is_a_hard_hold_and_freezes_profile_time(self):
        motion, measured = self.motion(), dict(self.initial)
        for _ in range(55):
            measured.update(self.step(motion, measured))
        phase, stroke, period = motion._expression_phase, motion._continuous_stroke, motion._continuous_period
        held = {joint: measured[joint] for joint in BODY}
        for _ in range(80):
            targets = self.step(motion, measured, face_target=None, amplitude=0.6,
                                hand_open=1.0, expression_active=False)
            self.assertEqual({joint: targets[joint] for joint in BODY}, held)
            measured.update(targets)
        self.assertEqual((motion._expression_phase, motion._continuous_stroke, motion._continuous_period),
                         (phase, stroke, period))
        targets = self.step(motion, measured)
        for joint in BODY:
            self.assertLessEqual(abs(targets[joint] - measured[joint]), 0.15 + 1e-9)

    def test_style_amplitude_and_max_step_changes_keep_phase_and_shared_limits(self):
        motion, measured = self.motion(), dict(self.initial)
        for _ in range(90):
            measured.update(self.step(motion, measured))
        for index in range(160):
            phase = motion._expression_phase
            motion.set_expression_style(("happy", "cute", "curious", "encouraging")[index % 4])
            self.assertEqual(motion._expression_phase, phase)
            targets = self.step(motion, measured, amplitude=0.6 if index % 2 else 1.0, max_step=0.02)
            for joint in BODY:
                self.assertLessEqual(abs(targets[joint] - measured[joint]), 0.020000001)
                self.assertLessEqual(abs(targets[joint] - self.initial[joint]), 8.0 * RATIO + 1e-9)
            self.assertAlmostEqual(self.net_pitch(targets), 0.0, places=10)
            measured.update(targets)

    def test_switching_to_slow_immediately_reduces_speed_without_resetting_phase(self):
        motion, measured = self.motion(), dict(self.initial)
        for _ in range(100):
            measured.update(self.step(motion, measured))
        phase = motion._expression_phase
        targets = self.step(motion, measured, amplitude=0.6)
        self.assertGreater(motion._expression_phase, phase)
        for joint in BODY:
            self.assertLessEqual(abs(targets[joint] - measured[joint]), 3.0 * 0.6 * 0.05 + 1e-9)
        self.assertAlmostEqual(self.net_pitch(targets), 0.0, places=10)

    def test_frozen_encoders_and_resume_have_no_unbounded_lead_or_rebased_origin(self):
        motion = self.motion()
        origin, bounds = dict(motion._origin), dict(motion._bounds)
        for _ in range(800):
            targets = self.step(motion, self.initial)
            for joint in BODY:
                self.assertLessEqual(abs(targets[joint] - self.initial[joint]), 3.000000001)
            self.assertAlmostEqual(self.net_pitch(targets), 0.0, places=10)
        measured = {**self.initial, SHOULDER: self.initial[SHOULDER] + 0.6,
                    ELBOW: self.initial[ELBOW] - 0.3}
        for _ in range(3):
            motion.resume_from(measured)
            old_net = abs(self.net_pitch(measured))
            targets = self.step(motion, measured)
            for joint in BODY:
                self.assertLessEqual(abs(targets[joint] - measured[joint]), 0.150000001)
            self.assertLessEqual(abs(self.net_pitch(targets)), old_net + 1e-9)
            measured.update(targets)
            self.assertEqual(motion._origin, origin)
            self.assertEqual(motion._bounds, bounds)

    def test_outside_session_body_pose_is_held_without_a_blind_return(self):
        motion = self.motion()
        measured = {**self.initial, SHOULDER: self.initial[SHOULDER] + 13.0}
        motion.resume_from(measured)
        for _ in range(10):
            targets = self.step(motion, measured)
            self.assertEqual({joint: targets[joint] for joint in BODY}, {joint: measured[joint] for joint in BODY})
        self.assertEqual(motion._origin[SHOULDER], self.initial[SHOULDER])

    def test_small_configured_body_lead_is_shared_without_restricting_hand_speed(self):
        motion = self.motion()
        previous_gripper = self.initial[GRIPPER]
        hand_moved = False
        for _ in range(400):
            targets = self.step(motion, self.initial, hand_open=1.0, expression_command_lead=0.1)
            for joint in BODY:
                self.assertLessEqual(abs(targets[joint] - self.initial[joint]), 0.100000001)
            self.assertAlmostEqual(self.net_pitch(targets), 0.0, places=10)
            hand_moved |= abs(targets[GRIPPER] - previous_gripper) > 0.1
            previous_gripper = targets[GRIPPER]
        self.assertTrue(hand_moved, "the body-only cap must not slow the hand channel")

    def test_reducing_body_lead_cancels_an_old_goal_before_using_the_smaller_cap(self):
        motion = self.motion()
        for _ in range(60):
            self.step(motion, self.initial)
        for _ in range(80):
            targets = self.step(motion, self.initial, expression_command_lead=0.1)
            for joint in BODY:
                self.assertLessEqual(abs(targets[joint] - self.initial[joint]), 0.100000001)
            self.assertAlmostEqual(self.net_pitch(targets), 0.0, places=10)

    def test_unavailable_pair_never_outputs_one_body_axis(self):
        motion = self.motion(limits={joint: value for joint, value in self.limits.items() if joint != ELBOW})
        targets = self.step(motion, self.initial, face_target=None)
        self.assertFalse(set(BODY) & set(targets))

    def test_mode_and_activity_parameters_are_validated_before_advancing(self):
        for value in (1, 0, None, "true"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.motion(continuous_expression=value)
        with self.assertRaises(ValueError):
            self.motion(expressive=False)
        motion = self.motion()
        for changes in (dict(expression_active=1), dict(amplitude=math.nan), dict(max_step=-1.0),
                        *(dict(expression_command_lead=value) for value in (0, -0.1, 3.1, math.nan, math.inf, True))):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    self.step(motion, self.initial, **changes)
                self.assertEqual(motion._expression_phase, 0.0)
        with self.assertRaises(ValueError):
            motion.set_expression_style("unbounded")


if __name__ == "__main__":
    unittest.main()
