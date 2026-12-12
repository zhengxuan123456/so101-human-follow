"""Horizontal body expressions coexist with a stationary visible hand."""
import unittest

from so101_human_follow.companion import CompanionMotion


YAW, SHOULDER, ELBOW = "shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos"
WRIST, ROLL, GRIPPER = "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"
BODY = (SHOULDER, ELBOW)


class CompanionExpressionContinuityTest(unittest.TestCase):
    def setUp(self):
        self.initial = {YAW: -25.0, SHOULDER: -30.0, ELBOW: 4.0,
                        WRIST: -98.0, ROLL: 20.0, GRIPPER: 25.0}
        self.limits = {joint: (-100.0, 100.0) for joint in self.initial}
        self.limits[GRIPPER] = (0.0, 100.0)

    def motion(self):
        return CompanionMotion(self.initial, self.limits, face_only=True,
                               gaze_axes=(YAW,), expressive=True, hand_interaction=True)

    def step(self, motion, measured, **updates):
        arguments = dict(face_target=(0.5, 0.5), gaze_delta=(0.0, 0.0),
                         measured_positions=measured, max_command_lead=1.0,
                         hand_open=0.6, hand_roll=0.2)
        arguments.update(updates)
        return motion.step(0.05, **arguments)

    def test_stationary_hand_keeps_its_channels_while_body_cycles(self):
        motion, measured = self.motion(), dict(self.initial)
        excursions = {joint: [] for joint in BODY}
        for _ in range(320):
            targets = self.step(motion, measured, hand_priority_active=False)
            self.assertTrue(motion.hand_active)
            self.assertEqual(set(motion.hand_active_joints), {ROLL, GRIPPER})
            self.assertNotIn(WRIST, targets)
            self.assertEqual(targets[YAW], self.initial[YAW])
            for joint in BODY:
                self.assertLessEqual(abs(targets[joint] - measured[joint]), 0.05000001)
                self.assertLessEqual(abs(targets[joint] - self.initial[joint]), 1.50000001)
                excursions[joint].append(targets[joint])
            measured.update(targets)
        for values in excursions.values():
            self.assertGreater(max(values) - min(values), 2.0)

    def test_active_hand_intent_holds_body_then_resumes_without_a_jump(self):
        motion, measured = self.motion(), dict(self.initial)
        bounds = dict(motion._bounds)
        for _ in range(24):
            measured.update(self.step(motion, measured, hand_priority_active=False, hand_open=0.0))
        held_body = {joint: measured[joint] for joint in BODY}
        before_gripper = measured[GRIPPER]
        for _ in range(20):
            targets = self.step(motion, measured, hand_priority_active=True,
                                hand_open=1.0, hand_roll=0.5)
            self.assertEqual({joint: targets[joint] for joint in BODY}, held_body)
            measured.update(targets)
        self.assertGreater(measured[GRIPPER], before_gripper)
        targets = self.step(motion, measured, hand_priority_active=False,
                            hand_open=1.0, hand_roll=0.5)
        self.assertTrue(any(abs(targets[joint] - held_body[joint]) > 0.001 for joint in BODY))
        for joint in BODY:
            self.assertLessEqual(abs(targets[joint] - measured[joint]), 0.05000001)
        self.assertEqual(motion._bounds, bounds)

    def test_omitted_intent_preserves_original_visible_hand_priority(self):
        motion, measured = self.motion(), dict(self.initial)
        for _ in range(60):
            targets = self.step(motion, measured)
            self.assertEqual({joint: targets[joint] for joint in BODY},
                             {joint: self.initial[joint] for joint in BODY})
            measured.update(targets)

    def test_vertical_offset_does_not_block_horizontal_expression(self):
        for vertical in (0.2, 0.8):
            with self.subTest(vertical=vertical):
                motion, measured = self.motion(), dict(self.initial)
                for _ in range(30):
                    measured.update(self.step(motion, measured, face_target=(0.5, vertical),
                                              hand_priority_active=False))
                self.assertGreater(abs(measured[SHOULDER] - self.initial[SHOULDER]), 0.5)
                self.assertNotIn(WRIST, motion.active_joints)

    def test_missing_face_search_and_horizontal_edge_still_hold_body(self):
        for changes in (dict(face_target=(0.8, 0.5)), dict(face_target=None),
                        dict(face_target=None, search=True)):
            with self.subTest(changes=changes):
                motion, measured = self.motion(), dict(self.initial)
                for _ in range(30):
                    measured.update(self.step(motion, measured, hand_priority_active=False))
                targets = self.step(motion, measured, hand_priority_active=False, **changes)
                self.assertEqual({joint: targets[joint] for joint in BODY},
                                 {joint: measured[joint] for joint in BODY})

    def test_encoder_stall_and_resume_do_not_widen_the_session(self):
        motion = self.motion()
        bounds = dict(motion._bounds)
        for _ in range(200):
            targets = self.step(motion, self.initial, hand_priority_active=False)
            for joint in BODY:
                self.assertLessEqual(abs(targets[joint] - self.initial[joint]), 0.50000001)
        measured = {**self.initial, SHOULDER: self.initial[SHOULDER] + 0.3,
                    ELBOW: self.initial[ELBOW] - 0.3}
        for _ in range(3):
            motion.resume_from(measured)
            for _ in range(180):
                targets = self.step(motion, measured, hand_priority_active=False)
                for joint in BODY:
                    self.assertLessEqual(abs(targets[joint] - measured[joint]), 0.05000001)
                    self.assertTrue(bounds[joint][0] <= targets[joint] <= bounds[joint][1])
                measured.update(targets)
            self.assertEqual(motion._bounds, bounds)

    def test_invalid_priority_values_are_rejected_before_motion(self):
        for priority in (0, 1, "false", [], {}):
            with self.subTest(priority=priority):
                motion = self.motion()
                before = dict(motion._last_positions)
                with self.assertRaises(ValueError):
                    self.step(motion, self.initial, hand_priority_active=priority)
                self.assertEqual(motion._last_positions, before)


if __name__ == "__main__":
    unittest.main()
