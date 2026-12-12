"""Plan-level disabled-axis isolation with no motor or browser access."""

import math
import unittest

from so101_human_follow.agent_actions import (
    build_agent_motion_plan, calculate_agent_motion_timing, move_id3, move_id4, sequence,
)
from so101_human_follow.config import ALL_JOINTS


PITCH = "wrist_flex.pos"
ELBOW = "elbow_flex.pos"
GRIPPER = "gripper.pos"


class AgentID4DisabledTest(unittest.TestCase):
    def setUp(self):
        self.current = dict.fromkeys(ALL_JOINTS, 0.0)
        self.current[PITCH], self.current[GRIPPER] = -98.0, 50.0
        self.home = {**self.current, PITCH: -80.0, ELBOW: 5.0}
        self.limits = {joint: (-70.0, 70.0) for joint in ALL_JOINTS}
        self.limits[PITCH] = (-100.0, 100.0)
        self.limits["wrist_roll.pos"] = (-100.0, 100.0)
        self.limits[GRIPPER] = (0.0, 100.0)

    def build(self, actions, *, current=None, home=None, excluded=(PITCH,), recovery_joints=None):
        return build_agent_motion_plan(
            actions, current_positions=self.current if current is None else current,
            home_positions=self.home if home is None else home, limits=self.limits,
            fixed_positions={}, gripper_open_is_high=True, pet_restore_positions=None,
            recovery_joints=recovery_joints, excluded_joints=excluded,
        )

    def assert_isolated(self, plan, measured=None):
        expected = self.current[PITCH] if measured is None else measured
        self.assertTrue(any(frame.active_joints for frame in plan.keyframes))
        for frame in plan.keyframes:
            self.assertNotIn(PITCH, frame.active_joints)
            self.assertEqual(frame.targets[PITCH], expected,
                             "inactive snapshots retain the actual encoder position, not an invented hold")
            if frame.joint_timing is not None:
                self.assertNotIn(PITCH, frame.joint_timing)
            for joint in frame.active_joints:
                self.assertTrue(self.limits[joint][0] <= frame.targets[joint] <= self.limits[joint][1])

    def test_semantic_primary_and_companion_actions_keep_other_joints(self):
        for name in ("perform_greeting", "open_gripper", "close_gripper", "nod", "wave_wrist",
                     "happy_wiggle", "enter_pet_pose", "leave_pet_pose"):
            with self.subTest(name=name):
                plan = self.build([{"name": name, "arguments": {"count": 1}}])
                self.assert_isolated(plan)
                self.assertTrue(any(any(frame.targets[joint] != self.current[joint]
                                        for joint in frame.active_joints) for frame in plan.keyframes))

    def test_gripper_state_and_elbow_flourish_are_preserved_without_wrist_pitch(self):
        plan = self.build([{"name": "open_gripper"}])
        self.assert_isolated(plan)
        self.assertTrue(any(GRIPPER in frame.active_joints and frame.targets[GRIPPER] > 50
                            for frame in plan.keyframes))
        self.assertTrue(any(ELBOW in frame.active_joints for frame in plan.keyframes))
        self.assertGreater(plan.keyframes[-1].targets[GRIPPER], 50)

    def test_response_gestures_and_returns_use_only_available_joints(self):
        for category in ("neutral", "happy", "curious", "cute", "encouraging"):
            with self.subTest(category=category):
                self.assert_isolated(self.build([{"name": "perform_response_gesture",
                                                  "arguments": {"category": category}}]))
        for name in ("return_to_neutral", "return_to_action_start"):
            with self.subTest(name=name):
                plan = self.build([{"name": name}], recovery_joints=(ELBOW, PITCH))
                self.assert_isolated(plan)
                self.assertIn(ELBOW, plan.keyframes[0].active_joints)
                self.assertEqual(plan.keyframes[0].targets[ELBOW], self.home[ELBOW])

    def test_pure_disabled_joint_request_is_rejected_instead_of_claiming_success(self):
        for actions in (
            [{"name": "move_joints", "arguments": {"targets": {PITCH: -90.0}, "return_to_start": True}}],
            [{"name": "play_saved_action", "arguments": {"frames": [{"targets": {PITCH: -90.0}}]}}],
            [{"name": "move_joints", "arguments": {"targets": {PITCH: -90.0}}},
             {"name": "wait", "arguments": {"seconds": 0.1}}],
        ):
            with self.subTest(actions=actions), self.assertRaisesRegex(ValueError, "ID4.*停用"):
                self.build(actions)

    def test_mixed_explicit_and_saved_action_joint_timing_is_filtered_before_building(self):
        timing = {ELBOW: {"duration_s": 0.3, "hold_s": 0.1},
                  PITCH: {"duration_s": 0.4, "hold_s": 0.0}}
        for name, arguments in (
            ("move_joints", {"targets": {ELBOW: 5.0, PITCH: -90.0}, "joint_timing": timing,
                             "return_to_start": True}),
            ("play_saved_action", {"frames": [{"targets": {ELBOW: 5.0, PITCH: -90.0},
                                               "joint_timing": timing}], "return_to_start": True}),
        ):
            with self.subTest(name=name):
                plan = self.build([{"name": name, "arguments": arguments}])
                self.assert_isolated(plan)
                self.assertEqual(plan.keyframes[-1].targets[ELBOW], self.current[ELBOW])
                result = calculate_agent_motion_timing(
                    plan, self.current, max_step_per_cycle=0.5, max_relative_target=6.0,
                    base_control_hz=10.0,
                )
                self.assertGreater(result.estimated_duration_s, 0)

    def test_compound_request_can_skip_a_disabled_only_saved_action_then_move_the_gripper(self):
        plan = self.build([
            {"name": "play_saved_action", "arguments": {"frames": [{"targets": {PITCH: -90.0}}]}},
            {"name": "open_gripper"},
        ])
        self.assert_isolated(plan)
        self.assertTrue(all(frame.action_index == 1 for frame in plan.keyframes))
        self.assertTrue(any(GRIPPER in frame.active_joints for frame in plan.keyframes))

    def test_plan_start_return_and_recovery_cannot_reintroduce_disabled_axis(self):
        plan = self.build([
            {"name": "move_joints", "arguments": {"targets": {ELBOW: 5.0, PITCH: -90.0}}},
            {"name": "return_to_plan_start", "arguments": {"start_action_index": 0}},
        ])
        self.assert_isolated(plan)
        self.assertEqual(plan.keyframes[-1].active_joints, (ELBOW,))
        self.assertEqual(plan.keyframes[-1].targets[ELBOW], self.current[ELBOW])

    def test_disabled_inactive_axis_keeps_real_feedback_even_outside_editor_range(self):
        current = {**self.current, PITCH: -100.5}
        home = {**self.home, PITCH: -120.0}
        for name in ("nod", "enter_pet_pose", "leave_pet_pose", "return_to_neutral"):
            with self.subTest(name=name):
                plan = self.build([{"name": name}], current=current, home=home)
                self.assert_isolated(plan, measured=-100.5)
        with self.assertRaises(ValueError):
            self.build([{"name": "open_gripper"}], current={**self.current, PITCH: math.nan})
        with self.assertRaises(ValueError):
            self.build([{"name": "move_joints", "arguments": {"targets": {ELBOW: 70.1}}}])

    def test_recorded_six_axis_trajectory_is_rejected_explicitly(self):
        samples = [{"time_s": 0.0, "positions": self.current},
                   {"time_s": 1.0, "positions": {**self.current, ELBOW: 5.0}}]
        with self.assertRaisesRegex(ValueError, "轨迹.*停用"):
            self.build([{"name": "play_follower_trajectory", "arguments": {"samples": samples}}])

    def test_local_sequence_supports_disabled_axis_with_exact_remaining_return(self):
        plan = sequence(move_id4(-90), move_id3(5), current_positions=self.current, limits=self.limits,
                        return_to_start=True, excluded_joints=(PITCH,))
        self.assert_isolated(plan)
        self.assertEqual(len(plan.keyframes), 2)
        self.assertEqual(plan.keyframes[-1].targets[ELBOW], self.current[ELBOW])
        with self.assertRaisesRegex(ValueError, "ID4.*停用"):
            sequence(move_id4(-90), current_positions=self.current, limits=self.limits,
                     excluded_joints=(PITCH,))

    def test_explicit_wait_and_default_legacy_wrist_actions_remain_supported(self):
        waiting = self.build([{"name": "wait", "arguments": {"seconds": 0.1}}])
        self.assertEqual(waiting.keyframes[0].active_joints, ())
        enabled = self.build([{"name": "move_joints", "arguments": {"targets": {PITCH: -90.0}}}], excluded=())
        self.assertIn(PITCH, enabled.keyframes[0].active_joints)
        self.assertEqual(enabled.keyframes[0].targets[PITCH], -90.0)


if __name__ == "__main__":
    unittest.main()
