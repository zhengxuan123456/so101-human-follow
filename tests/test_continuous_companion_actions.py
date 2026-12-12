"""Coordinated local body expression reuses bounded semantic motion timing."""
import math
import unittest
from dataclasses import replace

from so101_human_follow.agent_actions import (
    AgentKeyframe, agent_frame_schedule, build_agent_motion_plan,
    calculate_agent_motion_timing, parallel, sequence,
)
from so101_human_follow.companion_skills import SKILLS
from so101_human_follow.config import ALL_JOINTS
from so101_human_follow.motion_profile import COSINE_PEAK_SPEED_FACTOR

S, E, P, R, G = ("shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos")


class ContinuousCompanionActionsTest(unittest.TestCase):
    def setUp(self):
        self.initial = dict.fromkeys(ALL_JOINTS, 0.0)
        self.initial[G] = 50.0
        self.limits = {joint: (-70.0, 70.0) for joint in ALL_JOINTS}
        self.limits[P] = self.limits[R] = (-100.0, 100.0)
        self.limits[G] = (0.0, 100.0)

    def build(self, *, speed="slow", initial=None, excluded=(), limits=None, companion=True):
        initial = self.initial if initial is None else initial
        return build_agent_motion_plan([{"name": "perform_response_gesture", "arguments": {
            "category": "curious", "amplitude": 0.6, "speed": speed, "_companion": companion,
        }}], current_positions=initial, home_positions=initial,
            limits=self.limits if limits is None else limits, fixed_positions={},
            gripper_open_is_high=True, pet_restore_positions=None, excluded_joints=excluded)

    def timing(self, plan):
        return calculate_agent_motion_timing(plan, self.initial, max_step_per_cycle=6.0,
                                            max_relative_target=6.0, base_control_hz=10)

    def test_catalog_produces_visible_body_travel_with_opposed_camera_pitch(self):
        for skill in SKILLS.values():
            with self.subTest(skill=skill.skill_id):
                plan = build_agent_motion_plan(skill.actions(), current_positions=self.initial,
                    home_positions=self.initial, limits=self.limits, fixed_positions={},
                    gripper_open_is_high=True, pet_restore_positions=None)
                self.assertGreaterEqual(max(abs(f.targets[S] - self.initial[S]) for f in plan.keyframes), 4.0)
                self.assertGreaterEqual(max(abs(f.targets[E] - self.initial[E]) for f in plan.keyframes), 4.0)
                for frame in plan.keyframes:
                    self.assertNotIn("shoulder_pan.pos", frame.active_joints)
                    ds, de, dp = (frame.targets[j] - self.initial[j] for j in (S, E, P))
                    self.assertAlmostEqual(1.05 * ds + 1.02 * de, 0.0)
                    self.assertLessEqual(abs(dp + 1.05 * ds + 1.02 * de), 2.0 + 1e-9)
                    for joint in frame.active_joints:
                        self.assertGreaterEqual(frame.targets[joint], self.limits[joint][0])
                        self.assertLessEqual(frame.targets[joint], self.limits[joint][1])
                self.assertEqual(dict(plan.keyframes[-1].targets), self.initial)

    def test_near_boundaries_selects_an_inward_pair_without_margin_jumps(self):
        initial = {**self.initial, S: 65.0, E: -65.0, P: -98.0}
        plan = self.build(initial=initial)
        self.assertLess(min(f.targets[S] for f in plan.keyframes), initial[S] - 4)
        self.assertGreater(max(f.targets[E] for f in plan.keyframes), initial[E] + 4)
        for frame in plan.keyframes:
            self.assertLessEqual(abs(frame.targets[P] - initial[P]), 2.0)
            self.assertAlmostEqual(1.05 * (frame.targets[S] - initial[S])
                                   + 1.02 * (frame.targets[E] - initial[E]), 0.0)
            for joint in frame.active_joints:
                self.assertTrue(self.limits[joint][0] <= frame.targets[joint] <= self.limits[joint][1])
        self.assertEqual(dict(plan.keyframes[-1].targets), initial)

    def test_tight_working_range_scales_the_pair_together(self):
        limits = {**self.limits, S: (-1.0, 2.0), E: (-2.0, 1.0)}
        plan = self.build(limits=limits)
        self.assertGreater(max(f.targets[S] for f in plan.keyframes), 0.5)
        for frame in plan.keyframes:
            self.assertAlmostEqual(1.05 * frame.targets[S] + 1.02 * frame.targets[E], 0.0)
            for joint in frame.active_joints:
                self.assertTrue(limits[joint][0] <= frame.targets[joint] <= limits[joint][1])

    def test_disabled_pair_member_does_not_generate_uncompensated_body_motion(self):
        plan = self.build(excluded=(S,))
        for frame in plan.keyframes:
            self.assertNotIn(S, frame.active_joints)
            self.assertNotIn(E, frame.active_joints)
        self.assertTrue(any(P in f.active_joints for f in plan.keyframes))

    def test_hand_axes_can_be_reserved_while_the_body_still_expresses(self):
        plan = self.build(excluded=(R, G))
        for frame in plan.keyframes:
            self.assertNotIn(R, frame.active_joints)
            self.assertNotIn(G, frame.active_joints)
        self.assertGreater(max(f.targets[S] for f in plan.keyframes), 4)

    def test_semantic_slow_lengthens_explicit_ramps_and_keeps_safety_ceiling(self):
        normal, slow, fast = (self.build(speed=s) for s in ("normal", "slow", "fast"))
        for a, b in zip(normal.keyframes, slow.keyframes):
            self.assertEqual(a.targets, b.targets)
        normal_timing, slow_timing, fast_timing = map(self.timing, (normal, slow, fast))
        self.assertGreater(slow_timing.estimated_duration_s, normal_timing.estimated_duration_s)
        self.assertEqual(fast_timing.max_speeds, normal_timing.max_speeds)
        self.assertEqual(slow_timing.max_speeds, normal_timing.max_speeds)
        self.assertEqual(slow_timing.steps, normal_timing.steps)
        self.assertEqual(normal_timing.frame_motion_s, fast_timing.frame_motion_s)
        for slow_duration, normal_duration in zip(slow_timing.frame_motion_s, normal_timing.frame_motion_s):
            self.assertAlmostEqual(slow_duration, 2.0 * normal_duration)
        origin = dict(self.initial)
        for frame in slow.keyframes:
            duration, _, _ = agent_frame_schedule(frame, origin, slow_timing.max_speeds, 0.1)
            self.assertGreaterEqual(duration, frame.duration_s / 0.5)
            for joint in frame.active_joints:
                peak_speed = abs(frame.targets[joint] - origin[joint]) * COSINE_PEAK_SPEED_FACTOR / duration
                self.assertLessEqual(peak_speed, slow_timing.max_speeds[joint] * 0.5 + 1e-9)
            origin.update(frame.targets)

    def test_slow_also_scales_a_ramp_with_per_joint_timing(self):
        frame = AgentKeyframe("timed", {S: 5.0}, active_joints=(S,),
                              joint_timing={S: {"duration_s": 2.0, "hold_s": 0.3}})
        slow = replace(frame, speed_scale=0.5)
        normal_schedule = agent_frame_schedule(frame, {S: 0}, {S: 10}, 0.1)
        slow_schedule = agent_frame_schedule(slow, {S: 0}, {S: 10}, 0.1)
        self.assertEqual(slow_schedule[2][S], (4.0, 0.3))
        self.assertEqual(normal_schedule[2][S], (2.0, 0.3))

    def test_composition_preserves_a_slow_primitive(self):
        slow = AgentKeyframe("slow", {S: 5.0}, active_joints=(S,), duration_s=1, speed_scale=0.5)
        normal = AgentKeyframe("normal", {E: -5.0}, active_joints=(E,), duration_s=1)
        group = parallel(slow, normal)
        self.assertEqual(group.speed_scale, 0.5)
        plan = sequence(group, current_positions=self.initial, limits=self.limits, return_to_start=True)
        self.assertTrue(all(f.speed_scale == 0.5 for f in plan.keyframes))

    def test_invalid_speed_or_internal_flag_is_rejected(self):
        for speed in ("warp", [], True):
            with self.subTest(speed=speed), self.assertRaises(ValueError):
                self.build(speed=speed)
        with self.assertRaises(ValueError):
            self.build(companion="yes")
        for scale in (0, True, math.inf, 1.1):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                AgentKeyframe("bad speed", {S: 0}, active_joints=(S,), speed_scale=scale)


if __name__ == "__main__":
    unittest.main()
