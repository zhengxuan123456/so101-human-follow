"""Deterministic social choreography and semantic tools; no hardware or cloud."""
import math
import unittest

from so101_human_follow.agent_actions import (
    SOCIAL_SKILL_PROFILES, build_agent_motion_plan, calculate_agent_motion_timing,
)
from so101_human_follow.agent_schema import (
    AgentSchemaError, SOCIAL_SKILLS, build_fixed_intent_plan, interaction_tool_schema,
    parse_interaction_plan, plan_to_dict,
)
from so101_human_follow.config import ALL_JOINTS, CONTROLLED_JOINTS, FIXED_JOINTS


YAW, S, E, PITCH, ROLL, GRIP = ALL_JOINTS


class SocialSkillTests(unittest.TestCase):
    def setUp(self):
        self.entry = dict.fromkeys(ALL_JOINTS, 0.0)
        self.entry[GRIP] = 50.0
        self.limits = {joint: (-90.0, 90.0) for joint in ALL_JOINTS}
        self.limits[GRIP] = (0.0, 100.0)

    @staticmethod
    def action(skill="stretch", **arguments):
        return {"name": "perform_social_skill", "arguments": {"skill": skill, **arguments}}

    def plan(self, actions=None, *, entry=None, limits=None, fixed=None, excluded=()):
        return build_agent_motion_plan(actions or [self.action()], current_positions=entry or self.entry,
                                       home_positions=self.entry, limits=limits or self.limits,
                                       fixed_positions=fixed or {}, gripper_open_is_high=True,
                                       pet_restore_positions=None, excluded_joints=excluded)

    def test_catalog_schema_and_compiler_agree_on_all_skills(self):
        self.assertEqual(set(SOCIAL_SKILLS), set(SOCIAL_SKILL_PROFILES))
        variants = interaction_tool_schema()["function"]["parameters"]["properties"]["actions"]["items"]["anyOf"]
        social = next(v for v in variants if v["properties"]["name"]["enum"] == ["perform_social_skill"])
        self.assertEqual(set(social["properties"]["arguments"]["properties"]["skill"]["enum"]), set(SOCIAL_SKILLS))
        for skill in SOCIAL_SKILLS:
            with self.subTest(skill=skill):
                plan = self.plan([self.action(skill)])
                self.assertGreaterEqual(len(plan.keyframes), 2)
                self.assertEqual(dict(plan.keyframes[-1].targets), self.entry)
                active = set().union(*(frame.active_joints for frame in plan.keyframes))
                self.assertEqual(active, {YAW, S, E, PITCH, ROLL})
                self.assertNotIn(GRIP, active, "body response cannot be faked by repetitive gripper motion")

    def test_normal_stretch_has_visible_body_and_end_rotation(self):
        plan = self.plan()
        for joint, minimum in ((S, 11.0), (E, 11.0), (ROLL, 8.0)):
            self.assertGreater(max(abs(frame.targets[joint] - self.entry[joint]) for frame in plan.keyframes), minimum)
        for frame in plan.keyframes:
            self.assertAlmostEqual(1.05 * frame.targets[S] + 1.02 * frame.targets[E], 0.0, places=10)

    def test_acknowledgement_pitch_can_exceed_existing_arrival_deadband(self):
        plan = self.plan([self.action("acknowledge")])
        self.assertGreater(max(abs(frame.targets[PITCH]) for frame in plan.keyframes), 3.0)

    def test_boundary_choices_move_inward_without_preparatory_jump(self):
        for shoulder_side, elbow_side in ((1, -1), (-1, 1), (1, 1), (-1, -1)):
            entry = {joint: high if joint != GRIP else 50.0 for joint, (_, high) in self.limits.items()}
            entry[S], entry[E] = shoulder_side * 90.0, elbow_side * 90.0
            plan = self.plan(entry=entry)
            for frame in plan.keyframes:
                for joint in frame.active_joints:
                    low, high = self.limits[joint]
                    self.assertLessEqual(low, frame.targets[joint])
                    self.assertLessEqual(frame.targets[joint], high)
                    cap = {YAW: 6.0, S: 12.0, E: 12.0 * 1.05 / 1.02, PITCH: 4.5, ROLL: 9.0}[joint]
                    self.assertLessEqual(abs(frame.targets[joint] - entry[joint]), cap + 1e-9)
            self.assertEqual(dict(plan.keyframes[-1].targets), entry)
            self.assertLess(plan.keyframes[0].targets[YAW], entry[YAW])
            if shoulder_side != elbow_side:
                self.assertNotEqual(plan.keyframes[0].targets[S], entry[S])
            else:
                self.assertTrue(all(S not in frame.active_joints and E not in frame.active_joints for frame in plan.keyframes))

    def test_narrow_ranges_reduce_pair_together_and_do_not_hit_preferred_margin(self):
        limits = {joint: (-.5, .5) for joint in ALL_JOINTS}
        limits[GRIP] = (0.0, 100.0)
        plan = self.plan(limits=limits)
        for frame in plan.keyframes:
            for joint in frame.active_joints:
                self.assertLessEqual(abs(frame.targets[joint]), .45 + 1e-9)
            self.assertAlmostEqual(1.05 * frame.targets[S] + 1.02 * frame.targets[E], 0.0, places=10)

    def test_excluded_axes_and_fixed_axes_never_receive_commands(self):
        for excluded in ((PITCH,), (ROLL, PITCH), (S,), (YAW, S, E, PITCH, ROLL)):
            with self.subTest(excluded=excluded):
                if set(excluded) == {YAW, S, E, PITCH, ROLL}:
                    with self.assertRaisesRegex(ValueError, "usable travel"):
                        self.plan(excluded=excluded)
                    continue
                plan = self.plan(excluded=excluded)
                for frame in plan.keyframes:
                    self.assertFalse(set(frame.active_joints) & set(excluded))
                    for joint in excluded:
                        self.assertEqual(frame.targets[joint], self.entry[joint])
        fixed = {joint: self.entry[joint] for joint in FIXED_JOINTS}
        legacy_limits = {joint: self.limits[joint] for joint in CONTROLLED_JOINTS}
        plan = self.plan(limits=legacy_limits, fixed=fixed)
        self.assertTrue(all(not set(frame.active_joints) & set(FIXED_JOINTS) for frame in plan.keyframes))

    def test_out_of_range_optional_axis_is_untouched_not_falsely_recentered(self):
        entry = {**self.entry, ROLL: 91.0}
        plan = self.plan(entry=entry)
        self.assertTrue(all(ROLL not in frame.active_joints and frame.targets[ROLL] == 91 for frame in plan.keyframes))
        self.assertGreater(max(abs(frame.targets[S]) for frame in plan.keyframes), 10)

    def test_small_intensity_reduces_every_nonzero_axis_and_remains_distinct(self):
        normal, small = self.plan(), self.plan([self.action(intensity="small")])
        for joint in (YAW, S, E, PITCH, ROLL):
            maximum = max(abs(f.targets[joint]) for f in normal.keyframes)
            reduced = max(abs(f.targets[joint]) for f in small.keyframes)
            self.assertAlmostEqual(reduced, maximum * .55, places=9)

    def test_cycles_restore_the_skill_entry_and_record_completed_count(self):
        plan = self.plan([self.action("happy", count=3)])
        restores = [f for f in plan.keyframes if "restore measured start" in f.label]
        self.assertEqual([f.completed_cycles for f in restores], [1, 2, 3])
        self.assertTrue(all(dict(f.targets) == self.entry for f in restores))
        self.assertLess(sum(f.duration_s + f.hold_s for f in plan.keyframes), 30)

    def test_speed_policy_and_actual_planner_preserve_configured_caps(self):
        for skill in SOCIAL_SKILLS:
            with self.subTest(skill=skill):
                slow = self.plan([self.action(skill, count=3, speed="slow")])
                normal = self.plan([self.action(skill, count=3, speed="normal")])
                timings = [calculate_agent_motion_timing(p, self.entry, max_step_per_cycle=.5,
                                                         max_relative_target=3., base_control_hz=10)
                           for p in (slow, normal)]
                self.assertGreaterEqual(timings[0].estimated_duration_s, timings[1].estimated_duration_s)
                self.assertLess(timings[0].estimated_duration_s, 180.)
                self.assertTrue(all(step <= .5 for joint, step in timings[0].steps.items() if joint != GRIP))
                self.assertTrue(all(frame.speed_scale == .5 for frame in slow.keyframes))
                self.assertIn(skill, slow.name)

    def test_composition_preserves_prior_gripper_request_and_each_skill_entry(self):
        plan = self.plan([{"name": "open_gripper"}, self.action("stretch"), self.action("curious")])
        open_value = plan.keyframes[0].targets[GRIP]
        self.assertNotEqual(open_value, self.entry[GRIP])
        social = [f for f in plan.keyframes if f.action_index in {1, 2}]
        self.assertTrue(all(f.targets[GRIP] == open_value and GRIP not in f.active_joints for f in social))
        for frame in social:
            if "restore" in frame.label:
                self.assertEqual(frame.targets[GRIP], open_value)
                self.assertTrue(all(frame.targets[j] == self.entry[j] for j in (YAW, S, E, PITCH, ROLL)))

    def test_compilation_is_deterministic_and_uses_arbitrary_measured_entry(self):
        for offset in (-30., 0., 30.):
            entry = {**self.entry, S: offset, E: -offset, YAW: offset, PITCH: offset, ROLL: offset}
            a, b = self.plan(entry=entry), self.plan(entry=entry)
            self.assertEqual(a, b)
            self.assertEqual(dict(a.keyframes[-1].targets), entry)

    def test_bad_semantic_parameters_are_rejected_at_both_boundaries(self):
        invalid = ({"skill": "fly"}, {"skill": []}, {"skill": True}, {"intensity": True},
                   {"intensity": .8}, {"intensity": "huge"}, {"count": 0}, {"count": 4},
                   {"count": True}, {"count": 1.5}, {"count": math.nan}, {"speed": "fast"},
                   {"speed": math.inf}, {"targets": {S: 999}}, {"amplitude": 10})
        for values in invalid:
            arguments = {"skill": "stretch", **values}
            raw = {"version": "1.0", "reply": "Sure.", "requires_confirmation": False,
                   "actions": [{"name": "perform_social_skill", "arguments": arguments}]}
            with self.subTest(values=values):
                with self.assertRaises((ValueError, AgentSchemaError)):
                    parse_interaction_plan(raw)
                with self.assertRaises(ValueError):
                    self.plan(raw["actions"])


class SocialSkillLanguageTests(unittest.TestCase):
    def test_local_chinese_and_english_commands_select_semantic_skill(self):
        for text, skill in (("全身打招呼", "greet"), ("舒展一下", "stretch"), ("舒展1下", "stretch"),
                            ("认真听我说", "listen"), ("好奇地看看", "curious"), ("开心地回应", "happy"),
                            ("点头回应", "acknowledge"), ("休息一下", "rest"), ("stretch your body", "stretch"),
                            ("listen to me", "listen"), ("greet me with your body", "greet")):
            with self.subTest(text=text):
                plan = build_fixed_intent_plan(text)
                self.assertIsNotNone(plan)
                self.assertEqual(plan.actions[0].name, "perform_social_skill")
                self.assertEqual(plan.actions[0].arguments["skill"], skill)
                self.assertEqual(parse_interaction_plan(plan_to_dict(plan)), plan)

    def test_complete_sequences_preserve_order_without_cloud(self):
        for text in ("舒展一下，然后认真听我说", "please stretch, then listen to me"):
            plan = build_fixed_intent_plan(text)
            self.assertEqual([a.arguments["skill"] for a in plan.actions], ["stretch", "listen"])
        plan = build_fixed_intent_plan("打开夹爪然后全身打招呼")
        self.assertEqual([a.name for a in plan.actions], ["open_gripper", "perform_social_skill"])

    def test_negation_quotes_and_unknown_prose_do_not_trigger_local_action(self):
        for text in ("不要舒展一下", "不要全身打招呼", "我说过全身打招呼这个词", "解释舒展一下",
                     "不要休息一下然后认真听我说", 'say "stretch"', "do not stretch", "stretch but do not listen",
                     "stretch then explain your code"):
            with self.subTest(text=text):
                self.assertIsNone(build_fixed_intent_plan(text))

    def test_existing_greeting_and_named_address_keep_their_original_meaning(self):
        self.assertEqual(build_fixed_intent_plan("你好").actions[0].name, "perform_greeting")
        plan = build_fixed_intent_plan("妞妞，全身打招呼", agent_name="妞妞")
        self.assertEqual(plan.actions[0].arguments["skill"], "greet")


if __name__ == "__main__":
    unittest.main()
