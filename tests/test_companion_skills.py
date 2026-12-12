import math
import unittest

from so101_human_follow.companion_skills import CompanionSkillSelector, SKILLS
from so101_human_follow.agent_actions import build_agent_motion_plan


class CompanionSkillsTest(unittest.TestCase):
    def test_stable_face_selects_existing_primitive_once_then_cools_down(self):
        selector = CompanionSkillSelector()
        choose = lambda t: selector.choose(t, target_id="face", eligible=True)
        self.assertIsNone(choose(0))
        self.assertIsNone(choose(0.5))
        skill = choose(1.1)
        self.assertEqual(skill.skill_id, "first_seen")
        self.assertEqual(skill.actions()[0]["name"], "perform_response_gesture")
        for t in (1.2, 2, 3.0):
            self.assertIsNone(choose(t))
        self.assertEqual(choose(3.2).skill_id, "idle_curiosity")
        self.assertEqual(choose(5.3).skill_id, "idle_stretch")
        self.assertEqual(choose(7.4).skill_id, "idle_playful")

    def test_active_hand_intent_suppresses_skills_then_recovers_without_a_long_pause(self):
        selector = CompanionSkillSelector()
        for t in (0, 1, 10):
            self.assertIsNone(selector.choose(t, target_id="face", eligible=True, hand_active=True))
        self.assertIsNone(selector.choose(10.9, target_id="face", eligible=True))
        self.assertEqual(selector.choose(11.1, target_id="face", eligible=True).skill_id, "first_seen")

    def test_reacquisition_requires_real_loss_and_fresh_stability(self):
        selector = CompanionSkillSelector()
        selector.choose(0, target_id="face", eligible=True)
        selector.choose(1.1, target_id="face", eligible=True)
        selector.choose(25, target_id=None, eligible=False)
        self.assertIsNone(selector.choose(30, target_id="face", eligible=True))
        self.assertEqual(selector.choose(31.1, target_id="face", eligible=True).skill_id, "reacquired")

    def test_ineligible_ambiguous_or_invalid_clock_never_requests_motion(self):
        selector = CompanionSkillSelector()
        for t in (0, 1, 50):
            self.assertIsNone(selector.choose(t, target_id="face", eligible=False))
        for t in (math.nan, math.inf, True, "20"):
            self.assertIsNone(selector.choose(t, target_id="face", eligible=True))
        self.assertIsNone(selector.choose(50, target_id=None, eligible=True))

    def test_reset_forgets_session_without_queueing_a_response(self):
        selector = CompanionSkillSelector()
        selector.choose(0, target_id="face", eligible=True)
        selector.choose(2, target_id="face", eligible=True)
        selector.reset()
        self.assertIsNone(selector.choose(10, target_id="face", eligible=True))

    def test_busy_executor_keeps_presence_and_hand_history_without_issuing(self):
        selector = CompanionSkillSelector()
        selector.choose(0, target_id="face", eligible=True)
        self.assertEqual(selector.choose(1.1, target_id="face", eligible=True).skill_id, "first_seen")
        for now in (10, 20, 30):
            self.assertIsNone(selector.choose(now, target_id="face", eligible=True, can_issue=False))
        # Waiting for a user interaction was not a target loss.
        self.assertEqual(selector.choose(30.1, target_id="face", eligible=True).skill_id, "idle_curiosity")
        self.assertIsNone(selector.choose(60, target_id="face", eligible=True,
                                         hand_active=True, can_issue=False))
        self.assertIsNone(selector.choose(60.9, target_id="face", eligible=True))
        self.assertEqual(selector.choose(61.1, target_id="face", eligible=True).skill_id, "idle_stretch")

    def test_rejected_dispatch_does_not_claim_a_greeting_or_advance_idle_rotation(self):
        selector = CompanionSkillSelector()
        selector.choose(0, target_id="face", eligible=True)
        first = selector.choose(1.1, target_id="face", eligible=True)
        selector.rejected(first)
        self.assertIsNone(selector.choose(1.2, target_id="face", eligible=True))
        self.assertEqual(selector.choose(3.2, target_id="face", eligible=True).skill_id, "first_seen")
        idle = selector.choose(5.3, target_id="face", eligible=True)
        self.assertEqual(idle.skill_id, "idle_curiosity")
        selector.rejected(idle)
        self.assertEqual(selector.choose(7.4, target_id="face", eligible=True).skill_id, "idle_curiosity")

    def test_catalog_reuses_safe_executor_and_never_selects_disabled_id4(self):
        initial = {"shoulder_pan.pos": 0.0, "shoulder_lift.pos": 0.0,
                   "elbow_flex.pos": 0.0, "wrist_flex.pos": -90.0,
                   "wrist_roll.pos": 0.0, "gripper.pos": 50.0}
        limits = {joint: ((0.0, 100.0) if joint == "gripper.pos" else (-100.0, 100.0))
                  for joint in initial}
        for skill in SKILLS.values():
            with self.subTest(skill=skill.skill_id):
                plan = build_agent_motion_plan(skill.actions(), current_positions=initial,
                    home_positions=initial, limits=limits, fixed_positions={},
                    gripper_open_is_high=True, pet_restore_positions=None,
                    excluded_joints=("wrist_flex.pos",))
                self.assertTrue(plan.keyframes)
                for frame in plan.keyframes:
                    self.assertNotIn("wrist_flex.pos", frame.active_joints)
                    self.assertEqual(frame.targets["wrist_flex.pos"], -90.0)
                    for joint in frame.active_joints:
                        self.assertLessEqual(abs(frame.targets[joint] - initial[joint]), 9.0)
                for joint in plan.keyframes[-1].active_joints:
                    self.assertAlmostEqual(plan.keyframes[-1].targets[joint], initial[joint])

    def test_response_amplitude_cannot_bypass_existing_limits(self):
        initial = {joint: 0.0 for joint in ("shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
                                          "wrist_flex.pos", "wrist_roll.pos", "gripper.pos")}
        limits = {joint: (-100.0, 100.0) for joint in initial}
        for value in (0, True, math.inf, 1.1, -1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                build_agent_motion_plan([{"name": "perform_response_gesture", "arguments": {
                    "amplitude": value}}], current_positions=initial, home_positions=initial,
                    limits=limits, fixed_positions={}, gripper_open_is_high=True, pet_restore_positions=None)


if __name__ == "__main__":
    unittest.main()
