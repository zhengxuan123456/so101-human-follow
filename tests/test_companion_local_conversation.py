import unittest

from so101_human_follow.agent_schema import build_fixed_intent_plan


class CompanionLocalConversationTests(unittest.TestCase):
    def test_named_greetings_use_the_same_local_motion(self):
        for text in ("你好呀妞妞", "你好呀，妞妞！", "妞妞你好呀", "妞妞，你好呀"):
            with self.subTest(text=text):
                plan = build_fixed_intent_plan(text, agent_name="妞妞")
                self.assertIsNotNone(plan)
                self.assertEqual([action.name for action in plan.actions], ["perform_greeting"])
                self.assertEqual(plan.actions[0].arguments["count"], 2)
                self.assertEqual(plan.reply, "你好呀！我是妞妞。")

    def test_name_does_not_turn_questions_negations_or_quotes_into_motion(self):
        for text in (
            "妞妞，不要打开夹爪", "请不要撒娇妞妞", "你能撒个娇吗妞妞",
            "妞妞说了你好呀", "我叫妞妞你好呀", "“你好呀”妞妞",
            "妞妞你好呀然后不要动", "你好呀妞妞今天过得怎么样",
        ):
            with self.subTest(text=text):
                self.assertIsNone(build_fixed_intent_plan(text, agent_name="妞妞"))

    def test_named_composite_command_keeps_order(self):
        plan = build_fixed_intent_plan("妞妞，你好然后打开夹爪", agent_name="妞妞")
        self.assertEqual([action.name for action in plan.actions], ["perform_greeting", "open_gripper"])

    def test_original_command_wins_when_name_overlaps_a_command(self):
        plan = build_fixed_intent_plan("你好呀", agent_name="你好")
        self.assertEqual(plan.actions[0].name, "perform_greeting")

    def test_english_named_greeting_stays_in_selected_language(self):
        for text in ("Hello, Ada!", "Ada, hello!", "hello ADA"):
            with self.subTest(text=text):
                plan = build_fixed_intent_plan(text, language="en", agent_name="Ada")
                self.assertEqual(plan.reply, "Hello! I'm Ada.")
                self.assertEqual(plan.actions[0].name, "perform_greeting")

    def test_local_emotional_replies_match_the_requested_gesture(self):
        cases = (
            ("认真听", "neutral", "我在听，你慢慢说。"),
            ("开心一点", "happy", "见到你就很开心呀！"),
            ("歪头思考", "curious", "让我认真想一想。"),
            ("撒个娇", "cute", "那你多陪我一会儿嘛。"),
            ("给我加油", "encouraging", "加油呀，我陪你一起努力！"),
        )
        for command, category, reply in cases:
            with self.subTest(command=command):
                plan = build_fixed_intent_plan(f"{command}妞妞", agent_name="妞妞")
                self.assertEqual(plan.reply, reply)
                self.assertEqual(len(plan.actions), 1)
                self.assertEqual(plan.actions[0].name, "perform_response_gesture")
                self.assertEqual(plan.actions[0].arguments["category"], category)

    def test_unknown_name_or_open_conversation_still_needs_a_model(self):
        for text in ("你好呀小明", "你觉得明天天气怎么样", "妞妞"):
            self.assertIsNone(build_fixed_intent_plan(text, agent_name="妞妞"))


if __name__ == "__main__":
    unittest.main()
