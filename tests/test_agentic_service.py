"""Agentic 客户端格式、用户优先与未播放的 READY 自动释放。"""
import json
import asyncio
from dataclasses import replace
import time
import unittest
from unittest.mock import patch

from so101_human_follow.agent_client import AgentClientError, AgentClientSettings, OpenAICompatibleClient, validate_behavior
from so101_human_follow.agent_schema import AgentAction, InteractionPlan
from so101_human_follow.agent_service import AgentService, AgentSettings, AgentTask

JPEG = b"\xff\xd8test\xff\xd9"
PLAN = InteractionPlan("1.0", "收到。", (AgentAction("open_gripper", {}),), False)


class AgenticClientTest(unittest.TestCase):
    def setUp(self):
        self.client = OpenAICompatibleClient(AgentClientSettings("https://example.com/v1", "vision", "private-key", 8))

    @staticmethod
    def response(name="select_companion_behavior", arguments=None):
        arguments = arguments if arguments is not None else {"behavior": "attend", "intensity": 0.5, "duration_s": 4}
        return json.dumps({"choices": [{"message": {"tool_calls": [{"function": {
            "name": name, "arguments": json.dumps(arguments)}}]}}]}).encode()

    def test_model_behavior_uses_multimodal_content_and_high_level_tool_only(self):
        with patch.object(self.client, "_send_completion", return_value=self.response()) as send:
            result = self.client.request_behavior({"proximity": "SAFE"}, frame_jpeg=JPEG)
        self.assertEqual(result["behavior"], "attend")
        payload = send.call_args.args[0]
        content = payload["messages"][1]["content"]
        self.assertEqual(content[1]["type"], "image_url")
        self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertNotIn("joint", json.dumps(payload["tools"]))

    def test_behavior_rejects_extra_joint_fields_nonfinite_numbers_and_wrong_tools(self):
        invalid = [{"behavior": "attend", "intensity": 2, "duration_s": 4},
                   {"behavior": "attend", "intensity": True, "duration_s": 4},
                   {"behavior": "attend", "intensity": float("nan"), "duration_s": 4},
                   {"behavior": "dance_raw", "intensity": 0.5, "duration_s": 4},
                   {"behavior": "attend", "intensity": 0.5, "duration_s": 100},
                   {"behavior": "attend", "intensity": 0.5, "duration_s": 4, "joints": {}}]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_behavior(value)
        with patch.object(self.client, "_send_completion", return_value=self.response("write_joint")):
            with self.assertRaises(AgentClientError):
                self.client.request_behavior({})

    def test_conversation_preserves_text_format_without_image(self):
        with patch.object(self.client, "_send_completion", return_value=b"unused") as send, \
                self.assertRaises(AgentClientError):
            self.client.request_plan(system_prompt="system", original_text="hi", normalized_text="hi", robot_context={"proximity": "SAFE"})
        content = send.call_args.args[0]["messages"][1]["content"]
        self.assertIsInstance(content, str)
        self.assertEqual(json.loads(content)["robot_context"]["proximity"], "SAFE")

    def test_bad_or_oversized_image_never_reaches_transport(self):
        for frame in (b"notjpeg", b"\xff\xd8" + b"x" * 260_000 + b"\xff\xd9"):
            with self.subTest(size=len(frame)), patch.object(self.client, "_send_completion") as send, self.assertRaises(ValueError):
                self.client.request_behavior({}, frame_jpeg=frame)
            send.assert_not_called()

    def test_provider_errors_cannot_echo_submitted_image_in_task_error(self):
        with patch.object(self.client, "_send_completion", side_effect=AgentClientError("Model API returned HTTP 400: base64 private-image")):
            with self.assertRaisesRegex(AgentClientError, "^Model API returned HTTP 400$"):
                self.client.request_behavior({}, frame_jpeg=JPEG)

    def test_transport_enforces_total_deadline_without_waiting_for_idle_timeout(self):
        self.client.settings = replace(self.client.settings, timeout_seconds=0.02)
        async def trickling_response(*args):
            await asyncio.sleep(1)
            return b"not reached"
        with patch.object(self.client, "_request", side_effect=trickling_response):
            started = time.monotonic()
            with self.assertRaisesRegex(AgentClientError, "timed out"):
                self.client._send_completion({"messages": []})
            self.assertLess(time.monotonic() - started, 0.5)


class AgenticServiceTest(unittest.TestCase):
    def setUp(self):
        self.dispatched = []
        self.service = AgentService(plan_callback=lambda plan, context: self.dispatched.append(plan), stop_callback=lambda reason: {})
        self.addCleanup(self.service.shutdown)

    def configure_without_threads(self):
        self.service._settings = AgentSettings("妞妞", "https://example.com/v1", "vision", "private-key")

    def test_ready_expires_periodically_without_start_or_get_request(self):
        task = AgentTask("orphan", "", "", (), state="READY", plan=PLAN, updated_at=time.time() - 46)
        self.service._tasks[task.task_id] = task
        self.service._refresh_interaction_pending_locked()
        self.assertTrue(self.service.interaction_pending())
        self.service.start()
        deadline = time.monotonic() + 1.0
        while self.service.interaction_pending() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertFalse(self.service.interaction_pending())
        self.assertEqual(task.state, "CANCELLED")
        self.assertFalse(self.dispatched)
        with self.assertRaises(RuntimeError):
            self.service.start_ready(task.task_id, client_id="test", speech_duration_s=1)

    def test_confirmation_and_ready_have_separate_bounded_deadlines(self):
        now = time.time()
        for task_id, state, age in (("ready", "READY", 46), ("confirm", "WAITING_CONFIRMATION", 121), ("fresh", "READY", 2)):
            self.service._tasks[task_id] = AgentTask(task_id, "", "", (), state=state, updated_at=now - age)
        self.service._refresh_interaction_pending_locked()
        self.assertEqual(self.service.expire_waiting_tasks(now), 2)
        self.assertTrue(self.service.interaction_pending(), "新的 READY 仍应持有用户优先权")
        self.assertEqual(self.service._tasks["fresh"].state, "READY")

    def test_context_provider_adds_only_present_kwargs_preserving_fake_clients(self):
        self.configure_without_threads()
        task = AgentTask("context-task", "讲个故事", "讲个故事", ())
        self.service.set_robot_context_provider(lambda: {})
        with patch("so101_human_follow.agent_service.OpenAICompatibleClient") as factory:
            factory.return_value.request_plan.return_value = PLAN
            self.service._request_cloud_plan(task, None, None)
            kwargs = factory.return_value.request_plan.call_args.kwargs
            self.assertNotIn("robot_context", kwargs)
            self.assertNotIn("frame_jpeg", kwargs)
        self.service.set_robot_context_provider(lambda: {"robot_context": {"proximity": "SAFE"}, "frame_jpeg": JPEG})
        with patch("so101_human_follow.agent_service.OpenAICompatibleClient") as factory:
            factory.return_value.request_plan.return_value = PLAN
            self.service._request_cloud_plan(task, None, None)
            self.assertEqual(factory.return_value.request_plan.call_args.kwargs["frame_jpeg"], JPEG)
        self.assertFalse(self.service._visual_clients)

    def test_revoke_vision_during_snapshot_drops_image_before_request(self):
        self.configure_without_threads()
        def provider():
            self.service.cancel_visual_requests()
            return {"robot_context": {"proximity": "SAFE"}, "frame_jpeg": JPEG}
        self.service.set_robot_context_provider(provider)
        with patch("so101_human_follow.agent_service.OpenAICompatibleClient") as factory:
            factory.return_value.request_plan.return_value = PLAN
            self.service._request_cloud_plan(AgentTask("task", "", "", ()), None, None)
            self.assertNotIn("frame_jpeg", factory.return_value.request_plan.call_args.kwargs)

    def test_revoke_vision_during_call_rejects_even_a_noncooperating_late_result(self):
        self.configure_without_threads()
        self.service.set_robot_context_provider(lambda: {"frame_jpeg": JPEG})
        def return_late(**kwargs):
            self.service.cancel_visual_requests()
            return PLAN
        with patch("so101_human_follow.agent_service.OpenAICompatibleClient") as factory:
            factory.return_value.request_plan.side_effect = return_late
            with self.assertRaises(RuntimeError):
                self.service._request_cloud_plan(AgentTask("task", "", "", ()), None, None)
            factory.return_value.cancel.assert_called()

    def test_background_model_is_short_timeout_and_cannot_run_over_user_intake(self):
        self.configure_without_threads()
        with patch("so101_human_follow.agent_service.OpenAICompatibleClient") as factory:
            factory.return_value.request_behavior.return_value = {"behavior": "rest", "intensity": 0.2, "duration_s": 3}
            self.assertIsNotNone(self.service.agentic_model_decision({}, frame_jpeg=JPEG))
            self.assertEqual(factory.call_args.args[0].timeout_seconds, 8)
            with self.service.reserve_interaction():
                self.assertIsNone(self.service.agentic_model_decision({}, frame_jpeg=JPEG))
            self.assertEqual(factory.return_value.request_behavior.call_count, 1)

    def test_background_model_rechecks_authorization_before_sending(self):
        self.configure_without_threads()
        self.service.set_robot_context_provider(lambda: {})
        with patch("so101_human_follow.agent_service.OpenAICompatibleClient") as factory:
            self.assertIsNone(self.service.agentic_model_decision({}, frame_jpeg=JPEG))
            factory.return_value.request_behavior.assert_not_called()

    def test_stop_and_clear_key_cancel_background_requests(self):
        self.configure_without_threads()
        with patch("so101_human_follow.agent_service.OpenAICompatibleClient") as factory:
            client = factory.return_value
            self.service._agentic_client = client
            self.service.cancel_all("STOP")
            client.cancel.assert_called()
            self.service.clear_api_key()
            self.assertFalse(self.service.agentic_model_available())


if __name__ == "__main__":
    unittest.main()
