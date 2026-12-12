"""Language and autonomous inputs share a graph; execution remains outside it."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import test_web_api as web_fixture
from so101_human_follow.agent_schema import AgentAction, InteractionPlan
from so101_human_follow.agent_service import AgentService, AgentTask
from so101_human_follow.agentic_runtime import AgenticRuntime
from so101_human_follow.web_app import create_app


class UnifiedAgentFlowTests(unittest.TestCase):
    def setUp(self):
        self.plans = []
        self.service = AgentService(plan_callback=lambda p, c: self.plans.append(p), stop_callback=lambda r: {})

    def task(self, text, source="text"):
        task = AgentTask("unified-offline-task", text, text, (), context={"source": source})
        self.service._tasks[task.task_id] = task
        return task

    def test_service_and_autonomous_use_the_same_compiled_graph_instance(self):
        runtime = AgenticRuntime(lambda **kw: {}, lambda d: False, self.service)
        self.assertIs(runtime._decision_graph, self.service.decision_graph)
        self.assertIs(runtime._graph, self.service.decision_graph._graph)

    def test_natural_greeting_uses_body_in_active_safe_social_context(self):
        scene = {"companion_enabled": True, "autonomous": True, "control_ready": True,
                 "proximity": "SAFE", "frame_age_s": .01, "target_id": "face-1",
                 "head_center": [.5, .5], "body_feedback": {"state": "holding"}}
        self.service.set_decision_scene_provider(lambda: dict(scene))
        task = self.task("你好")
        self.service._process_task(task.task_id)
        self.assertEqual(task.plan.actions[0].name, "perform_social_skill")
        self.assertEqual(task.plan.actions[0].arguments["skill"], "greet")
        self.assertEqual(task.plan.actions[0].arguments["count"], 1)
        scene["proximity"] = "SLOW"
        task = self.task("你好")
        self.service._process_task(task.task_id)
        self.assertEqual(task.plan.actions[0].name, "perform_greeting")

    def test_shared_context_does_not_change_an_explicit_gripper_command(self):
        self.service.set_decision_scene_provider(lambda: {
            "companion_enabled": True, "autonomous": True, "control_ready": True,
            "proximity": "SAFE", "frame_age_s": .01, "target_id": "face-1", "head_center": [.5, .5]})
        task = self.task("打开夹爪")
        self.service._process_task(task.task_id)
        self.assertEqual(task.plan.actions[0].name, "open_gripper")

    def test_voice_and_text_known_commands_use_graph_and_no_model(self):
        for source in ("voice", "text"):
            with self.subTest(source=source):
                task = self.task("舒展一下", source)
                with patch.object(self.service, "_request_cloud_plan", side_effect=AssertionError("No cloud needed")):
                    with self.assertLogs("so101_human_follow.decision", level="INFO") as captured:
                        self.service._process_task(task.task_id)
                self.assertEqual(task.state, "COMPLETED", task.error)
                self.assertEqual(task.plan_source, "local")
                self.assertEqual(task.plan.actions[0].name, "perform_social_skill")
                logs = "\n".join(captured.output)
                self.assertIn(f'"kind":"{source}"', logs)
                self.assertIn("validate_result", logs)
                self.assertNotIn("舒展一下", logs)

    def test_cloud_plan_is_validated_by_graph_before_dispatch(self):
        task = self.task("根据现在的情况回应我")
        candidate = InteractionPlan("1.0", "我在听。", (AgentAction("perform_social_skill", {"skill": "listen"}),), False)
        with patch.object(self.service, "_request_cloud_plan", return_value=candidate):
            self.service._process_task(task.task_id)
        self.assertEqual(task.plan_source, "cloud")
        self.assertEqual(task.state, "COMPLETED", task.error)
        self.assertEqual(task.plan.actions[0].arguments["count"], 1)

    def test_model_failure_cannot_echo_private_data_to_task_or_logs(self):
        task = self.task("根据画面回应")
        with patch.object(self.service, "_request_cloud_plan", side_effect=RuntimeError("PRIVATE_PROVIDER_SENTINEL")):
            with self.assertLogs("so101_human_follow", level="INFO") as captured:
                self.service._process_task(task.task_id)
        self.assertEqual(task.state, "FAILED")
        self.assertNotIn("PRIVATE_PROVIDER_SENTINEL", str(task.public()))
        self.assertNotIn("PRIVATE_PROVIDER_SENTINEL", "\n".join(captured.output))
        self.assertFalse(self.service.interaction_pending())

    def test_missing_plan_releases_pending_instead_of_leaving_thinking_forever(self):
        task = self.task("帮我回应一下")
        with patch.object(self.service, "_request_cloud_plan", return_value=None):
            self.service._process_task(task.task_id)
        self.assertEqual(task.state, "FAILED")
        self.assertFalse(self.service.interaction_pending())

    def test_new_generation_during_planning_cannot_dispatch_old_candidate(self):
        task = self.task("根据当前画面回应")
        candidate = InteractionPlan("1.0", "收到。", (), False)
        def supersede(*args):
            self.service.cancel_all("offline stop")
            return candidate
        with patch.object(self.service, "_request_cloud_plan", side_effect=supersede):
            self.service._process_task(task.task_id)
        self.assertEqual(task.state, "CANCELLED")
        self.assertFalse(self.plans)

    def test_http_message_connects_local_social_plan_to_existing_motion_dispatch(self):
        engine = web_fixture.FakeEngine()
        engine.has_lease = lambda client: client == engine.owner
        app = create_app(engine)
        self.addCleanup(app.extensions["so101_agent_service"].shutdown)
        self.addCleanup(app.extensions["so101_simulation"].shutdown)
        client = app.test_client()
        client.get("/")
        headers = {"X-Client-Id": "unified_http_client_123", "Origin": "http://localhost"}
        response = client.post("/api/agent/message", json={"text": "全身打招呼", "source": "voice"}, headers=headers)
        self.assertEqual(response.status_code, 200, response.json)
        self.assertTrue(engine.submissions)
        name, payload, actor = engine.submissions[-1]
        self.assertEqual(name, "agent_plan_start")
        self.assertEqual(payload["actions"][0]["name"], "perform_social_skill")
        self.assertEqual(payload["actions"][0]["arguments"]["skill"], "greet")
        self.assertEqual(actor, headers["X-Client-Id"])


if __name__ == "__main__":
    unittest.main()
