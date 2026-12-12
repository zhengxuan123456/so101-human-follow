"""A submitted user interaction owns planning gaps without holding engine locks."""
import unittest
from unittest.mock import patch

from so101_human_follow.agent_schema import AgentAction, InteractionPlan
from so101_human_follow.agent_service import AgentService
from so101_human_follow.web_app import create_app
from test_companion_hand_engine import _CompanionEngineFixture


class AgentInteractionPriorityTest(_CompanionEngineFixture):
    def setUp(self):
        super().setUp()
        self.service = AgentService(plan_callback=lambda plan, context: {"ok": True}, stop_callback=lambda reason: {})
        self.engine._user_interaction_pending = self.service.interaction_pending
        self.no_worker = patch.object(self.service, "start", return_value=None)
        self.no_worker.start()
        self.addCleanup(self.no_worker.stop)

    def submit(self, text="跟我聊聊今天的计划", **extra):
        return self.service.submit_text(text, context={"client_id": self.f.client_id, "language": "zh", **extra})

    def test_cloud_thinking_cannot_be_preempted_by_an_idle_skill_or_continuous_motion(self):
        self.skills.stop()  # Exercise the real idle policy during the thinking gap.
        self.enable()
        for _ in range(3):
            self.tick()
        queued = self.submit()
        epoch, writes = self.engine._epoch, len(self.f.writes)

        def think(*args):
            self.assertTrue(self.service.interaction_pending())
            for _ in range(35):
                self.tick()
            self.assertIsNone(self.engine._agent_plan)
            self.assertEqual(self.engine._epoch, epoch)
            self.assertEqual(len(self.f.writes), writes)
            return InteractionPlan("1.0", "我在听。", (), False)

        with patch.object(self.service, "_request_cloud_plan", side_effect=think):
            self.service._process_task(queued["task_id"])
        self.assertEqual(self.service.get_task(queued["task_id"])["state"], "COMPLETED")
        self.assertFalse(self.service.interaction_pending())
        self.assertTrue(self.engine._companion_robot_available_locked())

    def test_deferred_ready_plan_keeps_reservation_until_dispatch_completes(self):
        dispatched = []

        def dispatch(plan, context):
            dispatched.append(self.service.interaction_pending())
            return {"ok": True}

        self.service._plan_callback = dispatch
        with self.service.reserve_interaction():
            queued = self.submit("你好然后打开夹爪", defer_motion=True)
            self.service._process_task(queued["task_id"])
            self.assertEqual(self.service.get_task(queued["task_id"])["state"], "READY")
        self.assertTrue(self.service.interaction_pending(), "leaving HTTP intake must not free a prepared action")
        self.service.start_ready(queued["task_id"], client_id=self.f.client_id, speech_duration_s=1)
        self.assertEqual(dispatched, [True], "reservation lasts through synchronous engine scheduling")
        self.assertFalse(self.service.interaction_pending())

    def test_failure_and_stop_release_pending_tasks(self):
        queued = self.submit()
        self.assertTrue(self.service.interaction_pending())
        self.service._finish_failed(queued["task_id"], "model unavailable")
        self.assertFalse(self.service.interaction_pending())
        self.submit()
        self.service.reserve_voice_input()
        self.service.cancel_all("operator STOP")
        self.assertFalse(self.service.interaction_pending())

    def test_confirmation_keeps_priority_until_explicit_cancellation(self):
        queued = self.submit()
        confirmation = InteractionPlan("1.0", "确认后开始。", (AgentAction("perform_dance", {"style": "happy"}),), True)
        with patch.object(self.service, "_request_cloud_plan", return_value=confirmation):
            self.service._process_task(queued["task_id"])
        self.assertEqual(self.service.get_task(queued["task_id"])["state"], "WAITING_CONFIRMATION")
        self.assertTrue(self.service.interaction_pending())
        self.service.cancel(queued["task_id"])
        self.assertFalse(self.service.interaction_pending())

    def test_api_intake_is_reserved_before_preemption_and_hands_off_to_task(self):
        app = create_app(self.engine, agent_service=self.service, control_token="priority-test")
        app.config.update(TESTING=True)
        client = app.test_client()
        client.get("/")
        submitted = []
        original = self.service.submit_text

        def receive(text, *, context):
            self.assertTrue(self.service.interaction_pending())
            queued = original(text, context=context)
            submitted.append(queued["task_id"])
            return queued

        # An HTTP wait can fail or time out while the task remains queued. Its
        # intake finally must preserve the task's independent pending state.
        with patch.object(self.service, "submit_text", side_effect=receive), \
                patch.object(self.service, "get_task", side_effect=[
                    {"task_id": "placeholder", "state": "QUEUED"}, RuntimeError("HTTP wait ended")]):
            response = client.post("/api/agent/message", json={"text": "聊聊项目"}, headers={
                "X-Client-Id": self.f.client_id, "Origin": "http://localhost",
            })
        self.assertEqual(response.status_code, 409)
        self.assertTrue(self.service.interaction_pending())
        self.service.cancel_all("test cleanup")
        self.assertFalse(self.service.interaction_pending())

    def test_voice_interrupt_gap_is_reserved_without_a_permanent_missing_transcript_lock(self):
        app = create_app(self.engine, agent_service=self.service, control_token="priority-test")
        app.config.update(TESTING=True)
        client = app.test_client()
        client.get("/")
        response = client.post("/api/agent/interrupt", json={}, headers={
            "X-Client-Id": self.f.client_id, "Origin": "http://localhost",
        })
        self.assertEqual(response.status_code, 200)
        self.assertTrue(self.service.interaction_pending())
        self.f.clock += 16
        self.assertFalse(self.service.interaction_pending())


if __name__ == "__main__":
    unittest.main()
