"""后台决策、优先级与隐私边界；不连接串口，不发网络请求。"""
import json
import threading
import time
import unittest
from unittest.mock import patch

from so101_human_follow.agent_client import AgentClientError
from so101_human_follow.agentic_runtime import AgenticRuntime, safe_scene
from so101_human_follow.config import ALL_JOINTS

JPEG = b"\xff\xd8test\xff\xd9"


class _Service:
    def __init__(self):
        self.available = False
        self.cancelled = 0
        self.visual_cancelled = 0
        self.entered, self.release = threading.Event(), threading.Event()
        self.result = {"behavior": "curious", "intensity": 0.8, "duration_s": 4.0}
        self.calls = []

    def agentic_model_available(self):
        return self.available

    def cancel_agentic_model(self):
        self.cancelled += 1

    def cancel_visual_requests(self):
        self.visual_cancelled += 1

    def agentic_model_decision(self, scene, *, frame_jpeg=None):
        self.calls.append((scene, frame_jpeg))
        self.entered.set()
        self.release.wait(1.5)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class AgenticRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.scene = {"epoch": 4, "camera_session": 2, "companion_session": 8, "target_id": "person-1",
                      "companion_enabled": True, "autonomous": True, "proximity": "SAFE", "head_state": "located",
                      "head_center": [0.5, 0.5], "hand_active": False, "user_pending": False,
                      "positions": {"shoulder_pan.pos": -4.2}, "body_feedback": {"state": "moving"}, "agent_motion": False}
        self.observed, self.applied = [], []
        self.service = _Service()
        self.runtime = AgenticRuntime(self.observe, self.apply, self.service)
        self.addCleanup(self.runtime.shutdown)
        self.addCleanup(self.service.release.set)

    def observe(self, include_image=False):
        self.observed.append(include_image)
        raw = {**self.scene, "observed_at": time.monotonic(), "frame_age_s": 0.02,
               "unknown_text": "never upload this", "api_key": "secret", "frame_jpeg": JPEG}
        if not include_image:
            raw.pop("frame_jpeg")
        return raw

    def apply(self, decision):
        self.applied.append(decision)
        return True

    def begin_model(self):
        self.service.available = True
        self.runtime.configure(True, True)
        self.runtime._tick()
        self.assertTrue(self.service.entered.wait(1))

    def finish_model(self):
        job = self.runtime._job
        self.service.release.set()
        self.assertTrue(job.done.wait(1))
        self.runtime._tick()

    def test_installed_langgraph_runs_real_nodes_without_hardware_effects(self):
        self.assertEqual(self.runtime.status()["graph_backend"], "langgraph")
        self.assertIn("validate_result", self.runtime._graph.get_graph().nodes)
        result = self.runtime._invoke_graph(safe_scene(self.observe()))
        self.assertEqual(result["decision"]["behavior"], "greet")
        self.assertEqual(result["decision"]["companion_session"], 8)
        self.assertFalse(self.applied, "图可单独执行，但提交回调只能在图外调用")
        encoded = json.dumps(result, allow_nan=False)
        self.assertNotIn("jpeg", encoded)
        self.assertNotIn("secret", encoded)
        self.assertNotIn("never upload", encoded)

    def test_default_is_local_no_image_and_rate_bounded(self):
        self.service.available = True
        for _ in range(5):
            self.runtime._tick()
        self.assertEqual(len(self.applied), 1)
        self.assertEqual(self.applied[0]["source"], "local")
        self.assertFalse(any(self.observed))
        self.assertFalse(self.service.calls)
        self.runtime._next_decision_at = 0
        self.runtime._tick()
        self.assertEqual(self.applied[-1]["behavior"], "curious")

    def test_missing_dependency_has_finite_local_fallback(self):
        with patch.dict("sys.modules", {"langgraph.graph": None}):
            runtime = AgenticRuntime(self.observe, self.apply, self.service)
        self.addCleanup(runtime.shutdown)
        self.assertEqual(runtime.status()["graph_backend"], "local_fallback")
        runtime._tick()
        self.assertEqual(self.applied[0]["source"], "local")

    def test_disabled_never_observes_or_requests_cloud(self):
        self.runtime.configure(False, True)
        self.runtime._tick()
        self.assertEqual(self.runtime.context_for_message(), {})
        self.assertEqual(self.observed, [])
        self.assertFalse(self.service.calls)

    def test_context_attaches_only_explicitly_authorized_fresh_image(self):
        context = self.runtime.context_for_message()
        self.assertNotIn("frame_jpeg", context)
        self.assertNotIn("unknown_text", context["robot_context"])
        self.runtime.configure(True, True)
        self.assertEqual(self.runtime.context_for_message()["frame_jpeg"], JPEG)
        self.runtime.configure(True, False)
        self.assertNotIn("frame_jpeg", self.runtime.context_for_message())
        self.assertGreater(self.service.visual_cancelled, 0)

    def test_invalid_settings_are_rejected(self):
        for values in ((1, False), (True, "false"), (None, False)):
            with self.assertRaises(ValueError):
                self.runtime.configure(*values)

    def test_unsafe_stale_and_higher_priority_scenes_do_not_apply(self):
        for changes in ({"proximity": "UNKNOWN"}, {"proximity": "TOO_CLOSE"}, {"user_pending": True},
                        {"agent_motion": True}, {"hand_active": True}, {"companion_enabled": False},
                        {"autonomous": False}, {"body_feedback": {"state": "stalled"}}):
            with self.subTest(changes=changes):
                self.scene.update(changes)
                self.runtime._tick()
                self.assertFalse(self.applied)
                self.scene.update({"proximity": "SAFE", "user_pending": False, "agent_motion": False,
                                   "hand_active": False, "companion_enabled": True, "autonomous": True,
                                   "body_feedback": {"state": "moving"}})
        raw = safe_scene(self.observe())
        raw["observed_at"] -= 5
        self.assertEqual(self.runtime._invoke_graph(raw)["reason_code"], "stale_scene")

    def test_slow_zone_uses_execution_layer_safety_without_double_shrinking(self):
        self.scene["proximity"] = "SLOW"
        self.runtime._tick()
        self.assertEqual(self.applied[0]["intensity"], 1.0)

    def test_explicit_local_joint_hold_keeps_local_planning_without_image_consent(self):
        self.service.available = True
        for state, field, joints in (
                ("stalled", "stalled_joints", ["elbow_flex.pos"]),
                ("held", "held_joints", ["shoulder_lift.pos", "elbow_flex.pos"]),
                ("fault", "stalled_joints", ["wrist_roll"]),
                ("partial_hold", "held_joints", ["gripper.pos"])):
            with self.subTest(state=state):
                self.scene["body_feedback"] = {"state": state, field: joints}
                self.runtime._next_decision_at = 0
                self.applied.clear()
                with self.assertLogs("so101_human_follow.agentic", level="INFO") as logs:
                    self.runtime._tick()
                self.assertEqual(len(self.applied), 1)
                self.assertEqual(self.applied[0]["source"], "local")
                self.assertEqual(self.runtime.status()["state"], "observing")
                self.assertIn('"held_joints":', "\n".join(logs.output))
        self.assertFalse(any(self.observed))
        self.assertFalse(self.service.calls)

    def test_scoped_joint_hold_allows_authorized_model_request_and_result(self):
        self.scene["body_feedback"] = {"state": "stalled", "stalled_joints": ["elbow_flex"]}
        self.begin_model()
        sent_scene = self.service.calls[0][0]
        self.assertEqual(sent_scene["body_feedback"], {
            "state": "stalled", "stalled_joints": ["elbow_flex.pos"], "scope_valid": True})
        self.assertEqual(safe_scene(sent_scene)["body_feedback"], sent_scene["body_feedback"])
        self.finish_model()
        self.assertEqual(self.applied[-1]["source"], "model")
        self.assertEqual(self.applied[-1]["behavior"], "curious")
        self.assertEqual(self.scene["body_feedback"]["state"], "stalled", "决策不清除执行层暂停")

    def test_scoped_hold_arriving_during_model_request_does_not_cancel_decision(self):
        self.begin_model()
        cancelled = self.service.cancelled
        self.scene["body_feedback"] = {"state": "held", "held_joints": ["shoulder_lift.pos", "elbow_flex.pos"]}
        self.runtime._tick()
        self.assertFalse(self.runtime._job.cancelled)
        self.assertEqual(self.service.cancelled, cancelled)
        self.finish_model()
        self.assertEqual(self.applied[-1]["source"], "model")

    def test_unscoped_or_malformed_fault_never_starts_model_or_applies(self):
        self.service.available = True
        self.runtime.configure(True, True)
        for feedback in (
                {"state": "stalled"},
                {"state": "held", "held_joints": []},
                {"state": "partial_hold", "held_joints": "elbow_flex.pos"},
                {"state": "fault", "held_joints": ["unknown_axis.pos"]},
                {"state": "stalled", "stalled_joints": ["elbow_flex.pos", "invalid-joint"]},
                {"state": "stalled", "stalled_joints": ["elbow_flex.pos", None]},
                {"state": "fault", "held_joints": list(ALL_JOINTS)},
                {"state": "held", "held_joints": ["elbow_flex.pos"], "scope_valid": False}):
            with self.subTest(feedback=feedback):
                self.scene["body_feedback"] = feedback
                self.runtime._tick()
                self.assertFalse(self.applied)
                self.assertFalse(self.service.calls)
                self.assertFalse(any(self.observed), "被拒场景不取图")
                self.assertEqual(self.runtime.status()["reason_code"], "body_feedback_hold")

    def test_local_hold_does_not_override_control_safety_or_priority(self):
        self.scene["body_feedback"] = {"state": "stalled", "stalled_joints": ["elbow_flex.pos"]}
        for key, value, reason in (("control_ready", False, "control_not_ready"),
                                   ("proximity", "TOO_CLOSE", "unsafe_proximity"),
                                   ("user_pending", True, "user_priority"),
                                   ("hand_active", True, "hand_priority"),
                                   ("agent_motion", True, "agent_motion_active"),
                                   ("companion_enabled", False, "companion_inactive")):
            with self.subTest(key=key):
                old = self.scene.get(key, True)
                self.scene[key] = value
                self.runtime._tick()
                self.assertFalse(self.applied)
                self.assertEqual(self.runtime.status()["reason_code"], reason)
                self.scene[key] = old

    def test_real_engine_motion_dict_and_control_readiness_contract(self):
        self.scene.update({"agent_motion": {"state": "IDLE", "active": False},
                           "head_state": "verified", "body_feedback": {"state": "commanded"},
                           "control_ready": True, "allow_search": True})
        projected = safe_scene(self.observe())
        self.assertFalse(projected["agent_motion"])
        self.assertEqual(projected["head_state"], "verified")
        self.assertEqual(projected["body_feedback"]["state"], "commanded")
        self.runtime._tick()
        self.assertEqual(len(self.applied), 1)
        self.scene["control_ready"] = False
        self.runtime._next_decision_at = 0
        self.runtime._tick()
        self.assertEqual(len(self.applied), 1)
        self.assertEqual(self.runtime.status()["reason_code"], "control_not_ready")

    def test_authorized_model_result_is_semantic_and_revalidated(self):
        self.begin_model()
        self.finish_model()
        decision = self.applied[-1]
        self.assertEqual(decision["source"], "model")
        self.assertEqual(decision["behavior"], "curious")
        self.assertLessEqual(decision["model_observed_at"], decision["observed_at"])
        self.assertGreater(decision["expires_at"], time.monotonic())
        self.assertEqual(len(self.service.calls), 1)
        self.assertEqual(self.service.calls[0][1], JPEG)
        self.assertNotIn("frame_jpeg", self.service.calls[0][0])
        self.assertNotIn("frame_jpeg", json.dumps(self.runtime.status()))

    def test_late_models_cannot_restore_after_stop_or_scene_change(self):
        for key, value in (("epoch", 5), ("camera_session", 3), ("companion_session", 9),
                           ("target_id", "person-2"), ("user_pending", True), ("companion_enabled", False),
                           ("proximity", "UNKNOWN"), ("head_center", [0.95, 0.5]),
                           ("body_feedback", {"state": "fault"})):
            with self.subTest(key=key):
                self.setUp()
                self.begin_model()
                self.scene[key] = value
                self.runtime._tick()
                self.finish_model()
                self.assertFalse(any(d["source"] == "model" for d in self.applied))
                self.assertGreater(self.service.cancelled, 1)
                self.runtime.shutdown()

    def test_consent_revoked_and_reenabled_rejects_old_job(self):
        self.begin_model()
        self.runtime.configure(True, False)
        self.runtime.configure(True, True)
        self.finish_model()
        self.assertFalse(any(d["source"] == "model" for d in self.applied))

    def test_invalid_model_schema_uses_backoff_and_local_behavior(self):
        self.service.result = {"behavior": "curious", "intensity": float("nan"), "duration_s": 4}
        self.begin_model()
        self.finish_model()
        self.assertEqual(len(self.applied), 1)
        self.assertEqual(self.applied[0]["source"], "local")
        self.assertGreater(self.runtime.status()["next_model_in_s"], 14)
        self.assertEqual(self.runtime.status()["error_code"], "model_failed")

    def test_model_timeout_cancels_without_spawning_another_thread(self):
        self.begin_model()
        job = self.runtime._job
        job.started_at -= 9
        self.runtime._tick()
        self.assertTrue(job.cancelled)
        self.assertEqual(self.runtime.status()["error_code"], "model_timeout")
        self.assertIs(self.runtime._job, job)
        self.assertEqual(len(self.service.calls), 1)
        self.finish_model()
        self.assertFalse(any(d["source"] == "model" for d in self.applied))

    def test_model_http_failure_is_sticky_safe_status_without_provider_details(self):
        self.service.result = AgentClientError("Model API returned HTTP 401: private-key image-data")
        self.begin_model()
        self.finish_model()
        self.runtime._tick()
        status = self.runtime.status()
        self.assertEqual(status["error_code"], "model_failed")
        self.assertEqual(status["model_http_status"], 401)
        self.assertNotIn("private-key", json.dumps(status))
        self.assertNotIn("image-data", json.dumps(status))

    def test_final_apply_rechecks_companion_session_and_user_priority(self):
        decision = self.runtime._invoke_graph(safe_scene(self.observe()))["decision"]
        self.scene["companion_session"] += 1
        self.assertFalse(self.runtime._commit(decision, self.runtime._generation))
        self.assertFalse(self.applied)

    def test_explicit_start_is_idempotent_and_shutdown_is_bounded(self):
        self.assertFalse(self.runtime.status()["running"])
        self.runtime.start()
        thread = self.runtime._thread
        self.runtime.start()
        self.assertIs(thread, self.runtime._thread)
        self.runtime.shutdown()
        self.assertFalse(self.runtime.status()["running"])
        self.assertEqual(self.runtime.context_for_message(), {})


if __name__ == "__main__":
    unittest.main()
