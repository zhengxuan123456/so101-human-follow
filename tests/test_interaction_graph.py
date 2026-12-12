"""Shared graph routing, cancellation and privacy with fake planners only."""
import concurrent.futures
import copy
import json
import threading
import unittest
from unittest.mock import Mock, patch

from so101_human_follow.agent_schema import AgentAction, InteractionPlan
from so101_human_follow.interaction_graph import UnifiedDecisionGraph


class InteractionGraphTest(unittest.TestCase):
    def setUp(self):
        self.graph = UnifiedDecisionGraph()
        self.plan = InteractionPlan("1.0", "private-reply", (AgentAction("open_gripper", {"speed": "slow"}),), False)
        self.current = True

    def decide(self, **kwargs):
        arguments = dict(kind="text", event_id="task-1", generation=3,
                         is_current=lambda: self.current, local_candidate=lambda: self.plan)
        arguments.update(kwargs)
        return self.graph.decide(**arguments)

    def test_real_graph_has_shared_routes_and_no_checkpoint(self):
        self.assertEqual(self.graph.backend, "langgraph")
        self.assertTrue({"assess_event", "select_local", "select_model", "validate_result"}
                        <= set(self.graph._graph.get_graph().nodes))
        self.assertIsNone(self.graph._graph.checkpointer)
        result = self.decide()
        self.assertEqual(result.value, self.plan)
        self.assertEqual(result.reason_code, "ready")
        self.assertEqual(result.route, "local")
        self.assertFalse(self.graph._invocations)

    def test_voice_and_text_share_local_first_routing(self):
        model = Mock(side_effect=AssertionError("Explicit local intent must not call a model"))
        for kind in ("voice", "text"):
            with self.subTest(kind=kind):
                result = self.decide(kind=kind, model_candidate=model)
                self.assertIs(result.value, self.plan)
                self.assertEqual(result.route, "local")
        model.assert_not_called()

    def test_local_miss_routes_to_existing_cloud_planner(self):
        local = Mock(return_value=None)
        cloud = Mock(return_value=self.plan)
        validate = Mock(side_effect=lambda value: value)
        result = self.decide(local_candidate=local, model_candidate=cloud, validate=validate)
        self.assertEqual(result.route, "cloud")
        self.assertEqual(result.value, self.plan)
        local.assert_called_once_with()
        cloud.assert_called_once_with()
        validate.assert_called_once_with(self.plan)

    def test_autonomous_completed_model_candidate_uses_same_compiled_graph(self):
        candidate = {"behavior": "curious", "intensity": .8, "duration_s": 5}
        local = Mock(side_effect=AssertionError("Completed model candidate should take its selected route"))
        result = self.decide(kind="autonomous", prefer_model=True, local_candidate=local,
                             model_candidate=lambda: candidate, validate=lambda c: {**c, "validated": True},
                             assess=lambda: None)
        self.assertEqual(result.route, "cloud")
        self.assertEqual(result.value["behavior"], "curious")
        self.assertTrue(result.value["validated"])
        local.assert_not_called()

    def test_assessment_is_per_event_not_a_global_camera_requirement(self):
        scene = {"companion_enabled": False, "control_ready": False, "proximity": "UNKNOWN"}
        self.assertIs(self.decide(scene=scene).value, self.plan)
        local = Mock()
        result = self.decide(kind="autonomous", scene=scene, assess=lambda: "companion_inactive", local_candidate=local)
        self.assertIsNone(result.value)
        self.assertEqual(result.reason_code, "companion_inactive")
        local.assert_not_called()

    def test_superseded_event_never_starts_planning(self):
        self.current = False
        local, model = Mock(), Mock()
        result = self.decide(local_candidate=local, model_candidate=model)
        self.assertIsNone(result.value)
        self.assertEqual(result.reason_code, "superseded")
        local.assert_not_called()
        model.assert_not_called()

    def test_cancel_during_local_selection_cannot_fall_through_to_cloud(self):
        def local():
            self.current = False
            return None
        cloud, validate = Mock(), Mock()
        result = self.decide(local_candidate=local, model_candidate=cloud, validate=validate)
        self.assertIsNone(result.value)
        self.assertEqual(result.reason_code, "superseded")
        cloud.assert_not_called()
        validate.assert_not_called()

    def test_late_cloud_result_is_rejected_before_validation(self):
        def cloud():
            self.current = False
            return self.plan
        validate = Mock()
        result = self.decide(local_candidate=lambda: None, model_candidate=cloud, validate=validate)
        self.assertIsNone(result.value)
        self.assertEqual(result.reason_code, "superseded")
        validate.assert_not_called()

    def test_cancel_during_validation_cannot_escape_as_ready(self):
        def validate(candidate):
            self.current = False
            return candidate
        result = self.decide(validate=validate)
        self.assertIsNone(result.value)
        self.assertEqual(result.reason_code, "superseded")
        self.assertFalse(self.graph._invocations)

    def test_final_return_boundary_revalidates_generation(self):
        checks = [True] * 6 + [False]
        result = self.decide(is_current=lambda: checks.pop(0))
        self.assertIsNone(result.value)
        self.assertEqual(result.reason_code, "superseded")

    def test_no_candidate_does_not_create_an_empty_success(self):
        result = self.decide(local_candidate=lambda: None)
        self.assertIsNone(result.value)
        self.assertEqual(result.reason_code, "no_candidate")
        result = self.decide(local_candidate=lambda: None, model_candidate=lambda: None)
        self.assertIsNone(result.value)
        self.assertEqual(result.route, "cloud")

    def test_graph_state_and_events_exclude_text_frames_and_plans(self):
        invocations = []
        invoke = self.graph._graph.invoke

        def capture(state, config):
            result = invoke(state, config)
            invocations.extend((copy.deepcopy(state), copy.deepcopy(result), copy.deepcopy(config)))
            return result

        scene = {"epoch": 4, "camera_session": 2, "companion_session": 8, "proximity": "SAFE",
                 "body_feedback": {"state": "commanded", "raw_reply": "private-feedback"},
                 "text": "private-transcript", "frame_jpeg": b"private-image", "api_key": "private-secret",
                 "positions": {"prompt": "private-position"}, "head_state": ["private-state"]}
        with patch.object(self.graph._graph, "invoke", side_effect=capture), self.assertLogs(
            "so101_human_follow.decision", level="INFO"
        ) as logs:
            result = self.decide(scene=scene)
        encoded = json.dumps(invocations, allow_nan=False) + str(logs.output) + repr(result)
        self.assertNotIn("private-", encoded)
        self.assertNotIn("frame_jpeg", encoded)
        self.assertEqual(invocations[1]["candidate_kind"], "interaction")
        self.assertEqual(invocations[1]["action_count"], 1)
        self.assertEqual(invocations[1]["scene"]["body_state"], "commanded")
        self.assertFalse(self.graph._invocations)

    def test_failed_callback_logs_only_error_type_and_releases_context(self):
        def model():
            raise RuntimeError("private-provider-error")
        with self.assertLogs("so101_human_follow.decision", level="INFO") as logs:
            with self.assertRaisesRegex(RuntimeError, "private-provider-error"):
                self.decide(local_candidate=lambda: None, model_candidate=model)
        self.assertNotIn("private-provider-error", str(logs.output))
        self.assertIn('"error_type":"RuntimeError"', str(logs.output))
        self.assertFalse(self.graph._invocations)

    def test_unknown_assessment_reason_never_leaks_free_text(self):
        with self.assertLogs("so101_human_follow.decision", level="INFO") as logs:
            result = self.decide(assess=lambda: "private-model-body")
        self.assertEqual(result.reason_code, "scene_rejected")
        self.assertNotIn("private-model-body", str(logs.output))

    def test_parallel_events_do_not_share_candidates_or_results(self):
        barrier = threading.Barrier(4)

        def run(index):
            def local():
                barrier.wait(timeout=2)
                return {"behavior": "happy", "index": index}
            return self.decide(event_id=f"parallel-{index}", local_candidate=local).value["index"]

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(run, range(4)))
        self.assertEqual(results, list(range(4)))
        self.assertFalse(self.graph._invocations)

    def test_local_fallback_preserves_all_routes_and_cancellation(self):
        with patch.dict("sys.modules", {"langgraph.graph": None}):
            fallback = UnifiedDecisionGraph()
        self.assertEqual(fallback.backend, "local_fallback")
        common = dict(kind="voice", event_id="fallback-1", generation=1, is_current=lambda: self.current)
        self.assertEqual(fallback.decide(**common, local_candidate=lambda: self.plan).route, "local")
        result = fallback.decide(**common, local_candidate=lambda: None, model_candidate=lambda: self.plan)
        self.assertEqual(result.route, "cloud")
        self.assertIs(result.value, self.plan)
        self.current = False
        self.assertIsNone(fallback.decide(**common, local_candidate=lambda: self.plan).value)
        self.assertFalse(fallback._invocations)

    def test_invalid_router_parameters_fail_before_candidate_callbacks(self):
        for overrides in ({"kind": "arbitrary"}, {"kind": []}, {"event_id": "private words"},
                          {"generation": True}, {"generation": -1}, {"prefer_model": 1},
                          {"is_current": True}, {"validate": {}}, {"model_candidate": "bad"}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.decide(**overrides)
        self.assertFalse(self.graph._invocations)


if __name__ == "__main__":
    unittest.main()
