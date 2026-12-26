"""Shared decisions to coordinated real-engine motion using an encoder plant."""
import unittest
from dataclasses import replace
from types import SimpleNamespace

import test_companion_baseline_engine as fixture
from so101_human_follow.agentic_runtime import AgenticRuntime
from so101_human_follow.agent_service import AgentService, AgentTask
from so101_human_follow.web_engine import ControlError

S, E, P, R = "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos"
SOCIAL = {"name": "perform_social_skill", "arguments": {"skill": "stretch", "count": 1,
                                                            "intensity": "normal", "speed": "normal"}}


class SocialEngineFlowTests(unittest.TestCase):
    def setUp(self):
        self.b = fixture.CompanionBaselineEngineTest()
        self.b.setUp()
        self.addCleanup(self.b.doCleanups)
        self.engine = self.b.engine
        self.b.enable()
        for _ in range(12):
            self.b.tick(distance="SAFE", attention="verified")

    def start(self):
        return self.engine._start_agent_plan([SOCIAL], client_id=self.b.f.client_id,
                                             submitted_epoch=self.engine._epoch)

    def test_explicit_skill_moves_multiple_axes_returns_and_resumes_companion(self):
        entry = dict(self.b.f.positions)
        self.start()
        for _ in range(300):
            self.b.tick(distance="SAFE", attention="verified")
            if self.engine._agent_plan is None:
                break
        self.assertEqual(self.engine._agent_motion_state, "COMPLETE", self.engine._agent_motion_message)
        self.assertGreater(self.engine._agent_social_excursion[S], 3.)
        self.assertGreater(self.engine._agent_social_excursion[E], 3.)
        self.assertGreater(self.engine._agent_social_excursion[R], .5)
        self.assertTrue(self.engine._agent_return_verified)
        for joint in (S, E, P, R):
            self.assertLessEqual(abs(self.b.f.positions[joint] - entry[joint]), 3.0)
        self.assertIsNotNone(self.engine._companion_client)
        self.b.assert_envelope()

    def test_background_graph_really_starts_full_skills_and_reuses_serial_executor(self):
        runtime = AgenticRuntime(self.engine.agentic_observation, self.engine.apply_agentic_behavior,
                                 SimpleNamespace(agentic_model_available=lambda: False))
        ids, plans = set(), set()
        for _ in range(160):
            runtime._tick()
            self.b.tick(distance="SAFE", attention="verified")
            if self.engine._agent_social_active:
                ids.add(self.engine._agent_plan_epoch)
                plans.add(self.engine._agent_plan.name)
        self.assertTrue(plans)
        self.assertTrue(all("perform_social_skill" in name for name in plans))
        self.assertLessEqual(len(ids), 2, "12-second cooldown must limit discrete skills")
        self.assertTrue(any(P in write for write in self.b.f.writes))
        self.assertTrue(any(R in write for write in self.b.f.writes))
        self.b.assert_envelope()

    def test_large_skill_requires_current_scene_but_simple_gripper_keeps_camera_free_path(self):
        self.b.f.clock += 1.
        writes, holds = len(self.b.f.writes), self.b.f.holds
        with self.assertRaises(ControlError):
            self.start()
        self.assertEqual(len(self.b.f.writes), writes)
        self.assertEqual(self.b.f.holds, holds)
        result = self.engine._start_agent_plan([{"name": "open_gripper", "arguments": {}}],
                                               client_id=self.b.f.client_id, submitted_epoch=self.engine._epoch)
        self.assertTrue(result["ok"])

    def test_freshness_and_distance_change_cancel_without_automatic_return(self):
        for perception in ({"distance": "TOO_CLOSE"}, {"distance": "SLOW"}):
            with self.subTest(perception=perception):
                self.b.frame(distance="SAFE", attention="verified")
                self.start()
                before = len(self.b.f.writes)
                self.b.tick(attention="verified", **perception)
                self.assertIsNone(self.engine._agent_plan)
                self.assertEqual(self.engine._agent_motion_state, "CANCELLED")
                self.assertEqual(len(self.b.f.writes), before)
                self.engine._hold_agent_if_pending()

    def test_write_time_camera_change_rejects_goal_even_after_tick_gate(self):
        original = self.engine._robot.send_agent_targets
        self.start()
        def change_camera(*args, **kwargs):
            self.engine._camera_session += 1
            return original(*args, **kwargs)
        self.engine._robot.send_agent_targets = change_camera
        before = len(self.b.f.writes)
        for _ in range(5):
            self.b.tick(distance="SAFE", attention="verified")
            if self.engine._agent_plan is None:
                break
        self.assertIsNone(self.engine._agent_plan)
        self.assertEqual(len(self.b.f.writes), before)

    def test_frozen_social_body_latches_and_background_cannot_restart_it(self):
        original = self.engine._robot.send_agent_targets
        frozen = {j: self.b.f.positions[j] for j in (S, E, P, R)}
        def send(*args, **kwargs):
            result = original(*args, **kwargs)
            self.b.f.positions.update(frozen)
            return result
        self.engine._robot.send_agent_targets = send
        self.start()
        for _ in range(150):
            self.b.tick(distance="SAFE", attention="verified")
            if self.engine._agent_plan is None:
                break
        self.assertEqual(self.engine._social_feedback["state"], "stalled")
        self.assertIsNotNone(self.engine._companion_social_fault)
        self.assertEqual(self.engine._agent_motion_state, "CANCELLED")
        self.assertIsNone(self.engine._companion_skill_block_reason_locked(
            self.b.f.clock, self.b.f.target_id, self.b.f.client_id),
            "a scoped feedback latch must leave healthy-axis responses available")
        self.assertTrue({S, E} <= self.engine._agent_fault_excluded_joints_locked())
        after = len(self.b.f.writes)
        for _ in range(12):
            self.b.tick(distance="SAFE", attention="verified")
        self.assertGreater(len(self.b.f.writes), after, "healthy gaze may continue")
        self.assertTrue(all(not {S, E} & set(w) for w in self.b.f.writes[after:]),
                        "baseline cannot retry axes latched by full-body execution")
        self.assertEqual(self.engine.companion_status()["companion"]["body_feedback"]["state"], "stalled")

    def test_excluded_id4_stays_excluded_in_plan_and_fixed_goals(self):
        self.engine.config = replace(self.engine.config,
                                     robot=replace(self.engine.config.robot, agent_excluded_joints=(P,)))
        start = len(self.b.f.writes)
        self.start()
        self.assertTrue(all(P not in frame.active_joints for frame in self.engine._agent_plan.keyframes))
        for _ in range(80):
            self.b.tick(distance="SAFE", attention="verified")
            if self.engine._agent_plan is None:
                break
        self.assertTrue(all(P not in write for write in self.b.f.writes[start:]))

    def test_stop_never_replays_an_old_social_decision(self):
        runtime = AgenticRuntime(self.engine.agentic_observation, self.engine.apply_agentic_behavior,
                                 SimpleNamespace(agentic_model_available=lambda: False))
        runtime._tick()
        self.b.tick(distance="SAFE", attention="verified")
        self.engine.disarm("offline emergency stop")
        self.engine._hold_agent_if_pending()
        before = len(self.b.f.writes)
        for _ in range(30):
            runtime._tick()
            self.b.tick(distance="SAFE", attention="verified")
        self.assertIsNone(self.engine._companion_client)
        self.assertIsNone(self.engine._agent_plan)
        self.assertEqual(len(self.b.f.writes), before)

    def test_short_acknowledgement_cannot_finish_with_id4_frozen_while_other_axes_move(self):
        original = self.engine._robot.send_agent_targets
        frozen_pitch = self.b.f.positions[P]
        def send(*args, **kwargs):
            result = original(*args, **kwargs)
            self.b.f.positions[P] = frozen_pitch
            return result
        self.engine._robot.send_agent_targets = send
        self.engine._start_agent_plan(
            [{"name": "perform_social_skill", "arguments": {"skill": "acknowledge", "speed": "normal"}}],
            client_id=self.b.f.client_id, submitted_epoch=self.engine._epoch)
        self.assertGreater(self.engine._agent_social_expected[P], 2.5)
        for _ in range(120):
            self.b.tick(distance="SAFE", attention="verified")
            if self.engine._agent_plan is None:
                break
        self.assertEqual(self.engine._agent_motion_state, "CANCELLED")
        self.assertIn(P, self.engine._social_feedback["stalled_joints"])
        self.assertGreater(self.engine._agent_social_excursion[S], .1)

    def test_audio_pause_discards_cancelled_goals_without_counting_pause_as_stall(self):
        result = self.engine._start_agent_plan([SOCIAL], client_id=self.b.f.client_id,
                                              submitted_epoch=self.engine._epoch,
                                              speech_duration_s=10., media_duration_s=10.)
        motion = result["agent_motion"]["motion_id"]
        self.engine._social_last_targets = {S: self.b.f.positions[S] + 1.}
        self.engine._social_monitor.update(self.b.f.clock, self.b.f.positions, self.engine._social_last_targets)
        self.assertTrue(self.engine.update_agent_playback(
            client_id=self.b.f.client_id, motion_id=motion, position_s=0., duration_s=10.,
            state="paused", sequence=1))
        for sequence in range(2, 12):
            self.b.f.clock += .5
            self.engine.heartbeat(self.b.f.client_id)
            self.engine.update_agent_playback(client_id=self.b.f.client_id, motion_id=motion,
                position_s=0., duration_s=10., state="paused", sequence=sequence)
            self.engine._pause_agent_for_audio(self.b.f.clock, self.engine._agent_plan)
        self.assertFalse(self.engine._social_last_targets)
        self.engine.update_agent_playback(client_id=self.b.f.client_id, motion_id=motion,
            position_s=0., duration_s=10., state="playing", sequence=12)
        self.b.tick(distance="SAFE", attention="verified")
        self.assertIsNone(self.engine._companion_social_fault)

    def test_unidentified_face_is_insufficient_to_start_large_skill(self):
        self.engine._detection = replace(self.engine._detection, head_track_id=None)
        with self.assertRaises(ControlError):
            self.start()

    def test_user_greeting_reads_same_scene_without_being_blocked_by_its_own_priority(self):
        plans = []
        service = AgentService(plan_callback=lambda p, c: plans.append(p), stop_callback=lambda r: {})
        self.engine._user_interaction_pending = service.interaction_pending
        runtime = AgenticRuntime(self.engine.agentic_observation, self.engine.apply_agentic_behavior, service)
        service.set_decision_scene_provider(runtime.scene_for_decision)
        task = AgentTask("real-context-greeting", "你好", "你好", (), context={"source": "voice"})
        service._tasks[task.task_id] = task
        service._refresh_interaction_pending_locked()
        scene = runtime.scene_for_decision()
        self.assertTrue(scene["user_pending"])
        self.assertFalse(scene["control_ready"], "autonomous must yield to the person")
        self.assertTrue(scene["language_motion_ready"], "the person's task may still plan")
        service._process_task(task.task_id)
        self.assertEqual(task.state, "COMPLETED", task.error)
        self.assertEqual(plans[0].actions[0].name, "perform_social_skill")

    def test_autonomous_full_skill_yields_to_a_new_user_task_or_hand_intent(self):
        for user in (True, False):
            with self.subTest(user=user):
                self.b.frame(distance="SAFE", attention="verified", hands=False)
                self.engine._start_agent_plan([SOCIAL], client_id=self.b.f.client_id,
                    submitted_epoch=self.engine._epoch, companion_skill_track=self.b.f.target_id)
                self.engine._user_interaction_pending = lambda: user
                before = len(self.b.f.writes)
                self.b.tick(distance="SAFE", attention="verified", hands=not user)
                self.assertIsNone(self.engine._agent_plan)
                self.assertEqual(self.engine._agent_motion_state, "CANCELLED")
                self.assertEqual(len(self.b.f.writes), before)
                self.engine._user_interaction_pending = lambda: False
                self.engine._hold_agent_if_pending()


if __name__ == "__main__":
    unittest.main()
