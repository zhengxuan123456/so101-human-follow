"""Local motor feedback holds must not become whole-robot motion permissions.

The encoder plant below records fixed goals as well as active goals: an adapter
can write either, and its current-position hold is also a motor command.
"""
import copy
import unittest

import test_companion_baseline_engine as fixture
from so101_human_follow.web_engine import ControlError


S, E = "shoulder_lift.pos", "elbow_flex.pos"
Y, P, R, G = "shoulder_pan.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"
PAIR = {S, E}
SOCIAL = {"name": "perform_social_skill", "arguments": {
    "skill": "stretch", "count": 1, "intensity": "normal", "speed": "normal",
}}


class PartialJointExecutionTests(unittest.TestCase):
    def setUp(self):
        self.b = fixture.CompanionBaselineEngineTest()
        self.b.setUp()
        self.addCleanup(self.b.doCleanups)
        self.engine = self.b.engine
        self.b.enable()
        for _ in range(12):
            self.b.tick(distance="SAFE", attention="verified")
        self.packets = []
        self.original_send = self.engine._robot.send_agent_targets

        def send(targets, active, fixed, *, before_write, **kwargs):
            def record_if_permitted(observed):
                permitted = before_write(observed)
                if permitted:
                    self.packets.append({"active": tuple(active), "fixed": dict(fixed)})
                return permitted
            return self.original_send(targets, active, fixed,
                                      before_write=record_if_permitted, **kwargs)

        self.recording_send = send
        self.engine._robot.send_agent_targets = send

    def local_hold(self, *, source="social", joint=E, state="stalled"):
        fault = {"state": state, "stalled_joints": [joint], "held_joints": [joint]}
        if source == "body":
            self.engine._body_feedback = copy.deepcopy(fault)
        else:
            self.engine._companion_social_fault = copy.deepcopy(fault)
        return fault

    def start(self, *, autonomous=False, actions=None):
        return self.engine._start_agent_plan(
            copy.deepcopy(actions if actions is not None else [SOCIAL]),
            client_id=self.b.f.client_id, submitted_epoch=self.engine._epoch,
            companion_skill_track=self.b.f.target_id if autonomous else None,
        )

    def run_to_completion(self, limit=300):
        for _ in range(limit):
            self.b.tick(distance="SAFE", attention="verified")
            if self.engine._agent_plan is None:
                break
        self.assertIsNone(self.engine._agent_plan)
        self.assertEqual(self.engine._agent_motion_state, "COMPLETE",
                         self.engine._agent_motion_message)

    def assert_pair_never_written(self, hold_start=0):
        for packet in self.packets:
            self.assertFalse(PAIR & set(packet["active"]), packet)
            self.assertFalse(PAIR & set(packet["fixed"]), packet)
        for held in self.b.f.hold_joints[hold_start:]:
            self.assertFalse(PAIR & set(held), held)

    def test_local_elbow_hold_allows_healthy_autonomous_skill_and_verified_return(self):
        fault = self.local_hold()
        hold_start = len(self.b.f.hold_joints)
        entry = dict(self.b.f.positions)
        result = self.start(autonomous=True)
        self.assertTrue(result["ok"])
        self.assertTrue(all(not PAIR & set(frame.active_joints)
                            for frame in self.engine._agent_plan.keyframes))
        self.assertTrue(any(R in frame.active_joints for frame in self.engine._agent_plan.keyframes))
        self.run_to_completion()
        self.assertTrue(self.engine._agent_return_verified)
        self.assertTrue(self.packets, "healthy motors must actually receive motion goals")
        self.assert_pair_never_written(hold_start)
        for joint in PAIR:
            self.assertEqual(self.b.f.positions[joint], entry[joint])
        self.assertEqual(self.engine._companion_social_fault, fault,
                         "a successful healthy-axis response must not clear the elbow latch")

    def test_simple_gripper_command_filters_initial_fixed_and_final_hold_goals(self):
        self.local_hold(source="body")
        hold_start = len(self.b.f.hold_joints)
        self.start(actions=[{"name": "open_gripper", "arguments": {}}])
        self.run_to_completion()
        self.assertTrue(any(G in packet["active"] for packet in self.packets))
        self.assert_pair_never_written(hold_start)

    def test_cancelled_degraded_plan_holds_only_healthy_joints(self):
        self.local_hold()
        hold_start = len(self.b.f.hold_joints)
        self.start(autonomous=True)
        self.b.tick(distance="SAFE", attention="verified")
        self.engine._cancel_agent_plan("offline operator cancellation")
        self.engine._hold_agent_if_pending()
        self.assertIsNone(self.engine._agent_plan)
        self.assertEqual(self.engine._agent_motion_state, "CANCELLED")
        self.assert_pair_never_written(hold_start)

    def test_audio_pause_and_resume_do_not_reintroduce_held_pair(self):
        self.local_hold()
        hold_start = len(self.b.f.hold_joints)
        result = self.engine._start_agent_plan(
            [copy.deepcopy(SOCIAL)], client_id=self.b.f.client_id,
            submitted_epoch=self.engine._epoch, speech_duration_s=10., media_duration_s=10.,
        )
        motion_id = result["agent_motion"]["motion_id"]
        self.assertTrue(self.engine.update_agent_playback(
            client_id=self.b.f.client_id, motion_id=motion_id, position_s=0., duration_s=10.,
            state="paused", sequence=1))
        self.b.tick(distance="SAFE", attention="verified")
        self.assertEqual(self.engine._agent_motion_state, "PAUSED")
        self.assert_pair_never_written(hold_start)
        self.assertTrue(self.engine.update_agent_playback(
            client_id=self.b.f.client_id, motion_id=motion_id, position_s=0., duration_s=10.,
            state="playing", sequence=2))
        for _ in range(10):
            self.b.tick(distance="SAFE", attention="verified")
        self.assert_pair_never_written(hold_start)

    def test_new_fault_before_next_tick_cancels_existing_plan_without_bad_goals(self):
        self.start(autonomous=True)
        self.b.tick(distance="SAFE", attention="verified")
        self.local_hold()
        self.packets.clear()
        hold_start = len(self.b.f.hold_joints)
        self.b.tick(distance="SAFE", attention="verified")
        self.engine._hold_agent_if_pending()
        self.assertIsNone(self.engine._agent_plan)
        self.assertEqual(self.engine._agent_motion_state, "CANCELLED")
        self.assert_pair_never_written(hold_start)
        self.assertIsNotNone(self.engine._companion_client,
                             "a local motor hold must not turn off companion mode")

    def test_new_fault_on_fixed_gripper_does_not_cancel_healthy_wrist_skill(self):
        self.local_hold(source="body")
        self.start(autonomous=True)
        self.local_hold(source="social", joint=G)
        hold_start = len(self.b.f.hold_joints)
        self.run_to_completion()
        self.assertTrue(any(R in packet["active"] for packet in self.packets))
        self.assert_pair_never_written(hold_start)
        for packet in self.packets:
            self.assertNotIn(G, packet["active"])
            self.assertNotIn(G, packet["fixed"])
        for held in self.b.f.hold_joints[hold_start:]:
            self.assertNotIn(G, held)

    def test_fault_arriving_during_adapter_read_rejects_precomputed_packet(self):
        self.start(autonomous=True)
        hold_start = len(self.b.f.hold_joints)

        def new_fault_before_write(*args, **kwargs):
            self.local_hold()
            return self.recording_send(*args, **kwargs)

        self.engine._robot.send_agent_targets = new_fault_before_write
        self.b.tick(distance="SAFE", attention="verified")
        self.assertFalse(self.packets, "write-time fault must reject the old active/fixed packet")
        # Pending cancellation is processed on the same existing serial-owner path.
        for _ in range(3):
            self.b.tick(distance="SAFE", attention="verified")
            if self.engine._agent_plan is None:
                break
        self.engine._hold_agent_if_pending()
        self.assertIsNone(self.engine._agent_plan)
        self.assert_pair_never_written(hold_start)

    def test_unscoped_or_malformed_fault_rejects_new_motion_before_any_hold(self):
        for fault in ({"state": "stalled"},
                      {"state": "held", "held_joints": []},
                      {"state": "fault", "stalled_joints": ["unknown_motor.pos"]}):
            with self.subTest(fault=fault):
                self.engine._companion_social_fault = copy.deepcopy(fault)
                holds = len(self.b.f.hold_joints)
                with self.assertRaises(ControlError):
                    self.start(autonomous=True)
                self.assertEqual(len(self.b.f.hold_joints), holds)
                self.assertFalse(self.packets)
                self.assertIsNone(self.engine._agent_plan)

    def test_all_axes_blocked_during_cancel_never_falls_back_to_unscoped_hold(self):
        self.start()
        self.engine._companion_social_fault = {"state": "fault"}
        holds = len(self.b.f.hold_joints)
        self.engine._cancel_agent_plan("unscoped feedback fault")
        self.engine._hold_agent_if_pending()
        self.assertEqual(len(self.b.f.hold_joints), holds,
                         "an empty permitted set must read encoders, never call hold(all)")
        self.assertFalse(self.packets)

    def test_body_held_state_keeps_reliable_gripper_tracking_without_retrying_pair(self):
        self.local_hold(source="body", state="held")
        hold_start = len(self.b.f.hold_joints)
        for _ in range(20):
            self.b.tick(distance="SAFE", attention="verified", hands=True)
        self.assertTrue(any(G in packet["active"] for packet in self.packets))
        self.assert_pair_never_written(hold_start)

    def assert_baseline_skips_paused_channel(self, paused, healthy):
        self.local_hold(joint=paused)
        hold_start = len(self.b.f.hold_joints)
        start = len(self.b.samples)
        # Include hand loss, whose current-position hold is also a write.
        for index in range(35):
            self.b.tick(distance="SAFE", attention="verified", hands=not 15 <= index < 20)
        self.assertTrue(self.packets)
        for packet in self.packets:
            self.assertNotIn(paused, packet["active"])
            self.assertNotIn(paused, packet["fixed"])
        for held in self.b.f.hold_joints[hold_start:]:
            self.assertNotIn(paused, held)
        self.assertGreater(self.b.excursion(self.b.samples[start:], healthy), .1,
                           "an unrelated reliable hand channel should still move")

    def test_baseline_paused_yaw_keeps_reliable_gripper_motion(self):
        self.assert_baseline_skips_paused_channel(Y, G)

    def test_baseline_paused_roll_keeps_reliable_gripper_motion(self):
        self.assert_baseline_skips_paused_channel(R, G)

    def test_baseline_paused_gripper_keeps_reliable_roll_motion(self):
        self.assert_baseline_skips_paused_channel(G, R)

    def test_later_social_fault_keeps_earlier_axes_blocked_in_baseline(self):
        self.engine._latch_social_fault_locked({"state": "stalled", "stalled_joints": [E]})
        self.engine._latch_social_fault_locked({"state": "stalled", "stalled_joints": [R]})
        self.engine._latch_social_fault_locked({"state": "stalled", "stalled_joints": [Y]})
        blocked = PAIR | {R, Y}
        self.assertTrue(blocked <= self.engine._agent_fault_excluded_joints_locked())
        hold_start = len(self.b.f.hold_joints)
        for _ in range(25):
            self.b.tick(distance="SAFE", attention="verified", hands=True)
        self.assertTrue(any(G in packet["active"] for packet in self.packets))
        for packet in self.packets:
            self.assertFalse(blocked & (set(packet["active"]) | set(packet["fixed"])))
        for held in self.b.f.hold_joints[hold_start:]:
            self.assertFalse(blocked & set(held))

    def test_voice_without_companion_rechecks_paused_fixed_axis_at_adapter_write(self):
        self.engine.set_companion(client_id=self.b.f.client_id, enabled=False,
                                  allow_unoccupied_idle=False, expected_epoch=self.engine._epoch)
        self.engine._hold_agent_if_pending()
        self.local_hold()
        self.packets.clear()
        self.start(actions=[{"name": "open_gripper", "arguments": {}}])
        self.assertIsNone(self.engine._companion_client)
        hold_start = len(self.b.f.hold_joints)

        def fixed_roll_fault_before_write(targets, active, fixed, *, before_write, **kwargs):
            self.engine._latch_social_fault_locked({"state": "stalled", "stalled_joints": [R]})
            # Unlike the companion fixture, ordinary voice may use this adapter
            # without requiring camera/raw-calibration validation.
            observed = dict(self.b.f.positions)
            if before_write(observed):
                self.packets.append({"active": tuple(active), "fixed": dict(fixed)})
                self.b.f.positions.update({j: float(targets[j]) for j in active})
            return dict(self.b.f.positions), observed

        self.engine._robot.send_agent_targets = fixed_roll_fault_before_write
        for _ in range(5):
            self.b.tick(distance="SAFE", attention="verified")
            if self.engine._agent_plan is None:
                break
        self.engine._hold_agent_if_pending()
        self.assertIsNone(self.engine._agent_plan)
        self.assertEqual(self.engine._agent_motion_state, "CANCELLED")
        self.assertFalse(self.packets, "standalone voice must not bypass the final fault mask")
        self.assert_pair_never_written(hold_start)
        for held in self.b.f.hold_joints[hold_start:]:
            self.assertNotIn(R, held)

    def test_fallback_adapter_cannot_send_full_pose_when_any_axis_is_paused(self):
        self.local_hold()
        self.start()
        fallback_calls = []
        del self.engine._robot.send_agent_targets
        self.engine._robot.send_observed = lambda pose: fallback_calls.append(dict(pose))
        self.engine._robot.send = lambda pose: fallback_calls.append(dict(pose))
        for _ in range(5):
            self.b.tick(distance="SAFE", attention="verified")
            if self.engine._agent_plan is None:
                break
        self.assertIsNone(self.engine._agent_plan)
        self.assertEqual(self.engine._agent_motion_state, "CANCELLED")
        self.assertEqual(fallback_calls, [], "full-pose fallback cannot enforce a partial mask")


if __name__ == "__main__":
    unittest.main()
