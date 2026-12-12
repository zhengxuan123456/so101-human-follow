"""Exercise the real scheduler and executor together, without serial hardware."""
import unittest

import numpy as np

import test_gaze_integration as fixture
from so101_human_follow.agent_actions import VisualProximity
from so101_human_follow.gaze_controller import GazeCalibration, ImageGazeController


YAW, PITCH = fixture.YAW, fixture.PITCH
SHOULDER, ELBOW = "shoulder_lift.pos", "elbow_flex.pos"
ROLL, GRIPPER = "wrist_roll.pos", "gripper.pos"


class ContinuousCompanionFlowTest(unittest.TestCase):
    def setUp(self):
        self.f = fixture.GazeIntegrationTest()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.engine = self.f.engine
        # A stationary person in a centered, verified view. The fixture models
        # the camera pitch produced by all three parallel arm joints.
        self.f.anchor[:] = (0.5, 0.5)
        self.f.frame()
        calibration = GazeCalibration(self.f.matrix[:, :1], self.f.positions,
                                      self.engine._gaze_metadata_locked(), mode="horizontal")
        self.engine._gaze_calibration = calibration
        self.engine._gaze_controller = ImageGazeController(calibration)
        self.engine._gaze_state = "ready"
        self.engine._save_gaze_calibration(calibration)
        self.origin = dict(self.f.positions)
        self.last_control = 0.0
        self.samples = []
        self.automatic_epochs = set()
        self.body_phases = []
        self.engine.set_companion(client_id=self.f.client_id, enabled=True, autonomous=True,
                                  allow_unoccupied_idle=False, expected_epoch=self.engine._epoch)

    def tick(self, *, proximity="SAFE"):
        self.f.clock += 0.05
        self.engine.heartbeat(self.f.client_id)
        self.f.frame()
        self.engine._visual_proximity = VisualProximity(proximity, "synthetic scene")
        self.engine._hold_agent_if_pending()
        self.engine._poll_companion(self.f.clock)
        if self.engine._agent_companion_skill_track is not None:
            self.automatic_epochs.add(self.engine._agent_plan_epoch)
        self.last_control = self.engine._send_agent_if_due(self.f.clock, self.last_control)
        self.samples.append((self.f.clock, dict(self.f.positions)))
        if self.engine._companion_motion is not None:
            self.body_phases.append(self.engine._companion_motion._expression_phase)

    def test_stationary_person_gets_repeated_visible_body_motion_with_bounded_goals(self):
        for _ in range(900):
            self.tick()
        self.assertFalse(self.automatic_epochs, "baseline must not occupy the conversational Agent executor")
        self.assertGreaterEqual(sum(b < a for a, b in zip(self.body_phases, self.body_phases[1:])), 2,
                                "a stationary person must get repeated continuous body cycles")
        values = np.array([[positions[joint] for joint in (SHOULDER, ELBOW, PITCH, ROLL)]
                           for _, positions in self.samples])
        self.assertGreater(np.ptp(values[:, 0]), 4.0, "shoulder motion must be visible beyond the tiny idle preset")
        self.assertGreater(np.ptp(values[:, 1]), 4.0, "elbow must participate in the body performance")
        anchor_time, anchor_pose = self.samples[0]
        gaps = []
        for time_s, pose in self.samples[1:]:
            if max(abs(pose[joint] - anchor_pose[joint]) for joint in (SHOULDER, ELBOW, PITCH, ROLL)) >= 0.1:
                gaps.append(time_s - anchor_time)
                anchor_time, anchor_pose = time_s, pose
        gaps.append(self.samples[-1][0] - anchor_time)
        self.assertLess(max(gaps), 2.0, "a stable scene must not leave long dead gaps between body motions")
        for joint in (PITCH, ROLL):
            self.assertLessEqual(max(abs(p[joint] - self.origin[joint]) for _, p in self.samples), 6.000001)
        for (_, previous), (_, current) in zip(self.samples, self.samples[1:]):
            for joint in current:
                cap = self.engine.config.robot.max_relative_target[joint.removesuffix(".pos")]
                self.assertLessEqual(abs(current[joint] - previous[joint]), cap + 1e-6)
        self.assertNotIn(self.engine._companion_state, {"range_blocked", "fault", "gaze_required"})
        self.assertIsNotNone(self.engine._companion_client)

    def test_stop_during_a_body_performance_cannot_restart_on_later_ticks(self):
        for _ in range(100):
            self.tick()
            if self.engine._companion_motion is not None and abs(self.f.positions[SHOULDER] - self.origin[SHOULDER]) > 1.0:
                break
        self.assertGreater(abs(self.f.positions[SHOULDER] - self.origin[SHOULDER]), 1.0)
        self.engine.disarm("operator pressed STOP")
        self.engine._hold_agent_if_pending()
        writes, positions = len(self.f.writes), dict(self.f.positions)
        for _ in range(120):
            self.tick()
        self.assertEqual(len(self.f.writes), writes)
        self.assertEqual(self.f.positions, positions)
        self.assertIsNone(self.engine._agent_plan)
        self.assertFalse(self.engine._companion_autonomous)

    def test_pending_user_message_preempts_autonomy_without_issuing_more_body_goals(self):
        for _ in range(100):
            self.tick()
            if self.engine._companion_motion is not None and abs(self.f.positions[SHOULDER] - self.origin[SHOULDER]) > 1.0:
                break
        self.assertGreater(abs(self.f.positions[SHOULDER] - self.origin[SHOULDER]), 1.0)
        self.engine._user_interaction_pending = lambda: True
        writes = len(self.f.writes)
        for _ in range(100):
            self.tick()
        self.assertEqual(len(self.f.writes), writes)
        self.assertIsNone(self.engine._agent_plan)
        self.assertIsNotNone(self.engine._companion_client)


if __name__ == "__main__":
    unittest.main()
