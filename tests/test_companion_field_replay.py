"""Replay the measured field entry pose, with no camera or serial hardware."""
import unittest

import numpy as np

import test_gaze_integration as fixture
from so101_human_follow.agent_actions import VisualProximity
from so101_human_follow.gaze_controller import GazeCalibration, ImageGazeController


SHOULDER, ELBOW = "shoulder_lift.pos", "elbow_flex.pos"
PITCH, ROLL = fixture.PITCH, "wrist_roll.pos"


class CompanionFieldReplayTest(unittest.TestCase):
    def setUp(self):
        self.f = fixture.GazeIntegrationTest()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.engine = self.f.engine
        self.f.positions.update({
            fixture.YAW: -62.047729, SHOULDER: -51.209341, ELBOW: 5.096978,
            PITCH: -98.128456, ROLL: 32.897903, "gripper.pos": 79.668874,
        })
        reference = {**self.f.positions, SHOULDER: -37.030859,
                     ELBOW: -0.766802, ROLL: 32.829200}
        self.reference = reference
        # Center the synthetic camera at this actual entry pose. Subsequent
        # images still react to generated shoulder/elbow/wrist movement.
        pitch = (self.f.positions[PITCH] + 1.05 * self.f.positions[SHOULDER]
                 + 1.02 * self.f.positions[ELBOW])
        self.f.anchor = np.array([0.5, 0.5]) - self.f.matrix @ [self.f.positions[fixture.YAW], pitch]
        self.f.frame()
        calibration = GazeCalibration(self.f.matrix[:, :1], reference,
                                      self.engine._gaze_metadata_locked(), mode="horizontal")
        self.reference = dict(calibration.reference_positions)
        self.engine._gaze_calibration = calibration
        self.engine._gaze_controller = ImageGazeController(calibration)
        self.engine._gaze_state = "ready"
        self.engine._save_gaze_calibration(calibration)
        self.engine._range_current = dict(self.f.positions)
        self.last_control = 0.0
        self.epochs = set()
        self.samples = []
        self.body_entries = []
        self.engine.set_companion(client_id=self.f.client_id, enabled=True, autonomous=True,
                                  allow_unoccupied_idle=False, expected_epoch=self.engine._epoch)

    def tick(self, proximity="SAFE"):
        self.f.clock += 0.05
        self.engine.heartbeat(self.f.client_id)
        self.f.frame()
        self.engine._visual_proximity = VisualProximity(proximity, "field boundary replay")
        self.engine._hold_agent_if_pending()
        self.engine._poll_companion(self.f.clock)
        if self.engine._agent_companion_skill_track is not None:
            self.epochs.add(self.engine._agent_plan_epoch)
        self.last_control = self.engine._send_agent_if_due(self.f.clock, self.last_control)
        self.samples.append(dict(self.f.positions))
        entry = getattr(self.engine, "_companion_body_reference", None)
        if entry is not None:
            self.body_entries.append(dict(entry))

    def test_reconnected_field_pose_gets_visible_body_motion_inside_original_gaze_domain(self):
        for _ in range(220):
            self.tick()
        self.assertFalse(self.epochs, "continuous body movement must leave the Agent free")
        self.assertTrue(self.body_entries)
        entry = self.body_entries[0]
        self.assertTrue(all(item == entry for item in self.body_entries), "the session origin must never drift")
        self.assertEqual(dict(self.engine._gaze_calibration.reference_positions), self.reference)
        shoulder = [pose[SHOULDER] for pose in self.samples]
        elbow = [pose[ELBOW] for pose in self.samples]
        self.assertGreater(max(shoulder) - min(shoulder), 4.0)
        self.assertGreater(max(elbow) - min(elbow), 4.0)
        for pose in self.samples:
            # Body amplitude is local to this explicit session. Camera model
            # validity remains bounded around its original saved reference.
            for joint, cap in ((SHOULDER, 25), (ELBOW, 30), (PITCH, 6), (ROLL, 6)):
                self.assertLessEqual(abs(pose[joint] - self.reference[joint]), cap + 1e-8)
            net_pitch = (pose[PITCH] - entry[PITCH]
                         + 1.05 * (pose[SHOULDER] - entry[SHOULDER])
                         + 1.02 * (pose[ELBOW] - entry[ELBOW]))
            self.assertLessEqual(abs(net_pitch), 6.0 + 1e-8)
        self.assertIsNotNone(self.engine._companion_client)

    def test_safe_slow_flicker_keeps_reduced_body_cycle_without_launching_agent(self):
        for index in range(120):
            self.tick("SAFE" if index % 5 == 0 else "SLOW")
        self.assertFalse(self.epochs, "the baseline must not launch an exclusive Agent performance")
        self.assertGreater(max(p[SHOULDER] for p in self.samples)
                           - min(p[SHOULDER] for p in self.samples), 0.8)
        for _ in range(120):
            self.tick("SAFE")
        self.assertFalse(self.epochs)
        self.assertGreater(max(p[SHOULDER] for p in self.samples)
                           - min(p[SHOULDER] for p in self.samples), 4.0)


if __name__ == "__main__":
    unittest.main()
