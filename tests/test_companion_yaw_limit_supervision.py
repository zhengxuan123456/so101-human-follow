"""Distinguish a saturated yaw goal from an encoder-confirmed yaw boundary."""

import unittest
from unittest.mock import patch

import numpy as np

import test_companion_baseline_engine as baseline
from so101_human_follow.gaze_controller import GazeCalibration, ImageGazeController


YAW = baseline.YAW
SHOULDER, ELBOW = baseline.SHOULDER, baseline.ELBOW


class CompanionYawLimitSupervisionTest(unittest.TestCase):
    def setUp(self):
        self.replay = baseline.CompanionBaselineEngineTest()
        self.replay.setUp()
        self.addCleanup(self.replay.doCleanups)
        replay = self.replay
        self.engine = replay.engine

        # This valid sensitivity requires more yaw travel than the original
        # fixed session envelope. A stationary person remains off-centre even
        # when the camera reaches that envelope; no person motion is injected.
        replay.f.matrix[0, 0] = -0.005
        positions = replay.f.positions
        pitch = (positions[baseline.PITCH] + 1.05 * positions[SHOULDER]
                 + 1.02 * positions[ELBOW])
        replay.anchor = np.array([0.67, 0.50]) - replay.f.matrix @ [positions[YAW], pitch]
        calibration = GazeCalibration(
            replay.f.matrix[:, :1], replay.reference,
            self.engine._gaze_metadata_locked(), mode="horizontal",
        )
        self.engine._gaze_calibration = calibration
        self.engine._gaze_controller = ImageGazeController(calibration)
        replay.frame(distance="SAFE", attention="verified")
        replay.enable()

    def frozen_near_upper_bound(self, distance):
        """Run the real writer gate while one simulated yaw motor stops early."""
        replay = self.replay
        send = self.engine._robot.send_agent_targets
        frozen = {"at": None, "actual": None, "bound": None}

        def freeze_yaw(targets, active, fixed, **kwargs):
            count = len(replay.f.writes)
            sent, observed = send(targets, active, fixed, **kwargs)
            if len(replay.f.writes) == count or YAW not in active:
                return sent, observed
            high = self.engine._companion_motion.gaze_bounds[YAW][1]
            if frozen["at"] is None and targets[YAW] >= high - distance:
                frozen.update(at=replay.f.clock, actual=high - distance, bound=high)
            if frozen["at"] is not None:
                # Actual feedback stays fixed despite further powered goals.
                # The other simulated motors still acknowledge their targets.
                replay.f.positions[YAW] = frozen["actual"]
            return sent, observed

        return patch.object(self.engine._robot, "send_agent_targets", side_effect=freeze_yaw), frozen

    def test_saturated_goal_half_unit_short_of_boundary_still_detects_stall(self):
        context, frozen = self.frozen_near_upper_bound(0.5)
        with context:
            for _ in range(180):
                self.replay.tick(distance="SAFE", attention="verified")
                if self.engine._companion_client is None:
                    break
        self.assertIsNotNone(frozen["at"], "the replay must first reach the near-boundary freeze")
        self.assertAlmostEqual(frozen["bound"] - frozen["actual"], 0.5)
        self.assertIsNone(self.engine._companion_client, "a saturated goal cannot suppress encoder stall supervision")
        self.assertEqual(self.engine._gaze_fault_code, "stalled")
        self.assertLess(self.replay.f.clock - frozen["at"], 6.0)
        count = len(self.replay.f.writes)
        for _ in range(30):
            self.replay.tick(distance="SAFE", attention="verified")
        self.assertEqual(len(self.replay.f.writes), count, "a fault must not restart on later valid frames")

    def test_encoder_within_one_raw_tick_of_boundary_holds_yaw_and_keeps_body_cycle(self):
        # The fake observation maps 2000 raw counts over 200 normalized units:
        # one encoder tick is 0.1, so a residual of 0.05 is already at the limit.
        context, frozen = self.frozen_near_upper_bound(0.05)
        boundary_samples = []
        with context:
            for _ in range(200):
                self.replay.tick(distance="SAFE", attention="verified")
                if frozen["at"] is not None:
                    boundary_samples.append(dict(self.replay.f.positions))
        self.assertIsNotNone(frozen["at"])
        self.assertGreater(len(boundary_samples), 100)
        self.assertIsNotNone(self.engine._companion_client)
        self.assertIsNone(self.engine._gaze_fault_code)
        self.assertTrue(all(pose[YAW] == frozen["actual"] for pose in boundary_samples))
        for joint in (SHOULDER, ELBOW):
            self.assertGreater(self.replay.excursion(boundary_samples, joint), 4.0,
                               "an encoder-confirmed yaw limit cannot stop independent body expression")
        self.replay.assert_envelope()


if __name__ == "__main__":
    unittest.main()
