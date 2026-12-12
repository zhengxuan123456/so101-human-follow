import json
import math
import unittest

import numpy as np

from so101_human_follow.gaze_controller import (
    GAZE_CALIBRATION_COMMAND_LEAD, GAZE_CALIBRATION_FEEDBACK_LIMIT, GAZE_HORIZONTAL_COMMAND_LEAD,
    GazeCalibration, GazeCalibrator, ImageGazeController, PITCH, YAW, horizontal_command_lead,
)


def positions(yaw=0.0):
    return {YAW: yaw, PITCH: -98.0, "shoulder_lift.pos": 0.0,
            "elbow_flex.pos": 0.0, "wrist_roll.pos": 0.0, "gripper.pos": 50.0}


class YawRegisterPlant:
    """Quantized measured travel with a truthful single-axis hardware goal."""

    def __init__(self, column=(-0.02, 0.003), dead_zone=8, locked=False, normalized_origin=0.0,
                 resolution=200 / 2598):
        self.column = np.asarray(column)
        self.resolution = resolution
        self.goal = self.actual = self.origin = 1000
        self.normalized_origin = normalized_origin
        self.dead_zone, self.locked = dead_zone, locked
        self.moving = False
        self.writes = []

    def measured(self):
        return positions(self.normalized_origin + (self.actual - self.origin) * self.resolution)

    def center(self):
        return np.array([0.55, 0.45]) + self.column * (self.measured()[YAW] - self.normalized_origin)

    def advance(self):
        if not self.locked and abs(self.goal - self.actual) > self.dead_zone:
            self.actual += 1 if self.goal > self.actual else -1
        self.moving = not self.locked and abs(self.goal - self.actual) > self.dead_zone

    def send(self, targets):
        self.writes.append(dict(targets))
        if targets:
            if set(targets) != {YAW}:
                raise AssertionError("Horizontal calibration may only write yaw.")
            self.goal = int(self.origin + (targets[YAW] - self.normalized_origin) / self.resolution)

    def feedback(self, now):
        return {YAW: {"goal_position": self.normalized_origin + (self.goal - self.origin) * self.resolution,
                      "goal_raw": self.goal, "present_raw": self.actual,
                      "torque_enabled": True, "moving": self.moving,
                      "position_resolution": self.resolution, "read_at": now}}


class HorizontalGazeTest(unittest.TestCase):
    def run_calibration(self, plant=None, *, feedback=True, noise=0.0, center_adjust=None,
                        proof_adjust=None, mode="horizontal", bounds=None, max_command_lead=None):
        plant = plant or YawRegisterPlant()
        calibrator = GazeCalibrator(bounds or {YAW: (-100, 100)}, mode=mode, max_step=0.1,
                                    max_command_lead=max_command_lead)
        result = calibrator.begin(plant.measured(), plant.center(), 0, 0, "face")
        stages, previous = {result.state}, plant.measured()[YAW]
        for tick in range(1, 403):
            now = tick * 0.05
            plant.advance()
            point = plant.center()
            if noise:
                point = point + [noise if tick % 2 else -noise, 0]
            if center_adjust:
                point = center_adjust(point, calibrator, tick)
            proof = plant.feedback(now) if feedback else None
            if proof_adjust:
                proof = proof_adjust(proof, calibrator, now)
            result = calibrator.update(plant.measured(), point, now, now, "face", motor_feedback=proof)
            stages.add(result.state)
            for joint, command in result.targets.items():
                self.assertEqual(joint, YAW)
                self.assertLessEqual(abs(command - previous), 0.1 + 1e-9)
                self.assertLessEqual(abs(command - plant.measured()[YAW]), GAZE_HORIZONTAL_COMMAND_LEAD + 1e-9)
                self.assertLessEqual(abs(command - plant.normalized_origin), 2.0 + 1e-9)
                previous = command
            plant.send(result.targets)
            self.assertLessEqual(abs(plant.goal - plant.actual) * plant.resolution,
                                 GAZE_CALIBRATION_FEEDBACK_LIMIT + 1e-9,
                                 "the quantized hardware goal must stay inside the unchanged hard window")
            if result.state in {"complete", "aborted"}:
                break
        return result, calibrator, plant, stages

    def test_horizontal_lead_reserves_one_encoder_tick_and_preserves_legacy_fallback(self):
        self.assertEqual(GAZE_CALIBRATION_COMMAND_LEAD, 1.0)
        self.assertEqual(GAZE_CALIBRATION_FEEDBACK_LIMIT, 1.25)
        self.assertEqual(GAZE_HORIZONTAL_COMMAND_LEAD, 1.2)
        self.assertAlmostEqual(horizontal_command_lead(200 / 2598), 1.25 - 200 / 2598)
        self.assertAlmostEqual(horizontal_command_lead(0.2), 1.05)
        self.assertEqual(horizontal_command_lead(1.25), 0.0)
        for invalid in (None, True, False, 0.0, -0.1, math.inf, math.nan, "0.077"):
            with self.subTest(invalid=invalid):
                self.assertEqual(horizontal_command_lead(invalid), 1.0)
        self.assertEqual(GazeCalibrator({YAW: (-100, 100)}, mode="horizontal").max_command_lead, 1.2)
        full = GazeCalibrator({YAW: (-100, 100), PITCH: (-100, 100)})
        self.assertEqual(full.max_command_lead, 1.0)
        full.begin(positions(), [0.5, 0.5], 0, 0, "face")
        self.assertEqual(full._return[YAW], 0.0)
        self.assertEqual(full._return[PITCH], -98.0)

    def test_fourteen_and_fifteen_tick_startup_measures_both_directions_inside_hard_window(self):
        cases = ((13, 0.0, (-100, 100)), (13, -20.0, (-100, -10)),
                 (14, 0.0, (-100, 100)), (14, -20.0, (-100, -10)))
        for dead_zone, start, bounds in cases:
            with self.subTest(dead_zone=dead_zone, start=start, bounds=bounds):
                result, c, plant, _ = self.run_calibration(
                    YawRegisterPlant(dead_zone=dead_zone, normalized_origin=start), bounds={YAW: bounds})
                self.assertEqual(result.state, "complete", result.reason)
                probe = next(item for item in c.sampling_summaries if item["stage"] == "probe_yaw")
                returned = next(item for item in c.sampling_summaries if item["stage"] == "return_yaw")
                self.assertGreaterEqual(abs(probe["measured_displacement"]), 0.5)
                self.assertGreaterEqual(returned["measured_reverse_travel"], returned["minimum_reverse_travel"])
                self.assertLessEqual(returned["return_baseline_offset"], returned["minimum_reverse_travel"])
                self.assertGreater(max(abs(write[YAW] - start) for write in plant.writes if write), 1.0)
                np.testing.assert_allclose(result.calibration.jacobian[:, 0], plant.column, atol=1e-12)
                self.assertAlmostEqual(result.calibration.reference_positions[YAW], plant.measured()[YAW])

    def test_horizontal_window_does_not_expand_without_complete_fresh_hardware_proof(self):
        for case in ("missing", "stale", "missing_resolution", "wrong_goal", "bad_raw"):
            def alter(proof, _calibrator, now):
                if case == "stale": proof[YAW]["read_at"] = now - 0.3
                elif case == "missing_resolution": proof[YAW].pop("position_resolution")
                elif case == "wrong_goal": proof[YAW]["goal_position"] += 0.3
                elif case == "bad_raw": proof[YAW]["goal_raw"] += 50
                return proof
            with self.subTest(case=case):
                result, _, plant, _ = self.run_calibration(
                    YawRegisterPlant(dead_zone=13), feedback=case != "missing", proof_adjust=alter)
                self.assertEqual(result.state, "aborted")
                self.assertEqual(plant.actual, plant.origin)
                self.assertTrue(all(abs(write[YAW]) <= 1.0 + 1e-9 for write in plant.writes if write))

    def test_coarser_negative_raw_rounding_uses_a_smaller_budget_inside_the_hard_window(self):
        plant = YawRegisterPlant(dead_zone=3, normalized_origin=-20.0, resolution=0.23)
        result, _, _, _ = self.run_calibration(plant, bounds={YAW: (-100, -10)})
        self.assertEqual(result.state, "complete", result.reason)
        self.assertAlmostEqual(horizontal_command_lead(plant.resolution), 1.02)

    def test_explicit_lower_horizontal_cap_and_a_locked_motor_still_cannot_complete(self):
        for plant, cap in ((YawRegisterPlant(dead_zone=13), 1.0),
                           (YawRegisterPlant(dead_zone=8), 0.4),
                           (YawRegisterPlant(locked=True), None)):
            with self.subTest(cap=cap, locked=plant.locked):
                result, _, plant, _ = self.run_calibration(plant, max_command_lead=cap)
                self.assertEqual(result.state, "aborted")
                self.assertIsNone(result.calibration)
                self.assertEqual(plant.actual, plant.origin)
                if cap is not None:
                    self.assertTrue(all(abs(write[YAW]) <= cap + 1e-9 for write in plant.writes if write))

    def test_horizontal_probe_rejects_an_origin_without_bidirectional_margin(self):
        for yaw in (-99.6, 99.6):
            c = GazeCalibrator({YAW: (-100, 100)}, mode="horizontal")
            result = c.begin(positions(yaw), [0.5, 0.5], 0, 0, "face")
            self.assertEqual(result.state, "aborted")
            self.assertEqual(result.targets, {})
            self.assertIn("bidirectional", result.reason)

    def test_locked_reverse_motor_cannot_complete_by_only_changing_the_hardware_goal(self):
        plant = YawRegisterPlant(dead_zone=13)
        def lock_return(point, calibrator, _tick):
            if calibrator.state == "return_yaw":
                plant.locked = True
                plant.moving = False
            return point
        result, c, _, _ = self.run_calibration(plant, center_adjust=lock_return)
        self.assertEqual(result.state, "aborted")
        self.assertIsNone(result.calibration)
        self.assertTrue("reverse travel" in result.reason or "timed out" in result.reason, result.reason)

    def test_stationary_final_platform_cannot_pass_only_because_the_linear_residual_is_zero(self):
        plant = YawRegisterPlant(dead_zone=13)
        def acknowledge_stationary_platform(point, calibrator, _tick):
            if calibrator.state == "return_yaw":
                plant.locked, plant.moving = True, False
                # Challenge the independent return validator with an
                # acknowledged final goal at the unreversed probe platform.
                calibrator._return[YAW] = plant.measured()[YAW]
            return point
        result, c, _, _ = self.run_calibration(plant, center_adjust=acknowledge_stationary_platform)
        self.assertEqual(result.state, "aborted")
        self.assertIsNone(result.calibration)
        self.assertIn("reverse travel", result.reason)
        summary = c.sampling_summaries[-1]
        self.assertAlmostEqual(summary["residual"], 0.0)
        self.assertEqual(summary["measured_reverse_travel"], 0.0)
        self.assertEqual(summary["result"], "insufficient_reverse_travel")

    def test_real_sixty_eight_percent_yaw_travel_and_return_complete_without_wrist(self):
        result, calibrator, plant, stages = self.run_calibration()
        self.assertEqual(result.state, "complete", result.reason)
        self.assertEqual(stages, {"baseline", "probe_yaw", "return_yaw", "complete"})
        self.assertEqual(result.progress, 1.0)
        self.assertEqual(result.calibration.mode, "horizontal")
        self.assertEqual(result.calibration.jacobian.shape, (2, 1))
        np.testing.assert_allclose(result.calibration.jacobian[:, 0], plant.column, atol=1e-12)
        probe = next(s for s in calibrator.sampling_summaries if s["stage"] == "probe_yaw")
        self.assertLess(probe["measured_displacement"] / probe["planned_travel"], 0.7)
        self.assertGreater(probe["horizontal_signal"], probe["minimum_signal"])
        self.assertGreater(probe["measured_displacement"], probe["minimum_measured_travel"])
        self.assertTrue(all(not target or set(target) == {YAW} for target in plant.writes))
        self.assertEqual(result.calibration.reference_positions[PITCH], -98.0)

    def test_single_axis_persistence_is_explicit_and_legacy_full_stays_version_one(self):
        one = GazeCalibration([[-0.02], [0.003]], positions(), {"camera": "wrist"}, "horizontal")
        payload = json.loads(json.dumps(one.to_dict()))
        self.assertEqual(payload["version"], 2)
        restored = GazeCalibration.from_dict(payload)
        self.assertEqual(restored.mode, "horizontal")
        np.testing.assert_array_equal(restored.jacobian, one.jacobian)
        full = GazeCalibration([[-0.02, 0], [0, 0.02]], positions())
        self.assertEqual(full.to_dict()["version"], 1)
        self.assertNotIn("mode", full.to_dict())
        self.assertEqual(GazeCalibration.from_dict(full.to_dict()).mode, "full")
        for bad in ({**payload, "mode": "full"}, {**payload, "version": 1},
                    {**payload, "jacobian": [[0.02, 0], [0, 0.02]]},
                    {**full.to_dict(), "mode": "horizontal"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                GazeCalibration.from_dict(bad)

    def test_shape_and_horizontal_observability_cannot_be_faked_with_vertical_response(self):
        for matrix in ([[0.0], [0.02]], [[0.0009], [0.02]], [[0.02, 0], [0, 0.02]],
                       [[float("nan")], [0.01]], [[0.3], [0]]):
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                GazeCalibration(matrix, positions(), mode="horizontal")

    def test_missing_hardware_ack_or_no_actual_yaw_motion_cannot_complete(self):
        for kwargs in ({"feedback": False}, {"plant": YawRegisterPlant(locked=True)}):
            result, calibrator, _, _ = self.run_calibration(**kwargs)
            self.assertEqual(result.state, "aborted")
            self.assertIn("timed out", result.reason)
            self.assertIsNone(calibrator.calibration)

    def test_subminimum_encoder_motion_and_small_or_noisy_image_response_are_rejected(self):
        cases = (({"plant": YawRegisterPlant(dead_zone=19)}, "measured joint travel"),
                 ({"plant": YawRegisterPlant(column=(-0.003, 0.002))}, "image noise"),
                 ({"plant": YawRegisterPlant(column=(-0.015, 0.002)), "noise": 0.006}, "image noise"))
        for kwargs, reason in cases:
            with self.subTest(kwargs=kwargs):
                result, _, _, _ = self.run_calibration(**kwargs)
                self.assertEqual(result.state, "aborted")
                # Large deadband can exhaust the command lead before reaching
                # the final target, also a legitimate insufficient-motion fail.
                self.assertTrue(reason in result.reason or "timed out" in result.reason, result.reason)

    def test_short_bounded_probe_cannot_pass_on_visible_but_subminimum_encoder_motion(self):
        result, c, _, _ = self.run_calibration(
            YawRegisterPlant(column=(-0.04, 0.003), dead_zone=5), bounds={YAW: (-0.8, 0.8)},
        )
        self.assertEqual(result.state, "aborted")
        summary = c.sampling_summaries[-1]
        self.assertEqual(summary["result"], "insufficient_travel")
        self.assertGreater(summary["horizontal_signal"], summary["minimum_signal"])
        self.assertLess(summary["measured_displacement"], 0.5)

    def test_return_still_checks_both_image_dimensions(self):
        def displace(point, calibrator, _tick):
            return point + ([0, 0.04] if calibrator.state == "return_yaw" else [0, 0])
        result, calibrator, _, _ = self.run_calibration(center_adjust=displace)
        self.assertEqual(result.state, "aborted")
        self.assertIn("return consistency", result.reason)
        self.assertAlmostEqual(calibrator.sampling_summaries[-1]["residual"], 0.04)

    def test_bad_hardware_proof_keeps_existing_guards(self):
        for case in ("torque", "stale", "goal", "moving"):
            def change(proof, calibrator, now):
                if calibrator.state == "probe_yaw" and abs(calibrator._command[YAW] - 2.0) < 1e-9:
                    record = proof[YAW]
                    if case == "torque": record["torque_enabled"] = False
                    elif case == "stale": record["read_at"] = now - 0.3
                    elif case == "goal": record["goal_position"] += 0.3
                    else: record["moving"] = True
                return proof
            with self.subTest(case=case):
                result, calibrator, _, _ = self.run_calibration(proof_adjust=change)
                self.assertEqual(result.state, "aborted")
                self.assertIsNone(calibrator.calibration)

    def test_calibration_rejects_pitch_drift_even_though_it_never_commands_pitch(self):
        c = GazeCalibrator({YAW: (-100, 100)}, mode="horizontal")
        c.begin(positions(), [0.5, 0.5], 0, 0, "face")
        p = positions()
        p[PITCH] += 0.41
        result = c.update(p, [0.5, 0.5], 0.05, 0.05, "face")
        self.assertEqual(result.state, "aborted")
        self.assertEqual(result.targets, {})

    def test_horizontal_controller_converges_in_both_mount_directions_without_pitch(self):
        for sensitivity in (-0.02, 0.02):
            c = ImageGazeController(GazeCalibration([[sensitivity], [0.003]], positions(), mode="horizontal"))
            p = positions()
            for i in range(200):
                x = 0.75 + sensitivity * p[YAW]
                # Large vertical motion is intentionally outside this mode's
                # objective, rather than an artificial second controllable axis.
                result = c.update([x, 0.1 if i % 2 else 0.9], p, i * 0.05, i * 0.05, "face")
                self.assertEqual(result.delta[1], 0.0)
                self.assertLessEqual(abs(result.delta[0]), 0.5)
                self.assertNotIn(result.state, {"fault", "invalid"}, result.reason)
                p[YAW] += result.delta[0]
            self.assertLess(abs(x - 0.5), 0.05)
            self.assertEqual(p[PITCH], -98.0)

    def test_vertical_only_error_is_centered_horizontally_and_never_commands_motion(self):
        c = ImageGazeController(GazeCalibration([[-0.02], [0.003]], positions(), mode="horizontal"))
        for i in range(100):
            result = c.update([0.5, 0.9], positions(), i * 0.05, i * 0.05, "face")
            self.assertEqual(result.delta, (0.0, 0.0))
        self.assertEqual(result.state, "centered")
        self.assertAlmostEqual(result.error[1], 0.4)

    def test_horizontal_controller_retains_divergence_stall_and_geometry_guards(self):
        calibration = GazeCalibration([[-0.02], [0.003]], positions(), mode="horizontal")
        for case in ("diverge", "stall", "pitch"):
            c = ImageGazeController(calibration)
            p = positions()
            for i in range(100):
                if case == "pitch" and i == 1: p[PITCH] += 8.1
                x = 0.7 + (0.02 * p[YAW] if case == "diverge" else 0)
                result = c.update([x, 0.5], p, i * 0.05, i * 0.05, "face")
                if result.state in {"fault", "invalid"}: break
                if case == "diverge": p[YAW] += result.delta[0]
            self.assertEqual(result.fault_code, {"diverge": "diverging", "stall": "stalled",
                                                 "pitch": "pose_changed"}[case])
            self.assertEqual(result.delta, (0.0, 0.0))

    def test_horizontal_controller_stale_duplicate_identity_and_missing_target_hold(self):
        c = ImageGazeController(GazeCalibration([[-0.02], [0.003]], positions(), mode="horizontal"))
        self.assertEqual(c.update([0.7, 0.5], positions(), 0, 0, "a").delta, (0, 0))
        moved = c.update([0.7, 0.5], positions(), 0.05, 0.05, "a")
        self.assertNotEqual(moved.delta[0], 0)
        self.assertEqual(c.update([0.7, 0.5], positions(), 0.05, 0.06, "a").delta, (0, 0))
        self.assertEqual(c.update([0.7, 0.5], positions(), 0.1, 0.5, "a").state, "stale")
        self.assertEqual(c.update(None, positions(), 0.55, 0.55, "a").state, "target_lost")
        self.assertEqual(c.update([0.7, 0.5], positions(), 0.6, 0.6, "b").delta, (0, 0))

    def test_head_moving_faster_than_camera_is_observed_then_reacquired_without_losing_calibration(self):
        c = ImageGazeController(GazeCalibration([[-0.02], [0.003]], positions(), mode="horizontal"))
        p = positions()
        observations = 0
        for i in range(100):
            human_x = 0.6 + min(i, 16) * 0.02
            image_x = human_x - 0.02 * p[YAW]
            result = c.update([image_x, 0.5], p, i * 0.1, i * 0.1, "face")
            observations += result.state == "observing_target"
            if result.state == "observing_target":
                self.assertEqual(result.delta, (0, 0))
            self.assertNotIn(result.state, {"fault", "invalid"}, result.reason)
            p[YAW] += result.delta[0]
        self.assertGreater(observations, 0, "the scenario must exercise the ambiguous growth window")
        self.assertLess(abs(image_x - 0.5), 0.05)
        self.assertIsNone(c._fault)
        self.assertFalse(c._direction_retry_used, "successful recentering clears an old verification attempt")

    def test_unverified_target_motion_holds_then_can_recheck_when_fresh_feedback_stabilizes(self):
        c = ImageGazeController(GazeCalibration([[-0.02], [0.003]], positions(), mode="horizontal"))
        p = positions()
        for i in range(30):
            result = c.update([0.7 + 0.02 * p[YAW], 0.5], p, i * 0.1, i * 0.1, "face")
            p[YAW] += result.delta[0]
            if result.state == "observing_target":
                break
        self.assertEqual(result.state, "observing_target")
        started = i * 0.1
        anchor = p[YAW]
        # During observation, unsettled encoders prevent attributing any image
        # changes to the person. This must never auto-authorize another step.
        for tick in range(1, 16):
            p[YAW] = anchor + (0.3 if tick % 2 else -0.3)
            now = started + tick * 0.1
            result = c.update([0.75, 0.5], p, now, now, "face")
            self.assertEqual(result.state, "observing_target")
            self.assertEqual(result.delta, (0, 0))
        self.assertTrue(c._target_observation["expired"])
        p[YAW] = anchor
        resumed = False
        for tick in range(16, 25):
            now = started + tick * 0.1
            result = c.update([0.75, 0.5], p, now, now, "face")
            if result.state == "observing_target":
                self.assertEqual(result.delta, (0, 0))
            resumed |= result.state == "tracking"
            p[YAW] += result.delta[0]
        self.assertTrue(resumed, "fresh stable feedback must not remain permanently expired")
        self.assertIsNone(c._fault, "uncertainty holds without silently deleting a valid calibration")

    def test_one_encoder_tick_noise_does_not_permanently_prevent_target_verification(self):
        c = ImageGazeController(GazeCalibration([[-0.02], [0.003]], positions(), mode="horizontal"))
        p = positions()
        c.update([0.7, 0.5], p, 0, 0, "face")
        c._start_target_observation(np.array([0.7, 0.5]), p[YAW], 0, "diverging")
        for i in range(1, 6):
            p[YAW] = 0.077 if i % 2 else 0.0
            result = c.update([0.7, 0.5], p, i * 0.1, i * 0.1, "face")
        self.assertIsNone(c._target_observation)
        self.assertIsNone(c._fault)

    def test_true_reverse_direction_gets_only_one_stationary_target_recheck(self):
        c = ImageGazeController(GazeCalibration([[-0.02], [0.003]], positions(), mode="horizontal"))
        p = positions()
        entries = 0
        previous = None
        for i in range(100):
            result = c.update([0.7 + 0.02 * p[YAW], 0.5], p, i * 0.05, i * 0.05, "face")
            if result.state == "observing_target":
                entries += previous != "observing_target"
                self.assertEqual(result.delta, (0, 0))
            previous = result.state
            if result.state == "fault":
                break
            p[YAW] += result.delta[0]
        self.assertEqual(entries, 2)
        self.assertEqual(result.state, "fault")
        self.assertEqual(result.fault_code, "diverging")
        self.assertEqual(result.delta, (0, 0))


if __name__ == "__main__":
    unittest.main()
