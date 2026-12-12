import json
import math
import unittest

import numpy as np

from so101_human_follow.gaze_controller import (
    GAZE_CALIBRATION_COMMAND_LEAD, GAZE_CALIBRATION_FEEDBACK_LIMIT,
    GazeCalibration, GazeCalibrator, ImageGazeController, PITCH, YAW,
)


SHOULDER = "shoulder_lift.pos"
ELBOW = "elbow_flex.pos"
ROLL = "wrist_roll.pos"


def positions():
    return {YAW: 0.0, PITCH: 0.0, SHOULDER: 0.0, ELBOW: 0.0, ROLL: 0.0, "gripper.pos": 50.0}


class QuantizedGazePlant:
    """Fake camera/encoder plant with command delay and static breakaway friction.

    A stopped motor must cross ``breakaway`` to start; once moving, it can settle
    at the commanded encoder count. ``persistent_deadband`` instead models a
    motor that never closes a residual error, which must not falsely calibrate.
    """

    def __init__(self, matrix, quanta, *, breakaway, speed, delay_ticks=2, persistent_deadband=False):
        self.matrix, self.quanta = matrix, dict(zip((YAW, PITCH), quanta))
        self.breakaway, self.speed, self.delay_ticks = breakaway, speed, delay_ticks
        self.persistent_deadband = persistent_deadband
        self.actual = positions()
        self.goals = {YAW: 0.0, PITCH: 0.0}
        self.moving = {YAW: False, PITCH: False}
        self.pending = []

    def measured(self):
        measured = dict(self.actual)
        for joint, quantum in self.quanta.items():
            measured[joint] = round(measured[joint] / quantum) * quantum
        return measured

    def center(self):
        return np.array([0.5, 0.5]) + self.matrix @ np.array([self.actual[YAW], self.actual[PITCH]])

    def send(self, targets, tick):
        for joint, target in targets.items():
            quantum = self.quanta[joint]
            self.pending.append((tick + self.delay_ticks, joint, round(target / quantum) * quantum))

    def advance(self, tick):
        while self.pending and self.pending[0][0] <= tick:
            _, joint, goal = self.pending.pop(0)
            self.goals[joint] = goal
        for joint, goal in self.goals.items():
            delta = goal - self.actual[joint]
            if self.persistent_deadband:
                self.moving[joint] = abs(delta) > self.breakaway
            elif not self.moving[joint] and abs(delta) >= self.breakaway:
                self.moving[joint] = True
            if self.moving[joint]:
                self.actual[joint] += math.copysign(min(self.speed * 0.05, abs(delta)), delta)
                if abs(goal - self.actual[joint]) <= 1e-10:
                    self.moving[joint] = False


class RegisterDeadZonePlant:
    """Truthful in-memory Goal/Present register feedback, never a serial device."""

    def __init__(self, matrix, *, software_residual):
        self.matrix = matrix
        self.resolution = {YAW: 200 / 2582, PITCH: 200 / 2281}
        self.origin_raw = 1000
        self.present = {YAW: self.origin_raw, PITCH: self.origin_raw}
        self.goals = dict(self.present)
        self.dead_zone = {
            joint: int(2.0 / step) - round((2.0 - software_residual) / step)
            for joint, step in self.resolution.items()
        }
        self.moving = {YAW: False, PITCH: False}

    def measured(self):
        result = positions()
        result.update({joint: (raw - self.origin_raw) * self.resolution[joint]
                       for joint, raw in self.present.items()})
        return result

    def center(self):
        measured = self.measured()
        return np.array([0.5, 0.5]) + self.matrix @ np.array([measured[YAW], measured[PITCH]])

    def send(self, targets):
        for joint, target in targets.items():
            # Match the SDK's int inverse normalization, not round-to-nearest.
            self.goals[joint] = int(self.origin_raw + target / self.resolution[joint])

    def advance(self):
        for joint, goal in self.goals.items():
            delta = goal - self.present[joint]
            if abs(delta) > self.dead_zone[joint]:
                self.present[joint] += 1 if delta > 0 else -1
            self.moving[joint] = abs(goal - self.present[joint]) > self.dead_zone[joint]

    def feedback(self, now):
        return {
            joint: {
                "goal_position": (self.goals[joint] - self.origin_raw) * step,
                "goal_raw": self.goals[joint], "present_raw": self.present[joint],
                "torque_enabled": True, "moving": self.moving[joint],
                "position_resolution": step, "read_at": now,
            } for joint, step in self.resolution.items()
        }


class GazeCalibrationTest(unittest.TestCase):
    def test_serialization_preserves_matrix_reference_and_mount_metadata(self):
        calibration = GazeCalibration([[-0.02, 0.006], [0.005, -0.025]], positions(), {"camera": "wrist", "robot": 7})
        restored = GazeCalibration.from_dict(calibration.to_dict())
        np.testing.assert_allclose(restored.jacobian, calibration.jacobian)
        self.assertEqual(restored.reference_positions, calibration.reference_positions)
        self.assertEqual(restored.metadata, {"camera": "wrist", "robot": 7})
        with self.assertRaises(ValueError):
            restored.jacobian[0, 0] = 1.0

    def test_unobservable_implausible_and_nonfinite_responses_are_rejected(self):
        for matrix in (
            [[0.01, 0.02], [0.01, 0.02]], [[0.0001, 0], [0, 0.0001]],
            [[0.1, 0], [0, 0.001]], [[0.3, 0], [0, 0.3]],
            [[math.nan, 0], [0, 0.01]], [[math.inf, 0], [0, 0.01]], [[0.01]],
        ):
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                GazeCalibration(matrix, positions())

    def test_reference_and_metadata_must_be_valid(self):
        for reference, metadata in (({}, {}), ({**positions(), ROLL: math.inf}, {}), (positions(), {"x": math.nan})):
            with self.assertRaises(ValueError):
                GazeCalibration(np.eye(2) * 0.02, reference, metadata)
        for value in ({}, {"version": 2}, {"version": 1, "jacobian": None}):
            with self.assertRaises(ValueError):
                GazeCalibration.from_dict(value)


class ImageGazeControllerTest(unittest.TestCase):
    def test_closed_loop_converges_with_reverse_and_rotated_coupled_axes(self):
        for matrix in (
            np.array([[0.02, 0], [0, 0.025]]),
            np.array([[-0.02, 0], [0, -0.025]]),
            np.array([[-0.014, 0.018], [0.017, 0.012]]),
        ):
            with self.subTest(matrix=matrix):
                controller = ImageGazeController(GazeCalibration(matrix, positions()))
                measured = positions()
                initial = np.array([0.23, 0.77])
                for tick in range(130):
                    center = initial + matrix @ np.array([measured[YAW], measured[PITCH]])
                    result = controller.update(center, measured, tick * 0.05, tick * 0.05)
                    self.assertNotIn(result.state, {"fault", "invalid"})
                    self.assertLessEqual(abs(result.delta[0]), 0.5 + 1e-12)
                    self.assertLessEqual(abs(result.delta[1]), 0.4 + 1e-12)
                    measured[YAW] += result.delta[0]
                    measured[PITCH] += result.delta[1]
                self.assertLess(np.linalg.norm(center - 0.5), 0.061)
                self.assertLess(np.linalg.norm(center - 0.5), np.linalg.norm(initial - 0.5) / 5)

    def test_new_frame_time_sets_speed_and_duplicate_frames_do_not_move(self):
        controller = ImageGazeController(GazeCalibration(np.eye(2) * 0.01, positions()))
        self.assertEqual(controller.update((0.9, 0.9), positions(), 1.0, 1.0).delta, (0, 0))
        result = controller.update((0.9, 0.9), positions(), 1.02, 1.02)
        self.assertLessEqual(abs(result.delta[0]), 10 * 0.02 + 1e-12)
        self.assertLessEqual(abs(result.delta[1]), 8 * 0.02 + 1e-12)
        for now in (1.021, 1.03, 1.05):
            repeated = controller.update((0.9, 0.9), positions(), 1.02, now)
            self.assertEqual(repeated.delta, (0, 0))
        delayed = controller.update((0.9, 0.9), positions(), 1.22, 1.22)
        self.assertLessEqual(max(map(abs, delayed.delta)), 0.5)

    def test_deadband_is_symmetric_and_exposes_current_error(self):
        controller = ImageGazeController(GazeCalibration(np.eye(2) * 0.02, positions()))
        controller.update((0.5, 0.5), positions(), 0, 0)
        result = controller.update((0.53, 0.47), positions(), 0.05, 0.05)
        self.assertEqual(result.state, "centered")
        self.assertEqual(result.delta, (0, 0))
        np.testing.assert_allclose(result.error, (0.03, -0.03))

    def test_lost_stale_future_and_changed_targets_hold_and_reconfirm(self):
        controller = ImageGazeController(GazeCalibration(np.eye(2) * 0.02, positions()))
        controller.update((0.8, 0.8), positions(), 1, 1, "a")
        self.assertEqual(controller.update(None, positions(), 1.05, 1.05, "a").state, "target_lost")
        self.assertEqual(controller.update((0.8, 0.8), positions(), 1.1, 1.1, "a").delta, (0, 0))
        self.assertEqual(controller.update((0.8, 0.8), positions(), 1.15, 1.5, "a").state, "stale")
        self.assertEqual(controller.update((0.8, 0.8), positions(), 2.0, 1.5, "a").state, "stale")
        result = controller.update((0.8, 0.8), positions(), 1.55, 1.55, "b")
        self.assertEqual(result.state, "target_changed")
        self.assertEqual(result.delta, (0, 0))

    def test_large_geometry_change_invalidates_until_explicit_reset(self):
        for joint, movement in ((SHOULDER, 25.1), (ELBOW, 30.1), (ROLL, 8.1)):
            controller = ImageGazeController(GazeCalibration(np.eye(2) * 0.02, positions()))
            result = controller.update((0.8, 0.8), {**positions(), joint: movement}, 1, 1)
            self.assertEqual(result.state, "invalid")
            controller.reset_feedback()
            self.assertEqual(controller.update((0.8, 0.8), positions(), 2, 2).state, "invalid")
            controller.reset_feedback(clear_fault=True)
            self.assertEqual(controller.update((0.8, 0.8), positions(), 3, 3).state, "waiting_frame")

    def test_wrong_direction_faults_after_measured_divergence_even_with_duplicate_frames(self):
        matrix = np.eye(2) * 0.02
        controller = ImageGazeController(GazeCalibration(matrix, positions()))
        measured = positions()
        result = None
        for tick in range(20):
            center = np.array([0.72, 0.72]) - matrix @ np.array([measured[YAW], measured[PITCH]])
            result = controller.update(center, measured, tick * 0.05, tick * 0.05)
            if result.state == "fault":
                break
            measured[YAW] += result.delta[0]
            measured[PITCH] += result.delta[1]
            repeat = controller.update(center, measured, tick * 0.05, tick * 0.05 + 0.01)
            self.assertEqual(repeat.delta, (0, 0))
        self.assertEqual(result.state, "fault")
        self.assertEqual(result.delta, (0, 0))
        self.assertEqual(controller.update((0.5, 0.5), positions(), 2, 2).state, "fault")

    def test_error_growth_without_measured_motion_does_not_claim_direction_fault(self):
        controller = ImageGazeController(GazeCalibration(np.eye(2) * 0.02, positions()))
        for tick in range(15):
            result = controller.update((0.6 + 0.01 * tick, 0.6), positions(), tick * 0.05, tick * 0.05)
            self.assertNotEqual(result.state, "fault")

    def test_static_encoders_and_unimproved_error_latch_stall_after_two_seconds(self):
        controller = ImageGazeController(GazeCalibration(np.eye(2) * 0.02, positions()))
        for tick in range(65):
            result = controller.update((0.75, 0.65), positions(), tick * 0.05, tick * 0.05, "face")
            if result.state == "fault":
                break
            if tick < 40:
                self.assertIsNone(result.fault_code)
        self.assertEqual(result.fault_code, "stalled")
        self.assertGreaterEqual(tick * 0.05, 2.0)
        self.assertLess(tick * 0.05, 2.3)
        self.assertEqual(result.delta, (0, 0))
        controller.reset_feedback()
        self.assertEqual(controller.update((0.5, 0.5), positions(), 4, 4, "face").fault_code, "stalled")
        controller.reset_feedback(clear_fault=True)
        self.assertEqual(controller.update((0.5, 0.5), positions(), 5, 5, "face").state, "waiting_frame")

    def test_moving_encoders_with_fixed_image_latch_nonconvergence_after_three_seconds(self):
        controller = ImageGazeController(GazeCalibration(np.eye(2) * 0.02, positions()))
        measured = positions()
        for tick in range(90):
            result = controller.update((0.75, 0.65), measured, tick * 0.05, tick * 0.05, "face")
            if result.state == "fault":
                break
            measured[YAW] += result.delta[0]
            measured[PITCH] += result.delta[1]
            repeated = controller.update((0.75, 0.65), measured, tick * 0.05, tick * 0.05 + 0.01, "face")
            self.assertEqual(repeated.delta, (0, 0))
        self.assertEqual(result.fault_code, "not_converging")
        self.assertGreaterEqual(tick * 0.05, 3.0)
        self.assertLess(tick * 0.05, 3.3)

    def test_progress_windows_restart_on_target_change_loss_long_gap_or_reset(self):
        controller = ImageGazeController(GazeCalibration(np.eye(2) * 0.02, positions()))
        clock = 0.0
        identity = "face-1"
        for interruption in ("identity", "loss", "gap", "reset"):
            for _ in range(30):
                clock += 0.05
                result = controller.update((0.75, 0.65), positions(), clock, clock, identity)
                self.assertNotEqual(result.state, "fault")
            clock += 0.05
            if interruption == "identity":
                identity = "face-2"
                self.assertEqual(controller.update((0.75, 0.65), positions(), clock, clock, identity).state, "target_changed")
            elif interruption == "loss":
                self.assertEqual(controller.update(None, positions(), clock, clock, identity).state, "target_lost")
            elif interruption == "gap":
                clock += 1.0
                self.assertNotEqual(controller.update((0.75, 0.65), positions(), clock, clock, identity).state, "fault")
            else:
                controller.reset_feedback()

    def test_slow_measured_progress_and_small_deadband_residual_do_not_fault(self):
        matrix = np.eye(2) * 0.02
        controller = ImageGazeController(GazeCalibration(matrix, positions()))
        measured = positions()
        for tick in range(180):
            center = np.array([0.75, 0.65]) + matrix @ np.array([measured[YAW], measured[PITCH]])
            result = controller.update(center, measured, tick * 0.05, tick * 0.05, "face")
            self.assertNotEqual(result.state, "fault")
            measured[YAW] += result.delta[0] * 0.1
            measured[PITCH] += result.delta[1] * 0.1
        self.assertLess(np.linalg.norm(center - 0.5), 0.2)
        controller.reset_feedback()
        for tick in range(180):
            result = controller.update((0.56, 0.51), positions(), 10 + tick * 0.05, 10 + tick * 0.05, "face")
            self.assertNotEqual(result.state, "fault")


class GazeCalibratorTest(unittest.TestCase):
    def setUp(self):
        self.bounds = {YAW: (-20.0, 20.0), PITCH: (-24.0, 24.0)}

    def run_calibration(self, matrix, initial=None, max_step=0.2):
        measured = positions() if initial is None else dict(initial)
        origin = dict(measured)
        calibrator = GazeCalibrator(self.bounds, metadata={"camera": "mount-v1"}, max_step=max_step)
        result = calibrator.begin(measured, (0.5, 0.5), 0, 0, "head-1")
        self.assertEqual(result.targets, {})
        previous_targets = {YAW: measured[YAW], PITCH: measured[PITCH]}
        states = []
        for tick in range(1, 250):
            center = np.array([0.5, 0.5]) + matrix @ np.array([measured[YAW] - origin[YAW], measured[PITCH] - origin[PITCH]])
            result = calibrator.update(measured, center, tick * 0.05, tick * 0.05, "head-1")
            states.append(result.state)
            self.assertTrue(set(result.targets) <= {YAW, PITCH})
            self.assertLessEqual(len(result.targets), 1)
            if result.state in {"baseline", "baseline_pitch"}:
                self.assertEqual(result.targets, {})
            if result.state in {"probe_yaw", "return_yaw"}:
                self.assertTrue(set(result.targets) <= {YAW})
            if result.state in {"probe_pitch", "return_pitch"}:
                self.assertTrue(set(result.targets) <= {PITCH})
            self.assertGreaterEqual(result.progress, 0)
            self.assertLessEqual(result.progress, 1)
            for joint, target in result.targets.items():
                self.assertLessEqual(abs(target - previous_targets[joint]), min(0.2, max_step) + 1e-10)
                low, high = self.bounds[joint]
                self.assertGreaterEqual(target, low)
                self.assertLessEqual(target, high)
                if origin[joint] in (low, high):
                    self.assertNotEqual(target, origin[joint])
                self.assertLessEqual(abs(target - origin[joint]), 2.0 + 1e-10)
                previous_targets[joint] = target
                measured[joint] = target
            if result.state in {"complete", "aborted"}:
                break
        self.assertEqual(measured[SHOULDER], origin[SHOULDER])
        self.assertEqual(measured[ELBOW], origin[ELBOW])
        self.assertEqual(measured[ROLL], origin[ROLL])
        self.assertEqual(measured["gripper.pos"], origin["gripper.pos"])
        return result, measured, states

    def test_measures_coupled_reverse_jacobian_with_bounded_gaze_only_probes(self):
        matrix = np.array([[-0.02, 0.01], [0.012, 0.023]])
        result, measured, states = self.run_calibration(matrix)
        self.assertEqual(result.state, "complete", result.reason)
        np.testing.assert_allclose(result.calibration.jacobian, matrix, atol=1e-10)
        self.assertEqual(result.calibration.metadata, {"camera": "mount-v1"})
        self.assertEqual(result.progress, 1.0)
        self.assertEqual(result.targets, {})
        self.assertLessEqual(abs(measured[YAW]), 0.25)
        self.assertLessEqual(abs(measured[PITCH]), 0.25)
        self.assertIn("baseline_pitch", states)

    def test_uses_negative_probe_when_positive_side_has_less_room(self):
        initial = {**positions(), YAW: 18.0, PITCH: 22.0}
        result, measured, _ = self.run_calibration(np.eye(2) * 0.02, initial)
        self.assertEqual(result.state, "complete", result.reason)
        np.testing.assert_allclose(result.calibration.jacobian, np.eye(2) * 0.02)

    def test_recorded_endpoints_probe_one_axis_at_a_time_and_finish_inside(self):
        matrix = np.array([[-0.02, 0.01], [0.012, 0.023]])
        for yaw, pitch in ((-20.0, -24.0), (20.0, 24.0), (-20.0, 24.0), (20.0, -24.0)):
            with self.subTest(yaw=yaw, pitch=pitch):
                result, measured, _ = self.run_calibration(matrix, {**positions(), YAW: yaw, PITCH: pitch})
                self.assertEqual(result.state, "complete", result.reason)
                np.testing.assert_allclose(result.calibration.jacobian, matrix, atol=1e-10)
                expected_yaw = yaw + (0.5 if yaw < 0 else -0.5)
                expected_pitch = pitch + (0.5 if pitch < 0 else -0.5)
                self.assertAlmostEqual(measured[YAW], expected_yaw)
                self.assertAlmostEqual(measured[PITCH], expected_pitch)
                self.assertAlmostEqual(result.calibration.reference_positions[YAW], expected_yaw)
                self.assertAlmostEqual(result.calibration.reference_positions[PITCH], expected_pitch)

    def test_both_normalized_minus100_start_without_baseline_hold(self):
        self.bounds = {YAW: (-100.0, 100.0), PITCH: (-100.0, 100.0)}
        initial = {**positions(), YAW: -100.0, PITCH: -100.0}
        calibrator = GazeCalibrator(self.bounds)
        result = calibrator.begin(initial, (0.5, 0.5), 0, 0, "head")
        self.assertEqual(result.state, "baseline")
        self.assertEqual(result.targets, {})
        for tick in range(1, 4):
            result = calibrator.update(initial, (0.5, 0.5), tick * 0.05, tick * 0.05, "head")
            self.assertEqual(result.state, "baseline")
            self.assertEqual(result.targets, {})
        matrix = np.array([[0.02, 0.008], [-0.006, -0.025]])
        result, measured, _ = self.run_calibration(matrix, initial)
        self.assertEqual(result.state, "complete", result.reason)
        np.testing.assert_allclose(result.calibration.jacobian, matrix, atol=1e-10)
        self.assertAlmostEqual(measured[YAW], -99.5)
        self.assertAlmostEqual(measured[PITCH], -99.5)

    def test_return_face_is_compared_to_predicted_interior_endpoint(self):
        # A half-unit interior rest shifts the face by 0.05, above the old
        # 0.025 return threshold. This valid geometric residual must be retained.
        matrix = np.array([[0.1, 0.0], [0.0, -0.1]])
        result, measured, _ = self.run_calibration(matrix, {**positions(), YAW: -20.0, PITCH: 24.0})
        self.assertEqual(result.state, "complete", result.reason)
        np.testing.assert_allclose(result.calibration.jacobian, matrix, atol=1e-10)

    def test_respects_a_smaller_configured_step_cap_without_expanding_probe(self):
        result, _, _ = self.run_calibration(np.eye(2) * 0.02, max_step=0.07)
        self.assertEqual(result.state, "complete", result.reason)
        for invalid in (0.0, -0.1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                GazeCalibrator(self.bounds, max_step=invalid)

    def test_small_head_drift_on_return_invalidates_measurement(self):
        measured = positions()
        calibrator = GazeCalibrator(self.bounds)
        calibrator.begin(measured, (0.5, 0.5), 0, 0, "head")
        shifted = False
        for tick in range(1, 180):
            if calibrator.state == "return_yaw":
                shifted = True
            center = np.array([0.5, 0.5]) + np.eye(2) * 0.02 @ np.array([measured[YAW], measured[PITCH]])
            if shifted:
                center[0] += 0.03
            result = calibrator.update(measured, center, tick * 0.05, tick * 0.05, "head")
            measured.update(result.targets)
            if result.state in {"complete", "aborted"}:
                break
        self.assertEqual(result.state, "aborted")
        self.assertIn("Gaze return consistency check failed", result.reason)
        self.assertIn("residual=0.030000", result.reason)
        self.assertIn("limit=0.025000", result.reason)
        self.assertNotIn("Head moved", result.reason)
        self.assertEqual(result.targets, {})
        summary = calibrator.sampling_summaries[-1]
        self.assertEqual(summary["stage"], "return_yaw")
        self.assertEqual(summary["result"], "return_inconsistent")
        self.assertFalse(summary["accepted"])
        self.assertAlmostEqual(summary["residual"], 0.03)
        self.assertEqual(summary["threshold"], 0.025)
        for key in ("baseline_point", "probe_point", "return_point", "predicted_point", "column"):
            self.assertEqual(len(summary[key]), 2)
        for key in ("baseline_positions", "probe_positions", "return_positions"):
            self.assertEqual(set(summary[key]), {YAW, PITCH})
        retained = json.loads(json.dumps(calibrator.sampling_summaries, allow_nan=False))
        calibrator.abort("retain this attempt's diagnostics")
        self.assertEqual(calibrator.sampling_summaries, retained)
        calibrator.begin(measured, (0.5, 0.5), 10, 10, "head")
        self.assertEqual(calibrator.sampling_summaries, [])

    def test_unobservable_response_is_rejected_after_safe_return(self):
        for matrix in (np.zeros((2, 2)), np.array([[0.02, 0.02], [0.01, 0.01]])):
            result, _, _ = self.run_calibration(matrix)
            self.assertEqual(result.state, "aborted")
            self.assertIsNone(result.calibration)
            self.assertEqual(result.targets, {})

    def test_missing_stale_identity_clock_and_body_motion_abort_without_return_command(self):
        for case in ("missing", "stale", "identity", "body", "time"):
            with self.subTest(case=case):
                calibrator = GazeCalibrator(self.bounds)
                measured = positions()
                calibrator.begin(measured, (0.5, 0.5), 1, 1, "a")
                for tick in range(1, 5):
                    result = calibrator.update(measured, (0.5, 0.5), 1 + tick * 0.05, 1 + tick * 0.05, "a")
                    measured.update(result.targets)
                point, frame, now, identity = (0.5, 0.5), 1.25, 1.25, "a"
                if case == "missing":
                    point = None
                elif case == "stale":
                    now += 1
                elif case == "identity":
                    identity = "b"
                elif case == "body":
                    measured[ROLL] += 0.51
                else:
                    frame = now = 22
                result = calibrator.update(measured, point, frame, now, identity)
                self.assertEqual(result.state, "aborted")
                self.assertEqual(result.targets, {})
                self.assertEqual(calibrator.update(positions(), (0.5, 0.5), 23, 23, "a").targets, {})

    def test_duplicate_frames_do_not_count_as_samples_or_issue_motion(self):
        calibrator = GazeCalibrator(self.bounds)
        calibrator.begin(positions(), (0.5, 0.5), 1, 1)
        for tick in range(1, 5):
            result = calibrator.update(positions(), (0.5, 0.5), 1, 1 + tick * 0.02)
            self.assertEqual(result.state, "baseline")
            self.assertEqual(result.targets, {})
        for tick in (1, 2):
            result = calibrator.update(positions(), (0.5, 0.5), 1 + tick * 0.05, 1 + tick * 0.05)
            self.assertEqual(result.state, "baseline")
        result = calibrator.update(positions(), (0.5, 0.5), 1.15, 1.15)
        self.assertEqual(result.state, "baseline")
        result = calibrator.update(positions(), (0.5, 0.5), 1.2, 1.2)
        self.assertEqual(result.state, "probe_yaw")

    def test_start_outside_bounds_or_without_head_cannot_issue_a_probe(self):
        for measured, point in (({**positions(), YAW: 20.01}, (0.5, 0.5)), (positions(), None)):
            calibrator = GazeCalibrator(self.bounds)
            result = calibrator.begin(measured, point, 1, 1)
            self.assertEqual(result.state, "aborted")
            self.assertEqual(result.targets, {})

    def test_measured_feedback_outside_bounds_aborts_without_recovery_target(self):
        initial = {**positions(), YAW: -20.0, PITCH: -24.0}
        calibrator = GazeCalibrator(self.bounds)
        calibrator.begin(initial, (0.5, 0.5), 0, 0, "head")
        result = calibrator.update({**initial, PITCH: -24.01}, (0.5, 0.5), 0.05, 0.05, "head")
        self.assertEqual(result.state, "aborted")
        self.assertEqual(result.targets, {})

    def test_sampling_waits_for_actual_motor_arrival_and_cancel_never_returns(self):
        calibrator = GazeCalibrator(self.bounds)
        calibrator.begin(positions(), (0.5, 0.5), 0, 0)
        for tick in range(1, 60):
            result = calibrator.update(positions(), (0.5, 0.5), tick * 0.05, tick * 0.05)
        self.assertEqual(result.state, "probe_yaw")
        result = calibrator.cancel("operator STOP")
        self.assertEqual(result.reason, "operator STOP")
        self.assertEqual(result.targets, {})

    def paused_probe(self):
        """A fake plant that has not reached its last virtual yaw command."""
        measured = positions()
        calibrator = GazeCalibrator(self.bounds, max_step=0.1)
        calibrator.begin(measured, (0.5, 0.5), 0, 0, "head")
        for tick in range(1, 7):
            result = calibrator.update(measured, (0.5, 0.5), tick * 0.05, tick * 0.05, "head")
        self.assertEqual(result.state, "probe_yaw")
        self.assertGreater(result.targets[YAW], 0.2)
        paused = calibrator.pause(0.32)
        self.assertEqual(paused.state, "probe_yaw")
        self.assertEqual(paused.targets, {})
        self.assertTrue(calibrator.paused)
        return calibrator, measured

    def test_pause_holds_stage_until_a_strictly_new_post_pause_frame(self):
        calibrator, measured = self.paused_probe()
        # Neither an already processed frame nor a queued pre-pause frame can
        # advance sampling or reuse the virtual goal that the real hold stopped.
        for frame, now in ((0.30, 0.33), (0.31, 0.34)):
            result = calibrator.update(measured, (0.5, 0.5), frame, now, "head")
            self.assertEqual(result.targets, {})
            self.assertEqual(result.state, "probe_yaw")
            self.assertTrue(calibrator.paused)
        result = calibrator.update(measured, (0.5, 0.5), 0.36, 0.36, "head")
        self.assertFalse(calibrator.paused)
        self.assertEqual(result.state, "probe_yaw")
        self.assertEqual(set(result.targets), {YAW})
        self.assertGreater(result.targets[YAW], measured[YAW])
        self.assertLessEqual(result.targets[YAW] - measured[YAW], 0.1 + 1e-12)

    def test_pause_discards_partial_samples_and_restarts_measured_settling(self):
        calibrator = GazeCalibrator(self.bounds)
        measured = positions()
        calibrator.begin(measured, (0.5, 0.5), 0, 0, "head")
        for now in (0.05, 0.10, 0.15):
            result = calibrator.update(measured, (0.5, 0.5), now, now, "head")
        self.assertEqual(result.state, "baseline")
        calibrator.pause(0.16)
        # First resume establishes a new encoder-arrival time. Three samples
        # taken after that settling window must still be observed from scratch.
        for now in (0.20, 0.25, 0.30):
            result = calibrator.update(measured, (0.5, 0.5), now, now, "head")
            self.assertEqual(result.state, "baseline")
            self.assertEqual(result.targets, {})
        result = calibrator.update(measured, (0.5, 0.5), 0.35, 0.35, "head")
        self.assertEqual(result.state, "probe_yaw")

    def test_repeated_pauses_and_resume_never_reset_the_original_deadline(self):
        for operation in ("pause", "resume"):
            with self.subTest(operation=operation):
                calibrator = GazeCalibrator(self.bounds)
                calibrator.begin(positions(), (0.5, 0.5), 1.0, 1.0, "head")
                for now in (2.0, 10.0, 20.5):
                    result = calibrator.pause(now)
                    self.assertEqual(result.state, "baseline")
                    self.assertEqual(result.targets, {})
                    self.assertTrue(calibrator.paused)
                result = (calibrator.pause(21.01) if operation == "pause" else
                          calibrator.update(positions(), (0.5, 0.5), 21.01, 21.01, "head"))
                self.assertEqual(result.state, "aborted")
                self.assertIn("timed out", result.reason)
                self.assertEqual(result.targets, {})
                self.assertFalse(calibrator.paused)

    def test_resume_keeps_identity_freshness_bounds_and_pose_guards(self):
        for case in ("identity", "bounds", "body", "other_axis", "head_jump", "stale", "future", "clock"):
            with self.subTest(case=case):
                calibrator, measured = self.paused_probe()
                point, frame, now, target_id = (0.5, 0.5), 0.36, 0.36, "head"
                if case == "identity":
                    target_id = "different-head"
                elif case == "bounds":
                    measured[YAW] = self.bounds[YAW][1] + 0.01
                elif case == "body":
                    measured[ROLL] += 0.51
                elif case == "other_axis":
                    measured[PITCH] += 0.41
                elif case == "head_jump":
                    point = (0.75, 0.5)
                elif case == "stale":
                    frame = 0.01
                elif case == "future":
                    frame = 0.6
                else:
                    frame = now = 0.31
                result = calibrator.update(measured, point, frame, now, target_id)
                self.assertEqual(result.state, "aborted")
                self.assertEqual(result.targets, {})
                self.assertFalse(calibrator.paused)

    def test_pause_rejects_clock_regression_and_nonfinite_time_without_motion(self):
        for now in (0.31, math.nan, math.inf):
            with self.subTest(now=now):
                calibrator, _ = self.paused_probe()
                result = calibrator.pause(now)
                self.assertEqual(result.state, "aborted")
                self.assertEqual(result.targets, {})
        calibrator, _ = self.paused_probe()
        calibrator.cancel("operator STOP")
        self.assertEqual(calibrator.pause(0.4).state, "aborted")
        self.assertFalse(calibrator.paused)

    def test_pauses_preserve_completed_axis_measurements_and_finish_the_same_jacobian(self):
        matrix = np.array([[-0.02, 0.01], [0.012, 0.023]])
        measured = positions()
        calibrator = GazeCalibrator(self.bounds, max_step=0.1)
        calibrator.begin(measured, (0.5, 0.5), 0, 0, "head")
        paused_stages, now = set(), 0.0
        for _ in range(350):
            now += 0.05
            if calibrator.state not in paused_stages:
                stage, last_frame = calibrator.state, calibrator._last_frame
                baseline = getattr(calibrator, "_baseline", None)
                columns = list(calibrator._columns)
                first = calibrator.pause(now)
                second = calibrator.pause(now + 0.05)
                self.assertEqual(first.targets, {})
                self.assertEqual(second.targets, {})
                self.assertEqual(second.state, stage)
                self.assertEqual(calibrator._last_frame, last_frame)
                self.assertEqual(calibrator._started_at, 0.0)
                self.assertIs(getattr(calibrator, "_baseline", None), baseline)
                for retained, original in zip(calibrator._columns, columns):
                    np.testing.assert_array_equal(retained, original)
                self.assertEqual(len(calibrator._columns), len(columns))
                paused_stages.add(stage)
                now += 0.05
                continue
            center = np.array([0.5, 0.5]) + matrix @ np.array([measured[YAW], measured[PITCH]])
            result = calibrator.update(measured, center, now, now, "head")
            for joint, target in result.targets.items():
                self.assertLessEqual(abs(target - measured[joint]), 0.1 + 1e-12)
            measured.update(result.targets)
            if result.state in {"complete", "aborted"}:
                break
        self.assertEqual(result.state, "complete", result.reason)
        self.assertEqual(paused_stages, {"baseline", "probe_yaw", "return_yaw", "baseline_pitch",
                                         "probe_pitch", "return_pitch"})
        np.testing.assert_allclose(result.calibration.jacobian, matrix, atol=1e-10)
        self.assertEqual(result.targets, {})

    def test_command_lead_is_bounded_and_shared_with_the_software_feedback_window(self):
        self.assertEqual(GAZE_CALIBRATION_COMMAND_LEAD, 1.0)
        self.assertEqual(GAZE_CALIBRATION_FEEDBACK_LIMIT, 1.25)
        self.assertEqual(GazeCalibrator(self.bounds).max_command_lead, GAZE_CALIBRATION_COMMAND_LEAD)
        self.assertEqual(GazeCalibrator(self.bounds, max_command_lead=0.4).max_command_lead, 0.4)
        for value in (0.0, -0.1, 1.01, math.nan, math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                GazeCalibrator(self.bounds, max_command_lead=value)

    def test_feedback_budget_accumulates_subquantum_goals_without_running_away(self):
        calibrator = GazeCalibrator(self.bounds, max_step=0.1, max_command_lead=0.4)
        measured = positions()
        calibrator.begin(measured, (0.5, 0.5), 0, 0, "head")
        targets = []
        for tick in range(1, 21):
            result = calibrator.update(measured, (0.5, 0.5), tick * 0.05, tick * 0.05, "head")
            targets.extend(result.targets.values())
        np.testing.assert_allclose(targets, [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(result.targets, {})
        self.assertEqual(result.state, "probe_yaw")
        self.assertTrue(calibrator.waiting_feedback)
        self.assertEqual(calibrator.feedback_detail["joint"], YAW)
        self.assertAlmostEqual(calibrator.feedback_detail["command"], 0.4)
        self.assertAlmostEqual(calibrator.feedback_detail["measured"], 0.0)
        self.assertAlmostEqual(calibrator.feedback_detail["lead"], 0.4)
        # The first returned encoder count frees some budget. Keep the virtual
        # reference rather than rebuilding measured+0.1 and losing deadband travel.
        measured[YAW] = 0.13
        result = calibrator.update(measured, (0.5026, 0.5), 1.05, 1.05, "head")
        self.assertAlmostEqual(result.targets[YAW], 0.5)
        self.assertFalse(calibrator.waiting_feedback)
        self.assertEqual(calibrator.feedback_detail, {})
        repeat = calibrator.update({**measured, YAW: 0.26}, (0.5052, 0.5), 1.05, 1.06, "head")
        self.assertEqual(repeat.targets, {})
        self.assertAlmostEqual(calibrator._command[YAW], 0.5)

    def test_locked_motor_stops_command_integration_then_times_out_with_feedback_details(self):
        calibrator = GazeCalibrator(self.bounds, max_step=0.1)
        measured, sent = positions(), []
        calibrator.begin(measured, (0.5, 0.5), 0, 0, "head")
        for tick in range(1, 401):
            result = calibrator.update(measured, (0.5, 0.5), tick * 0.05, tick * 0.05, "head")
            sent.extend(result.targets.values())
            self.assertEqual(result.state, "probe_yaw" if tick >= 4 else "baseline")
        self.assertAlmostEqual(max(sent), 1.0)
        self.assertEqual(len(sent), 10)
        self.assertTrue(calibrator.waiting_feedback)
        result = calibrator.update(measured, (0.5, 0.5), 20.05, 20.05, "head")
        self.assertEqual(result.state, "aborted")
        self.assertEqual(result.targets, {})
        self.assertIn("Motor feedback did not catch up", result.reason)
        self.assertIn("timed out", result.reason)
        self.assertIn(YAW, result.reason)
        self.assertFalse(calibrator.waiting_feedback)
        self.assertAlmostEqual(calibrator.feedback_detail["command"], 1.0)
        self.assertAlmostEqual(calibrator.feedback_detail["measured"], 0.0)

    def test_feedback_wait_pause_clears_diagnostics_and_resumes_from_the_held_encoder(self):
        calibrator = GazeCalibrator(self.bounds, max_step=0.1, max_command_lead=0.4)
        measured = positions()
        calibrator.begin(measured, (0.5, 0.5), 0, 0, "head")
        for tick in range(1, 12):
            calibrator.update(measured, (0.5, 0.5), tick * 0.05, tick * 0.05, "head")
        self.assertTrue(calibrator.waiting_feedback)
        self.assertEqual(calibrator.pause(0.56).targets, {})
        self.assertFalse(calibrator.waiting_feedback)
        self.assertEqual(calibrator.feedback_detail, {})
        self.assertEqual(calibrator._started_at, 0.0)
        result = calibrator.update(measured, (0.5, 0.5), 0.61, 0.61, "head")
        self.assertEqual(result.state, "probe_yaw")
        self.assertAlmostEqual(result.targets[YAW], measured[YAW] + 0.1)
        self.assertFalse(calibrator.waiting_feedback)

    def test_feedback_wait_does_not_bypass_changed_identity_or_calibrated_bounds(self):
        for case in ("identity", "bounds"):
            with self.subTest(case=case):
                calibrator = GazeCalibrator(self.bounds, max_step=0.1, max_command_lead=0.4)
                measured = positions()
                calibrator.begin(measured, (0.5, 0.5), 0, 0, "head")
                for tick in range(1, 12):
                    calibrator.update(measured, (0.5, 0.5), tick * 0.05, tick * 0.05, "head")
                self.assertTrue(calibrator.waiting_feedback)
                if case == "bounds":
                    measured[YAW] = self.bounds[YAW][1] + 0.01
                result = calibrator.update(measured, (0.5, 0.5), 0.6, 0.6,
                                           "different-head" if case == "identity" else "head")
                self.assertEqual(result.state, "aborted")
                self.assertEqual(result.targets, {})
                self.assertFalse(calibrator.waiting_feedback)

    def test_slow_quantized_motors_cross_breakaway_then_finish_both_probe_directions(self):
        matrix = np.array([[-0.02, 0.01], [0.012, 0.023]])
        cases = (
            {"lead": 0.4, "breakaway": 0.16, "quanta": (0.13, 0.13), "speed": 0.9},
            {"lead": None, "breakaway": 0.6, "quanta": (0.0774593, 0.08768084), "speed": 1.0},
            {"lead": None, "breakaway": 0.8, "quanta": (0.0774593, 0.08768084), "speed": 0.8},
        )
        for case in cases:
            with self.subTest(case=case):
                kwargs = {} if case["lead"] is None else {"max_command_lead": case["lead"]}
                calibrator = GazeCalibrator(self.bounds, max_step=0.1, **kwargs)
                plant = QuantizedGazePlant(matrix, case["quanta"], breakaway=case["breakaway"],
                                          speed=case["speed"], delay_ticks=2)
                calibrator.begin(plant.measured(), plant.center(), 0, 0, "head")
                previous_commands = {YAW: 0.0, PITCH: 0.0}
                directions, waiting_frames = {YAW: set(), PITCH: set()}, 0
                for tick in range(1, 402):
                    plant.advance(tick)
                    measured = plant.measured()
                    now = tick * 0.05
                    result = calibrator.update(measured, plant.center(), now, now, "head")
                    waiting_frames += int(calibrator.waiting_feedback)
                    for joint, target in result.targets.items():
                        delta = target - previous_commands[joint]
                        self.assertLessEqual(abs(delta), 0.1 + 1e-10)
                        self.assertLessEqual(abs(target - measured[joint]), calibrator.max_command_lead + 1e-10)
                        self.assertLessEqual(abs(target), 2.0 + 1e-10)
                        directions[joint].add(1 if delta > 0 else -1)
                        previous_commands[joint] = target
                    plant.send(result.targets, tick)
                    if result.state in {"complete", "aborted"}:
                        break
                self.assertEqual(result.state, "complete", result.reason)
                self.assertGreater(waiting_frames, 0)
                self.assertEqual(directions, {YAW: {-1, 1}, PITCH: {-1, 1}})
                np.testing.assert_allclose(result.calibration.jacobian, matrix, atol=0.0025)
                self.assertEqual(result.targets, {})
                self.assertLess(now, 20.0)

    def test_persistent_deadband_cannot_fake_measured_arrival_or_finish(self):
        plant = QuantizedGazePlant(np.eye(2) * 0.02, (0.0774593, 0.08768084),
                                  breakaway=0.6, speed=0.8, persistent_deadband=True)
        calibrator = GazeCalibrator(self.bounds, max_step=0.1)
        calibrator.begin(plant.measured(), plant.center(), 0, 0, "head")
        for tick in range(1, 402):
            plant.advance(tick)
            now = tick * 0.05
            result = calibrator.update(plant.measured(), plant.center(), now, now, "head")
            plant.send(result.targets, tick)
            if result.state in {"complete", "aborted"}:
                break
        self.assertEqual(result.state, "aborted")
        self.assertIn("Motor feedback did not catch up", result.reason)
        self.assertIn("timed out", result.reason)
        self.assertGreater(abs(plant.measured()[YAW] - 2.0), 0.25)
        self.assertIsNone(result.calibration)
        self.assertEqual(result.targets, {})

    def final_probe_platform(self):
        matrix = np.array([[-0.02, 0.01], [0.012, 0.023]])
        plant = RegisterDeadZonePlant(matrix, software_residual=0.6)
        calibrator = GazeCalibrator(self.bounds, max_step=0.1)
        calibrator.begin(plant.measured(), plant.center(), 0, 0, "head")
        for tick in range(1, 150):
            now = tick * 0.05
            plant.advance()
            result = calibrator.update(plant.measured(), plant.center(), now, now, "head")
            plant.send(result.targets)
            if (calibrator.state == "probe_yaw"
                    and abs(calibrator._command[YAW] - 2.0) < 1e-9
                    and plant.goals[YAW] == plant.origin_raw + 25 and not plant.moving[YAW]):
                break
        self.assertEqual(result.state, "probe_yaw")
        self.assertEqual(plant.present[YAW] - plant.origin_raw, 18)
        self.assertGreater(2.0 - plant.measured()[YAW], 0.6)
        return calibrator, plant, now

    def test_verified_register_platform_samples_after_settling_not_on_its_first_frame(self):
        calibrator, plant, now = self.final_probe_platform()
        for index in range(4):
            sample_at = now + (index + 1) * 0.05
            result = calibrator.update(plant.measured(), plant.center(), sample_at, sample_at, "head",
                                       motor_feedback=plant.feedback(sample_at))
            if index < 3:
                self.assertEqual(result.state, "probe_yaw")
                self.assertEqual(result.targets, {})
                self.assertTrue(calibrator.sampling_measured)
                self.assertFalse(calibrator.waiting_feedback)
                self.assertEqual(calibrator.measured_feedback_detail["goal_raw"], plant.origin_raw + 25)
                self.assertEqual(calibrator.measured_feedback_detail["present_raw"], plant.origin_raw + 18)
        self.assertEqual(result.state, "return_yaw")
        self.assertFalse(calibrator.sampling_measured)
        np.testing.assert_allclose(calibrator._columns[0], plant.matrix[:, 0], atol=1e-10)

    def test_same_hardware_goal_keeps_sampling_across_exact_arrival_threshold_jitter(self):
        calibrator, plant, now = self.final_probe_platform()
        modes = []
        for index, ticks in enumerate((22, 23, 22, 23)):
            sample_at = now + (index + 1) * 0.05
            plant.present[YAW] = plant.origin_raw + ticks
            result = calibrator.update(plant.measured(), plant.center(), sample_at, sample_at, "head",
                                       motor_feedback=plant.feedback(sample_at))
            if index < 3:
                modes.append(calibrator.sampling_measured)
                self.assertEqual(result.state, "probe_yaw")
                self.assertEqual(result.targets, {})
        self.assertEqual(modes, [True, False, True])
        self.assertEqual(result.state, "return_yaw")
        np.testing.assert_allclose(calibrator._columns[0], plant.matrix[:, 0], atol=1e-10)

    def test_threshold_jitter_without_hardware_proof_still_uses_exact_arrival(self):
        calibrator, plant, now = self.final_probe_platform()
        for index, ticks in enumerate((22, 23) * 5):
            sample_at = now + (index + 1) * 0.05
            plant.present[YAW] = plant.origin_raw + ticks
            result = calibrator.update(plant.measured(), plant.center(), sample_at, sample_at, "head")
            self.assertEqual(result.state, "probe_yaw")
            self.assertEqual(result.targets, {})
            self.assertFalse(calibrator.sampling_measured)
        self.assertEqual(calibrator._columns, [])

    def test_acknowledged_goal_does_not_bypass_encoder_or_image_sampling_stability(self):
        for unstable in ("encoder", "image"):
            with self.subTest(unstable=unstable):
                calibrator, plant, now = self.final_probe_platform()
                for index in range(10):
                    sample_at = now + (index + 1) * 0.05
                    plant.present[YAW] = plant.origin_raw + (
                        (21, 24)[index % 2] if unstable == "encoder" else (22, 23)[index % 2]
                    )
                    center = plant.center()
                    if unstable == "image":
                        center[0] += 0.012 if index % 2 == 0 else -0.012
                    result = calibrator.update(plant.measured(), center, sample_at, sample_at, "head",
                                               motor_feedback=plant.feedback(sample_at))
                    self.assertEqual(result.state, "probe_yaw")
                    self.assertEqual(result.targets, {})
                self.assertEqual(calibrator._columns, [])

    def test_moving_feedback_clears_partial_threshold_jitter_samples(self):
        calibrator, plant, now = self.final_probe_platform()
        for index, ticks in enumerate((22, 23, 22, 23, 22, 23, 22, 23)):
            sample_at = now + (index + 1) * 0.05
            plant.present[YAW] = plant.origin_raw + ticks
            proof = plant.feedback(sample_at)
            if index == 3:
                proof[YAW]["moving"] = True
            result = calibrator.update(plant.measured(), plant.center(), sample_at, sample_at, "head",
                                       motor_feedback=proof)
            if index < 7:
                self.assertEqual(result.state, "probe_yaw")
                self.assertEqual(result.targets, {})
        self.assertEqual(result.state, "return_yaw")
        np.testing.assert_allclose(calibrator._columns[0], plant.matrix[:, 0], atol=1e-10)

    def test_a_changed_hardware_goal_still_restarts_the_settling_window(self):
        calibrator, plant, now = self.final_probe_platform()
        plant.present[YAW] = plant.origin_raw + 20
        for index in range(7):
            sample_at = now + (index + 1) * 0.05
            if index == 3:
                # Both goals match the virtual endpoint within one raw tick,
                # but their distinct physical identity requires a new window.
                plant.goals[YAW] += 1
            result = calibrator.update(plant.measured(), plant.center(), sample_at, sample_at, "head",
                                       motor_feedback=plant.feedback(sample_at))
            if index < 6:
                self.assertEqual(result.state, "probe_yaw")
                self.assertEqual(result.targets, {})
        self.assertEqual(result.state, "return_yaw")

    def test_raw_quantized_platforms_finish_the_same_jacobian_in_probe_and_return(self):
        matrix = np.array([[-0.02, 0.01], [0.012, 0.023]])
        for software_residual in (0.35, 0.6):
            with self.subTest(software_residual=software_residual):
                plant = RegisterDeadZonePlant(matrix, software_residual=software_residual)
                calibrator = GazeCalibrator(self.bounds, max_step=0.1)
                calibrator.begin(plant.measured(), plant.center(), 0, 0, "head")
                measured_stages = set()
                for tick in range(1, 402):
                    now = tick * 0.05
                    plant.advance()
                    stage = calibrator.state
                    result = calibrator.update(plant.measured(), plant.center(), now, now, "head",
                                               motor_feedback=plant.feedback(now))
                    if calibrator.sampling_measured:
                        measured_stages.add(stage)
                    plant.send(result.targets)
                    if result.state in {"aborted", "complete"}:
                        break
                self.assertEqual(result.state, "complete", result.reason)
                self.assertEqual(measured_stages, {"probe_yaw", "return_yaw", "probe_pitch", "return_pitch"})
                np.testing.assert_allclose(result.calibration.jacobian, matrix, atol=1e-10)
                self.assertGreater(result.calibration.reference_positions[YAW], 0.25)
                self.assertGreater(result.calibration.reference_positions[PITCH], 0.25)
                self.assertFalse(calibrator.sampling_measured)
                self.assertEqual(result.targets, {})
                self.assertLess(now, 20.0)

    def test_successful_sampling_summaries_cover_every_stage_with_json_safe_evidence(self):
        plant = RegisterDeadZonePlant(np.array([[-0.02, 0.01], [0.012, 0.023]]), software_residual=0.6)
        calibrator = GazeCalibrator(self.bounds, max_step=0.1)
        calibrator.begin(plant.measured(), plant.center(), 0, 0, "head")
        for tick in range(1, 402):
            now = tick * 0.05
            plant.advance()
            result = calibrator.update(plant.measured(), plant.center(), now, now, "head",
                                       motor_feedback=plant.feedback(now))
            plant.send(result.targets)
            if result.state in {"aborted", "complete"}:
                break
        self.assertEqual(result.state, "complete", result.reason)
        summaries = calibrator.sampling_summaries
        self.assertEqual([item["stage"] for item in summaries],
                         ["baseline", "probe_yaw", "return_yaw", "baseline_pitch", "probe_pitch", "return_pitch"])
        self.assertTrue(all(item["accepted"] and item["result"] == "passed" for item in summaries))
        self.assertTrue(all(item["sample_count"] >= 3 for item in summaries))
        for summary in summaries:
            self.assertEqual(set(summary["positions"]), {YAW, PITCH})
            self.assertEqual(len(summary["point"]), 2)
            if summary["stage"].startswith("return_"):
                joint = summary["joint"]
                expected = (np.array(summary["baseline_point"]) + np.array(summary["column"]) *
                            (summary["return_positions"][joint] - summary["baseline_positions"][joint]))
                np.testing.assert_allclose(summary["predicted_point"], expected)
                np.testing.assert_allclose(summary["return_point"], summary["point"])
                self.assertLessEqual(summary["residual"], summary["threshold"])
                self.assertEqual(summary["threshold"], 0.025)
        self.assertEqual(json.loads(json.dumps(summaries, allow_nan=False)), summaries)

        def assert_native(value):
            self.assertIn(type(value), {dict, list, str, int, float, bool, type(None)})
            if isinstance(value, dict):
                for key, child in value.items():
                    self.assertIs(type(key), str)
                    assert_native(child)
            elif isinstance(value, list):
                for child in value:
                    assert_native(child)
        assert_native(summaries)

    def test_missing_platform_proof_retains_the_original_arrival_gate(self):
        for motor_feedback in (None, {}):
            with self.subTest(motor_feedback=motor_feedback):
                calibrator, plant, now = self.final_probe_platform()
                for tick in range(1, 9):
                    sample_at = now + tick * 0.05
                    result = calibrator.update(plant.measured(), plant.center(), sample_at, sample_at, "head",
                                               motor_feedback=motor_feedback)
                    self.assertEqual(result.state, "probe_yaw")
                    self.assertEqual(result.targets, {})
                    self.assertFalse(calibrator.sampling_measured)
                    self.assertTrue(calibrator.waiting_feedback)

    def test_untrusted_or_stale_platform_proof_cannot_sample_or_send_targets(self):
        for case in ("torque_off", "wrong_goal", "raw_mismatch", "stale", "future", "bad_resolution", "raw_boolean"):
            with self.subTest(case=case):
                calibrator, plant, now = self.final_probe_platform()
                now += 0.05
                proof = plant.feedback(now)
                evidence = proof[YAW]
                if case == "torque_off":
                    evidence["torque_enabled"] = False
                elif case == "wrong_goal":
                    evidence["goal_position"] -= 0.3
                elif case == "raw_mismatch":
                    evidence["present_raw"] -= 5
                elif case == "stale":
                    evidence["read_at"] = now - 0.3
                elif case == "future":
                    evidence["read_at"] = now + 0.03
                elif case == "bad_resolution":
                    evidence["position_resolution"] = math.nan
                else:
                    evidence["goal_raw"] = True
                result = calibrator.update(plant.measured(), plant.center(), now, now, "head", motor_feedback=proof)
                self.assertEqual(result.state, "aborted")
                self.assertEqual(result.targets, {})
                self.assertFalse(calibrator.sampling_measured)

    def test_moving_register_feedback_waits_for_a_stationary_new_sampling_window(self):
        calibrator, plant, now = self.final_probe_platform()
        for tick in range(1, 6):
            sample_at = now + tick * 0.05
            proof = plant.feedback(sample_at)
            proof[YAW]["moving"] = True
            result = calibrator.update(plant.measured(), plant.center(), sample_at, sample_at, "head",
                                       motor_feedback=proof)
            self.assertEqual(result.state, "probe_yaw")
            self.assertEqual(result.targets, {})
            self.assertFalse(calibrator.sampling_measured)
            self.assertTrue(calibrator.waiting_feedback)
        sample_at += 0.05
        result = calibrator.update(plant.measured(), plant.center(), sample_at, sample_at, "head",
                                   motor_feedback=plant.feedback(sample_at))
        self.assertEqual(result.state, "probe_yaw")
        self.assertTrue(calibrator.sampling_measured)
        self.assertEqual(result.targets, {})

    def test_verified_platform_below_seventy_percent_still_cannot_measure_a_column(self):
        calibrator, plant, now = self.final_probe_platform()
        plant.present[YAW] = plant.origin_raw + 17
        plant.dead_zone[YAW] = 8
        for tick in range(1, 7):
            sample_at = now + tick * 0.05
            result = calibrator.update(plant.measured(), plant.center(), sample_at, sample_at, "head",
                                       motor_feedback=plant.feedback(sample_at))
            if result.state == "aborted":
                break
        self.assertEqual(result.state, "aborted")
        self.assertIn("sufficient measured joint travel", result.reason)
        self.assertEqual(result.targets, {})
        self.assertIsNone(result.calibration)
        self.assertEqual(calibrator._columns, [])

    def test_zero_motion_cannot_be_disguised_as_a_verified_measured_platform(self):
        calibrator, plant, now = self.final_probe_platform()
        plant.present[YAW] = plant.origin_raw
        now += 0.05
        result = calibrator.update(plant.measured(), plant.center(), now, now, "head",
                                   motor_feedback=plant.feedback(now))
        self.assertEqual(result.state, "aborted")
        self.assertIn("feedback exceeded", result.reason)
        self.assertIsNone(result.calibration)
        self.assertEqual(result.targets, {})


if __name__ == "__main__":
    unittest.main()
