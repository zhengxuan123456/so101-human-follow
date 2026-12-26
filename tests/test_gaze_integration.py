"""Exercise the real engine/routes with a camera/encoder plant, never hardware."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from so101_human_follow.agent_actions import VisualProximity
from so101_human_follow.config import load_config
from so101_human_follow.gaze_controller import (
    GAZE_CALIBRATION_COMMAND_LEAD, GAZE_CALIBRATION_FEEDBACK_LIMIT,
    GazeCalibration, GazeCalibrationStep, ImageGazeController,
)
from so101_human_follow.pose_detector import PoseDetection, _HeadObservation, _VerifiedHeadTracker
from so101_human_follow.robot_adapter import CalibrationRangeError, preview_initial_positions
from so101_human_follow.web_app import create_app
from so101_human_follow.web_engine import ControlCommand, ControlEngine, ControlError

YAW, PITCH = "shoulder_pan.pos", "wrist_flex.pos"


class GazeIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.clock = 20.0
        self.timer = patch("so101_human_follow.web_engine.time.monotonic", side_effect=lambda: self.clock)
        self.timer.start()
        self.addCleanup(self.timer.stop)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.profile = Path(self.directory.name) / "safety_profile.json"
        self.config = load_config("config.example.json")
        self.gaze_path = self.profile.with_name("gaze_calibration.json")
        self.engine = ControlEngine(self.config, robot_allowed=True, profile_path=self.profile, gaze_path=self.gaze_path)
        self.client_id = "gaze_integration_operator"
        self.positions = preview_initial_positions()
        self.writes, self.holds = [], 0
        self.hold_joints = []
        # An inclined camera: both joints affect both image coordinates; pitch
        # has the opposite sign to the original hardcoded positive correction.
        self.matrix = np.array([[-0.025, 0.007], [0.006, 0.022]])
        self.anchor = np.array([0.67, 0.65])
        self.target_id = "face-1"

        def hold(*, joints=None):
            self.holds += 1
            self.hold_joints.append(tuple(self.positions) if joints is None else joints)
            return dict(self.positions)

        def raw_observation():
            raw = {joint: (value * 20.0 if joint == "gripper.pos" else (value + 100.0) * 10.0)
                   for joint, value in self.positions.items()}
            return {"positions": {joint: min(100.0, max(0.0 if joint == "gripper.pos" else -100.0, value))
                                   for joint, value in self.positions.items()},
                    "raw_positions": raw, "raw_limits": {joint: (0, 2000) for joint in raw},
                    "clipped_joints": tuple(joint for joint, value in raw.items() if not 0 <= value <= 2000)}

        def send(targets, active, fixed, *, before_write, verify_calibrated_raw=False, raw_guard_joints=()):
            self.assertTrue(verify_calibrated_raw)
            observation = raw_observation()
            observed = observation["positions"]
            clipped = tuple(joint for joint in set((*active, *fixed, *raw_guard_joints))
                            if joint in observation["clipped_joints"])
            if clipped:
                raise CalibrationRangeError(observation, clipped)
            if before_write(observed):
                self.writes.append({joint: float(targets[joint]) for joint in active})
                self.positions.update(self.writes[-1])
            return dict(self.positions), observed

        self.engine._robot = SimpleNamespace(
            connected=True, read_positions=lambda: dict(self.positions),
            read_calibration_observation=raw_observation,
            send_agent_targets=send, hold_current=hold, hold_raw_current=hold,
        )
        self.engine._robot_state = "CONNECTED_DISARMED"
        self.engine._calibration_fingerprint = "test-encoder-calibration"
        self.engine._safe_profile = SimpleNamespace(
            controlled_limits=dict(self.config.safety.absolute_limits), fixed_positions={},
        )
        self.engine._companion_mechanical_limits = {
            joint: ((0.0, 100.0) if joint == "gripper.pos" else (-100.0, 100.0)) for joint in self.positions
        }
        self.engine.heartbeat(self.client_id)
        self.engine._camera_owner = self.client_id
        self.engine._camera_name = self.config.camera.wrist_name
        self.engine._preview_state = "RUNNING"
        self.frame()

    def frame(self, *, missing=False):
        # Include nominal pitch compensation when expressive joints move.
        pitch = (self.positions[PITCH] + 1.05 * self.positions["shoulder_lift.pos"]
                 + 1.02 * self.positions["elbow_flex.pos"])
        center = self.anchor + self.matrix @ [self.positions[YAW], pitch]
        x, y = map(float, center)
        detection = PoseDetection(None, (), 0, "no person") if missing else PoseDetection(
            None, (), 0, "no person", head_center=(x, y), head_box=(x - 0.06, y - 0.08, x + 0.06, y + 0.08),
            head_confidence=0.85, head_source="face", head_verified=True, head_state="verified",
            head_track_id=self.target_id,
        )
        self.engine._update_tracking(detection, self.clock, captured_at=self.clock - 0.01)
        return center

    def tick(self, *, missing=False):
        self.clock += 0.06
        self.engine.heartbeat(self.client_id)
        self.frame(missing=missing)
        self.engine._hold_agent_if_pending()
        self.engine._poll_gaze_calibration(self.clock)
        self.engine._poll_companion(self.clock)

    def start(self, mode="two_axis"):
        return self.engine.request_gaze_calibration(
            client_id=self.client_id, action="start", expected_epoch=self.engine._epoch, confirmation="123",
            mode=mode,
        )

    def use_proximity(self, state):
        original = self.frame

        def frame(*args, **kwargs):
            center = original(*args, **kwargs)
            self.engine._visual_proximity = VisualProximity(state, "fake visual proximity")
            return center

        self.frame = frame
        self.frame()

    def install_feedback_plant(self, *, breakaway=0.6, locked=False, quantums=None):
        """Model goal/encoder separation, two-frame delay and breakaway friction."""
        quantums = quantums or {YAW: 0.07746, PITCH: 0.08768}
        origin = dict(self.positions)
        plant = {"goals": {}, "ages": {}, "moving": {}, "writes": []}
        original_frame = self.frame

        def frame(*args, **kwargs):
            for joint, goal in plant["goals"].items():
                plant["ages"][joint] += 1
                if locked or plant["ages"][joint] < 2:
                    continue
                quantum = quantums[joint]
                actual = self.positions[joint]
                # This is breakaway hysteresis, not a permanent steady-state
                # .8 deadband that could never satisfy the unchanged .25 arrival gate.
                if not plant["moving"].get(joint) and abs(goal - actual) + 1e-9 >= breakaway:
                    plant["moving"][joint] = True
                if plant["moving"].get(joint):
                    snapped = origin[joint] + round((goal - origin[joint]) / quantum) * quantum
                    self.positions[joint] += max(-quantum, min(quantum, snapped - actual))
                    if abs(snapped - self.positions[joint]) <= 1e-9:
                        plant["moving"][joint] = False
            return original_frame(*args, **kwargs)

        def send(targets, active, fixed, *, before_write, verify_calibrated_raw=False, raw_guard_joints=()):
            self.assertTrue(verify_calibrated_raw)
            observation = self.engine._robot.read_calibration_observation()
            observed = observation["positions"]
            clipped = tuple(joint for joint in set((*active, *fixed, *raw_guard_joints))
                            if joint in observation["clipped_joints"])
            if clipped:
                raise CalibrationRangeError(observation, clipped)
            sent = dict(observed)
            if before_write(observed):
                command = {joint: float(targets[joint]) for joint in active}
                self.writes.append(command)
                plant["writes"].append((dict(command), dict(observed)))
                for joint, target in command.items():
                    if abs(target - plant["goals"].get(joint, float("inf"))) > 1e-9:
                        plant["ages"][joint] = 0
                    plant["goals"][joint] = target
                sent.update(command)
            return sent, observed

        self.frame = frame
        self.engine._robot.send_agent_targets = send
        return plant

    def install_measured_platform_plant(
        self, *, acknowledge=True, torque_enabled=True, moving_override=None,
        provide_proof=True, deadzones=None, raw_origins=None, initial_raw=None, initial_goals=None,
    ):
        """Model permanent encoder dead zones and independent goal-register proof."""
        spans = {YAW: 2582, PITCH: 2281}
        origins = raw_origins or {YAW: 0, PITCH: 0}
        deadzones = deadzones or {YAW: 7, PITCH: 6}
        actual_raw = dict(initial_raw or {joint: origins[joint] + span // 2 for joint, span in spans.items()})
        plant = {"hardware_goals": dict(actual_raw if initial_goals is None else initial_goals),
                 "commanded": set(), "proofs": [], "probe_requests": [], "probe_reads": 0, "raw_reads": 0}
        original_frame = self.frame

        def position(joint, raw):
            return (raw - origins[joint]) * 200.0 / spans[joint] - 100.0

        def update_positions():
            for joint, raw in actual_raw.items():
                self.positions[joint] = position(joint, raw)

        def frame(*args, **kwargs):
            if torque_enabled:
                for joint, goal_raw in plant["hardware_goals"].items():
                    if joint not in plant["commanded"]:
                        continue
                    error = goal_raw - actual_raw[joint]
                    if abs(error) > deadzones[joint]:
                        actual_raw[joint] += 1 if error > 0 else -1
            update_positions()
            return original_frame(*args, **kwargs)

        def raw_observation():
            plant["raw_reads"] += 1
            raw = {joint: (int(round(value * 20.0)) if joint == "gripper.pos"
                           else int(round((value + 100.0) * 10.0)))
                   for joint, value in self.positions.items()}
            raw.update(actual_raw)
            limits = {joint: (origins.get(joint, 0), origins.get(joint, 0) + spans.get(joint, 2000))
                      for joint in self.positions}
            return {"positions": dict(self.positions), "raw_positions": raw, "raw_limits": limits,
                    "normalized_limits": {joint: (0.0, 100.0) if joint == "gripper.pos" else (-100.0, 100.0)
                                          for joint in self.positions},
                    "clipped_joints": tuple(joint for joint, value in raw.items()
                                            if not limits[joint][0] <= value <= limits[joint][1])}

        def probe_observation(*, joints=(YAW, PITCH), diagnostics=False):
            plant["probe_reads"] += 1
            observation = raw_observation()
            feedback = {}
            stage = self.engine._gaze_calibrator.state if self.engine._gaze_calibrator is not None else "idle"
            plant["probe_requests"].append((stage, joints, diagnostics))
            for joint in joints:
                goal_raw = plant["hardware_goals"][joint]
                low, high = observation["raw_limits"][joint]
                if not low <= goal_raw <= high:
                    raise RuntimeError(f"Gaze motor goal is outside calibrated raw travel: {joint}; goal_raw={goal_raw}.")
                moving = abs(goal_raw - actual_raw[joint]) > deadzones[joint]
                feedback[joint] = {
                    "goal_position": position(joint, goal_raw), "goal_raw": goal_raw,
                    "present_raw": observation["raw_positions"][joint], "torque_enabled": torque_enabled,
                    "moving": moving if moving_override is None else moving_override,
                    "position_resolution": 200.0 / spans[joint], "read_at": self.clock - 0.005,
                }
            observation["motor_feedback"] = feedback
            plant["proofs"].append((stage, dict(self.positions), feedback))
            if diagnostics:
                observation["motor_diagnostics"] = {
                    joint: {"status_raw": 0, "load_raw": 0, "current_raw": 0,
                            "read_at": self.clock, "finished_at": self.clock, "diagnostic_errors": []}
                    for joint in joints
                }
            return observation

        def send(targets, active, fixed, *, before_write, verify_calibrated_raw=False, raw_guard_joints=()):
            self.assertTrue(verify_calibrated_raw)
            observation = raw_observation()
            observed = observation["positions"]
            clipped = tuple(joint for joint in set((*active, *fixed, *raw_guard_joints))
                            if joint in observation["clipped_joints"])
            if clipped:
                raise CalibrationRangeError(observation, clipped)
            sent = dict(observed)
            if before_write(observed):
                command = {joint: float(targets[joint]) for joint in active}
                self.writes.append(command)
                if acknowledge:
                    for joint, goal in command.items():
                        plant["hardware_goals"][joint] = origins[joint] + int((goal + 100.0) * spans[joint] / 200.0)
                        plant["commanded"].add(joint)
                sent.update(command)
            return sent, observed

        old_positions = dict(self.positions)
        update_positions()
        self.anchor += self.matrix @ [old_positions[YAW] - self.positions[YAW],
                                      old_positions[PITCH] - self.positions[PITCH]]
        self.frame = frame
        self.engine._robot.read_calibration_observation = raw_observation
        self.engine._robot.send_agent_targets = send
        if provide_proof:
            self.engine._robot.read_gaze_probe_observation = probe_observation
        self.frame()
        return plant

    def install_calibration(self):
        calibration = GazeCalibration(self.matrix, self.positions, self.engine._gaze_metadata_locked())
        self.engine._gaze_calibration = calibration
        self.engine._gaze_controller = ImageGazeController(calibration)
        self.engine._gaze_state = "ready"
        return calibration

    def wait_until_probing(self):
        for _ in range(90):
            self.tick()
            if self.engine._gaze_calibrator is not None:
                return
        self.fail(self.engine._gaze_reason)

    def start_moving_probe(self):
        before = len(self.writes)
        self.start()
        self.wait_until_probing()
        for _ in range(30):
            self.tick()
            if len(self.writes) > before:
                return
        self.fail(self.engine._gaze_reason)

    def finish_calibration(self):
        self.start()
        for _ in range(300):
            self.tick()
            if self.engine._gaze_client is None:
                break
        self.assertEqual(self.engine._gaze_state, "ready", self.engine._gaze_reason)

    def test_explicit_calibration_measures_coupled_reverse_directions_and_persists(self):
        self.start()
        self.assertEqual(self.writes, [])  # HTTP request never performs servo IO.
        previous = dict(self.positions)
        for _ in range(300):
            self.tick()
            for joint in (YAW, PITCH):
                self.assertLessEqual(abs(self.positions[joint] - previous[joint]), 0.200001)
                self.assertLessEqual(abs(self.positions[joint]), 2.000001)
            previous = dict(self.positions)
            if self.engine._gaze_client is None:
                break
        self.assertEqual(self.engine._gaze_state, "ready", self.engine._gaze_reason)
        self.assertTrue(self.writes)
        self.assertTrue(all(len(write) == 1 and set(write) <= {YAW, PITCH} for write in self.writes))
        np.testing.assert_allclose(self.engine._gaze_calibration.jacobian, self.matrix, atol=1e-8)
        stored = json.loads((self.profile.parent / "gaze_calibration.json").read_text(encoding="utf-8"))
        self.assertEqual(stored["metadata"]["calibration_fingerprint"], "test-encoder-calibration")
        loaded = ControlEngine(self.config, robot_allowed=True, profile_path=self.profile, gaze_path=self.gaze_path)
        np.testing.assert_allclose(loaded._gaze_calibration.jacobian, self.matrix)
        self.assertIsNone(loaded._gaze_client)
        self.assertIsNone(loaded._companion_client)

    def test_calibrated_companion_centers_a_coupled_camera_with_body_motion(self):
        self.finish_calibration()
        self.tick()  # finish the pending hold first
        initial_error = float(np.linalg.norm(self.frame() - 0.5))
        self.engine.set_companion(client_id=self.client_id, enabled=True, allow_unoccupied_idle=False,
                                  expected_epoch=self.engine._epoch)
        for _ in range(190):
            self.tick()
        final_error = float(np.linalg.norm(self.frame() - 0.5))
        self.assertLess(final_error, initial_error * 0.45, self.engine._gaze_reason)
        self.assertTrue(self.engine._gaze_ready_locked(), self.engine._gaze_reason)

    def test_long_loss_or_target_change_aborts_without_blind_return(self):
        for change in ("loss", "identity"):
            with self.subTest(change=change):
                self.target_id = "face-1"
                self.frame()
                self.start()
                self.wait_until_probing()
                for _ in range(8):
                    self.tick()
                before = len(self.writes)
                if change == "identity":
                    self.target_id = "face-2"
                self.tick(missing=change == "loss")
                if change == "loss":
                    self.assertEqual(self.engine._gaze_phase, "waiting_frame")
                    for _ in range(20):
                        self.tick(missing=True)
                self.assertIsNone(self.engine._gaze_client)
                self.assertEqual(len(self.writes), before)
                self.assertFalse(self.engine._gaze_ready_locked())
                self.engine._hold_agent_if_pending()

    def test_stop_event_is_not_cleared_by_calibration_tick(self):
        self.start()
        self.wait_until_probing()
        for _ in range(8):
            self.tick()
        before = len(self.writes)
        self.engine._motion_stop.set()  # STOP may be waiting for the send lock.
        self.tick()
        self.assertIsNone(self.engine._gaze_client)
        self.assertEqual(len(self.writes), before)

    def test_operator_stop_and_lease_loss_cancel_calibration(self):
        self.start()
        self.wait_until_probing()
        self.engine.disarm("test STOP")
        self.assertIsNone(self.engine._gaze_client)
        self.assertTrue(self.engine._motion_stop.is_set())
        self.engine._hold_agent_if_pending()
        self.frame()
        self.start()
        self.tick()
        self.clock += 2.1
        self.engine._lease_watchdog(self.clock)
        self.assertIsNone(self.engine._gaze_client)

    def test_recalibration_invalidates_old_disk_data_before_probing(self):
        calibration = self.install_calibration()
        self.engine._save_gaze_calibration(calibration)
        self.start()
        self.wait_until_probing()
        self.engine.request_gaze_calibration(client_id=self.client_id, action="cancel", expected_epoch=None)
        loaded = ControlEngine(self.config, robot_allowed=True, profile_path=self.profile, gaze_path=self.gaze_path)
        self.assertIsNone(loaded._gaze_calibration)

    def test_camera_changes_or_fault_require_recalibration(self):
        self.install_calibration()
        self.assertTrue(self.engine._gaze_ready_locked())
        self.engine._camera_name = "another physical camera"
        self.assertFalse(self.engine._gaze_ready_locked())
        self.engine._camera_name = self.config.camera.wrist_name
        self.engine._gaze_state = "fault"
        with self.engine._frame_condition:
            self.engine._clear_camera_tracking_locked("camera disconnected")
        self.assertEqual(self.engine._gaze_state, "fault")
        self.assertFalse(self.engine._gaze_ready_locked())

    def test_uncalibrated_companion_never_guesses_motor_signs(self):
        with self.assertRaises(ControlError):
            self.engine.set_companion(client_id=self.client_id, enabled=True, allow_unoccupied_idle=True,
                                      expected_epoch=self.engine._epoch)
        self.assertEqual(self.writes, [])

    def test_other_motor_commands_are_blocked_during_calibration(self):
        self.start()
        with self.assertRaises(ControlError):
            self.engine._execute_command(ControlCommand("agent_plan_start", {}, self.client_id))
        self.assertEqual(self.writes, [])

    def test_api_validation_and_cancel_invalidates_older_start_epoch(self):
        app = create_app(self.engine, control_token="gaze-test-token")
        app.config.update(TESTING=True)
        client = app.test_client()
        client.get("/")
        headers = {"X-Client-Id": self.client_id, "Origin": "http://localhost"}
        old_epoch = self.engine._epoch
        for payload in ([], {}, {"action": []}, {"action": "start", "expected_epoch": True}):
            response = client.post("/api/gaze/calibrate", json=payload, headers=headers)
            self.assertEqual(response.status_code, 400)
        response = client.post("/api/gaze/calibrate", json={"action": "cancel"}, headers=headers)
        self.assertEqual(response.status_code, 200)
        response = client.post("/api/gaze/calibrate", json={"action": "start", "expected_epoch": old_epoch,
                               "confirmation": "123"}, headers=headers)
        self.assertEqual(response.status_code, 409)
        self.assertEqual(self.writes, [])

    def test_frame_expiring_during_serial_io_cannot_write_a_head_correction(self):
        self.install_calibration()
        self.engine.set_companion(client_id=self.client_id, enabled=True, allow_unoccupied_idle=False,
                                  expected_epoch=self.engine._epoch)
        original = self.engine._robot.send_agent_targets
        def delayed_send(*args, **kwargs):
            self.clock += 0.26
            return original(*args, **kwargs)
        self.engine._robot.send_agent_targets = delayed_send
        for _ in range(20):
            self.tick()
        self.assertEqual(self.writes, [])

    def test_search_times_out_and_cannot_restart_without_new_target_or_request(self):
        self.install_calibration()
        self.engine.set_companion(client_id=self.client_id, enabled=True, allow_unoccupied_idle=True,
                                  allow_vertical_search=True, expected_epoch=self.engine._epoch)
        for _ in range(150):
            self.tick(missing=True)
        before = len(self.writes)
        self.assertEqual(self.engine._companion_state, "search_timeout")
        for _ in range(15):
            self.tick(missing=True)
        self.assertEqual(len(self.writes), before)

    def test_click_starts_countdown_without_face_or_motor_goals(self):
        self.frame(missing=True)
        result = self.start()
        self.assertTrue(result["gaze"]["calibrating"])
        self.assertTrue(result["gaze"]["preparing"])
        self.assertEqual(result["gaze"]["countdown_remaining"], 3)
        for _ in range(65):
            self.tick(missing=True)
        self.assertEqual(self.engine._gaze_phase, "waiting_face")
        self.assertEqual(self.writes, [])
        self.assertEqual(self.holds, 0)
        for _ in range(30):
            self.tick()
        self.assertFalse(self.engine._gaze_preparing)
        self.assertTrue(self.writes)

    def test_waiting_can_be_cancelled_without_writing_a_hold_or_invalidating_saved_data(self):
        calibration = self.install_calibration()
        self.engine._save_gaze_calibration(calibration)
        self.start()
        for _ in range(5):
            self.tick(missing=True)
        self.engine.request_gaze_calibration(client_id=self.client_id, action="cancel", expected_epoch=None)
        self.engine._hold_agent_if_pending()
        self.assertFalse(self.engine._agent_hold_pending)
        self.assertEqual(self.writes, [])
        self.assertEqual(self.holds, 0)
        self.assertIsNotNone(GazeCalibration.from_dict(json.loads(self.gaze_path.read_text(encoding="utf-8"))))

    def test_chosen_comfortable_pose_can_start_outside_human_mimic_envelope(self):
        self.positions[YAW] = -81.77
        self.anchor -= self.matrix @ [self.positions[YAW], self.positions[PITCH]]
        self.frame()
        self.finish_calibration()
        self.assertAlmostEqual(self.engine._gaze_calibration.reference_positions[YAW], -81.77)
        self.assertEqual(self.engine.agent_joint_limits()[YAW], (-70.0, 70.0))
        self.assertEqual(self.engine.companion_joint_limits()[YAW], (-100.0, 100.0))
        for write in self.writes:
            if YAW in write:
                self.assertTrue(-95.0 <= write[YAW] <= -61.77)

    def test_actual_mechanical_boundary_does_not_send_any_goal_while_waiting(self):
        self.positions[YAW] = -101.0
        self.anchor -= self.matrix @ [self.positions[YAW], self.positions[PITCH]]
        self.frame()
        self.start()
        for _ in range(75):
            self.tick()
        self.assertEqual(self.engine._gaze_phase, "calibration_range_mismatch")
        self.assertIsNone(self.engine._gaze_calibrator)
        self.assertEqual(self.writes, [])
        self.assertEqual(self.positions[YAW], -101.0)
        self.assertEqual(self.holds, 0)

    def test_waiting_allows_owner_connection_but_blocks_other_motion(self):
        robot = self.engine._robot
        self.engine._robot = None
        self.start()
        for _ in range(60):
            self.tick()
        self.assertEqual(self.engine._gaze_phase, "waiting_robot")
        with patch.object(self.engine, "_connect_robot", return_value={"ok": True}) as connect:
            self.engine._execute_command(ControlCommand("connect", {"confirmation": "123"}, self.client_id))
            connect.assert_called_once()
        with self.assertRaises(ControlError):
            self.engine._execute_command(ControlCommand("arm", {}, self.client_id))
        self.engine._robot = robot
        for _ in range(25):
            self.tick()
        self.assertFalse(self.engine._gaze_preparing)

    def test_preparation_timeout_never_starts_powered_motion(self):
        calibration = self.install_calibration()
        self.engine._save_gaze_calibration(calibration)
        saved = self.gaze_path.read_text(encoding="utf-8")
        self.start()
        for _ in range(65):
            self.tick(missing=True)
        self.assertEqual(self.engine._gaze_phase, "waiting_face")
        last_reason = self.engine._gaze_reason
        last_detail = self.engine._gaze_preparation_detail
        self.clock += 64.0
        # Model status heartbeats continuing while the control worker is busy.
        # Otherwise the fixture would test lease expiry instead of this deadline.
        self.engine._operator_heartbeat = self.clock
        with self.assertLogs("so101_human_follow.control", level="WARNING") as messages:
            self.tick(missing=True)
        self.assertIsNone(self.engine._gaze_client)
        self.assertEqual(self.engine._gaze_phase, "preparation_timeout")
        self.assertEqual(self.engine._gaze_fault_code, "preparation_timeout")
        self.assertIn(last_reason, self.engine._gaze_reason)
        self.assertEqual(self.engine._gaze_preparation_detail, last_detail)
        self.assertIn("gaze preparation timed out | phase=waiting_face", messages.output[0])
        self.assertIn(last_reason, messages.output[0])
        self.assertEqual(self.writes, [])
        self.assertEqual(self.holds, 0)
        self.assertFalse(self.engine._agent_hold_pending)
        self.assertEqual(self.gaze_path.read_text(encoding="utf-8"), saved)

    def test_preparation_logs_phase_changes_without_repeating_wait_ticks(self):
        robot = self.engine._robot
        self.engine._robot = None
        with self.assertLogs("so101_human_follow.control", level="INFO") as messages:
            self.start()
            for _ in range(90):
                self.tick(missing=True)
            self.engine._robot = robot
            for _ in range(12):
                self.tick(missing=True)
        entries = [record.getMessage() for record in messages.records]
        self.assertEqual(sum("gaze calibration requested" in entry for entry in entries), 1)
        for phase in ("countdown", "waiting_robot", "waiting_face"):
            self.assertEqual(sum(f"gaze preparation phase | phase={phase} " in entry for entry in entries), 1)
        self.assertEqual(self.writes, [])
        self.assertEqual(self.holds, 0)

    def test_unverified_face_wait_reports_its_guard_without_motion(self):
        self.start()
        with self.assertLogs("so101_human_follow.control", level="INFO") as messages:
            for _ in range(75):
                self.clock += 0.06
                self.engine.heartbeat(self.client_id)
                self.frame()
                self.engine._detection = replace(self.engine._detection, head_verified=False)
                self.engine._poll_gaze_calibration(self.clock)
        self.assertEqual(self.engine._gaze_phase, "waiting_face")
        self.assertIn("人脸复核", self.engine._gaze_preparation_detail)
        entries = [entry for entry in messages.output if "cause=face_unverified" in entry]
        self.assertEqual(len(entries), 1)
        self.assertEqual(self.writes, [])
        self.assertEqual(self.holds, 0)

    def test_stale_face_frame_wait_reports_its_guard_without_motion(self):
        self.start()
        with self.assertLogs("so101_human_follow.control", level="INFO") as messages:
            for _ in range(75):
                self.clock += 0.06
                self.engine.heartbeat(self.client_id)
                self.frame()
                # Still a running camera, but too old for the stricter gaze gate.
                self.engine._companion_frame_at = self.clock - 0.30
                self.engine._poll_gaze_calibration(self.clock)
        self.assertEqual(self.engine._gaze_phase, "waiting_face")
        self.assertIn("画面更新较慢", self.engine._gaze_preparation_detail)
        entries = [entry for entry in messages.output if "cause=frame_stale" in entry]
        self.assertEqual(len(entries), 1)
        self.assertEqual(self.writes, [])
        self.assertEqual(self.holds, 0)

    def test_slow_proximity_allows_bounded_gaze_calibration(self):
        self.use_proximity("SLOW")
        self.assertTrue(self.engine._gaze_status_locked()["face_ready"])
        self.start()
        previous = dict(self.positions)
        for _ in range(300):
            self.tick()
            for joint in (YAW, PITCH):
                self.assertLessEqual(abs(self.positions[joint] - previous[joint]), 0.100001)
                self.assertLessEqual(abs(self.positions[joint]), 2.000001)
            previous = dict(self.positions)
            if self.engine._gaze_client is None:
                break
        self.assertEqual(self.engine._gaze_state, "ready", self.engine._gaze_reason)
        self.assertTrue(self.writes)
        self.assertTrue(all(len(write) == 1 and set(write) <= {YAW, PITCH} for write in self.writes))
        np.testing.assert_allclose(self.engine._gaze_calibration.jacobian, self.matrix, atol=1e-8)

    def test_face_visibility_does_not_allow_too_close_or_unknown_probes(self):
        for state in ("TOO_CLOSE", "UNKNOWN"):
            with self.subTest(proximity=state):
                self.use_proximity(state)
                self.start()
                for _ in range(90):
                    self.tick()
                status = self.engine._gaze_status_locked()
                self.assertTrue(status["face_ready"])
                self.assertEqual(status["phase"], "waiting_distance")
                self.assertIsNone(self.engine._gaze_target_locked(self.clock, self.client_id))
                self.assertEqual(self.writes, [])
                self.assertEqual(self.holds, 0)
                self.engine.request_gaze_calibration(client_id=self.client_id, action="cancel", expected_epoch=None)

    def test_face_visibility_and_capture_latency_survive_a_raw_range_fault(self):
        self.use_proximity("SLOW")
        self.engine._gaze_phase = "calibration_range_mismatch"
        self.engine._gaze_state = "fault"
        self.engine._gaze_fault_code = "raw_outside_calibration"
        self.clock += 0.12
        status = self.engine._gaze_status_locked()
        self.assertTrue(status["face_ready"])
        self.assertAlmostEqual(status["capture_age_s"], 0.13)
        self.assertAlmostEqual(status["processing_latency_s"], 0.01)
        self.assertEqual(status["diagnostics"]["fault_code"], "raw_outside_calibration")

    def test_preparation_raw_read_crossing_frame_age_waits_without_read_fault(self):
        self.start()
        for _ in range(65):
            self.tick(missing=True)
        original = self.engine._robot.read_calibration_observation
        reads = []

        def delayed_read():
            observation = original()
            reads.append(True)
            self.clock += 0.241
            return observation

        self.engine._robot.read_calibration_observation = delayed_read
        self.clock += 0.2
        self.tick()
        self.assertTrue(reads)
        self.assertEqual(self.engine._gaze_phase, "waiting_face")
        self.assertIsNotNone(self.engine._gaze_client)
        self.assertIsNone(self.engine._gaze_fault_code)
        self.assertIn("画面更新较慢", self.engine._gaze_preparation_detail)
        self.assertEqual(self.writes, [])

    def test_probe_raw_read_expiring_frame_cannot_issue_a_goal(self):
        self.start()
        self.wait_until_probing()
        original = self.engine._robot.read_calibration_observation

        def delayed_read():
            observation = original()
            self.clock += 0.30
            return observation

        self.engine._robot.read_calibration_observation = delayed_read
        self.tick()
        self.assertIsNotNone(self.engine._gaze_client)
        self.assertEqual(self.engine._gaze_phase, "waiting_frame")
        self.assertIsNone(self.engine._gaze_fault_code)
        self.assertEqual(self.writes, [])

    def test_probe_uses_new_fresh_capture_published_during_raw_read(self):
        self.start()
        self.wait_until_probing()
        calibrator = self.engine._gaze_calibrator
        original = self.engine._robot.read_calibration_observation

        def delayed_read_with_new_frame():
            observation = original()
            self.clock += 0.30
            self.frame()
            return observation

        self.engine._robot.read_calibration_observation = delayed_read_with_new_frame
        self.tick()
        self.assertIs(self.engine._gaze_calibrator, calibrator)
        self.assertIsNotNone(self.engine._gaze_client)
        self.assertAlmostEqual(calibrator._last_frame, self.engine._companion_frame_at)
        self.assertIsNone(self.engine._gaze_fault_code)

    def test_probe_calculation_frame_expiring_before_write_is_not_replaced_by_newer_frame(self):
        self.start()
        self.wait_until_probing()
        original = self.engine._robot.send_agent_targets

        def delayed_send_with_new_frame(*args, **kwargs):
            self.clock += 0.26
            self.frame()
            return original(*args, **kwargs)

        self.engine._robot.send_agent_targets = delayed_send_with_new_frame
        for _ in range(30):
            self.tick()
            if self.engine._gaze_phase == "waiting_frame":
                break
        self.assertIsNotNone(self.engine._gaze_client)
        self.assertEqual(self.engine._gaze_phase, "waiting_frame")
        self.assertTrue(self.engine._gaze_calibrator.paused)
        self.assertTrue(self.engine._gaze_status_locked()["face_ready"])
        self.assertEqual(self.writes, [])
        self.assertEqual(self.holds, 0)
        pause_at = self.engine._gaze_pause_started_at
        self.engine._robot.send_agent_targets = original
        self.clock += 0.06
        self.engine.heartbeat(self.client_id)
        self.engine._poll_gaze_calibration(self.clock)
        self.assertEqual(self.engine._gaze_pause_started_at, pause_at)
        self.assertEqual(self.writes, [])
        self.tick()
        self.assertIsNone(self.engine._gaze_pause_started_at)

    def test_probe_rechecks_proximity_immediately_before_write(self):
        for state in ("TOO_CLOSE", "UNKNOWN"):
            with self.subTest(proximity=state):
                self.use_proximity("SAFE")
                self.start()
                self.wait_until_probing()
                original = self.engine._robot.send_agent_targets

                def blocked_send(*args, **kwargs):
                    self.engine._visual_proximity = VisualProximity(state, "changed before write")
                    return original(*args, **kwargs)

                with patch.object(self.engine._robot, "send_agent_targets", side_effect=blocked_send):
                    for _ in range(30):
                        self.tick()
                        if self.engine._gaze_client is None:
                            break
                self.assertIsNone(self.engine._gaze_client)
                self.assertEqual(self.engine._gaze_fault_code, f"proximity_{state.casefold()}")
                self.assertEqual(self.writes, [])

    def test_invalidation_disk_delay_cannot_hide_stale_capture_before_begin(self):
        self.start()
        for _ in range(90):
            self.tick()
            if not self.engine._gaze_preparing:
                break
        original = self.engine._save_gaze_calibration

        def delayed_save(calibration):
            original(calibration)
            self.clock += 0.30

        with patch.object(self.engine, "_save_gaze_calibration", side_effect=delayed_save):
            self.tick()
        self.assertIsNotNone(self.engine._gaze_client)
        self.assertIsNone(self.engine._gaze_calibrator)
        self.assertEqual(self.engine._gaze_phase, "waiting_frame")
        self.assertEqual(self.writes, [])
        self.tick()
        self.assertIsNotNone(self.engine._gaze_calibrator)

    def test_slow_raw_read_crossing_preparation_deadline_never_starts_probe(self):
        self.start()
        for _ in range(65):
            self.tick(missing=True)
        original = self.engine._robot.read_calibration_observation

        def slow_read():
            observation = original()
            self.clock += 64.0
            # The browser can continue heartbeating independently of serial I/O.
            self.engine._operator_heartbeat = self.clock
            self.frame()
            return observation

        self.engine._robot.read_calibration_observation = slow_read
        with self.assertLogs("so101_human_follow.control", level="WARNING") as messages:
            self.tick()
        self.assertEqual(self.engine._gaze_phase, "preparation_timeout")
        self.assertIsNone(self.engine._gaze_client)
        self.assertIsNone(self.engine._gaze_calibrator)
        self.assertIn("gaze preparation timed out", messages.output[0])
        self.assertEqual(self.writes, [])
        self.assertEqual(self.holds, 0)
        self.assertFalse(self.gaze_path.exists())

    def test_stale_probe_holds_once_and_resumes_same_session_on_new_capture(self):
        self.start_moving_probe()
        calibrator, epoch, stop_sequence = self.engine._gaze_calibrator, self.engine._epoch, self.engine._stop_sequence
        started = calibrator._started_at
        writes = len(self.writes)
        self.clock += 0.30
        self.engine.heartbeat(self.client_id)
        self.engine._poll_gaze_calibration(self.clock)
        self.assertEqual(self.engine._gaze_phase, "waiting_frame")
        self.assertTrue(self.engine._agent_raw_hold_pending)
        self.assertFalse(self.engine._motion_stop.is_set())
        pause_at = self.engine._gaze_pause_started_at
        for _ in range(3):
            self.clock += 0.10
            self.engine.heartbeat(self.client_id)
            self.engine._hold_agent_if_pending()
            self.engine._poll_gaze_calibration(self.clock)
        self.assertEqual(self.holds, 1)
        self.assertEqual(len(self.writes), writes)
        self.assertEqual(self.engine._gaze_pause_started_at, pause_at)
        self.assertEqual(self.engine._epoch, epoch)
        self.assertEqual(self.engine._stop_sequence, stop_sequence)
        self.assertEqual(calibrator._started_at, started)
        self.tick()
        self.assertIs(self.engine._gaze_calibrator, calibrator)
        self.assertIsNone(self.engine._gaze_pause_started_at)
        self.assertFalse(calibrator.paused)
        for _ in range(300):
            self.tick()
            if self.engine._gaze_client is None:
                break
        self.assertEqual(self.engine._gaze_state, "ready", self.engine._gaze_reason)
        np.testing.assert_allclose(self.engine._gaze_calibration.jacobian, self.matrix, atol=1e-8)

    def test_stale_frame_wait_times_out_after_one_second_without_repeated_hold(self):
        self.start_moving_probe()
        writes = len(self.writes)
        self.clock += 0.30
        self.engine.heartbeat(self.client_id)
        self.engine._poll_gaze_calibration(self.clock)
        for _ in range(12):
            self.clock += 0.10
            self.engine.heartbeat(self.client_id)
            self.engine._hold_agent_if_pending()
            self.engine._poll_gaze_calibration(self.clock)
        self.assertIsNone(self.engine._gaze_client)
        self.assertEqual(self.engine._gaze_fault_code, "frame_wait_timeout")
        self.assertEqual(self.holds, 1)
        self.assertEqual(len(self.writes), writes)

    def test_fresh_frame_cannot_resume_a_probe_before_the_queued_hold_is_consumed(self):
        self.start_moving_probe()
        writes = len(self.writes)
        self.tick(missing=True)
        self.clock += 0.06
        self.engine.heartbeat(self.client_id)
        self.frame()
        self.engine._poll_gaze_calibration(self.clock)
        self.assertEqual(self.engine._gaze_phase, "waiting_frame")
        self.assertTrue(self.engine._agent_hold_pending)
        self.assertEqual(self.holds, 0)
        self.assertEqual(len(self.writes), writes)

    def test_too_close_or_unknown_with_a_visible_face_aborts_during_pause(self):
        for state in ("TOO_CLOSE", "UNKNOWN"):
            with self.subTest(proximity=state):
                self.use_proximity("SAFE")
                self.start_moving_probe()
                writes = len(self.writes)
                self.tick(missing=True)
                self.use_proximity(state)
                self.tick()
                self.assertIsNone(self.engine._gaze_client)
                self.assertEqual(self.engine._gaze_fault_code, f"proximity_{state.casefold()}")
                self.assertEqual(len(self.writes), writes)

    def test_stop_during_frame_pause_cancels_instead_of_resuming(self):
        self.start_moving_probe()
        writes = len(self.writes)
        self.tick(missing=True)
        self.engine.disarm("test STOP during pause")
        self.tick()
        self.assertIsNone(self.engine._gaze_client)
        self.assertIsNone(self.engine._gaze_pause_started_at)
        self.assertTrue(self.engine._motion_stop.is_set())
        self.assertEqual(len(self.writes), writes)

    def test_frame_pause_does_not_extend_the_twenty_second_calibration_deadline(self):
        self.start_moving_probe()
        calibrator = self.engine._gaze_calibrator
        writes = len(self.writes)
        self.clock = calibrator._started_at + 19.8
        self.engine._operator_heartbeat = self.clock
        self.engine._poll_gaze_calibration(self.clock)
        self.assertEqual(self.engine._gaze_phase, "waiting_frame")
        self.clock += 0.30
        self.engine.heartbeat(self.client_id)
        self.engine._hold_agent_if_pending()
        self.engine._poll_gaze_calibration(self.clock)
        self.assertIsNone(self.engine._gaze_client)
        self.assertEqual(self.engine._gaze_fault_code, "calibration_timeout")
        self.assertEqual(len(self.writes), writes)

    def test_short_face_loss_waits_for_reverification_and_the_original_track(self):
        self.start_moving_probe()
        calibrator, epoch = self.engine._gaze_calibrator, self.engine._epoch
        writes = len(self.writes)
        self.tick(missing=True)
        self.assertEqual(self.engine._gaze_phase, "waiting_frame")
        self.assertEqual(self.engine._visual_proximity.state, "UNKNOWN")
        self.clock += 0.06
        self.engine.heartbeat(self.client_id)
        self.frame()
        self.engine._detection = replace(self.engine._detection, head_verified=False, head_state="confirming",
                                         head_center=None, head_box=None)
        self.engine._visual_proximity = VisualProximity("UNKNOWN", "awaiting re-verification")
        self.engine._hold_agent_if_pending()
        self.engine._poll_gaze_calibration(self.clock)
        self.assertEqual(self.engine._gaze_phase, "waiting_frame")
        self.assertEqual(len(self.writes), writes)
        self.tick()
        self.assertIs(self.engine._gaze_calibrator, calibrator)
        self.assertEqual(self.engine._epoch, epoch)
        self.assertIsNone(self.engine._gaze_pause_started_at)
        self.assertFalse(calibrator.paused)

    def test_new_identity_during_face_wait_aborts_without_a_probe(self):
        self.start_moving_probe()
        writes = len(self.writes)
        self.tick(missing=True)
        self.target_id = "face-2"
        self.tick()
        self.assertIsNone(self.engine._gaze_client)
        self.assertEqual(self.engine._gaze_fault_code, "target_changed")
        self.assertEqual(len(self.writes), writes)

    def test_provisional_different_face_id_waits_without_probe_then_original_can_resume(self):
        self.start_moving_probe()
        calibrator, epoch = self.engine._gaze_calibrator, self.engine._epoch
        writes = len(self.writes)
        self.clock += 0.06
        self.engine.heartbeat(self.client_id)
        self.frame()
        self.engine._detection = replace(self.engine._detection, head_track_id="provisional-face",
                                         head_verified=False, head_state="confirming",
                                         head_center=None, head_box=None)
        self.engine._visual_proximity = VisualProximity("UNKNOWN", "awaiting re-verification")
        self.engine._poll_gaze_calibration(self.clock)
        self.assertEqual(self.engine._gaze_phase, "waiting_frame")
        self.assertIs(self.engine._gaze_calibrator, calibrator)
        self.assertEqual(self.engine._epoch, epoch)
        self.assertEqual(len(self.writes), writes)
        self.tick()
        self.assertIs(self.engine._gaze_calibrator, calibrator)
        self.assertIsNone(self.engine._gaze_pause_started_at)

    def test_provisional_different_face_id_still_aborts_when_verified_as_new_target(self):
        self.start_moving_probe()
        writes = len(self.writes)
        self.clock += 0.06
        self.engine.heartbeat(self.client_id)
        self.frame()
        self.engine._detection = replace(self.engine._detection, head_track_id="face-2",
                                         head_verified=False, head_state="confirming",
                                         head_center=None, head_box=None)
        self.engine._visual_proximity = VisualProximity("UNKNOWN", "awaiting re-verification")
        self.engine._poll_gaze_calibration(self.clock)
        self.assertEqual(self.engine._gaze_phase, "waiting_frame")
        self.target_id = "face-2"
        self.tick()
        self.assertIsNone(self.engine._gaze_client)
        self.assertEqual(self.engine._gaze_fault_code, "target_changed")
        self.assertEqual(len(self.writes), writes)

    def test_real_tracker_reverification_miss_holds_then_finishes_same_face_calibration(self):
        self.start_moving_probe()
        calibrator, epoch = self.engine._gaze_calibrator, self.engine._epoch
        accepted = [True]
        tracker = _VerifiedHeadTracker(SimpleNamespace(verify=lambda *_: accepted[0], close=lambda: None))
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        detection = self.engine._detection
        candidate = _HeadObservation(detection.head_center, detection.head_box, 0.85, "face")
        for at in (self.clock - 0.26, self.clock - 0.18, self.clock - 0.10):
            verified = tracker.update(frame, candidate, at)
        self.assertTrue(verified.verified)
        self.assertEqual(verified.track_id, self.target_id)
        original_frame = self.frame

        def tracked_frame(*args, **kwargs):
            center = original_frame(*args, **kwargs)
            detection = self.engine._detection
            observed = tracker.update(frame, _HeadObservation(
                detection.head_center, detection.head_box, 0.85, "face"), self.clock)
            self.engine._detection = replace(detection, head_center=observed.center, head_box=observed.box,
                                             head_track_id=observed.track_id, head_verified=observed.verified,
                                             head_state=observed.state)
            if not observed.verified:
                self.engine._visual_proximity = VisualProximity("UNKNOWN", "awaiting re-verification")
            return center

        self.frame = tracked_frame
        writes = len(self.writes)
        accepted[0] = False
        self.tick()
        self.assertEqual(self.engine._gaze_phase, "waiting_frame")
        self.assertEqual(len(self.writes), writes)
        accepted[0] = True
        for _ in range(2):
            self.tick()
            self.assertEqual(self.engine._gaze_phase, "waiting_frame")
            self.assertEqual(len(self.writes), writes)
        self.tick()
        self.assertIs(self.engine._gaze_calibrator, calibrator)
        self.assertEqual(self.engine._epoch, epoch)
        self.assertEqual(self.engine._detection.head_track_id, self.target_id)
        self.assertIsNone(self.engine._gaze_pause_started_at)
        for _ in range(350):
            self.tick()
            if self.engine._gaze_client is None:
                break
        self.assertEqual(self.engine._gaze_state, "ready", self.engine._gaze_reason)
        self.assertTrue(self.engine._gaze_status_locked()["calibrated"])

    def test_pause_still_checks_raw_positions_and_does_not_resume_outside_calibration(self):
        self.start_moving_probe()
        writes = len(self.writes)
        self.tick(missing=True)
        self.positions[PITCH] = -101.0
        self.anchor = np.array([0.67, 0.65]) - self.matrix @ [self.positions[YAW], self.positions[PITCH]]
        self.tick(missing=True)
        self.assertIsNone(self.engine._gaze_client)
        self.assertEqual(self.engine._gaze_fault_code, "raw_outside_calibration")
        self.assertEqual(len(self.writes), writes)

    def test_failed_pause_hold_prevents_recovery_even_when_a_new_frame_arrives(self):
        self.start_moving_probe()
        writes = len(self.writes)
        self.tick(missing=True)
        with patch.object(self.engine._robot, "hold_raw_current", side_effect=OSError("hold failed")):
            self.tick()
        self.assertIsNone(self.engine._gaze_client)
        self.assertIn("hold failed", self.engine._error)
        self.assertEqual(len(self.writes), writes)

    def test_feedback_jump_above_the_soft_limit_is_rejected_at_the_second_raw_read(self):
        self.start()
        self.wait_until_probing()
        original = self.engine._robot.send_agent_targets

        def lagged_send(targets, *args, **kwargs):
            self.positions[YAW] = targets[YAW] - (GAZE_CALIBRATION_FEEDBACK_LIMIT + 0.10)
            return original(targets, *args, **kwargs)

        with patch.object(self.engine._robot, "send_agent_targets", side_effect=lagged_send), self.assertLogs(
                "so101_human_follow.control", level="WARNING") as messages:
            for _ in range(30):
                self.tick()
                if self.engine._gaze_client is None:
                    break
        self.assertIsNone(self.engine._gaze_client)
        self.assertEqual(self.writes, [])
        self.assertIn("底座", self.engine._gaze_reason)
        self.assertIn("偏差 1.350 超出 1.25", self.engine._gaze_reason)
        detail = " ".join(messages.output)
        for expected in ("gaze calibration feedback rejected", f"joint={YAW}", "current=", "target=",
                          "low=-100.000000", "high=100.000000", "diff=1.350000", "limit=1.250000"):
            self.assertIn(expected, detail)

    def test_second_raw_feedback_difference_point758_is_within_the_expanded_soft_limit(self):
        self.start()
        self.wait_until_probing()
        original = self.engine._robot.send_agent_targets

        def delayed_feedback(targets, *args, **kwargs):
            self.positions[YAW] = targets[YAW] - 0.758
            return original(targets, *args, **kwargs)

        with patch.object(self.engine._robot, "send_agent_targets", side_effect=delayed_feedback):
            for _ in range(30):
                self.tick()
                if self.writes:
                    break
        self.assertTrue(self.writes)
        self.assertIsNotNone(self.engine._gaze_client)
        self.assertIsNone(self.engine._gaze_fault_code)

    def check_delayed_breakaway_calibration(self, breakaway):
        origin = dict(self.positions)
        plant = self.install_feedback_plant(breakaway=breakaway)
        self.start()
        waited, started = 0, None
        epoch = self.engine._epoch
        with self.assertLogs("so101_human_follow.control", level="INFO") as messages:
            for _ in range(400):
                before = len(self.writes)
                self.tick()
                if self.engine._gaze_calibrator is not None and started is None:
                    started = self.engine._gaze_calibrator._started_at
                if self.engine._gaze_phase == "waiting_feedback":
                    waited += 1
                    self.assertEqual(len(self.writes), before)
                    self.assertEqual(self.engine._epoch, epoch)
                    self.assertFalse(self.engine._agent_hold_pending)
                    self.assertFalse(self.engine._motion_stop.is_set())
                    self.assertTrue(self.engine._gaze_status_locked()["waiting_feedback"])
                if self.engine._gaze_client is None:
                    break
        self.assertEqual(self.engine._gaze_state, "ready", self.engine._gaze_reason)
        self.assertGreater(waited, 0)
        self.assertLessEqual(self.clock - started, 20.0)
        self.assertTrue(any("gaze calibration feedback caught up" in entry for entry in messages.output))
        previous = dict(origin)
        for targets, actual in plant["writes"]:
            self.assertEqual(len(targets), 1)
            for joint, target in targets.items():
                self.assertLessEqual(abs(target - previous[joint]), 0.100001)
                self.assertLessEqual(abs(target - actual[joint]), GAZE_CALIBRATION_COMMAND_LEAD + 1e-6)
                self.assertLessEqual(abs(target - origin[joint]), 2.000001)
                previous[joint] = target
        np.testing.assert_allclose(self.engine._gaze_calibration.jacobian, self.matrix, atol=1e-8)

    def test_delayed_quantized_motors_complete_calibration_after_point6_breakaway(self):
        self.check_delayed_breakaway_calibration(0.6)

    def test_delayed_quantized_motors_complete_calibration_after_point8_breakaway(self):
        self.check_delayed_breakaway_calibration(0.8)

    def test_locked_motor_waits_without_more_goals_or_restarts_then_times_out(self):
        plant = self.install_feedback_plant(locked=True)
        self.start()
        epoch = self.engine._epoch
        waiting_progress, command_count, started = None, None, None
        with self.assertLogs("so101_human_follow.control", level="INFO") as messages:
            for _ in range(400):
                self.tick()
                if self.engine._gaze_calibrator is not None and started is None:
                    started = self.engine._gaze_calibrator._started_at
                if self.engine._gaze_phase == "waiting_feedback":
                    if waiting_progress is None:
                        waiting_progress = self.engine._gaze_progress
                        command_count = len(self.writes)
                    self.assertEqual(self.engine._gaze_progress, waiting_progress)
                    self.assertEqual(len(self.writes), command_count)
                    self.assertEqual(self.engine._epoch, epoch)
                    self.assertEqual(self.engine._gaze_client, self.client_id)
                    self.assertFalse(self.engine._agent_hold_pending)
                    self.assertEqual(self.holds, 0)
                if self.engine._gaze_client is None:
                    break
        self.assertIsNotNone(waiting_progress)
        self.assertEqual(self.engine._gaze_state, "fault")
        self.assertIsNone(self.engine._gaze_client)
        self.assertIn("等待底座反馈超时", self.engine._gaze_reason)
        self.assertIn("20 秒标定期限", self.engine._gaze_reason)
        self.assertLessEqual(self.clock - started, 20.061)
        self.assertEqual(len(self.writes), command_count)
        entries = [record.getMessage() for record in messages.records]
        self.assertEqual(sum("gaze calibration waiting for feedback" in entry for entry in entries), 1)
        self.assertEqual(sum("gaze calibration feedback caught up" in entry for entry in entries), 0)
        self.assertTrue(all(abs(targets[YAW] - actual[YAW]) <= GAZE_CALIBRATION_COMMAND_LEAD + 1e-6
                            for targets, actual in plant["writes"]))

    def test_waiting_feedback_checks_the_sent_goal_and_holds_once_after_encoder_retreat(self):
        self.install_feedback_plant(locked=True)
        self.start()
        for _ in range(100):
            self.tick()
            if self.engine._gaze_phase == "waiting_feedback":
                break
        self.assertEqual(self.engine._gaze_phase, "waiting_feedback")
        sent_goal = self.engine._last_action[YAW]
        self.positions[YAW] = sent_goal - (GAZE_CALIBRATION_FEEDBACK_LIMIT + 0.15)
        writes = len(self.writes)
        with self.assertLogs("so101_human_follow.control", level="WARNING") as messages:
            self.tick()
        self.assertIsNone(self.engine._gaze_client)
        self.assertIn("上次已发送目标", self.engine._gaze_reason)
        self.assertIn("超出 1.25", self.engine._gaze_reason)
        self.assertIn("gaze calibration pending feedback rejected", messages.output[0])
        self.assertIn(f"sent_goal={sent_goal:.6f}", messages.output[0])
        self.assertTrue(self.engine._agent_raw_hold_pending)
        self.assertEqual(len(self.writes), writes)
        self.tick()
        self.tick()
        self.assertEqual(self.holds, 1)
        self.assertIsNone(self.engine._gaze_client)
        self.assertEqual(len(self.writes), writes)

    def test_quantized_hardware_goal_proves_a_stable_measured_platform_and_completes(self):
        plant = self.install_measured_platform_plant()
        self.start()
        measured_samples, read_stages = 0, set()
        with self.assertLogs("so101_human_follow.control", level="INFO") as messages:
            for _ in range(400):
                before = len(self.writes)
                self.tick()
                if self.engine._gaze_phase == "sampling_measured":
                    measured_samples += 1
                    self.assertEqual(len(self.writes), before)
                    self.assertFalse(self.engine._agent_hold_pending)
                    self.assertTrue(self.engine._gaze_status_locked()["sampling_measured"])
                if self.engine._gaze_client is None:
                    break
        self.assertEqual(self.engine._gaze_state, "ready", self.engine._gaze_reason)
        self.assertGreater(measured_samples, 0)
        np.testing.assert_allclose(self.engine._gaze_calibration.jacobian, self.matrix, atol=1e-8)
        for stage, positions, proof in plant["proofs"]:
            record = proof.get(YAW)
            if record is None:
                continue
            if (stage == "probe_yaw" and record["goal_raw"] == 1316
                    and record["present_raw"] == 1309 and not record["moving"]):
                # 18 actual raw ticks / 25 acknowledged goal ticks = 72%.
                # Comparing 1.394... against the virtual 2.0 would falsely fail 70%.
                self.assertLess(positions[YAW], 1.4)
                self.assertGreaterEqual(18 / 25, 0.7)
                read_stages.add(stage)
        self.assertIn("probe_yaw", read_stages)
        samples = [record.getMessage() for record in messages.records
                   if "gaze calibration measured platform sampling" in record.getMessage()]
        for stage in ("probe_yaw", "return_yaw", "probe_pitch", "return_pitch"):
            entries = [entry for entry in samples if f"stage={stage} " in entry]
            self.assertEqual(len(entries), 1)
            for evidence in ("goal_raw", "present_raw", "torque_enabled", "moving"):
                self.assertIn(evidence, entries[0])

    def check_unproved_platform_does_not_complete(self, **kwargs):
        self.install_measured_platform_plant(**kwargs)
        self.start()
        for _ in range(400):
            self.tick()
            if self.engine._gaze_client is None:
                break
        self.assertIsNone(self.engine._gaze_client)
        self.assertEqual(self.engine._gaze_state, "fault")
        self.assertIsNone(self.engine._gaze_calibration)
        self.assertNotEqual(self.engine._gaze_phase, "complete")

    def test_hardware_goal_not_acknowledged_cannot_validate_a_platform(self):
        self.check_unproved_platform_does_not_complete(acknowledge=False)

    def install_startup_zero_goal_plant(self, **kwargs):
        return self.install_measured_platform_plant(
            raw_origins={YAW: 656, PITCH: 1799}, initial_raw={YAW: 1264, PITCH: 1910},
            initial_goals={YAW: 0, PITCH: 0}, **kwargs,
        )

    def test_startup_zero_goals_do_not_block_baselines_or_uncommanded_axis_and_full_calibration_completes(self):
        plant = self.install_startup_zero_goal_plant()
        self.start()
        self.wait_until_probing()
        self.assertEqual(plant["probe_requests"], [])
        self.assertEqual(plant["hardware_goals"], {YAW: 0, PITCH: 0})
        self.assertEqual(self.engine._gaze_written_axes, set())
        for _ in range(400):
            self.tick()
            if self.engine._gaze_client is None:
                break
        self.assertEqual(self.engine._gaze_state, "ready", self.engine._gaze_reason)
        self.assertTrue(plant["probe_requests"])
        for stage, joints, _ in plant["probe_requests"]:
            self.assertNotIn(stage, {"baseline", "baseline_pitch", "idle"})
            self.assertEqual(joints, (YAW,) if stage.endswith("yaw") else (PITCH,))
        self.assertTrue(any(stage == "probe_pitch" for stage, _, _ in plant["probe_requests"]))
        self.assertEqual(self.engine._gaze_written_axes, set())
        np.testing.assert_allclose(self.engine._gaze_calibration.jacobian, self.matrix, atol=1e-8)

    def finish_horizontal_calibration(self):
        plant = self.install_startup_zero_goal_plant()
        pitch = self.positions[PITCH]
        self.start("horizontal")
        for _ in range(400):
            self.tick()
            if self.engine._gaze_client is None:
                break
        self.assertEqual(self.engine._gaze_state, "ready", self.engine._gaze_reason)
        self.assertEqual(self.positions[PITCH], pitch)
        return plant

    def test_horizontal_calibration_measures_and_persists_only_yaw_with_pitch_goal_zero(self):
        plant = self.finish_horizontal_calibration()
        self.assertTrue(self.engine._gaze_ready_locked())
        self.assertEqual(self.engine._gaze_calibration.mode, "horizontal")
        self.assertEqual(self.engine._gaze_calibration.jacobian.shape, (2, 1))
        self.assertEqual(plant["hardware_goals"][PITCH], 0)
        self.assertTrue(self.writes)
        self.assertTrue(all(set(command) == {YAW} for command in self.writes))
        self.assertTrue(all(joints == (YAW,) for _, joints, _ in plant["probe_requests"]))
        self.assertFalse(any("pitch" in stage for stage, _, _ in plant["probe_requests"]))
        self.assertEqual(json.loads(self.gaze_path.read_text(encoding="utf-8"))["mode"], "horizontal")
        self.assertEqual(self.engine._gaze_status_locked()["mode"], "horizontal")
        self.engine._hold_agent_if_pending()
        self.assertEqual(self.hold_joints, [(YAW,)])

    def test_horizontal_breakaway_calibrates_with_actual_reverse_and_then_moves_during_following(self):
        plant = self.install_startup_zero_goal_plant(deadzones={YAW: 14, PITCH: 6})
        pitch = self.positions[PITCH]
        self.start("horizontal")
        for _ in range(400):
            self.tick()
            if self.engine._gaze_client is None:
                break
        self.assertEqual(self.engine._gaze_state, "ready", self.engine._gaze_reason)
        self.assertEqual(self.positions[PITCH], pitch)
        self.assertEqual(plant["hardware_goals"][PITCH], 0)
        self.assertTrue(all(set(command) == {YAW} for command in self.writes))
        for stage, measured, proof in plant["proofs"]:
            for joint, record in proof.items():
                self.assertLessEqual(abs(record["goal_position"] - measured[joint]),
                                     GAZE_CALIBRATION_FEEDBACK_LIMIT + 1e-9)
        self.engine._hold_agent_if_pending()
        start_yaw = self.positions[YAW]
        self.writes.clear()
        self.engine.set_companion(client_id=self.client_id, enabled=True, allow_unoccupied_idle=True,
                                  allow_vertical_search=False, expected_epoch=self.engine._epoch)
        for _ in range(160):
            self.tick()
            if abs(self.positions[YAW] - start_yaw) > 0.5:
                break
        self.assertGreater(abs(self.positions[YAW] - start_yaw), 0.5, self.engine._companion_reason)
        self.assertEqual(self.positions[PITCH], pitch)
        self.assertTrue(self.writes)
        self.assertTrue(all(set(command) == {YAW} for command in self.writes))
        diagnostics = self.engine._gaze_status_locked()["diagnostics"]
        self.assertAlmostEqual(diagnostics["horizontal_command_lead"], 1.25 - 200 / 2582)
        self.assertEqual(diagnostics["feedback_hard_limit"], 1.25)

    def install_second_read_quantum_retreat(self):
        """A second raw read moves one tick opposite the proposed yaw goal."""
        resolution = 200.0 / 2598
        target = -(GAZE_CALIBRATION_FEEDBACK_LIMIT - resolution) + 1e-6
        self.positions[YAW] = 0.0  # Raw 2052 in [753, 3351].
        original_read = self.engine._robot.read_calibration_observation

        def observation():
            result = original_read()
            result["raw_positions"][YAW] = 2052
            result["raw_limits"][YAW] = (753, 3351)
            result["normalized_limits"] = {YAW: (-100.0, 100.0)}
            return result

        attempts = []

        def send(targets, active, fixed, *, before_write, verify_calibrated_raw=False, raw_guard_joints=()):
            self.assertTrue(verify_calibrated_raw)
            self.assertEqual(set(active), {YAW})
            self.assertEqual(fixed, {})
            fresh = dict(observation()["positions"])
            fresh[YAW] = (2053 - 753) * resolution - 100.0
            floating_lead = abs(targets[YAW] - fresh[YAW])
            quantized_goal = int(753 + (targets[YAW] + 100.0) * 2598 / 200.0)
            quantized_lead = abs(quantized_goal - 2053) * resolution
            # The old float-only hard gate would approve this target, even
            # though the actual integer hardware goal would exceed 1.25.
            self.assertLess(floating_lead, GAZE_CALIBRATION_FEEDBACK_LIMIT)
            self.assertGreater(quantized_lead, GAZE_CALIBRATION_FEEDBACK_LIMIT)
            approved = before_write(fresh)
            attempts.append({"approved": approved, "floating_lead": floating_lead,
                             "quantized_lead": quantized_lead})
            if approved:
                self.writes.append({joint: float(targets[joint]) for joint in active})
            return dict(fresh), fresh

        self.engine._robot.read_calibration_observation = observation
        self.engine._robot.send_agent_targets = send
        return target, attempts

    def test_horizontal_calibration_second_read_retreat_rejects_quantum_overflow_before_write(self):
        target, attempts = self.install_second_read_quantum_retreat()
        self.start("horizontal")
        self.wait_until_probing()
        calibrator = self.engine._gaze_calibrator
        calibrator.state = "probe_yaw"
        writes = len(self.writes)
        step = GazeCalibrationStep({YAW: target}, "probe_yaw", mode="horizontal")
        with patch.object(calibrator, "update", return_value=step), self.assertLogs(
                "so101_human_follow.control", level="WARNING") as messages:
            self.tick()
            self.assertEqual(len(attempts), 1)
            self.assertFalse(attempts[0]["approved"])
            self.assertEqual(len(self.writes), writes)
        self.assertIsNone(self.engine._gaze_client)
        self.assertEqual(self.engine._gaze_fault_code, "write_quantum_margin")
        self.assertIn("量化余量", self.engine._gaze_reason)
        self.assertNotIn("超出 1.25", self.engine._gaze_reason)
        self.assertTrue(any("second-read quantum margin rejected" in entry for entry in messages.output))

    def test_horizontal_follow_second_read_retreat_rejects_quantum_overflow_before_write(self):
        target, attempts = self.install_second_read_quantum_retreat()
        calibration = GazeCalibration(self.matrix[:, :1], self.positions,
                                      self.engine._gaze_metadata_locked(), "horizontal")
        self.engine._gaze_calibration = calibration
        self.engine._gaze_controller = ImageGazeController(calibration)
        self.engine._gaze_state = "ready"
        self.engine.set_companion(client_id=self.client_id, enabled=True, allow_unoccupied_idle=True,
                                  allow_vertical_search=False, expected_epoch=self.engine._epoch)
        writes = len(self.writes)
        with patch("so101_human_follow.web_engine.CompanionMotion.step", return_value={YAW: target}), self.assertLogs(
                "so101_human_follow.control", level="WARNING") as messages:
            for _ in range(30):
                self.tick()
                if attempts:
                    break
            self.assertEqual(len(attempts), 1)
            self.assertFalse(attempts[0]["approved"])
            self.assertEqual(len(self.writes), writes)
        self.assertEqual(self.engine._companion_write_rejection, "horizontal_quantum_margin")
        self.assertIn("量化余量", self.engine._companion_reason)
        self.assertTrue(any("second-read quantum margin rejected" in entry for entry in messages.output))

    def test_horizontal_companion_tracks_face_without_body_gripper_or_vertical_search(self):
        self.finish_horizontal_calibration()
        self.engine._hold_agent_if_pending()
        self.writes.clear()
        self.engine.set_companion(client_id=self.client_id, enabled=True, allow_unoccupied_idle=True,
                                  allow_vertical_search=True, expected_epoch=self.engine._epoch)
        self.assertFalse(self.engine._companion_allow_vertical_search)
        for _ in range(45):
            self.tick()
        self.assertTrue(self.writes, self.engine._companion_reason)
        self.assertTrue(all(set(command) == {YAW} for command in self.writes))
        self.engine.set_companion(client_id=self.client_id, enabled=False, allow_unoccupied_idle=False,
                                  expected_epoch=self.engine._epoch)
        self.engine._hold_agent_if_pending()
        self.assertTrue(all(joints == (YAW,) for joints in self.hold_joints))

    def test_horizontal_hand_only_target_does_not_activate_companion_motion(self):
        self.finish_horizontal_calibration()
        self.engine._hold_agent_if_pending()
        self.engine.set_companion(client_id=self.client_id, enabled=True, allow_unoccupied_idle=False,
                                  expected_epoch=self.engine._epoch)
        self.clock += 0.06
        self.frame(missing=True)
        self.engine._detection = replace(self.engine._detection, hand_landmarks=((0.0, 0.0, 0.0),) * 21)
        self.engine._visual_proximity = VisualProximity("SAFE", "test", None, None, None)
        with patch("so101_human_follow.web_engine.companion_hand_openness", return_value=1.0):
            state, _, center = self.engine._companion_view_locked(self.clock)
        self.assertNotEqual(state, "moving")
        self.assertIsNone(center)

    def test_horizontal_cancel_after_first_probe_queues_only_yaw_hold(self):
        self.install_startup_zero_goal_plant()
        self.start("horizontal")
        for _ in range(100):
            self.tick()
            if self.writes:
                break
        self.assertTrue(self.writes)
        self.engine.request_gaze_calibration(client_id=self.client_id, action="cancel", expected_epoch=None)
        self.engine._hold_agent_if_pending()
        self.assertEqual(self.hold_joints, [(YAW,)])

    def test_horizontal_present_range_guard_applies_to_yaw_without_requiring_pitch_in_range(self):
        plant = self.install_measured_platform_plant(
            raw_origins={YAW: 656, PITCH: 1799}, initial_raw={YAW: 1264, PITCH: 1798},
            initial_goals={YAW: 0, PITCH: 0},
        )
        self.start("horizontal")
        for _ in range(400):
            self.tick()
            if self.engine._gaze_client is None:
                break
        self.assertEqual(self.engine._gaze_state, "ready", self.engine._gaze_reason)
        self.assertEqual(plant["hardware_goals"][PITCH], 0)
        self.assertTrue(all(set(command) == {YAW} for command in self.writes))

    def test_horizontal_yaw_present_outside_calibrated_range_still_stops_without_probe(self):
        self.install_measured_platform_plant(
            raw_origins={YAW: 656, PITCH: 1799}, initial_raw={YAW: 655, PITCH: 1910},
            initial_goals={YAW: 0, PITCH: 0},
        )
        self.start("horizontal")
        for _ in range(100):
            self.tick()
            if self.engine._gaze_client is None:
                break
        self.assertIsNone(self.engine._gaze_client)
        self.assertEqual(self.engine._gaze_fault_code, "raw_outside_calibration")
        self.assertEqual(self.writes, [])

    def test_agent_excluded_pitch_never_receives_fixed_active_or_hold_goals(self):
        self.engine.config = replace(self.config, robot=replace(self.config.robot, agent_excluded_joints=(PITCH,)))

        def send(targets, active, fixed, *, before_write=None, **_guards):
            self.assertNotIn(PITCH, active)
            self.assertNotIn(PITCH, fixed)
            if before_write is not None and not before_write(dict(self.positions)):
                return dict(self.positions), dict(self.positions)
            command = {joint: targets[joint] for joint in active}
            command.update(fixed)
            self.writes.append(command)
            self.positions.update(command)
            return dict(self.positions), dict(self.positions)

        self.engine._robot.send_agent_targets = send
        self.engine._start_agent_plan(
            [{"name": "open_gripper", "arguments": {}}],
            client_id=self.client_id, submitted_epoch=self.engine._epoch,
        )
        plan = self.engine._agent_plan
        self.assertTrue(all(PITCH not in frame.active_joints for frame in plan.keyframes))
        last = self.clock - 0.1
        for _ in range(3):
            self.clock += 0.06
            self.engine.heartbeat(self.client_id)
            last = self.engine._send_agent_if_due(self.clock, last)
        self.assertTrue(self.writes)
        self.engine._agent_playback = {"state": "paused"}
        self.engine._pause_agent_for_audio(self.clock, plan)
        self.engine.disarm("test STOP")
        self.engine._hold_agent_if_pending()
        self.assertGreaterEqual(len(self.hold_joints), 3)
        self.assertTrue(all(PITCH not in joints for joints in self.hold_joints))
        status = self.engine.agent_joint_status(self.client_id)
        self.assertEqual(status["excluded_joints"], [PITCH])

    def test_gaze_api_validates_mode_and_defaults_to_legacy_two_axis(self):
        app = create_app(self.engine, control_token="gaze-test-token")
        app.config.update(TESTING=True)
        client = app.test_client()
        client.get("/")
        headers = {"X-Client-Id": self.client_id, "Origin": "http://localhost"}
        for mode in (None, True, [], "full", "three_axis"):
            response = client.post("/api/gaze/calibrate", json={
                "action": "start", "expected_epoch": self.engine._epoch, "confirmation": "123", "mode": mode,
            }, headers=headers)
            self.assertEqual(response.status_code, 400)
        response = client.post("/api/gaze/calibrate", json={
            "action": "start", "expected_epoch": self.engine._epoch, "confirmation": "123",
        }, headers=headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["gaze"]["mode"], "two_axis")
        self.engine.request_gaze_calibration(client_id=self.client_id, action="cancel", expected_epoch=None)
        response = client.post("/api/gaze/calibrate", json={
            "action": "start", "expected_epoch": self.engine._epoch, "confirmation": "123", "mode": "horizontal",
        }, headers=headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["gaze"]["mode"], "horizontal")
        self.assertIn("stage", response.get_json()["gaze"])
        self.assertEqual(self.writes, [])

    def test_a_vetoed_first_write_does_not_authorize_reading_startup_goal(self):
        plant = self.install_startup_zero_goal_plant()
        original = self.engine._robot.send_agent_targets

        def veto(*args, before_write, **kwargs):
            return original(*args, before_write=lambda observed: False, **kwargs)

        self.engine._robot.send_agent_targets = veto
        self.start()
        self.wait_until_probing()
        for _ in range(10):
            self.tick()
        self.assertEqual(self.writes, [])
        self.assertEqual(self.engine._gaze_written_axes, set())
        self.assertEqual(plant["probe_requests"], [])
        self.assertIsNotNone(self.engine._gaze_client)

    def check_commanded_axis_zero_goal_is_rejected(self, axis):
        plant = self.install_startup_zero_goal_plant()
        self.start()
        for _ in range(300):
            self.tick()
            if axis in self.engine._gaze_written_axes:
                break
        self.assertIn(axis, self.engine._gaze_written_axes)
        writes = len(self.writes)
        stage = self.engine._gaze_calibrator.state
        plant["hardware_goals"][axis] = 0
        self.tick()
        self.assertIsNone(self.engine._gaze_client)
        self.assertEqual(self.engine._gaze_phase, "calibration_read_failed")
        self.assertIn("goal_raw=0", self.engine._gaze_reason)
        self.assertIn(f"阶段：{stage}", self.engine._gaze_reason)
        self.assertTrue(self.engine._agent_raw_hold_pending)
        self.assertEqual(len(self.writes), writes)
        self.assertEqual(self.engine._gaze_written_axes, set())

    def test_commanded_yaw_zero_goal_remains_a_hard_failure(self):
        self.check_commanded_axis_zero_goal_is_rejected(YAW)

    def test_commanded_pitch_zero_goal_remains_a_hard_failure(self):
        self.check_commanded_axis_zero_goal_is_rejected(PITCH)

    def test_waiting_feedback_diagnostic_batch_logs_once_and_never_advances_or_writes(self):
        plant = self.install_startup_zero_goal_plant(deadzones={YAW: 100, PITCH: 100})
        original = self.engine._robot.read_gaze_probe_observation

        def delayed_diagnostic(**kwargs):
            observation = original(**kwargs)
            if kwargs.get("diagnostics"):
                observation["motor_diagnostics"][YAW]["current_raw"] = None
                observation["motor_diagnostics"][YAW]["diagnostic_errors"] = ["current unavailable"]
                self.clock += 0.30
            return observation

        self.engine._robot.read_gaze_probe_observation = delayed_diagnostic
        self.start()
        for _ in range(150):
            self.tick()
            if self.engine._gaze_phase == "waiting_feedback":
                break
        self.assertEqual(self.engine._gaze_phase, "waiting_feedback")
        calibrator = self.engine._gaze_calibrator
        command, started, progress, writes = dict(calibrator._command), calibrator._started_at, self.engine._gaze_progress, len(self.writes)
        with self.assertLogs("so101_human_follow.control", level="INFO") as messages:
            self.tick()
        self.assertIn("current unavailable", "\n".join(messages.output))
        self.assertIs(self.engine._gaze_calibrator, calibrator)
        self.assertEqual(calibrator._command, command)
        self.assertEqual(calibrator._started_at, started)
        self.assertEqual(self.engine._gaze_progress, progress)
        self.assertEqual(len(self.writes), writes)
        self.assertFalse(self.engine._agent_hold_pending)
        snapshot = self.engine._gaze_status_locked()["diagnostics"]["motor_checks"][YAW]
        self.assertEqual(snapshot["stage"], "probe_yaw")
        self.assertEqual(snapshot["measured_travel"], 0.0)
        self.assertIn("current unavailable", snapshot["registers"]["diagnostic_errors"])
        snapshot["registers"]["diagnostic_errors"].clear()
        self.assertTrue(self.engine._gaze_feedback_diagnostics[YAW]["registers"]["diagnostic_errors"])
        for _ in range(5):
            self.tick()
        self.assertEqual(sum(diagnostics for _, _, diagnostics in plant["probe_requests"]), 1)
        self.assertIsNotNone(self.engine._gaze_client)
        for _ in range(400):
            self.tick()
            if self.engine._gaze_client is None:
                break
        self.assertIsNone(self.engine._gaze_client)
        self.assertIn("20 秒", self.engine._gaze_reason)
        self.assertIn("阶段：probe_yaw", self.engine._gaze_reason)
        self.assertEqual(len(self.writes), writes)
        self.assertIn(YAW, self.engine._gaze_status_locked()["diagnostics"]["motor_checks"])
        self.start()
        self.assertEqual(self.engine._gaze_status_locked()["diagnostics"]["motor_checks"], {})

    def test_diagnostic_tick_still_rejects_pending_goal_feedback_above_the_soft_limit(self):
        self.install_startup_zero_goal_plant(deadzones={YAW: 100, PITCH: 100})
        self.start()
        for _ in range(150):
            self.tick()
            if self.engine._gaze_phase == "waiting_feedback":
                break
        self.assertEqual(self.engine._gaze_phase, "waiting_feedback")
        original = self.engine._robot.read_gaze_probe_observation

        def moved_during_diagnostics(**kwargs):
            observation = original(**kwargs)
            if kwargs.get("diagnostics"):
                observation["positions"][YAW] = self.engine._last_action[YAW] - 1.4
            return observation

        self.engine._robot.read_gaze_probe_observation = moved_during_diagnostics
        writes = len(self.writes)
        self.tick()
        self.assertIsNone(self.engine._gaze_client)
        self.assertIn("超出 1.25", self.engine._gaze_reason)
        self.assertTrue(self.engine._agent_raw_hold_pending)
        self.assertEqual(len(self.writes), writes)

    def test_torque_off_cannot_validate_a_platform(self):
        self.check_unproved_platform_does_not_complete(torque_enabled=False)

    def test_moving_flag_cannot_validate_a_stationary_image_platform(self):
        self.check_unproved_platform_does_not_complete(moving_override=True)

    def test_legacy_encoder_only_observation_cannot_relax_the_arrival_window(self):
        self.check_unproved_platform_does_not_complete(provide_proof=False)

    def test_acknowledged_platform_below_seventy_percent_still_fails(self):
        self.check_unproved_platform_does_not_complete(deadzones={YAW: 8, PITCH: 6})
        self.assertIn("实际移动量不足", self.engine._gaze_reason)

    def check_hardware_proof_abort_message(self, failure, expected):
        self.install_measured_platform_plant()
        original = self.engine._robot.read_gaze_probe_observation

        def broken_proof(**kwargs):
            observation = original(**kwargs)
            evidence = observation["motor_feedback"][YAW]
            if failure == "goal":
                evidence["goal_position"] -= 0.3
            elif failure == "torque":
                evidence["torque_enabled"] = False
            elif failure == "stale":
                evidence["read_at"] = self.clock - 0.30
            elif failure == "format":
                evidence["moving"] = "unknown"
            else:
                evidence["present_raw"] -= 10
            return observation

        self.engine._robot.read_gaze_probe_observation = broken_proof
        self.start()
        for _ in range(400):
            self.tick()
            if self.engine._gaze_client is None:
                break
        self.assertIsNone(self.engine._gaze_client)
        self.assertEqual(self.engine._gaze_state, "fault")
        self.assertIsNone(self.engine._gaze_calibration)
        self.assertIn(expected, self.engine._gaze_reason)
        self.assertNotIn("头部", self.engine._gaze_reason)

    def test_hardware_goal_mismatch_reports_unconfirmed_target(self):
        self.check_hardware_proof_abort_message("goal", "硬件目标未确认")

    def test_hardware_torque_off_reports_disabled_torque(self):
        self.check_hardware_proof_abort_message("torque", "舵机扭矩未启用")

    def test_stale_hardware_proof_reports_feedback_age(self):
        self.check_hardware_proof_abort_message("stale", "硬件反馈已过期")

    def test_invalid_hardware_proof_reports_feedback_format(self):
        self.check_hardware_proof_abort_message("format", "硬件反馈格式无效")

    def test_inconsistent_hardware_proof_reports_measured_register_mismatch(self):
        self.check_hardware_proof_abort_message("raw", "硬件反馈不一致")

    def test_sampling_summaries_log_each_completed_phase_once(self):
        self.start()
        calibrator = None
        with self.assertLogs("so101_human_follow.control", level="INFO") as messages:
            for _ in range(300):
                self.tick()
                if self.engine._gaze_calibrator is not None:
                    calibrator = self.engine._gaze_calibrator
                if self.engine._gaze_client is None:
                    break
            for _ in range(5):
                self.tick()
        self.assertEqual(self.engine._gaze_state, "ready", self.engine._gaze_reason)
        records = [record for record in messages.records
                   if record.getMessage().startswith("gaze calibration sampling summary |")]
        self.assertEqual(len(records), 6)
        self.assertEqual(len(calibrator.sampling_summaries), 6)
        for stage in ("baseline", "probe_yaw", "return_yaw", "baseline_pitch", "probe_pitch", "return_pitch"):
            matching = [record for record in records if f"stage={stage} " in record.getMessage()]
            self.assertEqual(len(matching), 1)
            summary = matching[0].args[1]
            self.assertTrue(summary["accepted"])
            self.assertEqual(summary["sample_count"], 3)
            self.assertIn("point", summary)
            self.assertIn("positions", summary)

    def test_return_image_mismatch_logs_numeric_model_evidence_without_blaming_head_motion(self):
        self.start()
        calibrator, shifted = None, False
        with self.assertLogs("so101_human_follow.control", level="INFO") as messages:
            for _ in range(300):
                if calibrator is not None and calibrator.state == "return_yaw" and not shifted:
                    self.anchor[0] += 0.04
                    shifted = True
                self.tick()
                if self.engine._gaze_calibrator is not None:
                    calibrator = self.engine._gaze_calibrator
                if self.engine._gaze_client is None:
                    break
        self.assertTrue(shifted)
        self.assertIsNone(self.engine._gaze_client)
        self.assertIn("回程画面与实测模型不一致", self.engine._gaze_reason)
        self.assertNotIn("头部", self.engine._gaze_reason)
        self.assertIsNone(self.engine._gaze_calibration)
        failures = [record for record in messages.records
                    if record.getMessage().startswith("gaze calibration sampling summary |")
                    and not record.args[1]["accepted"]]
        self.assertEqual(len(failures), 1)
        summary = failures[0].args[1]
        self.assertEqual(summary["stage"], "return_yaw")
        self.assertAlmostEqual(summary["residual"], 0.04)
        self.assertAlmostEqual(summary["threshold"], 0.025)
        self.assertEqual(summary["sample_count"], 3)
        for evidence in ("baseline_point", "baseline_positions", "probe_point", "probe_positions",
                         "return_point", "return_positions", "column", "predicted_point"):
            self.assertIn(evidence, summary)

    def test_probe_feedback_reader_is_not_used_during_preparation_and_preserves_stale_frame_wait(self):
        plant = self.install_measured_platform_plant()
        self.start()
        for _ in range(90):
            self.tick()
            if not self.engine._gaze_preparing:
                break
        self.assertEqual(plant["probe_reads"], 0)
        self.assertGreater(plant["raw_reads"], 0)
        for _ in range(30):
            self.tick()
            if plant["probe_reads"]:
                break
        self.assertGreater(plant["probe_reads"], 0)
        original = self.engine._robot.read_gaze_probe_observation

        def delayed_probe_read(**kwargs):
            observation = original(**kwargs)
            self.clock += 0.30
            return observation

        with patch.object(self.engine._robot, "read_gaze_probe_observation", side_effect=delayed_probe_read):
            writes = len(self.writes)
            self.tick()
        self.assertEqual(self.engine._gaze_phase, "waiting_frame")
        self.assertIsNotNone(self.engine._gaze_client)
        self.assertEqual(len(self.writes), writes)

    def test_probe_feedback_read_failure_preserves_register_error_and_queues_hold(self):
        self.install_measured_platform_plant()
        self.start_moving_probe()
        writes = len(self.writes)
        with patch.object(self.engine._robot, "read_gaze_probe_observation",
                          side_effect=OSError("Moving register read is unsupported")):
            self.tick()
        self.assertIsNone(self.engine._gaze_client)
        self.assertEqual(self.engine._gaze_phase, "calibration_read_failed")
        self.assertIn("Moving register read is unsupported", self.engine._gaze_reason)
        self.assertTrue(self.engine._agent_raw_hold_pending)
        self.assertEqual(len(self.writes), writes)

    def test_switching_camera_during_preparation_resets_detection_wait(self):
        self.start()
        self.engine._gaze_prepare_sample = {"old": True}
        self.engine.disconnect_camera()
        self.assertEqual(self.engine._gaze_client, self.client_id)
        self.assertIsNone(self.engine._gaze_prepare_sample)
        self.assertEqual(self.engine._gaze_phase, "waiting_camera")
        self.assertEqual(self.writes, [])

    def test_both_recorded_endpoints_probe_only_inward_and_finish_slightly_inside(self):
        self.positions[YAW] = self.positions[PITCH] = -100.0
        self.anchor -= self.matrix @ [self.positions[YAW], self.positions[PITCH]]
        self.frame()
        self.finish_calibration()
        self.assertAlmostEqual(self.positions[YAW], -99.5)
        self.assertAlmostEqual(self.positions[PITCH], -99.5)
        reference = self.engine._gaze_calibration.reference_positions
        self.assertAlmostEqual(reference[YAW], -99.5)
        self.assertAlmostEqual(reference[PITCH], -99.5)
        for write in self.writes:
            self.assertEqual(len(write), 1)
            for joint, value in write.items():
                self.assertIn(joint, (YAW, PITCH))
                self.assertTrue(-100.0 < value <= -98.0)
        np.testing.assert_allclose(self.engine._gaze_calibration.jacobian, self.matrix, atol=1e-8)

    def test_clipped_raw_position_is_reported_immediately_without_probe_or_return(self):
        self.positions[PITCH] = -101.0
        self.anchor -= self.matrix @ [self.positions[YAW], self.positions[PITCH]]
        self.frame()
        with self.assertLogs("so101_human_follow.control", level="WARNING") as messages:
            self.start()
            for _ in range(60):
                self.tick()
        self.assertIsNone(self.engine._gaze_client)
        self.assertEqual(self.engine._gaze_phase, "calibration_range_mismatch")
        self.assertEqual(self.engine._gaze_raw_observation["positions"][PITCH], -100.0)
        self.assertLess(self.engine._gaze_raw_observation["raw_positions"][PITCH], 0)
        self.assertEqual(self.writes, [])
        self.assertEqual(self.positions[PITCH], -101.0)
        self.assertEqual(self.holds, 0)
        details = " ".join(messages.output)
        self.assertIn("gaze calibration raw position rejected", details)
        self.assertIn(PITCH, details)
        self.assertIn("raw={'wrist_flex.pos': -10.0}", details)
        self.assertIn("ranges={'wrist_flex.pos': (0, 2000)}", details)

    def test_raw_read_failure_is_a_terminal_reason_instead_of_waiting_for_a_face(self):
        self.engine._robot.read_calibration_observation = lambda: (_ for _ in ()).throw(OSError("read failed"))
        self.start()
        for _ in range(60):
            self.tick()
        self.assertIsNone(self.engine._gaze_client)
        self.assertEqual(self.engine._gaze_phase, "calibration_read_failed")
        self.assertEqual(self.writes, [])
        self.assertEqual(self.holds, 0)

    def test_raw_drift_during_probe_aborts_without_a_clipped_return_goal(self):
        self.start()
        self.wait_until_probing()
        for _ in range(8):
            self.tick()
        self.assertTrue(self.writes)
        self.positions[PITCH] = -101.0
        self.anchor = np.array([0.6, 0.6]) - self.matrix @ [self.positions[YAW], self.positions[PITCH]]
        before = len(self.writes)
        self.tick()
        self.assertEqual(self.engine._gaze_phase, "calibration_range_mismatch")
        self.assertEqual(len(self.writes), before)
        self.engine._hold_agent_if_pending()
        self.assertEqual(self.positions[PITCH], -101.0)
        self.assertEqual(len(self.writes), before)
        self.assertGreater(self.holds, 0)

    def test_inactive_camera_axis_raw_drift_between_read_and_write_stops_the_probe(self):
        original = self.engine._robot.send_agent_targets
        def drift_before_send(*args, **kwargs):
            self.positions[PITCH] = -101.0
            return original(*args, **kwargs)
        self.engine._robot.send_agent_targets = drift_before_send
        self.start()
        for _ in range(100):
            self.tick()
            if self.engine._gaze_client is None:
                break
        self.assertEqual(self.engine._gaze_phase, "calibration_range_mismatch")
        self.assertEqual(self.writes, [])
        self.assertEqual(self.positions[PITCH], -101.0)


if __name__ == "__main__":
    unittest.main()
