from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from so101_human_follow.config import ALL_JOINTS, load_config
from so101_human_follow.robot_adapter import SO101RobotAdapter, _make_lerobot_importable

_make_lerobot_importable()
from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.motors_bus import MotorsBus


SHOULDER, ELBOW = "shoulder_lift.pos", "elbow_flex.pos"
BODY_NAMES = ["shoulder_lift", "elbow_flex"]


class ReadOnlyBodyBus:
    """Real SDK normalization, in-memory registers, fail on every write."""
    is_connected = True
    apply_drive_mode = True

    def __init__(self):
        self.motors = {
            joint.removesuffix(".pos"): Motor(index, "sts3215",
                MotorNormMode.RANGE_0_100 if joint == "gripper.pos" else MotorNormMode.RANGE_M100_100)
            for index, joint in enumerate(ALL_JOINTS, 1)
        }
        self.calibration = {name: MotorCalibration(motor.id, 0, 173, 1000, 3000)
                            for name, motor in self.motors.items()}
        self.registers = {
            "Goal_Position": {"shoulder_lift": 2036, "elbow_flex": 1994},
            "Torque_Enable": dict.fromkeys(BODY_NAMES, 1),
            "Moving": {"shoulder_lift": 0, "elbow_flex": 1},
            "Present_Position": dict.fromkeys(self.motors, 2000),
            "Status": dict.fromkeys(BODY_NAMES, 0),
            "Present_Load": dict.fromkeys(BODY_NAMES, 0x8403),
            "Present_Current": dict.fromkeys(BODY_NAMES, 0x8007),
            "CW_Dead_Zone": dict.fromkeys(BODY_NAMES, 1),
            "CCW_Dead_Zone": dict.fromkeys(BODY_NAMES, 1),
            "P_Coefficient": dict.fromkeys(BODY_NAMES, 16),
            "Minimum_Startup_Force": dict.fromkeys(BODY_NAMES, 16),
        }
        self.calls, self.writes = [], []
        self.error_register, self.after_read = None, None

    def _id_to_name(self, motor_id):
        return next(name for name, motor in self.motors.items() if motor.id == motor_id)

    def _normalize(self, values):
        return MotorsBus._normalize(self, values)

    def sync_read(self, register, names, **kwargs):
        self.calls.append((register, list(names), dict(kwargs)))
        if register == self.error_register:
            raise RuntimeError("mock register unavailable")
        values = {name: self.registers[register][name] for name in names}
        if self.after_read:
            self.after_read(register)
        return values

    def sync_write(self, *args, **kwargs):
        self.writes.append((args, kwargs))
        raise AssertionError("Body diagnostics must never write, enable torque or configure a motor.")

    write = sync_write
    enable_torque = sync_write
    disable_torque = sync_write
    configure_motors = sync_write

    def read_calibration(self):
        raise AssertionError("Body diagnostics must not reread full calibration EEPROM.")


class BodyMotorDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.adapter = SO101RobotAdapter(load_config("config.example.json").robot)
        self.bus = ReadOnlyBodyBus()
        self.adapter.robot = SimpleNamespace(
            bus=self.bus, calibration=deepcopy(self.bus.calibration),
            get_observation=Mock(side_effect=AssertionError("Do not take another position sample.")),
        )
        self.adapter.connected = True
        self.verify()

    def verify(self):
        self.adapter._verified_calibration_fingerprint = self.adapter.calibration_fingerprint()

    def test_default_body_evidence_is_read_only_selected_axes_and_zero_retries(self):
        with patch("so101_human_follow.robot_adapter.time.monotonic",
                   side_effect=(100.0, 100.01, *([100.01] * 7), 100.04)):
            result = self.adapter.read_body_feedback_observation()
        self.assertEqual([c[0] for c in self.bus.calls], [
            "Goal_Position", "Torque_Enable", "Moving", "Status", "Present_Load", "Present_Current",
            "CW_Dead_Zone", "CCW_Dead_Zone", "P_Coefficient", "Minimum_Startup_Force", "Present_Position",
        ])
        for _, names, kwargs in self.bus.calls[:-1]:
            self.assertEqual(names, BODY_NAMES)
            self.assertEqual(kwargs, {"normalize": False, "num_retry": 0})
        self.assertEqual(self.bus.calls[-1][1], list(self.bus.motors))
        self.assertEqual(self.bus.calls[-1][2], {"normalize": False, "num_retry": 0})
        self.assertEqual(set(result["motor_feedback"]), {SHOULDER, ELBOW})
        evidence = result["motor_feedback"][SHOULDER]
        self.assertEqual(evidence["goal_raw"], 2036)
        self.assertEqual(evidence["present_raw"], 2000)
        self.assertAlmostEqual(evidence["goal_position"], 3.6)
        self.assertAlmostEqual(evidence["position_resolution"], 0.1)
        self.assertEqual(evidence["read_at"], 100.0)
        self.assertTrue(evidence["torque_enabled"])
        self.assertFalse(evidence["moving"])
        self.assertTrue(result["motor_feedback"][ELBOW]["moving"])
        self.assertEqual(result["motor_diagnostics"][SHOULDER]["current_raw"], 0x8007)
        self.assertEqual(result["motor_diagnostics"][SHOULDER]["cw_dead_zone_raw"], 1)
        self.assertIsNone(result["diagnostic_error"])
        self.assertEqual(self.bus.writes, [])
        self.adapter.robot.get_observation.assert_not_called()

    def test_single_body_axis_never_reads_goals_or_configuration_of_the_other_axes(self):
        result = self.adapter.read_body_feedback_observation(joints=(SHOULDER,))
        self.assertEqual(set(result["motor_feedback"]), {SHOULDER})
        self.assertEqual(set(result["motor_diagnostics"]), {SHOULDER})
        self.assertTrue(all(c[1] == ["shoulder_lift"] for c in self.bus.calls[:-1]))
        self.assertEqual(self.bus.writes, [])

    def test_body_and_gaze_entry_axis_contracts_remain_separate(self):
        for invalid in ((), (SHOULDER, SHOULDER), [SHOULDER], ("shoulder_pan.pos",),
                        ("wrist_flex.pos",), (SHOULDER, None), ("gripper.pos",)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.adapter.read_body_feedback_observation(joints=invalid)
        for invalid in ((SHOULDER,), (ELBOW,), (SHOULDER, "shoulder_pan.pos")):
            with self.subTest(gaze=invalid), self.assertRaises(ValueError):
                self.adapter.read_gaze_probe_observation(joints=invalid)
        for invalid in (None, 0, 1, "true"):
            with self.subTest(diagnostics=invalid), self.assertRaises(ValueError):
                self.adapter.read_body_feedback_observation(diagnostics=invalid)
        self.assertEqual(self.bus.calls, [])
        self.assertEqual(self.bus.writes, [])

    def test_required_register_failure_is_not_retried_or_replaced_by_optional_data(self):
        for register in ("Goal_Position", "Torque_Enable", "Moving", "Present_Position"):
            with self.subTest(register=register):
                self.bus.calls.clear()
                self.bus.error_register = register
                with self.assertRaises(RuntimeError):
                    self.adapter.read_body_feedback_observation(joints=(SHOULDER,))
                matching = [c for c in self.bus.calls if c[0] == register]
                self.assertEqual(len(matching), 1)
                self.assertEqual(matching[0][2]["num_retry"], 0)
                self.assertEqual(self.bus.writes, [])

    def test_optional_unsupported_status_keeps_required_evidence_and_records_unknown(self):
        self.bus.error_register = "Status"
        result = self.adapter.read_body_feedback_observation(joints=(SHOULDER,))
        record = result["motor_diagnostics"][SHOULDER]
        self.assertIsNone(record["status_raw"])
        self.assertIn("Status", result["diagnostic_error"])
        self.assertTrue(record["diagnostic_errors"])
        self.assertEqual(record["load_raw"], 0x8403)
        self.assertEqual(result["motor_feedback"][SHOULDER]["goal_raw"], 2036)
        self.assertEqual(result["motor_feedback"][SHOULDER]["present_raw"], 2000)
        self.assertEqual(self.bus.calls[-1][0], "Present_Position")
        self.assertEqual(self.bus.writes, [])

    def test_optional_budget_is_bounded_and_never_refreshes_proof_timestamp(self):
        with patch("so101_human_follow.robot_adapter.time.monotonic", side_effect=(
                100.0, 100.01, 100.01, 100.02, *([100.10] * 5), 100.15)):
            result = self.adapter.read_body_feedback_observation(joints=(SHOULDER,))
        self.assertEqual([c[0] for c in self.bus.calls],
                         ["Goal_Position", "Torque_Enable", "Moving", "Status", "Present_Load", "Present_Position"])
        record = result["motor_diagnostics"][SHOULDER]
        self.assertIsNone(record["current_raw"])
        self.assertIn("budget exhausted", result["diagnostic_error"])
        self.assertEqual(len(record["diagnostic_errors"]), 5)
        self.assertEqual(result["motor_feedback"][SHOULDER]["read_at"], 100.0)
        self.assertEqual(record["finished_at"], 100.15)
        self.assertEqual(self.bus.writes, [])

    def test_malformed_optional_values_are_not_silently_zeroed(self):
        self.bus.registers["CW_Dead_Zone"]["shoulder_lift"] = True
        self.bus.registers["Present_Current"]["shoulder_lift"] = 65536
        result = self.adapter.read_body_feedback_observation(joints=(SHOULDER,))
        record = result["motor_diagnostics"][SHOULDER]
        self.assertIsNone(record["cw_dead_zone_raw"])
        self.assertIsNone(record["current_raw"])
        self.assertEqual(len(record["diagnostic_errors"]), 2)
        self.assertEqual(result["motor_feedback"][SHOULDER]["goal_raw"], 2036)

    def test_raw_goal_outside_calibration_cannot_become_a_clipped_false_goal(self):
        self.bus.registers["Goal_Position"]["shoulder_lift"] = 3001
        with self.assertRaisesRegex(RuntimeError, "Body motor goal is outside calibrated raw travel"):
            self.adapter.read_body_feedback_observation(joints=(SHOULDER,))
        self.assertEqual(self.bus.writes, [])

    def test_clipped_present_stays_visible_as_original_raw_evidence(self):
        self.bus.registers["Present_Position"]["shoulder_lift"] = 3001
        result = self.adapter.read_body_feedback_observation(joints=(SHOULDER,), diagnostics=False)
        self.assertEqual(result["raw_positions"][SHOULDER], 3001)
        self.assertEqual(result["motor_feedback"][SHOULDER]["present_raw"], 3001)
        self.assertEqual(result["positions"][SHOULDER], 100.0)
        self.assertIn(SHOULDER, result["clipped_joints"])
        self.assertNotIn("motor_diagnostics", result)
        self.assertEqual(self.bus.writes, [])

    def test_normalized_goal_respects_drive_direction_without_second_homing(self):
        self.bus.calibration["shoulder_lift"].drive_mode = 1
        self.adapter.robot.calibration = deepcopy(self.bus.calibration)
        self.verify()
        result = self.adapter.read_body_feedback_observation(joints=(SHOULDER,), diagnostics=False)
        self.assertAlmostEqual(result["motor_feedback"][SHOULDER]["goal_position"], -3.6)
        self.assertAlmostEqual(result["motor_feedback"][SHOULDER]["position_resolution"], 0.1)
        self.assertEqual(result["motor_feedback"][SHOULDER]["goal_raw"], 2036)

    def test_bus_or_calibration_change_during_read_rejects_mixed_evidence(self):
        def change_mode(register):
            if register == "Moving":
                self.bus.apply_drive_mode = False
        self.bus.after_read = change_mode
        with self.assertRaisesRegex(RuntimeError, "drive-mode normalization"):
            self.adapter.read_body_feedback_observation(joints=(SHOULDER,))
        self.assertEqual(self.bus.writes, [])


if __name__ == "__main__":
    unittest.main()
