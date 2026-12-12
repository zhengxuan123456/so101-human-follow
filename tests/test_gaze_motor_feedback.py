from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from so101_human_follow.config import ALL_JOINTS, load_config
from so101_human_follow.robot_adapter import SO101RobotAdapter, _make_lerobot_importable


_make_lerobot_importable()
from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus
from lerobot.motors.motors_bus import MotorsBus


YAW, PITCH = "shoulder_pan.pos", "wrist_flex.pos"
NAMES = ["shoulder_pan", "wrist_flex"]


class ReadOnlyFeedbackBus:
    """Use the real SDK normalization with an in-memory register transport."""

    is_connected = True
    apply_drive_mode = True

    def __init__(self):
        self.motors = {
            joint.removesuffix(".pos"): Motor(
                index, "sts3215",
                MotorNormMode.RANGE_0_100 if joint == "gripper.pos" else MotorNormMode.RANGE_M100_100,
            ) for index, joint in enumerate(ALL_JOINTS, 1)
        }
        self.calibration = {
            name: MotorCalibration(motor.id, 0, 173, 1000, 3000) for name, motor in self.motors.items()
        }
        self.registers = {
            "Goal_Position": {name: 2001 for name in NAMES},
            "Torque_Enable": {name: 1 for name in NAMES},
            "Moving": {name: 0 for name in NAMES},
            "Present_Position": dict.fromkeys(self.motors, 2000),
        }
        self.calls, self.writes = [], []
        self.after_read = None
        self.error_register = None

    def _id_to_name(self, motor_id):
        return next(name for name, motor in self.motors.items() if motor.id == motor_id)

    def _normalize(self, values):
        return MotorsBus._normalize(self, values)

    def sync_read(self, register, names, **kwargs):
        self.calls.append((register, list(names), dict(kwargs)))
        if register == self.error_register:
            raise KeyError("unsupported register")
        values = dict(self.registers[register])
        expected = set(self.motors) if register == "Present_Position" else set(NAMES)
        if set(values) == expected:
            values = {name: values[name] for name in names}
        if self.after_read is not None:
            self.after_read(register)
        return values

    def sync_write(self, *args, **kwargs):
        self.writes.append((args, kwargs))
        raise AssertionError("Motor feedback must never write a register.")

    write = sync_write
    enable_torque = sync_write
    disable_torque = sync_write

    def read_calibration(self):
        raise AssertionError("Motor feedback must never read EEPROM calibration.")


class SDKRetryFeedbackBus(ReadOnlyFeedbackBus):
    """Exercise the actual SDK retry loop with only packet transport mocked."""

    protocol_version = 0
    _has_different_ctrl_tables = False
    _comm_success = 0
    model_ctrl_table = FeetechMotorsBus.model_ctrl_table
    model_encoding_table = FeetechMotorsBus.model_encoding_table
    normalized_data = FeetechMotorsBus.normalized_data
    _get_motors_list = MotorsBus._get_motors_list
    _assert_protocol_is_compatible = FeetechMotorsBus._assert_protocol_is_compatible
    _decode_sign = FeetechMotorsBus._decode_sign
    _is_comm_success = MotorsBus._is_comm_success
    _setup_sync_reader = MotorsBus._setup_sync_reader
    _sync_read = MotorsBus._sync_read

    def __init__(self):
        super().__init__()
        self.outcomes = {}
        self.attempts = []
        self.after_attempt = None
        self.snapshot = {}
        self.packet_handler = SimpleNamespace(getTxRxResult=lambda result: f"fake transport result {result}")
        self.sync_reader = Mock()
        self.sync_reader.txRxPacket.side_effect = self.packet_attempt
        self.sync_reader.getData.side_effect = lambda motor_id, address, length: self.snapshot[motor_id]

    def _id_to_model(self, motor_id):
        return self.motors[self._id_to_name(motor_id)].model

    def packet_attempt(self):
        address = self.sync_reader.start_address
        register = next(name for name in self.registers
                        if self.model_ctrl_table["sts3215"][name][0] == address)
        outcomes = self.outcomes.get(register, [])
        result = outcomes.pop(0) if outcomes else self._comm_success
        self.attempts.append((register, result))
        if self.after_attempt is not None:
            self.after_attempt(register, result)
        if result == self._comm_success:
            self.snapshot = {self.motors[name].id: value for name, value in self.registers[register].items()}
        return result

    def sync_read(self, register, names, **kwargs):
        self.calls.append((register, list(names), dict(kwargs)))
        return MotorsBus.sync_read(self, register, names, **kwargs)


class GazeMotorFeedbackTest(unittest.TestCase):
    def setUp(self):
        self.adapter = SO101RobotAdapter(load_config("config.example.json").robot)
        self.bus = ReadOnlyFeedbackBus()
        self.adapter.robot = SimpleNamespace(
            bus=self.bus, calibration=deepcopy(self.bus.calibration),
            get_observation=Mock(side_effect=AssertionError("Do not take a second position sample.")),
        )
        self.adapter.connected = True
        self.verify()

    def verify(self):
        self.adapter._verified_calibration_fingerprint = self.adapter.calibration_fingerprint()

    def test_read_order_axes_bounded_retry_and_sample_evidence_are_read_only(self):
        with patch("so101_human_follow.robot_adapter.time.monotonic", side_effect=(100.0, 100.08)):
            result = self.adapter.read_gaze_probe_observation()
        self.assertEqual([call[0] for call in self.bus.calls],
                         ["Goal_Position", "Torque_Enable", "Moving", "Present_Position"])
        for _, names, kwargs in self.bus.calls[:3]:
            self.assertEqual(names, NAMES)
            self.assertEqual(kwargs, {"normalize": False, "num_retry": 1})
        self.assertEqual(self.bus.calls[-1][1], [joint.removesuffix(".pos") for joint in ALL_JOINTS])
        self.assertEqual(self.bus.calls[-1][2], {"normalize": False, "num_retry": 1})
        self.assertEqual(set(result["motor_feedback"]), {YAW, PITCH})
        for joint in (YAW, PITCH):
            evidence = result["motor_feedback"][joint]
            self.assertEqual(evidence["goal_raw"], 2001)
            self.assertEqual(evidence["present_raw"], result["raw_positions"][joint])
            self.assertAlmostEqual(evidence["goal_position"], 0.1)
            self.assertAlmostEqual(evidence["position_resolution"], 0.1)
            self.assertTrue(evidence["torque_enabled"])
            self.assertFalse(evidence["moving"])
            self.assertEqual(evidence["read_at"], 100.0)
        self.assertEqual(result["clipped_joints"], ())
        self.assertEqual(self.bus.writes, [])
        self.adapter.robot.get_observation.assert_not_called()

    def test_goal_normalization_preserves_sdk_drive_direction_and_raw_quantization(self):
        for name in NAMES:
            self.bus.calibration[name].drive_mode = 1
            self.adapter.robot.calibration[name].drive_mode = 1
            self.bus.registers["Goal_Position"][name] = 2234
            self.bus.registers["Present_Position"][name] = 2210
        self.verify()
        result = self.adapter.read_gaze_probe_observation()
        for joint in (YAW, PITCH):
            evidence = result["motor_feedback"][joint]
            self.assertAlmostEqual(evidence["goal_position"], -23.4)
            self.assertAlmostEqual(result["positions"][joint], -21.0)
            self.assertAlmostEqual(abs(evidence["goal_position"] - result["positions"][joint]),
                                   abs(evidence["goal_raw"] - evidence["present_raw"]) * evidence["position_resolution"])
        self.assertEqual(self.bus.calibration["wrist_flex"].homing_offset, 173)

    def test_goal_reports_quantized_register_not_the_unquantized_software_request(self):
        for name in NAMES:
            self.bus.calibration[name].range_max = 3582
            self.adapter.robot.calibration[name].range_max = 3582
        self.verify()
        motor_id = self.bus.motors["shoulder_pan"].id
        requested = 0.123
        raw_goal = MotorsBus._unnormalize(self.bus, {motor_id: requested})[motor_id]
        self.bus.registers["Goal_Position"]["shoulder_pan"] = raw_goal
        evidence = self.adapter.read_gaze_probe_observation()["motor_feedback"][YAW]
        self.assertEqual(evidence["goal_raw"], raw_goal)
        self.assertAlmostEqual(evidence["position_resolution"], 200.0 / 2582)
        self.assertNotEqual(evidence["goal_position"], requested)
        self.assertLess(abs(evidence["goal_position"] - requested), evidence["position_resolution"])

    def test_resolution_uses_supported_normalization_mode_and_inward_endpoint_tick(self):
        self.bus.motors["shoulder_pan"].norm_mode = MotorNormMode.RANGE_0_100
        for raw in (1000, 3000):
            with self.subTest(raw=raw):
                self.bus.registers["Goal_Position"]["shoulder_pan"] = raw
                evidence = self.adapter.read_gaze_probe_observation()["motor_feedback"][YAW]
                self.assertAlmostEqual(evidence["position_resolution"], 0.05)
                self.assertEqual(evidence["goal_position"], 0.0 if raw == 1000 else 100.0)

    def test_disabled_or_moving_are_real_boolean_evidence_not_silently_settled(self):
        self.bus.registers["Torque_Enable"]["wrist_flex"] = 0
        self.bus.registers["Moving"]["wrist_flex"] = 1
        evidence = self.adapter.read_gaze_probe_observation()["motor_feedback"][PITCH]
        self.assertIs(evidence["torque_enabled"], False)
        self.assertIs(evidence["moving"], True)

    def test_missing_extra_or_nonintegral_register_values_are_rejected(self):
        for register in ("Goal_Position", "Torque_Enable", "Moving"):
            for invalid in ({"shoulder_pan": 1}, {**dict.fromkeys(NAMES, 1), "unexpected": 1},
                            dict.fromkeys(NAMES, 1.0), dict.fromkeys(NAMES, True)):
                with self.subTest(register=register, invalid=invalid):
                    original = self.bus.registers[register]
                    self.bus.registers[register] = invalid
                    with self.assertRaises(RuntimeError):
                        self.adapter.read_gaze_probe_observation()
                    self.bus.registers[register] = original
        self.assertEqual(self.bus.writes, [])

    def test_unknown_status_and_unsupported_moving_register_are_errors(self):
        for register in ("Torque_Enable", "Moving"):
            for invalid in (-1, 2, None, "0"):
                with self.subTest(register=register, invalid=invalid):
                    self.bus.registers[register]["wrist_flex"] = invalid
                    with self.assertRaises(RuntimeError):
                        self.adapter.read_gaze_probe_observation()
            self.bus.registers[register]["wrist_flex"] = 0
        for register in ("Goal_Position", "Torque_Enable", "Moving", "Present_Position"):
            with self.subTest(failed_read=register):
                self.bus.error_register = register
                with self.assertRaises(RuntimeError):
                    self.adapter.read_gaze_probe_observation()

    def test_out_of_range_goal_cannot_be_clipped_into_a_false_acknowledgement(self):
        for invalid in (999, 3001, -1, 65535):
            with self.subTest(raw_goal=invalid):
                self.bus.registers["Goal_Position"]["wrist_flex"] = invalid
                with self.assertRaisesRegex(RuntimeError, "outside calibrated raw travel"):
                    self.adapter.read_gaze_probe_observation()

    def test_present_raw_evidence_and_clipping_still_come_from_the_final_batch(self):
        self.bus.registers["Present_Position"]["wrist_flex"] = 999
        # Only mutate after the final transport sample has been copied.
        def after_read(register):
            if register == "Present_Position":
                self.bus.registers["Present_Position"]["wrist_flex"] = 2200
        self.bus.after_read = after_read
        result = self.adapter.read_gaze_probe_observation()
        self.assertEqual(result["motor_feedback"][PITCH]["present_raw"], 999)
        self.assertEqual(result["positions"][PITCH], -100.0)
        self.assertEqual(result["clipped_joints"], (PITCH,))

    def test_normalization_failure_or_invalid_goal_resolution_is_rejected(self):
        original = self.bus._normalize
        for invalid in ({}, {1: float("nan"), 4: 0.0}, {1: 0.0, 4: 0.0}):
            def normalize(values):
                return invalid if len(values) == 2 else original(values)
            with self.subTest(invalid=invalid), patch.object(self.bus, "_normalize", side_effect=normalize):
                with self.assertRaises(RuntimeError):
                    self.adapter.read_gaze_probe_observation()

    def test_disconnected_unsupported_modes_and_changed_calibration_refuse_evidence(self):
        self.adapter.connected = False
        with self.assertRaises(RuntimeError):
            self.adapter.read_gaze_probe_observation()
        self.adapter.connected = True
        self.bus.motors["shoulder_pan"].norm_mode = MotorNormMode.DEGREES
        with self.assertRaises(RuntimeError):
            self.adapter.read_gaze_probe_observation()
        self.assertEqual(self.bus.calls, [])
        self.bus.motors["shoulder_pan"].norm_mode = MotorNormMode.RANGE_M100_100
        def change_after_goal(register):
            if register == "Goal_Position":
                self.bus.calibration["wrist_flex"].drive_mode = 1
        self.bus.after_read = change_after_goal
        with self.assertRaises(RuntimeError):
            self.adapter.read_gaze_probe_observation()

    def test_sample_clock_is_not_replaced_with_processing_completion_time(self):
        with patch("so101_human_follow.robot_adapter.time.monotonic", side_effect=(100.0, 100.8)):
            result = self.adapter.read_gaze_probe_observation()
        self.assertEqual(result["motor_feedback"][YAW]["read_at"], 100.0)
        for clock in ((float("nan"),), (100.0, 99.0)):
            with self.subTest(clock=clock), patch(
                "so101_human_follow.robot_adapter.time.monotonic", side_effect=clock,
            ), self.assertRaises(RuntimeError):
                self.adapter.read_gaze_probe_observation()

    def use_sdk_retry_bus(self):
        self.bus = SDKRetryFeedbackBus()
        self.adapter.robot.bus = self.bus
        self.adapter.robot.calibration = deepcopy(self.bus.calibration)
        self.verify()

    def test_sdk_retries_one_dropped_packet_without_reading_cached_data_or_retiming(self):
        for register in ("Goal_Position", "Torque_Enable", "Moving"):
            with self.subTest(register=register):
                self.use_sdk_retry_bus()
                self.bus.outcomes[register] = [-1, 0]
                clock = [100.0]

                def after_attempt(name, result):
                    clock[0] += 0.051 if result else 0.002
                    if name == "Goal_Position" and result:
                        self.bus.registers["Goal_Position"] = dict.fromkeys(NAMES, 2002)

                self.bus.after_attempt = after_attempt
                with patch("so101_human_follow.robot_adapter.time.monotonic", side_effect=lambda: clock[0]):
                    result = self.adapter.read_gaze_probe_observation()
                self.assertEqual([item for item in self.bus.attempts if item[0] == register],
                                 [(register, -1), (register, 0)])
                self.assertEqual(len(self.bus.attempts), 5)
                self.assertEqual(self.bus.sync_reader.getData.call_count, 12)
                self.assertEqual(result["motor_feedback"][YAW]["read_at"], 100.0)
                self.assertGreater(clock[0] - result["motor_feedback"][YAW]["read_at"], 0.05)
                expected_goal = 2002 if register == "Goal_Position" else 2001
                self.assertEqual(result["motor_feedback"][YAW]["goal_raw"], expected_goal)
                self.assertEqual(self.bus.writes, [])

    def test_sdk_stops_after_two_failed_attempts_and_never_uses_prior_register_data(self):
        for register in ("Goal_Position", "Torque_Enable", "Moving"):
            with self.subTest(register=register):
                self.use_sdk_retry_bus()
                self.bus.outcomes[register] = [-1, -1, 0]
                self.bus.snapshot = {self.bus.motors[name].id: 0 for name in NAMES}
                with self.assertRaisesRegex(RuntimeError, f"Could not read gaze motor feedback {register}"):
                    self.adapter.read_gaze_probe_observation()
                self.assertEqual([item for item in self.bus.attempts if item[0] == register],
                                 [(register, -1), (register, -1)])
                self.assertEqual(self.bus.outcomes[register], [0])
                self.assertNotIn("Present_Position", [call[0] for call in self.bus.calls])
                prior_registers = ("Goal_Position", "Torque_Enable", "Moving").index(register)
                self.assertEqual(self.bus.sync_reader.getData.call_count, prior_registers * 2)
                self.assertEqual(self.bus.writes, [])

    def test_sdk_present_position_bounded_retry_normalizes_only_the_successful_raw_batch(self):
        self.use_sdk_retry_bus()
        self.bus.outcomes["Present_Position"] = [-1, 0]
        # Leave a prior response in the SDK buffer. A failed packet must not
        # expose it, and the second successful packet supplies all six values.
        self.bus.snapshot = {motor.id: 1001 for motor in self.bus.motors.values()}

        def after_attempt(register, result):
            if register == "Present_Position" and result:
                self.bus.registers[register] = dict.fromkeys(self.bus.motors, 2004)

        self.bus.after_attempt = after_attempt
        with patch.object(self.bus, "_normalize", wraps=self.bus._normalize) as normalize:
            observation = self.adapter.read_calibration_observation()
        self.assertEqual(self.bus.attempts, [("Present_Position", -1), ("Present_Position", 0)])
        self.assertEqual(self.bus.sync_reader.getData.call_count, 6)
        normalize.assert_called_once_with({motor.id: 2004 for motor in self.bus.motors.values()})
        self.assertTrue(all(value == 2004 for value in observation["raw_positions"].values()))
        self.assertAlmostEqual(observation["positions"][YAW], 0.4)
        self.assertAlmostEqual(observation["positions"]["gripper.pos"], 50.2)
        self.assertEqual(self.bus.calls[-1][2], {"normalize": False, "num_retry": 1})
        self.adapter.robot.get_observation.assert_not_called()
        self.assertEqual(self.bus.writes, [])

    def test_sdk_present_position_stops_after_two_failures_without_normalizing_stale_data(self):
        self.use_sdk_retry_bus()
        self.bus.outcomes["Present_Position"] = [-1, -1, 0]
        self.bus.snapshot = {motor.id: 1001 for motor in self.bus.motors.values()}
        with patch.object(self.bus, "_normalize", wraps=self.bus._normalize) as normalize, \
                self.assertRaisesRegex(RuntimeError, "Could not read raw calibration positions"):
            self.adapter.read_calibration_observation()
        self.assertEqual([item for item in self.bus.attempts if item[0] == "Present_Position"],
                         [("Present_Position", -1), ("Present_Position", -1)])
        self.assertEqual(self.bus.outcomes["Present_Position"], [0])
        self.assertEqual(self.bus.calls[-1][2], {"normalize": False, "num_retry": 1})
        normalize.assert_not_called()
        self.assertEqual(self.bus.sync_reader.getData.call_count, 0)
        self.adapter.robot.get_observation.assert_not_called()
        self.assertEqual(self.bus.writes, [])

    def test_single_axis_ignores_the_other_axes_unissued_zero_goal(self):
        for selected, unselected in ((YAW, PITCH), (PITCH, YAW)):
            with self.subTest(selected=selected):
                self.bus.calls.clear()
                self.bus.registers["Goal_Position"] = dict.fromkeys(NAMES, 0)
                self.bus.registers["Goal_Position"][selected.removesuffix(".pos")] = 2001
                result = self.adapter.read_gaze_probe_observation(joints=(selected,))
                self.assertEqual(set(result["motor_feedback"]), {selected})
                self.assertNotIn(unselected, result["motor_feedback"])
                for _, names, kwargs in self.bus.calls[:3]:
                    self.assertEqual(names, [selected.removesuffix(".pos")])
                    self.assertEqual(kwargs, {"normalize": False, "num_retry": 1})
                self.assertEqual(self.bus.calls[-1][0], "Present_Position")
                self.assertEqual(set(result["raw_positions"]), set(ALL_JOINTS))
                self.assertEqual(set(result["raw_limits"]), set(ALL_JOINTS))
                self.assertEqual(self.bus.calls[-1][1], [joint.removesuffix(".pos") for joint in ALL_JOINTS])

    def test_selected_axis_zero_goal_is_rejected_with_actual_raw_values(self):
        for selected in (YAW, PITCH):
            with self.subTest(selected=selected):
                self.bus.registers["Goal_Position"][selected.removesuffix(".pos")] = 0
                with self.assertRaisesRegex(RuntimeError, "goal_raw=0, present_raw=2000, limits=\\[1000, 3000\\]"):
                    self.adapter.read_gaze_probe_observation(joints=(selected,))

    def test_invalid_axis_requests_are_rejected_without_any_bus_read(self):
        for joints in ((), [YAW], YAW, (YAW, YAW), ("gripper.pos",), (YAW, None)):
            with self.subTest(joints=joints), self.assertRaises(ValueError):
                self.adapter.read_gaze_probe_observation(joints=joints)
        for diagnostics in (0, 1, "true", None):
            with self.subTest(diagnostics=diagnostics), self.assertRaises(ValueError):
                self.adapter.read_gaze_probe_observation(diagnostics=diagnostics)
        self.assertEqual(self.bus.calls, [])

    def add_diagnostic_registers(self):
        self.bus.registers.update(
            Status=dict.fromkeys(NAMES, 4), Present_Load=dict.fromkeys(NAMES, 0x8403),
            Present_Current=dict.fromkeys(NAMES, 0x8007),
            CW_Dead_Zone=dict.fromkeys(NAMES, 12), CCW_Dead_Zone=dict.fromkeys(NAMES, 9),
            P_Coefficient=dict.fromkeys(NAMES, 16), Minimum_Startup_Force=dict.fromkeys(NAMES, 28),
        )

    def test_optional_diagnostics_read_only_the_selected_axis_before_the_final_positions(self):
        self.add_diagnostic_registers()
        with patch("so101_human_follow.robot_adapter.time.monotonic",
                   side_effect=(100.0, 100.04, *([100.04] * 7), 100.24)):
            result = self.adapter.read_gaze_probe_observation(joints=(PITCH,), diagnostics=True)
        self.assertEqual([call[0] for call in self.bus.calls],
                         ["Goal_Position", "Torque_Enable", "Moving", "Status", "Present_Load",
                          "Present_Current", "CW_Dead_Zone", "CCW_Dead_Zone", "P_Coefficient",
                          "Minimum_Startup_Force", "Present_Position"])
        for _, names, kwargs in self.bus.calls[3:-1]:
            self.assertEqual(names, ["wrist_flex"])
            self.assertEqual(kwargs, {"normalize": False, "num_retry": 0})
        record = result["motor_diagnostics"][PITCH]
        self.assertEqual(record["status_raw"], 4)
        self.assertEqual(record["load_raw"], 0x8403)
        self.assertEqual(record["current_raw"], 0x8007)
        self.assertEqual(record["cw_dead_zone_raw"], 12)
        self.assertEqual(record["ccw_dead_zone_raw"], 9)
        self.assertEqual(record["p_coefficient_raw"], 16)
        self.assertEqual(record["minimum_startup_force_raw"], 28)
        self.assertEqual(record["read_at"], 100.04)
        self.assertEqual(record["finished_at"], 100.24)
        self.assertEqual(result["motor_feedback"][PITCH]["read_at"], 100.0)
        self.assertEqual(record["diagnostic_errors"], [])
        self.assertIsNone(result["diagnostic_error"])
        self.assertEqual(set(result["raw_positions"]), set(ALL_JOINTS))
        self.assertEqual(self.bus.writes, [])

    def test_failed_optional_diagnostic_is_unknown_and_does_not_replace_required_evidence(self):
        self.add_diagnostic_registers()
        self.bus.error_register = "Present_Load"
        result = self.adapter.read_gaze_probe_observation(joints=(PITCH,), diagnostics=True)
        record = result["motor_diagnostics"][PITCH]
        self.assertIsNone(record["load_raw"])
        self.assertEqual(record["current_raw"], 0x8007)
        self.assertIn("Present_Load", result["diagnostic_error"])
        self.assertTrue(record["diagnostic_errors"])
        self.assertEqual(self.bus.calls[-1][0], "Present_Position")
        self.assertTrue(result["motor_feedback"][PITCH]["torque_enabled"])
        self.bus.error_register = "Moving"
        with self.assertRaisesRegex(RuntimeError, "Could not read gaze motor feedback Moving"):
            self.adapter.read_gaze_probe_observation(joints=(PITCH,), diagnostics=True)

    def test_malformed_optional_diagnostic_never_becomes_a_false_zero_or_a_hard_read_failure(self):
        self.add_diagnostic_registers()
        self.bus.registers["Status"] = {"shoulder_pan": True, "wrist_flex": True}
        result = self.adapter.read_gaze_probe_observation(diagnostics=True)
        for record in result["motor_diagnostics"].values():
            self.assertIsNone(record["status_raw"])
            self.assertEqual(record["load_raw"], 0x8403)
            self.assertTrue(record["diagnostic_errors"])
        self.assertIn("Status", result["diagnostic_error"])
        self.assertEqual(self.bus.calls[-1][0], "Present_Position")

    def test_diagnostic_time_does_not_relabel_old_hardware_feedback_as_fresh(self):
        self.add_diagnostic_registers()
        with patch("so101_human_follow.robot_adapter.time.monotonic",
                   side_effect=(100.0, 100.05, *([100.05] * 7), 100.8)):
            result = self.adapter.read_gaze_probe_observation(joints=(PITCH,), diagnostics=True)
        evidence = result["motor_feedback"][PITCH]
        self.assertEqual(evidence["read_at"], 100.0)
        self.assertGreater(result["motor_diagnostics"][PITCH]["finished_at"] - evidence["read_at"], 0.25)

    def test_unsupported_motor_configuration_is_only_a_diagnostic_error(self):
        self.add_diagnostic_registers()
        for register in ("CW_Dead_Zone", "CCW_Dead_Zone", "P_Coefficient", "Minimum_Startup_Force"):
            self.bus.registers.pop(register)
        result = self.adapter.read_gaze_probe_observation(joints=(YAW,), diagnostics=True)
        record = result["motor_diagnostics"][YAW]
        for register, key in (("CW_Dead_Zone", "cw_dead_zone_raw"),
                              ("CCW_Dead_Zone", "ccw_dead_zone_raw"),
                              ("P_Coefficient", "p_coefficient_raw"),
                              ("Minimum_Startup_Force", "minimum_startup_force_raw")):
            self.assertIsNone(record[key])
            self.assertIn(register, result["diagnostic_error"])
        self.assertEqual(len(record["diagnostic_errors"]), 4)
        self.assertTrue(result["motor_feedback"][YAW]["torque_enabled"])
        self.assertEqual(result["motor_feedback"][YAW]["goal_raw"], 2001)
        self.assertEqual(self.bus.calls[-1][0], "Present_Position")
        self.assertEqual(self.bus.writes, [])

    def test_configuration_packet_failure_is_not_retried_by_the_real_sdk(self):
        self.bus = SDKRetryFeedbackBus()
        self.adapter.robot.bus = self.bus
        self.adapter.robot.calibration = deepcopy(self.bus.calibration)
        self.verify()
        self.add_diagnostic_registers()
        self.bus.outcomes["CW_Dead_Zone"] = [1, 0]
        result = self.adapter.read_gaze_probe_observation(joints=(YAW,), diagnostics=True)
        self.assertEqual([attempt for attempt in self.bus.attempts if attempt[0] == "CW_Dead_Zone"],
                         [("CW_Dead_Zone", 1)])
        self.assertEqual(self.bus.outcomes["CW_Dead_Zone"], [0])
        record = result["motor_diagnostics"][YAW]
        self.assertIsNone(record["cw_dead_zone_raw"])
        self.assertEqual(record["ccw_dead_zone_raw"], 9)
        self.assertIn("CW_Dead_Zone", result["diagnostic_error"])
        self.assertEqual(result["motor_feedback"][YAW]["goal_raw"], 2001)
        self.assertEqual(self.bus.calls[-1][0], "Present_Position")
        for register, names, kwargs in self.bus.calls[3:-1]:
            self.assertEqual(names, ["shoulder_pan"])
            self.assertEqual(kwargs, {"normalize": False, "num_retry": 0})
        self.assertEqual(self.bus.writes, [])

    def test_invalid_dead_zone_and_gain_values_remain_unknown(self):
        for register, key, invalid in (("CW_Dead_Zone", "cw_dead_zone_raw", 256),
                                       ("CCW_Dead_Zone", "ccw_dead_zone_raw", -1),
                                       ("P_Coefficient", "p_coefficient_raw", True),
                                       ("Minimum_Startup_Force", "minimum_startup_force_raw", 65536)):
            with self.subTest(register=register):
                self.add_diagnostic_registers()
                self.bus.registers[register] = dict.fromkeys(NAMES, invalid)
                result = self.adapter.read_gaze_probe_observation(joints=(YAW,), diagnostics=True)
                self.assertIsNone(result["motor_diagnostics"][YAW][key])
                self.assertIn(register, result["diagnostic_error"])
                self.assertTrue(result["motor_feedback"][YAW]["torque_enabled"])
                self.assertEqual(self.bus.writes, [])

    def test_slow_optional_diagnostics_stop_more_reads_and_keep_the_old_proof_age(self):
        self.add_diagnostic_registers()
        with patch("so101_human_follow.robot_adapter.time.monotonic", side_effect=(
                100.0, 100.02, 100.02, 100.03, 100.04, 100.05,
                100.13, 100.13, 100.13, 100.14)):
            result = self.adapter.read_gaze_probe_observation(joints=(YAW,), diagnostics=True)
        self.assertEqual([call[0] for call in self.bus.calls], [
            "Goal_Position", "Torque_Enable", "Moving", "Status", "Present_Load", "Present_Current",
            "CW_Dead_Zone", "Present_Position",
        ])
        record = result["motor_diagnostics"][YAW]
        self.assertEqual(record["cw_dead_zone_raw"], 12)
        self.assertIsNone(record["ccw_dead_zone_raw"])
        self.assertIsNone(record["p_coefficient_raw"])
        self.assertIsNone(record["minimum_startup_force_raw"])
        self.assertEqual(len(record["diagnostic_errors"]), 3)
        self.assertIn("budget exhausted", result["diagnostic_error"])
        self.assertEqual(result["motor_feedback"][YAW]["read_at"], 100.0)
        self.assertEqual(self.bus.writes, [])


if __name__ == "__main__":
    unittest.main()
