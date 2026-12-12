from dataclasses import replace
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from so101_human_follow.config import ALL_JOINTS, load_config, validate_config
from so101_human_follow.robot_adapter import SO101RobotAdapter


class HorizontalConfigAndHoldTest(unittest.TestCase):
    def test_config_can_exclude_id4_without_altering_other_motion_limits(self):
        config = load_config("config.example.json")
        disabled = replace(config, robot=replace(config.robot, agent_excluded_joints=("wrist_flex.pos",)))
        validate_config(disabled)
        self.assertEqual(config.robot.agent_excluded_joints, ())
        self.assertEqual(disabled.safety.absolute_limits, config.safety.absolute_limits)

    def test_bad_exclusions_cannot_disable_every_joint_or_misspell_an_axis(self):
        config = load_config("config.example.json")
        for invalid in (ALL_JOINTS, ("wrist_flex",), ("wrist_flex.pos",) * 2, "wrist_flex.pos", (False,)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_config(replace(config, robot=replace(config.robot, agent_excluded_joints=invalid)))

    def test_stop_hold_reads_complete_feedback_but_writes_only_selected_yaw(self):
        adapter = SO101RobotAdapter(load_config("config.example.json").robot)
        adapter.connected = True
        adapter.robot = SimpleNamespace(bus=SimpleNamespace(sync_write=Mock()))
        positions = {joint: float(index) for index, joint in enumerate(ALL_JOINTS)}
        raw = {joint: 2000 + index for index, joint in enumerate(ALL_JOINTS)}
        adapter.read_positions = Mock(return_value=positions)
        adapter.read_calibration_observation = Mock(return_value={"positions": positions, "raw_positions": raw})
        self.assertEqual(adapter.hold_current(joints=(ALL_JOINTS[0],)), positions)
        adapter.robot.bus.sync_write.assert_called_once_with("Goal_Position", {"shoulder_pan": 0.0})
        adapter.robot.bus.sync_write.reset_mock()
        self.assertEqual(adapter.hold_raw_current(joints=(ALL_JOINTS[0],)), positions)
        adapter.robot.bus.sync_write.assert_called_once_with(
            "Goal_Position", {"shoulder_pan": 2000}, normalize=False, num_retry=0,
        )
        adapter.robot.bus.sync_write.reset_mock()
        for invalid in ((), ("wrist_flex",), (ALL_JOINTS[0],) * 2, "shoulder_pan.pos"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                adapter.hold_raw_current(joints=invalid)
        adapter.robot.bus.sync_write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
