import json
import logging
import math
import unittest

from so101_human_follow.robot_trace import trace_event


class RobotTraceTests(unittest.TestCase):
    def test_structured_event_is_bounded_and_excludes_private_payloads(self):
        logger = logging.getLogger("offline.trace")
        with self.assertLogs(logger, level="INFO") as captured:
            trace_event(logger, "body_feedback_changed", epoch=3, decision_id="safe-id",
                        api_key="private-secret", frame_jpeg=b"camera-private", text="chat-private",
                        nested={"authorization": "private-auth", "error": math.nan, "value": "a" * 300},
                        targets=[1] * 100)
        raw = captured.output[0].split("robot_event ", 1)[1]
        event = json.loads(raw)
        self.assertNotIn("private", raw)
        self.assertEqual(event["epoch"], 3)
        self.assertEqual(event["decision_id"], "safe-id")
        self.assertEqual(len(event["targets"]), 16)
        self.assertEqual(len(event["nested"]["value"]), 160)
        self.assertIsNone(event["nested"]["error"])
        self.assertTrue(event["run_id"])


if __name__ == "__main__":
    unittest.main()
