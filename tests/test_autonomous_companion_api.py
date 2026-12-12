"""HTTP mode validation; no robot, camera or external model is opened."""
import unittest
from types import SimpleNamespace

from so101_human_follow.web_app import create_app


class AutonomousCompanionApiTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.engine = SimpleNamespace(
            robot_allowed=True,
            config=SimpleNamespace(robot=SimpleNamespace(port="COM4", id="test-arm")),
            heartbeat=lambda client_id: True,
            set_companion=lambda **kwargs: self.calls.append(kwargs) or {"ok": True},
        )
        self.app = create_app(self.engine, control_token="test-companion-token")
        self.app.config.update(TESTING=True)
        self.client = self.app.test_client()
        self.client.get("/")
        self.headers = {"X-Client-Id": "autonomous_test_client", "Origin": "http://localhost"}
        self.payload = {"enabled": True, "expected_epoch": 5, "allow_unoccupied_idle": True}

    def test_explicit_autonomy_reaches_engine_and_search_choice_is_preserved(self):
        response = self.client.post("/api/companion", headers=self.headers,
                                    json={**self.payload, "autonomous": True, "allow_unoccupied_idle": False})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(self.calls[0]["autonomous"])
        self.assertFalse(self.calls[0]["allow_unoccupied_idle"])
        self.assertEqual(self.calls[0]["expected_epoch"], 5)

    def test_legacy_request_does_not_enable_autonomous_motion(self):
        response = self.client.post("/api/companion", headers=self.headers, json=self.payload)
        self.assertEqual(response.status_code, 200)
        self.assertFalse(self.calls[0]["autonomous"])

    def test_non_boolean_autonomy_is_rejected_without_scheduling_motion(self):
        for value in (None, 1, "true", [], {}):
            with self.subTest(value=value):
                response = self.client.post("/api/companion", headers=self.headers,
                                            json={**self.payload, "autonomous": value})
                self.assertEqual(response.status_code, 400)
        self.assertEqual(self.calls, [])

    def test_epoch_and_origin_guards_remain_required(self):
        self.assertEqual(self.client.post("/api/companion", headers=self.headers,
                         json={"enabled": True, "autonomous": True}).status_code, 400)
        self.assertEqual(self.client.post("/api/companion", headers={"X-Client-Id": "autonomous_test_client"},
                         json={**self.payload, "autonomous": True}).status_code, 403)
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
