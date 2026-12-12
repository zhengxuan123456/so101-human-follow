import unittest
from types import SimpleNamespace

from so101_human_follow.web_app import create_app


class PassiveCompanionDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        class Engine:
            robot_allowed = True
            config = SimpleNamespace(robot=SimpleNamespace(port="COM4", id="test-arm"))

            def heartbeat(self, _client_id):
                raise AssertionError("Passive diagnostics must not refresh or claim the operator lease")

            def disarm(self, _reason):
                raise AssertionError("Passive diagnostics must not stop a motion")

            def companion_status(self):
                return {
                    "ok": True,
                    "companion": {"enabled": True, "state": "moving", "reason": "正在看着你"},
                    "robot_connected": True,
                    "robot_state": "CONNECTED_DISARMED",
                    "motion_epoch": 7,
                    "last_motion_age_s": 0.05,
                    "lease_active": True,
                }

        self.app = create_app(Engine(), control_token="diagnostics-test-token")
        self.app.config.update(TESTING=True)
        self.headers = {"X-Client-Id": "passive_client_123456"}

    def test_diagnostic_reader_cannot_take_control_or_stop_motion(self):
        client = self.app.test_client()
        client.get("/")
        response = client.get("/api/companion/status", headers=self.headers)
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertTrue(payload["companion"]["enabled"])
        self.assertTrue(payload["lease_active"])
        self.assertNotIn("operator_client", payload)
        self.assertNotIn("client_id", payload)

    def test_diagnostics_require_the_existing_local_session(self):
        client = self.app.test_client()
        self.assertEqual(client.get("/api/companion/status", headers=self.headers).status_code, 403)
        client.get("/")
        self.assertEqual(client.get("/api/companion/status").status_code, 400)

    def test_non_local_host_remains_rejected(self):
        client = self.app.test_client()
        client.get("/")
        self.assertEqual(client.get(
            "/api/companion/status", headers={**self.headers, "Host": "example.invalid"},
        ).status_code, 403)


if __name__ == "__main__":
    unittest.main()
