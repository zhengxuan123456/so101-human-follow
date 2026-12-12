"""Local session and camera consent boundaries; no worker, network or robot."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from so101_human_follow.web_app import create_app


class AgenticApiTests(unittest.TestCase):
    def setUp(self):
        self.heartbeats, self.clears, self.configures = [], [], []
        self.owner = True
        self.engine = SimpleNamespace(
            robot_allowed=False, config=SimpleNamespace(robot=SimpleNamespace(port="COM4", id="fake")),
            heartbeat=lambda c: self.heartbeats.append(c) is None and self.owner,
            agentic_observation=lambda **kw: {}, apply_agentic_behavior=lambda d: False,
            clear_agentic_behavior=lambda: self.clears.append(True),
        )
        self.settings = {"configured": False, "base_url": "https://model.example/v1"}
        self.service = SimpleNamespace(public_settings=lambda: dict(self.settings))
        self.raw = {"enabled": True, "vision_enabled": False, "graph_backend": "langgraph",
                    "state": "waiting", "reason_code": "companion_off", "running": False,
                    "last_decision": {"behavior": "listen", "decision_id": "d-1"}}

        def configure(**kwargs):
            self.configures.append(kwargs)
            self.raw.update(kwargs)

        self.runtime = SimpleNamespace(status=lambda: dict(self.raw), configure=configure,
                                       context_for_message=lambda: {})
        with patch("so101_human_follow.web_app.AgenticRuntime", return_value=self.runtime):
            self.app = create_app(self.engine, control_token="agentic-api-test", agent_service=self.service)
        self.app.config["TESTING"] = True
        self.client = self.app.test_client()
        self.client.get("/")
        self.headers = {"X-Client-Id": "agentic_offline_client", "Origin": "http://localhost"}

    def post(self, payload):
        return self.client.post("/api/agentic/settings", json=payload, headers=self.headers)

    def test_status_is_passive_and_normalizes_runtime_aliases(self):
        response = self.client.get("/api/agentic/status", headers=self.headers)
        self.assertEqual(response.status_code, 200)
        value = response.get_json()
        self.assertEqual(value["backend"], "langgraph")
        self.assertEqual(value["behavior"], "listen")
        self.assertFalse(value["vision_enabled"])
        self.assertFalse(self.heartbeats)
        self.assertFalse(self.configures)

    def test_status_requires_valid_session_client_and_loopback(self):
        self.assertEqual(self.app.test_client().get("/api/agentic/status", headers=self.headers).status_code, 403)
        self.assertEqual(self.client.get("/api/agentic/status").status_code, 400)
        self.assertEqual(self.client.get("/api/agentic/status", headers={**self.headers, "Host": "remote.invalid"}).status_code, 403)

    def test_camera_authorization_requires_configured_service_and_explicit_booleans(self):
        for payload in ({"enabled": True, "vision_enabled": True}, {"enabled": 1, "vision_enabled": False},
                        {"enabled": True}, {"enabled": True, "vision_enabled": False, "extra": True}):
            self.assertEqual(self.post(payload).status_code, 400)
        self.assertFalse(self.configures)
        self.settings["configured"] = True
        self.assertEqual(self.post({"enabled": False, "vision_enabled": True}).status_code, 400)
        self.assertEqual(self.post({"enabled": True, "vision_enabled": True}).status_code, 200)
        self.assertTrue(self.raw["vision_enabled"])
        self.assertEqual(len(self.clears), 1)

    def test_local_decision_setting_works_without_a_model_key(self):
        self.assertEqual(self.post({"enabled": True, "vision_enabled": False}).status_code, 200)
        self.assertEqual(self.post({"enabled": False, "vision_enabled": False}).status_code, 200)
        self.assertFalse(self.raw["enabled"])

    def test_settings_cannot_bypass_operator_or_origin(self):
        self.owner = False
        self.assertEqual(self.post({"enabled": True, "vision_enabled": False}).status_code, 409)
        self.owner = True
        self.assertEqual(self.client.post("/api/agentic/settings", json={"enabled": True, "vision_enabled": False},
                                         headers={**self.headers, "Origin": "https://remote.invalid"}).status_code, 403)
        self.assertFalse(self.configures)

    def test_displayed_destination_omits_credentials_and_query(self):
        self.settings["base_url"] = "https://name:private@model.example:444/v1?token=private#private"
        value = self.client.get("/api/agentic/status", headers=self.headers).get_json()
        self.assertEqual(value["model_service"], "https://model.example:444/v1")
        self.assertNotIn("private", str(value))


if __name__ == "__main__":
    unittest.main()
