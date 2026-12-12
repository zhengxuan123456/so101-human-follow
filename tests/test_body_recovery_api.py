"""HTTP contract for explicit body recovery; no server or motor is opened."""
import unittest
from types import SimpleNamespace

from so101_human_follow.web_app import create_app
from so101_human_follow.web_engine import ControlError


class RecoveryEngine:
    def __init__(self):
        self.robot_allowed = True
        self.config = SimpleNamespace(robot=SimpleNamespace(port="COM4", id="offline_arm"))
        self.owner = None
        self.recovery_calls = []
        self.raise_recovery = False

    def heartbeat(self, client_id):
        if self.owner is None:
            self.owner = client_id
        return self.owner == client_id

    def status(self, client_id):
        return {"operator": self.owner == client_id, "motion_epoch": 17}

    def request_companion_body_recovery(self, *, client_id, expected_epoch):
        self.recovery_calls.append({"client_id": client_id, "expected_epoch": expected_epoch})
        if self.raise_recovery:
            raise ControlError("body recovery rejected by current motion epoch")
        return {"ok": True, "companion": {"enabled": True,
                "body_recovery": {"state": "queued", "phase": "queued"}}}


class BodyRecoveryApiTest(unittest.TestCase):
    path = "/api/companion/body/recover"

    def setUp(self):
        self.engine = RecoveryEngine()
        self.app = create_app(self.engine, control_token="offline-body-recovery-token")
        self.app.config.update(TESTING=True)
        self.client = self.app.test_client()
        self.client.get("/")
        self.headers = {"X-Client-Id": "body_recovery_owner_12345678", "Origin": "http://localhost"}

    def post(self, value, *, headers=None):
        return self.client.post(self.path, json=value, headers=self.headers if headers is None else headers)

    def test_explicit_request_forwards_only_epoch_and_owner_once(self):
        response = self.post({"expected_epoch": 17})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.engine.recovery_calls,
                         [{"client_id": self.headers["X-Client-Id"], "expected_epoch": 17}])
        self.assertEqual(response.get_json()["companion"]["body_recovery"]["state"], "queued")

    def test_zero_is_a_valid_epoch_at_the_http_boundary(self):
        self.assertEqual(self.post({"expected_epoch": 0}).status_code, 200)
        self.assertEqual(self.engine.recovery_calls[0]["expected_epoch"], 0)

    def test_rejects_missing_invalid_and_boolean_epochs_without_dispatch(self):
        for payload in ({}, {"expected_epoch": None}, {"expected_epoch": True},
                        {"expected_epoch": False}, {"expected_epoch": -1},
                        {"expected_epoch": 1.0}, {"expected_epoch": "17"}, [], "start"):
            with self.subTest(payload=payload):
                self.assertEqual(self.post(payload).status_code, 400)
        self.assertEqual(self.engine.recovery_calls, [])

    def test_external_proofs_targets_joint_selection_and_clearing_are_rejected(self):
        for key, value in (("verified", True), ("proof", {"success": True}),
                           ("clear_fault", True), ("joints", ["shoulder_lift.pos"]),
                           ("targets", {"shoulder_lift.pos": 25}), ("enabled", True)):
            with self.subTest(key=key):
                self.assertEqual(self.post({"expected_epoch": 17, key: value}).status_code, 400)
        self.assertEqual(self.engine.recovery_calls, [])

    def test_missing_json_is_rejected_without_dispatch(self):
        response = self.client.post(self.path, headers=self.headers)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.engine.recovery_calls, [])

    def test_non_json_body_is_rejected_without_dispatch(self):
        response = self.client.post(self.path, headers=self.headers, data="expected_epoch=17")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.engine.recovery_calls, [])

    def test_requires_the_local_page_cookie(self):
        fresh_client = self.app.test_client()
        response = fresh_client.post(self.path, json={"expected_epoch": 17}, headers=self.headers)
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.engine.recovery_calls, [])

    def test_requires_same_origin(self):
        for origin in (None, "https://example.invalid", "http://localhost:9999"):
            headers = {"X-Client-Id": self.headers["X-Client-Id"]}
            if origin is not None:
                headers["Origin"] = origin
            with self.subTest(origin=origin):
                self.assertEqual(self.post({"expected_epoch": 17}, headers=headers).status_code, 403)
        self.assertEqual(self.engine.recovery_calls, [])

    def test_requires_valid_client_identifier(self):
        for client in (None, "!", "short"):
            headers = {"Origin": "http://localhost"}
            if client is not None:
                headers["X-Client-Id"] = client
            with self.subTest(client=client):
                self.assertEqual(self.post({"expected_epoch": 17}, headers=headers).status_code, 400)
        self.assertEqual(self.engine.recovery_calls, [])

    def test_another_tab_cannot_start_recovery(self):
        self.client.get("/api/status", headers=self.headers)
        observer = self.app.test_client()
        observer.get("/")
        headers = {"X-Client-Id": "body_recovery_observer_12345678", "Origin": "http://localhost"}
        response = observer.post(self.path, json={"expected_epoch": 17}, headers=headers)
        self.assertEqual(response.status_code, 409)
        self.assertEqual(self.engine.recovery_calls, [])

    def test_engine_rejection_is_409_and_does_not_resend(self):
        self.engine.raise_recovery = True
        response = self.post({"expected_epoch": 17})
        self.assertEqual(response.status_code, 409)
        self.assertFalse(response.get_json()["ok"])
        self.assertIn("epoch", response.get_json()["error"])
        self.assertEqual(len(self.engine.recovery_calls), 1)

    def test_get_does_not_start_recovery(self):
        response = self.client.get(self.path, headers=self.headers)
        self.assertEqual(response.status_code, 405)
        self.assertEqual(self.engine.recovery_calls, [])

    def test_read_only_companion_status_cannot_dispatch_recovery(self):
        # GET /api/status may claim the normal operator lease; it still cannot
        # call the explicit recovery action.
        self.client.get("/api/status", headers=self.headers)
        self.assertEqual(self.engine.recovery_calls, [])


if __name__ == "__main__":
    unittest.main()
