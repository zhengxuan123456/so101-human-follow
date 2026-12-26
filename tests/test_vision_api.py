"""Exercise the local person-management API without a real camera or robot."""
from types import SimpleNamespace
import unittest

from so101_human_follow.web_app import create_app
from so101_human_follow.web_engine import ControlError


OWNER = "vision-owner-12345678"
PID = "abcdef01" * 4
TOKEN = "1:face-2:3"


class OfflineVision:
    robot_allowed = False
    config = SimpleNamespace(robot=SimpleNamespace(port="COM4", id="preview"))

    def __init__(self):
        self.calls = []
        self.owner = OWNER
        self.fault = None

    def has_lease(self, operator):
        return self.owner == operator

    def vision_status(self, operator):
        return dict(available=True, reason="", face_visible=True, body_visible=False,
                    visible_joints=[], camera_ready=True, can_edit=True, hand_visible=True,
                    name="示例", embeddings=["private"], frame="private", capture_token=TOKEN,
                    people=[dict(name="示例", id=PID, samples=2, preferred=True, template="private")])

    def enroll_face(self, operator, name, capture_token):
        if self.fault:
            raise self.fault
        if capture_token != TOKEN:
            raise ControlError("人脸已切换。")
        self.calls.append(("enroll", operator, name))
        return self.vision_status(operator)

    def prefer_face(self, operator, pid):
        self.calls.append(("prefer", operator, pid))
        return self.vision_status(operator)

    def delete_face(self, operator, pid):
        self.calls.append(("delete", operator, pid))
        return self.vision_status(operator)


class VisionApiTest(unittest.TestCase):
    def setUp(self):
        self.engine = OfflineVision()
        self.app = create_app(self.engine, control_token="vision-test")
        self.app.testing = True
        self.client = self.app.test_client()
        self.page = self.client.get("/")
        self.headers = {"X-Client-Id": OWNER, "Origin": "http://localhost"}

    def post(self, action, body, headers=None):
        return self.client.post("/api/vision/" + action, json=body,
                                headers=self.headers if headers is None else headers)

    def test_camera_only_owner_can_see_independent_status_without_cache_or_templates(self):
        self.assertIn(b"vision-ui.js", self.page.data)
        self.assertIn(b'id="visionConsent"', self.page.data)
        response = self.client.get("/api/vision/status", headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.assertIn("no-store", response.headers["Cache-Control"])
        self.assertNotIn(b"private", response.data)
        data = response.get_json()
        self.assertEqual(data["name"], "示例")
        self.assertEqual(data["capture_token"], TOKEN)
        self.assertTrue(data["face_visible"])
        self.assertFalse(data["body_visible"])
        self.assertTrue(data["hand_visible"])
        self.assertEqual(data["visible_joints"], [])
        self.assertEqual(self.engine.calls, [])

    def test_reads_and_edits_require_an_existing_live_owner_without_claiming_lease(self):
        for owner in (None, "other-client-12345678"):
            self.engine.owner = owner
            self.assertEqual(self.client.get("/api/vision/status", headers=self.headers).status_code, 409)
            for action in ("enroll", "delete", "prefer"):
                self.assertEqual(self.post(action, {}).status_code, 409)
        self.assertEqual(self.engine.calls, [])

    def test_origin_cookie_client_and_method(self):
        self.assertEqual(self.app.test_client().get("/api/vision/status", headers=self.headers).status_code, 403)
        self.assertEqual(self.client.get("/api/vision/status").status_code, 400)
        self.assertEqual(self.client.get("/api/vision/enroll", headers=self.headers).status_code, 405)
        for headers in ({"X-Client-Id": OWNER}, {**self.headers, "Origin": "https://example.org"}):
            self.assertEqual(self.post("enroll", {"name": "示例", "consent": True}, headers).status_code, 403)
        self.assertEqual(self.engine.calls, [])

    def test_enrollment_requires_consent_and_rejects_uploaded_or_unexpected_data(self):
        body = {"name": "示例", "consent": True, "capture_token": TOKEN}
        for invalid in (None, [], {}, {"name": "示例"}, *({**body, "consent": c} for c in (1, "true", False)),
                        {**body, "image": "data:"}, {**body, "arm": True},
                        *({**body, "name": n} for n in ([], 1, None, " " * 3, "a" * 33, "<b>", "..."))):
            self.assertEqual(self.post("enroll", invalid).status_code, 400)
        for action in ("delete", "prefer"):
            for invalid in ({}, {"person_id": "x"}, {"person_id": 2}, {"person_id": PID, "motion": True}):
                self.assertEqual(self.post(action, invalid).status_code, 400)
        self.assertEqual(self.post("delete", {"person_id": None}).status_code, 400)
        self.assertEqual(self.engine.calls, [])

    def test_enroll_prefer_unprefer_delete(self):
        for action, body in (("enroll", {"name": " Ａ·样本 ", "consent": True, "capture_token": TOKEN}),
                             ("prefer", {"person_id": PID}), ("prefer", {"person_id": None}),
                             ("delete", {"person_id": PID})):
            response = self.post(action, body)
            self.assertEqual(response.status_code, 200)
            self.assertNotIn(b"private", response.data)
        self.assertEqual(self.engine.calls, [("enroll", OWNER, "A·样本"), ("prefer", OWNER, PID),
                                            ("prefer", OWNER, None), ("delete", OWNER, PID)])

    def test_enroll_requires_the_preview_token_and_forwards_it_unchanged(self):
        payload = {"name": "示例", "consent": True}
        self.assertEqual(self.post("enroll", payload).status_code, 400)
        for token in ("", " ", 1, None, ["a"], "x"*257):
            self.assertEqual(self.post("enroll", {**payload, "capture_token": token}).status_code, 400)
        self.assertEqual(self.post("enroll", {**payload, "capture_token": "1:face-2:2"}).status_code, 409)
        self.assertEqual(self.engine.calls, [])

    def test_engine_rejection_and_unexpected_errors_do_not_log_personal_details(self):
        payload = {"name": "示例", "consent": True, "capture_token": TOKEN}
        self.engine.fault = ControlError("等待相机画面。")
        with self.assertNoLogs("so101_human_follow.web_app", level="WARNING"):
            response = self.post("enroll", payload)
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.get_json()["error"], "等待相机画面。")
        self.engine.fault = RuntimeError("示例")
        with self.assertLogs("so101_human_follow.web_app", level="WARNING") as log:
            response = self.post("enroll", payload)
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("示例", str(log.output) + response.get_json()["error"])
