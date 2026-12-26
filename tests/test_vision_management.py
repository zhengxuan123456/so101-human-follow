"""Local preview → enrollment → recognition → deletion, without real people or motors."""
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from so101_human_follow.config import load_config
from so101_human_follow.perception import identity
from so101_human_follow.perception.observation import FrameObservation, PoseDetection
from so101_human_follow.perception.runtime import AuxiliaryVision, LocalPeople
from so101_human_follow.web_app import create_app
from so101_human_follow.web_engine import ControlEngine


class LocalVisionManagementTest(unittest.TestCase):
    def test_camera_only_lifecycle_invalidates_old_consent_and_recognition(self):
        root = Path(__file__).resolve().parents[1]
        operator = "offline-vision-management"
        headers = {"X-Client-Id": operator, "Origin": "http://localhost"}
        box = (.3, .2, .65, .65)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        detection = PoseDetection(None, (), 0, "face verified; no body channels",
                                  head_box=box, head_center=(.475, .425), head_source="face",
                                  head_verified=True, head_track_id="face-1", face_boxes=(box,))
        with tempfile.TemporaryDirectory() as tmp, patch.object(identity, "_Encoder") as encoder:
            encoder.return_value.extract.return_value = [(box, np.eye(128, dtype=np.float32)[0])]
            database = Path(tmp) / "people.sqlite3"
            engine = ControlEngine(load_config(root / "config.example.json"), robot_allowed=False)
            engine._people = LocalPeople(Path(tmp), database)
            aux = AuxiliaryVision(engine._people, 1)
            self.addCleanup(aux.close)
            app = create_app(engine, control_token="local-preview", preferences_path=Path(tmp) / "prefs.json")
            client = app.test_client()
            self.assertEqual(client.get("/").status_code, 200)
            engine._preview_state, engine._camera_owner, engine._camera_session = "RUNNING", operator, 1

            def request(action="status", **payload):
                response = client.open("/api/vision/" + action, headers=headers,
                                       method="POST" if payload else "GET", json=payload or None)
                self.assertEqual(response.status_code, 200, response.get_json())
                return response.get_json()

            with patch("so101_human_follow.web_engine.time") as clock:
                clock.monotonic.return_value = 100.
                engine.heartbeat(operator)
                engine._vision_frame = FrameObservation(1, 0, 100., 100., detection, frame)
                initial = request()
                self.assertFalse(database.exists())
                self.assertTrue(initial["capture_token"])
                consent = dict(name="样本甲", consent=True, capture_token=initial["capture_token"])
                profile, = request("enroll", **consent)["people"]
                self.assertEqual(profile["samples"], 1)
                self.assertTrue(database.is_file())
                self.assertEqual(client.post("/api/vision/enroll", headers=headers, json=consent).status_code, 409)
                preferred, = request("prefer", person_id=profile["id"])["people"]
                self.assertTrue(preferred["preferred"])
                self.assertEqual(preferred["samples"], 1)
                for seq, expected in enumerate((None, None, "样本甲"), 1):
                    at = 100. + seq * .2
                    clock.monotonic.return_value = at
                    engine.heartbeat(operator)
                    engine._vision_frame = FrameObservation(1, seq, at, at, detection, frame)
                    engine._local_names = aux._recognize(frame, at, (box,), (1,), engine._people.generation)
                    self.assertEqual(request()["name"], expected)
                self.assertTrue(engine._local_names.faces[0].preferred)
                # Delete while the previous match is still fresh, without any new frames.
                removed = request("delete", person_id=profile["id"])
                self.assertEqual(removed["people"], [])
                self.assertIsNone(removed["name"])
                self.assertIsNone(request()["name"])
                self.assertFalse(engine._people.enabled)
                self.assertIsNone(engine._robot)
            with closing(sqlite3.connect(database)) as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM samples").fetchone(), (0,))
                self.assertEqual(db.execute("SELECT COUNT(*) FROM persons").fetchone(), (0,))
