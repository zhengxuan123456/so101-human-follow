"""Asynchronous optional vision. No Flask, serial port, or cloud dependencies."""
from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, replace
from pathlib import Path

from .observation import Box, PoseDetection
from .tracking import FaceTracks, unique_index

LOGGER = logging.getLogger(__name__)


class LocalPeople:
    """One local gallery shared across camera sessions. Never wait for it on the control thread."""

    def __init__(self, models: Path, database: Path | None = None, factory=None):
        self.models = models
        self.database = database or Path(os.getenv("LOCALAPPDATA") or Path.home()) / "SO101" / "people.sqlite3"
        self._factory = factory
        self._lock = threading.Lock()
        self._service = None
        self._session = None
        self.generation = 0
        self.enabled = self.database.is_file()

    def _get(self):
        if self._service is None:
            if self._factory is None:
                from .identity import IdentityService
                self._factory = IdentityService
            self._service = self._factory(self.models, self.database)
        return self._service

    def status(self):
        with self._lock:
            try:
                status = self._get().status()
                self.enabled = bool(status["available"] and status["people"])
                return status
            except Exception as exc:
                LOGGER.warning("vision gallery unavailable | cause=%s", type(exc).__name__)
                return {"available": False, "reason": "本机人脸库不可用，请检查模型及存储权限。", "people": []}

    def change(self, action, value, frame=None, *, validate):
        with self._lock:
            service = self._get()
            validate()
            if action == "enroll":
                status = service.enroll(value, frame.image_bgr, expected_box=frame.detection.head_box, validate=validate)
            elif action == "delete":
                status = service.delete(value)
            elif action == "prefer":
                status = service.prefer(value)
            else:
                raise ValueError("未知的人物操作。")
            self.generation += 1
            self.enabled = bool(status["available"] and status["people"])
            self._session = None
            LOGGER.info("local gallery changed | operation=%s", action)

    def recognize(self, session, generation, frame, at):
        with self._lock:
            if self.generation != generation or not self.enabled:
                return ()
            service = self._get()
            if self._session != session:
                service.reset()
                self._session = session
            return service.observe(frame, at)


@dataclass(frozen=True)
class NamedFace:
    track: int
    name: str
    preferred: bool
    box: Box


@dataclass(frozen=True)
class LocalNames:
    generation: int = -1
    captured_at: float = 0.
    faces: tuple[NamedFace, ...] = ()

    def current(self, at, generation):
        return self.faces if generation == self.generation and 0 <= at-self.captured_at <= .55 else ()


class AuxiliaryVision:
    """每台相机一个生命周期。只保留一个待处理任务，慢模型不堆积历史视频。"""

    def __init__(self, people: LocalPeople, session: int, body_factory=None):
        self.people, self.session = people, session
        self._body_factory = body_factory
        self._body = None
        self._condition = threading.Condition()
        self._closed = False
        self._pending = None
        self._thread = None
        self._names = LocalNames()
        self._bodies = (None, ())
        self._tracks = FaceTracks()
        self._last_submit = {}
        self._failed = set()

    def _detect_bodies(self, frame):
        if self._body is None:
            if self._body_factory is None:
                from .body_detector import BodyDetector
                self._body_factory = BodyDetector
            self._body = self._body_factory(self.people.models)
            LOGGER.info("vision body fallback | backend=%s", self._body.backend)
        return self._body.detect(frame)

    def _recognize(self, frame, at, boxes, tracks, generation):
        matches = self.people.recognize(self.session, generation, frame, at)
        faces = []
        for m in matches:
            index = unique_index(m.box, boxes)
            if index is None or not m.name:
                continue
            if sum(unique_index(other.box, boxes) == index for other in matches) != 1:
                continue
            if sum(other.person_id == m.person_id for other in matches) != 1:
                continue
            faces.append(NamedFace(tracks[index], m.name, m.preferred, boxes[index]))
        return LocalNames(generation, at, tuple(faces))

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                job, self._pending = self._pending, None
            kind, frame, at, boxes, tracks, generation = job
            try:
                if kind == "identity":
                    value = self._recognize(frame, at, boxes, tracks, generation)
                else:
                    value = (at, self._detect_bodies(frame))
                if kind in self._failed:
                    LOGGER.info("vision auxiliary recovered | channel=%s", kind)
                    self._failed.remove(kind)
            except Exception as exc:
                if kind not in self._failed:
                    LOGGER.warning("vision auxiliary failed | channel=%s cause=%s", kind, type(exc).__name__)
                    self._failed.add(kind)
                value = LocalNames() if kind == "identity" else (None, ())
            with self._condition:
                if self._closed:
                    return
                if kind == "identity":
                    self._names = value
                else:
                    self._bodies = value
            del frame, job

    def _submit(self, kind, frame, at, boxes, ids):
        interval = .16 if kind == "identity" else .25
        if at-self._last_submit.get(kind, -1.) < interval:
            return
        self._last_submit[kind] = at
        with self._condition:
            if self._closed:
                return
            self._pending = kind, frame, at, boxes, ids, self.people.generation
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="so101-local-vision", daemon=True)
                self._thread.start()
            self._condition.notify()

    def enrich(self, frame, detection: PoseDetection, at: float):
        boxes = detection.face_boxes
        try:
            ids = self._tracks.update(frame, boxes, at)
            hint = self._tracks.hint(detection, at)
        except Exception as exc:
            # A failed optical-flow estimate must not discard current pose/face/hand detections.
            if "tracking" not in self._failed:
                LOGGER.warning("vision association failed | cause=%s", type(exc).__name__)
                self._failed.add("tracking")
            return replace(detection, captured_at=at), LocalNames()
        with self._condition:
            names = self._names
            body_at, bodies = self._bodies
        if boxes and self.people.enabled:
            self._submit("identity", frame, at, boxes, ids)
        if not boxes and not detection.people_count and detection.head_center is None:
            self._submit("body", frame, at, (), ())
            if body_at is not None and 0 <= at-body_at <= .35 and bodies:
                if len(bodies) == 1:
                    hint = (bodies[0][0]+bodies[0][2]) / 2
                else:
                    hint = None
                detection = replace(detection, body_boxes=bodies, body_captured_at=body_at,
                    reason="body detected; searching for face" if detection.features is None else detection.reason)
        linked = tuple(replace(f, box=boxes[ids.index(f.track)])
                       for f in names.current(at, self.people.generation) if f.track in ids)
        return (replace(detection, captured_at=at, search_hint_x=hint),
                replace(names, faces=linked))

    def close(self):
        with self._condition:
            self._pending = None
            self._closed = True
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=1.)
