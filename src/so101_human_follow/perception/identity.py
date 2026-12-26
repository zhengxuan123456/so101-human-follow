"""Optional, local-only face recognition independent of body pose and motor control.

The enrollment gallery contains only names, random IDs, preferences and normalized
SFace vectors. No image files are created. A match is a conversational hint, not
liveness detection or authentication.
"""
from __future__ import annotations

import hashlib
import math
import sqlite3
import threading
import unicodedata
import uuid
from collections.abc import Callable
from collections import Counter
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .faces import _head_box_iou
from .observation import Box


# Conservative initial gates, to be measured using this camera and local users.
_MIN_COSINE = 0.46
_MIN_MARGIN = 0.08
_MAX_GAP_S = 1.0
_CONFIRMATIONS = 3
_MODEL = "face_recognition_sface_2021dec.onnx"
_DIGEST = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"
_STORAGE_ERROR = "无法读取或保存本机人物库，请检查本机数据目录。"


@dataclass(frozen=True)
class FaceMatch:
    """One current detection, with name omitted until confirmed by fresh frames."""

    box: Box
    name: str | None = None
    person_id: str | None = None
    preferred: bool = False


def _normalize(feature) -> np.ndarray:
    vector = np.asarray(feature, dtype="<f4").reshape(-1)
    if vector.size != 128 or not np.isfinite(vector).all():
        raise ValueError("人脸特征格式异常。")
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm < 1e-6:
        raise ValueError("人脸特征无效。")
    return vector / norm


def _name(value: str) -> str:
    name = unicodedata.normalize("NFKC", value).strip() if isinstance(value, str) else ""
    if (not 1 <= len(name) <= 32 or not any(c.isalnum() for c in name)
            or not all(c.isalnum() or c in " -_.·" for c in name)):
        raise ValueError("请填写 1 到 32 个字的名字，可含文字、数字、空格和 - _ . ·。")
    return name


class _Encoder:
    """Separate YuNet instance so identity never alters the verifier's input size."""

    def __init__(self, models_dir: Path):
        import cv2

        model = models_dir / _MODEL
        if hashlib.sha256(model.read_bytes()).hexdigest() != _DIGEST:
            raise ValueError("SFace 模型校验失败，请重新下载。")
        self.detector = cv2.FaceDetectorYN.create(
            str(models_dir / "face_detection_yunet_2026may.onnx"), "", (320, 320), 0.60, 0.30, 5000,
        )
        self.recognizer = cv2.FaceRecognizerSF.create(str(model), "")

    def _feature(self, frame, row, enroll: bool) -> np.ndarray | None:
        import cv2

        x, y, w, h = row[:4]
        height, width = frame.shape[:2]
        if (row[14] < (0.85 if enroll else 0.70) or min(w, h) < (80 if enroll else 48)
                or x < 0 or y < 0 or x + w > width or y + h > height):
            return None
        # The first two landmarks are the eyes. Reject collapsed or truncated
        # alignments before running the SFace embedding network.
        points = row[4:14].reshape(5, 2)
        if (np.linalg.norm(points[0] - points[1]) < 0.18 * w
                or np.any(points < 0) or np.any(points >= (width, height))):
            return None
        aligned = self.recognizer.alignCrop(frame, row)
        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)[12:-12, 12:-12]
        if (not 22 < float(gray.mean()) < 233 or float(gray.std()) < 12
                or cv2.Laplacian(gray, cv2.CV_32F).var() < (30 if enroll else 15)):
            return None
        return _normalize(self.recognizer.feature(aligned))

    def extract(self, frame, *, enroll: bool = False) -> list[tuple[Box, np.ndarray | None]]:
        import cv2

        if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3
                or frame.dtype != np.uint8 or min(frame.shape[:2]) < 32):
            raise ValueError("请等待清晰的相机画面。")
        height, width = frame.shape[:2]
        scale = min(1.0, 640 / max(height, width))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        self.detector.setInputSize(size)
        _, faces = self.detector.detect(cv2.resize(frame, size) if scale < 1 else frame)
        if faces is None:
            return []
        if enroll and len(faces) != 1:
            raise ValueError("录入时请确保画面中只有一张人脸。")
        results = []
        for face in faces:
            if len(face) != 15 or not np.isfinite(face).all() or min(face[2:4]) <= 0:
                continue
            row = face.astype(np.float32, copy=True)
            row[:14:2] *= width / size[0]
            row[1:14:2] *= height / size[1]
            x, y, w, h = map(float, row[:4])
            box = (max(0., x/width), max(0., y/height),
                   min(1., (x+w)/width), min(1., (y+h)/height))
            if box[0] < box[2] and box[1] < box[3]:
                results.append((box, self._feature(frame, row, enroll)))
        return results


@contextmanager
def _gallery(path: Path, *, write: bool = False):
    try:
        if write:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=0.5)) as db, db:
            if write:
                db.execute("PRAGMA secure_delete=ON")
                db.execute("CREATE TABLE IF NOT EXISTS persons (id TEXT PRIMARY KEY, "
                           "name TEXT NOT NULL UNIQUE, preferred INTEGER NOT NULL DEFAULT 0)")
                db.execute("CREATE TABLE IF NOT EXISTS samples (person_id TEXT NOT NULL, "
                           "vector BLOB NOT NULL CHECK(length(vector)=512))")
                db.execute("BEGIN IMMEDIATE")
            yield db
    except (OSError, sqlite3.Error) as exc:
        raise ValueError(_STORAGE_ERROR) from exc


def _profiles(db) -> list[dict]:
    return [
        {"id": pid, "name": name, "samples": count, "preferred": bool(preferred)}
        for pid, name, preferred, count in db.execute(
            "SELECT p.id,p.name,p.preferred,COUNT(*) FROM persons p "
            "JOIN samples s ON p.id=s.person_id GROUP BY p.id ORDER BY p.rowid"
        )
    ]


def _vectors(db):
    return [(pid, np.frombuffer(blob, dtype="<f4"))
            for pid, blob in db.execute("SELECT person_id,vector FROM samples")]


def _best(feature, gallery) -> tuple[str | None, float]:
    # Each identity gets a single vote, even when it has many samples.
    scores = {}
    for pid, sample in gallery:
        if sample.size != 128 or not np.isfinite(sample).all() or abs(np.linalg.norm(sample) - 1) > 1e-3:
            raise ValueError(_STORAGE_ERROR)
        scores[pid] = max(scores.get(pid, -1.), float(sample @ feature))
    if not scores:
        return None, -1.
    first = max(scores, key=scores.get)
    top = scores.pop(first)
    if top < _MIN_COSINE or top - max(scores.values(), default=-1.) < _MIN_MARGIN:
        return None, top
    return first, top


class IdentityService:
    """Use from a background worker. Enrollment is always an explicit operation."""

    def __init__(self, models_dir: Path, database: Path):
        self._database = Path(database)
        self._lock = threading.RLock()
        self._tracks: dict[str, tuple[Box, int]] = {}
        self._last: float | None = None
        self._encoder = None
        self._reason = ""
        try:
            self._encoder = _Encoder(Path(models_dir))
        except FileNotFoundError:
            self._reason = "尚未安装 SFace 模型，请运行 scripts/download_sface.py。"
        except ValueError as exc:
            self._reason = str(exc)
        except Exception:
            self._reason = "无法加载本机人脸模型，请检查 YuNet、SFace 和 OpenCV。"

    def reset(self) -> None:
        """Forget temporary confirmations whenever the camera session changes."""
        with self._lock:
            self._tracks.clear()
            self._last = None

    def status(self) -> dict:
        with self._lock:
            people = []
            if self._database.exists():
                try:
                    with _gallery(self._database) as db:
                        people = _profiles(db)
                except ValueError:
                    return {"available": False, "reason": _STORAGE_ERROR, "people": []}
            return {"available": self._encoder is not None, "reason": self._reason, "people": people}

    def enroll(self, name: str, frame_bgr: np.ndarray, *, expected_box: Box | None = None,
               validate: Callable[[], None] | None = None) -> dict:
        name = _name(name)
        with self._lock:
            if self._encoder is None:
                raise ValueError(self._reason)
            try:
                faces = self._encoder.extract(frame_bgr, enroll=True)
            except ValueError:
                raise
            except Exception as exc:
                raise ValueError("人脸提取失败，请等待清晰画面后再试。") from exc
            if len(faces) != 1 or faces[0][1] is None:
                raise ValueError("请确保只有一张清晰、完整且光线充足的人脸入镜。")
            if expected_box is not None and (
                    len(expected_box) != 4 or not all(math.isfinite(n) for n in expected_box)
                    or not (0 <= expected_box[0] < expected_box[2] <= 1 and 0 <= expected_box[1] < expected_box[3] <= 1)
                    or _head_box_iou(faces[0][0], expected_box) < .45):
                raise ValueError("人脸与当前预览目标不一致，请重新确认。")
            vector = faces[0][1]
            with _gallery(self._database, write=True) as db:
                existing = next((p for p in _profiles(db) if p["name"].casefold() == name.casefold()), None)
                match, score = _best(vector, _vectors(db))
                if existing:
                    if match != existing["id"]:
                        raise ValueError("当前人脸与该姓名的样本不匹配，请重新确认。")
                    if existing["samples"] >= 10:
                        raise ValueError("这个名字已有 10 份样本。")
                    pid = existing["id"]
                else:
                    if score >= _MIN_COSINE:
                        raise ValueError("这张脸与已录入的人物相似，请先确认姓名。")
                    pid = uuid.uuid4().hex
                # Inference and gallery reads can outlive the camera session
                # or operator lease. Revalidate before either piece is stored.
                if validate is not None:
                    validate()
                if not existing:
                    db.execute("INSERT INTO persons (id,name) VALUES (?,?)", (pid, name))
                db.execute("INSERT INTO samples VALUES (?,?)", (pid, vector.tobytes()))
            self.reset()
            return self.status()

    def delete(self, person_id: str) -> dict:
        if not self._database.exists():
            raise ValueError("未找到该人物。")
        with self._lock, _gallery(self._database, write=True) as db:
            if not isinstance(person_id, str) or not db.execute(
                    "DELETE FROM persons WHERE id=?", (person_id,)).rowcount:
                raise ValueError("未找到该人物。")
            db.execute("DELETE FROM samples WHERE person_id=?", (person_id,))
            self.reset()
        return self.status()

    def prefer(self, person_id: str | None) -> dict:
        if not self._database.exists():
            if person_id is None:
                return self.status()
            raise ValueError("未找到该人物。")
        with self._lock, _gallery(self._database, write=True) as db:
            if person_id is not None and (not isinstance(person_id, str) or not db.execute(
                    "SELECT 1 FROM persons WHERE id=?", (person_id,)).fetchone()):
                raise ValueError("未找到该人物。")
            db.execute("UPDATE persons SET preferred=(id IS ?)", (person_id,))
            self.reset()
        return self.status()

    def observe(self, frame_bgr: np.ndarray, timestamp_s: float) -> tuple[FaceMatch, ...]:
        with self._lock:
            if (self._encoder is None or not self._database.exists()
                    or not math.isfinite(timestamp_s)
                    or (self._last is not None and timestamp_s <= self._last)):
                return ()
            previous = self._tracks if self._last is not None and timestamp_s - self._last <= _MAX_GAP_S else {}
            self._last, self._tracks = timestamp_s, {}
            try:
                with _gallery(self._database) as db:
                    profiles = {p["id"]: p for p in _profiles(db)}
                    gallery = _vectors(db)
                if not profiles:
                    return ()
                hits = [(box, _best(vector, gallery)[0] if vector is not None else None)
                        for box, vector in self._encoder.extract(frame_bgr)]
            except Exception as exc:
                # The optional worker will report a channel error and discard old names.
                raise RuntimeError("本次本地人脸识别未完成。") from exc
            counts = Counter(pid for _, pid in hits)
            matches = []
            for box, pid in hits:
                if pid not in profiles or counts[pid] != 1:
                    matches.append(FaceMatch(box))
                    continue
                prior_box, count = previous.get(pid, (box, 0))
                count = count + 1 if _head_box_iou(prior_box, box) > .20 else 1
                self._tracks[pid] = (box, count)
                person = profiles[pid]
                if count >= _CONFIRMATIONS:
                    matches.append(FaceMatch(box, person["name"], pid, person["preferred"]))
                else:
                    matches.append(FaceMatch(box))
            return tuple(matches)
