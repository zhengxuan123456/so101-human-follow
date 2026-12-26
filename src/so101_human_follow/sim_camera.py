"""Physical webcam input for the isolated MuJoCo chat. No robot or motor API."""
from __future__ import annotations

import logging
import math
import os
import threading
import time

from .agent_actions import estimate_visual_proximity
from .agent_client import MAX_SCENE_IMAGE_BYTES
from .camera_device import camera_index_by_name
from .sim_follow import tracking_values
from .pose_detector import MediaPipePoseDetector, annotate_frame, orient_camera_frame

LOGGER = logging.getLogger(__name__)
MAX_AGE = .55
PREVIEW_TIMEOUT = 10.


def _capture(name, config):
    """Use an exact DirectShow name. Never substitute a different webcam."""
    import cv2
    index = camera_index_by_name(name)
    capture = cv2.VideoCapture(index, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    try:
        if not capture.isOpened() or camera_index_by_name(name) != index:
            raise RuntimeError("相机未打开或设备列表已变化。请检查相机占用后重试。")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.height)
        capture.set(cv2.CAP_PROP_FPS, config.fps)
        return capture
    except Exception:
        capture.release()
        raise


def _describe(detection, aspect):
    visible = set(detection.visible_joints)
    shoulders = visible.intersection((11, 12))
    pairs = [(s, w) for s, w in ((11, 15), (12, 16)) if s in visible and w in visible]
    raised = any(detection.landmarks[w].y + .04 < detection.landmarks[s].y for s, w in pairs)
    hand = bool(detection.hand_landmarks)
    # Estimate head roll from reliable eye landmarks only. A face box alone
    # cannot tell whether someone tilted their head.
    tilted = False
    if detection.has_face and {2, 5}.issubset(visible):
        a, b = detection.landmarks[2], detection.landmarks[5]
        width = abs(b.x - a.x) * aspect
        tilted = bool(width > .025 and abs(b.y - a.y) > .29 * width)
    openness = None
    if hand and detection.features and "hand_open" in detection.valid_features:
        value = detection.features.hand_open
        if math.isfinite(value):
            openness = round(value, 2)
    return {
        "people_count": detection.scene_count,
        "person_visible": bool(detection.has_face or shoulders or hand or visible.intersection((13, 14, 15, 16))),
        "face_visible": detection.has_face,
        "body_visible": bool(shoulders),
        "arm_visible": bool(visible.intersection((13, 14, 15, 16))),
        "hand_visible": hand, "hand_open": openness,
        "hand_raised": raised, "wrist_and_shoulder": bool(pairs), "head_tilted": tilted,
        "target_id": detection.head_track_id if detection.has_face else None,
        "proximity": estimate_visual_proximity(detection, aspect_ratio=aspect).state,
    }


class SimCamera:
    """Keep one frame with separate preview and model images. No recordings."""

    def __init__(self, config, revoke):
        self.config = config
        self.revoke = revoke
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.thread = None
        self.session = 0
        self.state = "off"
        self.name = self.error = ""
        self.last_preview = 0.
        self.sample = None
        self.grant = None

    def start(self, name):
        if not isinstance(name, str) or not name.strip() or len(name) > 255 or not name.isprintable():
            raise ValueError("请先选择设备列表中的相机。")
        self.close()
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise RuntimeError("原相机正在释放，请稍后再连接。")
            self.name, self.state, self.error = name.strip(), "starting", ""
            self.last_preview = time.monotonic()
            self.stop = threading.Event()
            self.thread = threading.Thread(target=self._run, args=(self.name, self.stop),
                                           name="sim-chat-camera", daemon=True)
            self.thread.start()

    def close(self):
        with self.lock:
            self.stop.set()
            self.session += 1
            self.sample = self.grant = None
            self.name = self.error = ""
            self.state = "off"
            thread = self.thread
        self.revoke()
        if thread and thread.is_alive():
            thread.join(timeout=1.2)

    def authorize(self, settings, enabled, session):
        with self.lock:
            if enabled and (session != self.session or not self._fresh() or not settings or not settings.api_key):
                raise ValueError("请先连接真实相机并保存模型，再授权本次仿真发图。")
            self.grant = settings if enabled else None
        self.revoke()

    def _fresh(self):
        return (self.state == "live" and self.sample is not None and not self.stop.is_set()
                and 0 <= time.monotonic() - self.sample[0] <= MAX_AGE
                and time.monotonic() - self.last_preview < PREVIEW_TIMEOUT)

    def social_observation(self):
        """A pulse cannot extend the preview lease or fetch any image bytes."""
        with self.lock:
            if not self._fresh() or time.monotonic() - self.last_preview > 1.5:
                return None
            at, facts, _, _, motion = self.sample
            return at, {**facts, "camera_session": self.session, "palm_x": motion.get("palm_x")}

    def tracking_sample(self, session):
        """Only local motion features. Never give the physics thread a camera image."""
        with self.lock:
            if self.session != session or self.state != "live" or self.stop.is_set():
                return None
            if not self._fresh() or time.monotonic() - self.last_preview > 2.:
                return (0., {})
            return self.sample[0], self.sample[4]

    def snapshot(self, settings, *, preview=False, for_model=False, landmarks=True):
        with self.lock:
            if preview:
                self.last_preview = time.monotonic()
            # Saving a name, language or voice replaces the settings object.
            # Consent is bound to the camera session and the actual connection.
            grant = self.grant
            allowed = bool(settings and grant and settings.model == grant.model
                           and settings.base_url == grant.base_url and settings.api_key == grant.api_key)
            live = self._fresh()
            data = {"camera_session": self.session, "camera_ready": live,
                    "vision_authorized": allowed}
            jpeg = None
            if live:
                at, facts, clean, annotated, _ = self.sample
                if not for_model or allowed:
                    data.update(facts, frame_age_s=round(time.monotonic() - at, 3))
                if for_model:
                    jpeg = clean if allowed else None
                elif preview:
                    jpeg = annotated if landmarks else clean
            if preview:
                data.update(state=self.state, name=self.name, error=self.error)
            return data, jpeg

    def _run(self, name, stop):
        import cv2
        cap = detector = None
        failure = ""
        settings = self.config.camera
        wrist = name.casefold() == settings.wrist_name.casefold()
        try:
            cap = _capture(name, settings)
            if stop.is_set():
                return
            detector = MediaPipePoseDetector(self.config.pose)
            while not stop.is_set():
                if time.monotonic() - self.last_preview > PREVIEW_TIMEOUT:
                    failure = "预览已中断，相机已释放。请重新连接。"
                    break
                ok, frame = cap.read()
                at = time.monotonic()
                if stop.is_set():
                    break
                if not ok or frame is None:
                    raise RuntimeError("相机没有返回画面。")
                if wrist:
                    frame = orient_camera_frame(frame, rotation_degrees=settings.rotation_degrees,
                                                flip_horizontal=settings.flip_horizontal,
                                                flip_vertical=settings.flip_vertical)
                if max(frame.shape[:2]) > 800:
                    scale = 800 / max(frame.shape[:2])
                    frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                detection = detector.detect(frame)
                facts = _describe(detection, frame.shape[1] / frame.shape[0])
                for quality in (85, 65, 45):
                    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                    if ok and encoded.nbytes <= MAX_SCENE_IMAGE_BYTES:
                        break
                else:
                    raise RuntimeError("相机图像编码失败。")
                # annotate_frame copies the input. The model always gets the clean JPEG.
                overlay = annotate_frame(frame, detection, ())
                ok, marked = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ok:
                    raise RuntimeError("无法生成关键点预览。")
                with self.lock:
                    if stop.is_set():
                        break
                    self.sample = (at, facts, encoded.tobytes(), marked.tobytes(), tracking_values(detection))
                    self.state = "live"
        except Exception as exc:
            LOGGER.warning("sim camera unavailable | type=%s", type(exc).__name__)
            failure = "相机或本机检测未启动。请检查相机是否已被视频跟随、陪伴或其他程序占用，再刷新设备。"
        finally:
            with self.lock:
                self.sample = self.grant = None
                if not stop.is_set():
                    self.session += 1
                    self.error, self.state = failure, "error"
            self.revoke()
            try:
                if cap is not None:
                    cap.release()
            finally:
                if detector is not None:
                    detector.close()
