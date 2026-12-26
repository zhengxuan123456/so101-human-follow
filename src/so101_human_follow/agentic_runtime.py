"""低频语义决策层：观察 -> 选择技能 -> 校验；电机仍由原控制线程独占。

LangGraph 不保存检查点，也不执行硬件回调。JPEG 只在已授权的单次模型
请求栈内存在，图状态、日志和状态接口只接收白名单场景摘要。
"""
from __future__ import annotations

import logging
import math
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, TypedDict

from .agent_client import MAX_SCENE_IMAGE_BYTES, validate_behavior
from .config import ALL_JOINTS
from .robot_trace import trace_event
from .interaction_graph import UnifiedDecisionGraph

LOGGER = logging.getLogger("so101_human_follow.agentic")
BEHAVIORS = frozenset({"attend", "greet", "listen", "curious", "stretch", "happy", "rest", "search"})
MAX_FRAME_AGE_S = 1.0
MODEL_INTERVAL_S = 12.0
MODEL_TIMEOUT_S = 8.0
_IDENTITY_FIELDS = ("epoch", "camera_session", "companion_session", "target_id")
_JOINT_HOLD_STATES = frozenset({"stalled", "held", "fault", "partial_hold"})


def _joint_hold_scope(feedback: dict) -> tuple[str, ...] | None:
    """Only an explicit, known local joint hold may coexist with planning.

    This grants no motor permission: the engine checks these joints and their
    dependencies at execution. Unknown scope and a whole-arm hold still yield.
    """
    if feedback.get("scope_valid", True) is not True:
        return None
    joints = set()
    for key in ("held_joints", "stalled_joints"):
        values = feedback.get(key, ())
        if not isinstance(values, (list, tuple)) or len(values) > 8:
            return None
        for value in values:
            if not isinstance(value, str):
                return None
            joint = value if value.endswith(".pos") else value + ".pos"
            if joint not in ALL_JOINTS:
                return None
            joints.add(joint)
    if not joints or len(joints) == len(ALL_JOINTS):
        return None
    return tuple(joint for joint in ALL_JOINTS if joint in joints)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _identifier(value: Any) -> int | str | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,80}", value):
        return value
    return None


def safe_scene(raw: Any) -> dict:
    """只投影控制所需字段，拒绝把未知文本/用户内容带进图和云端。"""
    if not isinstance(raw, dict):
        return {}
    result = {key: _identifier(raw.get(key)) for key in _IDENTITY_FIELDS}
    for key in ("observed_at", "frame_age_s"):
        result[key] = _number(raw.get(key))
    for key in ("companion_enabled", "autonomous", "user_pending"):
        result[key] = raw.get(key) is True
    for key in ("camera_ready", "face_visible", "hand_visible", "robot_connected",
                "neutral_ready", "human_follow_active"):
        if key in raw:
            result[key] = raw[key] is True
    for key in ("feedback_age_s", "people_count", "hand_open"):
        if _number(raw.get(key)) is not None:
            result[key] = _number(raw[key])
    ranges = raw.get("joint_ranges")
    if isinstance(ranges, dict):
        result["joint_ranges"] = {}
        for index, joint in enumerate(ALL_JOINTS, 1):
            row = ranges.get(joint)
            if not isinstance(row, dict):
                continue
            clean = {"id": index, "enabled": row.get("enabled") is True}
            for field in ("min", "max", "position", "to_min", "to_max",
                          "min_deg", "max_deg", "position_deg"):
                if _number(row.get(field)) is not None:
                    clean[field] = _number(row[field])
            if "in_range" in row:
                clean["in_range"] = row["in_range"] is True
            result["joint_ranges"][joint] = clean
    result["hand_active"] = bool(raw.get("hand_active"))
    motion = raw.get("agent_motion")
    result["agent_motion"] = motion.get("active") is True if isinstance(motion, dict) else motion is True
    result["control_ready"] = raw.get("control_ready", True) is True
    result["language_motion_ready"] = raw.get("language_motion_ready", raw.get("control_ready", True)) is True
    result["allow_search"] = raw.get("allow_search") is True
    proximity = raw.get("proximity")
    result["proximity"] = proximity if proximity in {"SAFE", "SLOW", "TOO_CLOSE", "UNKNOWN"} else "UNKNOWN"
    head = raw.get("head_state")
    result["head_state"] = head if head in {"located", "missing", "lost", "searching", "unknown", "face", "pose", "verified", "confirming", "unverified"} else "unknown"
    center = raw.get("head_center")
    if isinstance(center, (list, tuple)) and len(center) == 2 and all(_number(v) is not None for v in center):
        result["head_center"] = [float(v) for v in center]
    positions = raw.get("positions")
    if isinstance(positions, dict):
        result["positions"] = {key: float(value) for key, value in list(positions.items())[:8]
                               if isinstance(key, str) and re.fullmatch(r"[a-z_]{1,32}\.pos", key)
                               and _number(value) is not None}
    feedback = raw.get("body_feedback")
    if isinstance(feedback, dict):
        state = feedback.get("state")
        result["body_feedback"] = {
            "state": state if state in {"idle", "moving", "holding", "stalled", "arrived", "partial_hold", "held", "fault", "commanded"} else "unknown",
        }
        for key in ("held_joints", "stalled_joints"):
            joints = feedback.get(key)
            if isinstance(joints, (list, tuple)):
                result["body_feedback"][key] = [
                    j if j.endswith(".pos") else j + ".pos" for j in joints[:8]
                    if isinstance(j, str) and (j if j.endswith(".pos") else j + ".pos") in ALL_JOINTS]
        if state in _JOINT_HOLD_STATES:
            # Keep invalid scope invalid after sanitizing: silently dropping an
            # unknown name must not turn an ambiguous fault into a local hold.
            result["body_feedback"]["scope_valid"] = _joint_hold_scope(feedback) is not None
    return result


def _ineligible(scene: dict, now: float) -> str | None:
    if not scene.get("companion_enabled") or not scene.get("autonomous"):
        return "companion_inactive"
    if scene.get("user_pending"):
        return "user_priority"
    if scene.get("agent_motion"):
        return "agent_motion_active"
    if not scene.get("control_ready"):
        return "control_not_ready"
    if scene.get("hand_active"):
        return "hand_priority"
    observed = scene.get("observed_at")
    age = scene.get("frame_age_s")
    if observed is None or age is None or age < 0 or age > MAX_FRAME_AGE_S or not -0.05 <= now - observed <= MAX_FRAME_AGE_S:
        return "stale_scene"
    if scene.get("proximity") not in {"SAFE", "SLOW"}:
        return "unsafe_proximity"
    feedback = scene.get("body_feedback", {})
    if feedback.get("state") in _JOINT_HOLD_STATES and _joint_hold_scope(feedback) is None:
        return "body_feedback_hold"
    if any(scene.get(key) is None for key in _IDENTITY_FIELDS[:3]):
        return "missing_session"
    return None


class _GraphState(TypedDict, total=False):
    scene: dict
    decision_id: str
    now: float
    candidate: dict
    first_seen: bool
    local_step: int
    reason_code: str
    selected: dict
    decision: dict


@dataclass
class _ModelJob:
    decision_id: str
    generation: int
    scene: dict
    started_at: float
    done: threading.Event = field(default_factory=threading.Event)
    cancelled: bool = False
    result: dict | None = None
    error_type: str | None = None
    http_status: int | None = None
    thread: threading.Thread | None = None


class AgenticRuntime:
    """有界后台调度器。高层只提交技能意图，最终安全检查仍在 engine 内。"""

    def __init__(self, observe: Callable[..., dict], apply: Callable[[dict], bool], service: Any):
        self._observe, self._apply, self._service = observe, apply, service
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._enabled, self._vision_enabled = True, False
        self._generation = 0
        self._state, self._reason_code = "idle", "not_started"
        self._last_decision: dict | None = None
        self._next_decision_at = 0.0
        self._next_model_at = 0.0
        self._backoff_s = 15.0
        self._model_error_code: str | None = None
        self._model_http_status: int | None = None
        self._local_step = 0
        self._seen_identity: tuple | None = None
        self._last_greeting: tuple | None = None
        self._job: _ModelJob | None = None
        self._graph_backend = "local_fallback"
        shared_graph = getattr(service, "decision_graph", None)
        self._decision_graph = shared_graph if isinstance(shared_graph, UnifiedDecisionGraph) else UnifiedDecisionGraph()
        self._graph = self._build_graph()

    def _build_graph(self):
        # 与语音和文字共用路由图，不再维护第二套只管后台的编排。
        self._graph_backend = self._decision_graph.backend
        return self._decision_graph._graph

    @staticmethod
    def _node_event(state: _GraphState, node: str) -> None:
        trace_event(LOGGER, "agentic.graph_node", decision_id=state["decision_id"], node=node,
                    epoch=state["scene"].get("epoch"), companion_session=state["scene"].get("companion_session"))

    def _assess_node(self, state: _GraphState) -> dict:
        self._node_event(state, "assess_scene")
        return {"reason_code": _ineligible(state["scene"], state["now"]) or ""}

    def _select_node(self, state: _GraphState) -> dict:
        self._node_event(state, "select_skill")
        candidate = state.get("candidate")
        if candidate:
            return {"selected": {**candidate, "source": "model"}}
        # 确定性的本地社交节奏：无云端配置时也有完整决策链。
        scene = state["scene"]
        behavior = "greet" if state.get("first_seen") and scene.get("target_id") is not None else (
            ("attend", "curious", "stretch", "attend", "happy", "rest")[state["local_step"] % 6])
        if scene.get("target_id") is None:
            behavior = "search" if scene.get("allow_search") else "rest"
        # 行程与速度由唯一执行层按 SAFE/SLOW 限制；这里不重复缩幅到静摩擦以内。
        return {"selected": {"behavior": behavior, "intensity": 1.0, "duration_s": 5.0, "source": "local"}}

    def _validate_node(self, state: _GraphState) -> dict:
        self._node_event(state, "validate_skill")
        selected = state["selected"]
        validated = validate_behavior({key: selected.get(key) for key in ("behavior", "intensity", "duration_s")})
        decision = {**{key: state["scene"].get(key) for key in _IDENTITY_FIELDS}, **validated,
                    "decision_id": state["decision_id"], "observed_at": state["scene"]["observed_at"],
                    "source": selected["source"], "expires_at": state["now"] + validated["duration_s"]}
        return {"decision": decision}

    def _invoke_graph(self, scene: dict, *, candidate: dict | None = None, decision_id: str | None = None) -> dict:
        # epoch guards writes, while first-seen belongs to a person/camera/session.
        # A dialogue or automatic action changes epoch, but must not greet again.
        social_identity = tuple(scene.get(key) for key in ("camera_session", "companion_session", "target_id"))
        recent_greeting = bool(self._last_greeting and self._last_greeting[0] == social_identity[:2]
                               and time.monotonic() - self._last_greeting[1] < 30.0)
        if recent_greeting and candidate and candidate.get("behavior") == "greet":
            candidate = {**candidate, "behavior": "attend"}
        state: _GraphState = {"scene": scene, "decision_id": decision_id or uuid.uuid4().hex[:16],
                              "now": time.monotonic(), "candidate": {},
                              "first_seen": not recent_greeting and social_identity != self._seen_identity,
                              "local_step": self._local_step}
        generation = self._generation
        def current():
            with self._lock:
                return bool(self._enabled and not self._stop.is_set() and generation == self._generation)
        result = self._decision_graph.decide(
            kind="autonomous", event_id=state["decision_id"], generation=generation,
            is_current=current, scene=scene,
            assess=lambda: _ineligible(scene, time.monotonic()),
            local_candidate=lambda: self._select_node(state)["selected"],
            model_candidate=(lambda: {**candidate, "source": "model"}) if candidate else None,
            prefer_model=bool(candidate),
            validate=lambda selected: self._validate_node({**state, "selected": selected})["decision"],
        )
        return {**state, "decision": result.value, "reason_code": result.reason_code or ""}

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="so101-agentic-runtime", daemon=True)
            self._thread.start()
        trace_event(LOGGER, "agentic.started", backend=self._graph_backend)

    def shutdown(self) -> None:
        self._stop.set()
        self._wake.set()
        with self._lock:
            self._generation += 1
            if self._job:
                self._job.cancelled = True
            self._state, self._reason_code = "stopped", "shutdown"
            thread = self._thread
        self._cancel_model()
        if thread is not None and thread is not threading.current_thread():
            thread.join(1.0)
        trace_event(LOGGER, "agentic.stopped")

    def configure(self, enabled: bool, vision_enabled: bool) -> dict:
        if type(enabled) is not bool or type(vision_enabled) is not bool:
            raise ValueError("Agentic settings must be booleans.")
        with self._lock:
            changed = (enabled, vision_enabled) != (self._enabled, self._vision_enabled)
            self._enabled, self._vision_enabled = enabled, vision_enabled
            if changed:
                self._generation += 1
                self._next_decision_at = self._next_model_at = 0.0
                if self._job:
                    self._job.cancelled = True
                self._state, self._reason_code = "idle" if enabled else "disabled", "settings_changed"
                self._model_error_code = None
                self._model_http_status = None
        if changed:
            self._cancel_model()
            if not enabled or not vision_enabled:
                cancel = getattr(self._service, "cancel_visual_requests", None)
                if cancel is not None:
                    cancel()
            trace_event(LOGGER, "agentic.configured", enabled=enabled, vision_enabled=vision_enabled,
                        generation=self._generation)
        self._wake.set()
        return self.status()

    def _available(self) -> bool:
        available = getattr(self._service, "agentic_model_available", None)
        try:
            return bool(available and available())
        except Exception:
            return False

    def status(self) -> dict:
        with self._lock:
            return {"enabled": self._enabled, "vision_enabled": self._vision_enabled,
                    "graph_backend": self._graph_backend, "running": bool(self._thread and self._thread.is_alive()),
                    "state": self._state, "reason_code": self._reason_code,
                    "last_decision": dict(self._last_decision) if self._last_decision else None,
                    "error_code": self._model_error_code, "model_http_status": self._model_http_status,
                    "model_available": self._available(), "next_model_in_s": round(max(0, self._next_model_at - time.monotonic()), 2)}

    def scene_for_decision(self) -> dict:
        """Shared local context, with no camera bytes even when vision is enabled."""
        with self._lock:
            if not self._enabled or self._stop.is_set():
                return {}
            generation = self._generation
        scene = safe_scene(self._observe(include_image=False))
        with self._lock:
            scene["vision_authorized"] = self._vision_enabled
            return scene if generation == self._generation and self._enabled and not self._stop.is_set() else {}

    def context_for_message(self) -> dict:
        with self._lock:
            if not self._enabled or self._stop.is_set():
                return {}
            generation, vision = self._generation, self._vision_enabled
        raw = self._observe(include_image=vision)
        scene = safe_scene(raw)
        scene["vision_authorized"] = vision
        result = {"robot_context": scene}
        observed, age = scene.get("observed_at"), scene.get("frame_age_s")
        frame = raw.get("frame_jpeg") if isinstance(raw, dict) else None
        if (vision and observed is not None and age is not None and 0 <= age <= MAX_FRAME_AGE_S
                and -0.05 <= time.monotonic() - observed <= MAX_FRAME_AGE_S and self._valid_frame(frame)):
            result["frame_jpeg"] = frame
        with self._lock:
            if generation != self._generation or not self._enabled or self._stop.is_set():
                return {}
        return result

    @staticmethod
    def _valid_frame(frame: Any) -> bool:
        return (isinstance(frame, bytes) and 4 <= len(frame) <= MAX_SCENE_IMAGE_BYTES
                and frame.startswith(b"\xff\xd8") and frame.endswith(b"\xff\xd9"))

    def _cancel_model(self) -> None:
        cancel = getattr(self._service, "cancel_agentic_model", None)
        if cancel is not None:
            cancel()

    def _set_state(self, state: str, reason: str) -> None:
        with self._lock:
            if (state, reason) == (self._state, self._reason_code):
                return
            self._state, self._reason_code = state, reason
        trace_event(LOGGER, "agentic.state_changed", state=state, reason_code=reason)

    @staticmethod
    def _compatible(previous: dict, current: dict) -> bool:
        if any(previous.get(key) != current.get(key) for key in _IDENTITY_FIELDS):
            return False
        before, after = previous.get("head_center"), current.get("head_center")
        # 人明显移位后不执行旧画面选择的身体表达，下一轮重新观察。
        return not (before and after and math.hypot(before[0] - after[0], before[1] - after[1]) > 0.25)

    def _start_model(self, scene: dict, generation: int, now: float) -> None:
        # 第一次观察不取图；只有确认存在授权和可用配置后再取一张新 JPEG。
        raw = self._observe(include_image=True)
        fresh = safe_scene(raw)
        frame = raw.get("frame_jpeg") if isinstance(raw, dict) else None
        if _ineligible(fresh, time.monotonic()) or not self._compatible(scene, fresh) or not self._valid_frame(frame):
            return
        with self._lock:
            if generation != self._generation or not self._vision_enabled or not self._enabled or self._job:
                return
            job = _ModelJob(uuid.uuid4().hex[:16], generation, fresh, now)
            self._job = job
            self._next_model_at = now + MODEL_INTERVAL_S

        def request():
            nonlocal frame
            try:
                if not job.cancelled and not self._stop.is_set():
                    result = self._service.agentic_model_decision(fresh, frame_jpeg=frame)
                    if result is not None:
                        job.result = validate_behavior(result)
            except Exception as exc:
                job.error_type = type(exc).__name__
                status = re.match(r"^Model API returned HTTP ([1-5][0-9]{2})(?:$|:)", str(exc))
                job.http_status = int(status.group(1)) if status else None
            finally:
                frame = None  # 不缓存画面；图状态和 job 仅持有已清洗摘要。
                job.done.set()
                self._wake.set()

        job.thread = threading.Thread(target=request, name="so101-agentic-model", daemon=True)
        job.thread.start()
        trace_event(LOGGER, "agentic.model_started", decision_id=job.decision_id, epoch=fresh.get("epoch"),
                    camera_session=fresh.get("camera_session"), target_id=fresh.get("target_id"), timeout_s=MODEL_TIMEOUT_S,
                    held_joints=_joint_hold_scope(fresh.get("body_feedback", {})) or ())

    def _collect_model(self, scene: dict, generation: int, now: float) -> tuple[dict | None, str | None]:
        with self._lock:
            job = self._job
        if job is None:
            return None, None
        reason = _ineligible(scene, now)
        invalid = (generation != job.generation or not self._compatible(job.scene, scene) or reason is not None)
        timed_out = now - job.started_at >= MODEL_TIMEOUT_S
        if (invalid or timed_out) and not job.cancelled:
            job.cancelled = True
            self._cancel_model()
            trace_event(LOGGER, "agentic.model_cancelled", decision_id=job.decision_id,
                        reason_code="model_timeout" if timed_out else reason or "scene_changed")
            if timed_out:
                with self._lock:
                    self._next_model_at = now + self._backoff_s
                    self._backoff_s = min(60.0, self._backoff_s * 2)
                    self._model_error_code, self._model_http_status = "model_timeout", None
        if not job.done.is_set():
            return None, None
        with self._lock:
            if self._job is job:
                self._job = None
        if job.cancelled or invalid or timed_out:
            return None, None
        if job.error_type or job.result is None:
            with self._lock:
                self._next_model_at = now + self._backoff_s
                self._backoff_s = min(60.0, self._backoff_s * 2)
                self._model_error_code, self._model_http_status = "model_failed", job.http_status
            trace_event(LOGGER, "agentic.local_fallback", decision_id=job.decision_id,
                        reason_code="model_failed", error_type=job.error_type or "NoDecision")
            return None, None
        self._backoff_s = 15.0
        self._model_error_code, self._model_http_status = None, None
        result = self._invoke_graph(scene, candidate=job.result, decision_id=job.decision_id).get("decision")
        if result:
            result["model_observed_at"] = job.scene.get("observed_at")
        return result, job.decision_id

    def _commit(self, decision: dict, generation: int) -> bool:
        # apply 在图外，且不允许缓存/重放图直接调用硬件。
        current = safe_scene(self._observe(include_image=False))
        with self._lock:
            valid = (self._enabled and not self._stop.is_set() and generation == self._generation
                     and _ineligible(current, time.monotonic()) is None and self._compatible(decision, current))
            if not valid:
                trace_event(LOGGER, "agentic.decision_rejected", decision_id=decision["decision_id"], cause="stale_before_apply")
                return False
            applied = bool(self._apply(decision))
            if applied:
                self._last_decision = dict(decision)
                self._next_decision_at = time.monotonic() + decision["duration_s"]
                self._seen_identity = tuple(current.get(key) for key in ("camera_session", "companion_session", "target_id"))
                if decision["behavior"] == "greet":
                    self._last_greeting = (self._seen_identity[:2], time.monotonic())
                self._local_step += 1
        trace_event(LOGGER, "agentic.decision_applied" if applied else "agentic.decision_rejected",
                    decision_id=decision["decision_id"], behavior=decision["behavior"], source=decision["source"],
                    epoch=decision["epoch"], companion_session=decision.get("companion_session"),
                    held_joints=_joint_hold_scope(current.get("body_feedback", {})) or ())
        return applied

    def _tick(self) -> None:
        with self._lock:
            enabled, vision, generation = self._enabled, self._vision_enabled, self._generation
        if not enabled:
            self._set_state("disabled", "disabled")
            return
        scene = safe_scene(self._observe(include_image=False))
        now = time.monotonic()
        candidate, _ = self._collect_model(scene, generation, now)
        reason = _ineligible(scene, now)
        if reason:
            self._set_state("yielding" if reason in {"user_priority", "hand_priority", "agent_motion_active"} else "waiting", reason)
            return
        if candidate:
            self._commit(candidate, generation)
        elif now >= self._next_decision_at:
            result = self._invoke_graph(scene)
            decision = result.get("decision")
            if decision:
                self._commit(decision, generation)
        if vision and self._available() and now >= self._next_model_at and self._job is None:
            self._start_model(scene, generation, now)
        self._set_state("observing", "model_pending" if self._job else "model_disabled" if not vision else "local_no_model" if not self._available() else "ready")

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._tick()
            except Exception as exc:
                self._set_state("waiting", "runtime_error")
                trace_event(LOGGER, "agentic.runtime_error", error_type=type(exc).__name__)
            self._wake.wait(0.2)
            self._wake.clear()
