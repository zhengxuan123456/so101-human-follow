from __future__ import annotations

import queue
import json
import logging
import math
import os
import threading
import time
import uuid
import copy
import re
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .agent_client import AgentClientSettings, OpenAICompatibleClient, validate_base_url
from .agent_memory import AgentMemory
from .agent_schema import (
    InteractionPlan,
    PLAN_VERSION,
    AgentAction,
    build_fixed_intent_plan,
    build_system_prompt,
    plan_to_dict,
    parse_interaction_plan,
)
from .speech_normalizer import SpeechNormalization, normalize_language, normalize_speech
from .robot_trace import trace_event
from .interaction_graph import UnifiedDecisionGraph


PlanCallback = Callable[[InteractionPlan, Any], Any]
StopCallback = Callable[[str], Any]

TERMINAL_STATES = frozenset({"COMPLETED", "FAILED", "CANCELLED"})
WAITING_TASK_TIMEOUTS = {"READY": 45.0, "WAITING_CONFIRMATION": 120.0}
LOGGER = logging.getLogger("so101_human_follow.agent")


@dataclass(frozen=True)
class AgentSettings:
    agent_name: str
    base_url: str
    model: str
    api_key: str = field(repr=False)
    voice: str = "taiwan_female"
    language: str = "zh"

    def validated(self) -> "AgentSettings":
        name = self.agent_name.strip()
        if not name or len(name) > 24 or any(ord(char) < 32 for char in name):
            raise ValueError("Agent name must contain 1 to 24 visible characters.")
        if any(char in "{}[]<>`" for char in name):
            raise ValueError("Agent name contains unsupported punctuation.")
        model = self.model.strip()
        if not model or len(model) > 120 or any(ord(char) < 32 for char in model):
            raise ValueError("Model name is empty or invalid.")
        api_key = self.api_key.strip()
        if len(api_key) > 4096 or any(char in "\r\n" for char in api_key):
            raise ValueError("API key is invalid.")
        voice = self.voice.strip()
        if not voice or len(voice) > 200 or any(ord(char) < 32 for char in voice):
            raise ValueError("Voice selection is invalid.")
        return AgentSettings(
            name, validate_base_url(self.base_url), model, api_key, voice, normalize_language(self.language),
        )


@dataclass
class AgentTask:
    task_id: str
    original_text: str
    normalized_text: str
    corrections: tuple[str, ...]
    state: str = "QUEUED"
    reply: str | None = None
    plan: InteractionPlan | None = None
    result: Any = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    cancelled: bool = False
    context: Any = field(default=None, repr=False)
    generation: int = field(default=0, repr=False)
    language: str = field(default="zh", repr=False)
    emergency_stop: bool = field(default=False, repr=False)
    queued_at: float = field(default_factory=time.monotonic, repr=False)
    plan_source: str | None = None
    image_attached: bool = False
    visual_action_session: tuple | None = field(default=None, repr=False)

    def public(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "state": self.state,
            "original_text": self.original_text,
            "normalized_text": self.normalized_text,
            "corrections": list(self.corrections),
            "reply": self.reply,
            "plan": None if self.plan is None else plan_to_dict(self.plan),
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "plan_source": self.plan_source,
            "image_attached": self.image_attached,
        }


# User speech and the model's reply must both respect the contact boundary.
_CONTACT = re.compile(
    r"(?:抓|夹(?!爪)|捏|咬|握|碰|拉|抱).{0,9}(?:手(?!势|动|机|套)|胳膊|指头|脸|人身|脚|头发)"
    r"|(?:手指|手掌|指头|胳膊|我的手|你的手|把手).{0,12}(?:夹爪|夹住|抓住|合上|闭合|伸过来|放过来)"
    r"|(?:夹爪|爪子).{0,10}(?:合上|靠近|夹住|抓住).{0,8}(?:手|指头|脸|胳膊)"
    r"|(?:找|靠近|追|对准).{0,6}(?:我的手指|我的手掌|我的手臂)|(?:把手|手指).{0,6}(?:伸进|放进|放到).{0,6}(?:爪|夹)"
    r"|(?:抓|夹|捏|咬)住?我(?:吧|一下|$)|握握?手"
    r"|\b(?:grab|pinch|grip|squeeze|clamp|hold|touch|shake).{0,18}\b(?:hands?|fingers?|arms?|face|me)\b"
    r"|\b(?:hand|finger)s?.{0,22}\b(?:gripper|claw)\b", re.I)
_VISUAL_ACTION = re.compile(
    r"(?:看到|看见|发现|识别|根据(?:当前|现在的)?(?:画面|图像|镜头|照片|手势|表情)|看着|如果我|当我|我举手|我挥手|我笑).{0,22}(?:你也|就|请|给我|做个|回应|模仿|跟着)"
    r"|(?:模仿|照着).{0,6}(?:我|手势)|\b(?:when|if) (?:i |you see)|\bimitate my\b", re.I)
_VISUAL_QUESTION = re.compile(
    r"(?:看(?:得|不)?(?:到|见)|看清|画面里|镜头里|相机里|我穿|我戴|我.{0,6}(?:衣服|发色|头发|什么颜色|什么手势|在笑|表情|几根手指|长什么样|拿着什么))"
    r"|\b(?:can you see|what (?:am i|do you see)|my (?:shirt|hair)|am i smiling|how many fingers)\b", re.I)
_SIGHT_CLAIM = re.compile(
    r"(?:我(?:能|可以|刚才|已经|确实)?看(?:到|见|清)|能看[见到]|看[见到]了|(?:图|画面|镜头)[中里](?:有|是)|"
    r"你(?:今天|现在|刚才)?(?:看起来|看上去|穿着|笑得|正在笑|在笑|笑了|的头发是)|"
    r"\bi (?:can see|saw)|you (?:look|are wearing|are smiling)\b)", re.I)


def _say(language: str, zh: str, en: str) -> InteractionPlan:
    return InteractionPlan(PLAN_VERSION, en if language == "en" else zh, (), False)


def _no_image(scene: dict, language: str) -> InteractionPlan:
    if scene.get("simulation"):
        if not scene.get("camera_ready"):
            return _say(language, "还没有实时画面，请在仿真窗口选择真实相机并点击“连接相机”。",
                        "Choose a real camera and connect it in this simulation first.")
        seen = [label for key, label in (("face_visible", "人脸"), ("body_visible", "肩部"),
                                        ("arm_visible", "手臂"), ("hand_visible", "手")) if scene.get(key)]
        detail = "本机检测到了" + "、".join(seen) if seen else "相机有画面，暂时没有检测到人"
        if scene.get("hand_raised"):
            detail += "，手腕在肩膀上方"
        if not scene.get("vision_configured"):
            hint = "请先在仿真 Agent 设置里保存模型和 API Key，再勾选发图授权。"
        elif not scene.get("vision_authorized"):
            hint = "请在仿真窗口的真实相机下方勾选发图授权，再问我一次。"
        else:
            hint = "请等相机画面更新后再试。"
        return _say(language, detail + "。本轮没有附图，无法判断发色、发型或衣着。" + hint,
                    ("Local detection found a person or hand. " if seen else "No person detected. ")
                    + "No photo was sent. Check model settings and camera sharing in the simulation.")
    if scene.get("face_visible"):
        detail = "本机检测到了人脸"
    elif scene.get("hand_visible"):
        detail = "本机检测到了手"
    elif scene.get("camera_ready"):
        detail = "腕部相机有画面"
    else:
        detail = "当前没有可用的腕部相机画面"
    hint = "需要先开启画面授权。" if scene.get("vision_authorized") is False else "我无法确认外观或表情。"
    return _say(language, detail + "，这轮模型没收到图片。" + hint,
                "No camera image was attached this turn. I can't verify visual details.")


class AgentService:
    """Bounded cancellable cloud workers, with one current dispatch generation."""

    def __init__(
        self,
        *,
        plan_callback: PlanCallback,
        stop_callback: StopCallback,
        queue_size: int = 8,
        history_limit: int = 50,
        preferences_path: Path | None = None,
        memory_path: Path | None = None,
    ):
        self._plan_callback = plan_callback
        self._stop_callback = stop_callback
        self._queue: queue.Queue[str | None] = queue.Queue(maxsize=queue_size)
        self._history_limit = history_limit
        self._lock = threading.RLock()
        # STOP/cancel must be totally ordered with the final local dispatch.  The
        # cloud request itself cannot be interrupted, so generation invalidates
        # its eventual result while this gate closes the last check/callback race.
        self._dispatch_gate = threading.RLock()
        self._generation = 0
        self._tasks: OrderedDict[str, AgentTask] = OrderedDict()
        self._interaction_pending = threading.Event()
        self._interaction_intakes = 0
        self._voice_input_until = 0.0
        self._settings: AgentSettings | None = None
        self._thread: threading.Thread | None = None
        self._threads: list[threading.Thread] = []
        self._request_cancellations: dict[str, Callable[[], None]] = {}
        self._client_sequences: dict[str, int] = {}
        self._shutdown = threading.Event()
        self._preferences_path = None if preferences_path is None else Path(preferences_path)
        if memory_path is None and self._preferences_path is not None:
            memory_path = self._preferences_path.with_name("agent_memory.json")
        self._memory = None if memory_path is None else AgentMemory(memory_path)
        self._memory_turns: queue.Queue[tuple[str, str, str]] = queue.Queue()
        self._memory_wakeup = threading.Event()
        self._memory_thread: threading.Thread | None = None
        self._memory_writer: threading.Thread | None = None
        self._memory_client: OpenAICompatibleClient | None = None
        self._robot_context_provider: Callable[[], dict] | None = None
        self._decision_scene_provider: Callable[[], dict] | None = None
        self._agentic_client: OpenAICompatibleClient | None = None
        self._visual_clients: set[OpenAICompatibleClient] = set()
        self._visual_generation = 0
        # 文字、语音和自主陪伴共享同一编译决策图；运动派发仍在图外。
        self._decision_graph = UnifiedDecisionGraph()
        self._load_preferences()

    @property
    def decision_graph(self) -> UnifiedDecisionGraph:
        return self._decision_graph

    def set_robot_context_provider(self, provider: Callable[[], dict] | None) -> None:
        """Provider is invoked outside service locks; camera authorization stays in runtime."""
        with self._lock:
            self._robot_context_provider = provider

    def set_decision_scene_provider(self, provider: Callable[[], dict] | None) -> None:
        """A cached image-free scene shared with local language planning."""
        with self._lock:
            self._decision_scene_provider = provider

    def agentic_model_available(self) -> bool:
        with self._lock:
            return bool(self._settings and self._settings.api_key and not self._shutdown.is_set())

    def cancel_agentic_model(self) -> None:
        with self._lock:
            client = self._agentic_client
        if client is not None:
            client.cancel()

    def cancel_visual_requests(self) -> None:
        with self._lock:
            self._visual_generation += 1
            clients = list(self._visual_clients)
        for client in clients:
            client.cancel()
        self.cancel_agentic_model()

    def agentic_model_decision(self, scene: dict, *, frame_jpeg: bytes | None = None) -> dict | None:
        """独立、短超时的背景模型请求，不占用文字任务队列或直接执行动作。"""
        with self._lock:
            settings = self._settings
            if settings is None or not settings.api_key or self._shutdown.is_set() or self.interaction_pending():
                return None
            generation = self._generation
            client = OpenAICompatibleClient(AgentClientSettings(
                settings.base_url, settings.model, settings.api_key, timeout_seconds=8.0))
            self._agentic_client = client
            provider = self._robot_context_provider
        try:
            # 先登记可取消客户端，再重查授权：关闭视觉与新请求交错也不会漏取消。
            if frame_jpeg is not None and provider is not None:
                current = provider()
                if not isinstance(current, dict) or current.get("frame_jpeg") is None:
                    return None
            result = client.request_behavior(scene, frame_jpeg=frame_jpeg)
            with self._lock:
                if (generation != self._generation or settings is not self._settings
                        or self._shutdown.is_set() or self.interaction_pending()):
                    return None
            return result
        finally:
            with self._lock:
                if self._agentic_client is client:
                    self._agentic_client = None

    def expire_waiting_tasks(self, now: float | None = None) -> int:
        """READY/确认等待必须自行到期，浏览器消失不能永久占住陪伴优先权。"""
        now = time.time() if now is None else now
        expired = []
        with self._lock:
            for task in self._tasks.values():
                timeout = WAITING_TASK_TIMEOUTS.get(task.state)
                if timeout is not None and now - task.updated_at > timeout:
                    expired.append((task.task_id, task.state))
                    task.state, task.cancelled = "CANCELLED", True
                    task.error = "等待交互确认超时，请重新发送指令。"
                    task.updated_at = now
            if expired:
                self._refresh_interaction_pending_locked()
        for task_id, previous in expired:
            trace_event(LOGGER, "agent.wait_expired", task_id=task_id, previous=previous,
                        cause="waiting_timeout", generation=self._generation)
        return len(expired)

    def interaction_pending(self) -> bool:
        """A cached, lock-free guard for the serial owner; never copies history."""
        return self._interaction_pending.is_set() or time.monotonic() < self._voice_input_until

    def _refresh_interaction_pending_locked(self) -> None:
        busy = self._interaction_intakes or any(task.state not in TERMINAL_STATES for task in self._tasks.values())
        if busy:
            self._interaction_pending.set()
        else:
            self._interaction_pending.clear()

    @contextmanager
    def reserve_interaction(self):
        """Bridge HTTP intake to task lifetime without releasing a running task."""
        with self._lock:
            self._interaction_intakes += 1
            self._refresh_interaction_pending_locked()
        self.cancel_agentic_model()
        try:
            yield
        finally:
            with self._lock:
                self._interaction_intakes -= 1
                self._refresh_interaction_pending_locked()

    def reserve_voice_input(self) -> None:
        # ASR can post /interrupt before it has text. This short reservation is
        # replaced by a real task; a missing transcript cannot hold forever.
        self._voice_input_until = time.monotonic() + 15.0
        self.cancel_agentic_model()

    def _load_preferences(self) -> None:
        path = self._preferences_path
        if path is None:
            return
        for source in (path, path.with_name(f"{path.stem}.backup.json")):
            if not source.is_file():
                continue
            try:
                self._settings = self._read_preferences(source)
            except (OSError, ValueError, TypeError):
                LOGGER.warning("agent preferences could not be loaded | backup=%s values_not_logged=true", source != path)
            else:
                LOGGER.info("agent non-secret preferences restored | backup=%s api_key_restored=false", source != path)
                return

    @staticmethod
    def _read_preferences(path: Path) -> AgentSettings:
        if path.stat().st_size > 8192:
            raise ValueError("Preferences file is too large.")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Preferences must be an object.")
        # Explicit allowlist: even a manually edited file cannot restore a Key.
        defaults = {"agent_name": "", "base_url": "", "model": "", "voice": "taiwan_female", "language": "zh"}
        values = {name: data.get(name, default) for name, default in defaults.items()}
        if not all(isinstance(value, str) for value in values.values()):
            raise ValueError("Preferences contain invalid field types.")
        return AgentSettings(api_key="", **values).validated()

    @staticmethod
    def _write_preferences(path: Path, settings: AgentSettings) -> None:
        values = {"agent_name": settings.agent_name, "base_url": settings.base_url,
                  "model": settings.model, "voice": settings.voice, "language": settings.language}
        with path.open("w", encoding="utf-8") as stream:
            json.dump(values, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())

    def _save_preferences(self, settings: AgentSettings) -> None:
        path = self._preferences_path
        if path is None:
            return
        # Some Windows project directories grant Write but not Delete/Rename.
        # Save in place under the service lock, retaining a validated previous
        # copy for recovery if a write is interrupted.  Neither file has a Key.
        stage = "create_directory"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            stage = "read_previous"
            try:
                previous = self._read_preferences(path) if path.is_file() else None
            except (OSError, ValueError, TypeError):
                previous = None  # Keep the existing backup if the primary is bad.
            backup = path.with_name(f"{path.stem}.backup.json")
            stage = "write_backup"
            if previous is not None:
                self._write_preferences(backup, previous)
            else:
                try:
                    self._read_preferences(backup)
                except (OSError, ValueError, TypeError):
                    # Even the first save has a valid recovery copy before the
                    # primary file is opened/truncated.
                    self._write_preferences(backup, settings)
            stage = "write_primary"
            self._write_preferences(path, settings)
        except OSError as exc:
            LOGGER.warning(
                "agent preferences write failed | stage=%s error_type=%s errno=%s winerror=%s values_not_logged=true",
                stage, type(exc).__name__, exc.errno, getattr(exc, "winerror", None),
            )
            raise RuntimeError("无法保存 Agent 偏好设置，请检查本地目录的写入权限。") from exc

    def start(self) -> None:
        with self._lock:
            self._threads = [thread for thread in self._threads if thread.is_alive()]
            if self._shutdown.is_set():
                while True:
                    try:
                        self._queue.get_nowait()
                    except queue.Empty:
                        break
                    else:
                        self._queue.task_done()
            self._shutdown.clear()
            # The old socket is shut down on barge-in; spare workers also cover
            # a DNS/connect wait that the operating system cannot cancel yet.
            while len(self._threads) < 3:
                thread = threading.Thread(
                    target=self._run, name=f"so101-agent-{len(self._threads) + 1}", daemon=True,
                )
                self._threads.append(thread)
                thread.start()
            self._thread = self._threads[0]
            if self._memory is not None and (
                self._memory_writer is None or not self._memory_writer.is_alive()
            ):
                self._memory_writer = threading.Thread(
                    target=self._write_memory_turns, name="so101-agent-memory-writer", daemon=True,
                )
                self._memory_writer.start()
            if self._memory is not None and (
                self._memory_thread is None or not self._memory_thread.is_alive()
            ):
                self._memory_thread = threading.Thread(
                    target=self._run_memory, name="so101-agent-memory", daemon=True,
                )
                self._memory_wakeup.set()
                self._memory_thread.start()

    def shutdown(self, timeout_seconds: float = 5.0) -> None:
        self.cancel_all("Agent service shutdown")
        self._shutdown.set()
        self.cancel_visual_requests()
        self._memory_wakeup.set()
        with self._lock:
            memory_client = self._memory_client
        if memory_client is not None:
            memory_client.cancel()
        for _thread in self._threads:
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                break
        deadline = time.monotonic() + max(0.0, timeout_seconds)
        for thread in self._threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        if self._memory_thread is not None:
            self._memory_thread.join(max(0.0, deadline - time.monotonic()))
        if self._memory_writer is not None:
            self._memory_writer.join(max(0.0, deadline - time.monotonic()))
        with self._lock:
            self._settings = None

    def configure(
        self,
        *,
        agent_name: str,
        base_url: str,
        model: str,
        api_key: str | None = None,
        voice: str | None = None,
        language: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            previous_key = "" if self._settings is None else self._settings.api_key
            previous_voice = "taiwan_female" if self._settings is None else self._settings.voice
            previous_language = "zh" if self._settings is None else self._settings.language
        settings = AgentSettings(
            agent_name,
            base_url,
            model,
            previous_key if api_key is None else api_key,
            previous_voice if voice is None else voice,
            previous_language if language is None else language,
        ).validated()
        if not settings.api_key:
            raise ValueError("API key is required.")
        with self._lock:
            self._save_preferences(settings)
            self._settings = settings
            memory_client = self._memory_client
        self.cancel_visual_requests()
        if memory_client is not None:
            memory_client.cancel()
        self.start()
        self._memory_wakeup.set()
        LOGGER.info(
            "agent settings saved | name=%s base_url=%s model=%s key_present=true",
            settings.agent_name,
            settings.base_url,
            settings.model,
        )
        return self.public_settings()

    def test_connection(
        self,
        *,
        agent_name: str,
        base_url: str,
        model: str,
        api_key: str | None = None,
        language: str | None = None,
    ) -> dict[str, Any]:
        """Validate an OpenAI-compatible endpoint without dispatching any motion."""

        with self._lock:
            previous_key = "" if self._settings is None else self._settings.api_key
            previous_language = "zh" if self._settings is None else self._settings.language
        settings = AgentSettings(
            agent_name,
            base_url,
            model,
            previous_key if api_key is None else api_key,
            language=previous_language if language is None else language,
        ).validated()
        if not settings.api_key:
            raise ValueError("API key is required for the connection test.")
        LOGGER.info(
            "agent connection test started | base_url=%s model=%s",
            settings.base_url,
            settings.model,
        )
        client = OpenAICompatibleClient(
            AgentClientSettings(
                base_url=settings.base_url,
                model=settings.model,
                api_key=settings.api_key,
            )
        )
        test_text = (
            "Connection test. Confirm the connection without taking any action."
            if settings.language == "en" else "连接测试：请只回复连接成功，不执行任何动作。"
        )
        plan = client.request_plan(
            system_prompt=build_system_prompt(settings.agent_name, settings.language),
            original_text=test_text,
            normalized_text=test_text,
        )
        LOGGER.info(
            "agent connection test completed | actions=%d confirmation=%s",
            len(plan.actions),
            plan.requires_confirmation,
        )
        return {"reply": plan.reply, "plan": plan_to_dict(plan)}

    def clear_api_key(self) -> None:
        with self._lock:
            if self._settings is None:
                return
            current = self._settings
            self._settings = AgentSettings(
                current.agent_name, current.base_url, current.model, "", current.voice, current.language,
            )
            memory_client = self._memory_client
        self.cancel_visual_requests()
        if memory_client is not None:
            memory_client.cancel()

    def public_settings(self) -> dict[str, Any]:
        with self._lock:
            settings = self._settings
            running = any(thread.is_alive() for thread in self._threads)
        if settings is None:
            return {
                "configured": False,
                "agent_name": "",
                "base_url": "",
                "model": "",
                "voice": "taiwan_female",
                "language": "zh",
                "api_key_configured": False,
                "running": running,
            }
        return {
            "configured": bool(settings.api_key),
            "agent_name": settings.agent_name,
            "base_url": settings.base_url,
            "model": settings.model,
            "voice": settings.voice,
            "language": settings.language,
            "api_key_configured": bool(settings.api_key),
            "running": running,
        }

    def submit_text(self, text: str, *, context: Any = None) -> dict[str, Any]:
        # Serialize generation/sequence assignment with dispatch and other
        # submissions so an older concurrent HTTP call cannot become current.
        with self._dispatch_gate:
            return self._submit_text(text, context=context)

    def _submit_text(self, text: str, *, context: Any = None) -> dict[str, Any]:
        with self._lock:
            settings = self._settings
        normalized = normalize_speech(text, agent_name=settings.agent_name if settings else "")
        requested_language = context.get("language") if isinstance(context, dict) else None
        language = normalize_language(
            requested_language if requested_language is not None else (settings.language if settings else "zh")
        )
        if isinstance(context, dict) and not normalized.emergency_stop:
            client_id, sequence = context.get("client_id"), context.get("client_sequence")
            if sequence is not None:
                if not isinstance(client_id, str) or isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
                    raise ValueError("Invalid interaction sequence.")
                with self._lock:
                    if sequence <= self._client_sequences.get(client_id, -1):
                        raise RuntimeError("This utterance was superseded by a newer message.")
                    self._client_sequences[client_id] = sequence
                    if len(self._client_sequences) > 128:
                        del self._client_sequences[next(iter(self._client_sequences))]
            if context.get("interrupt") and not context.get("interrupt_handled"):
                self.cancel_all("new utterance superseded the previous interaction")
            if context.get("interrupt"):
                while True:
                    try:
                        self._queue.get_nowait()
                    except queue.Empty:
                        break
                    else:
                        self._queue.task_done()
        task = self._new_task(normalized, context=context, language=language)
        self.cancel_agentic_model()
        trace_event(LOGGER, "agent.task_received", task_id=task.task_id, generation=task.generation,
                    source_length=len(normalized.original_text), stop=normalized.emergency_stop)
        LOGGER.info(
            "agent utterance accepted | task=%s source_length=%d normalized_length=%d corrections=%s emergency=%s",
            task.task_id,
            len(normalized.original_text),
            len(normalized.normalized_text),
            list(normalized.corrections),
            normalized.emergency_stop,
        )

        if normalized.emergency_stop:
            self.cancel_all(
                "voice emergency stop",
                exclude_task_id=task.task_id,
            )
            try:
                result = self._stop_callback("voice emergency stop")
            except Exception as exc:
                self._finish_failed(task.task_id, f"Emergency stop callback failed: {exc}")
            else:
                with self._lock:
                    stored = self._tasks[task.task_id]
                    stored.state = "COMPLETED"
                    self._refresh_interaction_pending_locked()
                    stored.reply = "Okay, I've stopped." if language == "en" else "好的，已经停止。"
                    stored.result = result
                    stored.plan_source = "local_stop"
                    stored.updated_at = time.time()
            return self.get_task(task.task_id)

        self.start()
        try:
            self._queue.put_nowait(task.task_id)
        except queue.Full as exc:
            self._finish_failed(task.task_id, "Agent request queue is busy.")
            raise RuntimeError("Agent request queue is busy.") from exc
        return self.get_task(task.task_id)

    def confirm(self, task_id: str) -> dict[str, Any]:
        self.expire_waiting_tasks()
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                raise KeyError("Unknown agent task.")
            if task.state != "WAITING_CONFIRMATION" or task.plan is None:
                raise RuntimeError("Agent task is not waiting for confirmation.")
            task.state = "DISPATCHING"
            task.updated_at = time.time()
            plan = task.plan
        self._dispatch(task_id, plan)
        return self.get_task(task_id)

    def start_ready(
        self, task_id: str, *, client_id: str, speech_duration_s: float | None = None,
        media_duration_s: float | None = None, playback_rate: float = 1.0,
    ) -> dict[str, Any]:
        """Release one prepared plan when the browser's audio actually starts."""
        if speech_duration_s is not None:
            if isinstance(speech_duration_s, bool) or not isinstance(speech_duration_s, (int, float)):
                raise ValueError("Speech duration must be a finite number.")
            if not math.isfinite(speech_duration_s) or not 0.1 <= speech_duration_s <= 120.0:
                raise ValueError("Speech duration must be between 0.1 and 120 seconds.")
        if isinstance(playback_rate, bool) or not isinstance(playback_rate, (int, float)) or not math.isfinite(playback_rate) or not 0.5 <= playback_rate <= 2:
            raise ValueError("Playback rate must be between 0.5 and 2.")
        if media_duration_s is not None and (
            isinstance(media_duration_s, bool) or not isinstance(media_duration_s, (int, float))
            or not math.isfinite(media_duration_s) or not 0.1 <= media_duration_s <= 120
        ):
            raise ValueError("Media duration must be between 0.1 and 120 seconds.")
        with self._dispatch_gate:
            with self._lock:
                task = self._tasks.get(task_id)
                if task is None:
                    raise KeyError("Unknown agent task.")
                if task.cancelled or task.generation != self._generation:
                    raise RuntimeError("This prepared action was cancelled.")
                if not isinstance(task.context, dict) or task.context.get("client_id") != client_id:
                    raise RuntimeError("This prepared action belongs to another browser session.")
                if task.state != "READY" or task.plan is None:
                    raise RuntimeError("This action is no longer waiting for audio playback.")
                if time.time() - task.updated_at > 45.0:
                    task.cancelled = True
                    task.state = "CANCELLED"
                    self._refresh_interaction_pending_locked()
                    task.error = "语音准备等待超时，请重新发送指令。"
                    raise RuntimeError(task.error)
                task.context["speech_duration_s"] = speech_duration_s
                task.context["media_duration_s"] = media_duration_s
                task.context["playback_rate"] = float(playback_rate)
                task.state = "DISPATCHING"
                task.updated_at = time.time()
                plan = task.plan
            LOGGER.info(
                "agent audio started | task=%s speech_duration_s=%s actions=%s",
                task_id, speech_duration_s, [action.name for action in plan.actions],
            )
            self._dispatch(task_id, plan)
        return self.get_task(task_id)

    def cancel(self, task_id: str, *, stop_motion: bool = False) -> dict[str, Any]:
        cancel_request = None
        with self._dispatch_gate:
            with self._lock:
                task = self._tasks.get(task_id)
                if task is None:
                    raise KeyError("Unknown agent task.")
                if task.state in TERMINAL_STATES:
                    return task.public()
                task.cancelled = True
                task.state = "CANCELLED"
                self._refresh_interaction_pending_locked()
                task.error = "Agent task cancelled."
                task.updated_at = time.time()
                cancel_request = self._request_cancellations.get(task_id)
        if cancel_request is not None:
            cancel_request()
        if stop_motion:
            self._stop_callback("agent task cancelled")
        return self.get_task(task_id)

    def cancel_all(
        self,
        reason: str = "Agent tasks cancelled.",
        *,
        exclude_task_id: str | None = None,
    ) -> list[str]:
        """Invalidate every old cloud result before STOP/disconnect returns.

        Lock order is always dispatch_gate -> service lock.  If a dispatch already
        owns the gate, cancellation waits for that callback and the caller then
        stops the robot.  If cancellation wins, the callback can never start.
        """

        safe_reason = " ".join(str(reason).split())[:500] or "Agent tasks cancelled."
        cancelled_ids: list[str] = []
        cancel_requests = []
        with self._dispatch_gate:
            with self._lock:
                self._generation += 1
                for task_id, task in self._tasks.items():
                    if task_id == exclude_task_id or task.state in TERMINAL_STATES:
                        continue
                    task.cancelled = True
                    task.state = "CANCELLED"
                    task.error = safe_reason
                    task.updated_at = time.time()
                    cancelled_ids.append(task_id)
                    cancel_request = self._request_cancellations.get(task_id)
                    if cancel_request is not None:
                        cancel_requests.append(cancel_request)
                if exclude_task_id is not None:
                    excluded = self._tasks.get(exclude_task_id)
                    if excluded is not None:
                        excluded.generation = self._generation
                self._voice_input_until = 0.0
                self._refresh_interaction_pending_locked()
        for cancel_request in cancel_requests:
            cancel_request()
        self.cancel_agentic_model()
        if cancelled_ids:
            LOGGER.warning(
                "agent tasks invalidated | reason=%s tasks=%s generation=%d",
                safe_reason,
                cancelled_ids,
                self._generation,
            )
        return cancelled_ids

    def interruption_context(self, client_id: str, execution_snapshot: dict[str, Any] | None = None) -> dict[str, Any] | None:
        """Keep prior intent and measured semantic progress, never raw angles."""
        with self._lock:
            latest = next((task for task in reversed(self._tasks.values())
                           if isinstance(task.context, dict) and task.context.get("client_id") == client_id), None)
            if latest is None or latest.emergency_stop:
                return None
            prior = latest.context.get("interruption") or {}
            utterances = list(prior.get("utterances") or [])
            utterances.append(latest.original_text)
            previous_actions = [] if latest.plan is None else plan_to_dict(latest.plan)["actions"]
            snapshot = execution_snapshot or {}
            result_motion = (latest.result or {}).get("agent_motion") if isinstance(latest.result, dict) else None
            matching_motion = bool(result_motion and snapshot.get("motion_id") is not None
                                   and snapshot.get("motion_id") == result_motion.get("motion_id"))
            if matching_motion:
                pending = snapshot.get("pending_actions", [])
                completed = snapshot.get("completed_actions", [])
            elif latest.state in {"QUEUED", "THINKING", "READY", "WAITING_CONFIRMATION", "DISPATCHING"}:
                pending = previous_actions if latest.plan is not None else prior.get("pending_actions", [])
                completed = prior.get("completed_actions", [])
            else:
                # A previously dispatched/completed turn with no active matching
                # motion must never be replayed merely because the user adds text.
                pending, completed = [], []
            def semantic_actions(value):
                if not isinstance(value, (list, tuple)):
                    return []
                result = parse_interaction_plan({
                    "version": "1.0", "reply": "进度", "actions": list(value)[:12],
                    "requires_confirmation": False,
                })
                return plan_to_dict(result)["actions"]
            safe_pending = semantic_actions(pending)
            safe_completed = semantic_actions(completed)
            current_action = snapshot.get("current_action") if matching_motion else None
            safe_current = semantic_actions([current_action])[0] if isinstance(current_action, dict) else None
            return {
                "utterances": [str(value)[:500] for value in utterances[-8:]],
                "previous_text": latest.original_text,
                "previous_reply": latest.reply or "",
                "previous_turn_pending": latest.state not in TERMINAL_STATES,
                "pending_actions": safe_pending,
                "completed_actions": safe_completed,
                "current_action": safe_current,
                "progress_note": str(snapshot.get("progress_note", "") if matching_motion else prior.get("progress_note", ""))[:600],
            }

    def interruption_resume(self, client_id: str) -> dict[str, Any] | None:
        """Carry private local frames through repeated interruptions; never send them to a model."""
        with self._lock:
            latest = next((task for task in reversed(self._tasks.values())
                           if isinstance(task.context, dict) and task.context.get("client_id") == client_id), None)
            if latest is None or latest.state in TERMINAL_STATES:
                return None
            value = latest.context.get("resume_motion")
            return copy.deepcopy(value) if isinstance(value, dict) else None

    def get_task(self, task_id: str) -> dict[str, Any]:
        self.expire_waiting_tasks()
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                raise KeyError("Unknown agent task.")
            return task.public()

    def history(self) -> list[dict[str, Any]]:
        self.expire_waiting_tasks()
        with self._lock:
            return [task.public() for task in reversed(self._tasks.values())]

    def _new_task(self, normalized: SpeechNormalization, *, context: Any = None, language: str = "zh") -> AgentTask:
        with self._lock:
            task = AgentTask(
                task_id=uuid.uuid4().hex,
                original_text=normalized.original_text,
                normalized_text=normalized.normalized_text,
                corrections=normalized.corrections,
                context=context,
                generation=self._generation,
                language=language,
                emergency_stop=normalized.emergency_stop,
            )
            self._tasks[task.task_id] = task
            self._voice_input_until = 0.0
            self._refresh_interaction_pending_locked()
            while len(self._tasks) > self._history_limit:
                removable = next(
                    (key for key, value in self._tasks.items() if value.state in TERMINAL_STATES),
                    None,
                )
                if removable is None:
                    break
                del self._tasks[removable]
        return task

    def _remember_turn(self, user_text: str, reply: str) -> None:
        if self._memory is None:
            return
        with self._lock:
            api_key = self._settings.api_key if self._settings is not None else ""
        self._memory_turns.put_nowait((user_text, reply, api_key))

    def _write_memory_turns(self) -> None:
        memory = self._memory
        if memory is None:
            return
        while True:
            try:
                user_text, reply, api_key = self._memory_turns.get(timeout=0.25)
            except queue.Empty:
                if self._shutdown.is_set():
                    return
                continue
            try:
                if memory.append_turn(user_text, reply, api_key=api_key):
                    self._memory_wakeup.set()
            except (OSError, ValueError, RuntimeError) as exc:
                LOGGER.warning("agent memory could not save the completed turn | type=%s", type(exc).__name__)
            finally:
                self._memory_turns.task_done()

    def _memory_context(self) -> dict[str, Any]:
        if self._memory is None:
            return {}
        try:
            context = self._memory.context()
            return context if any(context.values()) else {}
        except (OSError, ValueError, RuntimeError) as exc:
            LOGGER.warning("agent memory could not be read | type=%s", type(exc).__name__)
            return {}

    def _run_memory(self) -> None:
        """Summarize completed dialogue without using a chat worker or the dispatch gate."""
        memory = self._memory
        if memory is None:
            return
        retry_seconds = 15
        while not self._shutdown.is_set():
            self._memory_wakeup.wait()
            self._memory_wakeup.clear()
            if self._shutdown.is_set():
                return
            with self._lock:
                settings = self._settings
            if settings is None or not settings.api_key:
                continue
            client = None
            try:
                batch = memory.next_batch()
                if batch is None:
                    continue
                client = OpenAICompatibleClient(AgentClientSettings(
                    base_url=settings.base_url, model=settings.model, api_key=settings.api_key,
                ))
                with self._lock:
                    if self._shutdown.is_set() or self._settings is not settings:
                        continue
                    self._memory_client = client
                summary = client.request_memory_summary(memory=batch.memory, messages=batch.messages)
                with self._lock:
                    still_current = self._settings is settings and not self._shutdown.is_set()
                if still_current and memory.commit(batch, summary, api_key=settings.api_key):
                    LOGGER.info("agent memory summarized | messages=%d", len(batch.messages))
                retry_seconds = 15
            except (OSError, ValueError, RuntimeError) as exc:
                with self._lock:
                    settings_still_current = self._settings is settings
                if settings_still_current and not self._shutdown.is_set():
                    LOGGER.warning("agent memory summary pending retry | type=%s", type(exc).__name__)
                    if self._shutdown.wait(retry_seconds):
                        return
                    retry_seconds = min(60, retry_seconds * 2)
            finally:
                with self._lock:
                    if self._memory_client is client:
                        self._memory_client = None
            self._memory_wakeup.set()

    def _run(self) -> None:
        while not self._shutdown.is_set():
            self.expire_waiting_tasks()
            try:
                task_id = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if task_id is None:
                self._queue.task_done()
                break
            try:
                self._process_task(task_id)
            finally:
                self._queue.task_done()

    def settings_snapshot(self) -> AgentSettings | None:
        """Internal immutable connection settings. Never serialize this object."""
        with self._lock:
            return self._settings

    def _local_view_plan(self, task: AgentTask, scene: dict) -> InteractionPlan | None:
        return None

    def _fixed_plan(self, text: str, language: str, agent_name: str) -> InteractionPlan | None:
        return build_fixed_intent_plan(text, language=language, agent_name=agent_name)

    def _process_task(self, task_id: str) -> None:
        started = time.monotonic()
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or task.cancelled:
                return
            generation = task.generation
            task.state = "THINKING"
            task.updated_at = time.time()
            normalized_text = task.normalized_text
            language = task.language
            agent_name = self._settings.agent_name if self._settings else ""
            interruption = task.context.get("interruption") if isinstance(task.context, dict) else None
            available_actions = task.context.get("available_actions") if isinstance(task.context, dict) else None
            scene_provider = self._decision_scene_provider
        try:
            pending_context = bool(interruption and (
                interruption.get("pending_actions") or interruption.get("previous_turn_pending")
            ))
            scene = {}
            if scene_provider is not None:
                try:
                    scene = scene_provider()
                    scene = scene if isinstance(scene, dict) else {}
                except Exception as exc:
                    trace_event(LOGGER, "agent.scene_unavailable", task_id=task_id, error_type=type(exc).__name__)
                    scene = {}

            def current() -> bool:
                with self._lock:
                    return bool(self._tasks.get(task_id) is task and not task.cancelled
                                and generation == task.generation == self._generation
                                and not self._shutdown.is_set())

            utterance = task.original_text + "\n" + normalized_text
            visual_action = bool(_VISUAL_ACTION.search(utterance))
            visual_question = visual_action or bool(_VISUAL_QUESTION.search(utterance))
            if scene.get("simulation") and re.search(
                    r"头发|发型|发色|刘海|衣服|穿着|上衣|眼镜|帽子|长相|脸上|什么颜色|什么样子|什么手势|几根手指",
                    utterance):
                visual_question = True

            def contact_refusal():
                return _say(language, "我不能用夹爪抓人，请让手离开夹爪。可以隔空挥手。",
                            "I can't grip a person. Keep hands clear of the gripper. We can wave instead.")

            local_view = None

            def local_candidate():
                nonlocal local_view
                if _CONTACT.search(utterance) and not task.emergency_stop:
                    return contact_refusal()
                local_view = self._local_view_plan(task, scene)
                if local_view is not None:
                    return local_view
                if visual_question and scene_provider is not None and (
                        not scene or scene.get("vision_authorized") is False
                        or scene.get("camera_ready") is False or not self.agentic_model_available()):
                    return _no_image(scene, language)
                if visual_question and scene.get("simulation") and not visual_action:
                    # Appearance questions need the current picture, even with a greeting prefix.
                    return None
                candidate = self._fixed_plan(normalized_text, language, agent_name)
                if pending_context and not (candidate and len(candidate.actions) == 1
                                            and candidate.actions[0].name == "return_to_neutral"):
                    return None
                # Active social companionship can express a natural greeting
                # with the body using the same scene as autonomous decisions.
                # Explicit gripper commands remain exactly their requested action.
                age = scene.get("frame_age_s")
                social_ready = (scene.get("companion_enabled") is True and scene.get("autonomous") is True
                                and scene.get("language_motion_ready", scene.get("control_ready")) is True and scene.get("proximity") == "SAFE"
                                and isinstance(age, (int, float)) and not isinstance(age, bool) and 0 <= age <= .25
                                and scene.get("target_id") is not None and scene.get("head_center") is not None
                                and scene.get("body_feedback", {}).get("state") != "stalled")
                if candidate and social_ready:
                    adapted = []
                    for action in candidate.actions:
                        if action.name == "perform_greeting":
                            simple = normalized_text.strip().lower().rstrip("。.!！,，")
                            count = 1 if simple in {"你好", "您好", "嗨", "哈喽", "hello", "hi", "hey"} else action.arguments.get("count", 1)
                            adapted.append(AgentAction("perform_social_skill", {"skill": "greet", "count": count,
                                                                                "intensity": "normal", "speed": "slow"}))
                        elif action.name == "perform_response_gesture":
                            skill = {"neutral": "listen", "curious": "curious", "happy": "happy",
                                     "cute": "happy", "encouraging": "acknowledge"}.get(action.arguments.get("category"), "listen")
                            adapted.append(AgentAction("perform_social_skill", {"skill": skill, "count": 1,
                                                                                "intensity": "normal", "speed": "slow"}))
                        else:
                            adapted.append(action)
                    candidate = InteractionPlan(candidate.version, candidate.reply, tuple(adapted), candidate.requires_confirmation)
                return candidate

            def validate(candidate):
                # Re-parse both local and cloud candidates at the shared boundary.
                try:
                    plan = parse_interaction_plan(plan_to_dict(candidate))
                    names = {action.name for action in plan.actions}
                    if (scene.get("simulation") and "start_human_follow" in names
                            and (candidate is not local_view or len(plan.actions) != 1)):
                        return _say(language, "请单独说“开启人体跟随”或“开启手部跟随”，确认后只控制虚拟机械臂。",
                                    "Say start human follow or follow my hand to confirm virtual tracking.")
                    if task.emergency_stop or names == {"stop_human_follow"}:
                        return plan
                    if _CONTACT.search(utterance) or _CONTACT.search(plan.reply):
                        return contact_refusal()
                    if "start_human_follow" in names and scene.get("neutral_ready") is False:
                        return _say(language, "还没有中立姿势，请先在人体跟随页点击“采集中立姿势”。当前模式保持不变。",
                                    "Collect a neutral pose in Human Follow first. The current mode is unchanged.")
                    if local_view is not None and candidate is local_view:
                        return plan
                    if not task.image_attached and (visual_question or _SIGHT_CLAIM.search(plan.reply)):
                        return _no_image(scene, language)
                    if visual_question and plan.actions:
                        # Asking about an image alone never authorizes motion.
                        if not visual_action:
                            return InteractionPlan(PLAN_VERSION, plan.reply, (), False)
                        if not names <= {"perform_gesture", "perform_response_gesture", "perform_social_skill"}:
                            return _say(language, "看图互动只支持非接触的姿态回应。请试试让我点头或挥手。",
                                        "For visual interaction, ask for a nod or wave.")
                        if not task.visual_action_session or not self._visual_action_ready(task):
                            return _say(language, "画面、距离或连接状态不满足动作条件，这次我先不动。",
                                        "The scene, distance or connection isn't ready for this gesture.")
                    if plan.actions and scene.get("robot_connected") is False:
                        return _say(language, "机械臂还没连接，请先点击“连接机械臂”。",
                                    "Connect the robot arm first.")
                    return plan
                except Exception as exc:
                    trace_event(LOGGER, "agent.plan_rejected", task_id=task_id, generation=generation,
                                reason_code="invalid_plan", error_type=type(exc).__name__)
                    raise RuntimeError("返回的动作计划无效，请重新发送指令。") from None

            def model_candidate():
                try:
                    return self._request_cloud_plan(task, interruption, available_actions)
                except Exception as exc:
                    # Providers may echo prompts/images in any error body. Keep
                    # status/type only; do not pass arbitrary exception text to logs.
                    status = re.match(r"Model API returned HTTP ([45][0-9]{2})(?:\b|:)", str(exc))
                    trace_event(LOGGER, "agent.model_failed", task_id=task_id, generation=generation,
                                http_status=int(status[1]) if status else None, error_type=type(exc).__name__)
                    if str(exc) == "这句话需要云端模型，请先在 Agent 设置中填写 API Key。":
                        raise RuntimeError(str(exc)) from None
                    if task.image_attached and status and status[1] in {"400", "413", "415", "422"}:
                        raise RuntimeError(f"模型未接受带图请求（HTTP {status[1]}），请检查模型是否支持图片和工具调用。") from None
                    if status:
                        raise RuntimeError(f"模型规划失败（HTTP {status[1]}），请检查 Agent 设置后重试。") from None
                    raise RuntimeError("模型规划失败，请检查模型服务后重试。") from None

            input_source = task.context.get("source") if isinstance(task.context, dict) else None
            decision = self._decision_graph.decide(
                kind="voice" if input_source in {"voice", "speech", "microphone"} else "text",
                event_id=task_id, generation=generation, is_current=current, scene=scene,
                local_candidate=local_candidate,
                model_candidate=model_candidate,
                validate=validate,
            )
            plan, source = decision.value, decision.route
            if plan is None and current():
                raise RuntimeError("本轮未生成可执行计划，请重新发送指令。")
        except Exception as exc:
            self._finish_failed(task_id, str(exc))
            return
        if plan is None:
            return

        with self._lock:
            task = self._tasks.get(task_id)
            if (
                task is None
                or task.cancelled
                or task.generation != generation
                or generation != self._generation
            ):
                return
            task.plan = plan
            task.reply = plan.reply
            task.plan_source = source
            task.updated_at = time.time()
            trace_event(LOGGER, "agent.plan_validated", task_id=task_id, generation=generation,
                        source=source, actions=[action.name for action in plan.actions])
            LOGGER.info(
                "agent plan timing | task=%s source=%s queue_ms=%.0f plan_ms=%.0f",
                task_id, source, (started - task.queued_at) * 1000, (time.monotonic() - started) * 1000,
            )
            if plan.requires_confirmation:
                task.state = "WAITING_CONFIRMATION"
                LOGGER.info(
                    "agent plan waiting confirmation | task=%s actions=%s",
                    task_id,
                    [action.name for action in plan.actions],
                )
                return
            if (plan.actions and isinstance(task.context, dict) and task.context.get("defer_motion")
                    and (source == "cloud" or len(plan.actions) > 1)):
                task.state = "READY"
                trace_event(LOGGER, "agent.audio_wait", task_id=task_id, generation=generation, timeout_s=45)
                LOGGER.info(
                    "agent plan ready; waiting for audio | task=%s actions=%s",
                    task_id, [action.name for action in plan.actions],
                )
                return
            task.state = "DISPATCHING"
        LOGGER.info(
            "agent plan validated | task=%s actions=%s",
            task_id,
            [action.name for action in plan.actions],
        )
        self._dispatch(task_id, plan)

    def _request_cloud_plan(
        self, task: AgentTask, interruption: Any, available_actions: Any,
    ) -> InteractionPlan | None:
        with self._lock:
            settings = self._settings
            if settings is None or not settings.api_key:
                raise RuntimeError("这句话需要云端模型，请先在 Agent 设置中填写 API Key。")
            if task.cancelled or task.generation != self._generation:
                return None
            client = OpenAICompatibleClient(AgentClientSettings(
                base_url=settings.base_url, model=settings.model, api_key=settings.api_key,
            ))
            self._request_cancellations[task.task_id] = getattr(client, "cancel", lambda: None)
        LOGGER.info("agent model request started | task=%s", task.task_id)
        request_started = time.monotonic()
        try:
            memory_context = self._memory_context()
            catalog = available_actions() if callable(available_actions) else available_actions
            # 只取本轮新鲜快照，不把画面存进任务、历史或记忆文件。
            with self._lock:
                provider = self._robot_context_provider
                visual_generation = self._visual_generation
            robot_input = provider() if provider is not None else {}
            if not isinstance(robot_input, dict):
                robot_input = {}
            extras = {name: robot_input[name] for name in ("robot_context", "frame_jpeg") if robot_input.get(name) is not None}
            if extras.get("frame_jpeg") is not None:
                with self._lock:
                    # 关闭视觉授权与正在取得画面的请求交错时，也不能漏发取消。
                    if visual_generation != self._visual_generation or self._settings is not settings:
                        extras.pop("frame_jpeg", None)
                    else:
                        self._visual_clients.add(client)
            task.image_attached = extras.get("frame_jpeg") is not None
            if task.image_attached and _VISUAL_ACTION.search(task.original_text + "\n" + task.normalized_text):
                observed = extras.get("robot_context") or {}
                if observed.get("camera_ready") and observed.get("camera_session") is not None:
                    task.visual_action_session = (visual_generation, observed["camera_session"],
                                                  observed.get("companion_session"), observed.get("target_id"))
            trace_event(LOGGER, "agent.model_started", task_id=task.task_id, generation=task.generation,
                        visual=extras.get("frame_jpeg") is not None, scene_present=bool(extras.get("robot_context")))
            prompt = build_system_prompt(settings.agent_name, task.language)
            if (extras.get("robot_context") or {}).get("simulation") is True:
                prompt += ("\n本轮为 MuJoCo 仿真对话。所有动作只作用于虚拟 SO-101，"
                           "robot_connected 表示虚拟执行器就绪，关节角度为模型角度。"
                           "可以用虚拟动作回应，不调用跟随、连接或校准，不声称驱动真机。"
                           "本机仿真支持“开启人体跟随”（固定底座和肩部）和“开启手部跟随”（虚拟底座可转动）。"
                           "用户问能否跟手时说明上述本地指令，须经确认。状态见 simulation_follow。"
                           "若本轮附图，它是用户选择的真实相机拍摄的当前场景，不是虚拟机械臂渲染图。"
                           "face_visible、body_visible、arm_visible、hand_visible 和 hand_raised 是本机检测，"
                           "不要求全身入镜。区分画面里的人与虚拟关节。"
                           "本轮有图片时请直接依据本轮原图回答发型、发色、衣着等视觉问题，"
                           "忽略历史对话中关于相机是否连接或有没有附图的结论。"
                           "看不清的部分直说，不要根据关键点、聊天记录或猜测补全。")
            plan = client.request_plan(
                system_prompt=prompt,
                original_text=task.original_text,
                normalized_text=task.normalized_text,
                **({"conversation_context": interruption} if interruption else {}),
                **({"available_actions": catalog} if catalog else {}),
                **({"memory_context": memory_context} if memory_context else {}),
                **extras,
            )
            with self._lock:
                if extras.get("frame_jpeg") is not None and visual_generation != self._visual_generation:
                    raise RuntimeError("视觉授权已变化，本轮结果已取消。")
            return plan
        finally:
            with self._lock:
                self._request_cancellations.pop(task.task_id, None)
                self._visual_clients.discard(client)
            LOGGER.info(
                "agent model request released | task=%s elapsed_s=%.3f cancelled=%s merged_context=%s",
                task.task_id, time.monotonic() - request_started, task.cancelled, bool(interruption),
            )

    def _visual_action_ready(self, task: AgentTask) -> bool:
        """A delayed picture-based gesture needs the same live scene, including after TTS."""
        with self._lock:
            provider = self._decision_scene_provider
        scene = provider() if provider else {}
        with self._lock:
            current = (self._visual_generation, scene.get("camera_session"),
                       scene.get("companion_session"), scene.get("target_id"))
        return bool(task.visual_action_session == current and scene.get("vision_authorized")
                    and scene.get("camera_ready") and scene.get("robot_connected")
                    and scene.get("proximity") in {"SAFE", "SLOW"}
                    and (scene.get("face_visible") or scene.get("hand_visible")))

    def _dispatch(self, task_id: str, plan: InteractionPlan) -> None:
        with self._dispatch_gate:
            with self._lock:
                task = self._tasks.get(task_id)
                if (
                    task is None
                    or task.cancelled
                    or task.generation != self._generation
                ):
                    return
                context = task.context
                generation = task.generation
            dispatched_at = time.monotonic()
            try:
                if plan.actions and task.visual_action_session and not self._visual_action_ready(task):
                    raise RuntimeError("画面、目标或视觉授权已变化，已取消本次看图动作。")
                result = self._plan_callback(plan, context) if plan.actions else None
            except Exception as exc:
                self._finish_failed(task_id, f"Local plan dispatch failed: {exc}")
                return
            with self._lock:
                task = self._tasks.get(task_id)
                if (
                    task is None
                    or task.cancelled
                    or task.generation != generation
                    or generation != self._generation
                ):
                    return
                task.state = "COMPLETED"
                self._refresh_interaction_pending_locked()
                task.result = result
                task.updated_at = time.time()
            motion = result.get("agent_motion", {}) if isinstance(result, dict) else {}
            trace_event(LOGGER, "agent.plan_dispatched", task_id=task_id, generation=generation,
                        motion_id=motion.get("motion_id") if isinstance(motion, dict) else None,
                        actions=[action.name for action in plan.actions], elapsed_ms=round((time.monotonic() - dispatched_at) * 1000))
            self._remember_turn(task.original_text, plan.reply)
        LOGGER.info(
            "agent task completed | task=%s actions=%s dispatch_ms=%.0f",
            task_id,
            [action.name for action in plan.actions],
            (time.monotonic() - dispatched_at) * 1000,
        )

    def _finish_failed(self, task_id: str, error: str) -> None:
        safe_error = " ".join(str(error).split())[:500]
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or task.cancelled:
                return
            task.state = "FAILED"
            self._refresh_interaction_pending_locked()
            task.error = safe_error
            task.updated_at = time.time()
        LOGGER.warning("agent task failed | task=%s error=%s", task_id, safe_error)
        trace_event(LOGGER, "agent.task_failed", task_id=task_id, cause="planning_or_dispatch_failed")
