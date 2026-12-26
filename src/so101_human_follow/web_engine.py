from __future__ import annotations

import os
import copy
import math
import logging
import queue
import re
import statistics
import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from itertools import pairwise
from pathlib import Path
from typing import Any, Callable

from .agent_actions import (
    AgentKeyframe,
    AgentMotionPlan,
    AgentMotionTiming,
    AGENT_JOINTS,
    MAX_EXPLICIT_PLAN_SECONDS,
    VisualProximity,
    agent_frame_schedule,
    build_agent_motion_plan,
    calculate_agent_motion_timing,
    estimate_visual_proximity,
    step_toward_agent_target,
)
from .camera_device import camera_index_by_name
from .companion import CompanionMotion, CompanionRangeError, companion_hand_openness, head_target
from .companion_skills import CompanionSkillSelector
from .config import ALL_JOINTS, CONTROLLED_JOINTS, FIXED_JOINTS, AppConfig, PoseSettings
from .gaze_controller import (
    GAZE_CALIBRATION_COMMAND_LEAD, GAZE_CALIBRATION_FEEDBACK_LIMIT,
    GazeCalibration, GazeCalibrator, ImageGazeController, horizontal_command_lead,
)
from .gaze_storage import atomic_write_gaze, gaze_state_path, read_gaze
from .motion_profile import cosine_progress
from .motion_feedback import BodyMotionMonitor
from .body_recovery import BodyRecovery, BODY as RECOVERY_BODY
from .robot_trace import trace_event
from .pose_detector import (
    MediaPipePoseDetector,
    PoseDetection,
    annotate_frame,
    orient_camera_frame,
)
from .perception.observation import Detector, FrameObservation, RobotSample, pair_feedback
from .perception.pipeline import VisionPipeline
from .perception.runtime import LocalNames, LocalPeople
from .perception.fusion import JOINT_NAMES
from .pose_math import PoseFeatures
from .robot_adapter import CalibrationRangeError, SO101CalibrationSession, SO101RobotAdapter, preview_initial_positions
from .safe_range import (
    SafeRangeProfile,
    load_safe_range_profile,
    save_safe_range_profile,
)
from .safety import FEATURE_BY_JOINT, MotionController
from .teach_recording import TeachRecorder
from .teach_trajectory import action_metadata


CONTROL_FEATURES = tuple(dict.fromkeys(FEATURE_BY_JOINT.values()))
FIXED_POSITION_TIMEOUT_S = 10.0
RANGE_CAPTURE_TIMEOUT_S = 60.0
RANGE_POLL_INTERVAL_S = 0.20
BASE_CALIBRATION_TIMEOUT_S = 90.0
BASE_CALIBRATION_POLL_INTERVAL_S = 0.15
BASE_CALIBRATION_MIN_RAW_SPAN = 20
BASE_CALIBRATION_MOTORS = tuple(joint.removesuffix(".pos") for joint in ALL_JOINTS)
NEUTRAL_CAPTURE_TIMEOUT_S = 30.0
CONTROL_CONFIRMATION_CODE = "123"
AGENT_VISUAL_START_TIMEOUT_S = 15.0
AGENT_KEYFRAME_TIMEOUT_S = 15.0
AGENT_POSITION_TOLERANCE = 2.0  # LeRobot normalized positions, not degrees.
AGENT_BODY_FEEDBACK_TOLERANCE = 3.0
AGENT_PLAYBACK_TIMEOUT_S = 3.0
TRAJECTORY_TRACKING_TIMEOUT_S = 0.35
TEACH_MIN_CONTROL_HZ = 25.0
TEACH_TARGET_SMOOTHING_S = 0.04
TEACH_TARGET_MAX_AGE_S = 0.15
COMPANION_CONTROL_PERIOD_S = 0.05
COMPANION_FRAME_MAX_AGE_S = 0.75
COMPANION_PRESENCE_CONFIRM_S = 0.45
COMPANION_TARGET_GAP_S = 0.20
COMPANION_SEARCH_DURATION_S = 8.0
COMPANION_SEARCH_REST_S = 12.0
AGENT_INTERACTION_PREEMPT_REASON = "new utterance interrupted the previous interaction"


def _agent_feedback_tolerance(joint: str) -> float:
    # Loaded body joints can settle ~2.05 units away from their goal.  This is
    # an encoder arrival deadband, not an expansion of any travel/step limit.
    return (
        AGENT_POSITION_TOLERANCE if joint == "gripper.pos"
        else AGENT_BODY_FEEDBACK_TOLERANCE
    )


LOGGER = logging.getLogger("so101_human_follow.control")


def _horizontal_gaze_lead(observation: dict[str, Any]) -> float:
    """Derive the yaw quantum from the adapter's verified encoder calibration.

    Preserve the old allowance when an observation lacks those dimensions. The
    final writer retains its unchanged 1.25-unit raw-feedback guard either way.
    """
    joint = "shoulder_pan.pos"
    try:
        raw_low, raw_high = observation["raw_limits"][joint]
        norm_low, norm_high = observation["normalized_limits"][joint]
        values = (raw_low, raw_high, norm_low, norm_high)
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) for value in values):
            return GAZE_CALIBRATION_COMMAND_LEAD
        if raw_high <= raw_low or norm_high <= norm_low:
            return GAZE_CALIBRATION_COMMAND_LEAD
        return horizontal_command_lead((norm_high - norm_low) / (raw_high - raw_low))
    except (KeyError, TypeError, ValueError, OverflowError):
        return GAZE_CALIBRATION_COMMAND_LEAD


def _valid_base_calibration_sample(joint: str, value: int) -> bool:
    """Return whether a raw position is safe to include in EEPROM limits."""
    if value < 0 or value >= (1 << 15):
        return False
    # ID5 carries the arm-mounted camera cable and must remain within one turn.
    if joint == "wrist_roll" and value > 4095:
        return False
    return True


class ControlError(RuntimeError):
    pass


@dataclass
class ControlCommand:
    name: str
    payload: dict[str, Any]
    client_id: str | None = None
    submitted_epoch: int = 0
    event: threading.Event = field(default_factory=threading.Event)
    result: dict[str, Any] | None = None
    error: str | None = None
    started: bool = False
    cancelled: bool = False
    state_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


class ControlEngine:
    """Sole serial owner with an independent optional camera/inference worker."""

    def __init__(
        self,
        config: AppConfig,
        *,
        robot_allowed: bool,
        lease_timeout_s: float = 2.0,
        profile_path: str | Path | None = None,
        gaze_path: str | Path | None = None,
        detector_factory: Callable[[PoseSettings], Detector] | None = None,
    ):
        self.config = config
        self.robot_allowed = robot_allowed
        self.lease_timeout_s = lease_timeout_s
        self.profile_path = None if profile_path is None else Path(profile_path)

        self._lock = threading.RLock()
        self._send_lock = threading.RLock()
        self._frame_condition = threading.Condition(self._lock)
        self._commands: queue.Queue[ControlCommand] = queue.Queue(maxsize=8)
        self._shutdown = threading.Event()
        self._motion_stop = threading.Event()
        self._stop_sequence = 0
        self._motion_stop.set()
        self._thread: threading.Thread | None = None
        self._vision_thread: threading.Thread | None = None
        self._vision_stop: threading.Event | None = None
        self._camera_owner: str | None = None
        self._camera_name: str | None = None
        self._camera_session = 0
        self._detector_factory = detector_factory
        self._vision_subject = 0
        self._people = LocalPeople(Path(config.pose.model_path).parent)
        self._vision_frame: FrameObservation | None = None
        self._vision_feedback: deque[RobotSample] = deque(maxlen=16)
        self._local_names = LocalNames()
        self._epoch = 0

        self._preview_state = "STOPPED"
        self._preview_error: str | None = None
        self._robot_state = "DISABLED" if not robot_allowed else "DISCONNECTED"
        self._armed = False
        self._message = "Waiting to start"
        self._error: str | None = None

        self._operator_client: str | None = None
        self._operator_heartbeat = 0.0

        self._robot: SO101RobotAdapter | None = None
        self._connection_positions: dict[str, float] | None = None
        self._companion_mechanical_limits: dict[str, tuple[float, float]] | None = None
        self._companion_client: str | None = None
        self._companion_motion: CompanionMotion | None = None
        self._companion_last_tick: float | None = None
        self._companion_last_probe_at: float | None = None
        self._companion_presence: tuple[str, float] | None = None
        self._companion_last_eligible_at: float | None = None
        self._companion_state = "off"
        self._companion_reason = "陪伴模式已关闭。"
        self._companion_allow_search = False
        self._companion_allow_vertical_search = False
        self._companion_autonomous = False
        self._companion_interaction_until = 0.0
        self._companion_log_key: tuple[Any, ...] | None = None
        self._companion_write_rejection: str | None = None
        self._companion_frame_at: float | None = None
        self._companion_processed_at: float | None = None
        self._companion_search_at: float | None = None
        self._companion_track_id: str | None = None
        self._companion_skills = CompanionSkillSelector()
        self._companion_hand_sample: tuple[Any, ...] | None = None
        self._companion_hand_activity_until = 0.0
        self._companion_body_reference: dict[str, float] | None = None
        self._companion_expression_style = "neutral"
        self._companion_activity_log_at: float | None = None
        self._body_monitor = BodyMotionMonitor()
        self._body_feedback = self._body_monitor.update(0.0, {}, {})
        self._body_last_targets: dict[str, float] = {}
        self._body_last_nominal_targets: dict[str, float] = {}
        self._body_hold_pending = False
        self._body_recovery = None
        self._body_recovery_context = None
        self._body_recovery_queued = False
        self._body_recovery_status = {"state": "idle", "phase": "idle", "reason": "尚未请求肩肘恢复。"}
        self._body_fault_diagnostics: dict[str, Any] | None = None
        self._agentic_decision: dict[str, Any] | None = None
        self._companion_session = 0
        self._companion_social_last_id: str | None = None
        self._companion_social_next_at = 0.0
        self._companion_social_fault: dict | None = None
        self._companion_social_wait = "awaiting_decision"
        self._companion_social_wait_logged: tuple[str, float] | None = None
        self._social_monitor = BodyMotionMonitor(joints=tuple(j for j in ALL_JOINTS if j != "gripper.pos"))
        self._social_feedback = self._social_monitor.update(0.0, {}, {})
        self._social_last_targets: dict[str, float] = {}
        self._agent_social_context: dict | None = None
        self._agent_social_active = False
        self._agent_social_decision_id: str | None = None
        self._agent_social_entry: dict[str, float] = {}
        self._agent_social_excursion: dict[str, float] = {}
        self._agent_social_expected: dict[str, float] = {}
        self._agent_companion_skill_track: str | None = None
        self._agent_companion_hand_axes: tuple[str, ...] = ()
        self._user_interaction_pending = lambda: False
        self._gaze_path = (Path(gaze_path) if gaze_path is not None else
                           None if self.profile_path is None else gaze_state_path(self.profile_path.parent))
        self._gaze_calibration: GazeCalibration | None = None
        self._gaze_controller: ImageGazeController | None = None
        self._gaze_calibrator: GazeCalibrator | None = None
        self._gaze_client: str | None = None
        self._gaze_epoch: int | None = None
        self._gaze_tick_at: float | None = None
        self._gaze_preparing = False
        self._gaze_requested_at: float | None = None
        self._gaze_stop_sequence: int | None = None
        self._gaze_prepare_sample: dict[str, Any] | None = None
        self._gaze_phase = "idle"
        self._gaze_mode = "two_axis"
        self._gaze_preparation_detail = ""
        self._gaze_preparation_log_key: tuple[str, str] | None = None
        self._gaze_has_written = False
        self._gaze_written_axes: set[str] = set()
        self._gaze_pause_started_at: float | None = None
        self._gaze_pause_frame_after: float | None = None
        self._gaze_active_track_id: str | None = None
        self._gaze_invalidation_saved = False
        self._gaze_feedback_wait_key: tuple[str, str] | None = None
        self._gaze_feedback_diagnostics_read: set[tuple[str, str]] = set()
        self._gaze_feedback_diagnostics: dict[str, Any] = {}
        self._gaze_measured_sampling_stages: set[str] = set()
        self._gaze_sampling_summary_count = 0
        self._gaze_raw_observation: dict[str, Any] | None = None
        self._gaze_state = "uncalibrated"
        self._gaze_reason = "请先进行注视方向标定，再开启陪伴。"
        self._gaze_progress = 0.0
        self._gaze_error: tuple[float, float] | None = None
        self._gaze_fault_code: str | None = None
        self._teach = TeachRecorder(config.robot)
        self._teach_client: str | None = None
        self._teach_stop_reason: str | None = None
        self._teach_last_send: float | None = None
        self._teach_target: tuple[float, dict[str, float]] | None = None
        self._teach_motion_started_at = 0.0
        self._teach_leader_read_s = 0.0
        self._teach_target_stale = False
        self._teach_error: str | None = None
        self._release_pending = False
        self._controller = MotionController(
            preview_initial_positions(), config.mapping, config.safety
        )
        self._initial = dict(self._controller.initial)
        self._last_action = self._controller.hold()
        self._last_send_time: float | None = None
        self._last_motion_telemetry_time = 0.0
        self._motion_telemetry_run: tuple[str, float] | None = None
        self._motion_telemetry_log_at = 0.0
        self._motion_telemetry_ticks: deque[tuple[float, bool]] = deque(maxlen=64)

        # Conversational Agent motion is a separate, semantic layer around the
        # existing controller.  It never owns the serial bus: keyframes are
        # advanced by this same control thread and sent through the same adapter.
        self._agent_plan: AgentMotionPlan | None = None
        self._agent_timing: AgentMotionTiming | None = None
        self._agent_speech_duration_s: float | None = None
        self._agent_media_duration_s: float | None = None
        self._agent_playback_rate = 1.0
        self._agent_playback: dict[str, Any] | None = None
        self._agent_audio_paused = False
        self._agent_frame_origin: dict[str, float] | None = None
        self._agent_frame_duration_s = 0.0
        self._agent_frame_hold_s = 0.0
        self._agent_frame_joint_schedule: dict[str, tuple[float, float]] = {}
        self._agent_frame_elapsed_s = 0.0
        self._agent_frame_tick_at: float | None = None
        self._agent_measured_speeds: dict[str, float] = {}
        self._agent_cycle_s: float | None = None
        self._agent_feedback_sample: tuple[float, dict[str, float], dict[str, float]] | None = None
        self._trajectory_error_since: dict[str, float] = {}
        self._agent_hold_positions: dict[str, float] = {}
        self._agent_semantic_actions: list[dict[str, Any]] = []
        self._agent_source_indices: list[int] = []
        self._agent_completed_cycles: dict[int, int] = {}
        self._agent_last_snapshot: dict[str, Any] = {}
        self._agent_plan_client: str | None = None
        self._agent_plan_epoch: int | None = None
        self._agent_plan_index = 0
        self._agent_plan_started_at: float | None = None
        self._agent_keyframe_reached_at: float | None = None
        self._agent_keyframe_started_at: float | None = None
        self._agent_visual_wait_started_at: float | None = None
        self._agent_recovery_positions: dict[str, float] | None = None
        self._agent_recovery_joints: tuple[str, ...] = ()
        self._agent_hold_pending = False
        self._agent_raw_hold_pending = False
        self._agent_pending_hold_joints: tuple[str, ...] | None = None
        self._agent_return_verified = False
        self._agent_motion_state = "IDLE"
        self._agent_motion_message = "No Agent motion is active"
        self._agent_motion_error: str | None = None
        self._pet_restore_positions: dict[str, float] | None = None
        self._visual_proximity = VisualProximity("UNKNOWN", "not started")
        self._visual_proximity_time: float | None = None
        self._last_safe_visual_time: float | None = None

        self._calibration_fingerprint: str | None = None
        self._safe_profile: SafeRangeProfile | None = None
        self._safe_profile_error: str | None = None
        self._pending_fixed_positions: dict[str, float] | None = None
        self._range_state = "IDLE"
        self._range_started_at: float | None = None
        self._range_last_poll = 0.0
        self._range_current: dict[str, float] | None = None
        self._range_mins: dict[str, float] = {}
        self._range_maxes: dict[str, float] = {}
        self._range_cancel_requested: str | None = None
        self._fixed_position_started_at: float | None = None

        self._base_calibration: SO101CalibrationSession | None = None
        self._base_calibration_state = "IDLE"
        self._base_calibration_started_at: float | None = None
        self._base_calibration_last_poll = 0.0
        self._base_calibration_current: dict[str, int] = {}
        self._base_calibration_mins: dict[str, int] = {}
        self._base_calibration_maxes: dict[str, int] = {}
        self._base_calibration_error: str | None = None
        self._base_calibration_cancel_requested: str | None = None

        self._detection = PoseDetection(None, (), 0, "not started")
        self._latest_features: PoseFeatures | None = None
        self._latest_valid_features: frozenset[str] = frozenset()
        self._feature_last_seen: dict[str, float | None] = {
            feature: None for feature in CONTROL_FEATURES
        }
        self._last_pose_time: float | None = None
        self._last_center_x: float | None = None
        self._valid_streak = 0
        self._neutral: PoseFeatures | None = None
        self._neutral_samples: dict[str, list[float]] = {
            feature: [] for feature in CONTROL_FEATURES
        }
        self._collecting_neutral = False
        self._neutral_started_at: float | None = None
        self._neutral_last_features: PoseFeatures | None = None
        self._neutral_collection_error: str | None = None

        self._preview_jpeg: bytes | None = None
        self._latest_jpeg: bytes | None = None  # Clean JPEG cache for one capture.
        self._degree_scales: dict[str, float] = {}
        self._idle_feedback_due = 0.0
        self._frame_revision = 0
        self._last_frame_time: float | None = None
        if self._gaze_path is not None and self._gaze_path.is_file():
            try:
                self._gaze_calibration = GazeCalibration.from_dict(read_gaze(self._gaze_path))
                self._gaze_controller = ImageGazeController(self._gaze_calibration)
                self._gaze_state, self._gaze_reason = "ready", "已载入注视标定，连接设备后检查是否匹配。"
            except (OSError, ValueError, TypeError, KeyError) as exc:
                LOGGER.warning("gaze calibration ignored | %s", exc)
                self._gaze_reason = "注视标定文件无效，请重新标定。"
        LOGGER.info(
            "engine initialized | robot_id=%s port=%s robot_allowed=%s log=%s",
            self.config.robot.id,
            self.config.robot.port,
            self.robot_allowed,
            Path(__file__).resolve().parents[2] / "logs" / "control.log",
        )

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._shutdown.clear()
            self._message = "正在启动本地控制服务。"
            self._error = None
            self._thread = threading.Thread(
                target=self._run,
                name="so101-web-control",
                daemon=False,
            )
            self._thread.start()
            LOGGER.info("control engine start requested")

    def shutdown(self, timeout_s: float = 10.0) -> None:
        LOGGER.info("control engine shutdown requested")
        self.disarm("server shutdown")
        self._shutdown.set()
        self.disconnect_camera()
        try:
            self._commands.put_nowait(ControlCommand("shutdown", {}))
        except queue.Full:
            pass
        thread = self._thread
        if thread is not None:
            thread.join(timeout_s)
            if thread.is_alive():
                LOGGER.error("control thread did not stop within %.1f seconds", timeout_s)
                print("WARNING: control thread did not stop; use the physical power switch if needed.")
        vision_thread = self._vision_thread
        if vision_thread is not None:
            vision_thread.join(min(timeout_s, 2.0))

    def heartbeat(self, client_id: str) -> bool:
        if not client_id:
            return False
        now = time.monotonic()
        disarm_reason = None
        with self._lock:
            expired = (
                self._operator_client is not None
                and now - self._operator_heartbeat > self.lease_timeout_s
            )
            if self._operator_client is None or expired:
                if expired:
                    # Invalidate commands from the previous lease even when the arm
                    # was already DISARMED.
                    self._motion_stop.set()
                    self._epoch += 1
                if expired and (self._armed or self._agent_plan is not None or self._companion_client is not None
                                or self._gaze_client is not None):
                    disarm_reason = "operator lease expired"
                # Native browser confirmation prompts pause JavaScript timers, so the
                # status heartbeat can legitimately expire while the operator is
                # confirming the next calibration step.  Keep torque-free/manual
                # calibration sessions alive; the next local request reacquires the
                # lease.  Powered following is still disarmed below when applicable.
                self._operator_client = client_id
                self._operator_heartbeat = now
                owner = True
            elif self._operator_client == client_id:
                self._operator_heartbeat = now
                owner = True
            else:
                owner = False
        if disarm_reason:
            LOGGER.warning("operator lease expired; disarming")
            self.disarm(disarm_reason)
        return owner

    def has_lease(self, client_id: str) -> bool:
        now = time.monotonic()
        with self._lock:
            return bool(
                client_id
                and self._operator_client == client_id
                and now - self._operator_heartbeat <= self.lease_timeout_s
            )

    def disarm(self, reason: str = "operator request") -> None:
        self._stop_sequence += 1
        self._motion_stop.set()
        # If a serial write is already in flight, it cannot be interrupted. Holding this
        # gate guarantees that no stale write can start after disarm() returns.
        with self._send_lock:
            with self._lock:
                was_armed = self._armed
                was_agent_active = self._agent_plan is not None
                self._armed = False
                self._epoch += 1
                trace_event(LOGGER, "motion_disarmed", epoch=self._epoch, stop_sequence=self._stop_sequence)
                self._agentic_decision = None
                self._motion_stop.set()
                self._cancel_gaze_locked(f"注视标定已停止：{reason}")
                if reason == AGENT_INTERACTION_PREEMPT_REASON:
                    self._stop_companion_motion_locked()
                else:
                    self._disable_companion_locked()
                if was_agent_active:
                    self._cancel_agent_plan_locked(reason)
                if self._teach.sync_active and self._teach_stop_reason is None:
                    self._teach_stop_reason = reason
                if self._range_state in {
                    "POSITIONING_FIXED",
                    "STARTING",
                    "RECORDING",
                    "WAITING_RETURN",
                } and reason != (
                    "safe-range capture started"
                ):
                    self._range_cancel_requested = (
                        f"{reason}; range values were not saved"
                    )
                if self._base_calibration_state in {
                    "WAITING_MIDDLE",
                    "MIDDLE_CAPTURED",
                    "RECORDING",
                    "RANGE_INCOMPLETE",
                }:
                    self._base_calibration_cancel_requested = reason
                if self._robot is not None and self._robot_state not in {
                    "FAULT",
                    "DISCONNECTING",
                    "RANGE_RECORDING",
                }:
                    self._robot_state = "CONNECTED_DISARMED"
                if was_armed or reason != "operator request":
                    self._message = f"DISARMED: {reason}"
        LOGGER.info(
            "DISARM | reason=%s | was_armed=%s | agent_active=%s",
            reason,
            was_armed,
            was_agent_active,
        )

    def stop_following(self, reason: str = "operator pressed stop-following") -> None:
        """DISARM without making a false torque-hold promise during release."""

        with self._send_lock:
            with self._lock:
                release_in_progress = (
                    self._release_pending or self._robot_state == "DISCONNECTING"
                )
            self.disarm(reason)
            if release_in_progress:
                raise ControlError(
                    "Following was DISARMED, but torque release is already queued or in "
                    "progress and cannot be cancelled by STOP. Support the arm and use "
                    "the physical power switch if the situation is unsafe."
                )

    def submit(
        self,
        name: str,
        payload: dict[str, Any] | None = None,
        *,
        client_id: str | None = None,
        timeout_s: float = 30.0,
    ) -> dict[str, Any]:
        thread = self._thread
        if thread is None or not thread.is_alive():
            raise ControlError("Control thread is not running.")
        gate = self._send_lock if name == "disconnect" else nullcontext()
        with gate:
            with self._lock:
                if name == "disconnect":
                    expected = CONTROL_CONFIRMATION_CODE
                    if str((payload or {}).get("confirmation", "")) != expected:
                        raise ControlError(
                            f"Confirmation must exactly match: {expected}"
                        )
                    if not self._lease_valid_locked(client_id, time.monotonic()):
                        raise ControlError(
                            "The browser control lease expired before torque release."
                        )
                    if self._release_pending:
                        raise ControlError("Torque release is already queued or in progress.")
                    self._release_pending = True
                submitted_epoch = self._epoch
            if name == "disconnect":
                # Reserving a torque release must never leave pose following active while
                # the command waits in the worker queue.
                self.disarm("torque release queued")
            command = ControlCommand(
                name,
                payload or {},
                client_id=client_id,
                submitted_epoch=submitted_epoch,
            )
            try:
                self._commands.put_nowait(command)
                trace_event(LOGGER, "command_queued", command=name, epoch=submitted_epoch)
            except queue.Full as exc:
                if name == "disconnect":
                    with self._lock:
                        self._release_pending = False
                raise ControlError("Control command queue is busy; try again.") from exc
        if not command.event.wait(timeout_s):
            with command.state_lock:
                command.cancelled = True
                started = command.started
            if started:
                raise ControlError(
                    f"Command '{name}' is still finishing. Check the live status before "
                    "issuing another command."
                )
            raise ControlError(f"Command '{name}' was cancelled before it started.")
        if command.error:
            raise ControlError(command.error)
        return command.result or {"ok": True}

    def status(self, client_id: str | None = None) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            pose_age = None if self._last_pose_time is None else max(0.0, now - self._last_pose_time)
            frame_age = None if self._last_frame_time is None else max(0.0, now - self._last_frame_time)
            send_age = None if self._last_send_time is None else max(0.0, now - self._last_send_time)
            lease_age = (
                None
                if self._operator_client is None
                else max(0.0, now - self._operator_heartbeat)
            )
            operator = bool(
                client_id
                and self._operator_client == client_id
                and lease_age is not None
                and lease_age <= self.lease_timeout_s
            )
            pose_fresh = pose_age is not None and pose_age <= self.config.safety.tracking_timeout_s
            feature_ages = {
                feature: (
                    None
                    if self._feature_last_seen[feature] is None
                    else max(0.0, now - self._feature_last_seen[feature])
                )
                for feature in CONTROL_FEATURES
            }
            valid_channels = sorted(
                set(self._latest_valid_features) & set(CONTROL_FEATURES)
            )
            feature_values = {
                feature: (
                    None
                    if self._latest_features is None
                    else float(getattr(self._latest_features, feature))
                )
                for feature in CONTROL_FEATURES
            }
            profile_ready = self._safe_profile is not None
            range_recording = self._range_state == "RECORDING"
            fixed_positioning = self._range_state == "POSITIONING_FIXED"
            range_elapsed = (
                0.0
                if self._range_started_at is None
                else max(0.0, now - self._range_started_at)
            )
            range_remaining = (
                max(0.0, RANGE_CAPTURE_TIMEOUT_S - range_elapsed)
                if range_recording
                else None
            )
            fixed_elapsed = (
                0.0
                if self._fixed_position_started_at is None
                else max(0.0, now - self._fixed_position_started_at)
            )
            fixed_remaining = (
                max(0.0, FIXED_POSITION_TIMEOUT_S - fixed_elapsed)
                if fixed_positioning
                else None
            )
            base_state = self._base_calibration_state
            base_active = base_state in {
                "STARTING",
                "WAITING_MIDDLE",
                "MIDDLE_CAPTURED",
                "RECORDING",
                "RANGE_INCOMPLETE",
                "SAVING",
                "CANCELLING",
            }
            base_elapsed = (
                0.0
                if self._base_calibration_started_at is None
                else max(0.0, now - self._base_calibration_started_at)
            )
            base_remaining = (
                max(0.0, BASE_CALIBRATION_TIMEOUT_S - base_elapsed)
                if base_state == "RECORDING"
                else None
            )
            neutral_elapsed = (
                0.0
                if self._neutral_started_at is None
                else max(0.0, now - self._neutral_started_at)
            )
            neutral_remaining = (
                max(0.0, NEUTRAL_CAPTURE_TIMEOUT_S - neutral_elapsed)
                if self._collecting_neutral
                else None
            )
            proximity_age = (
                None
                if self._visual_proximity_time is None
                else max(0.0, now - self._visual_proximity_time)
            )
            agent_active = self._agent_plan is not None
            agent_elapsed = (
                None
                if self._agent_plan_started_at is None
                else max(0.0, now - self._agent_plan_started_at)
            )
            can_start_agent_motion = bool(
                operator
                and self._robot is not None
                and self._robot.connected
                and self._robot_state == "CONNECTED_DISARMED"
                and not self._armed
                and not agent_active
                and not self._teach.active
                and self._safe_profile is not None
                and not self._collecting_neutral
                and self._range_state == "IDLE"
                and not base_active
                and not self._release_pending
                and self._error is None
            )
            can_arm = bool(
                operator
                and self._robot is not None
                and self._robot.connected
                and self._robot_state == "CONNECTED_DISARMED"
                and not agent_active
                and not self._teach.active
                and not self._release_pending
                and profile_ready
                and self._preview_state == "RUNNING"
                and self._neutral is not None
                and not self._collecting_neutral
                and self._latest_features is not None
                and pose_fresh
                and self._valid_streak >= self.config.safety.valid_frames_before_arm
                and self._error is None
            )

            joint_rows = []
            controlled = set(self.config.mapping.controlled_joints)
            for index, name in enumerate(ALL_JOINTS, start=1):
                role = "moving" if name in controlled else "fixed"
                mapping = {
                    "elbow_flex.pos": "human_elbow_angle",
                    "wrist_flex.pos": "human_upper_arm_lift",
                    "wrist_roll.pos": "hand_roll",
                    "gripper.pos": "hand_open",
                }.get(name, "fixed_at_startup")
                joint_rows.append(
                    {
                        "id": index,
                        "name": name,
                        "role": role,
                        "mapping": mapping,
                        "startup": self._initial.get(name),
                        "last_command": self._last_action.get(name),
                        "current": (
                            None if self._range_current is None else self._range_current.get(name)
                        ),
                        "safe_min": (
                            self._safe_profile.controlled_limits[name][0]
                            if self._safe_profile is not None and name in CONTROLLED_JOINTS
                            else self._range_mins.get(name)
                        ),
                        "safe_max": (
                            self._safe_profile.controlled_limits[name][1]
                            if self._safe_profile is not None and name in CONTROLLED_JOINTS
                            else self._range_maxes.get(name)
                        ),
                        "fixed_target": (
                            self._safe_profile.fixed_positions.get(name)
                            if self._safe_profile is not None
                            else (
                                None
                                if self._pending_fixed_positions is None
                                else self._pending_fixed_positions.get(name)
                            )
                        ),
                    }
                )

            return {
                "preview_state": self._preview_state,
                "preview_error": self._preview_error,
                "camera_name": self._camera_name,
                "camera_session": self._camera_session,
                "robot_allowed": self.robot_allowed,
                "robot_port": self.config.robot.port,
                "robot_state": self._robot_state,
                "robot_connected": bool(self._robot is not None and self._robot.connected),
                "teach_active": self._teach.active,
                "teach_following": self._teach.sync_active,
                "armed": self._armed,
                "message": self._message,
                "error": self._error,
                "pose_reason": self._detection.reason,
                "people_count": self._detection.scene_count,
                "pose_count": self._detection.people_count,
                "vision_unavailable": list(self._detection.failed_channels),
                "pose_valid": self._latest_features is not None and pose_fresh,
                "valid_channels": valid_channels,
                "feature_values": feature_values,
                "channel_age_s": feature_ages,
                "pose_age_s": pose_age,
                "frame_age_s": frame_age,
                "last_send_age_s": send_age,
                "valid_streak": self._valid_streak,
                "neutral_ready": self._neutral is not None,
                "neutral_collecting": self._collecting_neutral,
                "neutral_progress": min(self._neutral_progress_locked().values(), default=0),
                "neutral_channel_progress": self._neutral_progress_locked(),
                "neutral_required": self.config.pose.neutral_sample_count,
                "neutral_timeout_s": NEUTRAL_CAPTURE_TIMEOUT_S,
                "neutral_elapsed_s": neutral_elapsed if self._collecting_neutral else None,
                "neutral_remaining_s": neutral_remaining,
                "neutral_error": self._neutral_collection_error,
                "operator": operator,
                "lease_age_s": lease_age,
                "lease_timeout_s": self.lease_timeout_s,
                "motion_epoch": self._epoch,
                "can_arm": can_arm,
                "can_start_agent_motion": can_start_agent_motion,
                "companion": self._companion_status_locked(),
                "visual_proximity": {
                    "state": self._visual_proximity.state,
                    "reason": self._visual_proximity.reason,
                    "shoulder_size": self._visual_proximity.shoulder_size,
                    "palm_size": self._visual_proximity.palm_size,
                    "head_size": self._visual_proximity.head_size,
                    "age_s": proximity_age,
                    "metric_distance_available": False,
                },
                "agent_motion": {
                    "execution_feedback": copy.deepcopy(self._social_feedback),
                    "measured_excursion": dict(self._agent_social_excursion),
                    "planned_excursion": dict(self._agent_social_expected),
                    "decision_id": self._agent_social_decision_id,
                    "excluded_joints": list(getattr(self.config.robot, "agent_excluded_joints", ())),
                    "state": self._agent_motion_state,
                    "motion_id": self._agent_plan_epoch if agent_active else None,
                    "active": agent_active,
                    "name": self._agent_plan.name if agent_active else None,
                    "step_index": self._agent_plan_index,
                    "step_count": (
                        0 if self._agent_plan is None else len(self._agent_plan.keyframes)
                    ),
                    "elapsed_s": agent_elapsed,
                    "message": self._agent_motion_message,
                    "error": self._agent_motion_error,
                    "pet_pose_saved": self._pet_restore_positions is not None,
                    "recovery_available": self._agent_recovery_positions is not None,
                    "return_verified": self._agent_return_verified,
                    "timing": None if self._agent_timing is None else {
                        "speech_duration_s": self._agent_speech_duration_s,
                        "estimated_remaining_s": self._agent_timing.estimated_duration_s,
                        "speeds": dict(self._agent_timing.speeds),
                        "max_speeds": dict(self._agent_timing.max_speeds),
                        "effective_speeds": dict(self._agent_timing.effective_speeds),
                        "playback_state": None if self._agent_playback is None else self._agent_playback["state"],
                        "reason": self._agent_timing.reason,
                        "units": "normalized_positions_per_second",
                    },
                },
                "safe_range": {
                    "state": self._range_state,
                    "profile_ready": profile_ready,
                    "profile_error": self._safe_profile_error,
                    "test_mode": self.config.safety.skip_safe_range_calibration,
                    "skipped": self.config.safety.skip_safe_range_calibration,
                    "fixed_ready": self._pending_fixed_positions is not None,
                    "timeout_s": (
                        FIXED_POSITION_TIMEOUT_S
                        if fixed_positioning
                        else RANGE_CAPTURE_TIMEOUT_S
                    ),
                    "remaining_s": fixed_remaining if fixed_positioning else range_remaining,
                    "fixed_timeout_s": FIXED_POSITION_TIMEOUT_S,
                    "fixed_remaining_s": fixed_remaining,
                    "range_timeout_s": RANGE_CAPTURE_TIMEOUT_S,
                    "range_remaining_s": range_remaining,
                    "current": dict(self._range_current or {}),
                    "mins": dict(self._range_mins),
                    "maxes": dict(self._range_maxes),
                    "value_unit": "normalized_position",
                },
                "base_calibration": {
                    "state": base_state,
                    "active": base_active,
                    "error": self._base_calibration_error,
                    "timeout_s": BASE_CALIBRATION_TIMEOUT_S,
                    "remaining_s": base_remaining,
                    "current_raw": dict(self._base_calibration_current),
                    "mins_raw": dict(self._base_calibration_mins),
                    "maxes_raw": dict(self._base_calibration_maxes),
                },
                "can_connect": bool(
                    operator
                    and self.robot_allowed
                    and self._robot is None
                    and self._robot_state in {"DISCONNECTED", "FAULT"}
                    and not base_active
                    and not self._teach.active
                ),
                "can_start_base_calibration": bool(
                    operator
                    and self.robot_allowed
                    and self._robot is None
                    and not base_active
                    and not self._teach.active
                ),
                "can_capture_base_middle": bool(
                    operator and base_state == "WAITING_MIDDLE"
                ),
                "can_start_base_range": bool(
                    operator and base_state in {"MIDDLE_CAPTURED", "RANGE_INCOMPLETE"}
                ),
                "can_finish_base_calibration": bool(
                    operator and base_state == "RECORDING"
                ),
                "can_cancel_base_calibration": bool(operator and base_active),
                "can_collect_neutral": bool(
                    operator
                    and self._preview_state == "RUNNING"
                    and self._latest_features is not None
                    and not self._armed
                    and not agent_active
                    and not self._teach.active
                    and not self._release_pending
                    and not self._collecting_neutral
                    and (not self.robot_allowed or profile_ready)
                    and self._range_state == "IDLE"
                    and (
                        not self.robot_allowed
                        or self._robot_state == "CONNECTED_DISARMED"
                    )
                ),
                "can_disconnect": bool(
                    operator
                    and self._robot is not None
                    and not self._armed
                    and not self._release_pending
                    and self._robot_state in {"CONNECTED_DISARMED", "FAULT"}
                ),
                "can_capture_fixed": bool(
                    operator
                    and not self.config.safety.skip_safe_range_calibration
                    and self._robot is not None
                    and self._robot.connected
                    and self._robot_state == "CONNECTED_DISARMED"
                    and not self._armed
                    and not self._collecting_neutral
                    and self._range_state == "IDLE"
                ),
                "can_start_safe_range": bool(
                    False
                ),
                "can_finish_safe_range": bool(
                    operator
                    and not self.config.safety.skip_safe_range_calibration
                    and self._range_state == "WAITING_RETURN"
                ),
                "can_cancel_safe_range": bool(
                    operator
                    and not self.config.safety.skip_safe_range_calibration
                    and self._range_state
                    in {"POSITIONING_FIXED", "STARTING", "RECORDING", "WAITING_RETURN"}
                ),
                "release_pending": self._release_pending,
                "port": self.config.robot.port,
                "robot_id": self.config.robot.id,
                "camera": {
                    "index": self.config.camera.index,
                    "width": self.config.camera.width,
                    "height": self.config.camera.height,
                    "fps": self.config.camera.fps,
                    "rotation_degrees": self.config.camera.rotation_degrees,
                    "flip_horizontal": self.config.camera.flip_horizontal,
                    "flip_vertical": self.config.camera.flip_vertical,
                },
                "pose_side": self.config.pose.side,
                "control_hz": self.config.robot.control_hz,
                "joints": joint_rows,
                "frame_revision": self._frame_revision,
            }

    def _vision_editable_locked(self):
        return not (self._armed or self._companion_client or self._teach.active
                    or self._gaze_client or self._base_calibration or self._range_state != "IDLE"
                    or self._collecting_neutral or self._body_recovery or self._agent_plan
                    or self._agent_hold_pending or self._release_pending)

    def _owned_frame_locked(self, client_id: str, now: float) -> FrameObservation | None:
        frame = self._vision_frame
        if (frame is None or self._preview_state != "RUNNING" or self._camera_owner != client_id
                or not self._lease_valid_locked(client_id, now) or not frame.fresh(now, self._camera_session)):
            return None
        return frame

    def local_observation(self, client_id: str, *, with_image=False) -> tuple[FrameObservation, RobotSample | None] | None:
        """本机 Python 消费接口，不是网页路由。仅显式请求时提供原图副本。"""
        with self._lock:
            frame = self._owned_frame_locked(client_id, time.monotonic())
            if frame is None or frame.image_bgr is None:
                return None
            sample = pair_feedback(frame, self._vision_feedback)
        return replace(frame, image_bgr=frame.image_bgr.copy() if with_image else None), sample

    def _enrollment_token_locked(self, frame):
        if frame is None or not self._vision_editable_locked():
            return None
        d = frame.detection
        if (d.head_source != "face" or not d.head_verified or not d.head_track_id or not d.head_box
                or len(d.face_boxes) != 1 or d.scene_count != 1 or d.reason == "person changed"):
            return None
        return f"{frame.camera_session}:{d.head_track_id}:{self._vision_subject}:{self._people.generation}"

    def vision_status(self, client_id: str):
        # 人名仅经独立的本机控制页接口返回，通用状态、视频叠字和云端场景不含姓名。
        if not self.has_lease(client_id):
            raise ControlError("请先取得本页控制权。")
        generation = self._people.generation
        gallery = self._people.status()
        with self._lock:
            now = time.monotonic()
            if not self._lease_valid_locked(client_id, now):
                raise ControlError("本页控制权已过期。")
            if generation != self._people.generation:
                raise ControlError("人物库已更新，请重试。")
            frame = self._owned_frame_locked(client_id, now)
            detection = frame.detection if frame else None
            names = self._local_names.current(now, self._people.generation) if frame else ()
            preferred = [f for f in names if f.preferred]
            named = preferred[0] if len(preferred) == 1 else (
                names[0] if len(names) == 1 and detection.scene_count == 1 else None)
            return {**gallery, "camera_ready": frame is not None, "can_edit": self._vision_editable_locked(),
                    "capture_token": self._enrollment_token_locked(frame),
                    "name": named.name if named else None,
                    "face_visible": bool(detection and detection.has_face),
                    "body_visible": bool(detection and (detection.people_count or detection.body_boxes)),
                    "visible_joints": [JOINT_NAMES[i] for i in detection.visible_joints] if detection else [],
                    "hand_visible": bool(detection and detection.hand_landmarks)}

    def _edit_people(self, client_id: str, action: str, value, capture_token=None):
        with self._lock:
            session = self._camera_session
            frame = self._owned_frame_locked(client_id, time.monotonic()) if action == "enroll" else None

        def validate():
            with self._lock:
                now = time.monotonic()
                if not self._lease_valid_locked(client_id, now):
                    raise ControlError("请先取得本页控制权。")
                if not self._vision_editable_locked():
                    raise ControlError("请先暂停陪伴、跟随、标定和动作，再管理人物。")
                if action != "enroll":
                    return
                current = self._owned_frame_locked(client_id, now)
                if (not frame or frame.image_bgr is None or not current or session != self._camera_session
                        or not frame.fresh(now, session) or not frame.detection.head_track_id
                        or not capture_token or capture_token != self._enrollment_token_locked(current)
                        or capture_token != self._enrollment_token_locked(frame)):
                    raise ControlError("请连接相机，保持一张清晰、稳定的人脸入镜后再录入。")

        validate()
        try:
            # 模型与数据库操作不持有控制锁，等待期间相机可能变化，取样前再次校验。
            self._people.change(action, value, frame, validate=validate)
        except ValueError as exc:
            raise ControlError(str(exc)) from None
        return self.vision_status(client_id)

    def enroll_face(self, client_id: str, name: str, capture_token: str):
        return self._edit_people(client_id, "enroll", name, capture_token)

    def delete_face(self, client_id: str, person_id: str):
        return self._edit_people(client_id, "delete", person_id)

    def prefer_face(self, client_id: str, person_id: str | None):
        return self._edit_people(client_id, "prefer", person_id)

    def camera_frames(self) -> Iterator[bytes]:
        with self._lock:
            session = self._camera_session
        revision = -1
        while True:
            with self._frame_condition:
                while (
                    session == self._camera_session
                    and self._preview_state in {"STARTING", "RUNNING"}
                    and not self._shutdown.is_set()
                ):
                    jpeg = self._preview_jpeg
                    if jpeg is not None and self._frame_revision > revision:
                        revision = self._frame_revision
                        break
                    self._frame_condition.wait()
                else:
                    return
            yield jpeg

    def _camera_status_locked(self) -> dict[str, Any]:
        return {
            "ok": True,
            "camera_name": self._camera_name,
            "camera_session": self._camera_session,
            "preview_state": self._preview_state,
            "preview_error": self._preview_error,
        }

    def _gaze_metadata_locked(self) -> dict[str, Any]:
        """Bind measurements to this physical arm and the oriented camera image."""
        camera = self.config.camera
        return {
            "camera_name": (self._camera_name or camera.wrist_name).strip().casefold(),
            "rotation_degrees": camera.rotation_degrees,
            "flip_horizontal": camera.flip_horizontal, "flip_vertical": camera.flip_vertical,
            "width": camera.width, "height": camera.height,
            "robot_id": self.config.robot.id, "robot_port": self.config.robot.port,
            "calibration_fingerprint": self._calibration_fingerprint or "",
            "limits": ({joint: list(values) for joint, values in self.companion_joint_limits().items()}
                       if self._companion_mechanical_limits is not None else None),
        }

    def _gaze_ready_locked(self) -> bool:
        return bool(
            self._gaze_calibration is not None and self._gaze_controller is not None
            and self._companion_mechanical_limits is not None
            and self._robot is not None and self._robot.connected
            and self._gaze_calibration.metadata == self._gaze_metadata_locked()
            and self._gaze_state not in {"fault", "pose_changed"}
            and self._gaze_client is None
        )

    def _gaze_mode_locked(self) -> str:
        if self._gaze_client is not None or self._gaze_calibration is None:
            return self._gaze_mode
        return "horizontal" if getattr(self._gaze_calibration, "mode", "full") == "horizontal" else "two_axis"

    def _gaze_axes_locked(self) -> tuple[str, ...]:
        return (("shoulder_pan.pos",) if self._gaze_mode_locked() == "horizontal"
                else ("shoulder_pan.pos", "wrist_flex.pos"))

    def _gaze_target_locked(self, now: float, client_id: str) -> tuple[float, float] | None:
        return self._gaze_target_status_locked(now, client_id)[0]

    def _gaze_target_status_locked(
        self, now: float, client_id: str,
    ) -> tuple[tuple[float, float] | None, str, str]:
        """Return a face only when both identity and motion guards allow it."""
        center, cause, reason = self._gaze_face_status_locked(now, client_id)
        if center is None:
            return None, cause, reason
        if self._visual_proximity.state == "TOO_CLOSE":
            return None, "proximity_too_close", "人脸或手部距离镜头过近，暂停注视探测。"
        if self._visual_proximity.state not in {"SAFE", "SLOW"}:
            return None, "proximity_unknown", "等待镜头距离检查恢复正常。"
        return center, "", ""

    def _gaze_face_status_locked(
        self, now: float, client_id: str,
    ) -> tuple[tuple[float, float] | None, str, str]:
        """Face visibility is independent of joint ranges and visual proximity."""
        if not self._companion_camera_ready_locked(now, client_id):
            return None, "camera_not_ready", "等待腕部相机连接并提供新画面。"
        if self._companion_frame_at is None or not -0.02 <= now - self._companion_frame_at <= 0.25:
            return None, "frame_stale", "人脸画面更新较慢，等待新画面。"
        if (self._detection.people_count > 1
                or self._detection.reason in {"person changed", "multiple people"}):
            return None, "multiple_or_changed", "画面有多人或目标变化，等待确认同一张脸。"
        if getattr(self._detection, "head_source", None) != "face":
            return None, "face_source_missing", "尚未检测到可用于标定的人脸。"
        if not getattr(self._detection, "head_verified", False):
            return None, "face_unverified", "已看到人脸，等待人脸复核通过。"
        if not getattr(self._detection, "head_track_id", None):
            return None, "face_track_missing", "等待建立稳定的人脸跟踪。"
        center = head_target(self._detection)
        if center is None:
            return None, "face_center_missing", "尚未获得有效的人脸中心。"
        if not all(0.10 <= value <= 0.90 for value in center):
            return None, "face_near_edge", "人脸靠近画面边缘，请稍微移入画面。"
        return center, "", ""

    def _gaze_calibration_block_reason_locked(
        self, now: float, *, ignore_active: bool = False,
        target_status: tuple[tuple[float, float] | None, str, str] | None = None,
        client_id: str | None = None,
    ) -> str:
        if self._gaze_client is not None and not ignore_active:
            return "正在标定，可点击取消或立即停止。"
        if self._companion_client is not None:
            return "请先暂停陪伴，再标定注视方向。"
        if not self.robot_allowed or self._robot is None or not self._robot.connected:
            return "请先连接机械臂。"
        if not self._companion_robot_available_locked() or self._agent_hold_pending:
            return "请先结束其他真机动作或校准，等待机械臂保持当前位置。"
        if self._companion_mechanical_limits is None:
            return "正在等待舵机运动范围，请重新连接机械臂。"
        owner = client_id if client_id is not None else self._camera_owner
        if not self._companion_camera_ready_locked(now, owner):
            return "请先连接腕部相机。"
        measured = self._range_current or self._connection_positions
        if measured is not None:
            try:
                limits = self.companion_joint_limits()
                for joint, label in (("shoulder_pan.pos", "底座 ID1"), ("wrist_flex.pos", "腕部 ID4")):
                    if joint not in self._gaze_axes_locked():
                        continue
                    position = float(measured[joint])
                    low, high = limits[joint]
                    if not math.isfinite(position) or not low <= position <= high:
                        return f"{label} 实测位置 {position:.2f} 超出动作范围 [{low:.2f}, {high:.2f}]，请先托住并断开后调整姿态，再连接标定。"
                    if max(high - position, position - low) - 0.1 < 0.5:
                        return f"{label} 缺少向内小步探测空间。"
            except (TypeError, ValueError, KeyError, OverflowError):
                return "关节位置反馈无效，请检查连接后重试。"
        if self._visual_proximity.state == "TOO_CLOSE":
            return "人脸或手部在画面中看起来过近，请稍微远离镜头后标定。"
        target_status = target_status if target_status is not None else self._gaze_target_status_locked(now, owner)
        if target_status[0] is None:
            return target_status[2]
        return ""

    def _gaze_status_locked(self) -> dict[str, Any]:
        now = time.monotonic()
        ready = self._gaze_ready_locked()
        state, reason = self._gaze_state, self._gaze_reason
        if (self._gaze_calibration is not None and self._gaze_client is None
                and self._gaze_phase not in {"calibration_range_mismatch", "calibration_read_failed"}
                and self._gaze_calibration.metadata != self._gaze_metadata_locked()):
            state, reason = "camera_changed", "相机方向、设备或舵机校准已变化，请重新标定注视方向。"
        blocked = self._gaze_calibration_block_reason_locked(now)
        face_center, face_cause, face_reason = self._gaze_face_status_locked(now, self._camera_owner)
        capture_age = None if self._companion_frame_at is None else max(0.0, now - self._companion_frame_at)
        processing_latency = (None if self._companion_frame_at is None or self._companion_processed_at is None
                              else max(0.0, self._companion_processed_at - self._companion_frame_at))
        return {
            "state": state, "reason": reason, "calibrated": ready,
            "calibrating": self._gaze_client is not None, "progress": self._gaze_progress,
            "preparing": self._gaze_preparing, "phase": self._gaze_phase,
            "mode": self._gaze_mode_locked(),
            "stage": getattr(self._gaze_calibrator, "state", self._gaze_phase),
            "countdown_remaining": (max(0, math.ceil(3.0 - (time.monotonic() - self._gaze_requested_at)))
                                    if self._gaze_preparing and self._gaze_requested_at is not None else 0),
            "preparation_detail": self._gaze_preparation_detail,
            "error": self._gaze_error, "can_calibrate": not blocked,
            "calibration_block_reason": blocked,
            "face_ready": face_center is not None, "face_reason": face_reason or "已识别人脸。",
            "face_cause": face_cause, "capture_age_s": capture_age,
            "processing_latency_s": processing_latency,
            "waiting_feedback": self._gaze_phase == "waiting_feedback" and self._gaze_client is not None,
            "feedback_detail": dict(getattr(self._gaze_calibrator, "feedback_detail", {}) or {}),
            "sampling_measured": bool(getattr(self._gaze_calibrator, "sampling_measured", False)),
            "diagnostics": {"target_id": getattr(self._detection, "head_track_id", None),
                            "head_state": getattr(self._detection, "head_state", ""),
                            "fault_code": self._gaze_fault_code,
                            "raw_positions": (self._gaze_raw_observation or {}).get("raw_positions", {}),
                            "raw_limits": (self._gaze_raw_observation or {}).get("raw_limits", {}),
                            "clipped_joints": (self._gaze_raw_observation or {}).get("clipped_joints", []),
                            "motor_checks": copy.deepcopy(self._gaze_feedback_diagnostics),
                            "horizontal_command_lead": _horizontal_gaze_lead(self._gaze_raw_observation or {}),
                            "feedback_hard_limit": GAZE_CALIBRATION_FEEDBACK_LIMIT,
                            "saved": self._gaze_path is not None and self._gaze_path.is_file()},
        }

    def request_gaze_calibration(
        self, *, client_id: str, action: str, expected_epoch: int | None,
        confirmation: str = "", mode: str = "two_axis",
    ) -> dict[str, Any]:
        """Schedule powered probing; only the existing serial loop performs I/O."""
        with self._send_lock, self._lock:
            if not isinstance(mode, str) or mode not in {"two_axis", "horizontal"}:
                raise ControlError("注视标定模式必须是 two_axis 或 horizontal。")
            now = time.monotonic()
            if not self._lease_valid_locked(client_id, now):
                raise ControlError("请先取得网页控制权。")
            if action == "cancel":
                if self._gaze_client is None:
                    self._epoch += 1
                self._cancel_gaze_locked("已取消注视标定，保持当前位置。")
                return {"ok": True, "gaze": self._gaze_status_locked()}
            if action != "start":
                raise ControlError("不支持的注视标定操作。")
            if expected_epoch != self._epoch:
                raise ControlError("控制状态已更新，请刷新后重新点击标定。")
            if confirmation != CONTROL_CONFIRMATION_CODE:
                raise ControlError("请通过注视方向标定按钮启动。")
            if self._gaze_client is not None:
                raise ControlError("标定流程已经启动，请继续或取消。")
            if not self.robot_allowed:
                raise ControlError("预览模式无法进行实机标定。")
            if (self._companion_client is not None or self._armed or self._agent_plan is not None
                    or self._teach.active or self._base_calibration is not None or self._range_state != "IDLE"):
                raise ControlError("请先暂停当前机械臂动作，再开始标定。")
            self._gaze_client, self._gaze_epoch = client_id, self._epoch
            self._gaze_mode = mode
            self._gaze_preparing = True
            self._gaze_requested_at = now
            self._gaze_stop_sequence = self._stop_sequence
            self._gaze_prepare_sample = None
            self._gaze_preparation_detail = ""
            self._gaze_preparation_log_key = None
            self._gaze_has_written = False
            self._gaze_written_axes.clear()
            self._gaze_pause_started_at = None
            self._gaze_pause_frame_after = None
            self._gaze_active_track_id = None
            self._gaze_invalidation_saved = False
            self._gaze_feedback_wait_key = None
            self._gaze_feedback_diagnostics_read.clear()
            self._gaze_feedback_diagnostics.clear()
            self._gaze_measured_sampling_stages.clear()
            self._gaze_sampling_summary_count = 0
            self._gaze_raw_observation = None
            self._gaze_calibrator = None
            self._gaze_tick_at = None
            self._gaze_state = "preparing"
            self._gaze_progress, self._gaze_error = 0.0, None
            self._gaze_fault_code = None
            LOGGER.info("gaze calibration requested | epoch=%s mode=%s", self._epoch, mode)
            self._set_gaze_preparation_phase_locked("countdown", "3 秒后开始找脸，请看向镜头。")
            return {"ok": True, "gaze": self._gaze_status_locked()}

    def _set_gaze_preparation_phase_locked(
        self, phase: str, reason: str, *, cause: str = "", detail: str = "",
    ) -> None:
        self._gaze_phase, self._gaze_reason = phase, reason
        self._gaze_preparation_detail = detail or reason
        key = (phase, cause or phase)
        if key == self._gaze_preparation_log_key:
            return
        self._gaze_preparation_log_key = key
        elapsed = (max(0.0, time.monotonic() - self._gaze_requested_at)
                   if self._gaze_requested_at is not None else 0.0)
        LOGGER.info("gaze preparation phase | phase=%s cause=%s elapsed=%.2f reason=%s detail=%s",
                    phase, key[1], elapsed, reason, self._gaze_preparation_detail)

    def _expire_gaze_preparation_locked(self, now: float) -> bool:
        if (not self._gaze_preparing or self._gaze_requested_at is None
                or now - self._gaze_requested_at <= 63.0):
            return False
        phase, last_reason = self._gaze_phase, self._gaze_reason
        last_detail = self._gaze_preparation_detail or last_reason
        LOGGER.warning("gaze preparation timed out | phase=%s elapsed=%.2f last_reason=%s detail=%s",
                       phase, now - self._gaze_requested_at, last_reason, last_detail)
        self._cancel_gaze_locked(f"准备等待超时，未开始标定。最后等待：{last_reason}")
        self._gaze_phase, self._gaze_fault_code = "preparation_timeout", "preparation_timeout"
        self._gaze_preparation_detail = last_detail
        return True

    def _cancel_gaze_locked(self, reason: str) -> None:
        if self._gaze_client is None:
            return
        elapsed = (max(0.0, time.monotonic() - self._gaze_requested_at)
                   if self._gaze_requested_at is not None else 0.0)
        LOGGER.info("gaze calibration stopped | phase=%s elapsed=%.2f reason=%s last_reason=%s detail=%s",
                    self._gaze_phase, elapsed, reason, self._gaze_reason, self._gaze_preparation_detail)
        had_motion = self._gaze_has_written
        hold_joints = self._gaze_axes_locked() if self._gaze_mode_locked() == "horizontal" else None
        self._gaze_client = None
        self._epoch += 1
        self._gaze_calibrator = None
        self._gaze_tick_at = None
        self._gaze_epoch = None
        self._gaze_preparing = False
        self._gaze_requested_at = None
        self._gaze_prepare_sample = None
        self._gaze_phase = "cancelled"
        self._gaze_has_written = False
        self._gaze_written_axes.clear()
        self._gaze_pause_started_at = None
        self._gaze_pause_frame_after = None
        self._gaze_active_track_id = None
        self._gaze_feedback_wait_key = None
        self._gaze_feedback_diagnostics_read.clear()
        self._gaze_state, self._gaze_reason = "fault", reason
        self._motion_stop.set()
        if had_motion:
            self._agent_hold_pending = True
            self._agent_raw_hold_pending = True
            self._agent_pending_hold_joints = hold_joints
        if self._gaze_controller is not None:
            self._gaze_controller.reset_feedback()

    def _save_gaze_calibration(self, calibration: GazeCalibration | None) -> None:
        if self._gaze_path is None:
            return
        payload = calibration.to_dict() if calibration is not None else {"version": 1, "invalidated": True}
        atomic_write_gaze(self._gaze_path, payload)

    def _observe_gaze_positions(
        self, robot: SO101RobotAdapter, *, proof_axes: tuple[str, ...] = (), diagnostics: bool = False,
    ) -> dict[str, Any]:
        """Read raw and normalized positions together, on the serial owner only."""
        probe_reader = getattr(robot, "read_gaze_probe_observation", None) if proof_axes else None
        observation = (probe_reader(joints=proof_axes, diagnostics=diagnostics) if callable(probe_reader)
                       else robot.read_calibration_observation())
        if not isinstance(observation, dict) or set(observation["positions"]) != set(ALL_JOINTS):
            raise ValueError("Incomplete calibrated position observation.")
        if not all(math.isfinite(float(value)) for value in observation["positions"].values()):
            raise ValueError("Non-finite calibrated position observation.")
        with self._lock:
            self._gaze_raw_observation = observation
        return observation

    def _reject_gaze_observation_locked(self, observation: dict[str, Any], joints: tuple[str, ...]) -> bool:
        clipped = set(observation["clipped_joints"]) & set(joints)
        if not clipped:
            return False
        self._gaze_raw_observation = observation
        labels = {"shoulder_pan.pos": "底座", "wrist_flex.pos": "腕部"}
        names = "、".join(labels.get(joint, joint) for joint in ALL_JOINTS if joint in clipped)
        reason = f"{names}当前姿态超出舵机校准记录，需要先检查舵机校准。"
        LOGGER.warning("gaze calibration raw position rejected | phase=%s joints=%s raw=%s ranges=%s",
                       self._gaze_phase, tuple(joint for joint in ALL_JOINTS if joint in clipped),
                       {joint: (observation.get("raw_positions") or {}).get(joint)
                        for joint in ALL_JOINTS if joint in clipped},
                       {joint: (observation.get("raw_limits") or {}).get(joint)
                        for joint in ALL_JOINTS if joint in clipped})
        self._cancel_gaze_locked(reason)
        if self._companion_client is not None:
            self._disable_companion_locked(reason)
        self._gaze_state, self._gaze_phase = "fault", "calibration_range_mismatch"
        self._gaze_reason = self._gaze_preparation_detail = reason
        self._gaze_fault_code = "raw_outside_calibration"
        return True

    def _reject_gaze_pending_feedback_locked(
        self, measured: dict[str, float], joint: str, stage: str,
    ) -> bool:
        if joint not in self._gaze_written_axes:
            return False
        label = {"shoulder_pan.pos": "底座", "wrist_flex.pos": "腕部"}.get(joint, "关节")
        sent_goal = self._last_action.get(joint)
        if (not isinstance(sent_goal, (int, float)) or not math.isfinite(sent_goal)
                or joint not in measured):
            self._cancel_gaze_locked(f"无法确认{label}上次已发送的目标，已保持。（阶段：{stage}）")
            return True
        current = float(measured[joint])
        diff = abs(sent_goal - current)
        if diff <= GAZE_CALIBRATION_FEEDBACK_LIMIT:
            return False
        LOGGER.warning(
            "gaze calibration pending feedback rejected | stage=%s joint=%s current=%.6f "
            "sent_goal=%.6f diff=%.6f limit=%.6f",
            stage, joint, current, sent_goal, diff, GAZE_CALIBRATION_FEEDBACK_LIMIT,
        )
        self._cancel_gaze_locked(
            f"{label}：上次已发送目标 {sent_goal:.3f}，实测 {current:.3f}，"
            f"偏差 {diff:.3f} 超出 {GAZE_CALIBRATION_FEEDBACK_LIMIT:g}，已保持。（阶段：{stage}）",
        )
        return True

    def _fail_gaze_read_locked(self, detail: str = "") -> None:
        stage = getattr(self._gaze_calibrator, "state", self._gaze_phase)
        reason = (f"读取舵机反馈失败，已停止探测：{detail}" if detail else
                  "无法读取原始舵机位置，已停止探测。")
        reason = f"{reason}（阶段：{stage}）"
        self._cancel_gaze_locked(reason)
        if self._companion_client is not None:
            self._disable_companion_locked(reason)
        self._gaze_state, self._gaze_phase = "fault", "calibration_read_failed"
        self._gaze_reason = reason
        self._gaze_fault_code = "raw_read_failed"
        self._gaze_raw_observation = None

    def _poll_gaze_preparation(self, now: float) -> None:
        """After an explicit click, wait for setup without issuing servo goals."""
        with self._lock:
            client_id = self._gaze_client
            epoch = self._gaze_epoch
            if client_id is None or not self._gaze_preparing:
                return
            if (not self._lease_valid_locked(client_id, now) or epoch != self._epoch
                    or self._gaze_stop_sequence != self._stop_sequence):
                self._cancel_gaze_locked("标定准备已取消。")
                return
            elapsed = now - self._gaze_requested_at
            if self._expire_gaze_preparation_locked(now):
                return
            if elapsed < 3.0:
                self._set_gaze_preparation_phase_locked(
                    "countdown", f"{math.ceil(3.0 - elapsed)} 秒后开始找脸，请看向镜头。",
                )
                return
            if self._robot is None or not self._robot.connected:
                self._set_gaze_preparation_phase_locked("waiting_robot", "先在上方连接机械臂。")
                self._gaze_prepare_sample = None
                return
            if not self._companion_robot_available_locked() or self._agent_hold_pending:
                self._set_gaze_preparation_phase_locked("waiting_motion", "等待当前机械臂操作结束。")
                self._gaze_prepare_sample = None
                return
            if self._gaze_tick_at is not None and now - self._gaze_tick_at < 0.15:
                return
            self._gaze_tick_at = now
            robot = self._robot
        try:
            # This is encoder observation, never a clamped pose or a motor goal.
            observation = self._observe_gaze_positions(robot)
            measured = dict(observation["positions"])
            with self._lock:
                check_now = time.monotonic()
                if (self._gaze_client != client_id or not self._gaze_preparing or self._epoch != epoch
                        or self._gaze_stop_sequence != self._stop_sequence
                        or not self._lease_valid_locked(client_id, check_now) or self._robot is not robot):
                    self._cancel_gaze_locked("标定准备已取消。")
                    return
                if self._expire_gaze_preparation_locked(check_now):
                    return
                self._range_current = dict(measured)
                if self._reject_gaze_observation_locked(observation, self._gaze_axes_locked()):
                    return
                target_status = self._gaze_target_status_locked(check_now, client_id)
                center, target_cause, target_detail = target_status
                frame_at, track_id = self._companion_frame_at, self._detection.head_track_id
                blocked = self._gaze_calibration_block_reason_locked(
                    check_now, ignore_active=True, target_status=target_status, client_id=client_id,
                )
                if blocked or center is None:
                    self._gaze_prepare_sample = None
                    if not self._companion_camera_ready_locked(check_now, client_id):
                        phase, reason = "waiting_camera", "先连接腕部相机。"
                        cause = "camera_not_ready"
                    elif "ID1" in blocked:
                        phase, reason = "waiting_pose", "底座超出可转范围，需要先调整起始姿态。"
                        cause = "yaw_probe_unavailable"
                    elif "ID4" in blocked:
                        phase, reason = "waiting_pose", "腕部缺少探测空间，需要先调整起始姿态。"
                        cause = "pitch_probe_unavailable"
                    elif self._visual_proximity.state == "TOO_CLOSE" or target_cause == "proximity_unknown":
                        phase, reason = "waiting_distance", blocked
                        cause = f"proximity_{self._visual_proximity.state.casefold()}"
                    else:
                        phase, reason = "waiting_face", "等你看向镜头，看到脸后会自动采集。"
                        cause, blocked = target_cause or "face_not_ready", target_detail or blocked
                    self._set_gaze_preparation_phase_locked(phase, reason, cause=cause, detail=blocked)
                    return
                sample = self._gaze_prepare_sample
                if sample is None:
                    reset_cause = "first_sample"
                elif sample["track_id"] != track_id:
                    reset_cause = "target_changed"
                elif max(abs(center[i] - sample["center"][i]) for i in range(2)) > 0.025:
                    reset_cause = "head_moved"
                elif any(abs(measured[joint] - sample["positions"][joint]) > 0.4
                         for joint in ALL_JOINTS if joint != "gripper.pos"):
                    reset_cause = "joint_moved"
                else:
                    reset_cause = ""
                if reset_cause:
                    sample = {"track_id": track_id, "center": center, "positions": dict(measured),
                              "first_frame": frame_at, "last_frame": frame_at, "frames": 1}
                    self._gaze_prepare_sample = sample
                elif frame_at > sample["last_frame"]:
                    sample["last_frame"] = frame_at
                    sample["frames"] += 1
                details = {
                    "target_changed": "目标人脸发生变化，重新等待同一张脸稳定。",
                    "head_moved": "头部有移动，重新采集稳定画面。",
                    "joint_moved": "关节位置有变化，重新采集稳定画面。",
                }
                self._set_gaze_preparation_phase_locked(
                    "stabilizing", "看到你了，正在准备采集。", cause=reset_cause or "collecting_stable_frames",
                    detail=details.get(reset_cause, "正在等待同一张脸稳定至少 0.5 秒。"),
                )
                if sample["frames"] < 3 or frame_at - sample["first_frame"] < 0.5:
                    return
                if self._gaze_stop_sequence != self._stop_sequence:
                    self._cancel_gaze_locked("标定准备已取消。")
                    return
                if self._expire_gaze_preparation_locked(time.monotonic()):
                    return
                self._gaze_preparing = False
                self._gaze_active_track_id = track_id
                self._gaze_tick_at = None
                self._gaze_state = "calibrating"
                self._set_gaze_preparation_phase_locked("baseline", "开始采集，保持自然姿态即可。")
                self._motion_stop.clear()
        except Exception as exc:
            with self._lock:
                self._fail_gaze_read_locked()
            LOGGER.warning("gaze preparation position read failed | %s", exc)

    def _gaze_probe_context_problem_locked(self, client_id: str) -> tuple[str, str]:
        """Check live hard guards independently of the age of the last face."""
        if (self._camera_owner != client_id or not self._wrist_camera_selected_locked()
                or self._preview_state != "RUNNING" or self._companion_frame_at is None):
            return "camera_not_ready", "腕部相机或画面状态发生变化。"
        if self._visual_proximity.state == "TOO_CLOSE":
            return "proximity_too_close", "人脸或手部距离镜头过近，已停止标定。"
        if (self._detection.people_count > 1
                or self._detection.reason in {"person changed", "multiple people"}
                or getattr(self._detection, "head_state", "") == "ambiguous"):
            return "multiple_or_changed", "目标人脸发生变化。"
        if getattr(self._detection, "head_state", "") == "unavailable":
            return "face_verifier_unavailable", "人脸复核服务不可用。"
        # Only these three missing-face states may wait with UNKNOWN scale;
        # an otherwise valid face plus unknown distance remains a hard stop.
        if getattr(self._detection, "head_source", None) != "face":
            return "face_source_missing", "尚未检测到可用于标定的人脸。"
        if not getattr(self._detection, "head_verified", False):
            return "face_unverified", "人脸复核未通过。"
        track_id = getattr(self._detection, "head_track_id", None)
        if not track_id:
            return "face_track_missing", "等待原目标人脸跟踪恢复。"
        # A provisional track is not a confirmed replacement. Pause without a
        # probe until it is verified; a genuinely different verified face still
        # aborts this calibration instead of inheriting its earlier samples.
        if self._gaze_active_track_id is not None and track_id != self._gaze_active_track_id:
            LOGGER.info("gaze calibration target changed | expected=%s actual=%s head_state=%s",
                        self._gaze_active_track_id, track_id, self._detection.head_state)
            return "target_changed", "目标人脸跟踪已变化。"
        if self._visual_proximity.state not in {"SAFE", "SLOW"}:
            return "proximity_unknown", "镜头距离状态无法确认，已停止标定。"
        center = head_target(self._detection)
        if center is None or not all(0.10 <= value <= 0.90 for value in center):
            return "face_center_missing", "目标人脸中心无效或靠近画面边缘。"
        return "", ""

    def _wait_for_gaze_frame_locked(self, now: float, client_id: str, *, force_pause: bool = False) -> bool:
        """Pause stale-frame probing without changing the motion session or epoch."""
        capture_at = self._companion_frame_at
        cause, detail = self._gaze_probe_context_problem_locked(client_id)
        face_wait = cause in {"face_source_missing", "face_unverified", "face_track_missing"}
        stale = capture_at is not None and now - capture_at > 0.25
        if self._gaze_pause_started_at is None and not force_pause and not stale and not face_wait:
            return False
        if cause and not face_wait:
            self._cancel_gaze_locked(f"注视标定已停止：{detail}")
            self._gaze_fault_code = cause
            return True
        if self._gaze_pause_started_at is None:
            self._gaze_pause_started_at = now
            self._gaze_feedback_wait_key = None
            # Even a newer frame already available at a rejected write cannot
            # legitimize the expired calculation. Require a later capture.
            self._gaze_pause_frame_after = max(now, capture_at)
            if self._gaze_has_written:
                self._agent_hold_pending = True
                self._agent_raw_hold_pending = True
                self._agent_pending_hold_joints = (self._gaze_axes_locked()
                                                   if self._gaze_mode_locked() == "horizontal" else None)
            LOGGER.info("gaze calibration frame wait started | stage=%s target=%s capture_age=%.3f",
                        self._gaze_phase, self._gaze_active_track_id, now - capture_at)
        calibrator = self._gaze_calibrator
        if calibrator is not None:
            paused = calibrator.pause(now)
            if paused.state == "aborted":
                LOGGER.warning("gaze calibration aborted while waiting | %s", paused.reason)
                self._cancel_gaze_locked("标定总时限已到或时钟异常，已停止本次标定。")
                self._gaze_fault_code = "calibration_timeout"
                return True
        if now - self._gaze_pause_started_at > 1.0:
            self._cancel_gaze_locked("等待同一张脸的新画面超过 1 秒，已结束本次标定，请重试。")
            self._gaze_fault_code = "frame_wait_timeout"
            return True
        if (not force_pause and not stale and not face_wait and -0.02 <= now - capture_at <= 0.25
                and capture_at > self._gaze_pause_frame_after and not self._agent_hold_pending):
            LOGGER.info("gaze calibration frame wait resumed | target=%s elapsed=%.3f",
                        self._gaze_active_track_id, now - self._gaze_pause_started_at)
            self._gaze_pause_started_at = self._gaze_pause_frame_after = None
            self._gaze_phase = calibrator.state if calibrator is not None else "baseline"
            self._gaze_reason = "新画面已恢复，继续注视标定。"
            return False
        self._gaze_state, self._gaze_phase = "calibrating", "waiting_frame"
        self._gaze_reason = ("人脸暂时丢失或正在复核，已暂停探测，等待原目标恢复（最多 1 秒）。" if face_wait else
                             "画面暂时过期，已暂停探测，等待同一张脸的新画面（最多 1 秒）。")
        self._gaze_fault_code = None
        return True

    def _poll_gaze_calibration(self, now: float) -> None:
        with self._send_lock:
            with self._lock:
                preparing = self._gaze_preparing and self._gaze_client is not None
            if preparing:
                self._poll_gaze_preparation(now)
                return
            with self._lock:
                client_id = self._gaze_client
                if client_id is None:
                    return
                now = time.monotonic()
                if self._motion_stop.is_set() or self._gaze_stop_sequence != self._stop_sequence:
                    self._cancel_gaze_locked("注视标定收到停止请求，保持当前位置。")
                    return
                if (not self._lease_valid_locked(client_id, now) or self._gaze_epoch != self._epoch
                        or not self._companion_robot_available_locked()):
                    self._cancel_gaze_locked("注视标定已暂停：画面、目标或控制状态发生变化，请确认后重试。")
                    return
                target_cause, target_detail = self._gaze_probe_context_problem_locked(client_id)
                if target_cause and target_cause not in {"face_source_missing", "face_unverified", "face_track_missing"}:
                    self._cancel_gaze_locked(f"注视标定已停止：{target_detail}")
                    self._gaze_fault_code = target_cause
                    return
                if self._gaze_tick_at is not None and now - self._gaze_tick_at < COMPANION_CONTROL_PERIOD_S:
                    return
                if self._agent_hold_pending:
                    return
                self._gaze_tick_at = now
                robot, epoch = self._robot, self._epoch
                calibrator = self._gaze_calibrator
                gaze_axes = self._gaze_axes_locked()
                stage = calibrator.state if calibrator is not None else "baseline"
                axis = ({"probe_yaw": "shoulder_pan.pos", "return_yaw": "shoulder_pan.pos",
                         "probe_pitch": "wrist_flex.pos", "return_pitch": "wrist_flex.pos"}.get(stage))
                # Before this round has actually sent a goal for the current axis,
                # its hardware Goal may still be an unrelated startup/default value.
                # Baselines and the first probe step need only the guarded Present read.
                proof_axes = (axis,) if axis in self._gaze_written_axes else ()
                diagnostic_key = (stage, axis)
                diagnostics = bool(
                    proof_axes and self._gaze_phase == "waiting_feedback"
                    and diagnostic_key not in self._gaze_feedback_diagnostics_read
                    and callable(getattr(robot, "read_gaze_probe_observation", None))
                )
            try:
                try:
                    observation = self._observe_gaze_positions(robot, proof_axes=proof_axes, diagnostics=diagnostics)
                except Exception as exc:
                    with self._lock:
                        self._fail_gaze_read_locked(str(exc))
                    LOGGER.exception("gaze calibration raw read failed")
                    return
                measured = dict(observation["positions"])
                with self._lock:
                    # A raw read can outlive its original image. Snapshot the newest
                    # captured frame, identity and time together after that I/O.
                    now = time.monotonic()
                    if (self._motion_stop.is_set() or self._gaze_client != client_id
                            or self._gaze_stop_sequence != self._stop_sequence or self._epoch != epoch
                            or not self._lease_valid_locked(client_id, now) or self._robot is not robot
                            or not self._companion_robot_available_locked()):
                        self._cancel_gaze_locked("注视标定已暂停：读取位置期间控制状态变化。")
                        return
                    if self._reject_gaze_observation_locked(observation, gaze_axes):
                        return
                    if diagnostics:
                        # Extra read-only telemetry is not evidence for a motor or
                        # image sample: the batch may outlive the freshness window.
                        # Leave the pure clock/deadline intact and continue normally
                        # next tick, without calculating or sending a new goal here.
                        cause, detail = self._gaze_probe_context_problem_locked(client_id)
                        if cause and cause not in {"face_source_missing", "face_unverified", "face_track_missing"}:
                            self._cancel_gaze_locked(f"注视标定已停止：{detail}（阶段：{stage}）")
                            self._gaze_fault_code = cause
                            return
                        if self._reject_gaze_pending_feedback_locked(measured, axis, stage):
                            return
                        self._gaze_feedback_diagnostics_read.add(diagnostic_key)
                        baseline = next((item.get("positions", {})
                                         for item in getattr(calibrator, "sampling_summaries", ())
                                         if item.get("stage") == "baseline"), {})
                        baseline_position = baseline.get(axis)
                        check = {
                            "stage": stage, "read_at": now,
                            "baseline_position": baseline_position, "measured_position": measured.get(axis),
                            "measured_travel": (measured[axis] - baseline_position
                                                if axis in measured and baseline_position is not None else None),
                            "feedback": dict(getattr(calibrator, "feedback_detail", {}) or {}),
                            "hardware": copy.deepcopy((observation.get("motor_feedback") or {}).get(axis, {})),
                            "registers": copy.deepcopy((observation.get("motor_diagnostics") or {}).get(axis, {})),
                        }
                        # Keep this diagnostic snapshot after cancellation. Status
                        # polling remains passive and never reads the live bus.
                        self._gaze_feedback_diagnostics[axis] = check
                        LOGGER.info("gaze calibration waiting feedback diagnostics | stage=%s joint=%s "
                                    "feedback=%s hardware=%s diagnostics=%s measured_travel=%s",
                                    stage, axis, check["feedback"], check["hardware"], check["registers"],
                                    check["measured_travel"])
                        return
                    if self._wait_for_gaze_frame_locked(now, client_id):
                        return
                    center, target_cause, target_detail = self._gaze_target_status_locked(now, client_id)
                    if center is None:
                        self._cancel_gaze_locked(f"注视标定已暂停：{target_detail}")
                        self._gaze_fault_code = target_cause
                        return
                    frame_at, target_id = self._companion_frame_at, self._detection.head_track_id
                if calibrator is None:
                    if not self._gaze_invalidation_saved:
                        self._save_gaze_calibration(None)
                        with self._lock:
                            if self._gaze_client == client_id and self._epoch == epoch:
                                self._gaze_invalidation_saved = True
                    limits = self.companion_joint_limits()
                    calibrator = GazeCalibrator(
                        {joint: limits[joint] for joint in gaze_axes},
                        metadata=self._gaze_metadata_locked(),
                        max_step=min(0.1, self.config.safety.max_step_per_cycle),
                        mode="horizontal" if self._gaze_mode == "horizontal" else "full",
                    )
                with self._lock:
                    # Persisting invalidation may also block. Never pass an old
                    # clock to the pure calibrator to conceal capture latency.
                    now = time.monotonic()
                    if (self._motion_stop.is_set() or self._gaze_client != client_id
                            or self._gaze_stop_sequence != self._stop_sequence or self._epoch != epoch
                            or not self._lease_valid_locked(client_id, now) or self._robot is not robot
                            or not self._companion_robot_available_locked()):
                        self._cancel_gaze_locked("注视标定已暂停：采集前控制状态变化。")
                        return
                    if self._wait_for_gaze_frame_locked(now, client_id):
                        return
                    center, target_cause, target_detail = self._gaze_target_status_locked(now, client_id)
                    if center is None:
                        self._cancel_gaze_locked(f"注视标定已暂停：{target_detail}")
                        self._gaze_fault_code = target_cause
                        return
                    frame_at, target_id = self._companion_frame_at, self._detection.head_track_id
                    sampling_stage = calibrator.state
                    if self._gaze_calibrator is None:
                        step = calibrator.begin(measured, center, frame_at, now, target_id)
                    else:
                        step = calibrator.update(
                            measured, center, frame_at, now, target_id,
                            motor_feedback=observation.get("motor_feedback"),
                        )
                with self._lock:
                    if self._gaze_client != client_id or self._epoch != epoch:
                        return
                    self._gaze_calibrator = calibrator
                    summaries = getattr(calibrator, "sampling_summaries", ())
                    for summary in summaries[self._gaze_sampling_summary_count:]:
                        log_summary = LOGGER.info if summary.get("accepted") else LOGGER.warning
                        log_summary("gaze calibration sampling summary | stage=%s summary=%s",
                                    summary.get("stage"), summary)
                    self._gaze_sampling_summary_count = len(summaries)
                    self._gaze_reason = {
                        "baseline": "正在采集静止人脸，请保持头部不动。",
                        "probe_yaw": "正在小幅转动底座，测量左右方向，请保持头部不动。",
                        "return_yaw": "底座正在回到探测起点，请保持头部不动。",
                        "baseline_pitch": "正在确认腕部探测前的人脸位置。",
                        "probe_pitch": "正在小幅转动腕部，测量上下方向，请保持头部不动。",
                        "return_pitch": "腕部正在回到探测起点，请保持头部不动。",
                    }.get(step.state, self._gaze_reason)
                    self._gaze_phase = step.state
                    self._gaze_progress = step.progress
                    feedback = dict(getattr(calibrator, "feedback_detail", {}) or {})
                    waiting_feedback = bool(getattr(calibrator, "waiting_feedback", False))
                    sampling_measured = bool(getattr(calibrator, "sampling_measured", False))
                    if waiting_feedback and step.state != "aborted":
                        joint = str(feedback.get("joint", ""))
                        label = {"shoulder_pan.pos": "底座", "wrist_flex.pos": "腕部"}.get(joint, "关节")
                        # Protect the real outstanding goal even when pacing
                        # returns no new target. Never substitute virtual intent.
                        if self._reject_gaze_pending_feedback_locked(measured, joint, step.state):
                            return
                        key = (step.state, joint)
                        if key != self._gaze_feedback_wait_key:
                            records = observation.get("motor_feedback")
                            hardware = records.get(joint) if isinstance(records, dict) else None
                            LOGGER.info("gaze calibration waiting for feedback | stage=%s detail=%s hardware=%s",
                                        step.state, feedback, hardware)
                        self._gaze_feedback_wait_key = key
                        self._gaze_phase = "waiting_feedback"
                        self._gaze_reason = f"等待{label}反馈跟上上次目标，保持原目标，不追加探测。"
                    elif self._gaze_feedback_wait_key is not None:
                        if step.state != "aborted" and not sampling_measured:
                            LOGGER.info("gaze calibration feedback caught up | stage=%s joint=%s",
                                        step.state, self._gaze_feedback_wait_key[1])
                        self._gaze_feedback_wait_key = None
                    if sampling_measured and step.state != "aborted":
                        sampling_detail = dict(getattr(calibrator, "measured_feedback_detail", {}) or {})
                        joint = sampling_detail.get("joint")
                        if sampling_stage not in self._gaze_measured_sampling_stages:
                            LOGGER.info("gaze calibration measured platform sampling | stage=%s measured=%s hardware=%s",
                                        sampling_stage, measured.get(joint),
                                        (observation.get("motor_feedback") or {}).get(joint, {}))
                            self._gaze_measured_sampling_stages.add(sampling_stage)
                        self._gaze_phase = "sampling_measured"
                        self._gaze_reason = "正在确认实测位置稳定并采集标定数据。"
                    if step.state == "aborted":
                        LOGGER.warning("gaze calibration aborted | %s", step.reason)
                        if ("Gaze return consistency check failed" in step.reason
                                or "while returning from the gaze probe" in step.reason):
                            message = "回程画面与实测模型不一致，已停止本次标定并保持当前位置。"
                        elif "Hardware goal does not match" in step.reason:
                            message = "舵机硬件目标未确认：读回目标与本次探测目标不一致，已保持。"
                        elif "Motor torque is disabled" in step.reason:
                            message = "读取到舵机扭矩未启用，已停止标定。"
                        elif "Hardware feedback proof is stale or invalid" in step.reason:
                            message = "舵机硬件反馈已过期或时间、分辨率无效，已停止标定。"
                        elif "Invalid hardware feedback proof" in step.reason:
                            message = "舵机硬件反馈格式无效，已停止标定。"
                        elif "Hardware feedback proof does not match" in step.reason:
                            message = "舵机硬件反馈不一致：寄存器读数与本次实测位置不匹配，已保持。"
                        elif "Motor feedback exceeded" in step.reason:
                            message = f"舵机目标与实测位置的偏差超出 {GAZE_CALIBRATION_FEEDBACK_LIMIT:g}，已保持。"
                        elif "sufficient measured joint travel" in step.reason:
                            message = "机械臂实际移动量不足，未达到有效探测所需行程，已保持。"
                        elif "response" in step.reason or "observable" in step.reason:
                            message = ("底座的水平图像响应不足，请确认镜头位置和目标稳定后重新设置。"
                                       if self._gaze_mode == "horizontal" else
                                       "两轴的图像响应不足或无法区分，请调整机械臂姿态和镜头方向后重新标定。")
                        elif "limit" in step.reason or "travel" in step.reason or "bounds" in step.reason:
                            message = "关节靠近允许范围边缘，请恢复到舒适中间姿态后重新标定。"
                        elif "timed out" in step.reason:
                            if "Motor feedback did not catch up" in step.reason:
                                label = {"shoulder_pan.pos": "底座", "wrist_flex.pos": "腕部"}.get(
                                    feedback.get("joint"), "关节",
                                )
                                message = f"等待{label}反馈跟上目标超时，20 秒标定期限已到，已保持。"
                                if all(isinstance(feedback.get(key), (int, float))
                                       and math.isfinite(feedback[key]) for key in ("command", "measured")):
                                    message = (f"等待{label}反馈超时：上次目标 {feedback['command']:.3f}，"
                                               f"实测 {feedback['measured']:.3f}，20 秒标定期限已到，已保持。")
                            else:
                                message = "20 秒内未完成探测或稳定采集，已保持当前位置。"
                        else:
                            message = "标定期间头部或关节反馈不稳定，已保持当前位置。请保持同一张脸和其他关节静止后重试。"
                        self._cancel_gaze_locked(f"{message}（阶段：{sampling_stage}）")
                        return
                    if waiting_feedback:
                        return
                    if sampling_measured and step.calibration is None:
                        return
                if step.calibration is not None:
                    with self._lock:
                        if (self._motion_stop.is_set() or self._gaze_client != client_id
                                or self._gaze_stop_sequence != self._stop_sequence
                                or self._epoch != epoch or not self._lease_valid_locked(client_id, time.monotonic())
                                or self._detection.head_track_id != target_id
                                or self._gaze_target_locked(time.monotonic(), client_id) is None):
                            self._cancel_gaze_locked("注视标定完成前收到停止或目标变化，结果未保存。")
                            return
                    self._save_gaze_calibration(step.calibration)
                    with self._lock:
                        if (self._motion_stop.is_set() or self._gaze_client != client_id or self._epoch != epoch
                                or self._gaze_stop_sequence != self._stop_sequence
                                or not self._lease_valid_locked(client_id, time.monotonic())
                                or self._detection.head_track_id != target_id
                                or self._gaze_target_locked(time.monotonic(), client_id) is None):
                            self._save_gaze_calibration(None)
                            self._cancel_gaze_locked("注视标定保存时收到停止或目标变化，请重新标定。")
                            return
                        self._gaze_calibration = step.calibration
                        self._gaze_controller = ImageGazeController(step.calibration)
                        self._gaze_client = None
                        self._gaze_calibrator = None
                        self._gaze_epoch = None
                        self._gaze_phase = "complete"
                        self._gaze_has_written = False
                        self._gaze_written_axes.clear()
                        self._gaze_pause_started_at = self._gaze_pause_frame_after = None
                        self._gaze_active_track_id = None
                        self._gaze_state = "ready"
                        self._gaze_reason = ("水平人脸跟随标定完成，可以开启陪伴。" if self._gaze_mode == "horizontal"
                                             else "注视方向标定完成，可以开启陪伴。")
                        self._gaze_progress = 1.0
                        self._motion_stop.set()
                        self._agent_hold_pending = True
                        self._agent_raw_hold_pending = True
                        self._agent_pending_hold_joints = gaze_axes if self._gaze_mode == "horizontal" else None
                    LOGGER.info("gaze calibration completed | jacobian=%s", step.calibration.jacobian)
                    return
                if not step.targets:
                    return
                targets = dict(step.targets)
                write_approved = False
                def before_write(observed: dict[str, float]) -> bool:
                    nonlocal write_approved
                    with self._lock:
                        check_now = time.monotonic()
                        if (self._motion_stop.is_set() or self._gaze_client != client_id
                                or self._gaze_stop_sequence != self._stop_sequence
                                or self._epoch != epoch or not self._lease_valid_locked(client_id, check_now)
                                or not self._companion_robot_available_locked()):
                            self._cancel_gaze_locked("注视标定已暂停：目标或控制状态变化。")
                            return False
                        if frame_at is None or not -0.02 <= check_now - frame_at <= 0.25:
                            self._wait_for_gaze_frame_locked(check_now, client_id, force_pause=True)
                            return False
                        if self._wait_for_gaze_frame_locked(check_now, client_id):
                            return False
                        fresh, cause, detail = self._gaze_target_status_locked(check_now, client_id)
                        if fresh is None or self._detection.head_track_id != target_id:
                            self._cancel_gaze_locked(f"注视标定已暂停：{detail or '目标人脸发生变化。'}")
                            self._gaze_fault_code = cause or "target_changed"
                            return False
                        limits = self.companion_joint_limits()
                        for joint, target in targets.items():
                            current = float(observed[joint])
                            low, high = limits[joint]
                            if (not math.isfinite(current) or not low <= current <= high
                                    or not low <= target <= high
                                    or abs(target - current) > GAZE_CALIBRATION_FEEDBACK_LIMIT):
                                LOGGER.warning(
                                    "gaze calibration feedback rejected | stage=%s joint=%s current=%.6f "
                                    "target=%.6f low=%.6f high=%.6f diff=%.6f limit=%.6f",
                                    self._gaze_phase, joint, current, target, low, high, abs(target - current),
                                    GAZE_CALIBRATION_FEEDBACK_LIMIT,
                                )
                                label = {"shoulder_pan.pos": "底座", "wrist_flex.pos": "腕部"}.get(joint, joint)
                                if not math.isfinite(current):
                                    reason = f"{label}位置反馈无效，已保持。"
                                elif not low <= current <= high or not low <= target <= high:
                                    reason = (f"{label}：目标 {target:.3f}，实测 {current:.3f}，"
                                              f"超出范围 [{low:.3f}, {high:.3f}]，已保持。")
                                else:
                                    reason = (f"{label}：目标 {target:.3f}，实测 {current:.3f}，"
                                              f"偏差 {abs(target - current):.3f} 超出 "
                                              f"{GAZE_CALIBRATION_FEEDBACK_LIMIT:g}，已保持。")
                                self._cancel_gaze_locked(reason)
                                return False
                            # The second encoder read can consume the first
                            # sample's one-tick inverse-normalization reserve.
                            if (joint == "shoulder_pan.pos" and self._gaze_mode_locked() == "horizontal"
                                    and abs(target - current) > _horizontal_gaze_lead(observation) + 1e-9):
                                lead = _horizontal_gaze_lead(observation)
                                LOGGER.warning(
                                    "gaze calibration second-read quantum margin rejected | stage=%s joint=%s "
                                    "current=%.6f target=%.6f diff=%.6f command_limit=%.6f hard_limit=%.6f",
                                    self._gaze_phase, joint, current, target, abs(target - current), lead,
                                    GAZE_CALIBRATION_FEEDBACK_LIMIT,
                                )
                                self._cancel_gaze_locked(
                                    f"底座写入前的新反馈已耗尽编码器量化余量：偏差 {abs(target - current):.3f}，"
                                    f"安全命令窗口 {lead:.3f}（硬限 {GAZE_CALIBRATION_FEEDBACK_LIMIT:g} 未改变），已保持。")
                                self._gaze_fault_code = "write_quantum_margin"
                                return False
                        self._gaze_has_written = True
                        write_approved = True
                        return True
                sent, observed = robot.send_agent_targets(
                    targets, tuple(targets), {}, before_write=before_write, verify_calibrated_raw=True,
                    raw_guard_joints=gaze_axes,
                )
                with self._lock:
                    if write_approved and self._gaze_client == client_id and self._epoch == epoch:
                        # Register only after the adapter write returned successfully;
                        # before_write approval alone is not a successful transmission.
                        self._gaze_written_axes.update(joint for joint in targets if joint in sent)
                    if self._gaze_pause_started_at is not None:
                        return
                    self._range_current = dict(observed)
                    self._last_action = dict(sent)
                    self._last_send_time = now
            except CalibrationRangeError as exc:
                with self._lock:
                    self._reject_gaze_observation_locked(exc.observation, exc.joints)
                LOGGER.warning("gaze write refused outside calibration | joints=%s", exc.joints)
            except (ControlError, ValueError, OSError) as exc:
                with self._lock:
                    self._cancel_gaze_locked(f"注视标定失败：{exc}")
                LOGGER.warning("gaze calibration rejected | %s", exc)
            except Exception as exc:
                self.disarm("gaze calibration I/O failed")
                with self._lock:
                    self._robot_state, self._error = "FAULT", f"注视标定通信失败：{exc}"
                LOGGER.exception("gaze calibration I/O failed")

    def set_companion(
        self, *, client_id: str, enabled: bool, allow_unoccupied_idle: bool,
        expected_epoch: int | None, allow_vertical_search: bool = False, autonomous: bool = False,
    ) -> dict[str, Any]:
        if type(autonomous) is not bool:
            raise ControlError("主动陪伴选项需要布尔值。")
        now = time.monotonic()
        with self._send_lock, self._lock:
            if not self._lease_valid_locked(client_id, now):
                raise ControlError("请先取得网页控制权。")
            if not enabled:
                self._disable_companion_locked()
                return {"ok": True, "companion": self._companion_status_locked()}
            if expected_epoch != self._epoch:
                raise ControlError("控制状态已更新。请确认后重新点击开启陪伴。")
            if self._robot_state == "FAULT" or self._error is not None:
                raise ControlError(f"从臂故障，请检查并重连。{self._error or ''}")
            if not self.robot_allowed or not self._companion_robot_available_locked():
                raise ControlError("请先连接已校准的从臂，并结束当前真机操作。")
            if not self._companion_camera_ready_locked(now, client_id):
                raise ControlError(f"请先连接腕部相机 {self.config.camera.wrist_name} 并确认画面正常。")
            if not self._gaze_ready_locked():
                raise ControlError(self._gaze_status_locked()["reason"])

            self._stop_companion_motion_locked(reset=True)
            if (self._gaze_mode_locked() == "horizontal"
                    and self._gaze_fault_code in {"relative_limit", "stalled", "not_converging", "target_observation_unresolved"}):
                # Only a successful explicit enable can release a recoverable
                # runtime fault. A timer/face update must never restart motion.
                self._gaze_controller.reset_feedback(clear_fault=True)
                self._gaze_fault_code = None
                self._gaze_state, self._gaze_reason = "ready", "水平注视标定已保留，正在重新确认目标。"
            self._companion_client = client_id
            self._companion_presence = None
            self._companion_last_eligible_at = None
            self._companion_allow_search = allow_unoccupied_idle
            self._companion_autonomous = autonomous
            self._companion_allow_vertical_search = bool(allow_unoccupied_idle and allow_vertical_search
                                                         and self._gaze_mode_locked() != "horizontal")
            self._companion_interaction_until = 0.0
            self._companion_search_at = None
            self._companion_track_id = None
            self._companion_skills.reset()
            self._companion_hand_sample = None
            self._companion_hand_activity_until = 0.0
            self._companion_body_reference = None
            self._companion_session += 1
            self._agentic_decision = None
            self._body_monitor.reset()
            self._body_feedback = self._body_monitor.update(now, {}, {})
            self._body_last_targets.clear()
            self._body_last_nominal_targets.clear()
            self._body_hold_pending = False
            if self._body_recovery_context is not None:
                self._end_body_recovery_locked("新的陪伴会话已替代恢复检查。", cancelled=True, hold=False)
            self._body_fault_diagnostics = None
            self._companion_social_last_id = None
            self._companion_social_next_at = 0.0
            self._companion_social_fault = None
            self._companion_social_wait = "awaiting_decision"
            self._companion_social_wait_logged = None
            self._companion_expression_style = "neutral"
            self._companion_activity_log_at = None
            self._companion_state = "checking_presence"
            self._companion_reason = "正在确认腕部相机画面。"
            self._companion_write_rejection = None
            LOGGER.info("companion enabled | mode=%s yaw_search=%s vertical_search=%s epoch=%s autonomous=%s",
                        self._gaze_mode_locked(), self._companion_allow_search,
                        self._companion_allow_vertical_search, self._epoch, autonomous)
            trace_event(LOGGER, "companion_started", epoch=self._epoch,
                        companion_session=self._companion_session, autonomous=autonomous)
            self._log_companion_state_locked()
            return {"ok": True, "companion": self._companion_status_locked()}

    def _log_companion_state_locked(self) -> None:
        key = (self._companion_client is not None, self._companion_state, self._companion_reason,
               self._gaze_state, self._gaze_fault_code)
        if key != self._companion_log_key:
            LOGGER.info("companion state | enabled=%s state=%s reason=%s gaze_state=%s fault_code=%s mode=%s",
                        *key, self._gaze_mode_locked())
            self._companion_log_key = key

    def _reject_companion_write_locked(self, cause: str, reason: str) -> None:
        if cause != self._companion_write_rejection:
            LOGGER.warning("companion write rejected | cause=%s state=%s reason=%s",
                           cause, self._companion_state, reason)
        self._companion_write_rejection = cause
        if self._companion_client is not None:
            self._companion_state = "holding"
            self._companion_reason = reason
        self._stop_companion_motion_locked()

    def _pause_companion_at_relative_limit_locked(self, reason: str) -> None:
        self._pause_companion_soft_fault_locked(reason, "relative_limit")

    def _pause_companion_soft_fault_locked(self, reason: str, fault_code: str) -> None:
        if self._agent_companion_skill_track is not None:
            self._cancel_agent_plan_locked(reason, preserve_hand=False)
        self._companion_skills.reset()
        self._stop_companion_motion_locked(reset=True)
        self._companion_client = None
        self._companion_autonomous = False
        self._companion_body_reference = None
        self._companion_search_at = None
        self._companion_state = "range_blocked" if fault_code == "relative_limit" else "gaze_required"
        self._companion_reason = f"陪伴动作已停止：{reason} 标定已保留；调整目标或起始姿态后手动重新开启。"
        self._gaze_state, self._gaze_reason = "holding", "水平注视标定已保留，可以手动重新开启陪伴。"
        self._gaze_fault_code = fault_code
        LOGGER.info("companion disabled | reason=%s calibration_preserved=True", fault_code)

    def _stop_companion_motion_locked(self, *, reset: bool = False) -> None:
        # A priority/safety pause cancels prior goals, but never clears a fault latch.
        self._refresh_body_feedback_locked(time.monotonic(), {}, {}, active=False)
        self._body_last_targets.clear()
        self._body_last_nominal_targets.clear()
        self._agentic_decision = None
        if self._companion_last_tick is not None:
            self._companion_last_tick = None
            self._motion_stop.set()
            self._agent_hold_pending = True
            self._agent_raw_hold_pending = True
            self._agent_pending_hold_joints = (
                self._companion_motion.active_joints if self._companion_motion is not None
                and self._companion_autonomous and self._gaze_mode_locked() == "horizontal"
                else self._gaze_axes_locked() if self._gaze_mode_locked() == "horizontal" else None
            )
        if reset:
            self._companion_motion = None
            self._companion_presence = None
            self._companion_last_probe_at = None
            self._companion_last_eligible_at = None
        if self._gaze_controller is not None:
            self._gaze_controller.reset_feedback()

    def _disable_companion_locked(self, reason: str = "陪伴模式已关闭。") -> None:
        was_enabled = self._companion_client is not None
        self._companion_session += 1
        self._agentic_decision = None
        if self._agent_companion_skill_track is not None:
            self._cancel_agent_plan_locked(reason, preserve_hand=False)
        self._companion_skills.reset()
        self._companion_hand_sample = None
        self._companion_hand_activity_until = 0.0
        self._companion_body_reference = None
        self._stop_companion_motion_locked(reset=True)
        self._companion_client = None
        self._companion_autonomous = False
        self._companion_search_at = None
        self._companion_state = "off"
        self._companion_reason = reason
        if was_enabled:
            trace_event(LOGGER, "companion_stopped", epoch=self._epoch,
                        companion_session=self._companion_session)
            LOGGER.info("companion disabled | reason=%s", reason)
        self._log_companion_state_locked()

    def _wrist_camera_selected_locked(self) -> bool:
        return bool(self._camera_name and self._camera_name.casefold() == self.config.camera.wrist_name.casefold())

    def _companion_camera_ready_locked(self, now: float, client_id: str | None) -> bool:
        return bool(
            client_id and self._camera_owner == client_id
            and self._wrist_camera_selected_locked()
            and self._preview_state == "RUNNING"
            and self._companion_frame_at is not None
            and now - self._companion_frame_at <= min(
                COMPANION_FRAME_MAX_AGE_S, self.config.safety.tracking_timeout_s,
            )
        )

    def _companion_body_faulted_locked(self) -> bool:
        return bool(self._agent_fault_excluded_joints_locked()
                    & {"shoulder_lift.pos", "elbow_flex.pos"})

    def _refresh_body_feedback_locked(self, now, measured, targets, **kwargs) -> None:
        latest = self._body_monitor.update(now, measured, targets, **kwargs)
        # Pausing/handing off an unrelated channel is not motor recovery.
        if self._body_feedback.get("state") not in {"stalled", "held", "fault", "partial_hold"}:
            self._body_feedback = latest

    def _companion_status_locked(self) -> dict[str, Any]:
        camera_ready = self._companion_camera_ready_locked(time.monotonic(), self._camera_owner)
        center = head_target(self._detection) if camera_ready else None
        return {
            "enabled": self._companion_client is not None,
            "state": self._companion_state,
            "reason": self._companion_reason,
            "camera_name": self.config.camera.wrist_name,
            "wrist_camera": self._wrist_camera_selected_locked(),
            "camera_ready": camera_ready,
            "person_visible": camera_ready and (self._detection.scene_count > 0 or center is not None),
            "head_visible": center is not None,
            "head_center": center,
            "head_source": getattr(self._detection, "head_source", None) or ("pose_points" if center else None),
            "allow_unoccupied_idle": self._companion_allow_search,
            "allow_vertical_search": self._companion_allow_vertical_search,
            "autonomous": self._companion_autonomous,
            "gaze": self._gaze_status_locked(),
            "body_feedback": copy.deepcopy(self._social_feedback if self._agent_social_active else self._companion_social_fault or self._body_feedback),
            "body_fault_diagnostics": copy.deepcopy(self._body_fault_diagnostics),
            "body_control_revision": "feedback-paced-20261209-v1",
            "trajectory_feedback": copy.deepcopy(self._companion_motion.trajectory_feedback)
                if self._companion_motion is not None else {},
            "body_recovery": self._body_recovery_view_locked(),
            "social_motion": {"active": self._agent_social_active, "decision_id": self._agent_social_decision_id,
                              "next_in_s": max(0.0, self._companion_social_next_at - time.monotonic()),
                              "fault": copy.deepcopy(self._companion_social_fault),
                              "waiting_reason": self._companion_social_wait},
            "agentic_behavior": self._active_agentic_decision_locked(time.monotonic()),
        }

    def _agent_travel_locked(self, now: float) -> dict:
        """Describe measured headroom. Never use a commanded target as feedback."""
        connected = bool(self._robot is not None and self._robot.connected)
        sample = self._vision_feedback[-1] if connected and self._vision_feedback else None
        age = now - sample.measured_at if sample else None
        measured = dict(sample.positions) if age is not None and 0 <= age <= .5 else {}
        limits = self.agent_joint_limits()
        enabled = set(self._agent_enabled_joints(allow_empty=True)) if connected else set()
        if self._armed:
            enabled.intersection_update(self.config.mapping.controlled_joints)
        if self._companion_autonomous:
            limits.update(self._companion_body_limits_locked())
        rows = {}
        for index, joint in enumerate(ALL_JOINTS, 1):
            low, high = limits[joint]
            if self._companion_mechanical_limits and joint in self._companion_mechanical_limits:
                a, b = self._companion_mechanical_limits[joint]
                low, high = max(a, low), min(b, high)
            row = {"id": index, "enabled": joint in enabled and low < high}
            rows[joint] = row
            if low >= high:
                continue
            row.update(min=round(low, 3), max=round(high, 3))
            scale = self._degree_scales.get(joint)
            if scale:
                row.update(min_deg=round(low*scale, 2), max_deg=round(high*scale, 2))
            pos = measured.get(joint)
            if pos is not None and math.isfinite(pos):
                row.update(position=round(pos, 3), in_range=low <= pos <= high)
                if scale:
                    row["position_deg"] = round(pos*scale, 2)
                if row["enabled"] and row["in_range"]:
                    row.update(to_min=round(pos-low, 3), to_max=round(high-pos, 3))
        return {"robot_connected": connected, "feedback_age_s": age,
                "joint_ranges": rows, "positions": measured}

    def agentic_observation(self, include_image: bool = False) -> dict[str, Any]:
        """Return one cached scene; no serial I/O or control-lease side effects.

        Images leave this method only when the separately consented runtime asks.
        The worker never receives robot/adapter objects or a motor-write API.
        """
        with self._lock:
            now = time.monotonic()
            age = None if self._companion_frame_at is None else now - self._companion_frame_at
            fresh = age is not None and -0.02 <= age <= 0.25
            ready = bool(self._companion_camera_ready_locked(now, self._camera_owner)
                         and self._lease_valid_locked(self._camera_owner, now))
            center = head_target(self._detection) if fresh and ready else None
            scene = {
                "epoch": self._epoch, "companion_session": self._companion_session,
                "camera_session": self._camera_session,
                "target_id": getattr(self._detection, "head_track_id", None),
                "observed_at": now, "frame_age_s": age,
                "companion_enabled": self._companion_client is not None,
                "autonomous": self._companion_autonomous,
                "proximity": self._visual_proximity.state if fresh and ready else "UNKNOWN",
                "head_center": center, "head_state": getattr(self._detection, "head_state", None),
                "camera_ready": fresh and ready,
                "face_visible": bool(fresh and ready and self._detection.has_face),
                "hand_visible": bool(fresh and ready and self._detection.hand_landmarks),
                "hand_open": (self._detection.features.hand_open if fresh and ready
                              and self._detection.features and "hand_open" in self._detection.valid_features else None),
                "people_count": self._detection.scene_count if fresh and ready else None,
                "neutral_ready": self._neutral is not None and not self._collecting_neutral,
                "human_follow_active": self._armed,
                "hand_active": bool(fresh and self._companion_hand_priority_locked(now)),
                "user_pending": bool(self._user_interaction_pending()),
                **self._agent_travel_locked(now),
                "body_feedback": copy.deepcopy(self._companion_social_fault or self._body_feedback),
                "agent_motion": {"state": self._agent_motion_state, "active": self._agent_plan is not None},
                "allow_search": self._companion_allow_search,
                "control_ready": bool(ready and self._lease_valid_locked(self._companion_client, now)
                                      and self._companion_robot_available_locked()),
                "language_motion_ready": bool(ready and self._lease_valid_locked(self._companion_client, now)
                                               and self._companion_robot_available_locked(for_user=True)),
            }
            blocked = self._agent_fault_excluded_joints_locked()
            if blocked:
                # A healthy-axis skill must not hide an older body fault from
                # the decision worker. It may plan with the remaining axes.
                if not isinstance(scene["body_feedback"], dict):
                    scene["body_feedback"] = {}
                if scene["body_feedback"].get("state") not in {"stalled", "held", "fault", "partial_hold"}:
                    scene["body_feedback"]["state"] = "held"
                scene["body_feedback"]["held_joints"] = [j for j in ALL_JOINTS if j in blocked]
            if not (include_image and fresh and ready):
                return scene
            frame, owner = self._vision_frame, self._camera_owner
            if frame is not None and (frame.captured_at != self._companion_frame_at
                                      or not frame.fresh(now, self._camera_session)):
                return scene
            if self._latest_jpeg is not None:
                scene["frame_jpeg"] = self._latest_jpeg
                return scene
            if frame is None or frame.image_bgr is None:
                return scene

        # Encode outside the control lock. Never use the annotated preview.
        import cv2
        try:
            ok, encoded = cv2.imencode(".jpg", frame.image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 86])
        except cv2.error:
            return scene
        with self._lock:
            now = time.monotonic()
            if (ok and frame.fresh(now, self._camera_session)
                    and self._companion_camera_ready_locked(now, owner)
                    and self._lease_valid_locked(owner, now)):
                scene["frame_jpeg"] = encoded.tobytes()
                if self._vision_frame is frame:
                    self._latest_jpeg = scene["frame_jpeg"]
        return scene

    def _active_agentic_decision_locked(self, now: float) -> dict[str, Any] | None:
        decision = self._agentic_decision
        if decision is None:
            return None
        if (now >= decision["expires_at"] or decision["epoch"] != self._epoch
                or decision["companion_session"] != self._companion_session
                or decision["camera_session"] != self._camera_session
                or decision["target_id"] != getattr(self._detection, "head_track_id", None)
                or self._user_interaction_pending() or self._agent_plan is not None):
            self._agentic_decision = None
            return None
        return dict(decision)

    def clear_agentic_behavior(self) -> None:
        """Revoke a high-level intention without issuing or resuming any motion."""
        with self._lock:
            self._agentic_decision = None

    def apply_agentic_behavior(self, decision: dict[str, Any]) -> bool:
        """Accept a bounded skill intention. Motor writes stay in the control loop."""
        if not isinstance(decision, dict):
            return False
        allowed = {"attend", "greet", "listen", "curious", "stretch", "happy", "rest", "search"}
        numbers = ("intensity", "duration_s", "expires_at", "observed_at")
        if (not isinstance(decision.get("behavior"), str) or decision["behavior"] not in allowed
                or any(type(decision.get(k)) is not int for k in ("epoch", "companion_session", "camera_session"))
                or any(isinstance(decision.get(k), bool) or not isinstance(decision.get(k), (int, float))
                       or not math.isfinite(decision[k]) for k in numbers)
                or not 0 <= decision["intensity"] <= 1 or not 2 <= decision["duration_s"] <= 12
                or decision.get("source") not in {"local", "model"}
                or not isinstance(decision.get("decision_id"), str) or not 1 <= len(decision["decision_id"]) <= 80):
            return False
        with self._lock:
            now = time.monotonic()
            cause = None
            if (self._companion_client is None or not self._companion_autonomous
                    or not self._lease_valid_locked(self._companion_client, now)):
                cause = "inactive_control"
            elif any(decision.get(k) != v for k, v in (
                ("epoch", self._epoch), ("companion_session", self._companion_session),
                ("camera_session", self._camera_session),
                ("target_id", getattr(self._detection, "head_track_id", None)),
            )):
                cause = "scene_identity_changed"
            elif (not -0.02 <= now - decision["observed_at"] <= 1.0
                    or not now < decision["expires_at"] <= now + 12.0):
                cause = "decision_expired"
            elif not self._companion_robot_available_locked() or self._agent_hold_pending:
                cause = "user_or_motion_priority"
            elif self._companion_body_scene_cause_locked(now):
                cause = self._companion_body_scene_cause_locked(now)
            elif decision["behavior"] == "search" and not self._companion_allow_search:
                cause = "search_not_allowed"
            if cause:
                trace_event(LOGGER, "behavior_rejected", decision_id=decision["decision_id"],
                            epoch=self._epoch, reason_code=cause)
                return False
            self._agentic_decision = {key: decision[key] for key in (
                "decision_id", "epoch", "companion_session", "camera_session", "target_id", "observed_at",
                "behavior", "intensity", "duration_s", "source", "expires_at",
            )}
            trace_event(LOGGER, "behavior_accepted", **self._agentic_decision)
            return True

    def companion_status(self) -> dict[str, Any]:
        """Read cached diagnostics without acquiring or renewing a control lease."""
        with self._lock:
            now = time.monotonic()
            return {
                "ok": True, "companion": self._companion_status_locked(),
                "robot_connected": bool(self._robot is not None and self._robot.connected),
                "robot_state": self._robot_state, "motion_epoch": self._epoch,
                "last_motion_age_s": (None if self._last_send_time is None
                                      else max(0.0, now - self._last_send_time)),
                "lease_active": self._lease_valid_locked(self._companion_client, now),
            }

    def _companion_robot_available_locked(self, *, for_user: bool = False) -> bool:
        return bool(
            self._robot is not None and self._robot.connected
            and self._robot_state == "CONNECTED_DISARMED" and not self._armed
            and self._agent_plan is None and self._safe_profile is not None
            and self._range_state == "IDLE" and self._base_calibration is None
            and not self._collecting_neutral and not self._teach.active
            and not self._release_pending and self._error is None
            and (for_user or not self._user_interaction_pending())
        )

    def _companion_hand_channels_locked(self, now: float) -> tuple[float | None, float | None]:
        """Use hand channels only with the current, unambiguous face session.

        The detector supplies a dominant hand, not a separate person identity.
        Keep its handedness with the face snapshot and never carry a hand goal
        across a changed face, stale capture, or missing channel.
        """
        detection = self._detection
        if (not self._companion_autonomous or self._gaze_mode_locked() != "horizontal"
                or not self._companion_camera_ready_locked(now, self._companion_client)
                or self._companion_frame_at is None or not -0.02 <= now - self._companion_frame_at <= 0.25
                or not detection.hand_landmarks or detection.features is None
                or detection.people_count > 1 or detection.reason in {"multiple people", "person changed"}
                or getattr(detection, "head_track_id", None) is None
                or detection.head_track_id != self._companion_track_id
                or not getattr(detection, "head_verified", False)
                or getattr(detection, "head_state", "") not in {"verified", "pose"}
                or self._visual_proximity.state not in {"SAFE", "SLOW"}):
            return None, None

        def channel(name: str, low: float, high: float) -> float | None:
            if name not in detection.valid_features:
                return None
            value = getattr(detection.features, name, None)
            if isinstance(value, bool):
                return None
            try:
                value = float(value)
            except (TypeError, ValueError, OverflowError):
                return None
            return value if math.isfinite(value) and low <= value <= high else None

        return channel("hand_open", 0.0, 1.0), channel("hand_roll", -1.0, 1.0)

    def _companion_hand_priority_locked(self, now: float) -> bool:
        """Reserve priority for a hand intent, not merely a visible hand.

        Compare with the last activity anchor so slow, deliberate motion also
        accumulates past the deadband. Every observation still uses the same
        fresh, verified-face checks as direct hand control.
        """
        openness, roll = self._companion_hand_channels_locked(now)
        if openness is None and roll is None:
            self._companion_hand_sample = None
            self._companion_hand_activity_until = 0.0
            return False
        points = self._detection.hand_landmarks
        center = (sum(point.x for point in points) / len(points),
                  sum(point.y for point in points) / len(points))
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in center):
            return True
        sample = (self._detection.head_track_id, self._detection.hand_label, openness, roll, *center)
        previous = self._companion_hand_sample
        changed = previous is None or sample[:2] != previous[:2]
        if previous is not None and not changed:
            for index, threshold in ((2, 0.08), (3, 0.04)):
                old, new = previous[index], sample[index]
                if (old is None) != (new is None):
                    changed = True
                elif new is not None:
                    difference = new - old
                    if index == 3:
                        difference = (difference + 1.0) % 2.0 - 1.0
                    changed |= abs(difference) >= threshold
            changed |= math.hypot(center[0] - previous[4], center[1] - previous[5]) >= 0.04
        if changed:
            self._companion_hand_sample = sample
            self._companion_hand_activity_until = now + 0.8
        return now < self._companion_hand_activity_until

    def _social_scene_block_locked(self, now: float, client_id: str | None, context: dict | None = None) -> str | None:
        """Larger new skills require current visual evidence, even outside companion.

        Existing simple commands keep their camera-free path. Vision limits the
        new skill; it never gets to override an explicit user instruction.
        """
        if not self._companion_camera_ready_locked(now, client_id):
            return "camera_not_ready"
        if self._companion_frame_at is None or not -0.02 <= now - self._companion_frame_at <= 0.25:
            return "frame_stale"
        if (self._detection.people_count > 1 or self._detection.reason in {"multiple people", "person changed"}
                or getattr(self._detection, "head_source", None) == "ambiguous"):
            return "ambiguous_scene"
        if self._visual_proximity.state not in {"SAFE", "SLOW"}:
            return "proximity_unsafe" if self._visual_proximity.state == "TOO_CLOSE" else "proximity_unknown"
        if (head_target(self._detection) is None or not getattr(self._detection, "head_verified", False)
                or getattr(self._detection, "head_track_id", None) is None):
            return "face_unverified"
        if context:
            if context["camera_session"] != self._camera_session:
                return "camera_changed"
            if context["target_id"] != getattr(self._detection, "head_track_id", None):
                return "face_changed"
            if context["proximity"] == "SAFE" and self._visual_proximity.state == "SLOW":
                return "proximity_profile_changed"
        return None

    def _maybe_start_agentic_skill_locked(self, now: float) -> bool:
        """Consume one accepted intention on the existing serial-owner thread."""
        def waiting(reason: str) -> bool:
            self._companion_social_wait = reason
            previous = self._companion_social_wait_logged
            if previous is None or previous[0] != reason and now - previous[1] >= 1.0:
                self._companion_social_wait_logged = (reason, now)
                trace_event(LOGGER, "social_skill_waiting", epoch=self._epoch, reason_code=reason,
                            decision_id=(self._agentic_decision or {}).get("decision_id"))
            return False
        if self._agent_plan is not None or self._agent_hold_pending:
            return waiting("motion_handoff")
        if self._user_interaction_pending():
            return waiting("user_priority")
        if now < self._companion_interaction_until:
            return waiting("interaction_handoff")
        if now < self._companion_social_next_at:
            return waiting("cooldown")
        decision = self._active_agentic_decision_locked(now)
        if (decision is None or decision["decision_id"] == self._companion_social_last_id
                or decision["behavior"] not in {"greet", "curious", "stretch", "happy"}
                or decision["intensity"] < 0.55):
            return waiting("continuous_profile" if decision else "awaiting_decision")
        target = getattr(self._detection, "head_track_id", None)
        block = self._companion_skill_block_reason_locked(now, target, self._companion_client) if target is not None else "face_unverified"
        if block:
            return waiting(block)
        if (self._companion_presence is None or now - self._companion_presence[1] < 1.0
                or self._gaze_state not in {"tracking", "centered"}):
            return waiting("attention_settling")
        # Once tried, an impossible posture is not retried at 20 Hz. A later
        # decision may try after cooldown; encoder faults require a new session.
        self._companion_social_last_id = decision["decision_id"]
        self._companion_social_next_at = now + 12.0
        action = {"name": "perform_social_skill", "arguments": {
            "skill": decision["behavior"], "intensity": "normal" if decision["intensity"] >= 0.999999 else "small",
            "speed": "slow", "count": 1,
        }}
        try:
            self._start_agent_plan([action], client_id=self._companion_client, submitted_epoch=self._epoch,
                                   companion_skill_track=target)
        except (ControlError, ValueError) as exc:
            trace_event(LOGGER, "social_skill_blocked", decision_id=decision["decision_id"], epoch=self._epoch,
                        reason_code=type(exc).__name__)
            return waiting("plan_or_pose_unavailable")
        except Exception as exc:
            trace_event(LOGGER, "social_skill_io_failed", epoch=self._epoch, error_type=type(exc).__name__)
            self.disarm("social skill servo I/O failed")
            self._robot_state, self._error = "FAULT", "全身互动无法取得可靠舵机反馈，已停止。"
            return True
        self._companion_social_wait = "running"
        self._agent_social_decision_id = decision["decision_id"]
        trace_event(LOGGER, "social_skill_started", decision_id=decision["decision_id"], epoch=self._epoch,
                    motion_id=self._agent_plan_epoch, skill=decision["behavior"], origin="autonomous")
        return True

    def _agent_person_too_close_locked(self, now: float) -> bool:
        # Independent voice motion keeps its camera-free path. Once an active
        # companion has fresh positive proximity evidence, it outranks speech.
        return bool(self._companion_client is not None
                    and self._companion_camera_ready_locked(now, self._companion_client)
                    and self._companion_frame_at is not None
                    and -0.02 <= now - self._companion_frame_at <= 0.25
                    and self._visual_proximity.state == "TOO_CLOSE")

    @staticmethod
    def _companion_positions_in_limits(positions, limits) -> bool:
        try:
            return all(math.isfinite(float(positions[joint])) and low <= float(positions[joint]) <= high
                       for joint, (low, high) in limits.items())
        except (KeyError, TypeError, ValueError, OverflowError):
            return False

    def _companion_gaze_pose_limits_locked(self) -> dict[str, tuple[float, float]]:
        # These are the saved horizontal gaze model's existing applicability
        # limits. Local body choreography must not replace or extend them.
        if self._gaze_calibration is None:
            return {}
        reference = self._gaze_calibration.reference_positions
        return {joint: (reference[joint] - budget, reference[joint] + budget)
                for joint, budget in (("shoulder_lift.pos", 25.0), ("elbow_flex.pos", 30.0),
                                      ("wrist_flex.pos", 8.0), ("wrist_roll.pos", 8.0))}

    def _companion_body_limits_locked(self, *, require_entry: bool = True) -> dict[str, tuple[float, float]]:
        if self._gaze_calibration is None or (require_entry and self._companion_body_reference is None):
            return {}
        working = self.agent_joint_limits()
        reference = self._gaze_calibration.reference_positions
        limits = {}
        for joint, (low, high) in self._companion_gaze_pose_limits_locked().items():
            low, high = max(low, working[joint][0]), min(high, working[joint][1])
            if joint in {"wrist_flex.pos", "wrist_roll.pos"}:
                low, high = max(low, reference[joint] - 6.0), min(high, reference[joint] + 6.0)
            if require_entry and joint in {"shoulder_lift.pos", "elbow_flex.pos"}:
                budget = 12.0 if joint == "shoulder_lift.pos" else 14.0
                origin = self._companion_body_reference[joint]
                low, high = max(low, origin - budget), min(high, origin + budget)
            limits[joint] = (low, high)
        return limits

    def _companion_body_pitch_locked(self, positions) -> float:
        reference = self._companion_body_reference
        if reference is None:
            return math.inf
        try:
            return (float(positions["wrist_flex.pos"]) - reference["wrist_flex.pos"]
                    + 1.05 * (float(positions["shoulder_lift.pos"]) - reference["shoulder_lift.pos"])
                    + 1.02 * (float(positions["elbow_flex.pos"]) - reference["elbow_flex.pos"]))
        except (KeyError, TypeError, ValueError, OverflowError):
            return math.inf

    def _companion_pose_valid_locked(self, positions) -> bool:
        """Check global gaze applicability and this session's fixed body budget."""
        limits = self._companion_body_limits_locked()
        return bool(limits and self._gaze_ready_locked()
                    and self._companion_positions_in_limits(positions, limits)
                    and abs(self._companion_body_pitch_locked(positions)) <= 6.0)

    def _capture_companion_body_reference_locked(self, observation, now: float, client_id: str) -> None:
        # Called only after the serial owner's epoch/lease/stop recheck. Capture
        # once per explicit start, never from a cached pose or a later gesture.
        if (self._companion_body_reference is not None or not self._companion_autonomous
                or self._companion_client != client_id or not self._lease_valid_locked(client_id, now)
                or self._companion_body_scene_cause_locked(now, client_id) is not None):
            return
        if self._reject_gaze_observation_locked(observation, ALL_JOINTS):
            return
        positions = observation["positions"]
        if not self._companion_positions_in_limits(
                positions, self._companion_body_limits_locked(require_entry=False)):
            return
        self._companion_body_reference = {joint: float(value) for joint, value in positions.items()}
        self._range_current = dict(positions)
        LOGGER.info("companion body reference captured | positions=%s", self._companion_body_reference)

    def _companion_skill_block_reason_locked(self, now: float, track_id: str, client_id: str | None) -> str | None:
        if not self._companion_autonomous or self._gaze_mode_locked() != "horizontal":
            return "companion_disabled"
        if not self._agent_enabled_joints(allow_empty=True):
            return "body_feedback_hold"
        if client_id is None or self._companion_client != client_id or not self._lease_valid_locked(client_id, now):
            return "control_changed"
        if not self._gaze_ready_locked():
            return "gaze_not_ready"
        if self._companion_frame_at is None or not -0.02 <= now - self._companion_frame_at <= 0.25:
            return "frame_stale"
        if self._visual_proximity.state != "SAFE":
            return {"SLOW": "proximity_slow", "TOO_CLOSE": "proximity_unsafe"}.get(
                self._visual_proximity.state, "proximity_unknown")
        if getattr(self._detection, "head_track_id", None) != track_id:
            return "face_changed"
        if self._user_interaction_pending():
            return "user_priority"
        if self._companion_body_reference is None:
            return "body_reference_pending"
        if not self._companion_pose_valid_locked(self._range_current):
            return "pose_margin"
        state, _, center = self._companion_view_locked(now)
        if state != "moving" or center is None:
            return "face_unverified"
        if abs(center[0] - 0.5) > 0.18:
            return "face_edge"
        return "hand_priority" if self._companion_hand_priority_locked(now) else None

    def _companion_skill_allowed_locked(self, now: float, track_id: str, client_id: str | None) -> bool:
        return self._companion_skill_block_reason_locked(now, track_id, client_id) is None

    @staticmethod
    def _companion_skill_block_message(cause: str) -> str:
        return {
            "companion_disabled": "主动陪伴已暂停",
            "control_changed": "控制状态已变化",
            "gaze_not_ready": "跟脸设置尚未就绪",
            "frame_stale": "画面更新较慢，请等待新画面",
            "proximity_slow": "距离偏近，请拉开距离；当前保持慢速跟脸",
            "proximity_unsafe": "人员或手部过近，请拉开距离",
            "proximity_unknown": "距离信息不足，请等待可靠画面",
            "face_changed": "人脸目标已变化，请等待重新确认",
            "user_priority": "优先响应语音或文字指令",
            "body_reference_pending": "正在记录本轮身体起始姿态",
            "body_feedback_hold": "身体反馈未响应，需检查后手动重新开启",
            "camera_not_ready": "需要连接腕部相机并确认当前距离",
            "camera_changed": "相机会话已变化",
            "ambiguous_scene": "画面目标存在歧义",
            "proximity_profile_changed": "距离变近，原大幅动作已保持",
            "pose_margin": "姿态余量不足",
            "capped_pose_margin": "本次目标超出镜头姿态余量",
            "face_unverified": "正在重新确认人脸位置",
            "face_edge": "人脸靠近画面边缘，先保持跟脸",
            "hand_priority": "优先响应手势",
        }.get(cause, "控制状态已变化")

    def _companion_view_locked(self, now: float) -> tuple[str, str, tuple[float, float] | None]:
        face_only = self._gaze_mode_locked() == "horizontal"
        people = self._detection.people_count
        proximity = self._visual_proximity.state
        if not self._companion_camera_ready_locked(now, self._companion_client):
            return "waiting_camera", "正在等待腕部相机的新鲜画面。", None
        if (people > 1 or self._detection.reason in {"person changed", "multiple people"}
                or getattr(self._detection, "head_source", None) == "ambiguous"):
            return "ambiguous", "目标不稳定，已暂停动作。", None
        if proximity == "TOO_CLOSE":
            return "too_close", "人或手在画面中看起来太近，已暂停陪伴动作。", None
        if getattr(self._detection, "head_state", "") in {"confirming", "unverified", "unavailable"}:
            return "waiting_face", "正在复核人脸，保持镜头方向，避免追踪误检目标。", None
        if proximity in {"SAFE", "SLOW"}:
            center = (self._gaze_face_status_locked(now, self._companion_client)[0] if face_only
                      else head_target(self._detection))
            if center is not None:
                reason = ("已定位人脸，底座正在保持人脸水平居中。" if face_only else
                          "已定位头部，正在把头部保持在画面中央。识别到手势时夹爪会跟随。")
                if proximity == "SLOW":
                    reason = ("身体动作等待距离拉开，当前慢速跟脸。" if self._companion_autonomous and face_only
                              else "已定位头部，目标偏近，正在减小摆动并保持居中。")
                if self._companion_autonomous and face_only:
                    global_limits = self._companion_gaze_pose_limits_locked()
                    if self._range_current and not self._companion_positions_in_limits(self._range_current, global_limits):
                        reason = "身体动作等待：当前姿态超出原跟脸设置适用范围，请暂停并重新设置左右跟脸。"
                    elif self._companion_body_reference is None:
                        reason = "正在记录本轮身体起始姿态，继续保持跟脸。"
                    elif not self._companion_pose_valid_locked(self._range_current):
                        reason = "身体动作等待：已到本轮活动范围，继续保持跟脸。"
                    if proximity == "SLOW":
                        reason += " 距离偏近，当前慢速跟脸。"
                return "moving", reason, center
            if not face_only and companion_hand_openness(self._detection) is not None:
                return "moving", "暂未看清面部，保持镜头方向，夹爪继续跟随手势。", None
        if ((people == 1 or self._detection.hand_landmarks or head_target(self._detection) is not None)
                and not (self._companion_allow_search
                         and (face_only or self._companion_allow_vertical_search))):
            return "waiting_face", "正在寻找可靠的头部目标，暂时保持镜头方向。", None
        if not self._companion_allow_search:
            return "waiting_person", "等待面部入镜。需要无人搜索时，确认运动范围已隔离后重新开启陪伴。", None
        if (self._companion_motion is not None
                and not self._companion_motion.can_search(vertical=self._companion_allow_vertical_search)):
            return "search_blocked", self._companion_motion.blocked_reason, None
        if (self._companion_autonomous and face_only and self._companion_search_at is not None
                and (now - self._companion_search_at) % (COMPANION_SEARCH_DURATION_S + COMPANION_SEARCH_REST_S)
                >= COMPANION_SEARCH_DURATION_S):
            return "search_rest", "暂时没看到你，我先安静等一会儿，再在原范围内左右找你。", None
        reason = "尚未锁定头部，底座和腕部正在限位内小幅左右、上下搜索。" if self._companion_allow_vertical_search else "尚未锁定头部，底座正在限位内左右搜索。"
        return "searching", reason, None

    def _companion_body_scene_cause_locked(self, now: float, client_id: str | None = None) -> str | None:
        """A fresh visual safety gate, independent of face centering or gestures."""
        client_id = self._companion_client if client_id is None else client_id
        if not self._companion_camera_ready_locked(now, client_id):
            return "camera_not_ready"
        if self._companion_frame_at is None or not -0.02 <= now - self._companion_frame_at <= 0.25:
            return "frame_stale"
        if (self._detection.people_count > 1
                or self._detection.reason in {"person changed", "multiple people"}
                or getattr(self._detection, "head_source", None) == "ambiguous"):
            return "ambiguous_scene"
        if self._visual_proximity.state == "TOO_CLOSE":
            return "proximity_too_close"
        if self._visual_proximity.state not in {"SAFE", "SLOW"}:
            return "proximity_unknown"
        if not self._gaze_ready_locked():
            return "gaze_not_ready"
        return None

    def _companion_activity_view_locked(self, now: float):
        """Keep body activity separate from the attention controller's holds."""
        state, reason, center = self._companion_view_locked(now)
        if not (self._companion_autonomous and self._gaze_mode_locked() == "horizontal"):
            return state, reason, center
        cause = self._companion_body_scene_cause_locked(now)
        if cause:
            return {
                "camera_not_ready": ("waiting_camera", "等待腕部相机的新鲜画面，身体保持。", None),
                "frame_stale": ("waiting_camera", "画面已过期，身体和转向保持。", None),
                "ambiguous_scene": ("ambiguous", "画面目标有歧义，已保持。", None),
                "proximity_too_close": ("too_close", "人或手在画面中看起来过近，已保持。", None),
                "proximity_unknown": ("waiting_scale", "距离信息不足，等待可靠画面，当前保持。", None),
                "gaze_not_ready": ("gaze_required", self._gaze_status_locked()["reason"], None),
            }[cause]
        body_reason = {
            "idle": "等待身体目标", "commanded": "已发肩肘目标，等待实测反馈",
            "moving": "编码器已确认肩肘运动", "holding": "肩肘正在安全停留",
            "stalled": "肩肘反馈未响应，已保持身体；跟脸和可靠手势仍可使用",
        }.get(self._body_feedback["state"], "等待身体反馈")
        if self._companion_social_fault:
            body_reason = ("身体故障轴已保持；健康跟脸和手势仍可使用" if self._companion_body_faulted_locked()
                           else "整身技能故障轴已保持，肩肘可继续在安全范围内表达")
        if self._companion_body_reference is None:
            body_reason = "正在记录本轮身体起点"
        elif self._range_current and not self._companion_pose_valid_locked(self._range_current):
            body_reason = "身体已到本轮活动范围，肩肘保持"
        if center is not None:
            return "moving", f"持续跟脸，{body_reason}。", center
        if state == "searching":
            return "searching", f"在原范围内左右找脸，{body_reason}。", None
        return "body_idle", f"暂时保持镜头方向，{body_reason}。", None

    def _log_companion_activity_locked(self, now: float, *, state: str,
                                       active_joints=(), cause: str | None = None, targets=None) -> None:
        if self._companion_activity_log_at is not None and now - self._companion_activity_log_at < 1.0:
            return
        self._companion_activity_log_at = now
        proximity = self._visual_proximity
        trace_event(LOGGER, "companion_feedback", epoch=self._epoch,
                    companion_session=self._companion_session, state=state,
                    reason_code=cause or self._companion_body_scene_cause_locked(now),
                    body_feedback=self._body_feedback, active_joints=tuple(active_joints),
                    trajectory_feedback=copy.deepcopy(self._companion_motion.trajectory_feedback)
                        if self._companion_motion is not None else {},
                    write_accepted=targets is not None,
                    sent_targets={j: targets[j] for j in active_joints if targets is not None and j in targets},
                    measured_positions=self._range_current or {},
                    decision_id=(self._agentic_decision or {}).get("decision_id"),
                    behavior=(self._agentic_decision or {}).get("behavior"))
        LOGGER.info(
            "companion activity | state=%s body_cause=%s proximity=%s sizes=%s frame_age_s=%s "
            "head_state=%s track=%s gaze_state=%s gaze_error=%s hand_priority=%s style=%s joints=%s "
            "body_measured=%s body_targets=%s body_pitch=%s",
            state, cause or self._companion_body_scene_cause_locked(now) or (
                "body_reference_pending" if self._companion_body_reference is None else "active"),
            proximity.state, {"shoulder": proximity.shoulder_size, "palm": proximity.palm_size,
                              "head": proximity.head_size},
            None if self._companion_frame_at is None else round(now - self._companion_frame_at, 3),
            getattr(self._detection, "head_state", None), getattr(self._detection, "head_track_id", None),
            self._gaze_state, self._gaze_error, self._companion_hand_priority_locked(now),
            self._companion_expression_style, tuple(active_joints),
            {joint: self._range_current.get(joint) for joint in ("shoulder_lift.pos", "elbow_flex.pos")}
            if self._range_current else {},
            {joint: targets[joint] for joint in ("shoulder_lift.pos", "elbow_flex.pos") if joint in targets and joint in active_joints}
            if targets is not None else {},
            None if self._companion_body_reference is None else self._companion_body_pitch_locked(self._range_current),
        )

    def _body_recovery_block_locked(self, now, client_id):
        if self._release_pending or self._motion_stop.is_set() or not self._lease_valid_locked(client_id, now):
            return "控制权或停止状态不允许恢复检查。"
        if (self._companion_client is None or self._companion_client != client_id or not self._companion_autonomous
                or self._gaze_mode_locked() != "horizontal"):
            return "请在主动陪伴会话中显式请求肩肘恢复。"
        if self._body_feedback.get("state") != "stalled" or self._companion_social_fault is not None:
            return "当前没有可通过此检查恢复的肩肘停滞。"
        if self._user_interaction_pending() or self._agent_plan is not None or self._agent_hold_pending:
            return "语音、文字或其他动作正在接管。"
        if not self._companion_robot_available_locked() or self._gaze_client is not None:
            return "机械臂或标定操作正在占用控制通道。"
        if (not self._gaze_ready_locked() or self._companion_body_reference is None
                or not self._companion_camera_ready_locked(now, client_id)
                or self._companion_frame_at is None or not -.02 <= now - self._companion_frame_at <= .25
                or self._visual_proximity.state != "SAFE" or head_target(self._detection) is None):
            return "恢复需要有效标定、新鲜安全画面和可靠人脸。"
        return None

    def _body_recovery_view_locked(self):
        view = copy.deepcopy(self._body_recovery_status)
        active = bool(self._body_recovery_queued or self._body_recovery_context is not None)
        block = self._body_recovery_block_locked(time.monotonic(), self._companion_client)
        view.update(active=active, can_recover=bool(not active and block is None))
        if not active and block and view.get("state") == "idle":
            view["reason"] = block
        return view

    @staticmethod
    def _body_powered_proof_axes(observation, now):
        """Goal 写入可能自动上扭矩；未知/已失能/报警轴不能借保位重新通电。"""
        healthy = []
        for j in RECOVERY_BODY:
            try:
                f, d = observation["motor_feedback"][j], observation["motor_diagnostics"][j]
                raw = observation["raw_positions"][j]
                low, high = observation["raw_limits"][j]
                p, goal, resolution, at, status_at = (BodyRecovery._number(value) for value in
                    (observation["positions"][j], f["goal_position"], f["position_resolution"], f["read_at"], d["read_at"]))
                if (f["torque_enabled"] is True and type(d["status_raw"]) is int and d["status_raw"] == 0
                        and -.02 <= now - at <= .15 and at <= status_at <= now + .02
                        and type(raw) is int and f["present_raw"] == raw and low <= raw <= high
                        and type(f["goal_raw"]) is int and low <= f["goal_raw"] <= high
                        and type(f["moving"]) is bool and resolution > 0
                        and abs(abs(goal - p) - abs(f["goal_raw"] - raw) * resolution) <= resolution + 1e-8):
                    healthy.append(j)
            except (KeyError, TypeError, ValueError):
                pass
        return tuple(healthy)

    def _body_command_leads(self, observation):
        """保留一个已验证量化步；硬件Goal仍受原3单位与配置上限约束。"""
        configured = self.config.robot.max_relative_target
        normalized = observation.get("normalized_limits") or self._companion_mechanical_limits or {}
        result = {}
        for j in RECOVERY_BODY:
            cap = min(3., configured[j.removesuffix(".pos")] if isinstance(configured, dict) else configured)
            try:
                low, high = observation["raw_limits"][j]
                a, b = normalized[j]
                resolution = (b - a) / (high - low)
                result[j] = max(0., cap - resolution) if math.isfinite(resolution) and resolution > 0 else 0.
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                result[j] = 0.
        return result

    def _hold_body_with_power_proof(self, robot, observation, *, context, allowed=RECOVERY_BODY,
                                    refresh=False, probe=None):
        """仅串口owner调用；失败不盲写Goal，不声明未证实的保位。"""
        if refresh:
            try:
                observation = robot.read_body_feedback_observation(joints=RECOVERY_BODY, diagnostics=True)
            except Exception as exc:
                trace_event(LOGGER, "body_hold_skipped", reason_code="hardware_proof_unavailable", error_type=type(exc).__name__)
                return False, None
        healthy = self._body_powered_proof_axes(observation, time.monotonic())
        axes = tuple(j for j in allowed if j in healthy and (probe is None
                     or abs(observation["positions"][j] - probe.origin[j]) <= probe.max_lead + 1e-9))
        if not axes:
            trace_event(LOGGER, "body_hold_skipped", reason_code="torque_or_status_unverified")
            return False, None
        targets = {j: observation["positions"][j] for j in axes}
        accepted = False
        def before_write(fresh):
            nonlocal accepted
            with self._lock:
                now = time.monotonic()
                if (self._robot is not robot or self._epoch != context["epoch"]
                        or self._stop_sequence != context["stop_sequence"] or self._motion_stop.is_set()
                        or self._companion_session != context["companion_session"]
                        or self._companion_client != context["client_id"] or self._release_pending
                        or ("camera_session" in context and self._camera_session != context["camera_session"])
                        or ("target_id" in context and getattr(self._detection, "head_track_id", None) != context["target_id"])
                        or self._user_interaction_pending() or self._agent_plan is not None
                        or not self._lease_valid_locked(context["client_id"], now)
                        or not set(axes) <= set(self._body_powered_proof_axes(observation, now))
                        or any(abs(targets[j] - fresh[j]) > observation["motor_feedback"][j]["position_resolution"] + 1e-9 for j in axes)):
                    return False
                accepted = True
                return True
        sent, measured = robot.send_agent_targets(targets, axes, {}, before_write=before_write,
                                                   verify_calibrated_raw=True, raw_guard_joints=axes)
        if accepted:
            with self._lock:
                self._range_current = dict(measured)
                self._last_action.update({j: sent[j] for j in axes})
                # Only a Goal actually overwritten by this checked hold is no
                # longer outstanding. A skipped/off/unknown partner must keep
                # its earlier accepted Goal and endpoint supervision.
                for j in axes:
                    self._body_last_targets.pop(j, None)
                    self._body_last_nominal_targets.pop(j, None)
            trace_event(LOGGER, "body_held", epoch=context["epoch"], held_joints=axes,
                        skipped_joints=tuple(j for j in allowed if j not in axes), reason_code="fresh_powered_proof")
        else:
            trace_event(LOGGER, "body_hold_skipped", reason_code="control_or_feedback_changed")
        return accepted, measured if accepted else None

    def request_companion_body_recovery(self, *, client_id: str, expected_epoch: int):
        """显式请求一次响应检查；HTTP线程不读串口、不清停滞保护。"""
        with self._lock:
            if type(expected_epoch) is not int or expected_epoch != self._epoch:
                raise ControlError("控制状态已变化，请刷新后重新确认恢复请求。")
            if self._body_recovery_queued or self._body_recovery_context is not None:
                raise ControlError("肩肘恢复检查已排队或正在执行。")
            block = self._body_recovery_block_locked(time.monotonic(), client_id)
            if block:
                raise ControlError(block)
            self._body_recovery_queued = True
            self._body_recovery_status = {"state": "queued", "phase": "queued", "reason": "恢复请求已排入串口执行队列。"}
        try:
            return self.submit("companion_body_recovery", {"expected_epoch": expected_epoch},
                               client_id=client_id, timeout_s=5.0)
        except Exception:
            with self._lock:
                if self._body_recovery_queued:
                    self._body_recovery_queued = False
                    self._body_recovery_status = {"state": "cancelled", "phase": "cancelled", "reason": "恢复请求未开始，原停滞保护保留。"}
            raise

    def _begin_body_recovery(self, command):
        with self._send_lock, self._lock:
            if (command.submitted_epoch != self._epoch
                    or command.payload.get("expected_epoch") != self._epoch):
                raise ControlError("恢复请求已被新的控制操作取消。")
            block = self._body_recovery_block_locked(time.monotonic(), command.client_id)
            if block:
                raise ControlError(block)
            if self._body_recovery_context is not None:
                raise ControlError("恢复检查已经开始。")
            limits = self._companion_body_limits_locked()
            caps = self.config.robot.max_relative_target
            lead = min(3., *(caps[j.removesuffix(".pos")] if isinstance(caps, dict) else caps for j in RECOVERY_BODY))
            self._body_recovery = BodyRecovery({j: limits[j] for j in RECOVERY_BODY},
                max_lead=lead, max_step=min(.15, self.config.safety.max_step_per_cycle))
            self._body_recovery_queued = False
            self._body_recovery_context = {"client_id": command.client_id, "epoch": self._epoch,
                "stop_sequence": self._stop_sequence, "companion_session": self._companion_session,
                "camera_session": self._camera_session, "target_id": self._detection.head_track_id,
                "robot": self._robot, "started": False, "last_phase": None, "next_poll_at": 0.0}
            self._body_recovery_context.update(may_have_written=False, hold_allowed=False)
            self._body_recovery_status = {"state": "running", "phase": "awaiting_proof", "reason": "正在读取肩肘硬件状态，尚未解除保护。"}
            trace_event(LOGGER, "body_recovery_started", epoch=self._epoch,
                        companion_session=self._companion_session)
            return {"ok": True, "body_recovery": self._body_recovery_view_locked()}

    def _body_recovery_current_locked(self, context, now):
        if (self._body_recovery_context is not context or self._robot is not context["robot"]
                or self._epoch != context["epoch"] or self._stop_sequence != context["stop_sequence"]
                or self._companion_session != context["companion_session"]
                or self._camera_session != context["camera_session"]
                or getattr(self._detection, "head_track_id", None) != context["target_id"]):
            return "停止、会话或目标变化，恢复检查已取消。"
        return self._body_recovery_block_locked(now, context["client_id"])

    def _end_body_recovery_locked(self, reason, *, cancelled=False, hold=True):
        recovery, context = self._body_recovery, self._body_recovery_context
        same_owner = bool(context is not None and self._robot is context["robot"]
            and self._epoch == context["epoch"] and self._stop_sequence == context["stop_sequence"]
            and self._companion_session == context["companion_session"]
            and self._camera_session == context["camera_session"]
            and self._companion_client == context["client_id"] and not self._motion_stop.is_set()
            and not self._release_pending and self._lease_valid_locked(context["client_id"], time.monotonic()))
        if recovery is not None:
            recovery.cancel(reason) if cancelled else recovery.fail(reason)
            self._body_recovery_status = recovery.snapshot()
        else:
            self._body_recovery_status = {"state": "cancelled" if cancelled else "failed", "phase": "cancelled" if cancelled else "failed", "reason": reason}
        self._body_recovery_context = None
        self._body_recovery_queued = False
        # 只撤销自己的在途目标；保位前再读硬件，避免 Goal 自动使失能轴通电。
        if (hold and not cancelled and same_owner and context.get("may_have_written") and context.get("hold_allowed")
                and self._agent_plan is None and not self._agent_hold_pending):
            try:
                self._hold_body_with_power_proof(context["robot"], None, context=context, refresh=True, probe=recovery)
            except Exception as exc:
                trace_event(LOGGER, "body_hold_skipped", reason_code="hold_io_failed", error_type=type(exc).__name__)
        trace_event(LOGGER, "body_recovery_cancelled" if cancelled else "body_recovery_failed",
                    epoch=(context or {}).get("epoch", self._epoch), reason_code=reason)

    def _poll_body_recovery(self, now):
        """仅在原串口owner运行；每次读取和写入前后重验控制与场景。"""
        with self._send_lock:
            with self._lock:
                context = self._body_recovery_context
                if context is None:
                    return False
                block = self._body_recovery_current_locked(context, time.monotonic())
                if block:
                    self._end_body_recovery_locked(block, cancelled=True)
                    return True
                if now < context["next_poll_at"]:
                    return True
                context["next_poll_at"] = now + COMPANION_CONTROL_PERIOD_S
                context["hold_allowed"] = False
                recovery, robot = self._body_recovery, context["robot"]
            try:
                observation = robot.read_body_feedback_observation(joints=RECOVERY_BODY, diagnostics=True)
                with self._lock:
                    now = time.monotonic()
                    block = self._body_recovery_current_locked(context, now)
                    if block:
                        self._end_body_recovery_locked(block, cancelled=True)
                        return True
                    if not self._companion_pose_valid_locked(observation["positions"]):
                        self._end_body_recovery_locked("实测镜头或肩肘姿态超出原适用范围。")
                        return True
                    self._range_current = dict(observation["positions"])
                    if not context["started"]:
                        context["started"] = True
                        if not recovery.start(observation, now):
                            self._end_body_recovery_locked(recovery.reason)
                            return True
                        trace_event(LOGGER, "body_recovery_goalproof", epoch=context["epoch"],
                                    feedback=observation["motor_feedback"], diagnostics=observation["motor_diagnostics"])
                        self._body_recovery_status = recovery.snapshot()
                        return True
                    prior_proof_at = recovery.last_valid_proof_at
                    targets = recovery.update(observation, now)
                    context["hold_allowed"] = bool(recovery.last_valid_proof_at is not None
                        and (prior_proof_at is None or recovery.last_valid_proof_at > prior_proof_at)
                        and recovery.last_valid_proof_at == min(observation["motor_feedback"][j]["read_at"] for j in RECOVERY_BODY)
                        and set(self._body_powered_proof_axes(observation, now)) == set(RECOVERY_BODY))
                    self._body_recovery_status = recovery.snapshot()
                    if not recovery.active:
                        if recovery.state != "complete":
                            self._end_body_recovery_locked(recovery.reason)
                            return True
                        stalled = tuple(j for j in self._body_feedback.get("stalled_joints", ()) if j in recovery.verified_joints)
                        if not stalled:
                            raise ValueError("没有经硬件双向检查验证的停滞轴。")
                        self._body_monitor.acknowledge_recovery(stalled, verified_at=now)
                        self._body_feedback = self._body_monitor.update(now, {}, {}, active=False)
                        self._body_last_targets.clear()
                        self._body_last_nominal_targets.clear()
                        self._companion_motion = None
                        self._companion_last_tick = None
                        self._body_recovery_context = None
                        trace_event(LOGGER, "body_recovery_completed", epoch=self._epoch,
                                    verified_joints=stalled, measured=observation["positions"])
                        return True
                    if recovery.phase != context["last_phase"]:
                        context["last_phase"] = recovery.phase
                        trace_event(LOGGER, "body_recovery_progress", epoch=self._epoch,
                                    phase=recovery.phase, measured=observation["positions"])
                    if not targets:
                        return True
                    if not self._companion_capped_pose_valid_locked(observation["positions"], targets, RECOVERY_BODY, {}):
                        self._end_body_recovery_locked("恢复目标超出原镜头姿态或局部运动范围。")
                        return True
                accepted = False
                def before_write(fresh):
                    nonlocal accepted
                    with self._lock:
                        if self._body_recovery_current_locked(context, time.monotonic()):
                            return False
                        if any(not -.02 <= time.monotonic() - observation["motor_feedback"][j]["read_at"] <= .15
                               for j in RECOVERY_BODY):
                            return False
                        if not self._companion_capped_pose_valid_locked(fresh, targets, RECOVERY_BODY, {}):
                            return False
                        if any(abs(targets[j] - fresh[j]) > recovery._lead[j] + 1e-9 for j in RECOVERY_BODY):
                            return False
                        if recovery.phase == "holding" and any(abs(targets[j] - fresh[j])
                                > observation["motor_feedback"][j]["position_resolution"] + 1e-9 for j in RECOVERY_BODY):
                            return False
                        accepted = True
                        context["may_have_written"] = True
                        return True
                sent, _ = robot.send_agent_targets(targets, RECOVERY_BODY, {}, before_write=before_write,
                                                   verify_calibrated_raw=True, raw_guard_joints=ALL_JOINTS)
                with self._lock:
                    block = self._body_recovery_current_locked(context, time.monotonic())
                    if block or not accepted:
                        self._end_body_recovery_locked(block or "最终安全门拒绝恢复目标。", cancelled=bool(block))
                    elif not recovery.acknowledge_write(sent, completed_at=time.monotonic()):
                        self._end_body_recovery_locked(recovery.reason)
                    else:
                        self._last_action.update({j: sent[j] for j in RECOVERY_BODY})
                        self._body_recovery_status = recovery.snapshot()
            except Exception as exc:
                with self._lock:
                    self._end_body_recovery_locked(f"肩肘恢复检查失败：{exc}")
            return True

    def _poll_companion(self, now: float) -> None:
        try:
            if self._poll_body_recovery(now):
                return
            self._poll_companion_once(now)
        finally:
            with self._lock:
                if self._companion_motion is not None:
                    self._companion_motion.acknowledge_expression_write(accepted=False)
                self._log_companion_state_locked()

    def _poll_companion_once(self, now: float) -> None:
        with self._send_lock:
            with self._lock:
                if self._companion_motion is not None:
                    self._companion_motion.acknowledge_expression_write(accepted=False)
                client_id = self._companion_client
                if client_id is None or not self._lease_valid_locked(client_id, now):
                    return
                state, reason, center = self._companion_activity_view_locked(now)
                if self._companion_autonomous and self._gaze_mode_locked() == "horizontal":
                    visible = center is not None and state == "moving"
                    hand_priority = self._companion_hand_priority_locked(now)
                    can_issue = bool(
                        visible and abs(center[0] - 0.5) <= 0.12
                        and self._gaze_state in {"centered", "tracking"}
                        and self._visual_proximity.state == "SAFE" and self._companion_robot_available_locked()
                        and not self._agent_hold_pending and now >= self._companion_interaction_until
                    )
                    skill = self._companion_skills.choose(
                        now, target_id=getattr(self._detection, "head_track_id", None),
                        # Stability for large body motion must be continuously
                        # SAFE, not a single SAFE sample between SLOW frames.
                        eligible=visible and self._visual_proximity.state == "SAFE", hand_active=hand_priority,
                        can_issue=can_issue,
                    )
                    if skill is not None:
                        # Perception selects the cycle's character; it must not
                        # occupy the conversational executor or cancel hand control.
                        self._companion_expression_style = skill.category
                        LOGGER.info("companion expression selected | skill=%s style=%s", skill.skill_id, skill.category)
                if state == "moving" and self._maybe_start_agentic_skill_locked(now):
                    return
                if state in {"moving", "searching", "body_idle"} and not self._gaze_ready_locked():
                    state, reason = "gaze_required", self._gaze_status_locked()["reason"]
                track_id = getattr(self._detection, "head_track_id", None)
                if center is not None:
                    self._companion_search_at = None
                    if track_id != self._companion_track_id:
                        if not self._companion_autonomous:
                            self._companion_presence = None
                        if self._gaze_controller is not None:
                            self._gaze_controller.reset_feedback()
                        self._companion_track_id = track_id
                elif state == "searching":
                    if self._companion_search_at is None:
                        self._companion_search_at = now
                    if (not (self._companion_autonomous and self._gaze_mode_locked() == "horizontal")
                            and now - self._companion_search_at > COMPANION_SEARCH_DURATION_S):
                        state, reason = "search_timeout", "本轮找头已超时，保持当前位置。请让脸进入镜头或暂停后重新开始。"
                eligible = state in {"moving", "searching", "body_idle"}
                if not eligible:
                    # Hold immediately on a missing target, but a brief detector
                    # dropout need not restart the entire confirmation interval.
                    short_gap = (
                        state in {"waiting_face", "waiting_person"}
                        and self._companion_last_eligible_at is not None
                        and now - self._companion_last_eligible_at <= COMPANION_TARGET_GAP_S
                    )
                    if not short_gap:
                        self._companion_presence = None
                else:
                    self._companion_last_eligible_at = now
                    presence_key = "active" if self._companion_autonomous else state
                    if self._companion_presence is None or self._companion_presence[0] != presence_key:
                        self._companion_presence = (presence_key, now)
                    if now - self._companion_presence[1] < COMPANION_PRESENCE_CONFIRM_S:
                        state, reason = "checking_presence", "正在确认腕部相机中的目标。"
                    elif not self._companion_robot_available_locked() or self._agent_hold_pending:
                        state, reason = (("responding", "正在用小动作回应你，完成后继续看着你。")
                                         if self._agent_companion_skill_track is not None else
                                         ("waiting_motion", "正在等待当前真机动作结束。"))
                    elif now < self._companion_interaction_until:
                        state, reason = "cooldown", "正在等待对话动作，结束后继续陪伴。"
                if state == "moving" and center is not None and self._companion_motion is not None:
                    if self._companion_motion.blocked_reason:
                        reason += " " + self._companion_motion.blocked_reason
                    if self._companion_motion.gaze_limit_reason:
                        reason += " " + self._companion_motion.gaze_limit_reason
                self._companion_state, self._companion_reason = state, reason
                if state not in {"moving", "searching", "body_idle"}:
                    if self._gaze_state not in {"fault", "pose_changed", "uncalibrated"}:
                        self._gaze_state, self._gaze_reason = "holding", reason
                        if center is None:
                            self._gaze_error = None
                    self._stop_companion_motion_locked()
                    self._log_companion_activity_locked(
                        now, state=state,
                        cause=("user_priority" if self._user_interaction_pending() else "agent_busy")
                        if state == "waiting_motion" else None,
                    )
                    return
                last_tick = self._companion_last_tick
                motion = self._companion_motion
                face_only = self._gaze_mode_locked() == "horizontal"
                hand_interaction = face_only and self._companion_autonomous
                hand_open, hand_roll = ((self._companion_hand_channels_locked(now) if hand_interaction else
                                          (companion_hand_openness(self._detection), None) if not face_only else (None, None))
                                         if state == "moving" else (None, None))
                hand_label = getattr(self._detection, "hand_label", None)
                if (not hand_interaction and last_tick is not None and motion is not None
                        and motion.gripper_active and hand_open is None):
                    # Cancel the last powered goal on hand loss before resuming camera motion.
                    self._stop_companion_motion_locked()
                    return
                if last_tick is not None and (
                    self._motion_stop.is_set() or now - last_tick < COMPANION_CONTROL_PERIOD_S
                ):
                    return
                robot = self._robot
                epoch, stop_sequence = self._epoch, self._stop_sequence
                body_hold_context = {"epoch": epoch, "stop_sequence": stop_sequence,
                    "companion_session": self._companion_session, "client_id": client_id,
                    "camera_session": self._camera_session,
                    "target_id": getattr(self._detection, "head_track_id", None)}
                frame_at = self._companion_frame_at
                gaze_controller = self._gaze_controller
                amplitude = 0.6 if self._visual_proximity.state == "SLOW" else 1.0
                vertical_search = self._companion_allow_vertical_search
                dt = COMPANION_CONTROL_PERIOD_S if last_tick is None else now - last_tick
                if last_tick is None:
                    if (self._companion_last_probe_at is not None
                            and now - self._companion_last_probe_at < COMPANION_CONTROL_PERIOD_S):
                        return
                    self._companion_last_probe_at = now
                    self._motion_stop.clear()
                    self._companion_last_tick = now

            try:
                try:
                    observation = self._observe_gaze_positions(robot)
                except Exception:
                    with self._lock:
                        self._fail_gaze_read_locked()
                    LOGGER.exception("companion raw read failed")
                    return
                measured = dict(observation["positions"])
                with self._lock:
                    # Read I/O may outlive a capture or a control-state change.
                    # Consume one coherent newest face snapshot after the read.
                    now = time.monotonic()
                    if (self._motion_stop.is_set() or self._companion_client != client_id
                            or self._epoch != epoch or self._stop_sequence != stop_sequence
                            or self._robot is not robot or not self._lease_valid_locked(client_id, now)
                            or not self._companion_robot_available_locked() or self._agent_hold_pending):
                        self._reject_companion_write_locked("control_changed_during_read", "读取位置期间控制状态变化，已保持。")
                        return
                    fresh_state, fresh_reason, fresh_center = self._companion_activity_view_locked(now)
                    fresh_track = getattr(self._detection, "head_track_id", None)
                    if ((hand_interaction and fresh_state not in {"moving", "searching", "body_idle"})
                            or (not hand_interaction and (fresh_state != state
                                or (fresh_center is None) != (center is None) or fresh_track != track_id))):
                        self._reject_companion_write_locked("target_changed_during_read",
                                                            f"读取位置期间目标或画面变化，已保持：{fresh_reason}")
                        return
                    state, reason = fresh_state, fresh_reason
                    center, frame_at, track_id = fresh_center, self._companion_frame_at, fresh_track
                    planned_proximity = self._visual_proximity.state
                    self._vision_feedback.append(RobotSample(now, tuple(measured.items())))
                    # 只改变已授权水平搜索的初始方向。人体框和历史预测不充当跟脸目标。
                    search_high = None
                    hint = self._detection.search_hint_x
                    if (state == "searching" and face_only and self._companion_allow_search
                            and self._gaze_calibration is not None and self._detection.scene_count <= 1
                            and hint is not None and 0 <= hint <= 1 and abs(hint-.5) >= .06
                            and planned_proximity in {"SAFE", "SLOW"}):
                        slope = float(self._gaze_calibration.jacobian[0, 0])
                        if math.isfinite(slope) and slope:
                            search_high = (hint-.5) * slope < 0
                    amplitude = 0.6 if planned_proximity == "SLOW" else 1.0
                    if hand_interaction:
                        old_feedback_state = self._body_feedback["state"]
                        self._refresh_body_feedback_locked(now, measured, self._body_last_targets,
                            nominal_targets=self._body_last_nominal_targets or None)
                        if self._body_feedback["state"] != old_feedback_state:
                            trace_event(LOGGER, "body_feedback_changed", epoch=self._epoch,
                                        companion_session=self._companion_session, **self._body_feedback)
                        if self._body_feedback["state"] == "stalled" and old_feedback_state != "stalled":
                            self._body_hold_pending = True
                        self._capture_companion_body_reference_locked(observation, now, client_id)
                        if self._companion_client != client_id:
                            return
                    if hand_interaction:
                        hand_open, hand_roll = self._companion_hand_channels_locked(now)
                        hand_label = getattr(self._detection, "hand_label", None)
                    dt = COMPANION_CONTROL_PERIOD_S if last_tick is None else max(0.0, now - last_tick)
                if self._body_hold_pending:
                    # Cancel only the body's outstanding goals. No torque release,
                    # automatic retry, larger lead, or reset of a latched fault.
                    with self._lock:
                        if self._motion_stop.is_set() or self._stop_sequence != stop_sequence:
                            return
                        capture_fault = self._body_fault_diagnostics is None
                        fault_snapshot = copy.deepcopy(self._body_feedback)
                        fault_session = self._companion_session
                        fault_camera, fault_target = self._camera_session, getattr(self._detection, "head_track_id", None)
                        fault_targets = dict(self._body_last_targets)
                    body_observation = None
                    if self._body_hold_pending:
                        # Only the serial owner reads this once, before replacing
                        # the failed goals with a hold. Telemetry never authorizes
                        # another goal, clears the fault, or changes torque.
                        started_at = time.monotonic()
                        diagnostic = {"epoch": epoch, "companion_session": fault_session,
                                      "feedback": fault_snapshot, "last_sent_targets": fault_targets,
                                      "read_started_at": started_at, "read_error": None}
                        try:
                            reader = getattr(robot, "read_body_feedback_observation", None)
                            if not callable(reader):
                                raise RuntimeError("The adapter does not expose body hardware diagnostics.")
                            body_observation = reader(joints=("shoulder_lift.pos", "elbow_flex.pos"),
                                                      diagnostics=True)
                            for key in ("motor_feedback", "motor_diagnostics", "diagnostic_error"):
                                diagnostic[key] = copy.deepcopy(body_observation.get(key))
                            for key in ("positions", "raw_positions", "raw_limits"):
                                diagnostic[key] = {joint: body_observation.get(key, {}).get(joint)
                                                   for joint in ("shoulder_lift.pos", "elbow_flex.pos")}
                        except Exception as exc:
                            diagnostic["read_error"] = str(exc)
                        diagnostic["read_finished_at"] = time.monotonic()
                        with self._lock:
                            # Preserve evidence even if STOP arrived during the
                            # read; a new session must not inherit the snapshot.
                            if capture_fault and self._companion_session == fault_session and self._robot is robot:
                                self._body_fault_diagnostics = diagnostic
                        trace_event(LOGGER, "body_fault_diagnostics", **diagnostic)
                    with self._lock:
                        if (self._motion_stop.is_set() or self._stop_sequence != stop_sequence
                                or self._robot is not robot or self._epoch != epoch
                                or self._companion_session != fault_session or self._companion_client != client_id):
                            return
                    _, held = self._hold_body_with_power_proof(robot, body_observation,
                        context={"epoch": epoch, "stop_sequence": stop_sequence,
                                 "companion_session": fault_session, "client_id": client_id,
                                 "camera_session": fault_camera, "target_id": fault_target})
                    with self._lock:
                        self._body_hold_pending = False
                        if held is not None:
                            self._range_current = dict(held)
                    # Diagnostics and the hold may outlive the image/encoder
                    # snapshot above. Resume healthy channels on the next fresh
                    # cycle instead of computing another goal from that data.
                    return
                if last_tick is None:
                    if motion is None:
                        limits = self.companion_joint_limits()
                        expressive = face_only and self._companion_autonomous
                        excluded = getattr(self.config.robot, "agent_excluded_joints", ())
                        if expressive:
                            body_pair = ("shoulder_lift.pos", "elbow_flex.pos")
                            expressive = not any(joint in excluded for joint in body_pair)
                            body_limits = self._companion_body_limits_locked(require_entry=False)
                            for joint in body_pair:
                                low = max(limits[joint][0], body_limits[joint][0])
                                high = min(limits[joint][1], body_limits[joint][1])
                                if low >= high:
                                    expressive = False
                                else:
                                    limits[joint] = (low, high)
                        if hand_interaction:
                            hand_limits = self.agent_joint_limits()
                            for joint in ("wrist_roll.pos", "gripper.pos"):
                                if joint in excluded:
                                    limits.pop(joint, None)
                                    continue
                                low = max(limits[joint][0], hand_limits[joint][0])
                                high = min(limits[joint][1], hand_limits[joint][1])
                                if joint == "wrist_roll.pos":
                                    reference = self._gaze_calibration.reference_positions[joint]
                                    low, high = max(low, reference - 6.0), min(high, reference + 6.0)
                                if low >= high:
                                    limits.pop(joint, None)
                                else:
                                    limits[joint] = (low, high)
                        motion = CompanionMotion(
                            measured, limits,
                            gripper_open_is_high=self.config.mapping.signs["gripper.pos"] >= 0.0,
                            **({"face_only": True, "gaze_axes": ("shoulder_pan.pos",),
                                "expressive": expressive,
                                "require_expression_write_ack": True,
                                "feedback_tracking_compensation": bool(expressive),
                                 **({"continuous_expression": True} if expressive else {}),
                                "hand_interaction": hand_interaction,
                                "hand_roll_gain": self.config.mapping.gains["wrist_roll.pos"],
                                "hand_roll_sign": self.config.mapping.signs["wrist_roll.pos"]} if face_only else {}),
                        )
                    else:
                        motion.resume_from(measured)
                motion.measured_positions(measured)
                with self._lock:
                    active = tuple(motion.measured_positions(measured))
                    if hand_open is not None and not hand_interaction:
                        active += ("gripper.pos",)
                    if self._reject_gaze_observation_locked(observation, active):
                        return
                gaze_delta = None
                hand_only = False
                gaze_hold = state == "body_idle"
                previous_hand_axes = tuple(motion.hand_active_joints) if hand_interaction else ()
                if state == "moving" and center is not None:
                    if hand_interaction and motion.gaze_limit_reason:
                        # A saturated goal is not proof the motor arrived.
                        # Only an encoder already at the boundary may rest
                        # there without repeatedly testing visual convergence.
                        yaw_bounds = motion.gaze_bounds.get("shoulder_pan.pos")
                        raw_low, raw_high = observation["raw_limits"]["shoulder_pan.pos"]
                        resolution = 200.0 / (raw_high - raw_low)
                        if yaw_bounds and min(abs(measured["shoulder_pan.pos"] - bound)
                                              for bound in yaw_bounds) <= resolution + 1e-6:
                            gaze_controller.reset_feedback(clear_fault=False)
                    result = gaze_controller.update(center, measured, frame_at, now, track_id)
                    with self._lock:
                        self._gaze_error = result.error
                        self._gaze_fault_code = result.fault_code
                        self._gaze_state = {
                            "invalid": "pose_changed", "waiting_frame": "holding",
                            "observing_target": "holding",
                            "target_changed": "holding", "target_lost": "holding", "stale": "holding",
                        }.get(result.state, result.state)
                        self._gaze_reason = {
                            "invalid": "相机姿态或关节反馈超出标定适用范围，请暂停并重新标定。",
                            "fault": "纠偏后人脸偏差持续增大，已保持，请检查目标并重新标定。",
                            "waiting_frame": "等待新的人脸画面。",
                            "target_changed": "头部目标变化，正在重新确认。",
                            "target_lost": "头部丢失，保持镜头方向。",
                            "stale": "画面过期，保持镜头方向。",
                            "observing_target": "正在观察人脸变化，保持当前目标，暂不追加纠偏。",
                            "centered": "头部已在画面中央，持续保持注视。",
                            "tracking": "正在根据实测方向把头部保持在画面中央。",
                        }.get(result.state, result.reason)
                        if face_only and result.state in {"centered", "tracking"}:
                            self._gaze_reason = ("人脸已水平居中，持续左右跟随。" if result.state == "centered"
                                                 else "正在根据实测方向调整人脸的水平位置。")
                        if face_only and result.state == "observing_target":
                            if "within one second" in result.reason or "remains unverified" in result.reason:
                                self._gaze_fault_code = "target_observation_unresolved"
                                self._gaze_reason = "正在继续观察人脸与镜头的相对移动，暂不追加转向；稳定后会恢复跟脸。"
                            self._companion_state = "body_idle" if hand_interaction else "observing_target"
                            self._companion_reason = ("保持镜头方向复核人脸，肩肘继续安全摆动。" if hand_interaction
                                                      else self._gaze_reason)
                        if result.fault_code == "stalled":
                            self._gaze_reason = ("已请求纠偏，但关节实测位置持续未响应，已保持。请检查供电、负载和限位。"
                                                 if face_only else
                                                 "已请求纠偏，但关节实测位置持续未响应，已保持。请检查供电、负载和限位后重新标定。")
                        elif result.fault_code == "not_converging":
                            self._gaze_reason = ("关节已运动，但人脸偏差持续没有改善，已保持。请检查目标和镜头状态。"
                                                 if face_only else
                                                 "关节已运动，但人脸偏差持续没有改善，已保持。请检查目标和镜头方向后重新标定。")
                        self._companion_motion = motion
                        body_continues = bool(hand_interaction and result.state in {
                            "waiting_frame", "target_changed", "observing_target", "target_lost", "stale",
                        } and self._companion_body_scene_cause_locked(now) is None)
                        if result.state in {"fault", "invalid", "target_lost", "stale"} and not body_continues:
                            if (face_only and result.state == "fault"
                                    and result.fault_code in {"stalled", "not_converging"}):
                                self._pause_companion_soft_fault_locked(self._gaze_reason, result.fault_code)
                                return
                            self._companion_state, self._companion_reason = "gaze_required", self._gaze_reason
                            self._stop_companion_motion_locked()
                            if result.state in {"fault", "invalid"}:
                                self._save_gaze_calibration(None)
                            return
                    if body_continues:
                        gaze_hold = True
                    elif result.state in {"waiting_frame", "target_changed"}:
                        # Do not integrate repeated camera frames or advance body motion.
                        return
                    if face_only and result.state == "observing_target" and not body_continues:
                        # A direction recheck holds camera/body targets, but an
                        # independently valid hand can still respond locally.
                        if not hand_interaction:
                            return
                        hand_only = True
                    gaze_delta = ((0.0, 0.0) if gaze_hold else
                                  (result.delta[0], 0.0) if face_only else result.delta)
                if state == "searching" and not motion.can_search(vertical=vertical_search):
                    with self._lock:
                        self._companion_motion = motion
                        self._companion_state = "search_blocked"
                        self._companion_reason = motion.blocked_reason
                        # No search goal was issued. In particular, don't write a
                        # powered hold to a base already outside its safe limits.
                        self._companion_last_tick = None
                        self._motion_stop.set()
                    return
                body_axis_leads = self._body_command_leads(observation) if hand_interaction else {}
                if hand_only:
                    if hand_open is None and hand_roll is None and not motion.hand_active_joints:
                        return
                    targets = motion.hand_targets(
                        dt, measured_positions=measured, hand_open=hand_open, hand_roll=hand_roll,
                        amplitude=amplitude, max_step=self.config.safety.max_step_per_cycle,
                    )
                else:
                    if hand_interaction:
                        with self._lock:
                            decision = self._active_agentic_decision_locked(now)
                        if decision is not None:
                            motion.set_behavior(decision["behavior"], intensity=decision["intensity"])
                        else:
                            # Expired/revoked semantics must not remain executable.
                            motion.set_behavior("attend", intensity=1.0)
                            motion.set_expression_style(self._companion_expression_style)
                    body_lead = min(body_axis_leads.values()) if body_axis_leads else 3.0
                    if hand_interaction:
                        relative_caps = self.config.robot.max_relative_target
                        for joint in ("shoulder_lift.pos", "elbow_flex.pos"):
                            cap = relative_caps[joint.removesuffix(".pos")] if isinstance(relative_caps, dict) else relative_caps
                            body_lead = min(body_lead, cap)
                    targets = motion.step(
                        dt, face_target=None if gaze_hold else center, amplitude=amplitude, search=state == "searching",
                        search_vertical=vertical_search,
                        **({"search_high": search_high} if search_high is not None else {}),
                        max_step=self.config.safety.max_step_per_cycle, hand_open=hand_open,
                        gaze_delta=gaze_delta,
                        **({"measured_positions": measured, "max_command_lead": _horizontal_gaze_lead(observation),
                            "hand_roll": hand_roll,
                             "expression_active": (body_lead > 0 and self._companion_body_reference is not None
                                                    and not self._companion_body_faulted_locked()),
                             "expression_command_lead": max(1e-9, body_lead),
                            "hand_priority_active": (self._companion_body_reference is None
                                                     or self._companion_hand_priority_locked(now))
                            if hand_interaction else None} if face_only else {}),
                    )
                    if hand_interaction and gaze_hold and motion.tracks_yaw and "shoulder_pan.pos" not in targets:
                        # A disabled body pair uses the legacy hand preset;
                        # explicitly hold yaw while attention is being checked.
                        targets["shoulder_pan.pos"] = measured["shoulder_pan.pos"]
                with self._lock:
                    blocked = self._agent_fault_excluded_joints_locked()
                    targets = {j: value for j, value in targets.items() if j not in blocked}
                if not targets:
                    with self._lock:
                        self._companion_motion = motion
                        self._companion_state = "range_blocked"
                        self._companion_reason = motion.blocked_reason or "当前没有可安全执行的陪伴关节。"
                        self._companion_last_tick = None
                        self._motion_stop.set()
                    return

                body_joints = tuple(joint for joint in ("shoulder_lift.pos", "elbow_flex.pos") if joint in targets)
                body_filtered = bool(hand_interaction and self._companion_body_reference is not None and body_joints
                                     and (not self._companion_pose_valid_locked(measured)
                                          or not self._companion_capped_pose_valid_locked(
                                              measured, targets, tuple(targets), {})))
                if hand_interaction and (self._companion_body_reference is None or body_filtered
                                         or self._companion_body_faulted_locked()):
                    for joint in body_joints:
                        targets.pop(joint, None)
                if body_filtered and self._companion_write_rejection != "body_pose_margin":
                    # Local body exhaustion does not disable valid yaw/hand
                    # control. Cancel its old goals once, without recentering.
                    _, held = self._hold_body_with_power_proof(robot, None, context=body_hold_context,
                                                               allowed=body_joints, refresh=True)
                    with self._lock:
                        if held is not None:
                            self._range_current = dict(held)
                        self._companion_write_rejection = "body_pose_margin"
                        if not self._body_last_targets:
                            self._refresh_body_feedback_locked(time.monotonic(), {}, {}, active=False)
                    LOGGER.info("companion body hold checked | cause=pose_margin accepted=%s", held is not None)

                relative_limits = self.config.robot.max_relative_target

                def lead_limit(joint: str) -> float:
                    if joint in body_axis_leads:
                        return body_axis_leads[joint]
                    cap = (GAZE_CALIBRATION_FEEDBACK_LIMIT if joint in {"shoulder_pan.pos", "wrist_roll.pos"}
                           else 8.0 if joint == "gripper.pos" else 3.0 if hand_interaction else 0.75)
                    configured = (relative_limits[joint.removesuffix(".pos")]
                                  if isinstance(relative_limits, dict) else relative_limits)
                    return min(cap, configured)

                if hand_interaction:
                    for joint in set(targets) & {"wrist_roll.pos", "gripper.pos"}:
                        cap = lead_limit(joint)
                        targets[joint] = max(measured[joint] - cap, min(measured[joint] + cap, targets[joint]))
                        if joint == "wrist_roll.pos" and hand_roll is not None:
                            # Keep encoder/geometry validation at the original
                            # +/-6, but leave room for normal feedback settling.
                            reference = self._gaze_calibration.reference_positions[joint]
                            target = max(reference - 5.5, min(reference + 5.5, targets[joint]))
                            if abs(target - measured[joint]) > cap:
                                # The existing inset goal can settle without a
                                # new target that violates the feedback lead cap.
                                del targets[joint]
                            else:
                                targets[joint] = target
                    if not targets:
                        return
                hand_hold_joints = ()
                body_hold_joints = ()
                write_accepted = False

                def before_write(observed: dict[str, float]) -> bool:
                    nonlocal hand_hold_joints, body_hold_joints, write_accepted
                    with self._lock:
                        fresh_now = time.monotonic()
                        fresh_state, _, fresh_center = self._companion_activity_view_locked(fresh_now)
                        cause, detail = "", ""
                        if (self._motion_stop.is_set() or self._companion_client != client_id
                                or self._epoch != epoch or self._stop_sequence != stop_sequence
                                or self._robot is not robot or not self._lease_valid_locked(client_id, fresh_now)
                                or not self._companion_robot_available_locked()):
                            cause, detail = "control_changed_before_write", "写入前控制权、停止请求或机械臂状态变化，已保持。"
                        elif set(targets) & self._agent_fault_excluded_joints_locked():
                            cause, detail = "body_feedback_hold", "本次目标包含已暂停关节，写入前已保持。"
                        elif (not hand_interaction and (fresh_state != state
                              or (fresh_center is None) != (center is None))):
                            cause, detail = "target_state_changed", "写入前人脸、距离或画面状态变化，已保持。"
                        elif hand_interaction and fresh_state not in {"moving", "searching", "body_idle"}:
                            cause, detail = self._companion_body_scene_cause_locked(fresh_now) or "target_state_changed", "写入前安全画面状态变化，已保持。"
                        elif hand_interaction and planned_proximity == "SAFE" and self._visual_proximity.state == "SLOW":
                            cause, detail = "proximity_profile_changed", "距离变近，保持后按慢速小幅重新计算。"
                        elif not self._gaze_ready_locked():
                            cause, detail = "gaze_not_ready", "注视标定当前不可用，已保持。"
                        elif ((center is not None or face_only)
                              and (frame_at is None or not -0.02 <= fresh_now - frame_at <= 0.25)):
                            cause, detail = "used_frame_stale", "本次计算使用的画面已过期，未发送目标。"
                        elif (not gaze_hold and center is not None
                              and (getattr(self._detection, "head_track_id", None) != track_id
                                   or fresh_center is None)):
                            cause, detail = "target_identity_changed", "写入前人脸目标发生变化，已保持。"
                        elif (not hand_interaction and "gripper.pos" in targets
                              and companion_hand_openness(self._detection) is None):
                            cause, detail = "hand_lost", "手势目标消失，已保持。"
                        if cause:
                            self._reject_companion_write_locked(cause, detail)
                            return False
                        if hand_interaction and not self._companion_positions_in_limits(
                                observed, self._companion_gaze_pose_limits_locked()):
                            self._reject_companion_write_locked(
                                "gaze_pose_margin", "当前姿态超出原跟脸设置适用范围，请暂停并重新设置左右跟脸。")
                            return False
                        if (hand_interaction and set(targets) & {"shoulder_lift.pos", "elbow_flex.pos"}
                                and (not self._companion_pose_valid_locked(observed)
                                     or not self._companion_capped_pose_valid_locked(
                                         observed, targets, tuple(targets), {}))):
                            body_hold_joints = tuple(joint for joint in body_joints if joint in targets)
                            self._companion_write_rejection = "body_pose_margin"
                            LOGGER.info("companion body held | cause=pose_margin stage=before_write")
                            return False
                        motion.measured_positions(observed)
                        if hand_interaction:
                            fresh_open, fresh_roll = self._companion_hand_channels_locked(fresh_now)
                            label_changed = getattr(self._detection, "hand_label", None) != hand_label
                            if label_changed:
                                fresh_open, fresh_roll = None, None
                            hand_hold_joints = tuple(
                                joint for joint, original, fresh in (
                                    ("gripper.pos", hand_open, fresh_open),
                                    ("wrist_roll.pos", hand_roll, fresh_roll),
                                ) if joint in targets and fresh is None
                                and (original is not None or joint in previous_hand_axes or label_changed)
                            )
                            if hand_hold_joints:
                                # The adapter snapshots goals before this gate.
                                # Reject this write and separately seed only the
                                # lost hand axes from raw encoders; mutating the
                                # input targets here would not change its goals.
                                return False

                        if face_only and (not set(targets) <= set(motion.active_joints)
                                or "wrist_flex.pos" in targets
                                or (not hand_only and "shoulder_pan.pos" not in targets
                                    and "shoulder_pan.pos" not in self._agent_fault_excluded_joints_locked())
                                or (hand_only and not set(targets) <= {"wrist_roll.pos", "gripper.pos"})
                                or any(abs(target - observed[joint]) > lead_limit(joint)
                                       for joint, target in targets.items())):
                            self._reject_companion_write_locked(
                                "horizontal_feedback_limit", "陪伴目标与实测位置偏差超出允许值，已保持。")
                            return False
                        # Recheck the quantization reserve against the fresh
                        # write-time position, not only the planning sample.
                        if (face_only and "shoulder_pan.pos" in targets
                                and abs(targets["shoulder_pan.pos"] - observed["shoulder_pan.pos"])
                                > _horizontal_gaze_lead(observation) + 1e-9):
                            lead = _horizontal_gaze_lead(observation)
                            LOGGER.warning(
                                "companion second-read quantum margin rejected | current=%.6f target=%.6f "
                                "diff=%.6f command_limit=%.6f hard_limit=%.6f",
                                observed["shoulder_pan.pos"], targets["shoulder_pan.pos"],
                                abs(targets["shoulder_pan.pos"] - observed["shoulder_pan.pos"]), lead,
                                GAZE_CALIBRATION_FEEDBACK_LIMIT,
                            )
                            self._reject_companion_write_locked(
                                "horizontal_quantum_margin", "写入前的新反馈已耗尽底座编码器量化余量，目标未发送，已保持。")
                            return False
                        if "gripper.pos" in targets:
                            motion.validate_gripper_position(observed.get("gripper.pos"))
                        self._companion_write_rejection = "body_pose_margin" if body_filtered else None
                        write_accepted = True
                        return True

                sent, observed = robot.send_agent_targets(
                    targets, tuple(targets), {}, before_write=before_write, verify_calibrated_raw=True,
                )
                motion.acknowledge_expression_write(accepted=write_accepted,
                                                   sent_targets=sent if write_accepted else None)
                if hand_hold_joints or body_hold_joints:
                    # A Goal may switch an STS3215 back on. Body pose drift is
                    # not proof of power: keep hand holds separate and verify
                    # each body axis before replacing its outstanding goal.
                    held = None
                    if body_hold_joints:
                        _, held = self._hold_body_with_power_proof(robot, None, context=body_hold_context,
                            allowed=body_hold_joints, refresh=True)
                    if hand_hold_joints:
                        with self._lock:
                            hand_hold_joints = tuple(j for j in hand_hold_joints
                                if j not in self._agent_fault_excluded_joints_locked())
                        if hand_hold_joints:
                            held = robot.hold_raw_current(joints=hand_hold_joints)
                            motion.hand_targets(0.0, measured_positions=held)
                    with self._lock:
                        if held is not None:
                            self._range_current = dict(held)
                        if body_hold_joints and not self._body_last_targets:
                            self._refresh_body_feedback_locked(time.monotonic(), {}, {}, active=False)
                        if hand_hold_joints:
                            self._last_action.update({joint: held[joint] for joint in hand_hold_joints})
                        self._companion_last_tick = now
                    return
                if not write_accepted:
                    # The adapter returns observations even when the final gate
                    # rejects a write. Never report those as sent commands.
                    return
                with self._lock:
                    if self._companion_last_tick is None:
                        return
                    written_body = {
                        joint: sent[joint] for joint in ("shoulder_lift.pos", "elbow_flex.pos")
                        if joint in targets and joint in sent
                    }
                    self._body_last_targets.update(written_body)
                    # Only this successful SDK write may commit a nominal
                    # reference. A filtered/clamped/rejected body proposal does
                    # not describe the goal the hardware was actually given.
                    trajectory = motion.trajectory_feedback
                    nominal = trajectory.get("nominal_targets", {})
                    for joint in written_body:
                        self._body_last_nominal_targets.pop(joint, None)
                    if (motion.feedback_tracking_compensation and trajectory.get("write_accepted") is True
                        and trajectory.get("waiting_reason") == "endpoint_feedback"
                        and set(written_body) == set(RECOVERY_BODY)
                        and all(joint in nominal for joint in RECOVERY_BODY)):
                        self._body_last_nominal_targets.update({joint: nominal[joint] for joint in written_body})
                    self._companion_motion = motion
                    self._companion_last_tick = now
                    if center is not None and motion.gaze_limit_reason and not hand_only:
                        if hand_interaction:
                            self._gaze_state, self._gaze_reason = "holding", motion.gaze_limit_reason
                            self._companion_reason = "镜头转向目标已到本轮范围边界，身体继续安全摆动。"
                        elif face_only:
                            self._pause_companion_at_relative_limit_locked(motion.gaze_limit_reason)
                        else:
                            self._gaze_state, self._gaze_reason = "fault", motion.gaze_limit_reason
                            self._companion_reason = motion.gaze_limit_reason
                            self._stop_companion_motion_locked()
                            self._save_gaze_calibration(None)
                    self._last_action = dict(sent)
                    self._range_current = dict(observed)
                    self._last_send_time = now
                    self._log_companion_activity_locked(now, state=self._companion_state,
                                                       active_joints=tuple(targets),
                                                       cause="body_pose_margin" if body_filtered else None,
                                                       targets=sent)
            except CalibrationRangeError as exc:
                with self._lock:
                    self._reject_gaze_observation_locked(exc.observation, exc.joints)
                LOGGER.warning("companion write refused outside calibration | joints=%s", exc.joints)
            except CompanionRangeError as exc:
                with self._lock:
                    # Cancel the outstanding goal, then re-read encoders before
                    # selecting safe axes. Keep the user's companion session on.
                    if face_only:
                        self._pause_companion_at_relative_limit_locked(str(exc))
                    else:
                        self._stop_companion_motion_locked(reset=True)
                        self._companion_state = "range_blocked"
                        self._companion_reason = f"{exc} 正在暂停该轴并继续其他安全关节。"
                LOGGER.warning("companion axis paused at range boundary | %s", exc)
            except (ControlError, ValueError) as exc:
                with self._lock:
                    self._disable_companion_locked(f"陪伴动作已停止：{exc}")
                LOGGER.warning("companion motion rejected | %s", exc)
            except Exception as exc:
                self.disarm("companion servo I/O failed")
                with self._lock:
                    self._robot_state = "FAULT"
                    self._error = f"陪伴动作发送失败：{exc}"
                    self._companion_reason = self._error
                LOGGER.exception("companion servo I/O failed")

    def connect_camera(self, name: str, *, client_id: str) -> dict[str, Any]:
        name = name.strip()
        with self._frame_condition:
            if self._shutdown.is_set() or self._thread is None or not self._thread.is_alive():
                raise ControlError("本地控制服务尚未就绪。")
            if not self._lease_valid_locked(client_id, time.monotonic()):
                raise ControlError("请先取得网页控制权，再连接相机。")
            if self._vision_thread is not None:
                raise ControlError("请先断开当前相机，并等待设备释放。")
            stop = threading.Event()
            self._vision_stop = stop
            self._camera_owner = client_id
            self._camera_session += 1
            self._camera_name = name or f"默认相机（编号 {self.config.camera.index}）"
            self._preview_state = "STARTING"
            self._preview_error = None
            self._clear_camera_tracking_locked("camera connecting")
            self._vision_thread = threading.Thread(
                target=self._vision_loop, args=(name, stop), name="so101-optional-vision", daemon=True,
            )
            self._vision_thread.start()
            return self._camera_status_locked()

    def disconnect_camera(self, *, expired_owner: str | None = None) -> dict[str, Any]:
        with self._send_lock, self._frame_condition:
            if expired_owner is not None and (
                expired_owner != self._camera_owner or self._lease_valid_locked(expired_owner, time.monotonic())
            ):
                return self._camera_status_locked()
            if self._vision_stop is not None:
                self._vision_stop.set()
            keep_preparing = bool(self._gaze_preparing and expired_owner is None
                                  and self._camera_owner == self._gaze_client
                                  and self._lease_valid_locked(self._gaze_client, time.monotonic()))
            self._camera_owner = None
            if keep_preparing:
                self._gaze_prepare_sample = None
                self._set_gaze_preparation_phase_locked(
                    "waiting_camera", "先连接腕部相机。", cause="camera_not_ready",
                )
            else:
                self._cancel_gaze_locked("相机已断开，注视标定已停止。")
            if self._companion_client is not None:
                self._disable_companion_locked("腕部相机已断开，陪伴模式已关闭。")
            if self._armed:
                self.disarm("相机已断开，人体跟随已停止。")
            self._clear_camera_tracking_locked("camera disconnected")
            self._preview_state = "STOPPING" if self._vision_thread is not None else "STOPPED"
            self._preview_error = None
            if self._preview_state == "STOPPED":
                self._camera_name = None
            return self._camera_status_locked()

    def _clear_camera_tracking_locked(self, reason: str) -> None:
        if self._gaze_preparing:
            self._gaze_prepare_sample = None
        self._preview_jpeg = self._latest_jpeg = None
        self._vision_frame = None
        self._vision_feedback.clear()
        self._local_names = LocalNames()
        self._last_frame_time = None
        self._companion_frame_at = None
        self._companion_processed_at = None
        self._detection = PoseDetection(None, (), 0, reason)
        self._latest_features = None
        self._latest_valid_features = frozenset()
        self._feature_last_seen = dict.fromkeys(CONTROL_FEATURES)
        self._last_pose_time = None
        self._last_center_x = None
        self._valid_streak = 0
        self._visual_proximity = VisualProximity("UNKNOWN", reason)
        self._visual_proximity_time = None
        self._last_safe_visual_time = None
        self._neutral = None
        self._clear_neutral_samples_locked()
        self._collecting_neutral = False
        self._neutral_started_at = None
        self._neutral_last_features = None
        self._neutral_collection_error = None
        self._frame_condition.notify_all()

    def _open_camera(self, name: str):
        import cv2

        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        index = camera_index_by_name(name) if name else self.config.camera.index
        camera = cv2.VideoCapture(index, backend)
        try:
            if not camera.isOpened():
                raise RuntimeError(f"无法打开相机「{name or index}」。请检查设备连接和占用情况。")
            if name and camera_index_by_name(name) != index:
                raise RuntimeError("连接期间相机列表发生变化，请重新连接。")
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.camera.width)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.camera.height)
            camera.set(cv2.CAP_PROP_FPS, self.config.camera.fps)
        except Exception:
            camera.release()
            raise
        return camera

    def _process_commands(self, limit: int = 4) -> None:
        for _ in range(limit):
            try:
                command = self._commands.get_nowait()
            except queue.Empty:
                return
            try:
                with command.state_lock:
                    if command.cancelled:
                        raise ControlError("Command was cancelled before execution.")
                    command.started = True
                trace_event(LOGGER, "command_started", command=command.name, epoch=command.submitted_epoch)
                LOGGER.info("command started | name=%s", command.name)
                if command.name == "shutdown":
                    command.result = {"ok": True}
                else:
                    self._authorize_command(command)
                    command.result = self._execute_command(command)
                trace_event(LOGGER, "command_completed", command=command.name, epoch=self._epoch)
                LOGGER.info("command completed | name=%s", command.name)
            except Exception as exc:
                command.error = str(exc)
                trace_event(LOGGER, "command_rejected", command=command.name, epoch=self._epoch,
                            reason_code=type(exc).__name__)
                LOGGER.exception("command failed | name=%s | error=%s", command.name, exc)
            finally:
                if command.name == "disconnect":
                    with self._lock:
                        self._release_pending = False
                command.event.set()
                self._commands.task_done()

    def _authorize_command(self, command: ControlCommand) -> None:
        now = time.monotonic()
        with self._lock:
            owns_lease = self._lease_valid_locked(command.client_id, now)
            current_epoch = self._epoch
        if not owns_lease:
            raise ControlError("The browser control lease expired before the command ran.")
        if command.name in {
            "arm",
            "agent_plan_start",
            "companion_body_recovery",
            "start_safe_range",
            "start_base_calibration",
            "start_base_range",
            "teach_calibration_start",
            "teach_recording_start",
        } and command.submitted_epoch != current_epoch:
            action = {
                "arm": "ARM",
                "agent_plan_start": "Agent motion",
                "companion_body_recovery": "Body recovery",
                "start_safe_range": "Safe-range start",
                "start_base_calibration": "Base-calibration start",
                "start_base_range": "Base-range start",
                "teach_calibration_start": "Leader calibration",
                "teach_recording_start": "Teach recording",
            }[command.name]
            raise ControlError(f"{action} was cancelled by a newer STOP/DISARM action.")

    def _lease_valid_locked(self, client_id: str | None, now: float) -> bool:
        return bool(
            client_id
            and self._operator_client == client_id
            and now - self._operator_heartbeat <= self.lease_timeout_s
        )

    def _execute_command(self, command: ControlCommand) -> dict[str, Any]:
        name = command.name
        payload = command.payload
        if name == "companion_body_recovery":
            return self._begin_body_recovery(command)
        preparing_connect = (self._gaze_preparing and name == "connect"
                             and command.client_id == self._gaze_client)
        if self._gaze_client is not None and name not in {"disconnect", "shutdown"} and not preparing_connect:
            raise ControlError("正在进行注视方向标定，请先取消或停止，再执行其他真机操作。")
        if name == "arm" and self._companion_client is not None:
            # Reject incomplete setup before disarming the current companion.
            with self._lock:
                if self._collecting_neutral or self._neutral is None:
                    raise ControlError("请先在人体跟随页采集中立姿势，再启动人体跟随。当前陪伴模式已保留。")
                if self._safe_profile is None or self._robot is None or not self._robot.connected:
                    raise ControlError("请先连接从臂并检查安全范围。当前陪伴模式已保留。")
                if (self._preview_state != "RUNNING" or self._latest_features is None
                        or self._last_pose_time is None
                        or time.monotonic() - self._last_pose_time > self.config.safety.tracking_timeout_s
                        or self._valid_streak < self.config.safety.valid_frames_before_arm):
                    raise ControlError("人体姿势还不稳定，请让手臂入镜后重试。当前陪伴模式已保留。")
        if (self._companion_client is not None and name in {
            "arm", "collect_neutral", "start_base_calibration", "capture_fixed",
            "start_safe_range", "teach_calibration_start", "teach_recording_start",
        }):
            with self._send_lock, self._lock:
                self._disable_companion_locked("其他真机操作已接管，陪伴模式已关闭。")
            self._hold_agent_if_pending()
        if name.startswith("teach_"):
            return self._execute_teach_command(command)
        if self._teach.active and name in {
            "connect", "start_base_calibration", "capture_fixed", "start_safe_range",
            "collect_neutral", "arm", "agent_plan_start",
        }:
            raise ControlError("请先结束主臂校准或示教录制。")
        if name == "connect":
            return self._connect_robot(
                str(payload.get("confirmation", "")), client_id=command.client_id,
                port=payload.get("port"),
            )
        if name == "disconnect":
            return self._disconnect_robot(
                str(payload.get("confirmation", "")), client_id=command.client_id
            )
        if name == "collect_neutral":
            return self._start_neutral_collection()
        if name == "start_base_calibration":
            return self._start_base_calibration(
                str(payload.get("confirmation", "")),
                client_id=command.client_id,
                submitted_epoch=command.submitted_epoch,
                port=payload.get("port"),
            )
        if name == "capture_base_middle":
            return self._capture_base_middle(str(payload.get("confirmation", "")))
        if name == "start_base_range":
            return self._start_base_range(
                str(payload.get("confirmation", "")),
                client_id=command.client_id,
                submitted_epoch=command.submitted_epoch,
            )
        if name == "finish_base_calibration":
            return self._finish_base_calibration(str(payload.get("confirmation", "")))
        if name == "cancel_base_calibration":
            return self._cancel_base_calibration("operator cancelled base calibration")
        if name == "capture_fixed":
            return self._capture_fixed_positions(str(payload.get("confirmation", "")))
        if name == "start_safe_range":
            return self._start_safe_range(
                str(payload.get("confirmation", "")),
                client_id=command.client_id,
                submitted_epoch=command.submitted_epoch,
            )
        if name == "finish_safe_range":
            return self._finish_safe_range(str(payload.get("confirmation", "")))
        if name == "cancel_safe_range":
            return self._cancel_safe_range("operator cancelled safe-range capture")
        if name == "arm":
            return self._arm(
                str(payload.get("confirmation", "")),
                client_id=command.client_id,
                submitted_epoch=command.submitted_epoch,
            )
        if name == "agent_plan_start":
            return self._start_agent_plan(
                payload.get("actions"),
                client_id=command.client_id,
                submitted_epoch=command.submitted_epoch,
                speech_duration_s=payload.get("speech_duration_s"),
                media_duration_s=payload.get("media_duration_s"),
                playback_rate=payload.get("playback_rate", 1.0),
                semantic_actions=payload.get("semantic_actions"),
                source_indices=payload.get("source_indices"),
            )
        if name == "agent_interrupt_hold":
            self._hold_agent_if_pending()
            return {"ok": True, "message": "Interrupted motion held at measured pose."}
        if name == "agent_plan_cancel":
            return self._cancel_agent_plan("operator cancelled Agent motion")
        raise ControlError(f"Unknown control command: {name}")

    @staticmethod
    def _serial_port(value: Any) -> str:
        if isinstance(value, str):
            port = value.strip()
            if re.fullmatch(r"COM[1-9][0-9]{0,3}", port, re.IGNORECASE):
                return port.upper()
            if os.name != "nt" and re.fullmatch(r"/dev/[A-Za-z0-9_./:-]+", port):
                if Path(port).resolve().is_relative_to("/dev"):
                    return port
        raise ControlError("请输入有效串口，例如 COM4。")

    def _select_follower_port(self, value: Any) -> None:
        if value is not None:
            port = self._serial_port(value)
            self.config = replace(self.config, robot=replace(self.config.robot, port=port))

    def teach_status(self) -> dict[str, Any]:
        with self._send_lock, self._lock:
            adapter = self._robot
            status = self._teach.status()
            ranges = adapter.calibration_ranges() if adapter is not None else {}
            if not ranges and self._base_calibration_state == "COMPLETE":
                ranges = {
                    f"{motor}.pos": (low, self._base_calibration_maxes[motor])
                    for motor, low in self._base_calibration_mins.items()
                }
            return {
                **status,
                "robot_allowed": self.robot_allowed,
                "follower_port": self.config.robot.port,
                "follower_connected": bool(adapter is not None and adapter.connected),
                "follower_calibrating": self._base_calibration is not None,
                "follower_limits": self.agent_joint_limits(),
                "follower_calibration_ranges": ranges,
                "error": self._teach_error or status.get("error"),
            }

    def _execute_teach_command(self, command: ControlCommand) -> dict[str, Any]:
        if not self.robot_allowed:
            raise ControlError("预览模式可以编辑和回放动作。请用真机模式启动服务后再进行示教录制。")
        name, payload = command.name, command.payload
        with self._send_lock:
            if name in {"teach_calibration_middle", "teach_calibration_range", "teach_calibration_save"} and self._teach_client != command.client_id:
                raise ControlError("主臂校准会话已失效，请重新开始。")
            if name == "teach_recording_stop":
                return {"ok": True, "recording": self._stop_teach_recording()}
            if name == "teach_calibration_cancel":
                if self._teach.recording:
                    raise ControlError("正在示教录制，请点击结束录制。")
                self._teach.cancel()
            elif name == "teach_calibration_middle":
                self._teach.capture_middle()
            elif name == "teach_calibration_range":
                self._teach.start_range()
            elif name == "teach_calibration_save":
                self._teach.save_calibration()
            elif name in {"teach_calibration_start", "teach_recording_start"}:
                port = self._serial_port(payload.get("port"))
                sync = payload.get("sync", False) if name == "teach_recording_start" else False
                if type(sync) is not bool:
                    raise ControlError("录制模式无效。")
                with self._lock:
                    if self._armed or self._agent_plan is not None or self._agent_hold_pending:
                        raise ControlError("请先停止当前的机械臂动作。")
                    if self._base_calibration is not None or self._range_state != "IDLE" or self._release_pending:
                        raise ControlError("请先结束从臂校准或断开操作。")
                    if self._robot is not None and port.casefold() == self.config.robot.port.casefold():
                        raise ControlError("主臂和已连接的从臂使用了相同串口，请核对两台设备的端口。")
                    if self._teach.active:
                        raise ControlError("请先结束当前主臂操作。")
                    robot = self._robot
                    if sync and (robot is None or not robot.connected or self._robot_state != "CONNECTED_DISARMED"):
                        raise ControlError("请先连接从臂，再开启同步录制。")
                    if sync and "follower_port" in payload and self._serial_port(payload["follower_port"]) != self.config.robot.port:
                        raise ControlError("从臂串口与已连接设备不同，请先核对连接。")
                    if sync and (self._safe_profile is None or self._error is not None):
                        raise ControlError("同步录制需要从臂安全范围就绪，并且没有连接故障。")
                    if sync and payload.get("mapping_confirmed") is not True:
                        raise ControlError("请先确认六轴对应关系、旋转方向和夹爪开合方向。")
                if name == "teach_calibration_start":
                    self._teach.start_calibration(port)
                    self._teach_client = command.client_id
                else:
                    metadata = (action_metadata(payload.get("name"), payload.get("description", ""))
                                if "name" in payload or "description" in payload else None)
                    follower_start = None
                    if sync:
                        limits = self.agent_joint_limits()
                        observed = robot.read_positions()
                        for joint, (low, high) in limits.items():
                            if not low <= observed[joint] <= high:
                                raise ControlError(f"从臂 {joint} 当前值 {observed[joint]:.2f} 超出同步范围 {low:.2f}～{high:.2f}。")
                        follower_start = robot.hold_current()
                        with self._lock:
                            self._last_action = dict(follower_start)
                            self._range_current = dict(follower_start)
                        self._motion_stop.clear()
                    try:
                        self._teach.start_recording(
                            port, sync=sync, directions=payload.get("directions"), metadata=metadata,
                            follower_start=follower_start,
                            follower_calibration_fingerprint=self._calibration_fingerprint if sync else None,
                        )
                    except Exception:
                        if sync:
                            self._motion_stop.set()
                        raise
                    self._teach_client = command.client_id
                    self._teach_stop_reason = None
                    self._teach_last_send = None
                    self._teach_target = None
                    self._teach_motion_started_at = time.monotonic()
                    self._teach_target_stale = False
                    LOGGER.info(
                        "teach recording started | leader=%s follower=%s sync=%s follower_target_hz=%s",
                        port, self.config.robot.port, sync,
                        max(TEACH_MIN_CONTROL_HZ, self.config.robot.control_hz) if sync else None,
                    )
            else:
                raise ControlError(f"Unknown teach command: {name}")
            if not self._teach.active:
                self._teach_client = None
            self._teach_error = None
        return {"ok": True}

    def _finish_teach_motion(self, sync: bool) -> None:
        self._teach_client = None
        self._teach_stop_reason = None
        self._teach_last_send = None
        self._teach_target = None
        if not sync:
            return
        self._motion_stop.set()
        robot = self._robot
        if robot is None or not robot.connected or self._release_pending:
            return
        try:
            measured = robot.hold_current()
        except Exception as exc:
            LOGGER.exception("teach follower hold failed")
            self._teach.invalidate_follower_replay()
            with self._lock:
                self._error = self._teach_error = f"示教已停止，从臂保持失败：{exc}"
                self._robot_state = "FAULT"
            return
        with self._lock:
            self._range_current = dict(measured)
            self._last_action = dict(measured)
            self._controller.reset_to(measured)
        self._teach.record_follower_sample(measured, time.monotonic())

    def _stop_teach_recording(self) -> dict[str, Any]:
        self._finish_teach_motion(self._teach.sync_active)
        result = self._teach.stop_recording()
        LOGGER.info("teach recording stopped | duration_s=%s samples=%d", result["duration_s"], len(result["samples"]))
        return result

    def _poll_teach(self, now: float) -> None:
        if not self._teach.active:
            return
        with self._send_lock:
            sync = self._teach.sync_active
            try:
                with self._lock:
                    owns_lease = self._lease_valid_locked(self._teach_client, now)
                if self._teach.recording:
                    if not owns_lease or self._teach_stop_reason or (sync and self._motion_stop.is_set()):
                        LOGGER.info("teach recording interrupted | cause=%s",
                                    self._teach_stop_reason or ("lease expired" if not owns_lease else "STOP"))
                        sync = False  # The stop path handles the follower hold itself.
                        self._stop_teach_recording()
                        return
                elif not owns_lease:
                    self._teach.cancel("网页控制会话已断开")
                    self._teach_client = None
                    return
                poll_started_at = time.monotonic()
                positions = self._teach.poll(now)
                if sync and not self._teach.sync_active:
                    self._finish_teach_motion(sync)
                elif sync:
                    tick_at = time.monotonic()
                    if positions is not None:
                        self._teach_target = (tick_at, positions)
                        self._teach_leader_read_s = tick_at - poll_started_at
                        if self._teach_target_stale:
                            LOGGER.info("teach follower target refreshed | elapsed_s=%.2f",
                                        tick_at - self._teach_motion_started_at)
                            self._teach_target_stale = False
                    self._send_teach_if_due(tick_at)
                elif not self._teach.active:
                    self._teach_client = None
            except Exception as exc:
                LOGGER.exception(
                    "teach operation failed | sync=%s recording=%s leader_port=%s follower_port=%s last_send_age_ms=%s",
                    sync, self._teach.recording, self._teach.port, self.config.robot.port,
                    None if self._teach_last_send is None else
                    round((time.monotonic() - self._teach_last_send) * 1000, 1),
                )
                self._teach_error = str(exc)
                if sync:
                    self._teach.invalidate_follower_replay()
                self._finish_teach_motion(sync)
                try:
                    if self._teach.recording:
                        self._teach.stop_recording()
                    else:
                        self._teach.cancel()
                except Exception:
                    LOGGER.exception("teach cleanup failed")

    def _send_teach_if_due(self, now: float) -> None:
        target = self._teach_target
        if target is None or self._motion_stop.is_set():
            return
        if now - target[0] > TEACH_TARGET_MAX_AGE_S:
            if not self._teach_target_stale:
                LOGGER.warning("teach follower sends paused | cause=stale leader sample age_ms=%.1f elapsed_s=%.2f",
                               (now - target[0]) * 1000, now - self._teach_motion_started_at)
                self._teach_target_stale = True
            return
        period = 1 / max(TEACH_MIN_CONTROL_HZ, self.config.robot.control_hz)
        previous_send = self._teach_last_send
        elapsed = period if previous_send is None else now - previous_send
        if elapsed < period:
            return
        # A slow serial cycle must not accumulate an arbitrarily large step.
        self._send_teach_positions(target[1], now, min(elapsed, 2 * period), target[0])

    def _send_teach_positions(
        self, positions: dict[str, float], now: float, elapsed: float, target_at: float,
    ) -> None:
        robot = self._robot
        if robot is None or not robot.connected or self._release_pending:
            raise ControlError("同步录制已停止，从臂连接不可用。")
        limits = self.agent_joint_limits()
        with self._lock:
            previous = dict(self._last_action)
        blend = -math.expm1(-elapsed / TEACH_TARGET_SMOOTHING_S)
        targets = {
            joint: min(high, max(low, previous[joint] + blend * (positions[joint] - previous[joint])))
            for joint, (low, high) in limits.items()
        }
        step_limit = self.config.safety.max_step_per_cycle
        # Maintain the original joint speed ceiling when increasing write frequency.
        max_step = min(step_limit, step_limit * self.config.robot.control_hz * elapsed)
        goals, _ = step_toward_agent_target(
            previous, targets, fixed_positions={},
            max_step=max_step, speed_scale=1.0,
        )
        if self._motion_stop.is_set():
            return
        io_started_at = time.monotonic()
        sent, observed = robot.send_agent_targets(goals, ALL_JOINTS, {})
        io_finished_at = time.monotonic()
        self._teach_last_send = now
        self._teach.record_follower_sample(observed, io_started_at)
        with self._lock:
            self._last_action = dict(sent)
            self._range_current = dict(observed)
            self._last_send_time = now
        self._log_motion_telemetry(
            "teach", started_at=self._teach_motion_started_at, tick_at=io_started_at,
            io_elapsed_s=io_finished_at - io_started_at,
            control_hz=max(TEACH_MIN_CONTROL_HZ, self.config.robot.control_hz),
            target=positions, planned=goals, previous=previous, sent=sent,
            measured=observed, active_joints=ALL_JOINTS, wrote=True,
            details={"leader_read_ms": round(self._teach_leader_read_s * 1000, 1),
                     "leader_sample_age_ms": round((io_started_at - target_at) * 1000, 1)},
        )

    def companion_joint_limits(self) -> dict[str, tuple[float, float]]:
        """Companion starts at the chosen pose within calibrated motor travel."""
        with self._lock:
            if self._companion_mechanical_limits is None:
                raise ControlError("缺少已校准的舵机运动范围，请先连接机械臂。")
            limits = dict(self._companion_mechanical_limits)
            # A deliberately collected manual envelope still applies. The
            # configuration-only human-mimic envelope is not a companion zero.
            if self._safe_profile is not None and not self.config.safety.skip_safe_range_calibration:
                for joint, (low, high) in self._safe_profile.controlled_limits.items():
                    limits[joint] = max(limits[joint][0], low), min(limits[joint][1], high)
            if any(not math.isfinite(low + high) or low >= high for low, high in limits.values()):
                raise ControlError("陪伴模式的舵机运动范围无效。")
            return limits

    def agent_joint_limits(self) -> dict[str, tuple[float, float]]:
        """Agent/editor envelope; the live-follow four-axis profile stays intact."""
        with self._lock:
            limits = {joint: tuple(map(float, self.config.safety.absolute_limits[joint])) for joint in ALL_JOINTS}
            if self._safe_profile is not None:
                for joint, (low, high) in self._safe_profile.controlled_limits.items():
                    limits[joint] = (max(limits[joint][0], low), min(limits[joint][1], high))
            if any(not math.isfinite(low + high) or low >= high for low, high in limits.values()):
                raise ControlError("Invalid six-axis Agent safety limits.")
            return limits

    def _agent_fault_excluded_joints_locked(self) -> set[str]:
        """Keep a local feedback latch out of every ordinary Goal write.

        Shoulder/elbow phases are coupled, so losing either removes the pair.
        Unknown fault scope cannot establish that any actuator is available.
        Explicit body recovery has its own power/feedback checks and bypasses
        this ordinary-motion mask; planning or completing a skill never clears it.
        """
        excluded: set[str] = set()
        for feedback, latched in ((self._body_feedback, False), (self._companion_social_fault, True)):
            if feedback is None:
                continue
            if not isinstance(feedback, dict):
                return set(ALL_JOINTS)
            if not latched and feedback.get("state") not in {"stalled", "held", "fault", "partial_hold"}:
                continue
            scoped: set[str] = set()
            for key in ("held_joints", "stalled_joints"):
                if key not in feedback:
                    continue
                values = feedback[key]
                if not isinstance(values, (list, tuple)) or len(values) > len(ALL_JOINTS):
                    return set(ALL_JOINTS)
                for value in values:
                    if not isinstance(value, str):
                        return set(ALL_JOINTS)
                    joint = value if value.endswith(".pos") else value + ".pos"
                    if joint not in ALL_JOINTS:
                        return set(ALL_JOINTS)
                    scoped.add(joint)
            if not scoped:
                return set(ALL_JOINTS)
            excluded.update(scoped)
        if excluded & {"shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos"}:
            # A paused camera-pitch axis cannot compensate a lagging body pair.
            excluded.update(("shoulder_lift.pos", "elbow_flex.pos"))
        return excluded

    def _agent_enabled_joints(self, *, allow_empty: bool = False) -> tuple[str, ...]:
        excluded = (set(getattr(self.config.robot, "agent_excluded_joints", ()))
                    | self._agent_fault_excluded_joints_locked())
        joints = tuple(joint for joint in ALL_JOINTS if joint not in excluded)
        if not joints and not allow_empty:
            raise ControlError("当前没有可用的动作关节，请先检查关节反馈状态。")
        return joints

    def _latch_social_fault_locked(self, feedback: dict) -> None:
        # A later failure of a healthy axis must not forget an earlier latch.
        blocked = self._agent_fault_excluded_joints_locked()
        self._companion_social_fault = copy.deepcopy(feedback)
        blocked.update(self._agent_fault_excluded_joints_locked())
        self._companion_social_fault["held_joints"] = [j for j in ALL_JOINTS if j in blocked]

    def _hold_agent_positions(self) -> dict[str, float]:
        if not hasattr(self._robot, "hold_current"):
            return self._robot.read_positions()
        joints = self._agent_enabled_joints(allow_empty=True)
        if not joints:
            return self._robot.read_positions()
        return (self._robot.hold_current() if joints == tuple(ALL_JOINTS)
                else self._robot.hold_current(joints=joints))

    def agent_joint_status(self, client_id: str) -> dict[str, Any]:
        with self._lock:
            connected = bool(self._robot is not None and self._robot.connected)
            return {
                "ok": True, "connected": connected,
                "positions": dict(self._range_current or self._last_action),
                "limits": self.agent_joint_limits(), "units": "normalized_positions",
                "excluded_joints": list(getattr(self.config.robot, "agent_excluded_joints", ())),
                "exclusion_message": ("语音动作已跳过：" + "、".join(
                    getattr(self.config.robot, "agent_excluded_joints", ()))
                    if getattr(self.config.robot, "agent_excluded_joints", ()) else ""),
                "motion": {
                    "id": self._agent_plan_epoch,
                    "state": self._agent_motion_state,
                    "step": self._agent_plan_index + 1 if self._agent_plan is not None else 0,
                    "error": self._agent_motion_error,
                },
                "can_move": bool(connected and self._lease_valid_locked(client_id, time.monotonic())
                                 and self._robot_state == "CONNECTED_DISARMED"
                                 and self._agent_plan is None and self._gaze_client is None
                                 and not self._armed and not self._release_pending and not self._teach.active),
            }

    def interruption_snapshot(self) -> dict[str, Any]:
        """Copy semantic progress; raw resume frames remain local to the dispatcher."""
        with self._lock:
            plan = self._agent_plan
            if plan is None:
                return copy.deepcopy(self._agent_last_snapshot)
            actions = copy.deepcopy(self._agent_semantic_actions)
            if not actions:
                return {"motion_id": self._agent_plan_epoch, "state": self._agent_motion_state,
                        "pending_actions": [], "completed_actions": [],
                        "progress_note": "A local manual/editor motion was interrupted; do not replay it."}
            def source(frame):
                index = getattr(frame, "action_index", 0)
                return self._agent_source_indices[index] if index < len(self._agent_source_indices) else 0
            remaining = plan.keyframes[self._agent_plan_index:]
            pending_indices = {source(frame) for frame in remaining}
            completed = [action for index, action in enumerate(actions) if index not in pending_indices]
            pending = [action for index, action in enumerate(actions) if index in pending_indices]
            current_index = source(remaining[0]) if remaining else None
            done_cycles = self._agent_completed_cycles.get(current_index, 0)
            if remaining and self._agent_keyframe_reached_at is not None:
                done_cycles = max(done_cycles, getattr(remaining[0], "completed_cycles", 0))
            current = copy.deepcopy(actions[current_index]) if current_index is not None else None
            if current is not None and "count" in current.get("arguments", {}):
                current["arguments"]["count"] = max(0, int(current["arguments"]["count"]) - done_cycles)
                if current["arguments"]["count"] == 0:
                    completed.append(copy.deepcopy(actions[current_index]))
                    current = {"name": "return_to_action_start", "arguments": {"speed": "normal"}}
                for offset, index in enumerate(sorted(pending_indices)):
                    if index == current_index:
                        pending[offset] = copy.deepcopy(current)
            snapshot = {
                "motion_id": self._agent_plan_epoch, "state": self._agent_motion_state,
                "completed_actions": completed, "pending_actions": pending,
                "current_action": current,
                "progress_note": "Continue unfinished actions only. The current action is partially executed; completed cycles must not repeat.",
            }
            if current is not None:
                if any(frame.trajectory is not None and source(frame) == current_index for frame in plan.keyframes):
                    snapshot["pending_actions"] = [
                        copy.deepcopy(actions[index]) for index in sorted(pending_indices)
                        if index != current_index
                    ]
                    snapshot["current_action"] = None
                    snapshot["progress_note"] = (
                        "The current recorded action was interrupted and is not resumable. "
                        "Do not restart it unless the operator explicitly requests it."
                    )
                    return snapshot
                resume_frames = []
                for frame in remaining:
                    if source(frame) != current_index:
                        continue
                    hold = frame.hold_s
                    duration = frame.duration_s
                    if frame.joint_timing is not None:
                        joint_timing = (
                            self._remaining_agent_joint_timing_locked(frame, time.monotonic())
                            if frame is remaining[0] else
                            {joint: dict(timing) for joint, timing in frame.joint_timing.items()}
                        )
                    else:
                        joint_timing = None
                    if frame is remaining[0] and joint_timing is None:
                        if self._agent_keyframe_reached_at is not None:
                            hold = max(0.0, hold - (time.monotonic() - self._agent_keyframe_reached_at))
                        if duration is not None:
                            time_left = duration - self._agent_frame_elapsed_s
                            duration = max(0.05, time_left) if time_left > 0 else None
                    resume_frame = {
                        "targets": {joint: frame.targets[joint] for joint in frame.active_joints},
                        "hold_s": hold,
                        "duration_s": duration,
                        "completed_cycles": max(0, frame.completed_cycles - done_cycles),
                    }
                    if joint_timing is not None:
                        resume_frame["joint_timing"] = joint_timing
                    resume_frames.append(resume_frame)
                snapshot["_resume"] = {
                    "action": copy.deepcopy(current),
                    "frames": resume_frames,
                }
            return snapshot

    def _remaining_agent_joint_timing_locked(
        self, frame: AgentKeyframe, now: float,
    ) -> dict[str, dict[str, float]]:
        if not self._agent_frame_joint_schedule:
            return {joint: dict(timing) for joint, timing in frame.joint_timing.items()}
        elapsed = self._agent_frame_elapsed_s
        if self._agent_keyframe_reached_at is not None:
            elapsed += max(0.0, now - self._agent_keyframe_reached_at)
        # A resumed frame starts at encoder feedback and must pass the same
        # explicit-time limits. The speed cap may lengthen its ramp again.
        return {
            joint: {
                "duration_s": min(10.0, max(0.1, duration - elapsed)),
                "hold_s": max(0.0, hold - max(0.0, elapsed - duration)),
            }
            for joint, (duration, hold) in self._agent_frame_joint_schedule.items()
        }

    def _bound_companion_plan_locked(self, plan, current, limits):
        """Fit one coordinated gesture inside gaze and session body envelopes.

        A common scale preserves the shoulder/elbow compensation and all phase
        proportions. Interrupted cycles never move the envelope's origin.
        """
        envelope = self._companion_body_limits_locked()
        if not envelope:
            raise ValueError("正在记录本轮身体起始姿态。")
        origin_pitch = self._companion_body_pitch_locked(current)
        if abs(origin_pitch) > 6.0:
            raise ValueError("主动回应起点超出当前镜头组合俯仰余量。")
        scale = 1.0
        for frame in plan.keyframes:
            for joint in frame.active_joints:
                low, high = limits[joint]
                if joint in envelope:
                    low = max(low, envelope[joint][0])
                    high = min(high, envelope[joint][1])
                origin = current[joint]
                if not low <= origin <= high:
                    raise ValueError("主动回应起点超出当前镜头姿态余量，本次保持而不追加动作。")
                delta = frame.targets[joint] - origin
                if delta > 0:
                    scale = min(scale, (high - origin) / delta)
                elif delta < 0:
                    scale = min(scale, (low - origin) / delta)
            pitch_delta = (frame.targets["wrist_flex.pos"] - current["wrist_flex.pos"]
                           + 1.05 * (frame.targets["shoulder_lift.pos"] - current["shoulder_lift.pos"])
                           + 1.02 * (frame.targets["elbow_flex.pos"] - current["elbow_flex.pos"]))
            if pitch_delta > 0:
                scale = min(scale, (6.0 - origin_pitch) / pitch_delta)
            elif pitch_delta < 0:
                scale = min(scale, (-6.0 - origin_pitch) / pitch_delta)
        if scale <= 1e-6:
            raise ValueError("当前姿态没有可用于主动回应的运动余量。")
        return replace(plan, keyframes=tuple(
            replace(frame, targets={
                joint: current[joint] + scale * (value - current[joint])
                if joint in frame.active_joints else value
                for joint, value in frame.targets.items()
            }) for frame in plan.keyframes
        ))

    def _companion_capped_pose_valid_locked(self, observed, planned, active, fixed) -> bool:
        # Match the adapter's independent per-axis relative cap. A lagging axis
        # can otherwise deform a coordinated pair before the packet is sent.
        predicted = dict(observed)
        caps = self.config.robot.max_relative_target
        for joint in set(active) | set(fixed):
            cap = caps[joint.removesuffix(".pos")] if isinstance(caps, dict) else caps
            goal = fixed[joint] if joint in fixed else planned[joint]
            predicted[joint] = max(observed[joint] - cap, min(observed[joint] + cap, goal))
        return self._companion_pose_valid_locked(predicted)

    def _start_agent_plan(
        self,
        actions: Any,
        *,
        client_id: str | None,
        submitted_epoch: int | None,
        speech_duration_s: float | None = None,
        media_duration_s: float | None = None,
        playback_rate: float = 1.0,
        semantic_actions: list[dict[str, Any]] | None = None,
        source_indices: list[int] | None = None,
        companion_skill_track: str | None = None,
    ) -> dict[str, Any]:
        """Validate and schedule semantic keyframes without blocking the web call."""

        now = time.monotonic()
        with self._send_lock, self._lock:
            if not self._lease_valid_locked(client_id, now):
                raise ControlError("The browser control lease expired before Agent motion.")
            if submitted_epoch is None or submitted_epoch != self._epoch:
                raise ControlError("Agent motion was cancelled by a newer STOP/DISARM action.")
            social_requested = any(isinstance(item, dict) and item.get("name") == "perform_social_skill"
                                   for item in (actions if isinstance(actions, (list, tuple)) else ()))
            social_context = None
            if social_requested:
                block = self._social_scene_block_locked(now, client_id)
                if block:
                    trace_event(LOGGER, "social_skill_blocked", epoch=self._epoch, reason_code=block, origin="request")
                    raise ControlError(f"全身互动需要新鲜可靠的相机画面与安全距离：{self._companion_skill_block_message(block)}。")
                social_context = {"camera_session": self._camera_session,
                                  "target_id": getattr(self._detection, "head_track_id", None),
                                  "proximity": self._visual_proximity.state}
                if self._visual_proximity.state == "SLOW":
                    actions = copy.deepcopy(actions)
                    for item in actions:
                        if item.get("name") == "perform_social_skill":
                            item["arguments"] = {**item.get("arguments", {}), "intensity": "small", "speed": "slow"}
            if companion_skill_track is not None:
                block = self._companion_skill_block_reason_locked(now, companion_skill_track, client_id)
                if block:
                    LOGGER.info("companion skill blocked | cause=%s stage=start", block)
                    raise ControlError(f"{self._companion_skill_block_message(block)}，本次动作已保持。")
            if self._agent_person_too_close_locked(now):
                raise ControlError("当前陪伴画面显示人员或手部过近，已保持，请先拉开距离。")
            if self._robot is None or not self._robot.connected:
                raise ControlError("Connect the robot before starting an Agent motion.")
            if self._robot_state != "CONNECTED_DISARMED" or self._armed:
                raise ControlError(
                    "Agent motion requires a connected, DISARMED robot; stop human following first."
                )
            self._stop_companion_motion_locked()
            if self._agent_plan is not None:
                raise ControlError("上一个机械臂动作仍在执行或回位，请完成后再发送，或先点击停止。")
            if self._safe_profile is None:
                raise ControlError("A saved/configured servo safety envelope is required.")
            if self._range_state != "IDLE" or self._base_calibration_state in {
                "STARTING",
                "WAITING_MIDDLE",
                "MIDDLE_CAPTURED",
                "RECORDING",
                "RANGE_INCOMPLETE",
                "SAVING",
                "CANCELLING",
            }:
                raise ControlError("Finish or cancel servo calibration before Agent motion.")
            if self._collecting_neutral or self._release_pending:
                raise ControlError("Finish the current robot operation before Agent motion.")
            if self._error is not None:
                raise ControlError(f"Resolve the runtime fault first: {self._error}")
            # Every request starts from an encoder snapshot, not a possibly
            # unfinished goal left by the previous request.
            auto_hand_axes = ()
            if social_requested and hasattr(self._robot, "read_calibration_observation"):
                raw_observation = self._robot.read_calibration_observation()
                if set(raw_observation.get("clipped_joints", ())) & set(self._agent_enabled_joints()):
                    raise ControlError("全身互动起点的原始编码器超出舵机校准范围，未发送运动目标。")
            if companion_skill_track is not None and any(
                    value is not None for value in self._companion_hand_channels_locked(now)):
                auto_hand_axes = ("wrist_roll.pos", "gripper.pos")
            if (companion_skill_track is not None or social_requested) and hasattr(self._robot, "hold_raw_current"):
                hold_joints = tuple(joint for joint in self._agent_enabled_joints() if joint not in auto_hand_axes)
                if not hold_joints:
                    raise ControlError("当前没有可用于主动回应的关节。")
                current = self._robot.hold_raw_current(joints=hold_joints)
            else:
                current = self._hold_agent_positions()
            if set(current) != set(ALL_JOINTS) or not all(
                math.isfinite(float(value)) for value in current.values()
            ):
                raise ControlError("无法读取完整有效的机械臂位置，本次动作没有启动。")
            current = {joint: float(current[joint]) for joint in ALL_JOINTS}
            if companion_skill_track is not None and not self._companion_pose_valid_locked(current):
                raise ControlError("主动回应的镜头姿态已偏离参考，已保持而不追加动作。")
            # Visual recalibration may change the working pose in _initial.
            # The connection pose is a separate encoder snapshot for explicit return.
            home = dict(self._initial)
            names = {
                item.get("name") for item in (actions if isinstance(actions, (list, tuple)) else ())
                if isinstance(item, dict) and isinstance(item.get("name"), str)
            }
            if "return_to_neutral" in names:
                if self._connection_positions is None:
                    raise ControlError("没有本次从臂连接时的位置记录，请重新连接从臂。")
                home = dict(self._connection_positions)
            recovery_requested = "return_to_action_start" in names
            if recovery_requested:
                if len(actions) != 1:
                    raise ControlError("请单独发送“回到刚才的位置”，不要与其他动作混合。")
                if self._agent_recovery_positions is None:
                    raise ControlError("还没有记录上次动作的起始位置。")
                home = dict(self._agent_recovery_positions)
            limits = self.agent_joint_limits()
            fixed = {}
            pet_restore = (
                None
                if self._pet_restore_positions is None
                else dict(self._pet_restore_positions)
            )
            gripper_open_is_high = (
                self.config.mapping.signs.get("gripper.pos", 1.0) >= 0.0
            )

            try:
                recorded_actions = [
                    item for item in (actions if isinstance(actions, (list, tuple)) else ())
                    if isinstance(item, dict) and item.get("name") == "play_follower_trajectory"
                ]
                if recorded_actions:
                    for item in recorded_actions:
                        args = item.get("arguments")
                        if (not self._calibration_fingerprint or not isinstance(args, dict)
                                or args.get("calibration_fingerprint") != self._calibration_fingerprint):
                            raise ValueError("录制时的从臂校准与当前不一致，请重新同步录制。")
                    for motor_id, (joint, value) in enumerate(current.items(), 1):
                        low, high = limits[joint]
                        if not low <= value <= high:
                            raise ValueError(
                                f"ID{motor_id} 当前位置 {value:.2f} 超出回放范围 [{low:.2f}, {high:.2f}]。"
                            )
                motion_limits = limits
                if companion_skill_track is not None:
                    reference = self._companion_body_reference
                    motion_limits = dict(limits)
                    motion_limits.update(self._companion_body_limits_locked())
                    # The paired body phase preserves its entry pitch offset.
                    # Fit wrist tilt to that actual offset before choosing an
                    # inward stroke, including an arm resting near an endpoint.
                    body_pitch = (1.05 * (current["shoulder_lift.pos"] - reference["shoulder_lift.pos"])
                                  + 1.02 * (current["elbow_flex.pos"] - reference["elbow_flex.pos"]))
                    low, high = motion_limits["wrist_flex.pos"]
                    motion_limits["wrist_flex.pos"] = (
                        max(low, reference["wrist_flex.pos"] - 6.0 - body_pitch),
                        min(high, reference["wrist_flex.pos"] + 6.0 - body_pitch),
                    )
                plan = build_agent_motion_plan(
                    actions,
                    current_positions=current,
                    home_positions=home,
                    limits=motion_limits,
                    fixed_positions=fixed,
                    gripper_open_is_high=gripper_open_is_high,
                    pet_restore_positions=pet_restore,
                    recovery_joints=self._agent_recovery_joints if recovery_requested else None,
                    excluded_joints=tuple(set(getattr(self.config.robot, "agent_excluded_joints", ()))
                                          | set(auto_hand_axes) | self._agent_fault_excluded_joints_locked()),
                )
                blocked_joints = self._agent_fault_excluded_joints_locked()
                if blocked_joints:
                    trace_event(LOGGER, "agent_motion_degraded", epoch=self._epoch,
                                blocked_joints=sorted(blocked_joints),
                                active_joints=sorted({j for frame in plan.keyframes for j in frame.active_joints}),
                                reason_code="local_feedback_hold")
                plan = replace(plan, keyframes=tuple(
                    replace(frame, completed_cycles=int(actions[frame.action_index].get("_completed_cycles", frame.completed_cycles)))
                    for frame in plan.keyframes
                ))
                if (companion_skill_track is not None or social_requested and self._companion_client is not None
                        and self._companion_body_reference is not None and self._gaze_ready_locked()):
                    plan = self._bound_companion_plan_locked(plan, current, limits)
                if social_requested and not any(
                        abs(frame.targets[j] - current[j]) >= 0.6 for frame in plan.keyframes for j in frame.active_joints):
                    raise ValueError("当前姿态余量不足以形成可确认的全身动作，本次保持。")
                timing = calculate_agent_motion_timing(
                    plan, current,
                    max_step_per_cycle=self.config.safety.max_step_per_cycle,
                    max_relative_target=self.config.robot.max_relative_target,
                    base_control_hz=self.config.robot.control_hz,
                    speech_duration_s=speech_duration_s,
                    proximity_speed_scale=0.5 if social_context and social_context["proximity"] == "SLOW" else 1.0,
                    measured_speeds=self._agent_measured_speeds,
                    cycle_time_s=self._agent_cycle_s,
                )
                if any(frame.trajectory is not None for frame in plan.keyframes):
                    plan = replace(plan, keyframes=tuple(
                        replace(frame, trajectory=frame.trajectory.limited_to(timing.effective_speeds))
                        if frame.trajectory is not None else frame
                        for frame in plan.keyframes
                    ))
                    timing = calculate_agent_motion_timing(
                        plan, current,
                        max_step_per_cycle=self.config.safety.max_step_per_cycle,
                        max_relative_target=self.config.robot.max_relative_target,
                        base_control_hz=self.config.robot.control_hz,
                        measured_speeds=self._agent_measured_speeds,
                        cycle_time_s=self._agent_cycle_s,
                    )
                    if timing.estimated_duration_s > MAX_EXPLICIT_PLAN_SECONDS:
                        raise ValueError("限速后的录制或组合动作过长，请缩短动作后再试。")
                for frame in plan.keyframes:
                    for joint in frame.active_joints:
                        low, high = limits[joint]
                        if not low <= frame.targets[joint] <= high:
                            raise ValueError(f"{joint} 的动作或回位目标超出安全范围。")
            except (TypeError, ValueError) as exc:
                raise ControlError(f"Invalid Agent motion plan: {exc}") from exc

            # Autonomous search rests and conversational handoffs reuse the
            # original envelope. Rebuilding at each restored pose could slowly
            # widen the user's chosen activity area after small return errors.
            if not (self._companion_autonomous and self._gaze_mode_locked() == "horizontal"):
                self._companion_motion = None
            self._epoch += 1
            self._agent_companion_skill_track = companion_skill_track
            self._agent_companion_hand_axes = auto_hand_axes
            self._agent_plan = plan
            self._agent_social_context = social_context
            self._agent_social_active = social_requested
            self._agent_social_decision_id = None
            self._agent_social_entry = dict(current)
            self._agent_social_excursion = {j: 0.0 for j in ALL_JOINTS}
            self._agent_social_expected = {
                j: max((abs(frame.targets[j] - current[j]) for frame in plan.keyframes if j in frame.active_joints), default=0.0)
                for j in ALL_JOINTS
            } if social_requested else {}
            self._social_last_targets.clear()
            self._social_monitor.reset()
            self._social_feedback = self._social_monitor.update(now, {}, {})
            self._agentic_decision = None
            self._agent_timing = timing
            self._agent_speech_duration_s = speech_duration_s
            self._agent_media_duration_s = media_duration_s if media_duration_s is not None else speech_duration_s
            self._agent_playback_rate = playback_rate
            self._agent_hold_positions = dict(current)
            self._agent_semantic_actions = copy.deepcopy(semantic_actions or [])
            self._agent_source_indices = list(source_indices or range(len(actions)))
            self._agent_completed_cycles = {}
            self._agent_last_snapshot = {}
            self._agent_playback = None
            self._agent_audio_paused = False
            self._agent_frame_origin = None
            self._agent_frame_duration_s = 0.0
            self._agent_frame_hold_s = 0.0
            self._agent_frame_joint_schedule = {}
            self._agent_frame_elapsed_s = 0.0
            self._agent_frame_tick_at = None
            self._trajectory_error_since = {}
            self._agent_feedback_sample = None
            if not recovery_requested:
                self._agent_recovery_positions = dict(current)
                self._agent_recovery_joints = tuple(
                    joint for joint in ALL_JOINTS
                    if any(joint in frame.active_joints for frame in plan.keyframes)
                )
            self._agent_return_verified = False
            self._agent_hold_pending = False
            self._agent_raw_hold_pending = False
            self._agent_pending_hold_joints = None
            self._last_action = dict(current)
            self._range_current = dict(current)
            self._vision_feedback.append(RobotSample(time.monotonic(), tuple(current.items())))
            self._controller.reset_to(current)
            self._agent_plan_client = client_id
            self._agent_plan_epoch = self._epoch
            trace_event(LOGGER, "agent_motion_started", epoch=self._epoch,
                        motion_id=self._agent_plan_epoch, frame_count=len(plan.keyframes))
            self._agent_plan_index = 0
            # Encoder reads and plan validation above may take a serial cycle.
            self._agent_plan_started_at = time.monotonic()
            self._agent_keyframe_reached_at = None
            self._agent_keyframe_started_at = None
            self._agent_visual_wait_started_at = None
            self._agent_motion_state = "RUNNING"
            self._agent_motion_error = None
            self._agent_motion_message = (f"全身互动已开始：{plan.name}（持续核对画面与距离）" if social_requested
                                          else f"对话动作已开始：{plan.name}（不依赖视觉）")
            self._motion_stop.clear()
            if plan.pet_restore_to_save is not None:
                self._pet_restore_positions = dict(plan.pet_restore_to_save)
            self._message = self._agent_motion_message

        LOGGER.info(
            "agent motion scheduled | name=%s keyframes=%d state=%s start_measured=%s",
            plan.name,
            len(plan.keyframes),
            self._agent_motion_state,
            current,
        )
        LOGGER.info(
            "agent timing | speech_s=%s estimated_s=%.2f hz=%.1f min_speeds=%s max_speeds=%s speeds=%s reason=%s",
            speech_duration_s, timing.estimated_duration_s, timing.control_hz,
            timing.min_speeds, timing.max_speeds, timing.speeds, timing.reason,
        )
        return {
            "ok": True,
            "message": self._agent_motion_message,
            "agent_motion": {
                "state": self._agent_motion_state,
                "motion_id": self._agent_plan_epoch,
                "name": plan.name,
                "step_count": len(plan.keyframes),
            },
        }

    def update_agent_playback(
        self, *, client_id: str, motion_id: int, position_s: float,
        duration_s: float, state: str, sequence: int, playback_rate: float = 1.0,
    ) -> bool:
        """Update the current motion's audio clock; never dispatch serial work here."""
        if not isinstance(state, str) or state not in {"playing", "paused", "ended"}:
            raise ValueError("Invalid playback state.")
        if isinstance(motion_id, bool) or not isinstance(motion_id, int):
            raise ValueError("Invalid motion identifier.")
        if isinstance(playback_rate, bool) or not isinstance(playback_rate, (int, float)) or not math.isfinite(playback_rate) or not 0.5 <= playback_rate <= 2.0:
            raise ValueError("Playback rate must be between 0.5 and 2.0.")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or not 0 <= sequence < 2**31:
            raise ValueError("Invalid playback sequence.")
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) for value in (position_s, duration_s)):
            raise ValueError("Playback times must be finite numbers.")
        if not 0.1 <= duration_s <= 120 or not 0 <= position_s <= duration_s + 0.25:
            raise ValueError("Playback times are outside the allowed range.")
        if state == "ended" and position_s < duration_s - 0.25:
            raise ValueError("Audio has not reached its end position.")
        now = time.monotonic()
        with self._lock:
            if not self._lease_valid_locked(client_id, now):
                raise ControlError("The browser control lease expired.")
            if (self._agent_plan is None or self._agent_plan_client != client_id
                    or self._agent_plan_epoch != motion_id or self._motion_stop.is_set()):
                return False
            previous = self._agent_playback
            if previous is not None and (
                sequence <= previous["sequence"] or previous["state"] == "ended"
                or position_s + 0.05 < previous["position_s"]
            ):
                return False
            if self._agent_media_duration_s is None or abs(duration_s - self._agent_media_duration_s) > 0.5:
                return False
            self._agent_playback = {
                "position_s": min(position_s, duration_s), "duration_s": duration_s,
                "state": state, "sequence": sequence, "received_at": now,
                "playback_rate": playback_rate,
            }
            if previous is None or previous["state"] != state:
                LOGGER.info(
                    "agent playback clock | motion=%s state=%s position_s=%.3f duration_s=%.3f",
                    motion_id, state, position_s, duration_s,
                )
            return True

    def _agent_speech_remaining_locked(self, now: float) -> float | None:
        clock = self._agent_playback
        if clock is not None:
            rate = clock.get("playback_rate", 1.0)
            elapsed = max(0.0, now - clock["received_at"]) * rate if clock["state"] == "playing" else 0.0
            return 0.0 if clock["state"] == "ended" else max(
                0.0, (clock["duration_s"] - clock["position_s"] - elapsed) / rate,
            )
        return None if self._agent_speech_duration_s is None else max(
            0.0, self._agent_speech_duration_s - (now - self._agent_plan_started_at),
        )

    def _pause_agent_for_audio(self, now: float, plan: AgentMotionPlan) -> float:
        """Freeze phase/hold clocks and seed a paused goal from encoder feedback."""
        with self._send_lock, self._lock:
            if (self._agent_plan is not plan or self._motion_stop.is_set()
                    or not self._agent_playback or self._agent_playback["state"] != "paused"):
                return now
            delta = max(0.0, now - (self._agent_frame_tick_at or now))
            for attribute in ("_agent_keyframe_started_at", "_agent_keyframe_reached_at"):
                value = getattr(self, attribute)
                if value is not None:
                    setattr(self, attribute, value + delta)
            self._agent_frame_tick_at = now
            if not self._agent_audio_paused:
                enabled = self._agent_enabled_joints(allow_empty=True)
                held = (self._robot.hold_raw_current(joints=enabled)
                        if enabled and self._agent_social_active and hasattr(self._robot, "hold_raw_current")
                        else self._hold_agent_positions())
                if set(held) != set(ALL_JOINTS) or not all(math.isfinite(float(value)) for value in held.values()):
                    raise ControlError("Invalid encoder positions while pausing audio.")
                self._last_action = dict(held)
                self._range_current = dict(held)
                self._agent_hold_positions = dict(held)
                if self._agent_social_active:
                    self._social_last_targets.clear()
                    self._social_feedback = self._social_monitor.update(now, {}, {}, active=False)
                self._controller.reset_to(held)
                if plan.keyframes[self._agent_plan_index].trajectory is None:
                    self._agent_frame_origin = None
                self._trajectory_error_since.clear()
                self._agent_feedback_sample = None
                self._agent_audio_paused = True
                LOGGER.info("agent motion paused for audio | motion=%s", self._agent_plan_epoch)
            self._agent_motion_state = "PAUSED"
        return now

    def _log_motion_telemetry(
        self, source: str, *, started_at: float, tick_at: float, io_elapsed_s: float,
        control_hz: float, target: dict[str, float], planned: dict[str, float],
        previous: dict[str, float], sent: dict[str, float], measured: dict[str, float],
        active_joints: tuple[str, ...], wrote: bool, details: dict[str, Any] | None = None,
    ) -> None:
        """Summarize existing control ticks without adding reads or writes."""
        run = (source, started_at)
        ticks = self._motion_telemetry_ticks
        if self._motion_telemetry_run != run:
            self._motion_telemetry_run = run
            self._motion_telemetry_log_at = tick_at - 0.5
            ticks.clear()
        ticks.append((tick_at, wrote))
        if tick_at - self._motion_telemetry_log_at < 0.5:
            return
        self._motion_telemetry_log_at = tick_at

        intervals = sorted((after[0] - before[0]) * 1000 for before, after in pairwise(ticks))
        write_times = [at for at, written in ticks if written]
        sample_span = ticks[-1][0] - ticks[0][0]
        sample_hz = len(intervals) / sample_span if sample_span > 0 else None
        write_hz = (
            (len(write_times) - 1) / (write_times[-1] - write_times[0])
            if len(write_times) >= 2 and write_times[-1] > write_times[0] else None
        )
        # The adapter reads encoders before sending, so compare to the prior goal.
        tracking_error = {joint: round(previous[joint] - measured[joint], 2) for joint in active_joints}
        LOGGER.info(
            "%s motion telemetry | elapsed_s=%.2f target_hz=%.1f sample_hz=%s write_hz=%s "
            "cycle_p50_ms=%s cycle_p95_ms=%s io_ms=%.1f wrote=%s "
            "target=%s planned=%s prior_goal=%s sent=%s measured=%s tracking_error=%s details=%s",
            source, tick_at - started_at, control_hz,
            None if sample_hz is None else round(sample_hz, 1),
            None if write_hz is None else round(write_hz, 1),
            round(statistics.median(intervals), 1) if intervals else None,
            round(intervals[math.ceil(0.95 * len(intervals)) - 1], 1) if intervals else None,
            io_elapsed_s * 1000, wrote, target, planned, previous, sent, measured, tracking_error,
            details or {},
        )

    def _sample_agent_feedback_locked(
        self, observed: dict[str, float], sent: dict[str, float],
        active_joints: tuple[str, ...], now: float, timing: AgentMotionTiming,
    ) -> None:
        previous = self._agent_feedback_sample
        if previous is not None:
            then, positions, goals = previous
            delta = now - then
            if 0.005 <= delta <= 0.5:
                self._agent_cycle_s = delta if self._agent_cycle_s is None else self._agent_cycle_s * 0.8 + delta * 0.2
                for joint in active_joints:
                    cap = timing.max_speeds[joint] / timing.control_hz
                    demand = goals[joint] - positions[joint]
                    movement = observed[joint] - positions[joint]
                    # Paced/settled samples do not measure the motor's capacity.
                    if abs(demand) >= cap * 0.60 and movement * demand > 0 and abs(movement) >= 0.1:
                        speed = min(timing.max_speeds[joint], abs(movement) / delta)
                        old = self._agent_measured_speeds.get(joint, speed)
                        self._agent_measured_speeds[joint] = old * 0.8 + speed * 0.2
        self._agent_feedback_sample = (now, dict(observed), dict(sent))

    def _cancel_agent_plan_locked(self, reason: str, *, preserve_hand: bool = True) -> bool:
        if self._agent_plan is None:
            return False
        name = self._agent_plan.name
        was_social = self._agent_social_active
        trace_event(LOGGER, "agent_motion_cancelled", epoch=self._epoch, motion_id=self._agent_plan_epoch,
                    decision_id=self._agent_social_decision_id, measured_excursion=self._agent_social_excursion)
        self._agent_social_context = None
        self._agent_social_active = False
        self._social_last_targets.clear()
        companion_skill = self._agent_companion_skill_track is not None
        protected = self._agent_companion_hand_axes if companion_skill and preserve_hand else ()
        self._agent_companion_skill_track = None
        self._agent_companion_hand_axes = ()
        self._agent_plan = None
        self._agent_plan_client = None
        self._agent_plan_epoch = None
        self._agent_playback = None
        self._agent_frame_origin = None
        self._agent_frame_joint_schedule = {}
        self._agent_frame_tick_at = None
        self._agent_audio_paused = False
        self._agent_feedback_sample = None
        self._agent_plan_index = 0
        self._agent_plan_started_at = None
        self._agent_keyframe_reached_at = None
        self._agent_keyframe_started_at = None
        self._agent_visual_wait_started_at = None
        self._agent_hold_pending = True
        enabled = self._agent_enabled_joints(allow_empty=True)
        if companion_skill:
            enabled = tuple(joint for joint in enabled if joint not in protected)
        if companion_skill or was_social:
            self._agent_raw_hold_pending = True
        self._agent_pending_hold_joints = enabled if enabled != tuple(ALL_JOINTS) else None
        self._agent_return_verified = False
        self._agent_motion_state = "CANCELLED"
        self._agent_motion_error = str(reason)
        self._agent_motion_message = f"Agent motion cancelled: {reason}"
        LOGGER.warning("agent motion cancelled | name=%s reason=%s", name, reason)
        return True

    def _cancel_agent_plan(self, reason: str) -> dict[str, Any]:
        with self._send_lock:
            with self._lock:
                cancelled = self._cancel_agent_plan_locked(reason)
                if cancelled:
                    self._epoch += 1
                    self._message = self._agent_motion_message
        return {
            "ok": True,
            "message": (
                self._agent_motion_message
                if cancelled
                else "No Agent motion is active."
            ),
        }

    def _complete_agent_plan_locked(self) -> None:
        plan = self._agent_plan
        if plan is None:
            return
        companion_skill = self._agent_companion_skill_track is not None
        if self._agent_social_active:
            # Arrival tolerance is not evidence of execution. If a principal
            # axis never moved, even a short plan must not announce success.
            unresponsive = [j for j, expected in self._agent_social_expected.items()
                            if expected >= 2.5 and self._agent_social_excursion.get(j, 0.0) < 0.1]
            if unresponsive:
                self._social_feedback = {"state": "stalled", "reason_code": "no_encoder_response",
                                         "per_joint": {}, "stalled_joints": unresponsive}
                self._latch_social_fault_locked(self._social_feedback)
                self._cancel_agent_plan_locked("全身互动主关节未检测到实际运动，已保持，不标记为动作完成。")
                self._agent_raw_hold_pending = True
                self._epoch += 1
                return
        trace_event(LOGGER, "agent_motion_completed", epoch=self._epoch, motion_id=self._agent_plan_epoch,
                    decision_id=self._agent_social_decision_id, measured_excursion=self._agent_social_excursion)
        self._agent_social_context = None
        self._agent_social_active = False
        self._social_last_targets.clear()
        self._agent_companion_skill_track = None
        self._agent_companion_hand_axes = ()
        if plan.clear_pet_restore_on_complete:
            self._pet_restore_positions = None
        self._agent_hold_pending = False
        self._agent_raw_hold_pending = False
        self._agent_pending_hold_joints = None
        touched = {joint for frame in plan.keyframes for joint in frame.active_joints}
        self._agent_return_verified = bool(
            touched and self._agent_recovery_positions is not None and self._range_current is not None
            and all(
                abs(self._range_current[joint] - self._agent_recovery_positions[joint])
                <= _agent_feedback_tolerance(joint) for joint in touched
            )
        )
        name = plan.name
        actual_elapsed = (
            None if self._agent_plan_started_at is None
            else time.monotonic() - self._agent_plan_started_at
        )
        audio_remaining = self._agent_speech_remaining_locked(time.monotonic())
        self._agent_last_snapshot = {"motion_id": self._agent_plan_epoch, "state": "COMPLETE",
                                     "completed_actions": copy.deepcopy(self._agent_semantic_actions),
                                     "pending_actions": [], "progress_note": "All previous actions finished; do not repeat them."}
        if self._companion_client is not None:
            self._companion_interaction_until = time.monotonic() + (0.15 if companion_skill else 0.75)
            if self._companion_autonomous and self._gaze_mode_locked() == "horizontal":
                # A completed explicit interaction starts a fresh attention
                # episode inside the same original search envelope.
                self._companion_search_at = None
        self._agent_plan = None
        self._agent_plan_client = None
        self._agent_plan_epoch = None
        self._agent_playback = None
        self._agent_frame_origin = None
        self._agent_frame_joint_schedule = {}
        self._agent_frame_tick_at = None
        self._agent_audio_paused = False
        self._agent_feedback_sample = None
        self._agent_plan_index = 0
        self._agent_plan_started_at = None
        self._agent_keyframe_reached_at = None
        self._agent_keyframe_started_at = None
        self._agent_visual_wait_started_at = None
        self._agent_motion_state = "COMPLETE"
        self._agent_motion_error = None
        self._agent_motion_message = f"Agent motion complete: {name}"
        self._motion_stop.set()
        self._message = self._agent_motion_message
        LOGGER.info(
            "agent motion completed | name=%s actual_elapsed_s=%s speech_duration_s=%s return_verified=%s measured=%s audio_remaining_s=%s effective_speeds=%s",
            name, actual_elapsed, self._agent_speech_duration_s,
            self._agent_return_verified, self._range_current, audio_remaining,
            self._agent_measured_speeds,
        )

    def _hold_agent_if_pending(self) -> None:
        """The serial owner seeds an interrupted motion at its measured pose."""
        with self._send_lock:
            with self._lock:
                if not self._agent_hold_pending:
                    return
                self._agent_hold_pending = False
                raw_hold = self._agent_raw_hold_pending
                self._agent_raw_hold_pending = False
                hold_joints = self._agent_pending_hold_joints
                self._agent_pending_hold_joints = None
                enabled = set(self._agent_enabled_joints(allow_empty=True))
                hold_joints = tuple(j for j in ALL_JOINTS if j in enabled
                                   and (hold_joints is None or j in hold_joints))
                robot = self._robot
                if robot is None or not robot.connected or self._release_pending:
                    return
                if getattr(robot, "manual_range_active", False) or getattr(robot, "fixed_positioning_active", False):
                    return
            try:
                kwargs = {} if hold_joints == tuple(ALL_JOINTS) else {"joints": hold_joints}
                measured = (robot.read_positions() if not hold_joints else
                            robot.hold_raw_current(**kwargs) if raw_hold else
                            robot.hold_current(**kwargs) if hasattr(robot, "hold_current") else robot.read_positions())
                with self._lock:
                    self._range_current = dict(measured)
                    self._last_action = dict(measured)
                    self._controller.reset_to(measured)
                    if raw_hold and self._gaze_client is not None and self._gaze_pause_started_at is not None:
                        self._gaze_has_written = False
                        self._gaze_written_axes.clear()
                LOGGER.info("interrupted Agent goal held at measured pose | positions=%s", measured)
            except Exception as exc:
                LOGGER.exception("could not hold interrupted Agent motion")
                with self._lock:
                    self._agent_motion_state = "FAULT"
                    self._agent_motion_error = f"停止后的当前位置读取失败：{exc}"
                    self._error = self._agent_motion_error

    def _start_base_calibration(
        self,
        confirmation: str,
        *,
        client_id: str | None = None,
        submitted_epoch: int | None = None,
        port: Any = None,
    ) -> dict[str, Any]:
        expected = CONTROL_CONFIRMATION_CODE
        if not self.robot_allowed:
            raise ControlError("This server was started in preview-only mode.")
        if confirmation != expected:
            raise ControlError(f"Confirmation must exactly match: {expected}")
        with self._send_lock:
            with self._lock:
                if not self._lease_valid_locked(client_id, time.monotonic()):
                    raise ControlError("The browser control lease expired before calibration.")
                if submitted_epoch is None or submitted_epoch != self._epoch:
                    raise ControlError(
                        "Base calibration was cancelled by a newer STOP/DISARM action."
                    )
                if self._robot is not None or self._range_state != "IDLE":
                    raise ControlError("Disconnect the robot before base calibration.")
                if self._base_calibration_state in {
                    "STARTING",
                    "WAITING_MIDDLE",
                    "MIDDLE_CAPTURED",
                    "RECORDING",
                    "RANGE_INCOMPLETE",
                    "SAVING",
                }:
                    raise ControlError("Base calibration is already active.")
                self._select_follower_port(port)
                self._base_calibration_state = "STARTING"
                self._base_calibration_cancel_requested = None
                self._base_calibration_error = None
                self._robot_state = "CALIBRATING"
                self._message = f"Opening {self.config.robot.port} for base calibration"

            session = SO101CalibrationSession(self.config.robot)
            try:
                session.start()
                current = session.read_raw_positions()
            except Exception as exc:
                try:
                    session.cancel()
                except Exception:
                    pass
                with self._lock:
                    self._base_calibration_state = "FAULT"
                    self._robot_state = "DISCONNECTED"
                    self._base_calibration_error = str(exc)
                    self._error = f"Base calibration could not start: {exc}"
                    self._message = self._error
                raise ControlError(self._error) from exc

            now = time.monotonic()
            with self._lock:
                self._base_calibration = session
                self._base_calibration_state = "WAITING_MIDDLE"
                self._base_calibration_started_at = None
                self._base_calibration_last_poll = now
                self._base_calibration_current = dict(current)
                self._base_calibration_mins.clear()
                self._base_calibration_maxes.clear()
                self._error = None
                self._message = (
                    "All six servos are torque-free. Support the arm, place every joint near its middle, "
                    "then confirm the middle position."
                )
            LOGGER.info(
                "base calibration torque released | current_raw=%s",
                current,
            )
        return {"ok": True, "message": self._message}

    def _capture_base_middle(self, confirmation: str) -> dict[str, Any]:
        expected = CONTROL_CONFIRMATION_CODE
        if confirmation != expected:
            raise ControlError(f"Confirmation must exactly match: {expected}")
        with self._lock:
            session = self._base_calibration
            if session is None or self._base_calibration_state != "WAITING_MIDDLE":
                raise ControlError("Base calibration is not waiting for a middle position.")
        try:
            offsets, _ = session.capture_middle()
            current = session.read_raw_positions()
        except Exception as exc:
            self._fail_base_calibration(f"Could not capture middle position: {exc}")
            raise ControlError(self._message) from exc
        with self._lock:
            self._base_calibration_state = "MIDDLE_CAPTURED"
            self._base_calibration_started_at = None
            self._base_calibration_current = dict(current)
            self._base_calibration_mins.clear()
            self._base_calibration_maxes.clear()
            self._base_calibration_error = None
            self._message = (
                "Six-axis middle captured. Start the 90-second full-range recording next."
            )
        LOGGER.info(
            "base calibration middle captured | offsets=%s current_raw=%s",
            offsets,
            current,
        )
        return {"ok": True, "message": self._message}

    def _start_base_range(
        self,
        confirmation: str,
        *,
        client_id: str | None = None,
        submitted_epoch: int | None = None,
    ) -> dict[str, Any]:
        expected = CONTROL_CONFIRMATION_CODE
        if confirmation != expected:
            raise ControlError(f"Confirmation must exactly match: {expected}")
        now = time.monotonic()
        with self._lock:
            if not self._lease_valid_locked(client_id, now):
                raise ControlError("The browser control lease expired before range recording.")
            if submitted_epoch is None or submitted_epoch != self._epoch:
                raise ControlError(
                    "Base-range start was cancelled by a newer STOP/DISARM action."
                )
            session = self._base_calibration
            if session is None or self._base_calibration_state not in {
                "MIDDLE_CAPTURED",
                "RANGE_INCOMPLETE",
            }:
                raise ControlError("Confirm the six-axis middle before range recording.")
        try:
            current = session.read_raw_positions()
        except Exception as exc:
            self._fail_base_calibration(f"Could not start base range recording: {exc}")
            raise ControlError(self._message) from exc
        with self._lock:
            self._base_calibration_state = "RECORDING"
            self._base_calibration_started_at = now
            self._base_calibration_last_poll = now
            self._base_calibration_current = dict(current)
            self._base_calibration_mins = {
                joint: int(current[joint])
                for joint in BASE_CALIBRATION_MOTORS
                if _valid_base_calibration_sample(joint, int(current[joint]))
            }
            self._base_calibration_maxes = dict(self._base_calibration_mins)
            self._base_calibration_error = None
            self._message = (
                "Recording all six raw ranges for 90 seconds; move ID1-ID6 one by one."
            )
        LOGGER.info("base range recording started | duration_s=90 current_raw=%s", current)
        return {"ok": True, "message": self._message}

    def _finish_base_calibration(self, confirmation: str) -> dict[str, Any]:
        expected = CONTROL_CONFIRMATION_CODE
        if confirmation != expected:
            raise ControlError(f"Confirmation must exactly match: {expected}")
        return self._save_base_calibration(automatic=False)

    def _save_base_calibration(self, *, automatic: bool) -> dict[str, Any]:
        with self._lock:
            session = self._base_calibration
            if session is None or self._base_calibration_state != "RECORDING":
                raise ControlError("Base calibration range recording is not active.")
            mins = dict(self._base_calibration_mins)
            maxes = dict(self._base_calibration_maxes)
            too_small = [
                joint
                for joint in BASE_CALIBRATION_MOTORS
                if joint not in mins
                or joint not in maxes
                or maxes[joint] - mins[joint] < BASE_CALIBRATION_MIN_RAW_SPAN
            ]
            if too_small:
                names = ", ".join(too_small)
                message = (
                    f"These joints were not moved through enough range: {names}. "
                    "Run the 90-second range capture again."
                )
                if automatic:
                    self._base_calibration_state = "RANGE_INCOMPLETE"
                    self._base_calibration_started_at = None
                    self._base_calibration_error = message
                    self._message = message
                    LOGGER.warning(
                        "base range validation failed | joints=%s mins=%s maxes=%s",
                        names,
                        mins,
                        maxes,
                    )
                    return {"ok": False, "message": message, "missing": too_small}
                raise ControlError(message)
            self._base_calibration_state = "SAVING"
            self._message = "Saving six-axis base calibration"
        LOGGER.info(
            "base calibration save started | automatic=%s mins=%s maxes=%s",
            automatic,
            mins,
            maxes,
        )
        try:
            session.finish(mins, maxes)
        except Exception as exc:
            self._fail_base_calibration(f"Could not save base calibration: {exc}")
            raise ControlError(self._message) from exc
        with self._lock:
            self._base_calibration = None
            self._base_calibration_state = "COMPLETE"
            self._base_calibration_started_at = None
            self._base_calibration_cancel_requested = None
            self._base_calibration_error = None
            self._safe_profile = None
            self._pending_fixed_positions = None
            self._robot_state = "DISCONNECTED"
            self._error = None
            self._message = "Base calibration saved. You can now connect the robot."
        LOGGER.info("base calibration saved | automatic=%s", automatic)
        return {"ok": True, "message": self._message}

    def _cancel_base_calibration(self, reason: str) -> dict[str, Any]:
        LOGGER.warning("base calibration cancellation requested | reason=%s", reason)
        with self._lock:
            session = self._base_calibration
            if session is None:
                self._base_calibration_state = "IDLE"
                return {"ok": True, "message": "Base calibration is not active"}
            self._base_calibration_state = "CANCELLING"
        try:
            session.cancel()
        except Exception as exc:
            with self._lock:
                self._base_calibration_state = "FAULT"
                self._base_calibration_error = str(exc)
                self._robot_state = "FAULT"
                self._error = f"Calibration cleanup failed; turn off robot power: {exc}"
                self._message = self._error
            raise ControlError(self._error) from exc
        with self._lock:
            self._base_calibration = None
            self._base_calibration_state = "IDLE"
            self._base_calibration_started_at = None
            self._base_calibration_cancel_requested = None
            self._robot_state = "DISCONNECTED"
            self._message = f"Base calibration cancelled: {reason}"
        LOGGER.info("base calibration cancelled | reason=%s", reason)
        return {"ok": True, "message": self._message}

    def _fail_base_calibration(self, message: str) -> None:
        LOGGER.error("base calibration failed | error=%s", message)
        with self._lock:
            session = self._base_calibration
        cleanup_error = None
        if session is not None:
            try:
                session.cancel()
            except Exception as exc:
                cleanup_error = str(exc)
        with self._lock:
            self._base_calibration = None
            self._base_calibration_state = "FAULT"
            self._base_calibration_started_at = None
            self._base_calibration_error = (
                message if cleanup_error is None else f"{message}; cleanup: {cleanup_error}"
            )
            self._robot_state = "FAULT"
            self._error = self._base_calibration_error
            self._message = self._error

    def _poll_base_calibration(self, now: float) -> None:
        with self._lock:
            state = self._base_calibration_state
            if state not in {
                "WAITING_MIDDLE",
                "MIDDLE_CAPTURED",
                "RECORDING",
                "RANGE_INCOMPLETE",
            }:
                return
            cancel_reason = self._base_calibration_cancel_requested
            if cancel_reason is not None:
                self._base_calibration_cancel_requested = None
            started_at = self._base_calibration_started_at
            if (
                cancel_reason is None
                and now - self._base_calibration_last_poll < BASE_CALIBRATION_POLL_INTERVAL_S
            ):
                return
            self._base_calibration_last_poll = now
            session = self._base_calibration
        if cancel_reason is not None:
            self._cancel_base_calibration(cancel_reason)
            return
        if session is None:
            return
        try:
            current = session.read_raw_positions()
        except Exception as exc:
            self._fail_base_calibration(f"Could not read calibration positions: {exc}")
            return
        with self._lock:
            self._base_calibration_current = dict(current)
            if state == "RECORDING":
                for joint in BASE_CALIBRATION_MOTORS:
                    value = int(current[joint])
                    if not _valid_base_calibration_sample(joint, value):
                        continue
                    if joint not in self._base_calibration_mins:
                        self._base_calibration_mins[joint] = value
                        self._base_calibration_maxes[joint] = value
                    else:
                        self._base_calibration_mins[joint] = min(
                            self._base_calibration_mins[joint], value
                        )
                        self._base_calibration_maxes[joint] = max(
                            self._base_calibration_maxes[joint], value
                        )
            recording_complete = bool(
                state == "RECORDING"
                and started_at is not None
                and now - started_at >= BASE_CALIBRATION_TIMEOUT_S
            )
        if recording_complete:
            LOGGER.info("base range 90-second timer completed; validating and saving")
            try:
                self._save_base_calibration(automatic=True)
            except Exception as exc:
                LOGGER.exception("automatic base calibration save failed | error=%s", exc)

    def _connect_robot(
        self, confirmation: str, *, client_id: str | None = None, port: Any = None
    ) -> dict[str, Any]:
        expected = CONTROL_CONFIRMATION_CODE
        if not self.robot_allowed:
            raise ControlError("This server was started in preview-only mode.")
        if confirmation != expected:
            raise ControlError(f"Confirmation must exactly match: {expected}")
        with self._lock:
            if not self._lease_valid_locked(client_id, time.monotonic()):
                raise ControlError("The browser control lease expired before connection.")
            if self._base_calibration is not None or self._base_calibration_state in {
                "STARTING",
                "WAITING_MIDDLE",
                "MIDDLE_CAPTURED",
                "RECORDING",
                "RANGE_INCOMPLETE",
                "SAVING",
                "CANCELLING",
            }:
                raise ControlError("Finish or cancel base calibration before connecting the robot.")
            if self._robot is not None:
                raise ControlError("Robot is already connected or connecting.")
            self._select_follower_port(port)
            self._robot_state = "CONNECTING"
            self._message = f"Connecting {self.config.robot.id} on {self.config.robot.port}"
            self._error = None

        adapter = SO101RobotAdapter(self.config.robot)
        try:
            initial = adapter.connect()
            connected_at = time.monotonic()
            fingerprint = adapter.calibration_fingerprint()
            companion_limits = adapter.normalized_joint_limits()
            scales = getattr(adapter, "relative_degree_scales", lambda: {})()
            controller = MotionController(initial, self.config.mapping, self.config.safety)
            profile = None
            profile_error = None
            pending_fixed = None
            if self.config.safety.skip_safe_range_calibration:
                controlled_limits = {
                    joint: tuple(self.config.safety.absolute_limits[joint])
                    for joint in self.config.mapping.controlled_joints
                }
                fixed_positions = {
                    joint: float(initial[joint])
                    for joint in self.config.mapping.fixed_joints.names
                }
                profile = SafeRangeProfile.create(
                    robot_id=self.config.robot.id,
                    calibration_fingerprint=fingerprint,
                    controlled_limits=controlled_limits,
                    fixed_positions=fixed_positions,
                    startup_positions=initial,
                    require_startup_middle=False,
                )
                controller = MotionController(
                    initial,
                    self.config.mapping,
                    self.config.safety,
                    dynamic_limits=profile.controlled_limits,
                    fixed_override=profile.fixed_positions,
                )
                pending_fixed = dict(fixed_positions)
                LOGGER.warning(
                    "safe-range capture skipped in test mode | fixed=%s controlled_limits=%s",
                    fixed_positions,
                    controlled_limits,
                )
            elif self.profile_path is not None:
                try:
                    candidate = load_safe_range_profile(self.profile_path)
                    if candidate is not None:
                        if candidate.robot_id != self.config.robot.id:
                            raise ValueError("Saved safe range belongs to a different robot id.")
                        if candidate.calibration_fingerprint != fingerprint:
                            raise ValueError(
                                "LeRobot calibration changed; collect the safe range again."
                            )
                        controller = MotionController(
                            initial,
                            self.config.mapping,
                            self.config.safety,
                            dynamic_limits=candidate.controlled_limits,
                            fixed_override=candidate.fixed_positions,
                        )
                        profile = candidate
                        pending_fixed = dict(candidate.fixed_positions)
                except Exception as exc:
                    profile_error = str(exc)
        except Exception as exc:
            adapter.disconnect()
            with self._lock:
                self._robot_state = "DISCONNECTED"
                self._error = f"Robot connection failed: {exc}"
                self._message = self._error
            raise

        with self._lock:
            self._robot = adapter
            self._controller = controller
            self._initial = dict(initial)
            self._connection_positions = dict(initial)
            self._companion_mechanical_limits = companion_limits
            self._degree_scales = scales if isinstance(scales, dict) else {}
            self._vision_feedback.clear()
            self._vision_feedback.append(RobotSample(connected_at, tuple(initial.items())))
            self._last_action = controller.hold()
            self._calibration_fingerprint = fingerprint
            self._safe_profile = profile
            self._safe_profile_error = profile_error
            self._pending_fixed_positions = pending_fixed
            self._range_state = "IDLE"
            self._range_started_at = None
            self._range_cancel_requested = None
            self._range_current = dict(initial)
            self._agent_recovery_positions = None
            self._agent_recovery_joints = ()
            self._agent_return_verified = False
            self._agent_hold_pending = False
            self._agent_raw_hold_pending = False
            self._agent_pending_hold_joints = None
            self._range_mins.clear()
            self._range_maxes.clear()
            self._neutral = None
            self._clear_neutral_samples_locked()
            self._collecting_neutral = False
            self._pet_restore_positions = None
            self._agent_motion_state = "IDLE"
            self._agent_motion_message = "No Agent motion is active"
            self._agent_motion_error = None
            self._agent_measured_speeds.clear()
            self._agent_cycle_s = None
            self._agent_feedback_sample = None
            self._robot_state = "CONNECTED_DISARMED"
            self._message = (
                "Robot connected in TEST MODE; Agent gestures are available now; "
                "collect human neutral pose only before visual following"
                if self.config.safety.skip_safe_range_calibration
                else "Robot connected; safe range ready; Agent gestures are available now; "
                "collect human neutral pose only before visual following"
                if profile is not None
                else "Robot connected; confirm ID1-ID2 and collect the ID3-ID6 safe range"
            )
        return {"ok": True, "message": self._message}

    def _clear_neutral_samples_locked(self) -> None:
        for samples in self._neutral_samples.values():
            samples.clear()

    def _neutral_progress_locked(self) -> dict[str, int]:
        return {feature: len(self._neutral_samples[feature]) for feature in CONTROL_FEATURES}

    def _finish_neutral_locked(self, current: PoseFeatures) -> None:
        def channel_median(name: str) -> float:
            values = self._neutral_samples[name]
            if name != "hand_roll":
                return float(statistics.median(values))
            # Circular mean avoids a false midpoint when samples straddle -1/+1.
            sine = statistics.fmean(math.sin(value * math.pi) for value in values)
            cosine = statistics.fmean(math.cos(value * math.pi) for value in values)
            return math.atan2(sine, cosine) / math.pi

        self._neutral = PoseFeatures(
            pan=current.pan,
            lift=channel_median("lift"),
            elbow=channel_median("elbow"),
            center_x=current.center_x,
            hand_roll=channel_median("hand_roll"),
            hand_open=channel_median("hand_open"),
        )
        self._clear_neutral_samples_locked()
        self._collecting_neutral = False
        self._neutral_started_at = None
        self._neutral_last_features = current
        self._neutral_collection_error = None
        self._message = "Neutral channels ready; robot remains DISARMED"
        LOGGER.info("30-second human neutral-pose capture completed")

    def _capture_fixed_positions(self, confirmation: str) -> dict[str, Any]:
        if self.config.safety.skip_safe_range_calibration:
            raise ControlError(
                "Safe-range capture is disabled in test mode; continue to neutral-pose collection."
            )
        expected = CONTROL_CONFIRMATION_CODE
        if confirmation != expected:
            raise ControlError(f"Confirmation must exactly match: {expected}")
        self.disarm("fixed-position confirmation started")
        with self._lock:
            adapter = self._robot
            if adapter is None or not adapter.connected:
                raise ControlError("Robot is not connected.")
            if self._range_state != "IDLE":
                raise ControlError("Finish or cancel safe-range capture first.")
            if self._robot_state != "CONNECTED_DISARMED":
                raise ControlError(f"Robot state does not allow fixed capture: {self._robot_state}")
            self._range_state = "STARTING"
            self._range_cancel_requested = None
            self._safe_profile = None
            self._safe_profile_error = None
            self._neutral = None
            self._neutral_collection_error = None
        try:
            positions = adapter.begin_fixed_positioning(self.config.mapping.fixed_joints.names)
        except Exception:
            with self._lock:
                self._range_state = "IDLE"
            raise
        now = time.monotonic()
        with self._lock:
            self._range_state = "POSITIONING_FIXED"
            self._robot_state = "FIXED_POSITIONING"
            self._fixed_position_started_at = now
            self._range_last_poll = now
            self._range_current = dict(positions)
            self._message = (
                "ID1-ID2 torque released for 10 seconds; move them to the desired fixed pose."
            )
        LOGGER.info(
            "fixed-position stage started | duration_s=10 current=%s",
            {joint: positions[joint] for joint in self.config.mapping.fixed_joints.names},
        )
        return {"ok": True, "message": self._message}

    def _begin_controlled_range(self, adapter: SO101RobotAdapter) -> dict[str, float]:
        with self._lock:
            self._range_state = "STARTING"
            self._range_cancel_requested = None
            self._safe_profile = None
            self._safe_profile_error = None
            self._neutral = None
            self._neutral_collection_error = None
        try:
            positions = adapter.begin_manual_range(self.config.mapping.controlled_joints)
        except Exception:
            with self._lock:
                self._range_state = "IDLE"
                self._robot_state = "CONNECTED_DISARMED"
            raise
        now = time.monotonic()
        with self._lock:
            self._range_state = "RECORDING"
            self._robot_state = "RANGE_RECORDING"
            self._range_started_at = now
            self._range_last_poll = now
            self._range_current = dict(positions)
            self._range_mins = {
                joint: float(positions[joint])
                for joint in self.config.mapping.controlled_joints
            }
            self._range_maxes = dict(self._range_mins)
            self._message = (
                "ID1-ID2 locked. ID3-ID6 torque released for a 60-second safe-range capture."
            )
        LOGGER.info(
            "ID3-ID6 safe-range recording started | duration_s=60 current=%s",
            {joint: positions[joint] for joint in self.config.mapping.controlled_joints},
        )
        return positions

    def _start_safe_range(
        self,
        confirmation: str,
        *,
        client_id: str | None = None,
        submitted_epoch: int | None = None,
    ) -> dict[str, Any]:
        if self.config.safety.skip_safe_range_calibration:
            raise ControlError(
                "Safe-range capture is disabled in test mode; continue to neutral-pose collection."
            )
        expected = CONTROL_CONFIRMATION_CODE
        if confirmation != expected:
            raise ControlError(f"Confirmation must exactly match: {expected}")
        with self._send_lock:
            now = time.monotonic()
            with self._lock:
                if not self._lease_valid_locked(client_id, now):
                    raise ControlError("The browser control lease expired before range capture.")
                if submitted_epoch is None or submitted_epoch != self._epoch:
                    raise ControlError(
                        "Safe-range start was cancelled by a newer STOP/DISARM action."
                    )
            self.disarm("safe-range capture started")
            with self._lock:
                adapter = self._robot
                if adapter is None or not adapter.connected:
                    raise ControlError("Robot is not connected.")
                if self._robot_state != "CONNECTED_DISARMED" or self._range_state != "IDLE":
                    raise ControlError("Robot must be connected and DISARMED before range capture.")
                if self._pending_fixed_positions is None:
                    raise ControlError("Confirm the ID1-ID2 fixed positions first.")
                if self._collecting_neutral:
                    raise ControlError("Neutral-pose collection must finish before range capture.")
            self._begin_controlled_range(adapter)
        return {"ok": True, "message": self._message}

    def _poll_safe_range(self, now: float) -> None:
        with self._lock:
            state = self._range_state
            if state not in {"POSITIONING_FIXED", "RECORDING", "WAITING_RETURN"}:
                return
            cancel_reason = self._range_cancel_requested
            if cancel_reason is not None:
                self._range_cancel_requested = None
            started_at = (
                self._fixed_position_started_at
                if state == "POSITIONING_FIXED"
                else self._range_started_at
            )
            if cancel_reason is None and now - self._range_last_poll < RANGE_POLL_INTERVAL_S:
                return
            self._range_last_poll = now
            adapter = self._robot
        if cancel_reason is not None:
            self._cancel_safe_range(cancel_reason)
            return
        if adapter is None:
            return
        try:
            positions = adapter.read_positions()
        except Exception as exc:
            try:
                self._cancel_safe_range("range position read failed; values were not saved")
            except Exception as restore_exc:
                with self._lock:
                    self._robot_state = "FAULT"
                    self._error = (
                        "Range read and torque restore both failed. Support the arm and use "
                        f"the physical power switch: {exc}; restore: {restore_exc}"
                    )
                    self._message = self._error
            return
        with self._lock:
            self._range_current = dict(positions)
            if state == "RECORDING":
                for joint in self.config.mapping.controlled_joints:
                    value = float(positions[joint])
                    self._range_mins[joint] = min(self._range_mins[joint], value)
                    self._range_maxes[joint] = max(self._range_maxes[joint], value)
            fixed_complete = bool(
                state == "POSITIONING_FIXED"
                and started_at is not None
                and now - started_at >= FIXED_POSITION_TIMEOUT_S
            )
            range_complete = bool(
                state == "RECORDING"
                and started_at is not None
                and now - started_at >= RANGE_CAPTURE_TIMEOUT_S
            )

        if fixed_complete:
            try:
                locked_positions = adapter.finish_fixed_positioning(
                    self.config.mapping.fixed_joints.names
                )
            except Exception as exc:
                with self._lock:
                    self._range_state = "FAULT"
                    self._robot_state = "FAULT"
                    self._error = (
                        "Could not safely lock ID1-ID2 after positioning. Support the arm "
                        "and use the physical power switch: " + str(exc)
                    )
                    self._message = self._error
                LOGGER.exception("ID1-ID2 fixed-position lock failed | error=%s", exc)
                return
            fixed = {
                joint: float(locked_positions[joint])
                for joint in self.config.mapping.fixed_joints.names
            }
            with self._lock:
                self._pending_fixed_positions = fixed
                self._fixed_position_started_at = None
                self._range_current = dict(locked_positions)
                self._message = "ID1-ID2 locked; starting ID3-ID6 range capture"
            LOGGER.info("ID1-ID2 fixed positions locked | positions=%s", fixed)
            try:
                self._begin_controlled_range(adapter)
            except Exception as exc:
                with self._lock:
                    self._range_state = "FAULT"
                    self._robot_state = "FAULT"
                    self._error = f"Could not start ID3-ID6 range capture: {exc}"
                    self._message = self._error
                LOGGER.exception("automatic ID3-ID6 range start failed | error=%s", exc)
            return

        if range_complete:
            with self._lock:
                if self._range_state == "RECORDING":
                    self._range_state = "WAITING_RETURN"
                    self._range_started_at = None
                    self._robot_state = "RANGE_WAITING_RETURN"
                    self._message = (
                        "60-second range captured. Return ID3-ID6 to a comfortable middle "
                        "position, then save and lock."
                    )
            LOGGER.info(
                "ID3-ID6 60-second range complete | mins=%s maxes=%s",
                self._range_mins,
                self._range_maxes,
            )

    def _finish_safe_range(self, confirmation: str) -> dict[str, Any]:
        if self.config.safety.skip_safe_range_calibration:
            raise ControlError(
                "Safe-range capture is disabled in test mode; continue to neutral-pose collection."
            )
        expected = CONTROL_CONFIRMATION_CODE
        if confirmation != expected:
            raise ControlError(f"Confirmation must exactly match: {expected}")
        with self._lock:
            if self._range_state != "WAITING_RETURN":
                raise ControlError(
                    "Wait for the 60-second capture, then return ID3-ID6 to middle before saving."
                )
            adapter = self._robot
            fixed = dict(self._pending_fixed_positions or {})
            mins = dict(self._range_mins)
            maxes = dict(self._range_maxes)
            fingerprint = self._calibration_fingerprint
            self._range_state = "FINISHING"
            self._message = "Saving safe range and locking ID3-ID6 at the current middle pose"
        LOGGER.info(
            "safe-range save started | fixed=%s mins=%s maxes=%s",
            fixed,
            mins,
            maxes,
        )
        if adapter is None or fingerprint is None:
            raise ControlError("Robot calibration information is unavailable.")

        # Read and validate the proposed return pose while ID3-ID6 are still
        # torque-free.  A correctable pose/profile error must not discard the
        # completed 60-second capture or force the operator to repeat ID1-ID2.
        try:
            positions = adapter.read_positions()
        except Exception as exc:
            with self._lock:
                self._range_state = "WAITING_RETURN"
                self._robot_state = "RANGE_WAITING_RETURN"
                self._safe_profile_error = str(exc)
                self._message = (
                    "Safe range is still captured, but the current return pose could not be read. "
                    "Keep supporting the arm and try Save again: " + str(exc)
                )
            raise ControlError(self._message) from exc

        limits: dict[str, tuple[float, float]] = {}
        for joint in self.config.mapping.controlled_joints:
            absolute_low, absolute_high = self.config.safety.absolute_limits[joint]
            limits[joint] = (
                max(float(mins[joint]), absolute_low),
                min(float(maxes[joint]), absolute_high),
            )

        try:
            profile = SafeRangeProfile.create(
                robot_id=self.config.robot.id,
                calibration_fingerprint=fingerprint,
                controlled_limits=limits,
                fixed_positions=fixed,
                startup_positions=positions,
            )
            controller = MotionController(
                positions,
                self.config.mapping,
                self.config.safety,
                dynamic_limits=profile.controlled_limits,
                fixed_override=profile.fixed_positions,
            )
        except Exception as exc:
            with self._lock:
                self._range_current = dict(positions)
                self._range_state = "WAITING_RETURN"
                self._range_started_at = None
                self._robot_state = "RANGE_WAITING_RETURN"
                self._safe_profile_error = str(exc)
                self._message = (
                    f"Safe range is still captured: {exc} "
                    "Adjust ID3-ID6 and click Save again; ID1-ID2 and the 60-second data were kept."
                )
            raise ControlError(self._message) from exc

        try:
            # Use the exact pose that passed validation as the new Goal_Position
            # before restoring torque, so validation and locking cannot disagree.
            positions = adapter.finish_manual_range(
                self.config.mapping.controlled_joints,
                positions=positions,
            )
        except Exception as exc:
            with self._lock:
                self._range_state = "FAULT"
                self._robot_state = "FAULT"
                self._error = (
                    "Could not establish a current-position goal before restoring torque. "
                    "Support the arm and use the physical power switch: " + str(exc)
                )
                self._message = self._error
            raise ControlError(self._error) from exc

        try:
            if self.profile_path is not None:
                save_safe_range_profile(self.profile_path, profile)
        except Exception as exc:
            # The pose itself was valid, but persistence failed after torque was
            # restored.  Release ID3-ID6 again so the operator can safely remain
            # in the return-and-save step and retry without losing the capture.
            try:
                released_positions = adapter.begin_manual_range(
                    self.config.mapping.controlled_joints
                )
            except Exception as release_exc:
                with self._lock:
                    self._range_state = "FAULT"
                    self._robot_state = "FAULT"
                    self._error = (
                        "Safe-range file could not be saved and ID3-ID6 could not be "
                        "returned to torque-free mode. Support the arm and use the physical "
                        f"power switch: save={exc}; release={release_exc}"
                    )
                    self._message = self._error
                raise ControlError(self._error) from release_exc
            with self._lock:
                self._range_current = dict(released_positions)
                self._range_state = "WAITING_RETURN"
                self._range_started_at = None
                self._robot_state = "RANGE_WAITING_RETURN"
                self._safe_profile_error = str(exc)
                self._message = (
                    f"Safe range is still captured but could not be saved: {exc}. "
                    "ID3-ID6 were released again; correct the problem and click Save again."
                )
            raise ControlError(self._message) from exc

        with self._lock:
            self._controller = controller
            self._initial = dict(positions)
            self._last_action = controller.hold()
            self._range_current = dict(positions)
            self._range_state = "IDLE"
            self._range_started_at = None
            self._range_cancel_requested = None
            self._robot_state = "CONNECTED_DISARMED"
            self._safe_profile = profile
            self._safe_profile_error = None
            self._neutral = None
            self._clear_neutral_samples_locked()
            self._collecting_neutral = False
            self._message = (
                "Safe range saved; Agent gestures are available now; "
                "collect human neutral pose only before visual following"
            )
        LOGGER.info("safe range saved and ID3-ID6 locked | current=%s", positions)
        return {"ok": True, "message": self._message}

    def _cancel_safe_range(self, reason: str) -> dict[str, Any]:
        if self.config.safety.skip_safe_range_calibration:
            return {
                "ok": True,
                "message": "Safe-range capture is disabled in test mode",
            }
        LOGGER.warning("safe-range cancellation requested | reason=%s", reason)
        with self._lock:
            if self._range_state not in {
                "POSITIONING_FIXED",
                "RECORDING",
                "STARTING",
                "WAITING_RETURN",
                "FINISHING",
            }:
                return {"ok": True, "message": "Safe-range capture is not active"}
            adapter = self._robot
            self._range_state = "FINISHING"
        if adapter is None:
            raise ControlError("Robot is unavailable while restoring range-capture torque.")
        try:
            if adapter.fixed_positioning_active:
                positions = adapter.finish_fixed_positioning(
                    self.config.mapping.fixed_joints.names
                )
            elif adapter.manual_range_active:
                positions = adapter.finish_manual_range(
                    self.config.mapping.controlled_joints
                )
            else:
                positions = adapter.read_positions()
        except Exception as exc:
            with self._lock:
                self._range_state = "FAULT"
                self._robot_state = "FAULT"
                self._error = (
                    "Could not safely restore torque after cancelling range capture. "
                    "Support the arm and use the physical power switch: " + str(exc)
                )
                self._message = self._error
            raise ControlError(self._error) from exc
        try:
            controller = MotionController(positions, self.config.mapping, self.config.safety)
        except Exception:
            controller = None
        with self._lock:
            if controller is not None:
                self._controller = controller
            self._initial = dict(positions)
            self._last_action = dict(positions)
            self._range_current = dict(positions)
            self._range_state = "IDLE"
            self._range_started_at = None
            self._fixed_position_started_at = None
            self._range_cancel_requested = None
            self._robot_state = "CONNECTED_DISARMED"
            self._safe_profile = None
            self._range_mins.clear()
            self._range_maxes.clear()
            self._neutral = None
            self._clear_neutral_samples_locked()
            self._collecting_neutral = False
            self._message = f"Safe-range capture stopped: {reason}"
        LOGGER.info("safe-range capture cancelled and torque restored | reason=%s", reason)
        return {"ok": True, "message": self._message}

    def _disconnect_robot(
        self, confirmation: str, *, client_id: str | None = None
    ) -> dict[str, Any]:
        expected = CONTROL_CONFIRMATION_CODE
        if confirmation != expected:
            raise ControlError(f"Confirmation must exactly match: {expected}")
        with self._lock:
            range_active = self._range_state in {
                "POSITIONING_FIXED",
                "STARTING",
                "RECORDING",
                "WAITING_RETURN",
                "FINISHING",
            }
        if range_active:
            self._cancel_safe_range("disconnect requested; values were not saved")
        with self._send_lock:
            with self._lock:
                if not self._lease_valid_locked(client_id, time.monotonic()):
                    raise ControlError(
                        "The browser control lease expired before torque release."
                    )
                adapter = self._robot
                if adapter is None:
                    raise ControlError("Robot is not connected.")
                self._robot_state = "DISCONNECTING"
            self.disarm("disconnect requested")
            with self._lock:
                self._message = "Disconnecting and releasing torque"
        try:
            adapter.disconnect()
        except Exception as exc:
            with self._lock:
                self._robot_state = "FAULT"
                self._error = f"Robot disconnect failed: {exc}"
                self._message = self._error
            raise
        preview_controller = MotionController(
            preview_initial_positions(), self.config.mapping, self.config.safety
        )
        with self._lock:
            self._robot = None
            self._controller = preview_controller
            self._initial = dict(preview_controller.initial)
            self._connection_positions = None
            self._companion_mechanical_limits = None
            self._degree_scales.clear()
            self._vision_feedback.clear()
            self._last_action = preview_controller.hold()
            self._calibration_fingerprint = None
            self._safe_profile = None
            self._safe_profile_error = None
            self._pending_fixed_positions = None
            self._range_state = "IDLE"
            self._range_started_at = None
            self._range_cancel_requested = None
            self._range_current = None
            self._agent_recovery_positions = None
            self._agent_recovery_joints = ()
            self._agent_return_verified = False
            self._agent_hold_pending = False
            self._agent_raw_hold_pending = False
            self._agent_pending_hold_joints = None
            self._range_mins.clear()
            self._range_maxes.clear()
            self._neutral = None
            self._clear_neutral_samples_locked()
            self._collecting_neutral = False
            self._pet_restore_positions = None
            self._agent_motion_state = "IDLE"
            self._agent_motion_message = "No Agent motion is active"
            self._agent_motion_error = None
            self._robot_state = "DISCONNECTED"
            self._error = None
            self._message = "Robot disconnected; torque was released"
        return {"ok": True, "message": self._message}

    def _start_neutral_collection(self) -> dict[str, Any]:
        with self._send_lock, self._lock:
            if self._agent_plan is not None:
                raise ControlError(
                    "Finish or cancel the active Agent motion before neutral-pose collection."
                )
            if self._release_pending:
                raise ControlError(
                    "Torque release is queued or in progress; neutral-pose collection is not allowed."
                )
            if self._preview_state != "RUNNING":
                raise ControlError("请先连接相机，等预览画面出现后再采集中立姿势。")
            if self.robot_allowed and self._safe_profile is None:
                raise ControlError("Complete and save the servo safe-range calibration first.")
            if self._range_state != "IDLE":
                raise ControlError("Finish or cancel safe-range capture first.")
            # Validation and capture start must stay ordered with camera disconnect.
            self.disarm("neutral collection started")
            self._neutral = None
            self._clear_neutral_samples_locked()
            self._collecting_neutral = True
            self._neutral_started_at = time.monotonic()
            self._neutral_last_features = None
            self._neutral_collection_error = None
            self._message = "中立姿势采集已开始，请让右肩、右肘和右手入镜。"
        LOGGER.info("human neutral-pose capture started | duration_s=%s", NEUTRAL_CAPTURE_TIMEOUT_S)
        return {"ok": True, "message": self._message}

    def _arm(
        self,
        confirmation: str,
        *,
        client_id: str | None = None,
        submitted_epoch: int | None = None,
    ) -> dict[str, Any]:
        expected = CONTROL_CONFIRMATION_CODE
        if confirmation != expected:
            raise ControlError(f"Confirmation must exactly match: {expected}")
        stop_sequence = self._stop_sequence
        now = time.monotonic()
        with self._lock:
            if (
                not client_id
                or self._operator_client != client_id
                or now - self._operator_heartbeat > self.lease_timeout_s
            ):
                raise ControlError("The browser control lease expired before final ARM.")
            if submitted_epoch is None or submitted_epoch != self._epoch:
                raise ControlError("ARM was cancelled by a newer STOP/DISARM action.")
            if self._agent_plan is not None:
                raise ControlError("Finish or cancel the active Agent motion before ARM.")
            if self._release_pending:
                raise ControlError("Torque release is queued or in progress; ARM is not allowed.")
            if self._robot is None or not self._robot.connected:
                raise ControlError("Robot is not connected.")
            if self._robot_state != "CONNECTED_DISARMED":
                raise ControlError(f"Robot state does not allow ARM: {self._robot_state}")
            if self._safe_profile is None:
                raise ControlError("Servo safe-range calibration is incomplete.")
            if self._collecting_neutral or self._neutral is None:
                raise ControlError("Neutral-pose collection is incomplete.")
            if self._preview_state != "RUNNING":
                raise ControlError("Camera/pose preview is not running for visual following.")
            if self._latest_features is None or self._last_pose_time is None:
                raise ControlError("No reliable pose is available.")
            if now - self._last_pose_time > self.config.safety.tracking_timeout_s:
                raise ControlError("Pose frame is stale.")
            if self._valid_streak < self.config.safety.valid_frames_before_arm:
                raise ControlError("Pose has not been stable for enough consecutive frames.")
            if self._error is not None:
                raise ControlError(f"A runtime fault must be resolved first: {self._error}")
            # Connecting accepts a wider, mechanically valid startup pose. It
            # must not authorize powered human following outside working limits.
            measured = self._robot.read_positions()
            limits = self.agent_joint_limits()
            for joint in self.config.mapping.controlled_joints:
                try:
                    position = float(measured[joint])
                except (KeyError, TypeError, ValueError, OverflowError) as exc:
                    raise ControlError(f"{joint} 缺少有效位置反馈，无法启动人体跟随。") from exc
                low, high = limits[joint]
                if not math.isfinite(position) or not low <= position <= high:
                    raise ControlError(f"{joint} 实测位置 {position:.2f} 不在动作范围 [{low:.2f}, {high:.2f}]，无法启动人体跟随。")
            if not self._lease_valid_locked(client_id, time.monotonic()):
                raise ControlError("The browser control lease expired while checking ARM positions.")
            if self._stop_sequence != stop_sequence or submitted_epoch != self._epoch:
                raise ControlError("ARM was cancelled by a STOP during position checking.")
            self._range_current = dict(measured)
            self._vision_feedback.append(RobotSample(time.monotonic(), tuple(measured.items())))
            self._controller.reset_to(measured)
            self._motion_stop.clear()
            self._epoch += 1
            self._armed = True
            self._robot_state = "ARMED"
            self._message = "ARMED: following human pose"
        LOGGER.warning("ARMED | human-following motion enabled")
        return {"ok": True, "message": self._message}

    def _lease_watchdog(self, now: float) -> None:
        expired = False
        with self._lock:
            if (
                self._operator_client is not None
                and now - self._operator_heartbeat > self.lease_timeout_s
            ):
                self._operator_client = None
                self._epoch += 1
                expired = (self._armed or self._agent_plan is not None or self._companion_client is not None
                           or self._gaze_client is not None)
                # Do not cancel torque-free/manual calibration here. Browser prompt()
                # blocks its own heartbeat timer, and the same local tab will
                # reacquire the lease on its next API request. Powered following is
                # still disarmed immediately when ``expired`` is true.
            expired_camera_owner = self._camera_owner if (
                self._camera_owner is not None and not self._lease_valid_locked(self._camera_owner, now)
            ) else None
        if expired:
            self.disarm("browser heartbeat lost")
        if expired_camera_owner is not None:
            self.disconnect_camera(expired_owner=expired_camera_owner)

    def _update_tracking(
        self, detection: PoseDetection, now: float, *, stop: threading.Event | None = None,
        captured_at: float | None = None,
    ) -> PoseDetection:
        features = detection.features
        valid_features = frozenset(set(detection.valid_features) & set(CONTROL_FEATURES))
        proximity = estimate_visual_proximity(
            detection,
            aspect_ratio=self.config.camera.width / self.config.camera.height,
        )
        with self._lock:
            if stop is not None and stop.is_set():
                return detection
            if (
                features is not None
                and "center_x" in detection.valid_features
                and self._last_center_x is not None
            ):
                if abs(features.center_x - self._last_center_x) > self.config.safety.max_person_center_jump:
                    detection = replace(
                        detection, features=None, reason="person changed", valid_features=frozenset(),
                    )
                    features = None
                    valid_features = frozenset()
                    self._last_center_x = None

            hard_fault = detection.reason in {"person changed", "multiple people"}
            if set(detection.failed_channels) & {"pose", "hand"}:
                # 旧人体遥操作不能在距离通道报错的帧重新解锁。其他视觉特征仍可读。
                valid_features = frozenset()
            if features is not None and valid_features:
                if "center_x" in detection.valid_features:
                    self._last_center_x = features.center_x
                self._last_pose_time = now
                for feature in valid_features:
                    self._feature_last_seen[feature] = now
                self._valid_streak += 1
            else:
                self._valid_streak = 0

            # 单帧丢脸或多人进入也会使上一次勾选失效，即使在两次页面轮询之间。
            if (not detection.head_verified or detection.head_source != "face"
                    or detection.head_track_id != self._detection.head_track_id
                    or detection.scene_count != 1 or hard_fault
                    or (captured_at is not None and self._companion_frame_at is not None
                        and captured_at - self._companion_frame_at > .25)):
                self._vision_subject += 1
            self._detection = detection
            self._companion_frame_at = captured_at
            self._companion_processed_at = now
            self._latest_features = features
            self._latest_valid_features = valid_features
            # “未看到关节”和“检测器失效”不同。异常时不能让上一帧的近距离警告消失。
            # 本帧如果获得更强的停止证据，它始终优先。
            if detection.failed_channels and proximity.state != "TOO_CLOSE":
                if self._visual_proximity.state == "TOO_CLOSE":
                    proximity = self._visual_proximity
                elif set(detection.failed_channels) & {"pose", "hand"}:
                    proximity = VisualProximity("UNKNOWN", "visual distance detector unavailable")
                elif self._visual_proximity.state == "SLOW" and proximity.state == "SAFE":
                    proximity = self._visual_proximity
            self._visual_proximity = proximity
            self._visual_proximity_time = now
            if proximity.state in {"SAFE", "SLOW"}:
                self._last_safe_visual_time = now
            powered_motion_active = self._armed
            timed_out = bool(
                self._armed
                and self._last_pose_time is not None
                and now - self._last_pose_time > self.config.safety.tracking_timeout_s
            )
            base_calibration_active = self._base_calibration_state in {
                "STARTING",
                "WAITING_MIDDLE",
                "MIDDLE_CAPTURED",
                "RECORDING",
                "RANGE_INCOMPLETE",
                "SAVING",
            }
            manual_servo_calibration_active = bool(
                base_calibration_active
                or self._range_state
                in {"POSITIONING_FIXED", "STARTING", "RECORDING", "WAITING_RETURN"}
            )

            if hard_fault and self._collecting_neutral:
                self._clear_neutral_samples_locked()
            elif self._collecting_neutral and features is not None:
                self._neutral_last_features = features
                for feature in valid_features:
                    self._neutral_samples[feature].append(float(getattr(features, feature)))

            neutral_time_complete = bool(
                self._collecting_neutral
                and self._neutral_started_at is not None
                and now - self._neutral_started_at >= NEUTRAL_CAPTURE_TIMEOUT_S
            )
            if neutral_time_complete:
                missing = [
                    feature
                    for feature in CONTROL_FEATURES
                    if not self._neutral_samples[feature]
                ]
                if missing or self._neutral_last_features is None:
                    self._collecting_neutral = False
                    self._neutral_started_at = None
                    self._neutral_collection_error = (
                        "Neutral capture lacked valid data for: " + ", ".join(missing)
                    )
                    self._message = self._neutral_collection_error
                    LOGGER.warning("neutral-pose capture incomplete | missing=%s", missing)
                else:
                    self._finish_neutral_locked(self._neutral_last_features)

        # Servo calibration is a manual operation and the camera is mounted on the arm.
        # Moving a joint therefore moves the camera and can transiently look like a
        # person switch or multiple people. Tracking faults must still DISARM normal
        # powered following, but must not abort either manual calibration workflow.
        visual_stop_reason = None
        if proximity.state == "TOO_CLOSE" and powered_motion_active:
            visual_stop_reason = "visual proximity TOO_CLOSE"
        elif set(detection.failed_channels) & {"pose", "hand"} and powered_motion_active:
            visual_stop_reason = "visual distance detector unavailable"
        elif hard_fault and not manual_servo_calibration_active:
            visual_stop_reason = detection.reason
        elif timed_out:
            visual_stop_reason = "all control channels timed out"
        if visual_stop_reason is not None:
            # Recheck the mode under the same write gate as STOP: an old camera
            # frame must never cancel a newly started conversation gesture.
            with self._send_lock, self._lock:
                if self._armed and (stop is None or not stop.is_set()):
                    self.disarm(visual_stop_reason)
        return detection

    def _send_if_due(
        self,
        features: PoseFeatures,
        now: float,
        last_control_time: float,
        valid_features: frozenset[str] | None = None,
    ) -> float:
        if now - last_control_time < 1.0 / self.config.robot.control_hz:
            return last_control_time
        if valid_features is None:
            valid_features = frozenset(CONTROL_FEATURES)
        valid_features = frozenset(set(valid_features) & set(CONTROL_FEATURES))
        if not valid_features:
            return last_control_time
        with self._lock:
            if (
                not self._armed
                or self._motion_stop.is_set()
                or self._robot is None
                or self._neutral is None
                or self._valid_streak < self.config.safety.valid_frames_before_arm
            ):
                return last_control_time
            epoch = self._epoch
            robot = self._robot
            controller = self._controller
            neutral = self._neutral
            previous = dict(self._last_action)

        planned = controller.compute(features, neutral, valid_features)
        with self._send_lock:
            with self._lock:
                cancelled = (
                    self._motion_stop.is_set()
                    or not self._armed
                    or epoch != self._epoch
                )
            if cancelled:
                controller.reset_to(previous)
                return last_control_time

            try:
                actual = robot.send(planned)
                if set(actual) != set(ALL_JOINTS):
                    raise RuntimeError("Robot returned an incomplete sent-action record.")
                actual = {joint: float(actual[joint]) for joint in ALL_JOINTS}
                if not all(math.isfinite(value) for value in actual.values()):
                    raise RuntimeError("Robot returned a non-finite sent-action value.")
            except Exception as exc:
                LOGGER.exception("human follow servo command failed")
                self.disarm("serial command failed")
                with self._lock:
                    self._robot_state = "FAULT"
                    self._error = f"Serial command failed: {exc}"
                    self._message = self._error
                return last_control_time

            controller.reset_to(actual)
            with self._lock:
                self._last_action = actual
                self._last_send_time = now
                if now - self._last_motion_telemetry_time >= 0.5:
                    self._last_motion_telemetry_time = now
                    LOGGER.info(
                        "motion telemetry | hand_open=%.3f valid=%s "
                        "id6_planned=%.2f id6_sent=%.2f",
                        float(features.hand_open),
                        "hand_open" in valid_features,
                        float(planned["gripper.pos"]),
                        float(actual["gripper.pos"]),
                    )
        return now

    def _send_agent_if_due(self, now: float, last_control_time: float) -> float:
        """Advance one semantic Agent keyframe on the sole serial-owner thread."""

        agent_hz = self._agent_timing.control_hz if self._agent_timing else self.config.robot.control_hz
        if now - last_control_time < 1.0 / agent_hz:
            return last_control_time

        cancel_reason: str | None = None
        companion_target_changed = False
        proximity_cancelled = False
        with self._lock:
            plan = self._agent_plan
            if plan is None:
                return last_control_time
            if not self._lease_valid_locked(self._agent_plan_client, now):
                cancel_reason = "Agent control lease expired"
            elif (
                self._robot is None
                or not self._robot.connected
                or self._robot_state != "CONNECTED_DISARMED"
                or self._armed
            ):
                cancel_reason = "robot state no longer permits Agent motion"
            elif any(set(frame.active_joints) & self._agent_fault_excluded_joints_locked()
                     for frame in plan.keyframes[self._agent_plan_index:]):
                cancel_reason = "动作所需关节已暂停，旧计划已取消，等待可用关节的新计划。"
                companion_target_changed = True
                trace_event(LOGGER, "agent_motion_joint_hold", motion_id=self._agent_plan_epoch,
                            blocked_joints=sorted(self._agent_fault_excluded_joints_locked()),
                            reason_code="local_feedback_hold", stage="tick")
            elif self._agent_person_too_close_locked(now):
                cancel_reason = "人员或手部过近，交互动作已保持，不自动回位。"
                proximity_cancelled = True
            elif self._agent_social_context is not None and (
                    social_block := self._social_scene_block_locked(now, self._agent_plan_client, self._agent_social_context)):
                trace_event(LOGGER, "social_skill_stopped", motion_id=self._agent_plan_epoch,
                            decision_id=self._agent_social_decision_id, reason_code=social_block)
                cancel_reason = f"全身互动的视觉安全状态变化：{self._companion_skill_block_message(social_block)}，已保持。"
                companion_target_changed = True
            elif self._agent_companion_skill_track is not None:
                block = self._companion_skill_block_reason_locked(
                    now, self._agent_companion_skill_track, self._agent_plan_client)
                if block:
                    LOGGER.info("companion skill blocked | cause=%s stage=tick", block)
                    cancel_reason = f"{self._companion_skill_block_message(block)}，已保持，不自动回位。"
                    companion_target_changed = True
            # Conversation gestures have no camera/recognition prerequisite.
            # Their guards are lease, STOP, encoder feedback and joint limits.

            audio_paused = bool(self._agent_playback and self._agent_playback["state"] == "paused")
            if (cancel_reason is None and audio_paused
                    and now - self._agent_playback["received_at"] > AGENT_PLAYBACK_TIMEOUT_S):
                cancel_reason = "语音暂停后的播放进度已失联，动作已保持停止，请重新发送指令。"
            if (
                cancel_reason is None
                and not audio_paused
                and self._agent_keyframe_started_at is not None
                and self._agent_keyframe_reached_at is None
                and now - self._agent_keyframe_started_at > self._agent_frame_duration_s + AGENT_KEYFRAME_TIMEOUT_S
            ):
                frame = plan.keyframes[self._agent_plan_index]
                observed = self._range_current or {}
                blocked = [
                    f"ID{ALL_JOINTS.index(joint) + 1} {joint.removesuffix('.pos')} "
                    f"目标 {frame.targets[joint]:.2f}、实测 {observed[joint]:.2f}"
                    for joint in frame.active_joints
                    if joint in observed and abs(frame.targets[joint] - observed[joint]) > _agent_feedback_tolerance(joint)
                ]
                detail = f"（{'；'.join(blocked)}）" if blocked else ""
                cancel_reason = (
                    f"第 {self._agent_plan_index + 1}/{len(plan.keyframes)} 步舵机未到位{detail}，"
                    "动作已停止。请检查负载、供电和活动范围。"
                )

            if cancel_reason is None and not audio_paused and self._agent_keyframe_reached_at is not None:
                frame = plan.keyframes[self._agent_plan_index]
                if now - self._agent_keyframe_reached_at < self._agent_frame_hold_s:
                    self._agent_frame_tick_at = now
                    return last_control_time
                LOGGER.info(
                    "agent keyframe completed | plan=%s step=%d/%d label=%s",
                    plan.name,
                    self._agent_plan_index + 1,
                    len(plan.keyframes),
                    frame.label,
                )
                local_index = getattr(frame, "action_index", 0)
                source_index = self._agent_source_indices[local_index] if local_index < len(self._agent_source_indices) else 0
                self._agent_completed_cycles[source_index] = max(
                    self._agent_completed_cycles.get(source_index, 0), getattr(frame, "completed_cycles", 0),
                )
                self._agent_plan_index += 1
                self._agent_keyframe_reached_at = None
                self._agent_keyframe_started_at = None
                self._agent_frame_origin = None
                self._agent_frame_joint_schedule = {}
                self._agent_frame_tick_at = None
                self._agent_feedback_sample = None
                self._trajectory_error_since.clear()
                if self._agent_plan_index >= len(plan.keyframes):
                    self._complete_agent_plan_locked()
                    return last_control_time

            if cancel_reason is None and not audio_paused:
                frame = plan.keyframes[self._agent_plan_index]
                robot = self._robot
                controller = self._controller
                epoch = self._agent_plan_epoch
                previous = dict(self._last_action)
                active_joints = tuple(frame.active_joints)
                limits = self.agent_joint_limits()
                excluded = (set(getattr(self.config.robot, "agent_excluded_joints", ()))
                            | self._agent_fault_excluded_joints_locked())
                fixed = {
                    joint: self._agent_hold_positions.get(joint, previous[joint])
                    for joint in ALL_JOINTS if joint not in active_joints
                    if joint not in excluded
                    if joint not in self._agent_companion_hand_axes
                    if limits[joint][0] <= self._agent_hold_positions.get(joint, previous[joint]) <= limits[joint][1]
                }
                if set(active_joints) & excluded:
                    raise ControlError("语音动作包含已停用关节，已拒绝执行。")
                if not set(active_joints) <= AGENT_JOINTS:
                    raise RuntimeError("Agent frame requested an unsupported joint.")
                remaining_speech = self._agent_speech_remaining_locked(now)
                if self._agent_frame_origin is None:
                    # Plans and resumes seed this goal from measured position.
                    # Later frames start at the last goal to avoid a command jump.
                    self._agent_frame_origin = previous
                    remaining_frames = plan.keyframes[self._agent_plan_index:]
                    if self._agent_audio_paused and self._agent_frame_joint_schedule:
                        frame = replace(frame, joint_timing=self._remaining_agent_joint_timing_locked(frame, now))
                        remaining_frames = (frame, *remaining_frames[1:])
                    timing = calculate_agent_motion_timing(
                        AgentMotionPlan(plan.name, remaining_frames),
                        self._agent_frame_origin,
                        max_step_per_cycle=self.config.safety.max_step_per_cycle,
                        max_relative_target=self.config.robot.max_relative_target,
                        base_control_hz=self.config.robot.control_hz,
                        speech_duration_s=remaining_speech,
                        measured_speeds=self._agent_measured_speeds,
                        cycle_time_s=self._agent_cycle_s,
                    )
                    self._agent_timing = timing
                    # Command pace is independent of a long spoken reply. The
                    # feedback-based ETA remains diagnostic, never a slowdown.
                    period_s = 1.0 / timing.control_hz
                    if frame.trajectory is None:
                        duration, self._agent_frame_hold_s, self._agent_frame_joint_schedule = agent_frame_schedule(
                            frame, previous, timing.max_speeds, period_s,
                        )
                    else:
                        duration = frame.trajectory.duration_s
                        self._agent_frame_hold_s = frame.hold_s
                        self._agent_frame_joint_schedule = {}
                    self._agent_frame_duration_s = max(period_s, duration)
                    self._agent_frame_elapsed_s = 0.0
                    self._agent_frame_tick_at = now
                    self._agent_keyframe_started_at = now
                    self._agent_audio_paused = False
                    LOGGER.info(
                        "agent frame timeline | motion=%s step=%d duration_s=%.3f speech_remaining_s=%s effective_speeds=%s reason=%s",
                        epoch, self._agent_plan_index + 1, self._agent_frame_duration_s,
                        remaining_speech, timing.effective_speeds, timing.reason,
                    )
                timing = self._agent_timing
                # A slow serial cycle must not skip ahead into the peak of the ramp.
                period_s = 1.0 / timing.control_hz
                tick_elapsed = max(0.0, now - self._agent_frame_tick_at)
                delta = min(period_s, tick_elapsed)
                if frame.trajectory is not None:
                    # Preserve normal serial jitter without skipping after a long stall.
                    replay_delta = min(2.0 * period_s, tick_elapsed)
                    replay_target = frame.trajectory.position_at(self._agent_frame_elapsed_s + replay_delta)
                    if all(
                        abs(replay_target[joint] - previous[joint]) <= timing.max_speeds[joint] * period_s
                        for joint in active_joints
                    ):
                        delta = replay_delta
                self._agent_frame_tick_at = now
                self._agent_frame_elapsed_s = min(self._agent_frame_duration_s, self._agent_frame_elapsed_s + delta)
                phase = self._agent_frame_elapsed_s / self._agent_frame_duration_s
                if frame.trajectory is not None:
                    interpolated_target = frame.trajectory.position_at(
                        frame.trajectory.duration_s if phase >= 1.0 else self._agent_frame_elapsed_s
                    )
                else:
                    progress = cosine_progress(phase)
                    joint_progress = {
                        joint: cosine_progress(min(1.0, self._agent_frame_elapsed_s / duration))
                        for joint, (duration, _) in self._agent_frame_joint_schedule.items()
                    }
                    interpolated_target = dict(frame.targets)
                    interpolated_target.update({
                        joint: self._agent_frame_origin[joint] + joint_progress.get(joint, progress) * (
                            frame.targets[joint] - self._agent_frame_origin[joint]
                        )
                        for joint in active_joints
                    })
                self._agent_motion_state = (
                    "RETURNING" if "restore" in frame.label.lower() or "return" in frame.label.lower()
                    else "RUNNING"
                )
                self._agent_motion_message = (
                    f"Agent motion {self._agent_plan_index + 1}/{len(plan.keyframes)}: "
                    f"{frame.label}"
                )

        if cancel_reason is not None:
            LOGGER.warning("agent safety interception | reason=%s", cancel_reason)
            if proximity_cancelled:
                with self._send_lock, self._lock:
                    self._cancel_agent_plan_locked(cancel_reason, preserve_hand=False)
                    self._agent_raw_hold_pending = True
                    self._epoch += 1
            elif companion_target_changed:
                self._cancel_agent_plan(cancel_reason)
            else:
                self.disarm(cancel_reason)
            return last_control_time

        if audio_paused:
            try:
                return self._pause_agent_for_audio(now, plan)
            except Exception:
                LOGGER.exception("agent audio pause hold failed")
                self.disarm("Agent audio pause hold failed")
                return last_control_time

        try:
            effective_target = dict(previous)
            effective_target.update({joint: interpolated_target[joint] for joint in active_joints})
            planned, reached = step_toward_agent_target(
                previous,
                effective_target,
                fixed_positions=fixed,
                # The time profile already applies the pace; do not scale the
                # command cap twice.  Original configured caps still apply.
                max_step={joint: speed / timing.control_hz for joint, speed in timing.max_speeds.items()},
                speed_scale=1.0,
            )
        except Exception as exc:
            self.disarm("Agent motion planning failed")
            with self._lock:
                self._agent_motion_state = "FAULT"
                self._agent_motion_error = str(exc)
                self._agent_motion_message = f"Agent motion planning failed: {exc}"
                self._message = self._agent_motion_message
            return last_control_time

        # send_action() returns the goal actually SENT, not the measured pose.
        # Even when the last goal matches, read the encoders before advancing.
        needs_write = not all(
            abs(planned[joint] - previous[joint]) <= 1e-6 for joint in active_joints
        )

        with self._send_lock:
            with self._lock:
                cancelled = bool(
                    self._agent_plan is not plan
                    or self._agent_plan_epoch != epoch
                    or self._robot is not robot
                    or self._robot_state != "CONNECTED_DISARMED"
                    or self._armed
                    or self._motion_stop.is_set()
                )
                if (not cancelled and needs_write and not hasattr(robot, "send_agent_targets")
                        and (self._agent_fault_excluded_joints_locked()
                             or getattr(self.config.robot, "agent_excluded_joints", ()))):
                    self._cancel_agent_plan_locked("当前接口不支持跳过暂停关节，本次动作已取消。")
                    cancelled = True
            if cancelled:
                return last_control_time

            io_started_at = time.monotonic()
            try:
                if needs_write and hasattr(robot, "send_agent_targets"):
                    def companion_before_write(_observed: dict[str, float]) -> bool:
                        with self._lock:
                            fresh_now = time.monotonic()
                            too_close = self._agent_person_too_close_locked(fresh_now)
                            block = (self._social_scene_block_locked(fresh_now, self._agent_plan_client, self._agent_social_context)
                                     if self._agent_social_context is not None else None)
                            excluded = (self._agent_fault_excluded_joints_locked()
                                        | set(getattr(self.config.robot, "agent_excluded_joints", ())))
                            if (set(active_joints) | set(fixed)) & excluded:
                                block = "body_feedback_hold"
                                trace_event(LOGGER, "agent_motion_joint_hold", motion_id=epoch,
                                            blocked_joints=sorted(excluded),
                                            reason_code=block, stage="before_write")
                            if not block and self._agent_companion_skill_track is not None:
                                block = self._companion_skill_block_reason_locked(
                                    fresh_now, self._agent_companion_skill_track, self._agent_plan_client)
                            if (not block and (self._agent_companion_skill_track is not None
                                    or self._agent_social_active and self._companion_client is not None
                                    and self._companion_body_reference is not None)):
                                if not self._companion_pose_valid_locked(_observed):
                                    block = "pose_margin"
                                elif not self._companion_capped_pose_valid_locked(_observed, planned, active_joints, fixed):
                                    block = "capped_pose_margin"
                            valid = bool(
                                self._agent_plan is plan and self._agent_plan_epoch == epoch
                                and not self._motion_stop.is_set()
                                and self._lease_valid_locked(self._agent_plan_client, fresh_now)
                                and not too_close
                                and block is None
                            )
                            if not valid and self._agent_plan is plan:
                                cause = "proximity_unsafe" if too_close else block or "control_changed"
                                LOGGER.info("companion skill blocked | cause=%s stage=before_write", cause)
                                self._cancel_agent_plan_locked(
                                    f"{self._companion_skill_block_message(cause)}，写入前已保持，不自动回位。",
                                    preserve_hand=not too_close,
                                )
                                self._agent_raw_hold_pending = True
                                self._epoch += 1
                            return valid

                    write_guards = {}
                    if self._agent_companion_skill_track is not None:
                        write_guards["raw_guard_joints"] = tuple(
                            j for j in (self._companion_motion.active_joints if self._companion_motion else active_joints)
                            if j not in self._agent_fault_excluded_joints_locked())
                    actual, observed = robot.send_agent_targets(
                        planned, active_joints, fixed, before_write=companion_before_write,
                        verify_calibrated_raw=bool(self._agent_companion_skill_track is not None
                                                  or self._companion_client is not None
                                                  or self._agent_social_context is not None), **write_guards,
                    )
                    with self._lock:
                        if self._agent_plan is not plan:
                            return last_control_time
                elif needs_write and hasattr(robot, "send_observed"):
                    actual, observed = robot.send_observed(planned)
                else:
                    observed = robot.read_positions()
                    actual = robot.send(planned) if needs_write else previous
                io_finished_at = time.monotonic()
                if set(actual) != set(ALL_JOINTS):
                    raise RuntimeError("Robot returned an incomplete Agent action record.")
                actual = {joint: float(actual[joint]) for joint in ALL_JOINTS}
                if not all(math.isfinite(value) for value in actual.values()):
                    raise RuntimeError("Robot returned a non-finite Agent action value.")
                if set(observed) != set(ALL_JOINTS):
                    raise RuntimeError("Robot returned incomplete measured Agent positions.")
                observed = {joint: float(observed[joint]) for joint in ALL_JOINTS}
                if not all(math.isfinite(value) for value in observed.values()):
                    raise RuntimeError("Robot returned non-finite measured Agent positions.")
                if self._agent_social_active:
                    with self._lock:
                        self._agent_social_excursion = {
                            j: max(self._agent_social_excursion.get(j, 0.0), abs(observed[j] - self._agent_social_entry[j]))
                            for j in ALL_JOINTS
                        }
                        previous_state = self._social_feedback["state"]
                        self._social_feedback = self._social_monitor.update(time.monotonic(), observed, self._social_last_targets)
                        if self._social_feedback["state"] != previous_state:
                            trace_event(LOGGER, "social_feedback_changed", motion_id=epoch,
                                        decision_id=self._agent_social_decision_id, **self._social_feedback)
                        if self._social_feedback["state"] == "stalled":
                            self._latch_social_fault_locked(self._social_feedback)
                            self._cancel_agent_plan_locked("全身互动舵机实测未响应，已保持，请检查负载和供电。")
                            self._agent_raw_hold_pending = True
                            self._epoch += 1
                            return last_control_time
                        self._social_last_targets = {j: actual[j] for j in active_joints if j != "gripper.pos"}
                position_error = max(
                    (abs(frame.targets[joint] - observed[joint]) for joint in active_joints),
                    default=0.0,
                )
                reached = bool(
                    phase >= 1.0
                    and
                    all(
                        abs(frame.targets[joint] - observed[joint]) <= _agent_feedback_tolerance(joint)
                        for joint in active_joints
                    )
                    and all(
                        abs(frame.targets[joint] - actual[joint]) <= AGENT_POSITION_TOLERANCE
                        for joint in active_joints
                    )
                )
                if frame.trajectory is not None:
                    blocked = []
                    for joint in active_joints:
                        tolerance = _agent_feedback_tolerance(joint) + timing.steps[joint]
                        if abs(previous[joint] - observed[joint]) <= tolerance:
                            self._trajectory_error_since.pop(joint, None)
                        elif now - self._trajectory_error_since.setdefault(joint, now) >= TRAJECTORY_TRACKING_TIMEOUT_S:
                            blocked.append(
                                f"ID{ALL_JOINTS.index(joint) + 1} {joint} "
                                f"指令 {previous[joint]:.2f}、实测 {observed[joint]:.2f}"
                            )
                    if blocked:
                        cancel_reason = f"从臂轨迹跟踪持续偏差，已停止（{'，'.join(blocked)}）。"
            except Exception as exc:
                LOGGER.exception("agent serial tick failed | motion=%s step=%d io_ms=%.1f",
                                 epoch, self._agent_plan_index + 1,
                                 (time.monotonic() - io_started_at) * 1000)
                self.disarm("Agent serial command failed")
                with self._lock:
                    self._robot_state = "FAULT"
                    self._error = f"Agent serial command failed: {exc}"
                    self._agent_motion_state = "FAULT"
                    self._agent_motion_error = str(exc)
                    self._agent_motion_message = self._error
                    self._message = self._error
                return last_control_time

            if cancel_reason is not None:
                LOGGER.warning("follower trajectory tracking stopped | motion=%s reason=%s", epoch, cancel_reason)
                self.disarm(cancel_reason)
                return last_control_time

            controller.reset_to(actual)
            with self._lock:
                if self._agent_plan is plan and self._agent_plan_epoch == epoch:
                    self._last_action = actual
                    self._agent_hold_positions.update({joint: actual[joint] for joint in active_joints})
                    self._range_current = observed
                    self._vision_feedback.append(RobotSample(io_finished_at, tuple(observed.items())))
                    self._last_send_time = now
                    self._sample_agent_feedback_locked(
                        observed, actual, active_joints, io_started_at, timing,
                    )
                    if reached:
                        self._agent_keyframe_reached_at = now
                        LOGGER.info(
                            "agent keyframe measured arrival | plan=%s step=%d/%d label=%s max_error=%.2f measured=%s",
                            plan.name,
                            self._agent_plan_index + 1,
                            len(plan.keyframes),
                            frame.label,
                            position_error,
                            observed,
                        )
                    self._log_motion_telemetry(
                        "follower_replay" if frame.trajectory is not None else "agent",
                        started_at=self._agent_plan_started_at or now, tick_at=io_started_at,
                        io_elapsed_s=io_finished_at - io_started_at, control_hz=timing.control_hz,
                        target=effective_target, planned=planned, previous=previous, sent=actual,
                        measured=observed, active_joints=active_joints, wrote=needs_write,
                        details={"motion": epoch, "step": f"{self._agent_plan_index + 1}/{len(plan.keyframes)}",
                                 "label": frame.label, "end_target": frame.targets,
                                 "end_error": round(position_error, 2), "remaining_speech_s": remaining_speech,
                                 "estimated_s": round(timing.estimated_duration_s, 2),
                                 "frame_elapsed_s": round(self._agent_frame_elapsed_s, 3),
                                 "frame_duration_s": round(self._agent_frame_duration_s, 3)},
                    )
        return now

    def _publish_frame(self, frame, detection: PoseDetection, now: float, stop: threading.Event) -> None:
        import cv2

        with self._lock:
            face_target = None
            if self._companion_client is not None:
                _, _, face_target = self._companion_view_locked(now)
            status_lines = [
                f"WEB | {self._robot_state} | {'ARMED' if self._armed else 'DISARMED'}",
                (
                    f"tracking: {detection.reason} | active: "
                    f"{','.join(sorted(set(detection.valid_features) & set(CONTROL_FEATURES))) or 'none'}"
                ),
                f"head: {'located' if head_target(detection) is not None else 'searching'} | "
                f"source: {getattr(detection, 'head_source', None) or 'pose points'}",
                (
                    "neutral: "
                    + ",".join(
                        f"{name}={len(self._neutral_samples[name])}/{self.config.pose.neutral_sample_count}"
                        for name in CONTROL_FEATURES
                    )
                    if self._collecting_neutral
                    else f"neutral: {'ready' if self._neutral is not None else 'not ready'}"
                ),
                (
                    f"proximity: {self._visual_proximity.state} | agent: "
                    f"{self._agent_motion_state}"
                ),
                (
                    f"wrist companion: {self._companion_state} | physical power is the real E-stop"
                    if self._companion_client is not None else
                    "ID1-2 FIXED in human follow | physical power is the real E-stop"
                ),
            ]
        annotated = annotate_frame(frame, detection, status_lines, face_target=face_target)
        ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            raise RuntimeError("JPEG encoding failed.")
        with self._frame_condition:
            if stop.is_set():
                return
            self._preview_jpeg = encoded.tobytes()
            self._frame_revision += 1
            self._last_frame_time = now
            self._preview_state = "RUNNING"
            self._frame_condition.notify_all()

    def _vision_loop(self, name: str, stop: threading.Event) -> None:
        """Own the capture and release it on the same thread that reads frames."""
        camera = None
        pipeline = None
        error = None
        try:
            camera = self._open_camera(name)
            if stop.is_set():
                return
            build_detector = self._detector_factory or MediaPipePoseDetector
            pipeline = VisionPipeline(build_detector(self.config.pose), self._people, self._camera_session)
            while not stop.is_set():
                ok, frame = camera.read()
                captured_at = time.monotonic()
                if stop.is_set():
                    break
                if not ok:
                    raise RuntimeError("相机没有返回画面，请检查设备连接后重试。")
                frame = orient_camera_frame(
                    frame,
                    rotation_degrees=self.config.camera.rotation_degrees,
                    flip_horizontal=self.config.camera.flip_horizontal,
                    flip_vertical=self.config.camera.flip_vertical,
                )
                snapshot, detection, linked = pipeline.process(frame, captured_at)
                now = time.monotonic()
                detection = self._update_tracking(detection, now, stop=stop, captured_at=captured_at)
                with self._lock:
                    if stop.is_set():
                        break
                    self._latest_jpeg = None
                    self._vision_frame = FrameObservation(self._camera_session, self._frame_revision+1,
                                                          captured_at, now, detection, snapshot)
                    self._local_names = linked
                self._publish_frame(frame, detection, now, stop)
        except Exception as exc:
            if not stop.is_set():
                error = str(exc)
                LOGGER.warning("optional vision worker failed | error=%s", exc)
        finally:
            with self._send_lock, self._frame_condition:
                self._preview_state = "STOPPING"
                if self._companion_client is not None:
                    self._disable_companion_locked("腕部相机已停止，陪伴模式已关闭。")
                if self._armed:
                    self.disarm("视频已停止，人体跟随已解除。")
                self._clear_camera_tracking_locked("camera stopped")
            if camera is not None:
                try:
                    camera.release()
                except Exception:
                    error = "释放相机失败，请检查设备或重新启动本地服务。"
                    LOGGER.exception("camera release failed")
            if pipeline is not None:
                try:
                    pipeline.close()
                except Exception:
                    LOGGER.exception("pose detector cleanup failed")
            with self._frame_condition:
                self._vision_thread = None
                self._vision_stop = None
                self._camera_owner = None
                self._preview_error = error
                self._preview_state = "FAULT" if error else "STOPPED"
                if not error:
                    self._camera_name = None
                self._frame_condition.notify_all()

    def _poll_idle_feedback(self, now: float) -> None:
        """Only the serial owner samples an idle, connected follower. No torque or goal writes."""
        if now < self._idle_feedback_due:
            return
        self._idle_feedback_due = now + .25
        with self._lock:
            if (not self._lease_valid_locked(self._operator_client, now)
                    or not self._companion_robot_available_locked(for_user=True)
                    or self._gaze_client is not None or self._agent_hold_pending
                    or self._body_recovery_queued or self._body_recovery_context is not None
                    or self._companion_last_tick is not None
                    or self._vision_feedback and now - self._vision_feedback[-1].measured_at < .18):
                return
            robot = self._robot
        try:
            measured = robot.read_positions()
        except Exception as exc:
            self._idle_feedback_due = time.monotonic() + 3.0
            trace_event(LOGGER, "agent.idle_feedback_unavailable", error_type=type(exc).__name__)
            return
        with self._lock:
            if robot is self._robot and robot.connected:
                self._vision_feedback.append(RobotSample(time.monotonic(), tuple(measured.items())))

    def _run(self) -> None:
        last_control_time = 0.0
        try:
            with self._lock:
                self._message = "控制服务已就绪；普通对话动作可独立使用，全身互动需要相机画面。"
                self._error = None
            while not self._shutdown.is_set():
                self._process_commands()
                if self._shutdown.is_set():
                    break
                now = time.monotonic()
                self._lease_watchdog(now)
                self._poll_base_calibration(now)
                self._poll_safe_range(now)
                self._hold_agent_if_pending()
                self._poll_teach(now)
                self._poll_gaze_calibration(now)
                self._poll_companion(now)
                with self._lock:
                    features = self._latest_features
                    valid_features = self._latest_valid_features
                    human_active = self._armed
                    camera_fresh = bool(
                        self._preview_state == "RUNNING"
                        and self._last_frame_time is not None
                        and now - self._last_frame_time <= self.config.safety.tracking_timeout_s
                    )
                if human_active and not camera_fresh:
                    self.disarm("visual preview is stale")
                elif human_active and features is not None:
                    last_control_time = self._send_if_due(
                        features,
                        now,
                        last_control_time,
                        valid_features=valid_features,
                    )
                last_control_time = self._send_agent_if_due(now, last_control_time)
                self._poll_idle_feedback(time.monotonic())
                self._shutdown.wait(0.005)
        except Exception as exc:
            with self._lock:
                base_active = self._base_calibration is not None
            if base_active:
                try:
                    self._cancel_base_calibration("runtime fault")
                except Exception as cleanup_exc:
                    exc = RuntimeError(
                        f"{exc}; base-calibration cleanup failed: {cleanup_exc}"
                    )
            with self._lock:
                range_active = self._range_state in {
                    "POSITIONING_FIXED",
                    "STARTING",
                    "RECORDING",
                    "WAITING_RETURN",
                    "FINISHING",
                }
            if range_active:
                try:
                    self._cancel_safe_range("runtime fault; range values were not saved")
                except Exception as restore_exc:
                    exc = RuntimeError(
                        f"{exc}; safe-range torque restore failed: {restore_exc}. "
                        "Support the arm and use the physical power switch."
                    )
            self.disarm("runtime fault")
            self.disconnect_camera()
            with self._lock:
                self._error = str(exc)
                self._message = f"Runtime fault: {exc}"
            while not self._shutdown.is_set():
                self._process_commands()
                now = time.monotonic()
                self._lease_watchdog(now)
                self._poll_teach(now)
                time.sleep(0.05)
        finally:
            self.disarm("control thread stopping")
            try:
                if self._teach.recording:
                    self._stop_teach_recording()
                elif self._teach.active:
                    self._teach.cancel()
            except Exception:
                LOGGER.exception("teach shutdown cleanup failed")
            with self._lock:
                adapter = self._robot
                calibration_session = self._base_calibration
            if calibration_session is not None:
                try:
                    calibration_session.cancel()
                except Exception as exc:
                    print(f"Base calibration shutdown warning: {exc}")
            if adapter is not None:
                if adapter.manual_range_active:
                    try:
                        adapter.finish_manual_range(self.config.mapping.controlled_joints)
                    except Exception as exc:
                        print(f"Safe-range shutdown restore warning: {exc}")
                try:
                    adapter.disconnect()
                except Exception as exc:
                    print(f"Robot shutdown warning: {exc}")
            with self._lock:
                self._robot = None
                self._connection_positions = None
                self._robot_state = "DISABLED" if not self.robot_allowed else "DISCONNECTED"
                self._message = "Control thread stopped"
            with self._frame_condition:
                self._frame_condition.notify_all()

