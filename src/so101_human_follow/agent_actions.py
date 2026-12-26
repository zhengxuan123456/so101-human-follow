from __future__ import annotations

import math
import random
import threading
from collections import deque
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from .config import ALL_JOINTS, CONTROLLED_JOINTS, FIXED_JOINTS
from .motion_profile import COSINE_PEAK_SPEED_FACTOR
from .pose_detector import PoseDetection
from .pose_math import HAND_INDEX, POSE_INDEX, Landmark
from .teach_trajectory import FollowerTrajectory, follower_trajectory


# Agent/manual choreography may use six axes.  Camera following keeps its
# original CONTROLLED_JOINTS/FIXED_JOINTS configuration in config.py.
AGENT_JOINTS = frozenset(ALL_JOINTS)
MAX_AGENT_KEYFRAMES = 512
MAX_LOCAL_AGENT_ACTIONS = MAX_AGENT_KEYFRAMES
MAX_EXPLICIT_PLAN_SECONDS = 180.0
# Up to 32 editor groups, each expanded into six ordered single-axis frames.
MAX_SAVED_ACTION_FRAMES = 32 * len(ALL_JOINTS) * 2


# Conversational gestures are independent of the tuned human-follow mapping.
# Head gestures start at the measured pose.  Never move to an artificial raised
# pose just to manufacture a large stroke near a joint limit.
PET_TRAVEL_FRACTION = 0.50
HEAD_UP_MAX_TRAVEL = {"elbow_flex.pos": 8.0, "wrist_flex.pos": 10.0}
AGENT_RANGE_MARGIN_FRACTION = 0.05
WRIST_WAVE_MAX_AMPLITUDE = 18.0

# Apparent-size thresholds are only a conservative RGB-camera proximity guard;
# they are not metric distances.  Shoulder size is normalized to frame height
# (x is aspect-corrected), while palm width uses the same coordinate system.
SHOULDER_SLOW_SIZE = 0.42
SHOULDER_STOP_SIZE = 0.62
PALM_SLOW_SIZE = 0.16
PALM_STOP_SIZE = 0.24
HEAD_SLOW_SIZE = 0.40
HEAD_STOP_SIZE = 0.60

ALLOWED_AGENT_ACTIONS = frozenset(
    {
        "perform_greeting",
        "enter_pet_pose",
        "leave_pet_pose",
        "open_gripper",
        "close_gripper",
        "happy_wiggle",
        "wave_wrist",
        "nod",
        "perform_response_gesture",
        "perform_social_skill",
        "return_to_neutral",
        "return_to_action_start",
        "return_to_plan_start",
        "wait",
        "move_joints",
        "play_saved_action",
        "play_follower_trajectory",
    }
)


@dataclass(frozen=True)
class VisualProximity:
    state: str
    reason: str
    shoulder_size: float | None = None
    palm_size: float | None = None
    head_size: float | None = None


@dataclass(frozen=True)
class AgentKeyframe:
    label: str
    targets: Mapping[str, float]
    hold_s: float = 0.0
    active_joints: tuple[str, ...] = ()
    action_index: int = 0
    completed_cycles: int = 0
    duration_s: float | None = None
    joint_timing: Mapping[str, Mapping[str, float]] | None = None
    trajectory: FollowerTrajectory | None = None
    speed_scale: float = 1.0

    def __post_init__(self) -> None:
        targets = _validated_updates(self.targets)
        if set(self.active_joints) - targets.keys():
            raise ValueError("Every active joint must have a target.")
        if len(set(self.active_joints)) != len(self.active_joints):
            raise ValueError("An active joint may only appear once.")
        if (isinstance(self.hold_s, bool) or not isinstance(self.hold_s, (int, float))
                or not math.isfinite(self.hold_s) or not 0 <= self.hold_s <= 10):
            raise ValueError("Keyframe hold must be between 0 and 10 seconds.")
        if self.duration_s is not None and (
            isinstance(self.duration_s, bool) or not isinstance(self.duration_s, (int, float))
            or not math.isfinite(self.duration_s) or not 0.05 <= self.duration_s <= 10
        ):
            raise ValueError("Keyframe duration must be between 0.05 and 10 seconds.")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0
               for value in (self.action_index, self.completed_cycles)):
            raise ValueError("Keyframe progress indexes must be non-negative integers.")
        if (isinstance(self.speed_scale, bool) or not isinstance(self.speed_scale, (int, float))
                or not math.isfinite(self.speed_scale) or not 0 < self.speed_scale <= 1.0):
            raise ValueError("Keyframe speed scale must be in (0, 1].")
        object.__setattr__(self, "targets", MappingProxyType(targets))
        object.__setattr__(self, "active_joints", tuple(self.active_joints))
        if self.joint_timing is not None:
            if (not isinstance(self.joint_timing, Mapping)
                    or not self.active_joints or set(self.joint_timing) != set(self.active_joints)):
                raise ValueError("Joint timing must specify each active joint exactly once.")
            timings = {}
            for joint, timing in self.joint_timing.items():
                if not isinstance(timing, Mapping) or set(timing) != {"duration_s", "hold_s"}:
                    raise ValueError("Joint timing requires motion and hold times.")
                timings[joint] = MappingProxyType({
                    "duration_s": _number(timing, "duration_s", 0.1, 0.1, 10.0),
                    "hold_s": _number(timing, "hold_s", 0.0, 0.0, 10.0),
                })
            duration, hold = _parallel_group_times({
                joint: (timing["duration_s"], timing["hold_s"])
                for joint, timing in timings.items()
            })
            object.__setattr__(self, "joint_timing", MappingProxyType(timings))
            object.__setattr__(self, "duration_s", duration)
            object.__setattr__(self, "hold_s", hold)


@dataclass(frozen=True)
class AgentMotionPlan:
    name: str
    keyframes: tuple[AgentKeyframe, ...]
    pet_restore_to_save: dict[str, float] | None = None
    clear_pet_restore_on_complete: bool = False


@dataclass(frozen=True)
class AgentMotionTiming:
    control_hz: float
    steps: dict[str, float]
    min_speeds: dict[str, float]
    max_speeds: dict[str, float]
    speeds: dict[str, float]
    requested_scale: float | None
    applied_scale: float
    estimated_duration_s: float
    reason: str
    frame_motion_s: tuple[float, ...] = ()
    frame_durations_s: tuple[float, ...] = ()
    effective_speeds: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ResponseGestureTemplate:
    name: str
    categories: tuple[str, ...]
    # Fractions of the calibrated working span, not model-provided angles.
    phases: tuple[Mapping[str, float], ...]
    hold_s: float = 0.12


RESPONSE_CATEGORIES = frozenset({"neutral", "happy", "curious", "cute", "encouraging"})
RESPONSE_GESTURES = (
    ResponseGestureTemplate("attentive_lift", ("neutral", "curious"),
                            ({"wrist_flex.pos": 0.12, "elbow_flex.pos": 0.06,
                              "wrist_roll.pos": 0.06, "shoulder_pan.pos": 0.03},)),
    ResponseGestureTemplate("gentle_ack", ("neutral", "encouraging"),
                            ({"elbow_flex.pos": 0.12, "wrist_flex.pos": -0.05,
                              "wrist_roll.pos": 0.04, "shoulder_lift.pos": 0.03},)),
    ResponseGestureTemplate("thinking_tilt", ("neutral", "curious", "cute"),
                            ({"wrist_roll.pos": 0.14, "wrist_flex.pos": 0.05,
                              "elbow_flex.pos": 0.06},), 0.22),
    ResponseGestureTemplate(
        "happy_clap", ("happy", "encouraging"),
        ({"wrist_roll.pos": 0.12, "gripper.pos": 0.40,
          "elbow_flex.pos": -0.08, "shoulder_pan.pos": 0.03},
         {"wrist_roll.pos": -0.12, "gripper.pos": -0.30,
          "elbow_flex.pos": 0.04, "shoulder_pan.pos": -0.03}),
    ),
    ResponseGestureTemplate(
        "curious_peek", ("curious", "neutral"),
        ({"elbow_flex.pos": 0.12, "wrist_flex.pos": -0.12,
          "wrist_roll.pos": 0.08, "shoulder_lift.pos": 0.03},),
    ),
    ResponseGestureTemplate(
        "shy_sway", ("cute", "neutral"),
        ({"wrist_flex.pos": 0.10, "wrist_roll.pos": 0.12,
          "elbow_flex.pos": -0.04, "shoulder_pan.pos": 0.04},
         {"wrist_flex.pos": -0.06, "wrist_roll.pos": -0.12,
          "elbow_flex.pos": 0.04, "shoulder_pan.pos": -0.04}),
    ),
    ResponseGestureTemplate(
        "cheerful_bounce", ("happy", "encouraging"),
        ({"elbow_flex.pos": -0.12, "wrist_roll.pos": 0.14, "gripper.pos": 0.40,
          "wrist_flex.pos": -0.04, "shoulder_lift.pos": 0.03},
         {"elbow_flex.pos": 0.08, "wrist_roll.pos": -0.14, "gripper.pos": -0.30,
          "wrist_flex.pos": 0.04, "shoulder_lift.pos": -0.03}),
    ),
    ResponseGestureTemplate(
        "soft_nuzzle", ("cute", "encouraging"),
        ({"elbow_flex.pos": -0.12, "wrist_flex.pos": -0.12,
          "gripper.pos": 0.30, "shoulder_pan.pos": 0.03},),
    ),
    ResponseGestureTemplate(
        "eager_turn", ("curious", "happy"),
        ({"elbow_flex.pos": 0.10, "wrist_flex.pos": 0.10, "wrist_roll.pos": 0.14,
          "shoulder_pan.pos": 0.04, "shoulder_lift.pos": 0.025},),
    ),
    ResponseGestureTemplate(
        "cute_twirl", ("cute", "happy"),
        ({"wrist_flex.pos": 0.10, "wrist_roll.pos": 0.12, "gripper.pos": 0.35,
          "elbow_flex.pos": -0.04, "shoulder_pan.pos": 0.035},
         {"wrist_flex.pos": -0.05, "wrist_roll.pos": -0.12, "gripper.pos": -0.20,
          "elbow_flex.pos": 0.04, "shoulder_pan.pos": -0.035}),
    ),
)
_RECENT_RESPONSE_GESTURES: deque[str] = deque(maxlen=2)
_RESPONSE_GESTURE_LOCK = threading.Lock()


@dataclass(frozen=True)
class SocialSkillProfile:
    """A named, deterministic choreography shared by dialogue and companionship.

    Phase coordinates are body/yaw/pitch/roll fractions, not joint positions.
    The compiler maps them around the measured entry pose and keeps the
    shoulder/elbow pair coupled. Gripper state belongs to explicit hand actions.
    """

    phases: tuple[tuple[float, float, float, float], ...]
    holds: tuple[float, ...]
    duration_s: float = 0.75


SOCIAL_SKILL_PROFILES = {
    "greet": SocialSkillProfile(((0.55, 0.25, 0.25, 0.4), (0.90, 0.65, 0.60, 1.0),
                                  (0.25, 0.15, 0.15, 0.2)), (0.08, 0.12, 0.04)),
    "listen": SocialSkillProfile(((0.40, 0.20, 0.40, 0.25),), (0.75,), 1.0),
    "curious": SocialSkillProfile(((0.45, 0.35, 0.20, 0.7), (0.75, 0.8, 0.65, 1.0),
                                    (0.35, 0.40, 0.25, 0.55)), (0.35, 0.40, 0.12)),
    "stretch": SocialSkillProfile(((0.65, 0.30, 0.25, 0.6), (1.0, 0.50, 0.4, 1.0)),
                                  (0.12, 0.60), 1.25),
    "happy": SocialSkillProfile(((0.95, 0.75, 0.65, 0.9), (0.25, 0.2, 0.15, 0.15),
                                  (0.80, 0.50, 0.5, 0.75)), (0.04, 0.04, 0.12), 0.65),
    "acknowledge": SocialSkillProfile(((0.45, 0.12, 1.0, 0.15), (0.12, 0.04, 0.15, 0.05)),
                                        (0.12, 0.08), 0.65),
    "rest": SocialSkillProfile(((0.15, 0.08, 0.20, 0.12),), (0.60,), 1.2),
}


def _parallel_group_times(schedule: Mapping[str, tuple[float, float]]) -> tuple[float, float]:
    duration = max(move for move, _ in schedule.values())
    hold = max(hold - (duration - move) for move, hold in schedule.values())
    return duration, hold


def agent_frame_schedule(
    frame: AgentKeyframe,
    start: Mapping[str, float],
    speed_limits: Mapping[str, float],
    period_s: float,
) -> tuple[float, float, dict[str, tuple[float, float]]]:
    """Keep the cosine peak within all speed limits and sample short ramps."""
    minimum_moves = {}
    for joint in frame.active_joints:
        travel = abs(frame.targets[joint] - start[joint]) / speed_limits[joint]
        # Three intervals give a nonzero move two intermediate position commands.
        minimum_moves[joint] = (max(3 * period_s, travel * COSINE_PEAK_SPEED_FACTOR)
                                / frame.speed_scale) if travel else 0.0
    if frame.joint_timing is None:
        return max((frame.duration_s or 0.0) / frame.speed_scale,
                   max(minimum_moves.values(), default=0.0)), frame.hold_s, {}
    schedule = {
        joint: (max(minimum_moves[joint], timing["duration_s"] / frame.speed_scale), timing["hold_s"])
        for joint, timing in frame.joint_timing.items()
    }
    duration, hold = _parallel_group_times(schedule)
    return duration, hold, schedule


def agent_frame_motion_duration(
    frame: AgentKeyframe,
    start: Mapping[str, float],
    speed_limits: Mapping[str, float],
    period_s: float,
) -> float:
    return agent_frame_schedule(frame, start, speed_limits, period_s)[0]


def calculate_agent_motion_timing(
    plan: AgentMotionPlan,
    current_positions: Mapping[str, float],
    *,
    max_step_per_cycle: float,
    max_relative_target: float | Mapping[str, float],
    base_control_hz: float,
    speech_duration_s: float | None = None,
    proximity_speed_scale: float = 1.0,
    measured_speeds: Mapping[str, float] | None = None,
    cycle_time_s: float | None = None,
) -> AgentMotionTiming:
    """Estimate sequential motion without slowing it to fill speech playback.

    Speeds are normalized LeRobot position units/second, not servo-rated deg/s.
    The command-rate limit is not a measured servo speed.  Until qualified
    feedback is available, use a conservative starting estimate; later calls
    can supply measured speeds and serial-cycle time.  Speech length is retained
    for diagnostics only: commands retain their existing maximum step caps.
    """
    if not math.isfinite(base_control_hz) or base_control_hz <= 0:
        raise ValueError("Agent control frequency must be positive.")
    if not math.isfinite(max_step_per_cycle) or max_step_per_cycle <= 0:
        raise ValueError("Agent step cap must be positive.")
    if not math.isfinite(proximity_speed_scale) or not 0 < proximity_speed_scale <= 1:
        raise ValueError("Agent proximity speed scale is invalid.")
    if cycle_time_s is not None and (
        isinstance(cycle_time_s, bool)
        or not math.isfinite(cycle_time_s)
        or cycle_time_s <= 0
    ):
        raise ValueError("Agent serial-cycle time must be positive.")
    if speech_duration_s is not None and (
        isinstance(speech_duration_s, bool)
        or not math.isfinite(speech_duration_s)
        or not 0 <= speech_duration_s <= 120
    ):
        raise ValueError("Agent speech duration must be between 0 and 120 seconds.")

    # A faster Agent cadence is independent of tuned camera-follow parameters.
    # Body steps remain within their existing caps; ID6 uses its separate cap.
    hz = min(30.0, max(base_control_hz, base_control_hz * 2.0))
    cycle_s = max(1.0 / hz, cycle_time_s or 0.0)
    step_caps: dict[str, float] = {}
    for joint in ALL_JOINTS:
        if isinstance(max_relative_target, Mapping) and joint.removesuffix(".pos") not in max_relative_target:
            continue
        raw_cap = (
            max_relative_target[joint.removesuffix(".pos")]
            if isinstance(max_relative_target, Mapping) else max_relative_target
        )
        cap = float(raw_cap)
        if not math.isfinite(cap) or cap <= 0:
            raise ValueError(f"Invalid relative step cap for {joint}.")
        cap = cap if joint == "gripper.pos" else min(cap, max_step_per_cycle)
        step_caps[joint] = cap * proximity_speed_scale
    max_speeds = {joint: cap * hz for joint, cap in step_caps.items()}
    # These are software pacing rates, not motor-rated minimum speeds.
    min_speeds = {joint: 0.0 for joint in step_caps}
    effective_speeds = {}
    for joint, cap in step_caps.items():
        attainable = min(max_speeds[joint], cap / cycle_s)
        measured = None if measured_speeds is None else measured_speeds.get(joint)
        if measured is not None and (
            isinstance(measured, bool) or not math.isfinite(measured) or measured <= 0
        ):
            raise ValueError(f"Invalid measured Agent speed for {joint}.")
        effective_speeds[joint] = (
            min(attainable, measured) if measured is not None else attainable * 0.30
        )
    previous = _validated_positions(current_positions, "Timing start positions")
    travel_times = []
    stationary_times = []
    for frame in plan.keyframes:
        target = _validated_positions(frame.targets, "Timing keyframe")
        active = tuple(frame.active_joints)
        if set(active) - step_caps.keys():
            raise ValueError("Timing frame contains an unsupported active joint.")
        if not math.isfinite(frame.hold_s) or frame.hold_s < 0:
            raise ValueError("Timing frame hold must be non-negative.")
        if frame.trajectory is not None:
            motion, hold = frame.trajectory.duration_s, frame.hold_s
        else:
            motion, hold, _ = agent_frame_schedule(frame, previous, effective_speeds, cycle_s)
        travel_times.append(motion)
        stationary_times.append(hold + cycle_s)
        previous.update({joint: target[joint] for joint in active})
    movement_s = sum(travel_times)
    stationary_s = sum(stationary_times)
    scale = 1.0
    requested_scale = None
    reason = "feedback-aware estimate; no speech duration"
    if speech_duration_s is not None:
        budget = speech_duration_s - stationary_s
        requested_scale = movement_s / budget if budget > 0 else None
        reason = "maximum configured command rate; speech does not stretch motion"
    frame_motion_s = tuple(travel / scale for travel in travel_times)
    frame_durations_s = tuple(
        travel + stationary for travel, stationary in zip(frame_motion_s, stationary_times)
    )
    return AgentMotionTiming(
        control_hz=hz,
        steps={joint: cap * scale for joint, cap in step_caps.items()},
        min_speeds=min_speeds,
        max_speeds=max_speeds,
        speeds={joint: speed * scale for joint, speed in max_speeds.items()},
        requested_scale=requested_scale,
        applied_scale=scale,
        estimated_duration_s=sum(frame_durations_s),
        reason=reason,
        frame_motion_s=frame_motion_s,
        frame_durations_s=frame_durations_s,
        effective_speeds=effective_speeds,
    )


def _screen_distance(a: Landmark, b: Landmark, aspect_ratio: float) -> float:
    return math.hypot((float(a.x) - float(b.x)) * aspect_ratio, float(a.y) - float(b.y))


def estimate_visual_proximity(
    detection: PoseDetection,
    *,
    aspect_ratio: float,
) -> VisualProximity:
    """Return a conservative apparent-size proximity state for an RGB camera.

    This intentionally never claims a centimetre distance.  With one ordinary
    camera, apparent shoulder/palm/head size is suitable only as an additional
    stop guard. Missing or unreliable scale data remains UNKNOWN.
    """

    if not math.isfinite(aspect_ratio) or aspect_ratio <= 0.0:
        return VisualProximity("UNKNOWN", "invalid camera geometry")
    if detection.people_count > 1:
        return VisualProximity("UNKNOWN", "multiple people")

    shoulder_size: float | None = None
    if len(detection.landmarks) > max(
        POSE_INDEX["left_shoulder"], POSE_INDEX["right_shoulder"]
    ):
        left = detection.landmarks[POSE_INDEX["left_shoulder"]]
        right = detection.landmarks[POSE_INDEX["right_shoulder"]]
        confidence = min(
            float(left.visibility),
            float(left.presence),
            float(right.visibility),
            float(right.presence),
        )
        if confidence >= 0.5:
            value = _screen_distance(left, right, aspect_ratio)
            if math.isfinite(value) and value >= 0.03:
                shoulder_size = value

    palm_size: float | None = None
    if len(detection.hand_landmarks) > max(
        HAND_INDEX["index_mcp"], HAND_INDEX["pinky_mcp"]
    ):
        index_mcp = detection.hand_landmarks[HAND_INDEX["index_mcp"]]
        pinky_mcp = detection.hand_landmarks[HAND_INDEX["pinky_mcp"]]
        value = _screen_distance(index_mcp, pinky_mcp, aspect_ratio)
        if math.isfinite(value) and value >= 0.015:
            palm_size = value

    head_size: float | None = None
    box = getattr(detection, "head_box", None)
    center = getattr(detection, "head_center", None)
    confidence = getattr(detection, "head_confidence", 0.0)
    if box is not None and center is not None:
        try:
            left, top, right, bottom = map(float, box)
            x, y = map(float, center)
            if (math.isfinite(float(confidence)) and 0.55 <= float(confidence) <= 1.0
                    and all(math.isfinite(value) for value in (left, top, right, bottom, x, y))
                    and 0.0 <= left < right <= 1.0 and 0.0 <= top < bottom <= 1.0
                    and left <= x <= right and top <= y <= bottom):
                size = max((right - left) * aspect_ratio, bottom - top)
                if size >= 0.04:
                    head_size = size
        except (TypeError, ValueError, OverflowError):
            pass

    if shoulder_size is None and palm_size is None and head_size is None:
        return VisualProximity("UNKNOWN", "no reliable visual scale")

    too_close = bool(
        (shoulder_size is not None and shoulder_size >= SHOULDER_STOP_SIZE)
        or (palm_size is not None and palm_size >= PALM_STOP_SIZE)
        or (head_size is not None and head_size >= HEAD_STOP_SIZE)
    )
    slow = bool(
        (shoulder_size is not None and shoulder_size >= SHOULDER_SLOW_SIZE)
        or (palm_size is not None and palm_size >= PALM_SLOW_SIZE)
        or (head_size is not None and head_size >= HEAD_SLOW_SIZE)
    )
    if too_close:
        state, reason = "TOO_CLOSE", "person or hand appears too close"
    elif slow:
        state, reason = "SLOW", "person or hand is inside the visual slow zone"
    else:
        state, reason = "SAFE", "visual apparent size is inside the safe zone"
    return VisualProximity(state, reason, shoulder_size, palm_size, head_size)


def _number(
    arguments: Mapping[str, Any],
    name: str,
    default: float,
    low: float,
    high: float,
) -> float:
    raw = arguments.get(name, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{name} must be a number.")
    value = float(raw)
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be between {low:g} and {high:g}.")
    return value


def _count(arguments: Mapping[str, Any], default: int = 2) -> int:
    raw = arguments.get("count", default)
    if isinstance(raw, bool) or not isinstance(raw, int) or not 1 <= raw <= 3:
        raise ValueError("count must be an integer from 1 to 3.")
    return raw


def _validated_positions(values: Mapping[str, float], label: str) -> dict[str, float]:
    if not isinstance(values, Mapping) or set(values) != set(ALL_JOINTS):
        raise ValueError(f"{label} must contain all six joints.")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values.values()):
        raise ValueError(f"{label} must contain numeric position values.")
    result = {joint: float(values[joint]) for joint in ALL_JOINTS}
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError(f"{label} contains a non-finite value.")
    return result


def _validated_updates(values: Mapping[str, float]) -> dict[str, float]:
    if not isinstance(values, Mapping) or set(values) - AGENT_JOINTS:
        raise ValueError("Joint targets must use known joint names with the .pos suffix.")
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) for value in values.values()):
        raise ValueError("Joint targets must be finite numeric positions.")
    return {joint: float(value) for joint, value in values.items()}


def _excluded_agent_joints(joints: Sequence[str]) -> frozenset[str]:
    if (isinstance(joints, (str, bytes)) or not isinstance(joints, (Sequence, set, frozenset))
            or any(not isinstance(joint, str) or joint not in AGENT_JOINTS for joint in joints)):
        raise ValueError("Excluded Agent joints must use known joint names.")
    return frozenset(joints)


def _excluded_motion_error(excluded: frozenset[str]) -> ValueError:
    if "wrist_flex.pos" in excluded:
        return ValueError("ID4 已停用，本次没有可执行的其他关节动作，请选择其他关节动作。")
    return ValueError("本次请求的关节已停用，没有可执行的其他关节动作。")


def _validate_agent_envelope(
    limits: Mapping[str, tuple[float, float]], fixed_positions: Mapping[str, float],
) -> None:
    if set(limits) not in (set(CONTROLLED_JOINTS), set(AGENT_JOINTS)):
        raise ValueError("Agent limits must contain either legacy ID3-ID6 or all six joints.")
    fixed = _validated_updates(fixed_positions)
    if set(limits) == set(CONTROLLED_JOINTS) and set(fixed) != set(FIXED_JOINTS):
        raise ValueError("Legacy four-axis limits require fixed ID1-ID2 positions.")
    for joint, bounds in limits.items():
        if len(bounds) != 2 or any(isinstance(value, bool) or not isinstance(value, (int, float))
                                   or not math.isfinite(value) for value in bounds):
            raise ValueError(f"Invalid working limits for {joint}.")
        low, high = map(float, bounds)
        if low >= high:
            raise ValueError(f"Invalid working limits for {joint}.")
        if joint in fixed and not low <= fixed[joint] <= high:
            raise ValueError(f"Fixed position for {joint} is outside its working limits.")


def move_joint(
    joint: int | str, position: float, *, hold_s: float = 0.0,
    duration_s: float | None = None, label: str | None = None,
) -> AgentKeyframe:
    """Create one reusable local joint primitive in normalized LeRobot units.

    Physical degrees must first be converted using this robot's calibration;
    this API deliberately does not label normalized positions as angles.
    """
    if isinstance(joint, bool):
        raise ValueError("Joint id must be an integer from 1 to 6 or a joint name.")
    if isinstance(joint, int):
        if not 1 <= joint <= 6:
            raise ValueError("Joint id must be between 1 and 6.")
        joint = ALL_JOINTS[joint - 1]
    if not isinstance(joint, str) or joint not in AGENT_JOINTS:
        raise ValueError("Unknown joint.")
    return AgentKeyframe(
        label or f"move {joint}", {joint: position}, hold_s, (joint,),
        duration_s=duration_s,
    )


def move_id1(position: float, **options: Any) -> AgentKeyframe:
    return move_joint(1, position, **options)


def move_id2(position: float, **options: Any) -> AgentKeyframe:
    return move_joint(2, position, **options)


def move_id3(position: float, **options: Any) -> AgentKeyframe:
    return move_joint(3, position, **options)


def move_id4(position: float, **options: Any) -> AgentKeyframe:
    return move_joint(4, position, **options)


def move_id5(position: float, **options: Any) -> AgentKeyframe:
    return move_joint(5, position, **options)


def move_id6(position: float, **options: Any) -> AgentKeyframe:
    return move_joint(6, position, **options)


def parallel(
    *frames: AgentKeyframe, label: str = "parallel", hold_s: float | None = None,
    duration_s: float | None = None,
) -> AgentKeyframe:
    """Merge simultaneous disjoint joint primitives into one keyframe."""
    if not frames:
        raise ValueError("parallel requires at least one joint primitive.")
    targets: dict[str, float] = {}
    for frame in frames:
        if not isinstance(frame, AgentKeyframe):
            raise ValueError("parallel accepts joint primitives only.")
        if set(frame.active_joints) & targets.keys():
            raise ValueError("parallel cannot command one joint more than once.")
        targets.update({joint: frame.targets[joint] for joint in frame.active_joints})
    durations = [frame.duration_s for frame in frames if frame.duration_s is not None]
    return AgentKeyframe(
        label, targets, max(frame.hold_s for frame in frames) if hold_s is None else hold_s,
        tuple(joint for joint in ALL_JOINTS if joint in targets),
        duration_s=duration_s if duration_s is not None else max(durations, default=None),
        speed_scale=min(frame.speed_scale for frame in frames),
    )


def sequence(
    *frames: AgentKeyframe, current_positions: Mapping[str, float],
    limits: Mapping[str, tuple[float, float]],
    fixed_positions: Mapping[str, float] | None = None,
    return_to_start: bool = False, name: str = "custom joint sequence",
    excluded_joints: Sequence[str] = (),
) -> AgentMotionPlan:
    """Compile local primitives into immutable full-position keyframes.

    Every inactive joint retains its preceding target.  The serial owner holds
    inactive axes from encoder readings while executing each frame.
    """
    fixed = {} if fixed_positions is None else fixed_positions
    _validate_agent_envelope(limits, fixed)
    excluded = _excluded_agent_joints(excluded_joints)
    fixed = {joint: value for joint, value in fixed.items() if joint not in excluded}
    current = _validated_positions(current_positions, "Sequence start")
    original = dict(current)
    if not frames or len(frames) > MAX_SAVED_ACTION_FRAMES:
        raise ValueError(f"A sequence must contain 1 to {MAX_SAVED_ACTION_FRAMES} expanded keyframes.")
    if not isinstance(return_to_start, bool):
        raise ValueError("return_to_start must be a boolean.")
    expanded: list[AgentKeyframe] = []
    touched: set[str] = set()
    for index, frame in enumerate(frames):
        if not isinstance(frame, AgentKeyframe):
            raise ValueError("sequence accepts joint primitives only.")
        updates = {joint: frame.targets[joint] for joint in frame.active_joints if joint not in excluded}
        if excluded and not updates:
            continue
        _restore_updates(updates, tuple(updates), limits)
        current = _clamped_target(current, updates, limits=limits, fixed_positions=fixed)
        active = tuple(joint for joint in frame.active_joints if joint not in excluded)
        touched.update(active)
        timing = None if frame.joint_timing is None else {joint: frame.joint_timing[joint] for joint in active}
        expanded.append(AgentKeyframe(
            frame.label, current, frame.hold_s, active,
            index, frame.completed_cycles, frame.duration_s, timing,
            speed_scale=frame.speed_scale,
        ))
    if return_to_start and touched:
        updates = _restore_updates(original, tuple(touched), limits)
        current = _clamped_target(current, updates, limits=limits, fixed_positions=fixed)
        expanded.append(AgentKeyframe(
            "return sequence to measured start", current, 0.0,
            tuple(joint for joint in ALL_JOINTS if joint in touched), len(frames) - 1,
            speed_scale=min(frame.speed_scale for frame in frames),
        ))
    if sum(frame.hold_s + (frame.duration_s or 0.0) for frame in expanded) > MAX_EXPLICIT_PLAN_SECONDS:
        raise ValueError(f"Explicit motion and hold times may total at most {MAX_EXPLICIT_PLAN_SECONDS:g} seconds.")
    if excluded and not any(frame.active_joints for frame in expanded):
        raise _excluded_motion_error(excluded)
    return AgentMotionPlan(name, tuple(expanded))


def _clamped_target(
    base: Mapping[str, float],
    updates: Mapping[str, float],
    *,
    limits: Mapping[str, tuple[float, float]],
    fixed_positions: Mapping[str, float],
) -> dict[str, float]:
    target = _validated_positions(base, "Agent target base")
    updates = _validated_updates(updates)
    unknown = set(updates) - set(limits)
    if unknown:
        raise ValueError(f"Agent actions cannot command these joints: {sorted(unknown)}")
    if set(updates) & set(fixed_positions):
        raise ValueError("A fixed joint cannot also be an active joint.")
    for joint, raw in updates.items():
        low, high = limits[joint]
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(f"Non-finite target for {joint}.")
        target[joint] = max(float(low), min(float(high), value))
    target.update(_validated_updates(fixed_positions))
    return {joint: target[joint] for joint in ALL_JOINTS}


def _gripper_goal(
    limits: Mapping[str, tuple[float, float]], *, open_gripper: bool, open_is_high: bool
) -> float:
    low, high = limits["gripper.pos"]
    # Stay slightly inside the captured/absolute endpoints instead of repeatedly
    # driving a mechanical stop during conversational gestures.
    margin = max(0.5, (high - low) * 0.05)
    low_goal = min(high, low + margin)
    high_goal = max(low, high - margin)
    choose_high = open_gripper == open_is_high
    return high_goal if choose_high else low_goal


def _restore_updates(
    positions: Mapping[str, float],
    joints: Sequence[str],
    limits: Mapping[str, tuple[float, float]],
) -> dict[str, float]:
    """Never silently clamp an exact-return target into a different pose."""
    if set(joints) - set(limits):
        raise ValueError("A requested joint has no configured working limits.")
    result = {joint: float(positions[joint]) for joint in joints}
    for joint, value in result.items():
        low, high = limits[joint]
        if not math.isfinite(value) or not float(low) <= value <= float(high):
            raise ValueError(
                f"Cannot return {joint} to its saved position {value:.2f}: "
                f"outside the configured range [{low:.2f}, {high:.2f}]."
            )
    return result


def _inner_limits(joint: str, limits: Mapping[str, tuple[float, float]]) -> tuple[float, float]:
    low, high = map(float, limits[joint])
    margin = (high - low) * AGENT_RANGE_MARGIN_FRACTION
    return low + margin, high - margin


def _pet_pair(
    reference: Mapping[str, float],
    limits: Mapping[str, tuple[float, float]],
    *,
    travel_scale: float = 1.0,
    available_joints: Sequence[str] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Make a bounded downward stroke and an exact measured return pose.

    Limited remaining travel means a smaller stroke, never a preparatory motion
    in the opposite direction.  Calibration and visual-follow mapping stay as is.
    """
    joints = ("elbow_flex.pos", "wrist_flex.pos")
    up: dict[str, float] = {}
    down: dict[str, float] = {}
    for joint in joints:
        if available_joints is not None and joint not in available_joints:
            continue
        low, high = limits[joint]
        travel = min(
            (float(high) - float(low)) * PET_TRAVEL_FRACTION * travel_scale,
            float(high) - float(low),
        )
        up[joint] = float(reference[joint])
        if not float(low) <= up[joint] <= float(high):
            raise ValueError(f"Head gesture starts outside the configured range: {joint}.")
        inner_low, _ = _inner_limits(joint, limits)
        # At/below the inner margin, keep this axis still instead of reversing
        # direction just to force it back inside the preferred gesture envelope.
        down[joint] = min(up[joint], max(inner_low, up[joint] - travel))
    return up, down


def _response_template(
    category: str,
    original: Mapping[str, float],
    limits: Mapping[str, tuple[float, float]],
    available_joints: Sequence[str] | None = None,
) -> ResponseGestureTemplate:
    if category not in RESPONSE_CATEGORIES:
        raise ValueError(f"Response category must be one of {sorted(RESPONSE_CATEGORIES)}.")
    candidates: list[ResponseGestureTemplate] = []
    for template in RESPONSE_GESTURES:
        if category not in template.categories:
            continue
        available = set(limits) if available_joints is None else set(available_joints)
        touched = set().union(*(phase.keys() for phase in template.phases)) & available
        if not touched:
            continue
        try:
            _restore_updates(original, tuple(touched), limits)
        except ValueError:
            continue
        candidates.append(template)
    if not candidates:
        raise ValueError("No response gesture can safely return to the current measured pose.")
    with _RESPONSE_GESTURE_LOCK:
        choices = [item for item in candidates if item.name not in _RECENT_RESPONSE_GESTURES]
        if not choices:
            choices = [
                item for item in candidates
                if not _RECENT_RESPONSE_GESTURES or item.name != _RECENT_RESPONSE_GESTURES[-1]
            ] or candidates
        selected = random.choice(choices)
        _RECENT_RESPONSE_GESTURES.append(selected.name)
    return selected


def _companion_response_phases(
    original: Mapping[str, float], limits: Mapping[str, tuple[float, float]],
    available: set[str], amplitude: float, category: str,
) -> tuple[list[dict[str, float]], tuple[str, ...]]:
    """Build visible local choreography around the measured entry pose.

    The shoulder/elbow pair opposes nominal camera pitch, instead of amplifying
    it as some conversational templates do. Pair travel is reduced together at
    a working boundary. These normalized ratios are a local model, not a metric
    distance guarantee or a substitute for the engine's calibrated pose guard.
    """
    if category not in RESPONSE_CATEGORIES:
        raise ValueError(f"Response category must be one of {sorted(RESPONSE_CATEGORIES)}.")
    strength = min(1.0, amplitude / 0.6)
    shoulder, elbow = "shoulder_lift.pos", "elbow_flex.pos"
    pitch, roll, gripper = "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"

    def bounds(joint: str) -> tuple[float, float]:
        low, high = _inner_limits(joint, limits)
        # Resting near an endpoint is valid. Permit inward travel without
        # manufacturing a jump to the preferred inner margin.
        return min(low, original[joint]), max(high, original[joint])

    pair = {}
    if {shoulder, elbow} <= available:
        desired = {shoulder: 8.0 * strength, elbow: -8.0 * strength * 1.05 / 1.02}
        options = []
        for direction in (1.0, -1.0):
            scale = 1.0
            for joint, delta in desired.items():
                low, high = bounds(joint)
                room = high - original[joint] if delta * direction > 0 else original[joint] - low
                scale = min(scale, max(0.0, room) / abs(delta))
            options.append((scale, direction))
        scale, direction = max(options, key=lambda option: option[0])
        pair = {joint: delta * direction * scale for joint, delta in desired.items()}

    body_factors = (0.55, 1.0, 0.35)
    pitch_factors, roll_factors, grip_factors = (-0.3, 0.7, 0.1), (0.4, 1.0, 0.15), (0.2, 0.5, 0.1)
    if category in {"happy", "encouraging"}:
        body_factors = (1.0, 0.25, 0.8)
        pitch_factors, roll_factors, grip_factors = (0.6, -0.3, 0.35), (1.0, -0.65, 0.4), (1.0, -0.5, 0.4)
    elif category == "cute":
        body_factors = (0.3, 0.85, 0.5)
        pitch_factors, roll_factors, grip_factors = (0.2, 0.6, 0.1), (0.8, 0.3, 0.65), (0.3, 0.6, 0.2)

    extras = {}
    for joint, travel, factors in ((pitch, 2.0, pitch_factors), (roll, 4.0, roll_factors),
                                    (gripper, 8.0, grip_factors)):
        if joint not in available:
            continue
        low, high = bounds(joint)
        # Prefer the side with more room; each phase still stays within the
        # requested stroke and the original working limits.
        direction = 1.0 if high - original[joint] >= original[joint] - low else -1.0
        extras[joint] = tuple(max(low, min(high, original[joint] + direction * travel * strength * value))
                              for value in factors)

    phases = [
        {**{joint: original[joint] + delta * factor for joint, delta in pair.items()},
         **{joint: values[index] for joint, values in extras.items()}}
        for index, factor in enumerate(body_factors)
    ]
    touched = tuple(joint for joint in ALL_JOINTS
                    if any(joint in phase and abs(phase[joint] - original[joint]) > 1e-9 for phase in phases))
    if not touched:
        raise ValueError("No companion gesture has usable travel at the current measured pose.")
    return [{joint: phase[joint] for joint in touched} for phase in phases], touched


def _social_skill_phases(
    original: Mapping[str, float], limits: Mapping[str, tuple[float, float]],
    available: set[str], skill: str, intensity: str,
) -> tuple[list[dict[str, float]], tuple[str, ...]]:
    """Compile visible body expression within the unchanged working envelope.

    No artificial central pose is introduced at a boundary. Each optional axis
    uses its inward side; the coupled pair uses one common scale and direction.
    Unavailable/out-of-range optional axes remain untouched, never clamped into
    a fake entry or return pose. The engine still checks raw and actual geometry.
    """
    if not isinstance(skill, str) or skill not in SOCIAL_SKILL_PROFILES:
        raise ValueError("Unknown social skill.")
    if not isinstance(intensity, str) or intensity not in {"small", "normal"}:
        raise ValueError("Social skill intensity must be small or normal.")
    profile = SOCIAL_SKILL_PROFILES[skill]
    strength = 0.55 if intensity == "small" else 1.0
    usable = {joint for joint in available
              if float(limits[joint][0]) <= original[joint] <= float(limits[joint][1])}

    def bounds(joint):
        low, high = _inner_limits(joint, limits)
        return min(low, original[joint]), max(high, original[joint])

    shoulder, elbow = "shoulder_lift.pos", "elbow_flex.pos"
    deltas = {}
    if {shoulder, elbow} <= usable:
        pair = {shoulder: 12.0 * strength, elbow: -12.0 * strength * 1.05 / 1.02}
        choices = []
        for direction in (1.0, -1.0):
            scale = 1.0
            for joint, delta in pair.items():
                low, high = bounds(joint)
                room = high - original[joint] if delta * direction > 0 else original[joint] - low
                scale = min(scale, max(0.0, room) / abs(delta))
            choices.append((scale, direction))
        scale, direction = max(choices, key=lambda value: value[0])
        deltas.update({joint: delta * scale * direction for joint, delta in pair.items()})

    for joint, maximum, preferred in (("shoulder_pan.pos", 6.0, 1.0),
                                      ("wrist_flex.pos", 4.5, -1.0),
                                      ("wrist_roll.pos", 9.0, 1.0)):
        if joint not in usable:
            continue
        low, high = bounds(joint)
        positive, negative = high - original[joint], original[joint] - low
        direction = preferred if abs(positive - negative) < 1e-9 else (1.0 if positive > negative else -1.0)
        room = positive if direction > 0 else negative
        deltas[joint] = direction * min(maximum * strength, max(0.0, room))

    phases = []
    for body, yaw, pitch, roll in profile.phases:
        factors = {shoulder: body, elbow: body, "shoulder_pan.pos": yaw,
                   "wrist_flex.pos": pitch, "wrist_roll.pos": roll}
        phases.append({joint: original[joint] + delta * factors[joint] for joint, delta in deltas.items()})
    touched = tuple(joint for joint in ALL_JOINTS if joint in deltas and abs(deltas[joint]) > 1e-9
                    and any(abs(phase[joint] - original[joint]) > 1e-9 for phase in phases))
    if not touched:
        raise ValueError("No social skill has usable travel at the current measured pose.")
    return [{joint: phase[joint] for joint in touched} for phase in phases], touched


def build_agent_motion_plan(
    actions: Sequence[Mapping[str, Any]],
    *,
    current_positions: Mapping[str, float],
    home_positions: Mapping[str, float],
    limits: Mapping[str, tuple[float, float]],
    fixed_positions: Mapping[str, float],
    gripper_open_is_high: bool,
    pet_restore_positions: Mapping[str, float] | None,
    recovery_joints: Sequence[str] | None = None,
    excluded_joints: Sequence[str] = (),
) -> AgentMotionPlan:
    """Validate semantic actions and expand them into safe joint-space keyframes."""

    if not isinstance(actions, Sequence) or isinstance(actions, (str, bytes)):
        raise ValueError("actions must be an array.")
    if not 1 <= len(actions) <= MAX_LOCAL_AGENT_ACTIONS:
        raise ValueError(f"A local Agent plan must contain 1 to {MAX_LOCAL_AGENT_ACTIONS} actions.")
    _validate_agent_envelope(limits, fixed_positions)
    excluded = _excluded_agent_joints(excluded_joints)
    fixed_positions = {joint: value for joint, value in fixed_positions.items() if joint not in excluded}
    available = set(limits) - set(fixed_positions) - excluded

    current = _validated_positions(current_positions, "Current positions")
    # ``home_positions`` is the robot pose captured at connection time.  It is
    # deliberately independent of ControlEngine._neutral, which is a human-pose
    # feature sample used only by the live visual-following controller.
    home = _validated_positions(home_positions, "Robot connection/home positions")
    # Retain the argument for compatibility.  Lowering and raising remain
    # independently callable and do not require a prior pet interaction.
    if pet_restore_positions is not None:
        _validated_positions(pet_restore_positions, "Legacy pet-pose positions")
    save_restore: dict[str, float] | None = None
    clear_restore = False
    frames: list[AgentKeyframe] = []
    action_names: list[str] = []
    action_starts: list[dict[str, float]] = []
    semantic_speed_scale = 1.0

    def restore(positions: Mapping[str, float], joints: Sequence[str], working_limits) -> dict[str, float]:
        return _restore_updates(positions, tuple(joint for joint in joints if joint not in excluded), working_limits)

    def add(
        label: str, updates: Mapping[str, float], hold_s: float = 0.08,
        *, completed_cycles: int = 0, duration_s: float | None = None,
        joint_timing: Mapping[str, Mapping[str, float]] | None = None,
    ) -> None:
        nonlocal current
        if excluded:
            updates = _validated_updates(updates)
            if joint_timing is not None:
                # Validate the original schedule before removing disabled axes.
                AgentKeyframe(label, updates, hold_s, tuple(updates), action_index,
                              completed_cycles, duration_s, joint_timing)
                joint_timing = {joint: timing for joint, timing in joint_timing.items() if joint not in excluded}
            updates = {joint: value for joint, value in updates.items() if joint not in excluded}
            if not updates and label != "wait":
                return
        current = _clamped_target(
            current,
            updates,
            limits=limits,
            fixed_positions=fixed_positions,
        )
        active = tuple(joint for joint in ALL_JOINTS if joint in updates)
        frames.append(AgentKeyframe(
            label, current, hold_s, active, action_index, completed_cycles, duration_s, joint_timing,
            speed_scale=semantic_speed_scale,
        ))
        if len(frames) > MAX_AGENT_KEYFRAMES:
            raise ValueError(f"A local Agent plan may contain at most {MAX_AGENT_KEYFRAMES} keyframes.")

    def offsets(reference: Mapping[str, float], fractions: Mapping[str, float]) -> dict[str, float]:
        """Add optional gestures only on axes whose measured starts are in range."""
        result = {}
        for joint, fraction in fractions.items():
            if joint not in available:
                continue
            low, high = map(float, limits[joint])
            start = float(reference[joint])
            if not low <= start <= high:
                # An unrelated axis may rest just outside a working limit. Keep
                # its measured position and leave it inactive; never manufacture
                # an in-range origin or a return target for an optional flourish.
                continue
            offset = (high - low) * fraction
            proposed = max(low, min(high, start + offset))
            reverse = max(low, min(high, start - offset))
            if abs(proposed - start) < abs(offset) * 0.25 and abs(reverse - start) > abs(proposed - start):
                proposed = reverse
            result[joint] = proposed
        return result

    for action_index, item in enumerate(actions):
        if not isinstance(item, Mapping):
            raise ValueError("Every Agent action must be an object.")
        name = item.get("name")
        arguments = item.get("arguments", {})
        if not isinstance(name, str) or name not in ALLOWED_AGENT_ACTIONS:
            raise ValueError(f"Unsupported Agent action: {name!r}")
        if not isinstance(arguments, Mapping):
            raise ValueError(f"arguments for {name} must be an object.")
        action_names.append(name)
        action_starts.append(current)
        # Normal retains the existing configured ceiling. Fast never raises
        # that ceiling; slow lengthens both explicit ramps and paced ramps.
        semantic_speed_scale = 1.0
        if name not in {"wait", "move_joints", "play_saved_action", "play_follower_trajectory", "return_to_plan_start"}:
            speed = arguments.get("speed", "normal")
            if not isinstance(speed, str) or speed not in {"slow", "normal", "fast"}:
                raise ValueError("Agent speed must be slow, normal or fast.")
            semantic_speed_scale = 0.5 if speed == "slow" else 1.0

        if name == "perform_greeting":
            closed = _gripper_goal(
                limits, open_gripper=False, open_is_high=gripper_open_is_high
            )
            opened = _gripper_goal(
                limits, open_gripper=True, open_is_high=gripper_open_is_high
            )
            original = dict(current)
            close_companions = offsets(original, {
                "elbow_flex.pos": -0.035, "wrist_flex.pos": -0.025, "wrist_roll.pos": 0.04,
            })
            open_companions = offsets(original, {
                "elbow_flex.pos": 0.035, "wrist_flex.pos": 0.025, "wrist_roll.pos": -0.04,
            })
            count = _count(arguments, default=2)
            for index in range(count):
                add(f"greeting close {index + 1}/{count}", {**close_companions, "gripper.pos": closed}, 0.06)
                add(f"greeting open {index + 1}/{count}", {**open_companions, "gripper.pos": opened}, 0.06,
                    completed_cycles=index + 1)
            add("greeting restore", restore(original, (*close_companions, "gripper.pos"), limits), 0.08,
                completed_cycles=count)
        elif name in {"open_gripper", "close_gripper"}:
            original = dict(current)
            companions = offsets(original, {"elbow_flex.pos": 0.035, "wrist_flex.pos": -0.025})
            add(name.replace("_", " "), {
                **companions,
                "gripper.pos": _gripper_goal(
                    limits, open_gripper=name == "open_gripper", open_is_high=gripper_open_is_high,
                ),
            })
            if companions:
                add("gripper companions restore; retain requested gripper state",
                    restore(original, tuple(companions), limits))
        elif name in {"wave_wrist", "happy_wiggle"}:
            count = _count(arguments, default=3 if name == "wave_wrist" else 2)
            original = dict(current)
            companion_joints = ("shoulder_pan.pos", "elbow_flex.pos", "wrist_flex.pos")
            if name == "happy_wiggle":
                companion_joints = (*companion_joints, "shoulder_lift.pos")
            left_companions = offsets(original, {joint: 0.025 for joint in companion_joints})
            right_companions = offsets(original, {joint: -0.025 for joint in companion_joints})
            return_targets = restore(original, (*left_companions, "wrist_roll.pos"), limits)
            low, high = limits["wrist_roll.pos"]
            amplitude_scale = _number(arguments, "amplitude", 1.0, 0.25, 1.0)
            amplitude = min(WRIST_WAVE_MAX_AMPLITUDE, (high - low) * 0.18) * amplitude_scale
            # Shorten each stroke independently using the measured origin.
            # At the margin only wave inward, without forcing a new origin.
            origin = original["wrist_roll.pos"]
            inner_low, inner_high = _inner_limits("wrist_roll.pos", limits)
            left = min(amplitude, max(0.0, origin - inner_low))
            right = min(amplitude, max(0.0, inner_high - origin))
            for index in range(count):
                add(
                    f"{name} left {index + 1}/{count}",
                    {**left_companions, "wrist_roll.pos": origin - left},
                )
                add(
                    f"{name} right {index + 1}/{count}",
                    {**right_companions, "wrist_roll.pos": origin + right},
                    completed_cycles=index + 1,
                )
            add(f"{name} restore", return_targets, completed_cycles=count)
        elif name == "nod":
            count = _count(arguments, default=2)
            intensity = arguments.get("intensity", "normal")
            if intensity not in {"small", "normal"}:
                raise ValueError("Nod intensity must be small or normal.")
            original = dict(current)
            companions = offsets(original, {"shoulder_lift.pos": -0.025, "wrist_roll.pos": 0.04})
            return_targets = restore(
                original, (*companions, "elbow_flex.pos", "wrist_flex.pos"), limits,
            )
            up, down = _pet_pair(
                original, limits, travel_scale=0.55 if intensity == "small" else 1.0,
                available_joints=tuple(available),
            )
            for index in range(count):
                add(f"nod down {index + 1}/{count}", {**companions, **down}, 0.08)
                add(f"nod up {index + 1}/{count}", return_targets, 0.08,
                    completed_cycles=index + 1)
            add("nod restore measured start", return_targets, 0.10, completed_cycles=count)
        elif name == "perform_social_skill":
            if set(arguments) - {"skill", "intensity", "count", "speed"}:
                raise ValueError("Unknown social skill argument.")
            if arguments.get("speed", "slow") not in {"slow", "normal"}:
                raise ValueError("Social skill speed must be slow or normal.")
            semantic_speed_scale = 0.5 if arguments.get("speed", "slow") == "slow" else 1.0
            skill, intensity = arguments.get("skill"), arguments.get("intensity", "normal")
            count = _count(arguments, default=1)
            original = dict(current)
            phases, touched = _social_skill_phases(original, limits, available, skill, intensity)
            profile = SOCIAL_SKILL_PROFILES[skill]
            action_names[-1] = f"perform_social_skill:{skill}"
            for cycle in range(count):
                for index, updates in enumerate(phases):
                    add(f"social {skill} {cycle + 1}/{count} phase {index + 1}/{len(phases)}",
                        updates, profile.holds[index], duration_s=profile.duration_s)
                add(f"social {skill} restore measured start {cycle + 1}/{count}",
                    restore(original, touched, limits), 0.08,
                    duration_s=0.9, completed_cycles=cycle + 1)
        elif name == "perform_response_gesture":
            category = arguments.get("category", "neutral")
            if not isinstance(category, str):
                raise ValueError("Response category must be a string.")
            amplitude = arguments.get("amplitude", 1.0)
            if (isinstance(amplitude, bool) or not isinstance(amplitude, (int, float))
                    or not math.isfinite(amplitude) or not 0.1 <= amplitude <= 1.0):
                raise ValueError("Response amplitude must be between 0.1 and 1.0.")
            original = dict(current)
            gesture_available = {
                joint for joint in available
                if float(limits[joint][0]) <= original[joint] <= float(limits[joint][1])
            }
            companion = arguments.get("_companion", False)
            if type(companion) is not bool:
                raise ValueError("Local companion choreography flag must be a boolean.")
            if companion:
                phases, touched = _companion_response_phases(original, limits, gesture_available, amplitude, category)
                for index, updates in enumerate(phases):
                    add(f"companion {category} phase {index + 1}/{len(phases)}", updates,
                        0.06, duration_s=0.6)
                add(f"companion {category} restore measured start", restore(original, touched, limits),
                    0.0, duration_s=0.7)
                action_names[-1] = f"perform_response_gesture:companion_{category}"
                continue
            template = _response_template(category, original, limits, tuple(gesture_available))
            touched = tuple(
                joint for joint in ALL_JOINTS if joint in gesture_available
                if any(joint in phase for phase in template.phases)
            )
            return_targets = restore(original, touched, limits)
            orientations: dict[str, float] = {}
            for index, phase in enumerate(template.phases):
                updates: dict[str, float] = {}
                for joint, fraction in phase.items():
                    if joint not in gesture_available:
                        continue
                    low, high = limits[joint]
                    inner_low, inner_high = _inner_limits(joint, limits)
                    offset = (float(high) - float(low)) * fraction * amplitude
                    start = original[joint]
                    if joint not in orientations:
                        proposed = max(inner_low, min(inner_high, start + offset))
                        reverse = max(inner_low, min(inner_high, start - offset))
                        orientation = (
                            -1.0 if abs(proposed - start) < abs(offset) * 0.25
                            and abs(reverse - start) > abs(proposed - start) else 1.0
                        )
                        orientations[joint] = orientation
                    proposed = max(
                        inner_low, min(inner_high, start + offset * orientations[joint])
                    )
                    # A preferred inner margin must not manufacture a larger
                    # auxiliary stroke when the measured pose is near an edge.
                    updates[joint] = max(start - abs(offset), min(start + abs(offset), proposed))
                add(
                    f"response {template.name} phase {index + 1}/{len(template.phases)}",
                    updates, template.hold_s,
                )
            add(f"response {template.name} restore measured start", return_targets, 0.10)
            action_names[-1] = f"perform_response_gesture:{template.name}"
        elif name == "enter_pet_pose":
            original = dict(current)
            return_targets, down = _pet_pair(original, limits, available_joints=tuple(available))
            companions = offsets(original, {"shoulder_lift.pos": -0.02, "wrist_roll.pos": 0.03})
            return_targets.update(restore(original, tuple(companions), limits))
            add("lower head directly and hold two seconds", {**companions, **down}, 2.0)
            add("pet restore measured start", return_targets, 0.10)
            clear_restore = True
        elif name == "leave_pet_pose":
            up = offsets(current, {"shoulder_lift.pos": 0.02})
            for joint, max_travel in HEAD_UP_MAX_TRAVEL.items():
                if joint not in available:
                    continue
                low, high = map(float, limits[joint])
                if not low <= current[joint] <= high:
                    raise ValueError(f"Head gesture starts outside the configured range: {joint}.")
                up[joint] = min(high, current[joint] + min(max_travel, (high - low) * 0.08))
            add("raise head a small step from measured pose", up, 0.15)
            clear_restore = True
        elif name == "return_to_action_start":
            joints = tuple(available if recovery_joints is None else (joint for joint in recovery_joints if joint not in excluded))
            if not set(joints) <= available:
                raise ValueError("Recovery may only move previously controlled joints.")
            add(
                "return to previous measured action start",
                restore(home, joints, limits),
                0.15,
            )
            clear_restore = True
        elif name == "return_to_neutral":
            add(
                "return to connection pose",
                restore(home, tuple(joint for joint in ALL_JOINTS if joint in available), limits),
                0.15,
            )
            clear_restore = True
        elif name == "return_to_plan_start":
            start_index = arguments.get("start_action_index", 0)
            if type(start_index) is not int or not 0 <= start_index < action_index:
                raise ValueError("Invalid action group start index.")
            touched = {
                joint for frame in frames if frame.action_index >= start_index
                for joint in frame.active_joints
            }
            joints = tuple(joint for joint in ALL_JOINTS if joint in touched)
            add(
                "return to this plan's measured start",
                restore(action_starts[start_index], joints, limits),
                0.0,
            )
        elif name == "wait":
            seconds = _number(arguments, "seconds", 1.0, 0.0, 10.0)
            add("wait", {}, seconds)
        elif name == "play_follower_trajectory":
            if excluded:
                labels = ", ".join(f"ID{index}" for index, joint in enumerate(ALL_JOINTS, 1) if joint in excluded)
                raise ValueError(f"录制轨迹包含已停用关节 {labels}，无法在当前模式播放；请选择其他关节动作。")
            if set(arguments) - {"samples", "return_to_start", "calibration_fingerprint"}:
                raise ValueError("Unknown follower-trajectory argument.")
            trajectory = follower_trajectory(arguments.get("samples"), limits)
            return_to_start = arguments.get("return_to_start", False)
            if type(return_to_start) is not bool:
                raise ValueError("Return-to-start must be a boolean.")
            entry = dict(current)
            add("approach recorded start", trajectory.position_at(0.0), 0.0)
            add("play recorded follower trajectory", trajectory.position_at(trajectory.duration_s), 0.0)
            frames[-1] = AgentKeyframe(
                frames[-1].label, frames[-1].targets, active_joints=frames[-1].active_joints,
                action_index=action_index, trajectory=trajectory,
            )
            if return_to_start:
                add("return to recording entry pose", restore(entry, ALL_JOINTS, limits), 0.0)
        elif name == "play_saved_action":
            if set(arguments) - {"frames", "return_to_start"}:
                raise ValueError("Unknown saved-action argument.")
            saved_frames = arguments.get("frames")
            if (not isinstance(saved_frames, Sequence) or isinstance(saved_frames, (str, bytes))
                    or not 1 <= len(saved_frames) <= MAX_SAVED_ACTION_FRAMES):
                raise ValueError(f"A saved action must contain 1 to {MAX_SAVED_ACTION_FRAMES} expanded frames.")
            primitives: list[AgentKeyframe] = []
            for index, saved_frame in enumerate(saved_frames):
                if not isinstance(saved_frame, Mapping) or set(saved_frame) - {"targets", "hold_s", "duration_s", "joint_timing"}:
                    raise ValueError("Invalid saved-action frame.")
                updates = _validated_updates(saved_frame.get("targets", {}))
                if not updates:
                    raise ValueError("Every saved-action frame requires at least one joint target.")
                duration = None if saved_frame.get("duration_s") is None else _number(
                    saved_frame, "duration_s", 0.1, 0.1, 10.0,
                )
                primitives.append(AgentKeyframe(
                    f"saved action frame {index + 1}/{len(saved_frames)}", updates,
                    _number(saved_frame, "hold_s", 0.0, 0.0, 10.0),
                    tuple(joint for joint in ALL_JOINTS if joint in updates), duration_s=duration,
                    joint_timing=saved_frame.get("joint_timing"),
                ))
            if excluded and not any(set(frame.active_joints) - excluded for frame in primitives):
                if type(arguments.get("return_to_start", False)) is not bool:
                    raise ValueError("return_to_start must be a boolean.")
                # A compound request may still contain a usable later action.
                # Reject disabled-only requests once the whole plan is known.
                continue
            # Capture this action's entry pose, after earlier semantic actions.
            # A full-plan start or connection pose would undo an earlier open
            # gripper/pose command when a compound interaction reaches here.
            compiled = sequence(
                *primitives, current_positions=current, limits=limits,
                fixed_positions=fixed_positions,
                return_to_start=arguments.get("return_to_start", False),
                excluded_joints=tuple(excluded),
            )
            for frame in compiled.keyframes:
                add(frame.label, {joint: frame.targets[joint] for joint in frame.active_joints},
                    frame.hold_s, duration_s=frame.duration_s, joint_timing=frame.joint_timing)
        elif name == "move_joints":
            if set(arguments) - {"targets", "hold_s", "duration_s", "return_to_start", "joint_timing"}:
                raise ValueError("Unknown local joint-motion argument.")
            updates = _validated_updates(arguments.get("targets", {}))
            if not updates:
                raise ValueError("move_joints requires at least one joint target.")
            restore(updates, tuple(updates), limits)
            hold_s = _number(arguments, "hold_s", 0.0, 0.0, 10.0)
            duration_s = None if arguments.get("duration_s") is None else _number(arguments, "duration_s", 0.1, 0.05, 10.0)
            return_to_start = arguments.get("return_to_start", False)
            if not isinstance(return_to_start, bool):
                raise ValueError("return_to_start must be a boolean.")
            original = dict(current)
            add("local joint targets", updates, hold_s, duration_s=duration_s,
                joint_timing=arguments.get("joint_timing"))
            if return_to_start:
                add("local joints restore measured start", restore(original, tuple(updates), limits), 0.0,
                    duration_s=duration_s)

    if excluded and not any(frame.active_joints for frame in frames) and any(name != "wait" for name in action_names):
        raise _excluded_motion_error(excluded)
    if not frames:
        raise ValueError("Agent plan did not produce any motion keyframes.")
    explicit_seconds = sum(
        frame.hold_s + (frame.trajectory.duration_s if frame.trajectory else frame.duration_s or 0.0)
        for frame in frames
    )
    if explicit_seconds > MAX_EXPLICIT_PLAN_SECONDS:
        raise ValueError(f"Explicit motion and hold times may total at most {MAX_EXPLICIT_PLAN_SECONDS:g} seconds.")
    return AgentMotionPlan(
        name=" + ".join(action_names),
        keyframes=tuple(frames),
        pet_restore_to_save=save_restore,
        clear_pet_restore_on_complete=clear_restore,
    )


def step_toward_agent_target(
    current_positions: Mapping[str, float],
    target_positions: Mapping[str, float],
    *,
    fixed_positions: Mapping[str, float],
    max_step: float | Mapping[str, float],
    speed_scale: float,
) -> tuple[dict[str, float], bool]:
    current = _validated_positions(current_positions, "Current Agent positions")
    target = _validated_positions(target_positions, "Agent keyframe target")
    fixed = _validated_updates(fixed_positions)
    moving = AGENT_JOINTS - fixed.keys()
    if isinstance(max_step, Mapping) and moving - max_step.keys():
        raise ValueError("Agent max_step is missing an active joint's limit.")
    raw_steps = [max_step[joint] for joint in moving] if isinstance(max_step, Mapping) else [max_step]
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in raw_steps):
        raise ValueError("Agent max_step must contain numeric step limits.")
    steps = (
        {joint: float(max_step[joint]) for joint in moving}
        if isinstance(max_step, Mapping)
        else {joint: float(max_step) for joint in moving}
    )
    if not all(math.isfinite(value) and value > 0 for value in steps.values()):
        raise ValueError("Agent max_step must be positive and finite for every controlled joint.")
    if not math.isfinite(speed_scale) or not 0.0 < speed_scale <= 1.0:
        raise ValueError("Agent speed_scale must be in (0, 1].")

    result: dict[str, float] = {}
    reached = True
    for joint in ALL_JOINTS:
        if joint in fixed:
            result[joint] = fixed[joint]
            continue
        step = steps[joint] * speed_scale
        delta = target[joint] - current[joint]
        if abs(delta) > step:
            reached = False
            delta = math.copysign(step, delta)
        result[joint] = current[joint] + delta
        if abs(target[joint] - result[joint]) > 1e-6:
            reached = False
    return {joint: result[joint] for joint in ALL_JOINTS}, reached
