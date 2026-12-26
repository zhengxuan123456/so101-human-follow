"""Local companion behavior. The caller owns camera freshness and motion safety."""

from __future__ import annotations

import math
from copy import deepcopy
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from .pose_math import Landmark
from .gaze_controller import GAZE_HORIZONTAL_COMMAND_LEAD
from .safety import gripper_position_for_hand

if TYPE_CHECKING:
    from .pose_detector import PoseDetection


_YAW = "shoulder_pan.pos"
_SHOULDER = "shoulder_lift.pos"
_ELBOW = "elbow_flex.pos"
_WRIST = "wrist_flex.pos"
_ROLL = "wrist_roll.pos"
_GRIPPER = "gripper.pos"
_GRIPPER_SPEED = 120.0
_TRAVEL = {_YAW: 20.0, _SHOULDER: 15.0, _ELBOW: 20.0, _WRIST: 24.0}
_SPEED = {_YAW: 12.0, _SHOULDER: 23.0, _ELBOW: 26.0, _WRIST: 22.0}
_SEARCH_SPEED = 9.0
_EXPRESSION_AXES = (_SHOULDER, _ELBOW)
_EXPRESSION_TRAVEL = 1.5
_EXPRESSION_SPEED = 1.0
_EXPRESSION_LEAD = 0.5
_CONTINUOUS_EXPRESSION_TRAVEL = {_SHOULDER: 12.0, _ELBOW: 14.0}
_CONTINUOUS_EXPRESSION_SPEED = 3.0
# 固定的软件领先预算，仍须与调用方的配置上限取最小值；不是物理角度。
# 不随停滞自增，避免为了“追上”而不断积累更远的目标。
_CONTINUOUS_EXPRESSION_LEAD = 3.0
# Match the existing measured-progress/loaded-settling policy; these are not
# extra command authority. Endpoint acceptance always also needs real motion.
_EXPRESSION_PROGRESS_EPSILON = 0.1
_EXPRESSION_ERROR_TOLERANCE = 0.6
_EXPRESSION_SETTLE_TOLERANCE = 2.5
_EXPRESSION_SETTLE_TIME = 0.35
_TRACKING_BIAS_RATE = 0.4
_TRACKING_BIAS_GAIN = 0.8
_TRACKING_RESPONSE_WINDOW = 0.4
_EXPRESSION_STYLES = {
    "neutral": (1.0, 1.0), "curious": (0.9, 1.08), "happy": (1.0, 0.95),
    "cute": (0.85, 1.12), "encouraging": (0.95, 1.0),
}
# 各技能是有进入、停留、回落节奏的归一化相位轮廓，沿同一肩肘补偿方向展开。
# 所有轮廓都在 [0, 1] 内，最终仍经过原起点、局部行程、速度与反馈限幅。
_BEHAVIOR_PROFILES = {
    "attend": (1.0, 1.0, None),
    "greet": (0.9, 0.85, ((0., 0.), (.18, 1.), (.27, 1.), (.43, .2), (.60, .75), (.70, .75), (1., 0.))),
    "listen": (0.30, 1.4, ((0., 0.), (.25, .8), (.65, .8), (1., 0.))),
    "curious": (0.85, 1.15, ((0., 0.), (.20, .6), (.48, .6), (.68, 1.), (.78, 1.), (1., 0.))),
    "stretch": (1.0, 1.4, ((0., 0.), (.38, 1.), (.62, 1.), (1., 0.))),
    "happy": (0.95, 0.8, ((0., 0.), (.18, 1.), (.34, .15), (.53, .85), (.70, .15), (.85, .5), (1., 0.))),
    "rest": (0.15, 1.8, ((0., 0.), (.30, 0.), (.58, 1.), (.82, 0.), (1., 0.))),
    "search": (0.45, 1.2, ((0., 0.), (.25, .8), (.42, .8), (.65, .3), (.78, .3), (1., 0.))),
}
_HAND_AXES = (_ROLL, _GRIPPER)
_HAND_ROLL_TRAVEL = 6.0
# Nose, eyes, and corners of the mouth in MediaPipe Pose's 33-point layout.
_FACE_POINTS = (0, 2, 5, 9, 10)


class CompanionRangeError(ValueError):
    """A moving axis left its envelope; stop and rebuild the remaining axes."""


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def face_center(
    landmarks: Sequence[Landmark], *, min_confidence: float = 0.55,
) -> tuple[float, float] | None:
    """Aim at a visible face using the landmarks of the tracked person."""
    reliable = [
        landmarks[index] for index in _FACE_POINTS
        if index < len(landmarks)
        and all(math.isfinite(value) for value in (
            landmarks[index].x, landmarks[index].y, landmarks[index].visibility, landmarks[index].presence,
        ))
        and landmarks[index].visibility >= min_confidence
        and landmarks[index].presence >= min_confidence
        and 0.0 <= landmarks[index].x <= 1.0
        and 0.0 <= landmarks[index].y <= 1.0
    ]
    if len(reliable) < 2:
        return None
    if max(max(point.x for point in reliable) - min(point.x for point in reliable),
           max(point.y for point in reliable) - min(point.y for point in reliable)) < 0.015:
        return None
    return (
        sum(point.x for point in reliable) / len(reliable),
        sum(point.y for point in reliable) / len(reliable),
    )


def head_target(detection: PoseDetection) -> tuple[float, float] | None:
    """Prefer the independent head channel, including frames without a body."""
    if (getattr(detection, "head_source", None) == "ambiguous"
            or getattr(detection, "head_state", "") in {
                "confirming", "unverified", "unavailable", "ambiguous", "lost",
            }
            or detection.people_count > 1 or detection.reason == "person changed"):
        return None
    center = getattr(detection, "head_center", None)
    confidence = getattr(detection, "head_confidence", 0.0)
    if center is not None:
        try:
            x, y = map(float, center)
            confidence = float(confidence)
        except (TypeError, ValueError, OverflowError):
            pass
        else:
            if (all(math.isfinite(value) for value in (x, y, confidence))
                    and 0.55 <= confidence <= 1.0 and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                return x, y
    return face_center(detection.landmarks)


def companion_hand_openness(detection: PoseDetection) -> float | None:
    """Return the current hand channel only if the detector marked it reliable."""
    if detection.features is None or "hand_open" not in detection.valid_features:
        return None
    openness = detection.features.hand_open
    return openness if 0.0 <= openness <= 1.0 else None


class CompanionMotion:
    """Combine image-based gaze with an optional shoulder/elbow preset."""

    def __init__(
        self, initial_positions: Mapping[str, float], limits: Mapping[str, tuple[float, float]],
        *, gripper_open_is_high: bool = True, face_only: bool = False,
        gaze_axes: tuple[str, ...] | None = None, expressive: bool = False,
        hand_interaction: bool = False, hand_roll_gain: float = 90.0, hand_roll_sign: float = 1.0,
        continuous_expression: bool = False,
        require_expression_write_ack: bool = False,
        feedback_tracking_compensation: bool = False,
    ) -> None:
        if type(face_only) is not bool:
            raise ValueError("face_only must be a boolean.")
        if gaze_axes is not None and (
            not face_only or not isinstance(gaze_axes, tuple) or not gaze_axes
            or len(set(gaze_axes)) != len(gaze_axes) or not set(gaze_axes) <= {_YAW, _WRIST}
        ):
            raise ValueError("gaze_axes must select camera axes in face_only mode.")
        if type(expressive) is not bool or (expressive and (not face_only or gaze_axes != (_YAW,))):
            raise ValueError("Expressive companion motion requires horizontal face-only gaze.")
        if type(continuous_expression) is not bool or (continuous_expression and not expressive):
            raise ValueError("Continuous expression requires the expressive horizontal preset.")
        if type(require_expression_write_ack) is not bool:
            raise ValueError("Expression write acknowledgement must be a boolean.")
        if (type(feedback_tracking_compensation) is not bool
                or feedback_tracking_compensation and not continuous_expression):
            raise ValueError("Tracking compensation requires continuous expression and a boolean flag.")
        if type(hand_interaction) is not bool or (hand_interaction and (not face_only or gaze_axes != (_YAW,))):
            raise ValueError("Hand interaction requires horizontal face-only gaze.")
        if hand_interaction and (
            isinstance(hand_roll_gain, bool) or not isinstance(hand_roll_gain, (int, float))
            or not math.isfinite(hand_roll_gain) or hand_roll_gain <= 0
            or isinstance(hand_roll_sign, bool) or hand_roll_sign not in {-1.0, 1.0}
        ):
            raise ValueError("Hand roll mapping requires a finite positive gain and a direction of -1 or 1.")
        self.face_only = face_only
        self.expressive = expressive
        self.continuous_expression = continuous_expression
        self._require_expression_write_ack = require_expression_write_ack
        self.feedback_tracking_compensation = feedback_tracking_compensation
        self._pending_expression_write = None
        self.hand_interaction = hand_interaction
        self.hand_active = False
        self.hand_roll_active = False
        self._hand_axes: tuple[str, ...] = ()
        self._hand_roll_gain, self._hand_roll_sign = hand_roll_gain, hand_roll_sign
        self._hand_roll_neutral: float | None = None
        self._hand_roll_origin: float | None = None
        self._expression_axes: tuple[str, ...] = ()
        self._gripper_limits = limits.get(_GRIPPER)
        self._gripper_open_is_high = gripper_open_is_high
        self._gripper_position = initial_positions.get(_GRIPPER)
        self.gripper_active = False
        axes = ((_YAW, _WRIST) if gaze_axes is None else gaze_axes) if face_only else _TRAVEL
        self._limits = {joint: limits[joint] for joint in axes}
        # The two small, opposing pitch offsets are optional as a pair. An
        # unavailable body joint cannot prevent the camera from following yaw.
        if expressive:
            try:
                pair_limits = {joint: tuple(map(float, limits[joint])) for joint in _EXPRESSION_AXES}
                valid_pair = all(
                    len(pair_limits[joint]) == 2 and all(math.isfinite(value) for value in pair_limits[joint])
                    and pair_limits[joint][0] < pair_limits[joint][1]
                    and pair_limits[joint][0] <= self._position(initial_positions, joint) <= pair_limits[joint][1]
                    for joint in _EXPRESSION_AXES
                )
            except (KeyError, TypeError, ValueError, OverflowError):
                valid_pair = False
            if valid_pair:
                self._limits.update(pair_limits)
                self._expression_axes = _EXPRESSION_AXES
        if hand_interaction:
            hand_axes = []
            for joint in _HAND_AXES:
                try:
                    low, high = map(float, limits[joint])
                    position = self._position(initial_positions, joint)
                    available = (math.isfinite(low) and math.isfinite(high) and low < high
                                 and low <= position <= high)
                except (KeyError, TypeError, ValueError, OverflowError):
                    available = False
                if available:
                    self._limits[joint] = (low, high)
                    hand_axes.append(joint)
            self._hand_axes = tuple(hand_axes)
        self.blocked_joints: dict[str, str] = {}
        # Keep real encoder positions intact. An axis outside its envelope is
        # omitted from powered targets while the remaining axes can still work.
        for joint, (low, high) in tuple(self._limits.items()):
            position = self._position(initial_positions, joint)
            if not low <= position <= high:
                label = "舵机 1" if joint == _YAW else joint
                self.blocked_joints[joint] = (
                    f"{label} 当前位置 {position:.2f} 超出陪伴限位 "
                    f"[{low:.2f}, {high:.2f}]，已暂停该轴，请恢复到允许范围后重新开启陪伴。"
                )
                del self._limits[joint]
        self._origin = self.measured_positions(initial_positions)
        self._bounds: dict[str, tuple[float, float]] = {}
        for joint, (low, high) in self._limits.items():
            position = self._origin[joint]
            if joint in self._expression_axes:
                travel = (_CONTINUOUS_EXPRESSION_TRAVEL[joint] if continuous_expression else _EXPRESSION_TRAVEL)
                self._bounds[joint] = (max(low, position - travel), min(high, position + travel))
                continue
            if joint in self._hand_axes:
                self._bounds[joint] = ((max(low, position - _HAND_ROLL_TRAVEL),
                                        min(high, position + _HAND_ROLL_TRAVEL)) if joint == _ROLL
                                       else (low, high))
                continue
            travel = _TRAVEL[joint]
            # Continuous motion should not command calibrated endpoints: normal
            # tracking error can otherwise put the next encoder sample outside.
            margin = min((high - low) * 0.05, travel * 0.25)
            self._bounds[joint] = (
                max(low + margin, position - travel), min(high - margin, position + travel),
            )
            if joint in {_YAW, _WRIST}:
                # A verified near-edge calibration ends slightly inward. Keep
                # that chosen resting pose instead of jumping to the wider
                # continuous-motion margin; outward travel stays bounded there.
                bounded_low, bounded_high = self._bounds[joint]
                self._bounds[joint] = min(bounded_low, position), max(bounded_high, position)
        self._last_positions = dict(self._origin)
        self._phase = 0.0
        self._expression_phase = 0.0
        self._expression_style = "neutral"
        self._behavior = "attend"
        self._behavior_intensity = 1.0
        self._behavior_shape = 0.0
        self._behavior_transition_from: float | None = None
        self._behavior_transition_elapsed = 0.0
        self._continuous_stroke: float | None = None
        self._continuous_period: float | None = None
        self._continuous_direction = 1.0
        self._continuous_room = 0.0
        if continuous_expression and self._expression_axes:
            ratio = 1.05 / 1.02
            options = []
            for direction in (1.0, -1.0):
                room = 8.0
                for joint, delta in ((_SHOULDER, direction), (_ELBOW, -direction * ratio)):
                    low, high = self._bounds[joint]
                    available = high - self._origin[joint] if delta > 0 else self._origin[joint] - low
                    room = min(room, max(0.0, available) / abs(delta))
                options.append((room, direction))
            self._continuous_room, self._continuous_direction = max(options, key=lambda option: option[0])
            self._continuous_room = max(0.0, self._continuous_room - 1e-9)
        body = {joint: self._origin[joint] for joint in self._expression_axes}
        self._trajectory = {"cycle": 0, "segment": None, "anchor": dict(body),
                            "start_targets": dict(body), "stable_anchor": dict(body),
                            "stable_s": 0.0, "reconnect": False}
        self._trajectory_feedback = {"state": "idle", "phase": 0.0, "cycle": 0,
                                     "waiting_reason": "not_started", "write_pending": False}
        self._reset_expression_tracking(body)
        self._search_toward_high: bool | None = None
        self._search_pitch_toward_high: bool | None = None
        self._body_gain = 0.0
        self._yaw_trim = 0.0
        self._pitch_trim = 0.0
        self._gaze_limit_reason = ""

    @property
    def tracks_yaw(self) -> bool:
        return _YAW in self._limits

    @property
    def active_joints(self) -> tuple[str, ...]:
        """Axes selected for this session, including an available expression pair."""
        return tuple(self._limits)

    @property
    def hand_active_joints(self) -> tuple[str, ...]:
        """Hand channels active on the last processed frame, for loss holds."""
        return tuple(joint for joint in self._hand_axes
                     if (self.hand_roll_active if joint == _ROLL else self.gripper_active))

    @property
    def tracks_pitch(self) -> bool:
        return _WRIST in self._limits

    def can_search(self, vertical: bool = False) -> bool:
        return self.tracks_yaw or (vertical and self.tracks_pitch)

    @property
    def yaw_block_reason(self) -> str:
        return self.blocked_joints.get(_YAW, "")

    @property
    def blocked_reason(self) -> str:
        return " ".join(self.blocked_joints.values())

    @property
    def gaze_limit_reason(self) -> str:
        return self._gaze_limit_reason

    @property
    def gaze_bounds(self) -> dict[str, tuple[float, float]]:
        """Expose a copy of the existing bounded envelope for the two gaze axes."""
        return {joint: self._bounds[joint] for joint in (_YAW, _WRIST) if joint in self._bounds}

    @staticmethod
    def _position(positions: Mapping[str, float], joint: str) -> float:
        try:
            position = float(positions[joint])
        except (KeyError, TypeError, ValueError, OverflowError):
            position = math.nan
        if not math.isfinite(position):
            raise ValueError(f"{joint} 缺少有效的实测位置。")
        return position

    def measured_positions(self, positions: Mapping[str, float]) -> dict[str, float]:
        """Validate encoder feedback on the axes used by the companion preset."""
        measured = {}
        for joint, (low, high) in self._limits.items():
            position = self._position(positions, joint)
            if not low <= position <= high:
                raise CompanionRangeError(
                    f"{joint} 当前位置 {position:.2f} 超出陪伴限位 [{low:.2f}, {high:.2f}]。"
                )
            measured[joint] = position
        return measured

    def resume_from(self, positions: Mapping[str, float]) -> None:
        """Resume from the encoders while preserving the original motion envelope."""
        # If the measured pose has drifted beyond the relative envelope, the
        # limiter will lead it back at the normal rate toward an in-bounds goal.
        self.acknowledge_expression_write(accepted=False)
        self._last_positions = self.measured_positions(positions)
        if self.continuous_expression:
            self._trajectory["reconnect"] = True
            self._reset_expression_tracking(self._last_positions)
        self._gripper_position = positions.get(_GRIPPER)
        self.gripper_active = False
        self.hand_active = False
        self.hand_roll_active = False
        self._hand_roll_neutral = self._hand_roll_origin = None
        self._search_toward_high = None
        self._search_pitch_toward_high = None
        if self.tracks_pitch:
            shoulder = self._last_positions.get(_SHOULDER, self._origin.get(_SHOULDER, 0.0)) - self._origin.get(_SHOULDER, 0.0)
            elbow = self._last_positions.get(_ELBOW, self._origin.get(_ELBOW, 0.0)) - self._origin.get(_ELBOW, 0.0)
            self._pitch_trim = self._joint_offset(
                _WRIST, self._last_positions[_WRIST] - self._origin[_WRIST] + 1.05 * shoulder + 1.02 * elbow,
            )
        if self.tracks_yaw:
            self._yaw_trim = self._joint_offset(_YAW, self._last_positions[_YAW] - self._origin[_YAW])

    def _joint_offset(self, joint: str, offset: float) -> float:
        if joint not in self._bounds:
            return 0.0
        low, high = self._bounds[joint]
        return _clamp(self._origin[joint] + offset, low, high) - self._origin[joint]

    def step(
        self, dt: float, *, face_target: tuple[float, float] | None,
        amplitude: float = 1.0, search: bool = False, max_step: float = math.inf,
        hand_open: float | None = None, search_vertical: bool = False,
        search_high: bool | None = None,
        hand_roll: float | None = None,
        hand_priority_active: bool | None = None,
        expression_active: bool = True,
        expression_command_lead: float = 3.0,
        gaze_delta: tuple[float, float] | None = None,
        measured_positions: Mapping[str, float] | None = None,
        max_command_lead: float | None = None,
    ) -> dict[str, float]:
        """Apply bounded camera correction and the optional seven-second preset.

        Camera corrections come from a separately calibrated image controller.
        Without a correction this method never guesses a camera/motor sign.
        The caller may distinguish active hand intent from a stationary visible
        hand; omitting that signal preserves the original hand-priority policy.
        """
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("Companion motion requires a finite nonnegative timestep.")
        if hand_priority_active is not None and type(hand_priority_active) is not bool:
            raise ValueError("Hand priority must be a boolean or omitted.")
        if type(expression_active) is not bool:
            raise ValueError("Expression activity must be a boolean.")
        if self.continuous_expression and (
                isinstance(amplitude, bool) or not isinstance(amplitude, (int, float))
                or not math.isfinite(amplitude) or isinstance(max_step, bool)
                or not isinstance(max_step, (int, float)) or math.isnan(max_step) or max_step < 0):
            raise ValueError("Continuous expression requires finite amplitude and nonnegative output limits.")
        if self.continuous_expression and (
                isinstance(expression_command_lead, bool) or not isinstance(expression_command_lead, (int, float))
                or not math.isfinite(expression_command_lead) or not 0 < expression_command_lead <= _CONTINUOUS_EXPRESSION_LEAD):
            raise ValueError("Continuous expression lead must be positive and at most three units.")
        paced_yaw = measured_positions is not None or max_command_lead is not None
        measured_yaw = None
        measured = None
        if paced_yaw:
            if (not self.face_only or self.tracks_pitch or not self.tracks_yaw
                    or measured_positions is None or isinstance(max_command_lead, bool)
                    or not isinstance(max_command_lead, (int, float))
                    or not math.isfinite(max_command_lead) or not 0 < max_command_lead <= GAZE_HORIZONTAL_COMMAND_LEAD):
                raise ValueError("Horizontal pacing requires measured yaw and a bounded positive command lead.")
            measured = self.measured_positions(measured_positions)
            measured_yaw = measured[_YAW]
        if (self.expressive or self.hand_interaction) and not paced_yaw:
            raise ValueError("Interactive companion motion requires paced encoder feedback.")
        if face_target is not None and not all(0.0 <= value <= 1.0 for value in face_target):
            face_target = None

        # A delayed control tick must never catch up with a large physical step.
        dt = min(dt, 0.10)
        self._gaze_limit_reason = ""
        if search:
            self._body_gain = 0.0
            self.gripper_active = False
            previous_yaw = self._last_positions.get(_YAW)
            if self._search_toward_high is None and isinstance(search_high, bool):
                self._search_toward_high = search_high
            targets = self._search_yaw(dt, max_step)
            if paced_yaw and _YAW in targets:
                delta = targets[_YAW] - previous_yaw
                if delta:
                    direction = math.copysign(1.0, delta)
                    budget = max(0.0, max_command_lead - direction * (previous_yaw - measured_yaw))
                    targets[_YAW] = previous_yaw + direction * min(abs(delta), budget)
                    self._last_positions[_YAW] = targets[_YAW]
                    self._yaw_trim = self._joint_offset(_YAW, targets[_YAW] - self._origin[_YAW])
            if search_vertical:
                targets.update(self._search_pitch(dt, max_step))
            else:
                self._search_pitch_toward_high = None
            if self._expression_axes:
                targets.update(self._continuous_expression_targets(measured, dt, amplitude, max_step, expression_command_lead)
                               if self.continuous_expression and expression_active else self._hold_expression(measured))
            if self.hand_interaction:
                targets.update(self.hand_targets(dt, measured_positions=measured,
                               hand_open=hand_open, hand_roll=hand_roll,
                               amplitude=amplitude, max_step=max_step))
            return targets

        self._search_toward_high = None
        self._search_pitch_toward_high = None
        if face_target is None:
            self._body_gain = 0.0
            if self.continuous_expression:
                # The engine explicitly permits this body preset only with a
                # fresh SAFE/SLOW scene. A temporary unverified face must not
                # retain an old yaw goal or turn off its independent body cycle.
                targets = {_YAW: measured_yaw}
                self._last_positions[_YAW] = measured_yaw
                self._yaw_trim = self._joint_offset(_YAW, measured_yaw - self._origin[_YAW])
                if self.hand_interaction:
                    targets.update(self.hand_targets(dt, measured_positions=measured,
                                   hand_open=hand_open, hand_roll=hand_roll,
                                   amplitude=amplitude, max_step=max_step))
                if self._expression_axes:
                    targets.update(self._continuous_expression_targets(measured, dt, amplitude, max_step, expression_command_lead)
                                   if expression_active else self._hold_expression(measured))
                return targets
            if self.hand_interaction:
                targets = self.hand_targets(dt, measured_positions=measured,
                                           hand_open=hand_open, hand_roll=hand_roll,
                                           amplitude=amplitude, max_step=max_step)
                if self._expression_axes:
                    targets.update(self._hold_expression(measured))
                return targets
            if self._expression_axes:
                return self._hold_expression(measured)
            return self.gripper_targets(dt, hand_open, amplitude, max_step)

        blend = -math.expm1(-dt / 0.45)
        self._phase = (self._phase + math.tau * dt / 7.0) % math.tau
        x, y = face_target
        edge = max(abs(x - 0.5), abs(y - 0.5))
        # Keep the person in view before adding expressive body motion. A head
        # near an image edge needs the full available camera correction.
        desired_body_gain = (0.0 if self.face_only else
                             amplitude * _clamp(1.0 - (edge - 0.10) / 0.20, 0.0, 1.0))
        yaw_delta, pitch_delta = (0.0, 0.0) if gaze_delta is None else gaze_delta
        if not all(math.isfinite(value) for value in (yaw_delta, pitch_delta)):
            raise ValueError("注视纠偏量必须为有限数值。")
        if paced_yaw:
            if not isinstance(amplitude, (int, float)) or isinstance(amplitude, bool) or not math.isfinite(amplitude):
                raise ValueError("Horizontal gaze amplitude must be finite.")
            yaw_delta *= _clamp(amplitude, 0.0, 1.0)
            previous_goal = self._last_positions[_YAW]
            if yaw_delta:
                direction = math.copysign(1.0, yaw_delta)
                lead = direction * (previous_goal - measured_yaw)
                advance = min(abs(yaw_delta), max(0.0, max_command_lead - lead))
                previous_goal += direction * advance
            self._yaw_trim = self._joint_offset(_YAW, previous_goal - self._origin[_YAW])
        else:
            self._yaw_trim = self._joint_offset(_YAW, self._yaw_trim + yaw_delta) if self.tracks_yaw else 0.0
        self._pitch_trim = self._joint_offset(_WRIST, self._pitch_trim + pitch_delta)
        self._body_gain += blend * (desired_body_gain - self._body_gain)
        shoulder = self._joint_offset(_SHOULDER, 12.0 * self._body_gain * math.sin(self._phase))
        elbow = self._joint_offset(_ELBOW, 16.0 * self._body_gain * math.sin(self._phase + 2.55))
        # In the SO-101 model these three pitch axes are parallel. Compensate its
        # nominal pitch using the modeled normalized-to-angle ratios, then use
        # image feedback to trim the actual camera frame.
        wrist = -1.05 * shoulder - 1.02 * elbow + self._pitch_trim
        offsets = {_YAW: self._yaw_trim, _SHOULDER: shoulder, _ELBOW: elbow, _WRIST: wrist}
        goals = {joint: self._origin[joint] + self._joint_offset(joint, offset)
                 for joint, offset in offsets.items() if joint in self._bounds and joint not in self._expression_axes}
        # The image axes may be coupled. Diagnose the requested joint direction
        # against its final compensated goal, rather than assuming yaw fixes x.
        saturated = []
        if max(abs(x - 0.5), abs(y - 0.5)) > 0.04:
            for joint, correction, label in ((_YAW, yaw_delta, "底座"), (_WRIST, pitch_delta, "腕部")):
                if joint not in goals:
                    continue
                low, high = self._bounds[joint]
                if ((correction < 0.0 and goals[joint] <= low + 1e-6)
                        or (correction > 0.0 and goals[joint] >= high - 1e-6)):
                    saturated.append(label)
        if saturated:
            self._gaze_limit_reason = f"头部尚未居中，{'、'.join(saturated)}已到允许范围，请调整起始姿态后重标定。"
        targets = self._slew(goals, dt, max_step)
        hand_targets = (self.hand_targets(dt, measured_positions=measured,
                        hand_open=hand_open, hand_roll=hand_roll,
                        amplitude=amplitude, max_step=max_step) if self.hand_interaction else {})
        if self._expression_axes:
            hand_has_priority = self.hand_active if hand_priority_active is None else hand_priority_active
            if self.continuous_expression:
                targets.update(self._continuous_expression_targets(measured, dt, amplitude, max_step, expression_command_lead)
                               if expression_active else self._hold_expression(measured))
            else:
                targets.update(self._hold_expression(measured) if hand_has_priority else self._expression_targets(
                    measured, dt, face_target, _clamp(amplitude, 0.0, 1.0), max_step,
                ))
        if paced_yaw:
            # Integrate only the command that survived the slew limiter. A slow
            # output may retain sub-encoder increments, but cannot hide a large
            # unsent integral that continues forward after direction reverses.
            self._yaw_trim = self._joint_offset(_YAW, targets[_YAW] - self._origin[_YAW])
        if self.hand_interaction:
            targets.update(hand_targets)
        else:
            targets.update(self.gripper_targets(dt, hand_open, amplitude, max_step))
        return targets

    @staticmethod
    def _reliable_hand_value(value: float | None, low: float, high: float) -> bool:
        return (not isinstance(value, bool) and isinstance(value, (int, float))
                and math.isfinite(value) and low <= value <= high)

    def hand_targets(
        self, dt: float, *, measured_positions: Mapping[str, float],
        hand_open: float | None = None, hand_roll: float | None = None,
        amplitude: float = 1.0, max_step: float = math.inf,
    ) -> dict[str, float]:
        """Return only optional hand axes; gaze and body are never advanced here."""
        if not self.hand_interaction:
            return {}
        if (not isinstance(dt, (int, float)) or isinstance(dt, bool) or not math.isfinite(dt) or dt < 0
                or not isinstance(amplitude, (int, float)) or isinstance(amplitude, bool)
                or not math.isfinite(amplitude) or isinstance(max_step, bool)
                or not isinstance(max_step, (int, float)) or math.isnan(max_step) or max_step < 0):
            raise ValueError("Hand interaction requires finite nonnegative timing and output limits.")
        dt, amplitude = min(dt, 0.10), _clamp(amplitude, 0.0, 1.0)
        open_valid = _GRIPPER in self._hand_axes and self._reliable_hand_value(hand_open, 0.0, 1.0)
        roll_valid = _ROLL in self._hand_axes and self._reliable_hand_value(hand_roll, -1.0, 1.0)
        self.hand_active = bool(open_valid or roll_valid)
        self.hand_roll_active = bool(roll_valid)
        self.gripper_active = bool(open_valid)
        if not roll_valid:
            self._hand_roll_neutral = self._hand_roll_origin = None
        targets = {}
        for joint in self._hand_axes:
            actual = self._position(measured_positions, joint)
            physical_low, physical_high = self._limits[joint]
            if not physical_low <= actual <= physical_high:
                raise CompanionRangeError(f"{joint} 当前位置超出手势交互的安全范围。")
            valid = roll_valid if joint == _ROLL else open_valid
            if not valid:
                target = actual
            else:
                low, high = self._bounds[joint]
                if joint == _ROLL:
                    if self._hand_roll_neutral is None:
                        self._hand_roll_neutral, self._hand_roll_origin = float(hand_roll), actual
                        self._last_positions[joint] = actual
                    difference = (hand_roll - self._hand_roll_neutral + 1.0) % 2.0 - 1.0
                    difference = math.copysign(max(0.0, abs(difference) - 0.02), difference)
                    goal = self._hand_roll_origin + self._hand_roll_sign * self._hand_roll_gain * difference
                    speed, lead = 12.0, 1.0
                else:
                    margin = 0.05 * (high - low)
                    goal = gripper_position_for_hand(hand_open, (low + margin, high - margin),
                                                     open_is_high=self._gripper_open_is_high)
                    speed, lead = 60.0, 8.0
                # Preserve the original roll envelope on reacquisition. Encoder
                # drift outside it is held, rather than silently pulled back.
                if joint == _ROLL and not low <= actual <= high:
                    target = actual
                else:
                    goal = _clamp(goal, low, high)
                    previous = self._last_positions[joint]
                    step = min(max_step, speed * dt * amplitude)
                    target = _clamp(goal, previous - step, previous + step)
                    target = _clamp(target, max(low, actual - lead), min(high, actual + lead))
            targets[joint] = target
        self._last_positions.update(targets)
        self._gripper_position = targets.get(_GRIPPER, self._gripper_position)
        return targets

    def _hold_expression(self, measured: Mapping[str, float]) -> dict[str, float]:
        """Cancel outstanding body goals without inventing a return on face loss."""
        self.acknowledge_expression_write(accepted=False)
        targets = {joint: measured[joint] for joint in self._expression_axes}
        self._last_positions.update(targets)
        if self.continuous_expression:
            self._trajectory["reconnect"] = True
            self._reset_expression_tracking(measured)
            self._trajectory_feedback = {"state": "paused", "phase": self._expression_phase,
                                         "cycle": self._trajectory["cycle"], "write_pending": False,
                                         "waiting_reason": "expression_inactive", "paced_targets": dict(targets),
                                         "tracking_compensation": self._tracking_compensation_view()}
        return targets

    @property
    def trajectory_feedback(self) -> dict:
        """Planning/encoder evidence only; SDK acceptance is not motor proof."""
        return deepcopy(self._trajectory_feedback)

    def _expression_snapshot(self) -> dict:
        fields = ("_expression_phase", "_continuous_stroke", "_continuous_period", "_trajectory",
                  "_behavior_shape", "_behavior_transition_from", "_behavior_transition_elapsed",
                  "_tracking_compensation")
        return {"fields": {name: deepcopy(getattr(self, name)) for name in fields},
                "positions": {joint: self._last_positions[joint] for joint in self._expression_axes}}

    def _restore_expression(self, snapshot: dict) -> None:
        for name, value in snapshot["fields"].items():
            setattr(self, name, deepcopy(value))
        self._last_positions.update(snapshot["positions"])

    def acknowledge_expression_write(self, *, accepted: bool, sent_targets: Mapping | None = None) -> None:
        """Commit only a dispatched body proposal; leave yaw/hand state intact."""
        if type(accepted) is not bool:
            raise ValueError("Expression write acceptance must be a boolean.")
        pending, self._pending_expression_write = self._pending_expression_write, None
        if pending is None:
            return
        matches = bool(accepted and isinstance(sent_targets, Mapping) and all(
            joint in sent_targets and not isinstance(sent_targets[joint], bool)
            and isinstance(sent_targets[joint], (int, float)) and math.isfinite(sent_targets[joint])
            and abs(sent_targets[joint] - target) <= 1e-6
            for joint, target in pending["targets"].items()))
        self._trajectory_feedback = deepcopy(pending["feedback"])
        self._trajectory_feedback["write_pending"] = False
        self._trajectory_feedback["write_accepted"] = matches
        if matches:
            self._restore_expression(pending["after"])
        else:
            # A rejected/filtered/adjusted proposal cannot consume a trajectory
            # segment. Reconnect from fresh encoders on the next actual attempt.
            self._trajectory["reconnect"] = True
            self._trajectory_feedback.update(state="waiting_feedback", phase=self._expression_phase,
                                             waiting_reason="body_not_written" if accepted else "write_rejected")
        self._trajectory_feedback["paced_phase"] = self._expression_phase
        self._trajectory_feedback["committed_targets"] = {
            joint: self._last_positions[joint] for joint in self._expression_axes}
        self._trajectory_feedback["tracking_compensation"].update(
            bias=self._tracking_compensation["bias"],
            response_verified=self._tracking_compensation["verified"],
            proven_residual_cap=self._tracking_compensation["learned_cap"])

    def set_expression_style(self, category: str) -> None:
        """Change a continuous cycle's character without restarting its phase."""
        if not isinstance(category, str) or category not in _EXPRESSION_STYLES:
            raise ValueError("Unknown companion expression style.")
        self._expression_style = category

    def set_behavior(self, behavior: str, intensity: float = 1.0) -> None:
        """Select an executable body skill without rebasing the session or phase."""
        if not isinstance(behavior, str) or behavior not in _BEHAVIOR_PROFILES:
            raise ValueError("Unknown companion behavior.")
        if (isinstance(intensity, bool) or not isinstance(intensity, (int, float))
                or not math.isfinite(intensity) or not 0.0 <= intensity <= 1.0):
            raise ValueError("Behavior intensity must be finite and between zero and one.")
        if behavior != self._behavior:
            # 只切换轮廓，不跳回零相位；跨技能的目标还会在 0.8 秒内平滑过渡。
            self._behavior_transition_from = self._behavior_shape
            self._behavior_transition_elapsed = 0.0
            self._behavior = behavior
            if self.continuous_expression:
                self._trajectory["reconnect"] = True
        self._behavior_intensity = float(intensity)

    @property
    def active_behavior(self) -> str:
        return self._behavior

    def _behavior_profile_value(self, phase: float, dt: float) -> float:
        profile = _BEHAVIOR_PROFILES[self._behavior][2]
        if profile is None:
            value = (1.0 - math.cos(phase)) * 0.5
        else:
            unit = phase / math.tau
            value = 0.0
            for (start, low), (end, high) in zip(profile, profile[1:]):
                if unit <= end:
                    progress = _clamp((unit - start) / (end - start), 0.0, 1.0)
                    eased = (1.0 - math.cos(math.pi * progress)) * 0.5
                    value = low + (high - low) * eased
                    break
        if self._behavior_transition_from is not None:
            self._behavior_transition_elapsed += dt
            progress = min(1.0, self._behavior_transition_elapsed / 0.8)
            eased = progress * progress * (3.0 - 2.0 * progress)
            value = self._behavior_transition_from + (value - self._behavior_transition_from) * eased
            if progress >= 1.0:
                self._behavior_transition_from = None
        self._behavior_shape = _clamp(value, 0.0, 1.0)
        return self._behavior_shape

    def _continuous_expression_targets(
        self, measured: Mapping[str, float], dt: float, amplitude: float, max_step: float,
        command_lead: float,
    ) -> dict[str, float]:
        """Move a compensated pair through one side of the fixed entry pose.

        One shared interpolation factor applies speed, step and encoder-lead
        limits. Independent clipping could otherwise deform the pitch-neutral
        shoulder/elbow pair. The caller keeps scene and actual-pose guards.
        """
        # An unacknowledged earlier proposal is never an implicit successful
        # write. All state below is body-only and can be committed atomically.
        if self._pending_expression_write is not None:
            self.acknowledge_expression_write(accepted=False)
        before = self._expression_snapshot()
        targets = self._plan_feedback_expression(measured, dt, amplitude, max_step, command_lead)
        if self._require_expression_write_ack:
            after = self._expression_snapshot()
            feedback = deepcopy(self._trajectory_feedback)
            self._restore_expression(before)
            self._pending_expression_write = {"after": after, "targets": dict(targets), "feedback": feedback}
            self._trajectory_feedback.update(write_pending=True, phase=self._expression_phase,
                                             paced_phase=self._expression_phase,
                                             candidate_phase=after["fields"]["_expression_phase"],
                                             committed_targets=dict(before["positions"]))
            tracking = self._trajectory_feedback["tracking_compensation"]
            tracking.update(candidate_bias=after["fields"]["_tracking_compensation"]["bias"],
                            bias=self._tracking_compensation["bias"],
                            response_verified=self._tracking_compensation["verified"],
                            proven_residual_cap=self._tracking_compensation["learned_cap"])
        return targets

    def _expression_knots(self) -> tuple[float, ...]:
        profile = _BEHAVIOR_PROFILES[self._behavior][2]
        return tuple(math.tau * point[0] for point in profile) if profile else (0.0, math.pi, math.tau)

    def _reset_expression_tracking(self, measured: Mapping[str, float]) -> None:
        # Proof and learned load are local to the current uninterrupted pose.
        # A resumed/preempted action must never reuse stale bias as an impulse.
        self._tracking_compensation = {
            "bias": {joint: 0.0 for joint in self._expression_axes},
            "learned_cap": {joint: 0.0 for joint in self._expression_axes}, "verified": False,
            "previous_measured": {joint: measured[joint] for joint in self._expression_axes},
            "response": {joint: {"direction": 0.0, "distance": 0.0, "age": 1e6, "seen": False,
                                 "goal_anchor": measured[joint], "commanded": False}
                         for joint in self._expression_axes},
            "limit_reason": "response_not_verified",
        }

    def _tracking_compensation_view(self, nominal_error=None) -> dict:
        state = self._tracking_compensation
        return {"enabled": self.feedback_tracking_compensation,
                "response_verified": state["verified"], "bias": dict(state["bias"]),
                "proven_residual_cap": dict(state["learned_cap"]), "nominal_error": nominal_error,
                "limit_reason": state["limit_reason"]}

    def _tracking_bias_candidate(self, measured, nominal_goals, dt):
        """Learn only from actual response; no stationary-error force ramp.

        Nominal poses keep the coordinated path. Each axis learns its own
        signed load only after both axes actually respond to accepted goal
        changes. Gravity can make Present move opposite Goal-Present while
        still following a decreasing accepted Goal, so proof uses command
        change direction instead of the absolute loaded tracking error.
        Frozen encoders never authorize more compensation; all final speed,
        lead, pitch and original pose limits remain independent guards.
        """
        state = self._tracking_compensation
        for joint in self._expression_axes:
            item = state["response"][joint]
            previous = state["previous_measured"][joint]
            item["age"] += dt
            # Only earlier ACKed goals enter _last_positions. A speculative
            # proposal/rejected write cannot manufacture this command proof.
            change = self._last_positions[joint] - item["goal_anchor"]
            if abs(change) >= _EXPRESSION_PROGRESS_EPSILON:
                direction = math.copysign(1.0, change)
                if direction != item["direction"]:
                    item.update(direction=direction, distance=0.0, age=1e6)
                item.update(goal_anchor=self._last_positions[joint], commanded=True)
            direction = item["direction"]
            progress = direction * (measured[joint] - previous)
            item["distance"] = max(0.0, item["distance"] + progress) if direction else 0.0
            if item["commanded"] and item["distance"] >= _EXPRESSION_PROGRESS_EPSILON:
                item.update(distance=0.0, age=0.0, seen=True, commanded=False)
            state["previous_measured"][joint] = measured[joint]
        state["verified"] = all(item["seen"] for item in state["response"].values())
        candidates, errors, reasons = {}, {}, {}
        for joint in self._expression_axes:
            recent = state["response"][joint]["age"] <= _TRACKING_RESPONSE_WINDOW
            if recent and state["verified"]:
                residual = abs(self._last_positions[joint] - measured[joint])
                state["learned_cap"][joint] = max(state["learned_cap"][joint],
                    min(_EXPRESSION_SETTLE_TOLERANCE, residual))
            error = errors[joint] = nominal_goals[joint] - measured[joint]
            old_bias = state["bias"][joint]
            candidate = old_bias + _clamp(_TRACKING_BIAS_GAIN * error, -_TRACKING_BIAS_RATE,
                                          _TRACKING_BIAS_RATE) * dt
            reason = None
            if not state["verified"]:
                candidate, reason = 0.0, "response_not_verified"
            elif not recent:
                if abs(candidate) > abs(old_bias):
                    candidate, reason = old_bias, "awaiting_encoder_response"
                elif candidate * old_bias <= 0.0:
                    candidate, reason = 0.0, "unwound_without_response"
            cap = state["learned_cap"][joint]
            clipped = _clamp(candidate, -cap, cap)
            if clipped != candidate:
                reason = "proven_residual_limit"
            low, high = self._bounds[joint]
            bounded = _clamp(clipped, low - nominal_goals[joint], high - nominal_goals[joint])
            if bounded != clipped:
                reason = "original_pose_bounds"
            candidates[joint], reasons[joint] = bounded, reason
        state["limit_reason"] = reasons
        return candidates, errors

    def _reconnect_expression(self, measured: Mapping[str, float]) -> None:
        """Find the nearest curve phase at the measured pose, within old bounds."""
        ratio = 1.05 / 1.02
        projection = self._continuous_direction * (
            measured[_SHOULDER] - self._origin[_SHOULDER]
            - ratio * (measured[_ELBOW] - self._origin[_ELBOW])) / (1.0 + ratio * ratio)
        value = _clamp(projection / max(self._continuous_stroke, 1e-12), 0.0, 1.0)
        profile = _BEHAVIOR_PROFILES[self._behavior][2]
        candidates = []
        if profile is None:
            outward = math.acos(_clamp(1.0 - 2.0 * value, -1.0, 1.0))
            candidates = [outward, math.tau - outward]
        else:
            for (start, low), (end, high) in zip(profile, profile[1:]):
                if abs(high - low) < 1e-12:
                    if abs(value - low) < 1e-9:
                        candidates.append(_clamp(self._expression_phase, start * math.tau, end * math.tau))
                elif min(low, high) <= value <= max(low, high):
                    progress = math.acos(_clamp(1.0 - 2.0 * (value - low) / (high - low), -1.0, 1.0)) / math.pi
                    candidates.append(math.tau * (start + progress * (end - start)))
        if candidates:
            self._expression_phase = min(candidates, key=lambda phase: abs(
                (phase - self._expression_phase + math.pi) % math.tau - math.pi)) % math.tau
        self._last_positions.update({joint: measured[joint] for joint in self._expression_axes})
        self._reset_expression_tracking(measured)
        self._trajectory.update(segment=None, anchor={joint: measured[joint] for joint in self._expression_axes},
                                start_targets={joint: measured[joint] for joint in self._expression_axes},
                                stable_anchor={joint: measured[joint] for joint in self._expression_axes},
                                stable_s=0.0, reconnect=False)

    def _plan_feedback_expression(self, measured, dt, amplitude, max_step, command_lead):
        amplitude = _clamp(amplitude, 0.0, 1.0)
        blend = _clamp((amplitude - 0.6) / 0.4, 0.0, 1.0)
        size, pace = _EXPRESSION_STYLES[self._expression_style]
        behavior_size, behavior_pace, _ = _BEHAVIOR_PROFILES[self._behavior]
        # SLOW 仍保留可见的 4 单位行程，SAFE 为 8；固定行程不会因未跟随而扩大。
        # 原来的 SLOW=2 小于带载静差约 2.05，目标在动但编码器可能始终不动。
        desired_stroke = min(self._continuous_room, (4.0 + 4.0 * blend) * min(1.0, amplitude / 0.6)
                             * size * behavior_size * self._behavior_intensity)
        desired_period = (14.0 - 4.0 * blend) * pace * behavior_pace
        if self._continuous_stroke is None:
            self._continuous_stroke, self._continuous_period = desired_stroke, desired_period
        else:
            smoothing = -math.expm1(-dt / 1.0)
            self._continuous_stroke += smoothing * (desired_stroke - self._continuous_stroke)
            self._continuous_period += smoothing * (desired_period - self._continuous_period)
        if self._trajectory["reconnect"]:
            self._reconnect_expression(measured)
        knots = self._expression_knots()
        if self._trajectory["segment"] is None:
            self._trajectory["segment"] = next((index for index in range(len(knots) - 1)
                                               if self._expression_phase < knots[index + 1] - 1e-10), 0)
        segment = self._trajectory["segment"]
        boundary = knots[segment + 1]
        previous_phase = self._expression_phase
        candidate_phase = min(boundary, previous_phase + math.tau * dt / self._continuous_period)
        curve_state = (self._behavior_shape, self._behavior_transition_from, self._behavior_transition_elapsed)
        offset = self._continuous_direction * self._continuous_stroke * self._behavior_profile_value(candidate_phase, dt)
        nominal_goals = {_SHOULDER: self._origin[_SHOULDER] + offset,
                         _ELBOW: self._origin[_ELBOW] - 1.05 / 1.02 * offset}
        previous_bias = dict(self._tracking_compensation["bias"])
        candidate_bias, nominal_error = ((self._tracking_bias_candidate(measured, nominal_goals, dt))
                                         if self.feedback_tracking_compensation else (previous_bias, None))
        goals = {joint: nominal_goals[joint] + candidate_bias[joint] for joint in self._expression_axes}
        step = min(max_step, _CONTINUOUS_EXPRESSION_SPEED * dt * amplitude)
        lead = min(_CONTINUOUS_EXPRESSION_LEAD, command_lead)
        # Zero output authority/stroke is a pause, not a completed empty cycle.
        # For nonzero sub-tick goals we still accumulate proposals normally.
        no_output = "output_limit" if step <= 0 else (
            "no_body_stroke" if self._continuous_stroke <= 1e-12 else None)
        scale = 0.0 if no_output else 1.0
        for joint in self._expression_axes:
            actual, previous = measured[joint], self._last_positions[joint]
            low, high = self._bounds[joint]
            if (not low <= actual <= high or not low <= previous <= high
                    or abs(previous - actual) > lead + 1e-9):
                targets = self._hold_expression(measured)
                self._trajectory_feedback.update(state="waiting_feedback", waiting_reason=(
                    "body_pose_outside_envelope" if not low <= actual <= high or not low <= previous <= high
                    else "feedback_lead_exceeded"))
                return targets
            delta = goals[joint] - previous
            if delta:
                scale = min(scale, step / abs(delta))
                lead_room = actual + lead - previous if delta > 0 else previous - actual + lead
                scale = min(scale, max(0.0, lead_room) / abs(delta))
        targets = {joint: self._last_positions[joint] + scale * (goals[joint] - self._last_positions[joint])
                   for joint in self._expression_axes}
        # Back-calculate only the bias fraction actually sent. Saturated or
        # rejected output cannot wind up a future hidden compensation target.
        self._tracking_compensation["bias"] = {
            joint: previous_bias[joint] + scale * (candidate_bias[joint] - previous_bias[joint])
            for joint in self._expression_axes}
        if self.feedback_tracking_compensation and scale < 1.0 - 1e-9:
            self._tracking_compensation["limit_reason"] = "speed_or_feedback_lead"
        paced_phase = previous_phase + scale * (candidate_phase - previous_phase)
        if any(abs(measured[joint] - self._trajectory["stable_anchor"][joint]) >= _EXPRESSION_PROGRESS_EPSILON
               for joint in self._expression_axes):
            self._trajectory["stable_anchor"] = {joint: measured[joint] for joint in self._expression_axes}
            self._trajectory["stable_s"] = 0.0
        else:
            self._trajectory["stable_s"] += dt
        waiting_reason = no_output or ("lead_limit" if scale <= 1e-12 else None)
        progress = {}
        at_boundary = candidate_phase >= boundary - 1e-10 and scale >= 1.0 - 1e-9
        if at_boundary:
            arrived = True
            for joint in self._expression_axes:
                distance = nominal_goals[joint] - self._trajectory["start_targets"][joint]
                direction = math.copysign(1.0, distance) if abs(distance) > 1e-9 else 0.0
                actual = direction * (measured[joint] - self._trajectory["anchor"][joint])
                progress[joint] = actual
                required = min(_EXPRESSION_PROGRESS_EPSILON, abs(distance) * 0.5)
                error = abs(nominal_goals[joint] - measured[joint])
                settled = (error <= _EXPRESSION_ERROR_TOLERANCE
                           or (not self.feedback_tracking_compensation and error <= _EXPRESSION_SETTLE_TOLERANCE
                               and self._trajectory["stable_s"] >= _EXPRESSION_SETTLE_TIME))
                if actual + 1e-9 < required or not settled:
                    arrived = False
            if arrived:
                # Snap the accepted seam exactly. A value a few ulps below
                # tau with segment=0 would otherwise aim backwards at pi.
                paced_phase = boundary
                self._trajectory.update(segment=(segment + 1) % (len(knots) - 1),
                                        anchor={joint: measured[joint] for joint in self._expression_axes},
                                        start_targets=dict(nominal_goals))
                if boundary >= math.tau - 1e-10:
                    self._trajectory["cycle"] += 1
            else:
                paced_phase = previous_phase
                waiting_reason = "endpoint_feedback"
        self._expression_phase = paced_phase % math.tau
        self._behavior_shape, self._behavior_transition_from, self._behavior_transition_elapsed = curve_state
        self._behavior_profile_value(self._expression_phase, dt * scale if waiting_reason is None else 0.0)
        self._last_positions.update(targets)
        self._trajectory_feedback = {
            "state": "waiting_feedback" if waiting_reason else "advancing",
            "cycle": self._trajectory["cycle"], "segment": segment, "segment_count": len(knots) - 1,
            "phase": self._expression_phase, "paced_phase": self._expression_phase,
            "requested_phase": candidate_phase, "requested_targets": dict(goals), "paced_targets": dict(targets),
            "nominal_targets": dict(nominal_goals),
            "committed_targets": dict(targets),
            "measured_positions": {joint: measured[joint] for joint in self._expression_axes},
            "command_lead": lead,
            "waiting_reason": waiting_reason, "progress_fraction": scale, "measured_progress": progress,
            "write_pending": False, "write_accepted": None,
            "tracking_compensation": self._tracking_compensation_view(nominal_error),
        }
        return targets

    def _expression_targets(
        self, measured: Mapping[str, float], dt: float, center: tuple[float, float],
        amplitude: float, max_step: float,
    ) -> dict[str, float]:
        # Horizontal gaze cannot correct the person's vertical image position.
        # Give its yaw correction priority near a horizontal edge without
        # requiring a vertically centered face to keep the body expressive.
        # This version does not use ID4 to compensate camera pitch: the small
        # shoulder/elbow offsets oppose one another using the nominal ratios.
        edge = abs(center[0] - 0.5)
        if edge >= 0.18:
            return self._hold_expression(measured)
        gain = amplitude * _clamp((0.18 - edge) / 0.10, 0.0, 1.0)
        self._expression_phase = (self._expression_phase + math.tau * dt / 8.0) % math.tau
        shoulder = 1.2 * gain * math.sin(self._expression_phase)
        offsets = {_SHOULDER: shoulder, _ELBOW: -1.05 / 1.02 * shoulder}
        targets = {}
        for joint in self._expression_axes:
            actual = measured[joint]
            low, high = self._bounds[joint]
            previous = self._last_positions[joint]
            goal = _clamp(self._origin[joint] + offsets[joint], low, high)
            # Keep the original session envelope. A manually moved body outside
            # it is held for the engine to recheck; never move back blindly.
            if not low <= actual <= high:
                target = actual
            else:
                step = min(max_step, _EXPRESSION_SPEED * dt)
                target = _clamp(goal, previous - step, previous + step)
                target = _clamp(target, max(low, actual - _EXPRESSION_LEAD),
                                min(high, actual + _EXPRESSION_LEAD))
            targets[joint] = target
        self._last_positions.update(targets)
        return targets

    def validate_gripper_position(self, position: float | None) -> float:
        if position is None or not math.isfinite(position):
            raise ValueError("夹爪缺少有效的实测位置。")
        if self._gripper_limits is None:
            raise ValueError("夹爪缺少有效的安全限位。")
        low, high = self._gripper_limits
        if not low <= position <= high:
            raise ValueError(f"夹爪当前位置 {position:.1f} 超出陪伴限位 [{low:.1f}, {high:.1f}]。")
        return position

    def gripper_targets(
        self, dt: float, hand_open: float | None, amplitude: float, max_step: float,
    ) -> dict[str, float]:
        if self.face_only:
            self.gripper_active = False
            return {}
        self.gripper_active = hand_open is not None and 0.0 <= hand_open <= 1.0
        if not self.gripper_active:
            return {}
        previous = self.validate_gripper_position(self._gripper_position)
        low, high = self._gripper_limits
        # Keep a small margin from the calibrated endpoints during continuous use.
        margin = 0.05 * (high - low)
        goal = gripper_position_for_hand(
            hand_open, (low + margin, high - margin), open_is_high=self._gripper_open_is_high,
        )
        limit = min(max_step, _GRIPPER_SPEED * dt * amplitude)
        self._gripper_position = _clamp(goal, previous - limit, previous + limit)
        return {_GRIPPER: self._gripper_position}

    def _search_yaw(self, dt: float, max_step: float) -> dict[str, float]:
        if not self.tracks_yaw:
            return {}
        low, high = self._bounds[_YAW]
        position = self._last_positions[_YAW]
        if self._search_toward_high is None:
            self._search_toward_high = position <= (low + high) / 2.0
        edge = high if self._search_toward_high else low
        if position == edge:
            self._search_toward_high = not self._search_toward_high
            edge = high if self._search_toward_high else low
        step = min(max_step, _SEARCH_SPEED * dt)
        position += _clamp(edge - position, -step, step)
        self._last_positions[_YAW] = position
        self._yaw_trim = self._joint_offset(_YAW, position - self._origin[_YAW])
        return {_YAW: position}

    def _search_pitch(self, dt: float, max_step: float) -> dict[str, float]:
        """An explicitly allowed slow wrist scan can find a head below the frame."""
        if not self.tracks_pitch:
            return {}
        low, high = self._bounds[_WRIST]
        position = self._last_positions[_WRIST]
        if self._search_pitch_toward_high is None:
            self._search_pitch_toward_high = position <= (low + high) / 2.0
        edge = high if self._search_pitch_toward_high else low
        if position == edge:
            self._search_pitch_toward_high = not self._search_pitch_toward_high
            edge = high if self._search_pitch_toward_high else low
        step = min(max_step, min(_SEARCH_SPEED, 6.0) * dt)
        position += _clamp(edge - position, -step, step)
        self._last_positions[_WRIST] = position
        self._pitch_trim = self._joint_offset(_WRIST, position - self._origin[_WRIST])
        return {_WRIST: position}

    def _slew(self, goals: Mapping[str, float], dt: float, max_step: float) -> dict[str, float]:
        for joint, goal in goals.items():
            previous = self._last_positions[joint]
            step_limit = min(max_step, _SPEED[joint] * dt)
            self._last_positions[joint] = _clamp(goal, previous - step_limit, previous + step_limit)
        return dict(self._last_positions)
