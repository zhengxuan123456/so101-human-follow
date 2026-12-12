"""Small, local image-space gaze control. No camera, robot, or filesystem IO.

The Jacobian maps normalized joint *position units* to normalized image x/y.
It is measured for a particular wrist-camera mounting and arm configuration;
neither a robot model nor a guessed motor sign is a substitute for that data.
The caller retains joint limits, proximity/lease checks, and the sole motor writer.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Any

import numpy as np


YAW = "shoulder_pan.pos"
PITCH = "wrist_flex.pos"
GAZE_CALIBRATION_FEEDBACK_LIMIT = 1.25
GAZE_CALIBRATION_COMMAND_LEAD = 1.0
GAZE_HORIZONTAL_COMMAND_LEAD = 1.2
_POSE_LIMITS = {"shoulder_lift.pos": 25.0, "elbow_flex.pos": 30.0, "wrist_roll.pos": 8.0}
_REQUIRED = (YAW, PITCH, *_POSE_LIMITS)
_FRAME_MAX_AGE = 0.25


def horizontal_command_lead(position_resolution: float | None = None) -> float:
    """Leave one raw encoder tick inside the unchanged hard feedback window.

    A caller must obtain the resolution from validated encoder calibration or
    fresh hardware proof.
    Missing or malformed resolution keeps the legacy command allowance.
    """
    if (isinstance(position_resolution, bool) or not isinstance(position_resolution, Real)
            or not math.isfinite(position_resolution) or position_resolution <= 0):
        return GAZE_CALIBRATION_COMMAND_LEAD
    return max(0.0, min(GAZE_HORIZONTAL_COMMAND_LEAD,
                        GAZE_CALIBRATION_FEEDBACK_LIMIT - float(position_resolution)))


def _center(value: Sequence[float] | None) -> np.ndarray:
    point = np.asarray(value, dtype=float)
    if point.shape != (2,) or not np.all(np.isfinite(point)) or np.any(point < 0) or np.any(point > 1):
        raise ValueError("A visible, finite head center inside the image is required.")
    return point


def _positions(value: Mapping[str, float]) -> dict[str, float]:
    result = {joint: float(value[joint]) for joint in _REQUIRED}
    if not all(math.isfinite(position) for position in result.values()):
        raise ValueError("Joint feedback must be finite.")
    return result


def _frame_valid(frame_at: float, now: float) -> bool:
    return (math.isfinite(frame_at) and math.isfinite(now)
            and -0.02 <= now - frame_at <= _FRAME_MAX_AGE)


def _metadata(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("Gaze metadata must be an object.")
    try:
        return json.loads(json.dumps(dict(value), allow_nan=False))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Gaze metadata must contain finite JSON values.") from exc


def _mode(value: str) -> str:
    if not isinstance(value, str) or value not in {"full", "two_axis", "horizontal"}:
        raise ValueError("Gaze mode must be full or horizontal.")
    return "full" if value == "two_axis" else value


@dataclass(frozen=True)
class GazeCalibration:
    jacobian: Any
    reference_positions: Mapping[str, float]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    mode: str = "full"

    def __post_init__(self) -> None:
        matrix = np.array(self.jacobian, dtype=float, copy=True)
        mode = _mode(self.mode)
        if matrix.shape != (2, 1 if mode == "horizontal" else 2) or not np.all(np.isfinite(matrix)):
            raise ValueError("Gaze Jacobian must be finite and match its calibrated axes.")
        singular = np.linalg.svd(matrix, compute_uv=False)
        # A 2-unit probe must produce a measurable response, without implausible
        # image jumps. Near-collinear axes cannot control both image dimensions.
        if (singular[-1] < 0.001 or singular[0] > 0.25 or singular[0] / singular[-1] > 30.0
                or (mode == "horizontal" and abs(matrix[0, 0]) < 0.001)):
            raise ValueError("Gaze calibration response is too small, too large, or poorly observable.")
        try:
            reference = _positions(self.reference_positions)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Gaze calibration requires finite reference joint positions.") from exc
        matrix.setflags(write=False)
        object.__setattr__(self, "jacobian", matrix)
        object.__setattr__(self, "reference_positions", reference)
        object.__setattr__(self, "metadata", _metadata(self.metadata))
        object.__setattr__(self, "mode", mode)

    def to_dict(self) -> dict[str, Any]:
        result = {"version": 1 if self.mode == "full" else 2, "jacobian": self.jacobian.tolist(),
                  "reference_positions": dict(self.reference_positions), "metadata": _metadata(self.metadata)}
        if self.mode == "horizontal":
            result["mode"] = self.mode
        return result

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> GazeCalibration:
        if (not isinstance(value, Mapping) or type(value.get("version")) is not int
                or value.get("version") not in (1, 2)):
            raise ValueError("Unsupported gaze calibration version.")
        try:
            if value["version"] == 1:
                if value.get("mode", "full") not in {"full", "two_axis"}:
                    raise ValueError("A legacy calibration must contain both gaze axes.")
                mode = "full"
            else:
                if value.get("mode") != "horizontal":
                    raise ValueError("A single-axis calibration must declare horizontal mode.")
                mode = "horizontal"
            return cls(value["jacobian"], value["reference_positions"], value.get("metadata", {}), mode)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid gaze calibration: {exc}") from exc


@dataclass(frozen=True)
class GazeResult:
    delta: tuple[float, float] = (0.0, 0.0)
    state: str = "waiting_frame"
    reason: str = "Waiting for a fresh head frame."
    error: tuple[float, float] | None = None
    fault_code: str | None = None


class ImageGazeController:
    """Damped calibrated image feedback for two axes or horizontal yaw alone."""

    def __init__(self, calibration: GazeCalibration, *, gain: float = 1.8) -> None:
        if not isinstance(calibration, GazeCalibration) or not math.isfinite(gain) or not 0 < gain <= 5:
            raise ValueError("A validated calibration and positive finite gaze gain are required.")
        self.calibration = calibration
        self.gain = gain
        matrix = calibration.jacobian
        self._inverse = (None if calibration.mode == "horizontal" else
                         matrix.T @ np.linalg.inv(matrix @ matrix.T + 0.002 ** 2 * np.eye(2)))
        self._fault: tuple[str, str] | None = None
        self._fault_code: str | None = None
        self.state = "waiting_frame"
        self.reason = "Waiting for a fresh head frame."
        self.reset_feedback()

    def reset_feedback(self, *, clear_fault: bool = False) -> None:
        """Forget temporal feedback; only an explicit clear releases a fault."""
        self._last_frame: float | None = None
        self._last_error: float | None = None
        self._last_positions: np.ndarray | None = None
        self._last_delta = np.zeros(2)
        self._target_id: Any = None
        self._has_target = False
        self._growing = 0
        self._growth = 0.0
        self._error: tuple[float, float] | None = None
        self._target_observation: dict[str, Any] | None = None
        self._direction_retry_used = False
        self._reset_progress()
        if clear_fault:
            self._fault = None
            self._fault_code = None
        self.state, self.reason = self._fault or ("waiting_frame", "Waiting for a fresh head frame.")

    def _result(
        self, state: str, reason: str, delta: Sequence[float] = (0.0, 0.0), *, remember: bool = True,
    ) -> GazeResult:
        self.state, self.reason = state, reason
        if remember:
            self._last_delta = np.asarray(delta, dtype=float)
        return GazeResult((float(delta[0]), float(delta[1])), state, reason, self._error, self._fault_code)

    def _reset_progress(self) -> None:
        self._progress_at: float | None = None
        self._progress_error: float | None = None
        self._progress_low: np.ndarray | None = None
        self._progress_high: np.ndarray | None = None
        self._progress_command = 0.0

    def _check_progress(
        self, frame_at: float, previous_frame: float, error: np.ndarray, measured: np.ndarray,
    ) -> tuple[str, str] | None:
        """Watch issued corrections against encoders and image improvement.

        Small residual error near the deadband needs time to settle. Duplicate
        frames never reach this method, and long gaps cannot count as observed
        time with a stalled motor. Progress above detector noise renews the window.
        """
        if (float(np.max(np.abs(error))) <= 0.065 or np.linalg.norm(self._last_delta) <= 1e-5
                or frame_at - previous_frame > _FRAME_MAX_AGE):
            self._reset_progress()
            return None
        magnitude = float(np.linalg.norm(error))
        improvement = max(0.005, 0.025 * (self._progress_error or magnitude))
        if self._progress_at is None or magnitude <= self._progress_error - improvement:
            self._progress_at, self._progress_error = frame_at, magnitude
            self._progress_low, self._progress_high = measured.copy(), measured.copy()
            self._progress_command = 0.0
            return None
        self._progress_low = np.minimum(self._progress_low, measured)
        self._progress_high = np.maximum(self._progress_high, measured)
        self._progress_command += float(np.linalg.norm(self._last_delta))
        elapsed = frame_at - self._progress_at
        # Do not diagnose a stalled servo from sub-resolution requested motion.
        if self._progress_command < 0.5:
            return None
        excursion = float(np.linalg.norm(self._progress_high - self._progress_low))
        if elapsed >= 2.0 and excursion < 0.15:
            return "stalled", "Gaze corrections produced almost no encoder motion for two seconds; gaze is held."
        if elapsed >= 3.0:
            return "not_converging", "Joints moved but the head did not approach the image center for three seconds; gaze is held."
        return None

    def _observe_target_motion(
        self, point: np.ndarray, yaw: float, frame_at: float,
    ) -> GazeResult:
        """Use a bounded zero-increment window to avoid blaming a moving user.

        Image and encoder data alone cannot separate arbitrary head motion from
        an incorrect camera model while the motor is moving. Keep the existing
        goal, wait for actual yaw to become stationary, and only then look for
        independent image motion. Ambiguous data never grants more motion.
        """
        observation = self._target_observation
        if frame_at - observation["started_at"] > 1.0:
            observation["expired"] = True
            # No extra motor step is authorized by a timeout. Continue fresh
            # passive observation in another short window instead of locking
            # out a person who later settles into view.
            observation.update(started_at=frame_at, anchor_yaw=yaw, stationary_at=frame_at,
                               low_x=float(point[0]), high_x=float(point[0]), frames=1)
            return self._result("observing_target", "Target motion is unverified; holding and continuing fresh passive observation.")
        # A sub-encoder-step threshold can prevent quantized feedback from
        # ever settling. Retain the same 0.15 excursion scale as stall checks;
        # independent image motion still needs the much larger 0.02 signal.
        if abs(yaw - observation["anchor_yaw"]) > 0.15:
            observation.update(anchor_yaw=yaw, stationary_at=frame_at,
                               low_x=float(point[0]), high_x=float(point[0]), frames=1)
        else:
            observation["low_x"] = min(observation["low_x"], float(point[0]))
            observation["high_x"] = max(observation["high_x"], float(point[0]))
            observation["frames"] += 1
        stationary_for = frame_at - observation["stationary_at"]
        span = observation["high_x"] - observation["low_x"]
        if observation["frames"] >= 3 and stationary_for >= 0.12 and span >= 0.02:
            # The encoders stayed still while the head image moved. Retain the
            # measured calibration and reacquire normal tracking next frame.
            self._target_observation = None
            self._direction_retry_used = False
            self._growing, self._growth = 0, 0.0
            self._reset_progress()
            return self._result("waiting_frame", "Independent head movement confirmed; resume horizontal following on the next frame.")
        if observation["frames"] >= 3 and stationary_for >= 0.25 and span <= 0.008:
            if self._direction_retry_used:
                self._fault_code = observation["fault_code"]
                self._fault = ("fault", "Repeated corrections failed with a stationary target; gaze is held.")
                self._target_observation = None
                return self._result(*self._fault)
            self._direction_retry_used = True
            self._target_observation = None
            self._growing, self._growth = 0, 0.0
            self._reset_progress()
            return self._result("waiting_frame", "Stationary head confirmed; checking the measured direction once more.")
        return self._result("observing_target", "Holding the current goal briefly to distinguish head movement from camera response.")

    def _start_target_observation(self, point: np.ndarray, yaw: float, frame_at: float, code: str) -> GazeResult:
        self._target_observation = {
            "started_at": frame_at, "stationary_at": frame_at, "anchor_yaw": yaw,
            "low_x": float(point[0]), "high_x": float(point[0]), "frames": 1,
            "fault_code": code, "expired": False,
        }
        self._growing, self._growth = 0, 0.0
        self._reset_progress()
        return self._result("observing_target", "Holding the current goal briefly to verify the moving head target.")

    def update(
        self, center: Sequence[float] | None, positions: Mapping[str, float],
        frame_at: float, now: float, target_id: Any = None,
    ) -> GazeResult:
        if self._fault is not None:
            return self._result(*self._fault)
        try:
            measured = _positions(positions)
            frame_at, now = float(frame_at), float(now)
        except (KeyError, TypeError, ValueError, OverflowError):
            self._fault = ("invalid", "Joint feedback or frame time is invalid; gaze is held.")
            self._fault_code = "invalid_feedback"
            return self._result(*self._fault)
        pose_limits = {**_POSE_LIMITS, **({PITCH: 8.0} if self.calibration.mode == "horizontal" else {})}
        for joint, tolerance in pose_limits.items():
            if abs(measured[joint] - self.calibration.reference_positions[joint]) > tolerance:
                self._fault = ("invalid", f"Camera geometry changed at {joint}; recalibrate gaze.")
                self._fault_code = "pose_changed"
                return self._result(*self._fault)
        try:
            point = _center(center)
        except (TypeError, ValueError, OverflowError):
            self._error = None
            self._last_error = self._last_positions = None
            self._growing, self._growth = 0, 0.0
            self._reset_progress()
            self._target_observation = None
            return self._result("target_lost", "Head target is missing; gaze is held.")
        if not _frame_valid(frame_at, now):
            self._error = None
            self._last_error = self._last_positions = None
            self._growing, self._growth = 0, 0.0
            self._reset_progress()
            self._target_observation = None
            return self._result("stale", "Head frame is stale; gaze is held.")
        if self._last_frame is not None and frame_at <= self._last_frame:
            return self._result("waiting_frame", "No new head frame; no new gaze command.", remember=False)
        changed = self._has_target and target_id != self._target_id
        previous_frame = self._last_frame
        self._last_frame = frame_at
        self._target_id, self._has_target = target_id, True
        joint_vector = np.array([measured[YAW]] if self.calibration.mode == "horizontal"
                                else [measured[YAW], measured[PITCH]])
        error = point - 0.5
        self._error = float(error[0]), float(error[1])
        if self.calibration.mode == "horizontal":
            # Vertical offset is visible to callers but is not a controlled
            # objective. In particular it cannot trigger a false yaw stall or
            # turn a vertical-only head movement into a motor command.
            error[1] = 0.0
        magnitude = float(np.linalg.norm(error))
        if changed or previous_frame is None or self._last_positions is None:
            self._last_error, self._last_positions = magnitude, joint_vector
            self._growing, self._growth = 0, 0.0
            self._reset_progress()
            self._target_observation = None
            self._direction_retry_used = False
            return self._result("target_changed" if changed else "waiting_frame", "Confirming head feedback before moving.")
        if self._target_observation is not None:
            # Keep the ordinary frame/identity/geometry validation above active
            # throughout observation, but do not integrate a new motor target.
            self._last_error, self._last_positions = magnitude, joint_vector
            return self._observe_target_motion(point, measured[YAW], frame_at)
        rise = magnitude - self._last_error
        moved = float(np.linalg.norm(joint_vector - self._last_positions))
        if rise > 0.003 and moved >= 0.05 and np.linalg.norm(self._last_delta) > 0.001:
            self._growing += 1
            self._growth += rise
        else:
            self._growing, self._growth = 0, 0.0
        self._last_error, self._last_positions = magnitude, joint_vector
        if self._growing >= 4 and self._growth >= 0.025:
            if self.calibration.mode == "horizontal":
                return self._start_target_observation(point, measured[YAW], frame_at, "diverging")
            self._fault = ("fault", "Head error increased despite measured joint motion; check target and recalibrate direction.")
            self._fault_code = "diverging"
            return self._result(*self._fault)
        failure = self._check_progress(frame_at, previous_frame, error, joint_vector)
        if failure is not None:
            if self.calibration.mode == "horizontal" and failure[0] == "not_converging":
                return self._start_target_observation(point, measured[YAW], frame_at, failure[0])
            self._fault_code, reason = failure
            self._fault = ("fault", reason)
            return self._result(*self._fault)
        # Soft deadband avoids a discontinuous full-speed command at its edge.
        error = np.sign(error) * np.maximum(np.abs(error) - 0.04, 0.0)
        if not np.any(error):
            self._direction_retry_used = False
            return self._result("centered", "Head is centered.")
        if self.calibration.mode == "horizontal":
            sensitivity = self.calibration.jacobian[0, 0]
            velocity = np.array([-self.gain * sensitivity * error[0]
                                 / (sensitivity ** 2 + 0.002 ** 2), 0.0])
        else:
            velocity = -self.gain * (self._inverse @ error)
        velocity /= max(1.0, float(np.max(np.abs(velocity) / np.array([10.0, 8.0]))))
        delta = velocity * min(0.1, frame_at - previous_frame)
        delta /= max(1.0, float(np.max(np.abs(delta))) / 0.5)
        return self._result("tracking", "Centering the head using calibrated image feedback.", delta)


@dataclass(frozen=True)
class GazeCalibrationStep:
    targets: dict[str, float] = field(default_factory=dict)
    state: str = "idle"
    reason: str = "Gaze calibration has not started."
    calibration: GazeCalibration | None = None
    mode: str = "full"

    @property
    def progress(self) -> float:
        if self.mode == "horizontal":
            return {"baseline": 0.0, "probe_yaw": 0.35, "return_yaw": 0.75,
                    "complete": 1.0}.get(self.state, 0.0)
        return {"baseline": 0.0, "probe_yaw": 0.15, "return_yaw": 0.35,
                "baseline_pitch": 0.5, "probe_pitch": 0.6, "return_pitch": 0.85,
                "complete": 1.0}.get(self.state, 0.0)


class GazeCalibrator:
    """Explicit, bounded two-axis probes with no automatic motion on failure.

    The caller must freeze expressive motion and verify head identity/proximity,
    lease, limits, and STOP again before writing returned absolute targets. At
    normalized endpoints the caller must additionally prove raw feedback has not
    been clipped; a numeric -100/+100 alone cannot establish that observability.
    Every failure returns an empty dict: recovery never blindly returns to origin.
    """

    def __init__(
        self, bounds: Mapping[str, tuple[float, float]], *, metadata: Mapping[str, Any] | None = None,
        probe_distance: float = 2.0, max_step: float = 0.2,
        max_command_lead: float | None = None,
        mode: str = "full",
    ) -> None:
        self.mode = _mode(mode)
        self.axes = (YAW,) if self.mode == "horizontal" else (YAW, PITCH)
        if not math.isfinite(probe_distance) or not 0.5 <= probe_distance <= 2.0:
            raise ValueError("Gaze probe distance must be between 0.5 and 2 position units.")
        if not math.isfinite(max_step) or max_step <= 0.0:
            raise ValueError("Gaze calibration step limit must be positive and finite.")
        maximum_lead = (GAZE_HORIZONTAL_COMMAND_LEAD if self.mode == "horizontal"
                        else GAZE_CALIBRATION_COMMAND_LEAD)
        if max_command_lead is None:
            max_command_lead = maximum_lead
        if (isinstance(max_command_lead, bool) or not math.isfinite(max_command_lead)
                or not 0.0 < max_command_lead <= maximum_lead):
            raise ValueError(f"Gaze calibration command lead must be positive and at most {maximum_lead} position units.")
        self.max_step = min(0.2, max_step)
        self.max_command_lead = float(max_command_lead)
        self.bounds = {}
        for joint in self.axes:
            try:
                low, high = map(float, bounds[joint])
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Missing or invalid gaze calibration bounds: {joint}.") from exc
            if not math.isfinite(low) or not math.isfinite(high) or high - low <= 1.0:
                raise ValueError("Gaze calibration requires finite, nonempty safe bounds.")
            self.bounds[joint] = (low, high)
        self.metadata = _metadata({} if metadata is None else metadata)
        self.probe_distance = probe_distance
        self.state, self.reason = "idle", "Gaze calibration has not started."
        self.calibration: GazeCalibration | None = None
        self._samples: list[tuple[np.ndarray, dict[str, float]]] = []
        self.paused = False
        self._resume_after: float | None = None
        self.waiting_feedback = False
        self.feedback_detail: dict[str, Any] = {}
        self.sampling_measured = False
        self.measured_feedback_detail: dict[str, Any] = {}
        self._settle_goal: tuple[str, int | None] | None = None
        self.sampling_summaries: list[dict[str, Any]] = []
        self._probe_measurements: dict[str, dict[str, Any]] = {}

    @property
    def active(self) -> bool:
        return self.state not in {"idle", "complete", "aborted"}

    def _result(self, targets: dict[str, float] | None = None) -> GazeCalibrationStep:
        return GazeCalibrationStep(targets or {}, self.state, self.reason, self.calibration, self.mode)

    def abort(self, reason: str = "Gaze calibration was cancelled.") -> GazeCalibrationStep:
        self.state, self.reason, self.calibration = "aborted", reason, None
        self._samples.clear()
        self.paused = False
        self._resume_after = None
        self.waiting_feedback = False
        self.sampling_measured = False
        return self._result()

    def cancel(self, reason: str = "Gaze calibration was cancelled.") -> GazeCalibrationStep:
        return self.abort(reason)

    def _timeout_reason(self) -> str:
        if self.waiting_feedback:
            detail = self.feedback_detail
            return (
                "Motor feedback did not catch up during gaze calibration: "
                f"{detail['joint']}, command={detail['command']:.3f}, "
                f"measured={detail['measured']:.3f}, lead={detail['lead']:.3f}; "
                "calibration timed out."
            )
        return "Gaze calibration timed out or its clock changed."

    def _wait_for_feedback(self, joint: str, measured: float, lead: float) -> None:
        self.waiting_feedback = True
        self.feedback_detail = {
            "joint": joint, "command": self._command[joint], "measured": measured, "lead": lead,
        }
        self.reason = "Waiting for measured motor feedback before advancing the gaze probe."

    def _verified_motor_feedback(
        self, motor_feedback: Mapping[str, Any] | None, joint: str, measured: float, now: float,
    ) -> dict[str, Any] | None:
        if motor_feedback is None:
            return None
        if not isinstance(motor_feedback, Mapping):
            raise ValueError(f"Invalid hardware feedback proof for {joint}.")
        if joint not in motor_feedback:
            return None
        record = motor_feedback[joint]
        if not isinstance(record, Mapping):
            raise ValueError(f"Invalid hardware feedback proof for {joint}.")
        try:
            numeric = {}
            for key in ("goal_position", "position_resolution", "read_at"):
                if isinstance(record[key], bool):
                    raise ValueError("Boolean motor feedback value.")
                numeric[key] = float(record[key])
                if not math.isfinite(numeric[key]):
                    raise ValueError("Non-finite motor feedback value.")
            raw = {}
            for key in ("goal_raw", "present_raw"):
                if isinstance(record[key], bool) or not isinstance(record[key], Integral):
                    raise ValueError("Non-integer motor feedback register.")
                raw[key] = int(record[key])
            if type(record["torque_enabled"]) is not bool or type(record["moving"]) is not bool:
                raise ValueError("Invalid motor feedback state flags.")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid hardware feedback proof for {joint}.") from exc
        resolution = numeric["position_resolution"]
        if resolution <= 0 or not -0.02 <= now - numeric["read_at"] <= _FRAME_MAX_AGE:
            raise ValueError(f"Hardware feedback proof is stale or invalid for {joint}.")
        if not record["torque_enabled"]:
            raise ValueError(f"Motor torque is disabled during gaze calibration: {joint}.")
        goal = numeric["goal_position"]
        low, high = self.bounds[joint]
        if not low <= goal <= high or abs(goal - self._command[joint]) > resolution + 1e-9:
            raise ValueError(f"Hardware goal does not match the final gaze probe command: {joint}.")
        residual = abs(goal - measured)
        raw_residual = abs(raw["goal_raw"] - raw["present_raw"]) * resolution
        if abs(residual - raw_residual) > resolution + 1e-9:
            raise ValueError(f"Hardware feedback proof does not match the measured position: {joint}.")
        if residual > GAZE_CALIBRATION_FEEDBACK_LIMIT:
            raise ValueError(f"Motor feedback exceeded its gaze calibration window: {joint}.")
        return {
            "joint": joint, **numeric, **raw, "measured": measured,
            "torque_enabled": record["torque_enabled"], "moving": record["moving"],
        }

    def pause(self, now: float) -> GazeCalibrationStep:
        """Discard incomplete samples while retaining the current probe stage.

        The caller holds the real joints; this method never supplies a motor
        target. The original deadline keeps running, and only a fresh frame
        captured after this pause can resume ``update`` with measured feedback.
        """
        if not self.active:
            return self._result()
        try:
            now = float(now)
            if now - self._started_at > 20.0:
                raise ValueError(self._timeout_reason())
            if not math.isfinite(now) or now < self._last_tick:
                raise ValueError("Gaze calibration timed out or its clock changed.")
        except (TypeError, ValueError, OverflowError) as exc:
            return self.abort(str(exc))
        if not self.paused:
            self._resume_after = max(now, self._last_frame)
        self.paused = True
        self._last_tick = now
        self._samples.clear()
        self._arrived_at = None
        self.waiting_feedback = False
        self.feedback_detail = {}
        self.sampling_measured = False
        self.measured_feedback_detail = {}
        self._settle_goal = None
        self.reason = "Waiting for a fresh head frame before resuming gaze calibration."
        return self._result()

    def begin(
        self, positions: Mapping[str, float], center: Sequence[float] | None,
        frame_at: float, now: float, target_id: Any = None,
    ) -> GazeCalibrationStep:
        self.calibration = None
        self._samples.clear()
        self.paused = False
        self._resume_after = None
        self.waiting_feedback = False
        self.feedback_detail = {}
        self.sampling_measured = False
        self.measured_feedback_detail = {}
        self._settle_goal = None
        self.sampling_summaries.clear()
        self._probe_measurements.clear()
        self._baseline_noise_x = 0.0
        try:
            self._origin = _positions(positions)
            _center(center)
            frame_at, now = float(frame_at), float(now)
            if not _frame_valid(frame_at, now):
                raise ValueError("A fresh head frame is required to begin gaze calibration.")
            self._probe = {}
            self._probe_travel = {}
            self._return = {}
            for joint, (low, high) in self.bounds.items():
                value = self._origin[joint]
                if not low <= value <= high:
                    raise ValueError(f"Joint feedback is outside its calibration bounds: {joint}.")
                direction = 1.0 if high - value >= value - low else -1.0
                available = high - value if direction > 0 else value - low
                distance = min(self.probe_distance, available - 0.1)
                if distance < 0.5:
                    raise ValueError(f"Insufficient safe probe travel at {joint}.")
                self._probe[joint] = value + direction * distance
                self._probe_travel[joint] = distance
                if self.mode == "horizontal":
                    # A return goal at the original encoder point may remain
                    # inside static friction after a short outward movement.
                    # Cross the baseline within the same origin +/- 2 envelope
                    # and validate actual reverse travel, never a virtual return.
                    reverse_available = value - low if direction > 0 else high - value
                    reverse_distance = min(self.probe_distance, reverse_available - 0.1)
                    if reverse_distance < 0.5:
                        raise ValueError("Insufficient safe bidirectional probe travel at shoulder_pan.pos.")
                    self._return[joint] = value - direction * reverse_distance
                else:
                    # Preserve the legacy two-axis return and its interior rest.
                    self._return[joint] = max(low + 0.5, min(high - 0.5, value))
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            return self.abort(str(exc))
        self.state, self.reason = "baseline", "Keep the same head still while measuring gaze direction."
        self._started_at = self._last_tick = now
        self._last_frame = frame_at
        self._target_id = target_id
        self._last_point = _center(center)
        self._command = {joint: self._origin[joint] for joint in (YAW, PITCH)}
        self._rest = dict(self._command)
        self._columns: list[np.ndarray] = []
        self._arrived_at: float | None = None
        return self._result()

    def _active_axis(self) -> str | None:
        if self.state in {"probe_yaw", "return_yaw"}:
            return YAW
        if self.state in {"probe_pitch", "return_pitch"}:
            return PITCH
        return None

    def _destination(self) -> dict[str, float]:
        joint = self._active_axis()
        if joint is None:
            return {}
        goal = self._probe[joint] if self.state.startswith("probe_") else self._return[joint]
        return {joint: goal}

    def _sample(self, point: np.ndarray, measured: dict[str, float]) -> bool:
        if self._samples:
            first_point, first_positions = self._samples[0]
            # Compare the whole window, not successive pairs: slow head drift
            # must not pass as three stable samples simply by taking tiny steps.
            if (np.linalg.norm(point - first_point) > 0.015
                    or any(abs(measured[joint] - first_positions[joint]) > 0.15 for joint in (YAW, PITCH))):
                self._samples.clear()
        self._samples.append((point, measured))
        return len(self._samples) >= 3

    def _mean(self) -> tuple[np.ndarray, dict[str, float]]:
        return (np.mean([point for point, _ in self._samples], axis=0),
                {joint: float(np.mean([position[joint] for _, position in self._samples]))
                 for joint in (YAW, PITCH)})

    def update(
        self, positions: Mapping[str, float], center: Sequence[float] | None,
        frame_at: float, now: float, target_id: Any = None, *,
        motor_feedback: Mapping[str, Any] | None = None,
    ) -> GazeCalibrationStep:
        if not self.active:
            return self._result()
        try:
            measured, point = _positions(positions), _center(center)
            frame_at, now = float(frame_at), float(now)
            if not _frame_valid(frame_at, now):
                raise ValueError("Head frame became stale during gaze calibration.")
            if now - self._started_at > 20.0:
                raise ValueError(self._timeout_reason())
            if now < self._last_tick:
                raise ValueError("Gaze calibration timed out or its clock changed.")
            if target_id != self._target_id:
                raise ValueError("Head identity changed during gaze calibration.")
            for joint in _POSE_LIMITS:
                if abs(measured[joint] - self._origin[joint]) > 0.5:
                    raise ValueError(f"Non-probed joint moved during calibration: {joint}.")
            if self.mode == "horizontal" and abs(measured[PITCH] - self._origin[PITCH]) > 0.4:
                raise ValueError(f"Non-probed gaze axis moved: {PITCH}.")
            active_axis = self._active_axis()
            for joint, (low, high) in self.bounds.items():
                if not low <= measured[joint] <= high:
                    raise ValueError(f"Joint feedback left its safe calibration bounds: {joint}.")
                if joint != active_axis and abs(measured[joint] - self._rest[joint]) > 0.4:
                    raise ValueError(f"Non-probed gaze axis moved: {joint}.")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            return self.abort(str(exc))
        if frame_at <= self._last_frame:
            return self._result()
        if self.paused and frame_at <= self._resume_after:
            return self._result()
        if np.linalg.norm(point - self._last_point) > 0.18:
            return self.abort("Head position jumped during gaze calibration.")
        if self.paused:
            # A measured hold can stop short of the previous virtual command.
            # Resume from that actual position rather than jumping to it later.
            self._command = {joint: measured[joint] for joint in (YAW, PITCH)}
            self._samples.clear()
            self._arrived_at = None
            self.paused = False
            self._resume_after = None
            self.waiting_feedback = False
            self.feedback_detail = {}
            self.sampling_measured = False
            self.measured_feedback_detail = {}
            self._settle_goal = None
            self.reason = f"Gaze calibration: {self.state}. Keep the same head still."
        self._last_point, self._last_frame = point, frame_at
        dt = min(0.05, max(0.0, now - self._last_tick))
        self._last_tick = now
        destination = self._destination()
        arrival_positions = destination or self._rest
        arrived = all(
            abs(measured[joint] - value) <= 0.25
            and (joint not in destination or abs(self._command[joint] - value) <= 1e-9)
            for joint, value in arrival_positions.items()
        )
        proof = None
        measured_settle = False
        if destination and all(abs(self._command[joint] - goal) <= 1e-9
                               for joint, goal in destination.items()):
            joint = next(iter(destination))
            try:
                proof = self._verified_motor_feedback(motor_feedback, joint, measured[joint], now)
            except (TypeError, ValueError, OverflowError) as exc:
                return self.abort(str(exc))
            if proof is not None:
                if proof["moving"]:
                    arrived = False
                elif not arrived:
                    # An acknowledged final goal can settle within the servo's
                    # own dead zone. Measure that stable encoder platform rather
                    # than assuming that commanded and measured positions agree.
                    arrived = measured_settle = True
            elif self.mode == "horizontal":
                # This fallback deliberately needs a real hardware goal and
                # stopped-state acknowledgement, including at exact arrival.
                arrived = False
        self.sampling_measured = measured_settle
        # Encoder quantization can cross the exact-arrival threshold while the
        # same acknowledged hardware goal remains stationary. Keep that one
        # sampling window; the position/image stability checks still apply.
        settle_goal = ((next(iter(destination)), None if proof is None else proof["goal_raw"])
                       if destination else None)
        if settle_goal != self._settle_goal:
            self._samples.clear()
            self._arrived_at = None
            self._settle_goal = settle_goal
        if measured_settle:
            self.measured_feedback_detail = dict(proof)
        else:
            self.measured_feedback_detail = {}
        if arrived and self._arrived_at is None:
            self._arrived_at = now
        # Only use images captured after encoder arrival, rather than a queued
        # image of an axis that was still moving when that image was taken.
        settled = arrived and frame_at >= self._arrived_at + 0.05 - 1e-9
        if settled and self._sample(point, measured):
            mean_point, mean_positions = self._mean()
            previous_state = self.state
            summary = {
                "stage": previous_state, "sample_count": len(self._samples),
                "point": mean_point.tolist(), "positions": dict(mean_positions),
                "accepted": True, "result": "passed",
            }
            if previous_state in {"baseline", "baseline_pitch"}:
                self._baseline = mean_point, mean_positions
                self._baseline_noise_x = float(np.ptp([point[0] for point, _ in self._samples]))
                self.sampling_summaries.append(summary)
                self.state = "probe_yaw" if previous_state == "baseline" else "probe_pitch"
            elif previous_state in {"probe_yaw", "probe_pitch"}:
                joint = YAW if previous_state == "probe_yaw" else PITCH
                base_point, base_positions = self._baseline
                displacement = mean_positions[joint] - base_positions[joint]
                planned_travel = (abs(proof["goal_position"] - base_positions[joint])
                                  if proof is not None else self._probe_travel[joint])
                summary.update({
                    "joint": joint, "baseline_point": base_point.tolist(),
                    "baseline_positions": dict(base_positions),
                    "measured_displacement": float(displacement), "planned_travel": float(planned_travel),
                })
                if self.mode == "horizontal":
                    resolution = proof["position_resolution"] if proof is not None else math.inf
                    minimum_travel = max(0.5, 4.0 * resolution)
                    probe_noise_x = float(np.ptp([point[0] for point, _ in self._samples]))
                    minimum_signal = max(0.008, 2.5 * max(self._baseline_noise_x, probe_noise_x))
                    horizontal_signal = float(abs(mean_point[0] - base_point[0]))
                    summary.update(minimum_measured_travel=minimum_travel,
                                   baseline_noise_x=self._baseline_noise_x, probe_noise_x=probe_noise_x,
                                   horizontal_signal=horizontal_signal, minimum_signal=minimum_signal)
                    insufficient = abs(displacement) < minimum_travel
                else:
                    insufficient = planned_travel <= 1e-9 or abs(displacement) < planned_travel * 0.7
                if insufficient:
                    summary.update(accepted=False, result="insufficient_travel")
                    self.sampling_summaries.append(summary)
                    return self.abort("The gaze probe did not produce sufficient measured joint travel.")
                if self.mode == "horizontal" and horizontal_signal < minimum_signal:
                    summary.update(accepted=False, result="insufficient_horizontal_response")
                    self.sampling_summaries.append(summary)
                    return self.abort("Horizontal gaze response is too small compared with image noise.")
                column = (mean_point - base_point) / displacement
                self._columns.append(column)
                summary["column"] = column.tolist()
                self.sampling_summaries.append(summary)
                self._probe_measurements[joint] = {
                    "point": mean_point.tolist(), "positions": dict(mean_positions),
                }
                self.state = "return_yaw" if joint == YAW else "return_pitch"
            else:
                joint = YAW if previous_state == "return_yaw" else PITCH
                base_point, base_positions = self._baseline
                column = self._columns[0 if joint == YAW else 1]
                expected = base_point + column * (mean_positions[joint] - base_positions[joint])
                residual = float(np.linalg.norm(mean_point - expected))
                probe = self._probe_measurements[joint]
                summary.update({
                    "joint": joint, "baseline_point": base_point.tolist(),
                    "baseline_positions": dict(base_positions), "probe_point": list(probe["point"]),
                    "probe_positions": dict(probe["positions"]), "return_point": mean_point.tolist(),
                    "return_positions": dict(mean_positions), "column": column.tolist(),
                    "predicted_point": expected.tolist(), "residual": residual, "threshold": 0.025,
                    "accepted": residual <= 0.025,
                    "result": "passed" if residual <= 0.025 else "return_inconsistent",
                })
                if self.mode == "horizontal":
                    resolution = proof["position_resolution"] if proof is not None else math.inf
                    direction = math.copysign(1.0, self._probe[joint] - base_positions[joint])
                    reverse_travel = direction * (probe["positions"][joint] - mean_positions[joint])
                    baseline_offset = direction * (mean_positions[joint] - base_positions[joint])
                    minimum_reverse = max(0.25, 2.0 * resolution)
                    summary.update(measured_reverse_travel=float(reverse_travel),
                                   minimum_reverse_travel=float(minimum_reverse),
                                   return_baseline_offset=float(baseline_offset))
                    if reverse_travel < minimum_reverse or baseline_offset > minimum_reverse:
                        summary.update(accepted=False, result="insufficient_reverse_travel")
                        self.sampling_summaries.append(summary)
                        return self.abort("Gaze return did not produce sufficient measured reverse travel across its baseline.")
                self.sampling_summaries.append(summary)
                if residual > 0.025:
                    return self.abort(
                        f"Gaze return consistency check failed: residual={residual:.6f} exceeds limit=0.025000."
                    )
                self._rest[joint] = mean_positions[joint]
                if previous_state == "return_yaw" and self.mode != "horizontal":
                    self.state = "baseline_pitch"
                else:
                    try:
                        reference = dict(measured)
                        reference.update(mean_positions)
                        self.calibration = GazeCalibration(
                            np.column_stack(self._columns), reference, self.metadata, self.mode,
                        )
                    except ValueError as exc:
                        return self.abort(str(exc))
                    self.state, self.reason = "complete", "Gaze direction calibration completed."
                    self.sampling_measured = False
                    self._settle_goal = None
                    return self._result()
            self._samples.clear()
            self._arrived_at = None
            self.sampling_measured = False
            self.measured_feedback_detail = {}
            self._settle_goal = None
            self.reason = f"Gaze calibration: {self.state}. Keep the same head still."
            destination = self._destination()
        elif not arrived:
            self._samples.clear()
            self._arrived_at = None
        # Even on a long processing pause never jump a target by more than 0.2.
        step = min(self.max_step, 4.0 * dt)
        targets = {}
        was_waiting = self.waiting_feedback
        self.waiting_feedback = False
        self.feedback_detail = {}
        if was_waiting:
            self.reason = f"Gaze calibration: {self.state}. Keep the same head still."
        for joint, goal in destination.items():
            record = motor_feedback.get(joint) if isinstance(motor_feedback, Mapping) else None
            if isinstance(record, Mapping) and record.get("torque_enabled") is False:
                return self.abort(f"Motor torque is disabled during gaze calibration: {joint}.")
            previous = self._command[joint]
            remaining = goal - previous
            if abs(remaining) <= 1e-9:
                if not arrived:
                    self._wait_for_feedback(joint, measured[joint], abs(goal - measured[joint]))
                continue
            direction = math.copysign(1.0, remaining)
            lead = direction * (previous - measured[joint])
            command_lead = min(self.max_command_lead, GAZE_CALIBRATION_COMMAND_LEAD)
            if self.mode == "horizontal":
                try:
                    command_proof = self._verified_motor_feedback(motor_feedback, joint, measured[joint], now)
                except (KeyError, TypeError, ValueError, OverflowError):
                    # A stale/unrelated startup Goal is not authority to expand
                    # a command. Final-goal and hard feedback guards stay strict.
                    command_proof = None
                if command_proof is not None:
                    command_lead = min(self.max_command_lead,
                                       horizontal_command_lead(command_proof["position_resolution"]))
            # Retain sub-encoder-step commands so quantization/deadband can be
            # crossed, but stop integrating ahead of the actual motor. A return
            # uses its new direction and can unwind lead from the outward probe.
            budget = max(0.0, command_lead - lead)
            advance = min(step, abs(remaining), budget)
            if advance <= 1e-9:
                if budget <= 1e-9:
                    self._wait_for_feedback(joint, measured[joint], lead)
                continue
            self._command[joint] = previous + direction * advance
            low, high = self.bounds[joint]
            if not low <= self._command[joint] <= high:
                return self.abort("Gaze probe target would leave its calibration bounds.")
            targets[joint] = self._command[joint]
        return self._result(targets)
