"""Pure measured-progress supervision; this module never opens a motor bus."""
from __future__ import annotations

import math
from copy import deepcopy
from collections.abc import Mapping
from dataclasses import dataclass

BODY_JOINTS = ("shoulder_lift.pos", "elbow_flex.pos")


@dataclass
class _Progress:
    since: float
    progress_at: float
    anchor: float
    previous: float
    goal: float
    direction: float
    stable_since: float
    stable_goal: float
    acknowledged_goal: float
    acknowledged: bool = False
    demand_since: float | None = None


class BodyMotionMonitor:
    """Latch per-joint nonresponse against previously accepted body commands.

    The caller passes encoder measurements and goals from a successful earlier
    write, never speculative goals which an adapter rejected. A pause clears
    observation windows but cannot clear an already latched fault.
    """

    def __init__(self, *, joints=BODY_JOINTS, stall_timeout_s=3.0,
                 error_tolerance=0.6, progress_epsilon=0.1, settle_tolerance=2.5):
        if (not isinstance(joints, (tuple, list)) or not joints
                or any(not isinstance(joint, str) or not joint for joint in joints)
                or len(set(joints)) != len(joints)):
            raise ValueError("Progress monitor requires unique named joints.")
        for value in (stall_timeout_s, error_tolerance, progress_epsilon, settle_tolerance):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("Progress monitor thresholds must be finite and positive.")
        if settle_tolerance < error_tolerance:
            raise ValueError("Settling tolerance cannot be smaller than tracking tolerance.")
        self.joints = tuple(joints)
        self.stall_timeout_s = float(stall_timeout_s)
        self.error_tolerance = float(error_tolerance)
        self.progress_epsilon = float(progress_epsilon)
        self.settle_tolerance = float(settle_tolerance)
        self.reset()

    def reset(self) -> None:
        """Only an explicit new session should reset a latched nonresponse."""
        self._tracking: dict[str, _Progress] = {}
        self._nominal_tracking: dict[str, _Progress] = {}
        self._stalled: set[str] = set()
        self._fault_details: dict[str, dict] = {}
        self._first_fault_details: dict[str, dict] = {}
        self._recovery_history: list[dict] = []
        self._last_now: float | None = None

    def acknowledge_recovery(self, joints, *, verified_at: float) -> dict:
        """Commit only axes verified by the engine's bounded response check.

        This method never probes hardware and is not an API reset switch. The
        serial owner must first verify hardware goals, motion in both directions
        and a fresh measured hold. Original fault evidence survives recovery.
        """
        verified_at = self._number(verified_at, "Recovery verification time")
        if verified_at < 0 or self._last_now is not None and verified_at < self._last_now:
            raise ValueError("Recovery verification cannot precede the last observation.")
        if (not isinstance(joints, (tuple, list)) or not joints
                or any(not isinstance(joint, str) or joint not in self.joints for joint in joints)
                or len(set(joints)) != len(joints) or not set(joints) <= self._stalled):
            raise ValueError("Recovery must name unique currently stalled body axes.")
        for joint in joints:
            self._recovery_history.append({"joint": joint, "verified_at": verified_at,
                                           "fault": deepcopy(self._fault_details.get(joint, {}))})
            self._stalled.remove(joint)
            self._tracking.pop(joint, None)
            self._nominal_tracking.pop(joint, None)
            self._fault_details.pop(joint, None)
        self._recovery_history = self._recovery_history[-16:]
        self._last_now = verified_at
        return self._result("holding", "response_verified", {})

    @staticmethod
    def _number(value, label):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{label} must be finite.")
        return float(value)

    def update(self, now: float, measured: Mapping[str, float], sent_targets: Mapping[str, float],
               active: bool = True, *, nominal_targets: Mapping[str, float] | None = None) -> dict:
        now = self._number(now, "Observation time")
        if now < 0 or self._last_now is not None and now < self._last_now:
            raise ValueError("Progress observations must use monotonic nonnegative time.")
        if type(active) is not bool or not isinstance(measured, Mapping) or not isinstance(sent_targets, Mapping):
            raise ValueError("Progress observations require mappings and a boolean active flag.")
        selected = tuple(joint for joint in self.joints if joint in sent_targets)
        if nominal_targets is not None and (
                not isinstance(nominal_targets, Mapping) or not set(nominal_targets) <= set(selected)):
            raise ValueError("Nominal supervision must refer to accepted body axes.")
        samples = {}
        nominal_samples = {}
        for joint in selected:
            if joint not in measured:
                raise ValueError(f"Missing measured position: {joint}")
            samples[joint] = (self._number(measured[joint], joint), self._number(sent_targets[joint], joint))
            if nominal_targets is not None and joint in nominal_targets:
                nominal_samples[joint] = self._number(nominal_targets[joint], joint)
        self._last_now = now
        if not active or not selected:
            self._tracking.clear()
            self._nominal_tracking.clear()
            return self._result("holding" if not active else "idle",
                                "paused" if not active else "no_body_command", {})

        details = {}
        moved = False
        demanding = False
        for joint in self.joints:
            if joint not in samples:
                self._tracking.pop(joint, None)
                continue
            actual, goal = samples[joint]
            error = goal - actual
            previous = self._tracking.get(joint)
            direction = math.copysign(1.0, error) if error else 0.0
            if abs(error) <= self.error_tolerance:
                self._tracking.pop(joint, None)
                details[joint] = {"measured": actual, "target": goal, "error": error,
                                  "displacement": 0.0, "waiting_s": 0.0,
                                  "state": "stalled" if joint in self._stalled else "holding",
                                  "progress": False, "settled": True}
                continue
            if previous is None or direction != previous.direction:
                previous = _Progress(now, now, actual, actual, goal, direction, now, goal, goal)
                self._tracking[joint] = previous
            displacement = actual - previous.anchor
            # A loaded return can follow a retreating accepted Goal while its
            # static Goal-Present error keeps the old sign. Count that actual
            # response inside the original settling band, only after BOTH an
            # accepted command and its encoder move a meaningful amount.
            # A constant Goal with gravity sag cannot satisfy this test.
            command_delta = goal - previous.acknowledged_goal
            returning = (abs(error) <= self.settle_tolerance
                         and abs(command_delta) >= self.progress_epsilon
                         and abs(displacement) >= self.progress_epsilon
                         and command_delta * displacement > 0.0)
            progressed = displacement * direction >= self.progress_epsilon or returning
            if progressed:
                previous.progress_at = now
                previous.anchor = actual
                previous.acknowledged = True
                previous.acknowledged_goal = goal
                moved = True
            # Compare against a stable anchor, not only the preceding tiny tick.
            # Otherwise a slow moving command (< .02 per tick) looks stationary
            # forever and an early encoder response can hide a later freeze.
            if abs(goal - previous.stable_goal) > 0.02:
                previous.stable_since = now
                previous.stable_goal = goal
            if not progressed and (goal - previous.acknowledged_goal) * direction >= self.progress_epsilon:
                previous.acknowledged = False
            # 已有真实进展、目标稳定且在带载静态误差内时，允许安静停留。
            # 从未响应的轴不能借此被误判为“已到位”；更大的未跟随误差仍超时。
            retreating = (goal - previous.goal) * direction < -1e-9
            settled = (previous.acknowledged and abs(error) <= self.settle_tolerance
                       and (now - previous.stable_since >= 0.35 or retreating))
            # Time spent at a proven settled endpoint is not a failed new
            # request. Start a fresh window when it becomes demanding again;
            # command jitter alone cannot restart an unresolved demand window.
            if settled:
                previous.demand_since = None
            elif previous.demand_since is None:
                previous.demand_since = now
            waiting = max(0.0, now - max(previous.progress_at,
                                        previous.demand_since if previous.demand_since is not None
                                        else previous.progress_at))
            if not settled:
                demanding = True
                if waiting >= self.stall_timeout_s:
                    self._stalled.add(joint)
            state = "stalled" if joint in self._stalled else "holding" if settled else "moving" if progressed else "commanded"
            details[joint] = {"measured": actual, "target": goal, "error": error,
                              "displacement": displacement, "waiting_s": round(waiting, 3), "state": state,
                              "progress": progressed, "settled": settled}
            if joint in self._stalled and joint not in self._fault_details:
                # Keep the first failed command/encoder evidence even after a
                # caller stops sending body goals or queues a measured hold.
                self._fault_details[joint] = {"observed_at": now, **deepcopy(details[joint])}
                self._first_fault_details.setdefault(joint, deepcopy(self._fault_details[joint]))
            previous.previous, previous.goal = actual, goal

        # Compensated hardware Goal is not the intended body pose. Supervise
        # that earlier ACKed nominal ENDPOINT separately, with the SAME .6/.1/3s
        # thresholds and no loaded settling allowance. Otherwise a frozen axis
        # can stay forever in endpoint_feedback inside the 2.5 hardware band.
        # Do not pass a still-moving trajectory here: a loaded axis can follow
        # its accepted command while temporarily beyond the moving nominal pose.
        for joint in self.joints:
            if joint not in nominal_samples:
                self._nominal_tracking.pop(joint, None)
                continue
            actual, hardware_goal = samples[joint]
            nominal = nominal_samples[joint]
            error = nominal - actual
            if abs(error) <= self.error_tolerance:
                self._nominal_tracking.pop(joint, None)
                details[joint].update(nominal_target=nominal, nominal_error=error,
                                      nominal_waiting_s=0.0)
                continue
            direction = math.copysign(1.0, error)
            window = self._nominal_tracking.get(joint)
            if window is None or direction != window.direction:
                window = _Progress(now, now, actual, actual, nominal, direction, now, nominal, nominal)
                self._nominal_tracking[joint] = window
            displacement = actual - window.anchor
            progressed = displacement * direction >= self.progress_epsilon
            if progressed:
                window.progress_at, window.anchor = now, actual
                moved = True
            waiting = max(0., now - window.progress_at)
            demanding = True
            details[joint].update(nominal_target=nominal, nominal_error=error,
                                  nominal_waiting_s=round(waiting, 3), nominal_progress=progressed,
                                  settled=False)
            if details[joint]["state"] == "holding":
                details[joint]["state"] = "moving" if progressed else "commanded"
            details[joint]["progress"] = details[joint]["progress"] or progressed
            if waiting >= self.stall_timeout_s:
                self._stalled.add(joint)
                if joint not in self._fault_details:
                    self._fault_details[joint] = {"observed_at": now, **deepcopy(details[joint]),
                        "target": hardware_goal, "nominal_target": nominal,
                        "displacement": displacement, "waiting_s": round(waiting, 3),
                        "state": "stalled", "progress": False, "settled": False,
                        "reason_code": "nominal_no_progress"}
                    self._first_fault_details.setdefault(joint, deepcopy(self._fault_details[joint]))

        return self._result("moving" if moved else "commanded" if demanding else "holding",
                            "encoder_progress" if moved else "awaiting_progress" if demanding else "settled", details)

    def _result(self, state, reason, details):
        per_joint = deepcopy(details)
        if self._stalled:
            state, reason = "stalled", "body_no_progress"
            # Stalled axes retain their original fault evidence. Other axes
            # still report their current active measurements and progress.
            per_joint.update(deepcopy(self._fault_details))
        result = {"state": state, "reason_code": reason, "per_joint": per_joint,
                  "stalled_joints": [joint for joint in self.joints if joint in self._stalled]}
        if self._first_fault_details:
            result["first_faults"] = deepcopy(self._first_fault_details)
        if self._recovery_history:
            result["recovery_history"] = deepcopy(self._recovery_history)
        return result
