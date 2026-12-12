"""Pure, single-attempt shoulder/elbow response verification; no hardware I/O.

An SDK write is only a proposal acknowledgement. Fresh Goal/Present/Torque and
Status evidence, real outward travel, real return travel and a verified final
hold are all required before the caller may acknowledge a stalled joint.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

BODY = ("shoulder_lift.pos", "elbow_flex.pos")
RATIO = 1.05 / 1.02


class BodyRecovery:
    def __init__(self, bounds, *, timeout_s=8.0, max_lead=3.0, speed=3.0, max_step=0.15):
        if not 0 < timeout_s <= 8 or not 0 < max_lead <= 3 or not 0 < speed <= 3 or not 0 < max_step <= .3:
            raise ValueError("Recovery must retain the original finite motion budgets.")
        self.bounds = {j: tuple(map(float, bounds[j])) for j in BODY}
        if any(not math.isfinite(a + b) or a >= b for a, b in self.bounds.values()):
            raise ValueError("Recovery bounds must be finite and nonempty.")
        self.timeout_s, self.max_lead, self.speed, self.max_step = timeout_s, max_lead, speed, max_step
        self.state, self.phase, self.reason = "idle", "idle", "尚未请求肩肘响应检查。"
        self.origin, self.peak, self.verified_joints = {}, {}, ()
        self._expected, self._command, self._pending = {}, {}, None
        self._last_write_at = None
        self._proof_times = {}
        self._stable_window = None
        self.last_valid_proof_at = None

    @property
    def active(self):
        return self.state == "running"

    def snapshot(self):
        return {"state": self.state, "phase": self.phase, "reason": self.reason,
                "verified_joints": list(self.verified_joints)}

    def fail(self, reason):
        self.state, self.phase, self.reason = "failed", "failed", str(reason)
        self._pending = None
        return {}

    def cancel(self, reason):
        self.fail(reason)
        self.state = self.phase = "cancelled"

    @staticmethod
    def _number(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("恢复检查的位置与时间证据必须为有限数值。")
        return float(value)

    def _proof(self, observation, now):
        positions, resolutions, proof_times = {}, {}, {}
        if not isinstance(observation, Mapping) or set(observation.get("clipped_joints", ())) & set(BODY):
            raise ValueError("恢复检查缺少可靠的原始关节证据。")
        for j in BODY:
            p = self._number(observation["positions"][j])
            f, d = observation["motor_feedback"][j], observation["motor_diagnostics"][j]
            r, goal, at = (self._number(f[k]) for k in ("position_resolution", "goal_position", "read_at"))
            status_at = self._number(d["read_at"])
            if (r <= 0 or not -.02 <= now - at <= .15 or f.get("torque_enabled") is not True
                    or type(f.get("moving")) is not bool or type(d.get("status_raw")) is not int
                    or d["status_raw"] != 0 or not at <= status_at <= now + .02):
                raise ValueError(f"{j} 的扭矩、状态或反馈时间未通过硬件复核。")
            if (j in self._proof_times and at <= self._proof_times[j] + 1e-9
                    or self._last_write_at is not None and at <= self._last_write_at + 1e-9):
                raise ValueError("旧硬件样本不能证明新的目标或保持已生效。")
            raw, raw_goal = f["present_raw"], f["goal_raw"]
            low, high = observation["raw_limits"][j]
            if (type(raw) is not int or type(raw_goal) is not int or raw != observation["raw_positions"][j]
                    or not low <= raw <= high or not low <= raw_goal <= high
                    or abs(abs(goal - p) - abs(raw_goal - raw) * r) > r + 1e-8):
                raise ValueError(f"{j} 的 Goal/Present 原始证据不一致。")
            if not self.bounds[j][0] <= p <= self.bounds[j][1]:
                raise ValueError(f"{j} 已离开恢复适用范围。")
            if self.origin and abs(p - self.origin[j]) > self.max_lead + r + 1e-8:
                raise ValueError(f"{j} 的实测位移超出本次响应检查窗口。")
            if self._expected and abs(goal - self._expected[j]) > r + 1e-8:
                raise ValueError(f"{j} 的硬件目标与上次已接受目标不一致。")
            if abs(goal - p) > self.max_lead + 1e-8:
                raise ValueError(f"{j} 的旧目标偏差超出恢复窗口。")
            positions[j], resolutions[j] = p, r
            proof_times[j] = at
        self._proof_times = proof_times
        self.last_valid_proof_at = min(proof_times.values())
        return positions, resolutions

    def _stable(self, positions, resolutions, observation, phase):
        at = min(self._proof_times.values())
        stopped = all(observation["motor_feedback"][j]["moving"] is False for j in BODY)
        if not stopped:
            self._stable_window = None
            return False
        window = self._stable_window
        if (window is None or window["phase"] != phase
                or any(abs(positions[j] - window["anchor"][j]) > max(.02, resolutions[j]) + 1e-9 for j in BODY)):
            self._stable_window = {"phase": phase, "anchor": dict(positions), "since": at, "count": 1}
            return False
        window["count"] += 1
        return window["count"] >= 2 and at - window["since"] >= .2 - 1e-9

    def start(self, observation, now):
        try:
            now = self._number(now)
            p, r = self._proof(observation, now)
            self._lead = {j: self.max_lead - r[j] for j in BODY}
            if min(self._lead.values()) <= 0:
                raise ValueError("配置领先额度不足一个编码器量化步。")
            choices = []
            for sign in (1., -1.):
                available = min(self._lead[BODY[0]], self._lead[BODY[1]] / RATIO,
                    self.bounds[BODY[0]][1 if sign > 0 else 0] * sign - p[BODY[0]] * sign,
                    (p[BODY[1]] * sign - self.bounds[BODY[1]][0 if sign > 0 else 1] * sign) / RATIO)
                choices.append((available, sign))
            travel, self.direction = max(choices)
            if travel < max(.5, 3 * max(r.values())):
                raise ValueError("原限位内没有足够的协调检查行程。")
            self.origin = dict(p)
            self._resolutions = r
            self._minimum = {j: max(.1, 2 * r[j]) for j in BODY}
            self.endpoint = {BODY[0]: p[BODY[0]] + self.direction * travel,
                             BODY[1]: p[BODY[1]] - self.direction * RATIO * travel}
            self._started = self._last_tick = now
            self._command = dict(p)
            self._expected = {j: observation["motor_feedback"][j]["goal_position"] for j in BODY}
            self.state, self.phase, self.reason = "running", "outbound", "正在验证肩肘协调响应。"
            return True
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            self.fail(exc)
            return False

    def update(self, observation, now):
        if not self.active:
            return {}
        try:
            now = self._number(now)
            if now < self._last_tick:
                raise ValueError("肩肘恢复检查超时，保留原停滞保护。")
            p, r = self._proof(observation, now)
            if now - self._started >= self.timeout_s:
                raise ValueError("肩肘恢复检查超时，保留原停滞保护。")
            dt = min(.1, now - self._last_tick)
            self._last_tick = now
            stopped = all(observation["motor_feedback"][j]["moving"] is False for j in BODY)
            if not stopped:
                self._stable_window = None
            if self.phase == "verifying_hold":
                close = all(abs(p[j] - self._expected[j]) <= 2 * r[j] + 1e-8 for j in BODY)
                if not close:
                    self._stable_window = None
                if close and self._stable(p, r, observation, "hold"):
                    self.state, self.phase, self.reason = "complete", "complete", "肩肘双向响应及当前位置保持均已验证。"
                    self.verified_joints = BODY
                return {}
            if self.phase == "outbound":
                signs = {BODY[0]: self.direction, BODY[1]: -self.direction}
                if any((p[j] - self.origin[j]) * signs[j] < -self._minimum[j] for j in BODY):
                    raise ValueError("肩肘编码器向目标的相反方向移动。")
                if (all(abs(self._command[j] - self.endpoint[j]) <= 1e-8 for j in BODY) and stopped
                        and all((p[j] - self.origin[j]) * signs[j] >= self._minimum[j] - 1e-8 for j in BODY)
                        and self._stable(p, r, observation, "outbound")):
                    self.peak = dict(p)
                    self.phase, self.reason = "returning", "已确认实际响应，正在验证真实回程。"
            if self.phase == "returning":
                if any((p[j] - self.peak[j]) * math.copysign(1, self.peak[j] - self.origin[j])
                       > self._minimum[j] for j in BODY):
                    raise ValueError("回程编码器继续向离开起点的方向移动。")
                if (all(abs(self._command[j] - self.origin[j]) <= 1e-8 for j in BODY) and stopped
                        and all((self.peak[j] - p[j]) * math.copysign(1, self.peak[j] - self.origin[j])
                                >= self._minimum[j] - 1e-8
                                and abs(p[j] - self.origin[j]) < abs(self.peak[j] - self.origin[j]) for j in BODY)
                        and self._stable(p, r, observation, "return")):
                    self.phase, self.reason = "holding", "真实回程已确认，正在验证当前位置保持。"
                    self._pending = dict(p)
                    return dict(p)
            destination = self.endpoint if self.phase == "outbound" else self.origin
            delta = {j: destination[j] - self._command[j] for j in BODY}
            if all(abs(v) <= 1e-8 for v in delta.values()):
                return {}
            scale = 1.0
            for j, v in delta.items():
                if v:
                    step = min(self.max_step, self.speed * dt)
                    budget = self._lead[j] - math.copysign(1, v) * (self._command[j] - p[j])
                    scale = min(scale, step / abs(v), max(0, budget) / abs(v))
            if scale <= 1e-9:
                return {}
            self._pending = {j: self._command[j] + scale * delta[j] for j in BODY}
            return dict(self._pending)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            return self.fail(exc)

    def acknowledge_write(self, sent, *, completed_at):
        if not self.active or self._pending is None:
            raise ValueError("没有可确认的恢复目标。")
        if not all(j in sent and abs(self._number(sent[j]) - self._pending[j]) <= self._resolutions[j] + 1e-8 for j in BODY):
            self.fail("肩肘恢复目标未被完整接受。")
            return False
        self._command = dict(self._pending)
        self._expected = {j: float(sent[j]) for j in BODY}
        self._last_write_at = self._number(completed_at)
        if self._last_write_at < self._last_tick:
            return self.fail("写入完成时间无效。")
        self._stable_window = None
        self._pending = None
        if self.phase == "holding":
            self.phase = "verifying_hold"
        return True
