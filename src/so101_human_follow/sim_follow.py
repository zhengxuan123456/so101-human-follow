"""Camera-driven joint targets for the chat sandbox. No renderer or hardware access."""
from __future__ import annotations

import math
from dataclasses import replace

from .pose_math import PoseFeatures
from .safety import FEATURE_BY_JOINT, MotionController, clamp, ema, signed_deadband, slew_limit

PAN = "shoulder_pan.pos"
MODE_NAMES = {"human": "人体跟随", "hand": "手部跟随"}


def tracking_values(detection):
    """Return only measured channels. A missing feature must never become a zero."""
    values = {}
    if detection.scene_count > 1:
        return values
    if detection.features is not None:
        for channel in FEATURE_BY_JOINT.values():
            if channel in detection.valid_features:
                value = getattr(detection.features, channel)
                if math.isfinite(value):
                    values[channel] = float(value)
    hand = detection.hand_landmarks
    if len(hand) >= 18:
        # Palm center is less sensitive to fingers opening than the fingertips.
        palm = [hand[i] for i in (0, 5, 9, 13, 17)]
        if all(0 <= p.x <= 1 and 0 <= p.y <= 1 for p in palm):
            values["palm_x"] = sum(p.x for p in palm) / len(palm)
            values["palm_y"] = sum(p.y for p in palm) / len(palm)
    return values


class SimFollow:
    """Run on the physics owner thread. Each camera observation is used at most once."""

    def __init__(self, mode, session, config, positions, limits, now):
        if mode not in MODE_NAMES:
            raise ValueError("未知的仿真跟随模式。")
        self.mode, self.session = mode, session
        self.config = config
        self.limits = limits
        self.excluded = frozenset(config.robot.agent_excluded_joints)
        self.targets = {j: clamp(value, *limits[j]) for j, value in positions.items()}
        mapping = config.mapping
        self.controller = MotionController(
            self.targets.copy(), mapping, config.safety,
            dynamic_limits={j: limits[j] for j in mapping.controlled_joints},
            fixed_override={j: self.targets[j] for j in mapping.fixed_joints.names},
        )
        self.neutral = PoseFeatures(0., 0., 0., .5)
        self.pan_ref = None
        self.last_tick = self.last_frame = -math.inf
        self.last_seen = now
        self.warmup = {}
        self.started = False
        self.active = []
        self.hint = "请将手掌放进画面" if mode == "hand" else "请让手臂或手入镜"

    def _channels(self, values):
        if self.mode == "human":
            return {j: values[k] for j, k in FEATURE_BY_JOINT.items()
                    if k in values and j not in self.excluded}
        channels = {}
        # Only explicit hand mode allows horizontal motion of the virtual base.
        for joint, key in ((PAN, "palm_x"), ("wrist_flex.pos", "palm_y"),
                           ("wrist_roll.pos", "hand_roll"), ("gripper.pos", "hand_open")):
            if joint not in self.excluded and key in values:
                channels[joint] = -2.4 * values[key] if key == "palm_y" else values[key]
        return channels

    def update(self, now, sample):
        """Return a stop reason on disconnect/timeout. Missing joints hold independently."""
        if sample is None:
            return "相机已断开或切换，跟随已停止"
        timeout = self.config.safety.tracking_timeout_s
        if now - self.last_seen > (timeout if self.started else max(10., timeout)):
            return "未持续检测到手或手臂，跟随已停止"
        at, values = sample
        if not values:
            self.active = []
            self.warmup.clear()
            self.pan_ref = None
            self.hint = "未检测到有效动作，保持姿势" if self.started else "等待手或手臂入镜"
            return
        if at <= self.last_frame or now - self.last_tick < 1 / self.config.robot.control_hz:
            return
        self.last_frame, self.last_tick = at, now
        channels = self._channels(values)
        # Reacquired relative axes start from their held targets, avoiding jumps.
        count = max(1, self.config.safety.valid_frames_before_arm)
        self.warmup = {j: min(count, self.warmup.get(j, 0) + 1) for j in channels}
        features = {}
        prior = self.active
        self.active = []
        for joint, value in channels.items():
            if self.warmup[joint] < count:
                continue
            if joint == PAN:
                if self.pan_ref is None:
                    self.pan_ref = (value, self.targets[joint])
                x, origin = self.pan_ref
                raw = origin - 150 * signed_deadband(value - x, .015)
                safety = self.config.safety
                target = ema(self.targets[joint], clamp(raw, *self.limits[joint]), safety.ema_alpha)
                self.targets[joint] = slew_limit(self.targets[joint], target, safety.max_step_per_cycle)
            else:
                key = FEATURE_BY_JOINT[joint]
                if joint not in prior:
                    self.controller.initial[joint] = self.targets[joint]
                    self.neutral = replace(self.neutral, **{key: value})
                features[key] = value
            self.active.append(joint)
        if PAN not in self.active:
            self.pan_ref = None
        if self.active:
            self.started = True
            self.last_seen = at
            command = self.controller.compute(replace(self.neutral, **features), self.neutral, set(features))
            for joint in self.active:
                if joint != PAN:
                    self.targets[joint] = clamp(command[joint], *self.limits[joint])
            self.hint = "跟随中"
        else:
            self.hint = "正在确定起始姿势" if channels else "请让手掌入镜"
