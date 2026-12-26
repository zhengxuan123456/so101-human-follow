"""Interactive SO-101 sandbox. Only MuJoCo is an action destination here."""
from __future__ import annotations

import json
import logging
import math
import re
import secrets
import threading
import time
from collections import deque

from flask import Blueprint, Response, abort, jsonify, request

from .agent_actions import agent_frame_schedule, build_agent_motion_plan, calculate_agent_motion_timing
from .agent_schema import AgentAction, InteractionPlan, PLAN_VERSION
from .agent_service import AgentService
from .simulation import SimulationService
from .sim_camera import SimCamera
from .sim_follow import MODE_NAMES, SimFollow
from .sim_companion import AUTO_SKILLS, EVENTS, MODEL_PROMPT, SKILLS, SimCompanion, SocialEvents, skill_of
from .speech_normalizer import normalize_speech

LOGGER = logging.getLogger(__name__)


class ChatWorld(SimulationService):
    """Own a separate mjData and renderer, independent of the action editor."""

    def __init__(self, model, library, config):
        super().__init__(model, library)
        self.config = config
        self.motion_id = 0
        self.follow = self.read_tracking = None
        self.follow_notice = ""

    def _reset(self):
        super()._reset()
        self.follow = None
        self.follow_notice = ""
        self._home = dict(self._targets)
        self._previous = dict(self._home)
        self._pet_restore = None
        self._last_error = None
        # Center the workspace between the fixed base and the extended wrist.
        wrist = self._data.xpos[self._wrist_camera_body]
        self._camera.lookat[:] = (wrist[0] * .52, wrist[1] * .52, .155)
        self._camera.distance = .76
        self._camera.azimuth = 140
        self._camera.elevation = -22

    def _start_motion(self, actions):
        start = {row["name"]: min(row["max"], max(row["min"], row["position"]))
                 for row in self._state()["joints"]}
        recovering = any(item["name"] == "return_to_action_start" for item in actions)
        plan = build_agent_motion_plan(
            actions, current_positions=start, home_positions=self._previous if recovering else self._home,
            limits=self._limits, fixed_positions={}, pet_restore_positions=self._pet_restore,
            gripper_open_is_high=self.config.mapping.signs.get("gripper.pos", 1) >= 0,
            excluded_joints=tuple(getattr(self.config.robot, "agent_excluded_joints", ())),
        )
        timing = calculate_agent_motion_timing(
            plan, start, max_step_per_cycle=self.config.safety.max_step_per_cycle,
            max_relative_target=self.config.robot.max_relative_target,
            base_control_hz=self.config.robot.control_hz,
        )
        current = start
        segments = []
        for frame in plan.keyframes:
            end = {**current, **{j: frame.targets[j] for j in frame.active_joints}}
            if any(not math.isfinite(v) or not self._limits[j][0] <= v <= self._limits[j][1]
                   for j, v in end.items()):
                raise ValueError("仿真目标超出关节工作范围。")
            if frame.trajectory is not None:
                path = frame.trajectory.limited_to(timing.speeds)
                segments.append(dict(start=current, targets=end, duration_s=path.duration_s,
                                     hold_s=frame.hold_s, samples=path.samples, times=path.times))
            else:
                duration, hold, schedule = agent_frame_schedule(
                    frame, current, timing.effective_speeds, 1 / timing.control_hz)
                # A pure wait or a stationary axis can have zero travel.
                segments.append(dict(start=current, targets=end, duration_s=max(.01, duration),
                                     hold_s=hold, joint_timing={
                                         j: {"duration_s": max(.01, pair[0])} for j, pair in schedule.items()}))
            current = end
        if not segments:
            raise ValueError("这次没有可预览的关节动作。")
        self.follow = None
        self.follow_notice = ""
        self._previous = start
        if plan.clear_pet_restore_on_complete:
            self._pet_restore = None
        if plan.pet_restore_to_save is not None:
            self._pet_restore = plan.pet_restore_to_save
        self._targets = start
        self._recording = None
        self._segments = segments
        self._last_tick = time.monotonic()
        self._last_error = None
        self._elapsed = 0.
        self._physics_paused = False
        self._playing = True
        self.motion_id += 1
        return {"simulation_only": True, "motion_id": self.motion_id,
                "duration_s": self._state()["duration_s"], "steps": len(segments)}

    def _start_follow(self, mode, session):
        sample = self.read_tracking(session)
        if sample is None or not sample[0]:
            return {"simulation_only": True, "follow_started": False,
                    "reply": "相机已切换或画面过期，请在画面恢复后重新开启跟随。"}
        start = {row["name"]: row["position"] for row in self._state()["joints"]}
        follow = SimFollow(mode, session, self.config, start, self._limits, time.monotonic())
        self._playing = self._physics_paused = False
        self._recording = self._pet_restore = self._last_error = None
        self._segments = []
        self._elapsed = 0.
        self._previous = dict(follow.targets)
        self._targets = dict(follow.targets)
        self._last_tick = time.monotonic()
        self.follow = follow
        self.follow_notice = ""
        self.motion_id += 1
        return {"simulation_only": True, "motion_id": self.motion_id, "follow_started": True,
                "reply": "已开启仿真" + MODE_NAMES[mode] + "。说“停止跟随”即可停下。"}

    def _advance(self):
        # Only the simulation owner writes actuator targets, including during tracking.
        if self.follow is not None:
            try:
                stop = self.follow.update(time.monotonic(), self.read_tracking(self.follow.session))
                if stop:
                    self.follow_notice = stop
                    self.follow = None
                    self._physics_paused = True
                else:
                    self._targets = dict(self.follow.targets)
            except Exception:
                self.follow = None
                self._physics_paused = True
                raise
        super()._advance()
        if self._physics_paused:
            self.follow = None

    def _execute(self, command, payload):
        if command == "follow":
            super()._execute("status", None)
            return self._start_follow(*payload)
        if command == "pause":
            self.follow = None
            self.follow_notice = ""
        if command == "agent":
            super()._execute("status", None)
            return self._start_motion(payload)
        if command == "snapshot":
            image = super()._execute("frame", payload)
            return image, self._state()
        return super()._execute(command, payload)

    def _state(self):
        state = super()._state()
        follow = self.follow
        axes = [row["id"] for row in state["joints"] if follow and row["name"] in follow.active]
        return {**state, "motion_id": self.motion_id, "paused": self._physics_paused,
                "follow": MODE_NAMES[follow.mode] if follow else "",
                "follow_hint": follow.hint if follow else self.follow_notice, "active_axes": axes}

    def scene(self):
        state = self.call("status")
        result = {"simulation": True, "robot_connected": True, "physical_robot_connected": False,
                  "camera_ready": False, "vision_authorized": False, "agent_motion": state["playing"],
                  "simulation_follow": state["follow"], "active_axes": state["active_axes"],
                  "joint_ranges": {}, "positions": {}, "contacts": state["contacts"]}
        for row in state["joints"]:
            j, pos = row["name"], row["position"]
            result["positions"][j] = round(pos, 2)
            result["joint_ranges"][j] = {
                "id": row["id"], "min": row["min"], "max": row["max"], "position": round(pos, 2),
                "position_deg": round(row["angle_deg"], 2),
                "to_min": round(max(0, pos - row["min"]), 2), "to_max": round(max(0, row["max"] - pos), 2),
                "enabled": j not in getattr(self.config.robot, "agent_excluded_joints", ()),
            }
        return result


class VirtualAgent(AgentService):
    """Same parser, local intents, graph and model. No physical or disk conversation state."""

    def __init__(self, world, expand, current_settings):
        super().__init__(plan_callback=self._play, stop_callback=self._pause)
        self.world = world
        self.expand = expand
        self.turns = deque(maxlen=10)
        self.last_plan = None
        self.current_settings = current_settings
        self.camera = SimCamera(world.config, self.cancel_visual_requests)
        self.world.read_tracking = self.camera.tracking_sample
        self.set_robot_context_provider(self._model_scene)
        self.set_decision_scene_provider(self._local_scene)

    def _local_scene(self):
        state = self.world.scene()
        settings = self.current_settings()
        vision, _ = self.camera.snapshot(settings)
        return {**state, **vision, "vision_configured": bool(settings and settings.api_key)}

    def _model_scene(self):
        state = self.world.scene()
        settings = self.settings_snapshot()
        # A model being replaced cannot inherit the new destination's consent.
        vision, jpeg = self.camera.snapshot(
            settings if settings is self.current_settings() else None, for_model=True)
        return {"robot_context": {**state, **vision}, "frame_jpeg": jpeg}

    def social_candidate(self, settings, event, expected, allowed, current):
        """One image for a selected event, only with an explicit per-camera grant."""
        from .agent_client import AgentClientSettings, OpenAICompatibleClient
        with self._lock:
            if (not current() or self._shutdown.is_set() or self.interaction_pending()
                    or settings is not self._settings or self._agentic_client is not None):
                return None, False
            client = OpenAICompatibleClient(AgentClientSettings(
                settings.base_url, settings.model, settings.api_key, timeout_seconds=5.))
            self._agentic_client = client
        try:
            if self.current_settings() is not settings:
                return None, False
            scene, image = self.camera.snapshot(settings, for_model=True)
            if (image is None or not current() or (scene["camera_session"], scene.get("target_id")) != expected
                    or not scene.get("person_visible") or scene.get("people_count", 0) > 1):
                return None, False
            context = self.world.scene()
            if context["agent_motion"] or context["simulation_follow"] or not current():
                return None, False
            context.update(scene, event=EVENTS[event], allowed_skills=allowed)
            try:
                plan = client.request_plan(system_prompt=MODEL_PROMPT, original_text=EVENTS[event],
                                           normalized_text=EVENTS[event], robot_context=context, frame_jpeg=image)
                return plan, True
            except Exception as exc:
                LOGGER.warning("simulation model unavailable | type=%s", type(exc).__name__)
                return None, True
        finally:
            with self._lock:
                if self._agentic_client is client:
                    self._agentic_client = None

    def _follow_plan(self, task, scene, phrase):
        # A capability question is never permission to move. Only a complete local
        # command may bind a camera session to the existing confirmation flow.
        if re.fullmatch(r"(?:请)?(?:关闭|结束|取消|暂停|停止)(?:人体|手部|手势|仿真)?跟随(?:我)?|别跟着我了|stopfollowing", phrase):
            return InteractionPlan(PLAN_VERSION, "已停止仿真跟随。",
                                   (AgentAction("stop_human_follow", {}),), False)
        if re.fullmatch(r"(?:你)?(?:能不能|可以|能|会)?跟(?:着|随)(?:我|我的手|我的手臂|我的手腕)(?:一起)?(?:动|移动)?(?:吗|么|嘛|不)|(?:你)?(?:能不能|可不可以)跟着我的手动", phrase):
            return InteractionPlan(PLAN_VERSION, "可以。说“开启手部跟随”让虚拟底座跟手转动，"
                                   "或说“开启人体跟随”固定底座和肩部，只动第 3 到 6 轴。", (), False)
        human = re.fullmatch(r"(?:请|帮我)?(?:开启|开始|启动|打开)(?:仿真)?(?:人体|手臂)?跟随(?:我)?|跟随我|starthumanfollow|startfollowing(?:me)?", phrase)
        hand = re.fullmatch(r"(?:请|帮我)?(?:(?:开启|开始|启动|打开)(?:仿真)?(?:手部|手势|手掌)跟随|(?:开始)?跟(?:着|随)我的?手(?:一起)?(?:动|移动)?)|followmyhand", phrase)
        if not human and not hand:
            return None
        if not scene.get("camera_ready"):
            return InteractionPlan(PLAN_VERSION, "请先连接真实相机，等预览有画面后再说一次。仿真跟随无需发图。", (), False)
        mode = "human" if human else "hand"
        task.context["sim_follow"] = (mode, scene["camera_session"])
        side = "右" if self.world.config.pose.side == "right" else "左"
        detail = (f"固定底座和肩部，用{side}臂的屈伸、抬落和手势控制第 3 到 6 轴。"
                  if human else "虚拟底座左右转动，腕部随手升降、旋转，夹爪同步张合。")
        return InteractionPlan(PLAN_VERSION, detail + "确认开启仿真" + MODE_NAMES[mode] + "吗？",
                               (AgentAction("start_human_follow", {}),), True)

    def _local_view_plan(self, task, scene):
        phrase = re.sub(r"[\s，,。？！!?.]", "", task.normalized_text)
        follow = self._follow_plan(task, scene, phrase.casefold())
        if follow is not None:
            return follow
        ask_raised = re.fullmatch(r"(?:你看)?我(?:现在)?(?:有没有|是不是|在|有)?举(?:起)?(?:了)?手(?:了|了吗|吗|没|了没|呢)?", phrase)
        ask_hand = re.fullmatch(r"(?:你|你能|你可以|能|现在能|你现在能)?看(?:得)?[到见]我的?手(?:了|了吗|吗|没|了没)?", phrase)
        if ask_raised or ask_hand:
            if not scene.get("camera_ready"):
                reply = "还没有实时画面，请先在仿真窗口连接真实相机。"
            elif ask_hand:
                reply = "检测到手了。" if scene.get("hand_visible") else "暂时没检测到手，请把手掌放进画面。"
            elif scene.get("hand_raised"):
                reply = "检测到举手了，手腕在肩膀上方。"
            elif scene.get("wrist_and_shoulder"):
                reply = "当前画面里，没检测到手腕举过肩膀。"
            else:
                reply = "还判断不了，请让同一侧的肩膀和手腕一起入镜。"
            return InteractionPlan(PLAN_VERSION, reply, (), False)
        if not scene.get("camera_ready"):
            return None
        if re.fullmatch(r"(?:你|你能|你可以|现在你能|你现在能|你现在|现在)?看(?:得)?[到见]我(?:了|了吗|了嘛|吗|嘛|没|没有|了没)?", phrase):
            if scene.get("vision_authorized"):
                return None
            if scene.get("face_visible"):
                reply = "检测到人脸了。"
            elif scene.get("body_visible") or scene.get("arm_visible"):
                reply = "检测到了肩部或手臂，暂时没看到人脸。"
            elif scene.get("hand_visible"):
                reply = "现在只检测到手，暂时没检测到人脸。"
            else:
                reply = "相机有实时画面，暂时没检测到人。"
            if scene.get("hand_raised"):
                reply += "还检测到手腕举过了肩膀。"
            elif scene.get("hand_visible") and scene.get("face_visible"):
                reply += "也检测到了手。"
            return InteractionPlan(PLAN_VERSION, reply, (), False)
        match = re.fullmatch(r"(?:如果)?(?:你)?看[到见](我举手|我的手|手|我|人脸|人)(?:了)?(?:你)?就(?:请)?(挥手|点头)(?:一下)?", phrase)
        if not match:
            return None
        which, action = match.groups()
        feature = {"我举手": "hand_raised", "我的手": "hand_visible", "手": "hand_visible",
                   "人脸": "face_visible"}.get(which, "person_visible")
        if not scene.get(feature):
            return InteractionPlan(PLAN_VERSION, "当前画面还没检测到你说的目标，这次先不动。", (), False)
        with self._lock:
            task.visual_action_session = (self._visual_generation, scene["camera_session"],
                                          scene.get("target_id"), feature)
        gesture = "wave" if action == "挥手" else "nod"
        return InteractionPlan(PLAN_VERSION, f"检测到了，虚拟机械臂来{action}。", (
            AgentAction("perform_gesture", {"gesture": gesture, "count": 1,
                                            "intensity": "small", "speed": "slow"}),), False)

    def _visual_action_ready(self, task):
        # Virtual gestures have no hardware proximity gate. The camera, target,
        # consent generation and requested local condition must still be current.
        scene = self._local_scene()
        with self._lock:
            generation = self._visual_generation
        if task.image_attached:
            return (scene.get("vision_authorized") and scene.get("person_visible")
                    and task.visual_action_session == (generation, scene["camera_session"],
                                                       None, scene.get("target_id")))
        version, session, target, feature = task.visual_action_session
        return bool((generation, scene["camera_session"], scene.get("target_id")) ==
                    (version, session, target) and scene.get(feature))

    def bind(self, settings):
        with self._lock:
            if self._settings is not settings:
                self.turns.clear()
                self.last_plan = None
            self._settings = settings

    def _remember_turn(self, user_text, reply):
        with self._lock:
            self.turns.extend(({"role": "user", "content": user_text}, {"role": "assistant", "content": reply}))

    def _memory_context(self):
        with self._lock:
            return {"persona": "亲切、简短，适合语音对话。",
                    "user_facts": [], "recent_summary": "", "recent_messages": list(self.turns)}

    def _pause(self, reason):
        self.world.call("pause")
        return {"simulation_only": True, "stopped": True}

    def _play(self, plan, context):
        names = [action.name for action in plan.actions]
        if names == ["stop_human_follow"]:
            return self._pause("simulation follow stopped")
        if names == ["start_human_follow"] and context.get("sim_follow"):
            return self.world.call("follow", context["sim_follow"])
        if {"start_human_follow", "stop_human_follow"}.intersection(names):
            raise ValueError("请单独发送仿真跟随指令。")
        actions, _ = self.expand(plan, {})
        result = self.world.call("agent", actions)
        with self._lock:
            self.last_plan = plan
        return result

    def _fixed_plan(self, text, language, agent_name):
        clean = re.sub(r"\s+", "", text).strip("，。？！!?,.")
        if clean in {"再来一次", "再来1次", "再做一次", "再做1次", "再来一遍", "再来1遍", "再动一次", "再动1次"}:
            with self._lock:
                last = self.last_plan
            if last is None:
                return InteractionPlan(PLAN_VERSION, "还没有可重复的动作，先试试挥手吧。", (), False)
            reply = "请确认再演示一次。" if last.requires_confirmation else "好，再来一次。"
            return InteractionPlan(PLAN_VERSION, reply, last.actions, last.requires_confirmation)
        aliases = {"回中位": "回到原位", "回到中位": "回到原位", "回位": "回到原位",
                   "张开爪子": "打开夹爪", "合上爪子": "合上夹爪", "挥手1次": "挥手", "点1下头": "点头"}
        fixed = super()._fixed_plan(aliases.get(clean, text), language, agent_name)
        if fixed:
            return fixed
        if clean in {"跳舞", "跳个舞", "跳支舞", "跳1段舞"}:
            return InteractionPlan(PLAN_VERSION, "要在仿真里跳一段舞吗？", (AgentAction("perform_dance", {}),), True)
        match = re.fullmatch(r"(?:夹爪|爪子)(?:张合|开合)([123一两二三]?)(?:次|下)?", clean)
        if match:
            n = {"二": 2, "两": 2, "2": 2, "三": 3, "3": 3}.get(match[1], 1)
            return InteractionPlan(PLAN_VERSION, f"好，虚拟夹爪张合 {n} 次。",
                                   (AgentAction("perform_greeting", {"count": n}),), False)
        if clean in {"你是谁", "你能做什么", "你会做什么", "帮助", "你会什么"}:
            return InteractionPlan(PLAN_VERSION, f"我是{agent_name or '小助手'}，可以在这里点头、挥手、跳舞，还能张合夹爪。", (), False)
        if clean in {"现在的角度", "各关节角度", "关节角度", "当前角度", "现在的关节角度"}:
            angles = "、".join(f"{j['label']} {j['angle_deg']:.1f}°" for j in self.world.call("status")["joints"])
            return InteractionPlan(PLAN_VERSION, "仿真角度为" + angles + "。", (), False)
        if not self.agentic_model_available():
            return InteractionPlan(PLAN_VERSION, "我现在使用本地指令。试试“挥手”或“点头两次”。自由对话需要先在 Agent 设置中保存模型和密钥。", (), False)
        return None


class SimulationChat:
    def __init__(self, model, library, config, expand, settings, *, memory_path=None):
        self.companion = SimCompanion(memory_path)
        self.world = ChatWorld(model, library, config)
        self.agent = VirtualAgent(self.world, expand, settings)
        self.camera = self.agent.camera
        self.settings = settings
        self.guard = threading.RLock()
        self.owner = self.session = self.pending = None
        self.sequence = -1
        self.last_seen = 0.

    def shutdown(self):
        self.companion.interrupt(time.monotonic(), pause=True)
        self.camera.close()
        self.agent.shutdown()
        self.world.shutdown()

    def _begin(self, owner):
        if self.owner and self.owner != owner and time.monotonic() - self.last_seen < 10:
            abort(409, "另一个窗口正在使用仿真对话，请先关闭那个窗口。")
        self.companion.reset()
        self.agent.cancel_all("simulation opened")
        self.camera.close()
        self.agent.bind(None)
        self.agent.turns.clear()
        self.agent.last_plan = None
        self.agent.bind(self.settings())
        self.world.call("reset")
        self.session = secrets.token_hex(16)
        self.owner = owner
        self.sequence = self.live_sequence = -1
        self.pending = None
        self.last_seen = time.monotonic()
        prefs = self.agent.public_settings()
        return jsonify(ok=True, session=self.session, companion=self.companion.status(),
                       configured=prefs.get("configured", False),
                       wrist_name=getattr(getattr(self.world.config, "camera", None), "wrist_name", "icspring camera"),
                       name=prefs.get("agent_name") or "小助手", language=prefs.get("language", "zh"))

    def _require(self, owner):
        if not self.session or owner != self.owner or request.headers.get("X-Sim-Session") != self.session:
            abort(409, "这次仿真已结束，请关闭后重新打开。")
        self.last_seen = time.monotonic()

    def _interrupt(self, *, pause=False, stop_motion=True):
        """Caller owns guard. Supersede any late autonomous reply before user work."""
        c = self.companion
        c.interrupt(time.monotonic(), pause=pause)
        self.agent.cancel_agentic_model()
        if stop_motion and c.auto_motion is not None:
            state = self.world.call("status")
            if state["motion_id"] == c.auto_motion and state["playing"] and not state["follow"]:
                self.world.call("pause")
            c.auto_motion = None

    def _companion_status(self):
        c = self.companion
        if c.cloud is not None:
            cfg = self.settings()
            data, _ = self.camera.snapshot(cfg)
            if (not data["vision_authorized"] or data["camera_session"] != c.cloud[0]
                    or self._destination(cfg) != c.cloud[1]):
                c.cloud = None
                self._interrupt(stop_motion=False)
        return c.status()

    def _set_companion(self, payload):
        c = self.companion
        mode = payload.get("mode")
        was_enabled = c.enabled
        if payload.get("revision") != c.revision and mode not in ("pause", "model-off"):
            return jsonify(ok=True, companion=self._companion_status(), stale=True)
        if mode == "model-on":
            cfg = self.settings()
            data, _ = self.camera.snapshot(cfg)
            if (not c.enabled or not data["vision_authorized"] or not data["camera_ready"]
                    or payload.get("camera_session") != data["camera_session"]
                    or payload.get("destination") != self._destination(cfg)):
                raise ValueError("请先连接相机，核对模型并授权仿真发图。")
            c.cloud = (data["camera_session"], self._destination(cfg))
        elif mode == "model-off":
            c.cloud = None
        elif mode != "yield":
            c.set_mode(mode)
        self._interrupt(stop_motion=mode not in ("model-off", "model-on"))
        if not was_enabled and c.enabled:
            c.events = SocialEvents()
            c.hint = "等待新画面"
        return jsonify(ok=True, companion=self._companion_status())

    def _social_tick(self, owner, payload):
        """The visible preview supplies the heartbeat. No background camera or new motor thread."""
        c = self.companion
        with self.guard:
            self._require(owner)
            status = self._companion_status()
            if (payload.get("revision") != c.revision or not c.enabled or c.thinking
                    or self.pending or self.agent.interaction_pending()):
                return jsonify(ok=True, companion=status)
            sample = self.camera.social_observation()
            if sample is None or sample[1]["camera_session"] != payload.get("camera_session"):
                c.hint = "等待实时画面"
                return jsonify(ok=True, companion=c.status())
            at, facts = sample
            state = self.world.call("status")
            if state["follow"] or state["playing"] or state["error"]:
                c.hint = "跟随优先" if state["follow"] else "等待动作结束" if state["playing"] else "仿真异常，已暂停互动"
                return jsonify(ok=True, companion=c.status())
            c.auto_motion = None
            event = c.events.observe(at, facts, c.memory.data["pace"])
            c.hint = c.events.hint
            if not event:
                return jsonify(ok=True, companion=c.status())
            revision, session, motion_id = c.revision, self.session, state["motion_id"]
            snapshot_id = (facts["camera_session"], facts.get("target_id"))
            cfg = self.settings()
            self.agent.bind(cfg)
            local = c.local_plan(event)
            use_model = (c.cloud is not None and cfg is not None and at - c.last_cloud >= 18
                         and c.memory.data["pace"] != "low" and event in {"idle", "tilt", "raised", "return"})
            if use_model:
                c.last_cloud = at
            c.thinking = True
            c.hint = "正在选择回应"
            allowed = sorted(AUTO_SKILLS.difference(c.memory.data["avoid"]))

        def current():
            return self.session == session and revision == c.revision and c.enabled

        image_used = False

        def choose():
            nonlocal image_used
            if use_model and current():
                try:
                    candidate, image_used = self.agent.social_candidate(
                        cfg, event, snapshot_id, allowed, current)
                    if current():
                        result = c.filtered_model_plan(candidate)
                        if result is not None:
                            return result
                except Exception as exc:
                    LOGGER.warning("simulation companion using local fallback | type=%s", type(exc).__name__)
            return None

        try:
            # Never hold the session lock across an external model request.
            graph = self.agent.decision_graph
            decision = graph.decide(kind="autonomous", event_id="sim_" + secrets.token_hex(8),
                                    generation=revision, is_current=current, scene=facts,
                                    local_candidate=lambda: None if use_model else local,
                                    model_candidate=choose if use_model else None)
            plan = decision.value if decision.value is not None else local
        except Exception as exc:
            LOGGER.warning("simulation companion decision failed | type=%s", type(exc).__name__)
            plan, decision = local, None

        with self.guard:
            self._require(owner)
            if not current():
                return jsonify(ok=True, companion=c.status())
            c.thinking = False
            self._companion_status()
            latest = self.camera.social_observation()
            fresh = latest[1] if latest else {}
            same = (fresh.get("camera_session"), fresh.get("target_id")) == snapshot_id
            state = self.world.call("status")
            if (not current() or not same or not fresh.get("person_visible") or fresh.get("people_count", 0) > 1
                    or (use_model and (self.settings() is not cfg or c.cloud is None))
                    or self.pending or self.agent.interaction_pending() or state["follow"]
                    or state["playing"] or state["error"] or state["motion_id"] != motion_id):
                c.hint = "画面或任务已切换，等待下一次互动"
                return jsonify(ok=True, companion=c.status())
            if not plan.reply and not plan.actions:
                c.hint = "安静陪伴中"
                return jsonify(ok=True, companion=c.status())
            result = {}
            skill = ""
            if plan.actions:
                # No manual-plan replay state, custom actions, or real-world executor here.
                try:
                    actions, _ = self.agent.expand(plan, {})
                    result = self.world.call("agent", actions)
                    skill = skill_of(plan.actions[0])
                    c.auto_motion = result["motion_id"]
                    c.last_skill = skill
                except (ValueError, RuntimeError, OSError) as exc:
                    LOGGER.warning("simulation companion gesture skipped | type=%s", type(exc).__name__)
                    c.hint = "当前姿势无法完成该动作"
                    return jsonify(ok=True, companion=c.status())
            if plan.reply:
                # Keep conversation context without sending a local nickname to the chat model.
                name = c.memory.data["nickname"]
                context_reply = plan.reply.removeprefix(name + "，") if name else plan.reply
                with self.agent._lock:
                    self.agent.turns.append({"role": "assistant", "content": context_reply})
            if event in {"arrival", "return"}:
                c.memory.save(greetings=c.memory.data["greetings"] + 1)
            c.hint = EVENTS[event] + " · 已回应"
            return jsonify(ok=True, companion=c.status(), social={
                "event": EVENTS[event], "reply": plan.reply, "skill": SKILLS.get(skill, ""),
                "motion_id": result.get("motion_id"), "image_attached": image_used,
                "source": "cloud" if decision and decision.value and decision.route == "cloud" else "local"})

    def _result(self, task):
        if task["state"] == "FAILED":
            abort(409, task["error"] or "仿真对话失败。")
        if task["state"] == "CANCELLED":
            return jsonify(ok=True, cancelled=True)
        self.pending = task["task_id"] if task["state"] == "WAITING_CONFIRMATION" else None
        result = task.get("result") or {}
        if result.get("motion_id") and not self.pending:
            plan = (task.get("plan") or {}).get("actions", [])
            if plan:
                self.companion.last_skill = skill_of(AgentAction(plan[-1]["name"], plan[-1]["arguments"]))
        return jsonify(ok=True, companion=self._companion_status(),
                       reply=result.get("reply", task["reply"]), pending=self.pending, source=task["plan_source"],
                       image_attached=task.get("image_attached", False),
                       actions=[] if result.get("follow_started") is False else (task.get("plan") or {}).get("actions", []),
                       result=task.get("result"))

    @staticmethod
    def _destination(settings):
        if not settings or not settings.api_key:
            return ""
        from urllib.parse import urlsplit
        url = urlsplit(settings.base_url)
        return f"{settings.model} · {url.hostname or ''}"

    def blueprint(self, client_id):
        bp = Blueprint("sim_chat", __name__, url_prefix="/api/sim-chat")

        @bp.get("/live-frame")
        def live_frame():
            with self.guard:
                self._require(client_id())
                settings = self.settings()
                data, jpeg = self.camera.snapshot(
                    settings, preview=True, landmarks=request.args.get("landmarks") != "0")
                data["destination"] = self._destination(settings)
            response = Response(jpeg or b"", mimetype="image/jpeg" if jpeg else "application/octet-stream")
            response.headers["X-Live-State"] = json.dumps(data, ensure_ascii=True, separators=(",", ":"))
            return response

        @bp.get("/frame")
        def frame():
            with self.guard:
                self._require(client_id())
                view = "wrist" if request.args.get("view") == "wrist" else "external"
                image, state = self.world.call("snapshot", view)
            response = Response(image, mimetype="image/jpeg")
            response.headers["X-Sim-State"] = json.dumps({
                "id": state["motion_id"], "playing": state["playing"], "paused": state["paused"],
                "time": state["elapsed_s"], "total": round(state["duration_s"], 3),
                "contacts": state["contacts"], "error": state["error"],
                "follow": state["follow"], "follow_hint": state["follow_hint"],
                "active_axes": state["active_axes"],
                "joints": [[round(j["angle_deg"], 1), round(j["position"], 2),
                            j["min"], j["max"]] for j in state["joints"]]},
                ensure_ascii=True, separators=(",", ":"))
            return response

        @bp.post("/<command>")
        def run(command):
            owner = client_id()
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict):
                abort(400, "仿真请求必须使用 JSON 对象。")
            if command == "companion-tick":
                return self._social_tick(owner, payload)
            with self.guard:
                if command == "open":
                    return self._begin(owner)
                self._require(owner)
                if command == "companion":
                    return self._set_companion(payload)
                if command == "settings":
                    settings = self.settings()
                    return jsonify(ok=True, companion=self._companion_status(),
                                   configured=bool(settings and settings.api_key),
                                   name=settings.agent_name if settings else "小助手",
                                   language=settings.language if settings else "zh")
                if command == "camera":
                    self.world.call("camera", payload)
                    return jsonify(ok=True)
                seq = payload.get("seq")
                # Video permission and simulation commands have independent ordering.
                live_command = command in {"live-start", "live-stop", "live-share"}
                if type(seq) is not int or seq <= (self.live_sequence if live_command else self.sequence):
                    abort(409, "较新的仿真指令已经生效。")
                if live_command:
                    self.live_sequence = seq
                else:
                    self.sequence = seq
                if command in {"live-start", "live-stop"}:
                    self._interrupt()
                    self.companion.events = SocialEvents()
                    self.companion.cloud = None
                    self.companion.hint = "等待你入镜" if command == "live-start" else "相机已断开"
                    if command == "live-start":
                        self.camera.start(payload.get("name"))
                    else:
                        self.camera.close()
                    return jsonify(ok=True, companion=self.companion.status())
                if command == "live-share":
                    enabled = payload.get("enabled")
                    settings = self.settings()
                    if type(enabled) is not bool or (enabled and payload.get("destination") != self._destination(settings)):
                        abort(409, "模型配置已变化，请核对接收画面的模型后重新授权。")
                    self.camera.authorize(settings, enabled, payload.get("camera_session"))
                    actual, _ = self.camera.snapshot(self.settings())
                    self._interrupt(stop_motion=False)
                    if not enabled:
                        self.companion.cloud = None
                    return jsonify(ok=True, companion=self.companion.status(), vision_authorized=actual["vision_authorized"],
                                   camera_session=actual["camera_session"])
                if command in {"stop", "reset", "close"}:
                    self._interrupt(pause=True, stop_motion=False)
                    self.agent.cancel_all("simulation " + command)
                    self.pending = None
                    if command == "close":
                        self.camera.close()
                    self.world.call("reset" if command == "reset" else "pause")
                    if command in {"reset", "close"}:
                        self.agent.last_plan = None
                    if command == "close":
                        self.agent.turns.clear()
                        self.owner = self.session = None
                        self.agent.bind(None)
                    return jsonify(ok=True, companion=self.companion.status())
                if command == "confirm":
                    self._interrupt()
                    if not self.pending or payload.get("task_id") != self.pending:
                        abort(409, "这条仿真动作已经过期。")
                    task = self.agent.confirm(self.pending)
                    self.pending = None
                    return self._result(task)
                if command != "message":
                    abort(404)
                value = payload.get("text")
                if not isinstance(value, str) or not value.strip() or len(value) > 500:
                    abort(400, "请输入 1 到 500 个字的仿真指令。")
                self.pending = None
                cfg = self.settings()
                self.agent.bind(cfg)
                utterance = normalize_speech(value.strip(), agent_name=cfg.agent_name if cfg else "")
                self._interrupt(pause=utterance.emergency_stop)
                reply = self.companion.preference(utterance.normalized_text)
                if reply is not None:
                    self.agent.cancel_all("local companion preference")
                    if utterance.emergency_stop:
                        self.world.call("pause")
                    return jsonify(ok=True, reply=reply, pending=None, source="local", image_attached=False,
                                   actions=[], result=None, companion=self.companion.status())
                task = self.agent.submit_text(value.strip(), context={
                    "client_id": self.session, "source": "voice" if payload.get("source") == "voice" else "text",
                    "interrupt": True, "available_actions": lambda: [
                        {"id": a["id"], "name": a["name"], "description": a.get("description", "")}
                        for a in self.world.library.list() if a.get("compatible")],
                })
            # Do not hold the session gate while the model is thinking. Stop and
            # close invalidate late completions at the independent dispatch gate.
            deadline = time.monotonic() + 35
            while task["state"] in {"QUEUED", "THINKING", "DISPATCHING"}:
                if time.monotonic() >= deadline:
                    self.agent.cancel(task["task_id"])
                    abort(504, "仿真对话超时，本次请求已取消。")
                time.sleep(.04)
                task = self.agent.get_task(task["task_id"])
            with self.guard:
                self._require(owner)
                if seq != self.sequence:
                    return jsonify(ok=True, cancelled=True)
                return self._result(task)

        @bp.errorhandler(ValueError)
        @bp.errorhandler(RuntimeError)
        @bp.errorhandler(OSError)
        def bad_simulation(error):
            return jsonify(ok=False, error=str(error)), 409

        return bp
