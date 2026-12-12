"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

// Execute the shipped renderers with an in-memory DOM. No server or robot.
const sourceDir = path.join(__dirname, "../src/so101_human_follow");
const agentSource = fs.readFileSync(path.join(sourceDir, "static/agent-ui.js"), "utf8");
const appSource = fs.readFileSync(path.join(sourceDir, "static/app.js"), "utf8");
const agentInstrumented = agentSource.replace(/  init\(\);\s*\}\)\(\);\s*$/, `
  globalThis.ui = { actionMeta, motionFeedbackSummary, renderMotionStatus,
    setRemoteMotion(value) { remoteMotion = value; } };
})();`);
const appInstrumented = appSource.replace(/  pollStatus\(\);\s+window\.setInterval\(pollStatus, POLL_INTERVAL_MS\);/, `
  globalThis.ui = { renderBodyFeedback, renderCompanion, companionAttentionMessage };
`);

function fixture(controller = "agent", missing = []) {
  const elements = new Map(), calls = [], writes = [];
  function element(id) {
    if (missing.includes(id)) return null;
    if (!elements.has(id)) {
      const classes = new Set(), attributes = new Map();
      elements.set(id, {
        id, textContent: "", value: "", disabled: false, checked: false, open: false, hidden: false,
        className: "", title: "", dataset: {},
        classList: {
          add(...names) { names.forEach(name => classes.add(name)); },
          remove(...names) { names.forEach(name => classes.delete(name)); },
          toggle(name, value) {
            const on = value === undefined ? !classes.has(name) : Boolean(value);
            if (on) classes.add(name); else classes.delete(name);
            return on;
          },
          contains(name) { return classes.has(name); },
        },
        setAttribute(key, value) { attributes.set(key, value); },
        removeAttribute(key) { attributes.delete(key); },
        hasAttribute(key) { return attributes.has(key); },
        addEventListener() {}, dispatchEvent() {}, append() {}, replaceChildren() {},
        showModal() { this.open = true; }, close() { this.open = false; },
      });
    }
    return elements.get(id);
  }
  const context = {
    document: { getElementById: element, querySelectorAll: () => [],
      createElement: type => element(`created-${type}`), documentElement: { dataset: {} }, visibilityState: "visible" },
    window: { so101ControlClientId: "offline-social-ui-client", so101FollowerControl: { state: { operator: true } },
      addEventListener() {}, dispatchEvent() {}, setInterval() {}, clearInterval() {}, setTimeout() {}, clearTimeout() {} },
    localStorage: { getItem: () => null, setItem(key, value) { writes.push({ key, value }); } },
    sessionStorage: { setItem() {} }, crypto: { randomUUID: () => "offline-social-ui-client" },
    Headers, Event, AbortController, DOMException, performance, queueMicrotask, URL,
    MutationObserver: class { observe() {} },
    fetch(...args) { calls.push(args); throw new Error("Rendering must not send requests"); },
  };
  context.globalThis = context;
  vm.runInNewContext(controller === "agent" ? agentInstrumented : appInstrumented, context);
  return { ui: context.ui, element, calls, writes };
}

function feedback(state = "commanded") {
  return { state, per_joint: {
    "shoulder_lift.pos": { target: 12, measured: 1 },
    "wrist_flex.pos": { target: -4.5, measured: -.2 },
    "wrist_roll.pos": { target: 9, measured: 0 },
  }, stalled_joints: state === "stalled" ? ["wrist_flex.pos"] : [] };
}

function motion(state = "RUNNING", measuredState = "commanded") {
  return { name: "perform_social_skill:stretch + perform_social_skill:listen", state,
    active: state === "RUNNING", execution_feedback: feedback(measuredState), measured_excursion: {
      "shoulder_lift.pos": 6.25, "wrist_flex.pos": 1.25,
    } };
}

function companionState(measuredState = "commanded") {
  return { operator: true, robot_allowed: true, robot_connected: true, robot_state: "CONNECTED_DISARMED",
    preview_state: "RUNNING", camera_name: "icspring camera", camera: {},
    safe_range: { state: "IDLE" }, base_calibration: {}, agent_motion: motion("RUNNING", measuredState),
    companion: { enabled: true, autonomous: true, state: "responding", reason: "正在回应你。",
      head_visible: true, camera_ready: true, allow_unoccupied_idle: true,
      body_feedback: feedback(measuredState), gaze: { state: "centered", calibrated: true },
      social_motion: { active: true, decision_id: "offline-decision", next_in_s: 12, fault: null } } };
}

test("social action summaries preserve ordered skills and count without exposing tool names", () => {
  const f = fixture();
  const summary = f.ui.actionMeta({ actions: [
    { name: "open_gripper" },
    { name: "perform_social_skill", arguments: { skill: "stretch", count: 2 } },
    { name: "perform_social_skill", arguments: { skill: "acknowledge", count: 1 } },
  ] });
  assert.match(summary, /张开夹爪 → 舒展身体 2次并回位 → 点头回应 1次并回位/);
  assert.doesNotMatch(summary, /perform_social_skill/);
  assert.equal(f.calls.length, 0);
});

test("commanded goals are distinguished from measured movement across body and wrist axes", () => {
  const f = fixture();
  const pending = f.ui.motionFeedbackSummary(motion());
  assert.match(pending, /舒展身体 → 倾听姿势：已发送目标，等待实测响应/);
  assert.match(pending, /肩部 ID2：目标 12.00，实测 1.00/);
  assert.match(pending, /俯仰 ID4：目标 -4.50，实测 -0.20/);
  assert.match(pending, /末端 ID5：目标 9.00，实测 0.00/);
  assert.doesNotMatch(pending, /已经完成|已确认关节响应/);
  assert.match(f.ui.motionFeedbackSummary(motion("RUNNING", "moving")), /编码器已确认关节响应/);
});

test("measured excursion is separate, bounded to known axes, finite and in normalized units", () => {
  const f = fixture();
  const data = motion();
  data.measured_excursion["elbow_flex.pos"] = NaN;
  data.measured_excursion["gripper.pos"] = Infinity;
  data.measured_excursion["unknown"] = 500;
  const value = f.ui.motionFeedbackSummary(data);
  assert.match(value, /本轮最大实测位移（归一化单位）：肩部 ID2 6.25、俯仰 ID4 1.25/);
  assert.doesNotMatch(value, /NaN|Infinity|500|度|厘米/);
});

test("the real motion renderer displays feedback and keeps terminal excursion visible", () => {
  const f = fixture();
  f.ui.setRemoteMotion(motion());
  f.ui.renderMotionStatus();
  assert.equal(f.element("agentMotionFeedback").hidden, false);
  assert.match(f.element("agentMotionFeedback").textContent, /等待实测响应/);
  f.ui.setRemoteMotion({ ...motion("COMPLETE", "holding"), return_verified: true });
  f.ui.renderMotionStatus();
  assert.match(f.element("agentMotionFeedback").textContent, /最大实测位移/);
  f.ui.setRemoteMotion({ state: "IDLE", active: false });
  f.ui.renderMotionStatus();
  assert.equal(f.element("agentMotionFeedback").hidden, true);
  assert.equal(f.calls.length, 0);
});

test("legacy pages missing the feedback selector and ordinary motions remain usable", () => {
  const f = fixture("agent", ["agentMotionFeedback"]);
  f.ui.setRemoteMotion({ state: "COMPLETE", active: false, return_verified: false });
  assert.doesNotThrow(() => f.ui.renderMotionStatus());
  assert.equal(f.ui.motionFeedbackSummary(null), "");
  assert.equal(f.ui.motionFeedbackSummary({ state: "COMPLETE" }), "");
});

test("companion skill feedback reports all measured axes rather than only shoulders", () => {
  const f = fixture("app");
  f.ui.renderCompanion(companionState());
  assert.equal(f.element("companionBadge").textContent, "身体互动进行中");
  assert.match(f.element("companionBodyFeedback").textContent, /全身互动：已发送目标，等待实测位置变化/);
  assert.match(f.element("companionBodyFeedback").textContent, /俯仰 ID4：目标 -4.50，实测 -0.20/);
  assert.match(f.element("companionStatus").textContent, /语音|你说话或输入文字时会优先处理/);
  assert.equal(f.calls.length, 0);
});

test("a retained social fault overrides a generic face-following claim even after cancellation", () => {
  const f = fixture("app");
  const state = companionState();
  state.companion.social_motion = { active: false, fault: feedback("stalled") };
  state.companion.body_feedback = { state: "idle" };
  state.companion.state = "moving";
  state.agent_motion.active = false;
  f.ui.renderCompanion(state);
  assert.equal(f.element("companionBadge").textContent, "身体互动已暂停");
  assert.match(f.element("companionStatus").textContent, /身体互动已暂停并保持/);
  assert.match(f.element("companionBodyFeedback").textContent, /已暂停并保持/);
  assert.doesNotMatch(f.element("companionBodyFeedback").textContent, /未响应|ID4|目标|实测/);
  assert.equal(f.element("companionBodyFeedback").classList.contains("is-error"), false);
});

test("rendering skills preserves explicit scene and vision choices and sends no control request", () => {
  const f = fixture("app");
  f.element("agenticEnabled").checked = true;
  f.element("agenticVisionEnabled").checked = true;
  f.ui.renderCompanion(companionState("moving"));
  assert.equal(f.element("agenticEnabled").checked, true);
  assert.equal(f.element("agenticVisionEnabled").checked, true);
  assert.equal(f.calls.length, 0);
  assert.deepEqual(f.writes, []);
});

test("horizontal following wording leaves configured ID4 participation available to social skills", () => {
  const f = fixture("app");
  const state = companionState();
  state.companion.social_motion.active = false;
  state.companion.state = "moving";
  state.companion.reason = "";
  state.agent_motion.active = false;
  const value = f.ui.companionAttentionMessage(state);
  assert.match(value, /水平跟脸不使用腕部 ID4/);
  assert.match(value, /多轴互动技能可按配置使用它/);
});

test("the page explains local examples, camera requirements and mode-specific ID4 use", () => {
  const html = fs.readFileSync(path.join(sourceDir, "templates/index.html"), "utf8");
  assert.match(html, /全身打招呼、舒展一下、点头回应/);
  assert.match(html, /全身社交技能需要新鲜相机画面验证距离/);
  assert.match(html, /水平跟脸不使用腕部 ID4，有余量的多轴技能可按配置使用它/);
  assert.match(html, /id="agentMotionFeedback"[^>]*hidden/);
  assert.doesNotMatch(html, /对话动作无需摄像头；/);
});
