"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

// Execute production controllers with fake DOM, timers and transport only.
// No browser, local service, camera, serial port, or robot is touched.
const staticDir = path.join(__dirname, "../src/so101_human_follow/static");
const agentSource = fs.readFileSync(path.join(staticDir, "agent-ui.js"), "utf8");
const appSource = fs.readFileSync(path.join(staticDir, "app.js"), "utf8");
const agentInit = /  init\(\);\s*\}\)\(\);\s*$/;
assert.match(agentSource, agentInit);
const agentInstrumented = agentSource.replace(agentInit, `
  globalThis.ui = { bindEvents, openSettings, applyAgenticStatus, loadAgenticStatus,
    saveAgenticSettings, pollAgenticStatus, startAgenticPolling, renderAgenticStatus,
    applySettings, saveSettings, agenticDestination };
})();`);
const appInit = /  pollStatus\(\);\s+window\.setInterval\(pollStatus, POLL_INTERVAL_MS\);/;
assert.match(appSource, appInit);
const appInstrumented = appSource.replace(appInit, `
  globalThis.ui = { renderBodyFeedback, renderCompanion };
`);

const response = value => ({ ok: true, status: 200, json: async () => value });
const status = overrides => ({
  enabled: true, vision_enabled: false, backend: "langgraph", state: "waiting",
  behavior: "attend", reason_code: "reliable_scene", decision_id: "decision-7",
  model_configured: true, last_decision_age_s: 0.2,
  model_service: "https://model.example/v1", ...overrides,
});
function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}
async function flush() {
  for (let count = 0; count < 25; count += 1) await Promise.resolve();
}

function fixture({ controller = "agent", fetcher = async () => response(status()), missing = [] } = {}) {
  const elements = new Map(), timers = new Map(), intervals = new Map(), calls = [], writes = [];
  const windowListeners = new Map();
  let nextId = 0;
  function element(id) {
    if (missing.includes(id)) return null;
    if (!elements.has(id)) {
      const classes = new Set(), attrs = new Map(), listeners = new Map();
      elements.set(id, {
        id, value: "", textContent: "", disabled: false, checked: false, open: false,
        hidden: false, className: "", title: "", dataset: {},
        classList: {
          add(...names) { names.forEach(name => classes.add(name)); },
          remove(...names) { names.forEach(name => classes.delete(name)); },
          toggle(name, value) {
            const on = value === undefined ? !classes.has(name) : value;
            if (on) classes.add(name); else classes.delete(name);
            return on;
          },
          contains(name) { return classes.has(name); },
        },
        setAttribute(key, value) { attrs.set(key, value); },
        removeAttribute(key) { attrs.delete(key); },
        hasAttribute(key) { return attrs.has(key); },
        addEventListener(name, callback) {
          if (!listeners.has(name)) listeners.set(name, []);
          listeners.get(name).push(callback);
        },
        dispatchEvent(event) { for (const callback of listeners.get(event.type) || []) callback(event); },
        click() { if (!this.disabled) for (const callback of listeners.get("click") || []) callback({ target: this }); },
        append() {}, replaceChildren() {},
        showModal() { this.open = true; },
        close() { this.open = false; this.dispatchEvent(new Event("close")); },
      });
    }
    return elements.get(id);
  }
  const context = {
    document: { getElementById: element, createElement: type => element(`created-${type}`),
      querySelectorAll: () => [], visibilityState: "visible", documentElement: { dataset: {} } },
    window: {
      so101ControlClientId: "offline-agentic-client-0001",
      so101FollowerControl: { state: { operator: true } },
      addEventListener(name, callback) {
        if (!windowListeners.has(name)) windowListeners.set(name, []);
        windowListeners.get(name).push(callback);
      },
      dispatchEvent(event) { for (const callback of windowListeners.get(event.type) || []) callback(event); },
      setInterval(callback, duration) { intervals.set(++nextId, { callback, duration }); return nextId; },
      clearInterval(id) { intervals.delete(id); },
      setTimeout(callback, duration) { timers.set(++nextId, { callback, duration }); return nextId; },
      clearTimeout(id) { timers.delete(id); },
    },
    localStorage: { getItem: () => null, setItem(key, value) { writes.push({ key, value }); } },
    sessionStorage: { setItem() {} }, crypto: { randomUUID: () => "offline-agentic-client-0001" },
    Headers, Event, AbortController, DOMException, performance, queueMicrotask, URL,
    Option: class { constructor(label, value) { this.label = label; this.value = value; } },
    MutationObserver: class { observe() {} },
    fetch(url, options) { calls.push({ url, options }); return fetcher(url, options); },
  };
  context.globalThis = context;
  vm.runInNewContext(controller === "agent" ? agentInstrumented : appInstrumented, context,
    { filename: controller === "agent" ? "agent-ui.js" : "app.js" });
  return { ui: context.ui, element, context, calls, timers, intervals, writes };
}

test("scene polling is passive, authenticated, visible-only, and limited to one read per 2 seconds", async () => {
  const f = fixture();
  f.ui.startAgenticPolling();
  assert.equal(f.intervals.size, 1);
  const interval = [...f.intervals.values()][0];
  assert.equal(interval.duration, 2000);
  await interval.callback();
  assert.equal(f.calls.length, 0, "closed panels do not poll");
  f.element("companionWorkspaceDialog").open = true;
  await interval.callback();
  assert.equal(f.calls.length, 1);
  assert.equal(f.calls[0].url, "/api/agentic/status");
  assert.equal(f.calls[0].options.method, undefined);
  assert.equal(f.calls[0].options.credentials, "same-origin");
  assert.equal(f.calls[0].options.headers.get("X-Client-Id"), "offline-agentic-client-0001");
  assert.equal(f.calls[0].options.body, undefined);
  f.context.document.visibilityState = "hidden";
  await interval.callback();
  assert.equal(f.calls.length, 1);
  f.context.document.visibilityState = "visible";
  f.element("companionWorkspaceDialog").open = false;
  f.element("agentSettingsDialog").open = true;
  await interval.callback();
  assert.equal(f.calls.length, 2);
  assert.ok(f.calls.every(call => call.url === "/api/agentic/status"), "polling never calls a control lease or hardware API");
});

test("opening settings starts with consent off and controls locked until a trusted read", async () => {
  const read = deferred();
  const f = fixture({ fetcher: () => read.promise });
  f.element("agenticVisionEnabled").checked = true;
  f.ui.openSettings();
  assert.equal(f.element("agenticVisionEnabled").checked, false);
  assert.equal(f.element("agenticVisionEnabled").disabled, true);
  assert.equal(f.element("saveAgenticSettingsButton").disabled, true);
  read.resolve(response(status()));
  await flush();
  assert.equal(f.element("agenticEnabled").checked, true);
  assert.equal(f.element("agenticEnabled").disabled, false);
  assert.equal(f.element("agenticVisionEnabled").checked, false);
  assert.equal(f.element("saveAgenticSettingsButton").disabled, false);
  assert.deepEqual(f.writes, []);
});

test("vision requires a dedicated explicit apply and is never stored as a browser preference", async () => {
  let current = status();
  const f = fixture({ fetcher: async (url, options) => {
    if (options.method === "POST") current = status(JSON.parse(options.body));
    return response(current);
  } });
  f.ui.bindEvents();
  f.ui.applyAgenticStatus(current);
  f.element("agenticVisionEnabled").checked = true;
  f.element("agenticVisionEnabled").dispatchEvent(new Event("change"));
  assert.equal(f.calls.length, 0, "checking consent alone does not enable transport");
  assert.match(f.element("agenticSettingsStatus").textContent, /尚未应用/);
  f.element("saveAgenticSettingsButton").click();
  await flush();
  const posts = f.calls.filter(call => call.options.method === "POST");
  assert.equal(posts.length, 1);
  assert.equal(posts[0].url, "/api/agentic/settings");
  assert.deepEqual(JSON.parse(posts[0].options.body), { enabled: true, vision_enabled: true });
  assert.deepEqual(f.writes, []);
});

test("polls preserve unsaved consent choices and disabling the feature clears the draft consent", async () => {
  const f = fixture();
  f.ui.bindEvents();
  f.ui.applyAgenticStatus(status());
  f.element("agenticVisionEnabled").checked = true;
  f.element("agenticVisionEnabled").dispatchEvent(new Event("change"));
  await f.ui.loadAgenticStatus();
  assert.equal(f.element("agenticVisionEnabled").checked, true, "GET does not overwrite a user draft");
  f.element("agenticEnabled").checked = false;
  f.element("agenticEnabled").dispatchEvent(new Event("change"));
  assert.equal(f.element("agenticVisionEnabled").checked, false);
  assert.equal(f.element("agenticVisionEnabled").disabled, true);
  assert.equal(f.calls.filter(call => call.options.method === "POST").length, 0);
});

test("an older pending GET cannot overwrite a newer successful POST", async () => {
  const stale = deferred();
  const f = fixture({ fetcher: (url, options) => options.method === "POST"
    ? Promise.resolve(response(status({ enabled: false, vision_enabled: false }))) : stale.promise });
  f.ui.applyAgenticStatus(status());
  const oldRead = f.ui.loadAgenticStatus();
  f.element("agenticEnabled").checked = false;
  await f.ui.saveAgenticSettings();
  assert.equal(f.element("agenticEnabled").checked, false);
  stale.resolve(response(status({ enabled: true, vision_enabled: true })));
  await oldRead;
  assert.equal(f.element("agenticEnabled").checked, false);
  assert.equal(f.element("agenticVisionEnabled").checked, false);
});

test("an uncertain save clears the draft and recovers only from confirmed server state", async () => {
  const read = deferred();
  const f = fixture({ fetcher: (url, options) => options.method === "POST"
    ? Promise.reject(new Error("transport failure")) : read.promise });
  f.ui.bindEvents();
  f.ui.applyAgenticStatus(status({ vision_enabled: true }));
  f.element("agenticVisionEnabled").checked = false;
  f.element("agenticVisionEnabled").dispatchEvent(new Event("change"));
  await f.ui.saveAgenticSettings();
  assert.equal(f.element("agenticVisionEnabled").checked, false);
  assert.equal(f.element("saveAgenticSettingsButton").disabled, true);
  read.resolve(response(status({ vision_enabled: true })));
  await flush();
  assert.equal(f.element("agenticVisionEnabled").checked, true, "the authoritative read reports that revocation did not arrive");
  assert.equal(f.element("saveAgenticSettingsButton").disabled, false);
  assert.match(f.element("agenticSettingsStatus").textContent, /未能确认生效/);
});

test("read-only pages cannot save and recover when the existing controller reports ownership", async () => {
  const f = fixture();
  f.ui.bindEvents();
  f.context.window.so101FollowerControl.state.operator = false;
  await f.ui.loadAgenticStatus();
  assert.equal(f.element("agenticEnabled").disabled, true);
  assert.equal(f.element("saveAgenticSettingsButton").disabled, true);
  assert.match(f.element("agenticSettingsStatus").textContent, /关闭其他控制台/);
  await f.ui.saveAgenticSettings();
  assert.equal(f.calls.length, 1);
  f.context.window.so101FollowerControl.state.operator = true;
  f.context.window.dispatchEvent(new Event("so101:follower-state"));
  assert.equal(f.element("saveAgenticSettingsButton").disabled, false);
});

test("the destination comes from confirmed status and strips credentials, query and fragment", () => {
  const f = fixture();
  f.element("agentBaseUrlInput").value = "https://unsaved.example/v1";
  f.ui.applyAgenticStatus(status({ model_service: "https://user:password@model.example/v1?api_key=secret#token" }));
  assert.equal(f.ui.agenticDestination(), "https://model.example/v1");
  assert.doesNotMatch(f.element("agenticVisionDestination").textContent, /password|secret|token|unsaved/);
  f.ui.applyAgenticStatus(status({ model_service: { base_url: "javascript:alert(1)" } }));
  assert.equal(f.ui.agenticDestination(), "模型服务地址不可用");
});

test("saving API settings does not implicitly submit scene consent", async () => {
  const f = fixture({ fetcher: async url => response(url === "/api/agent/settings"
    ? { configured: true, settings: { agent_name: "妞妞", base_url: "https://new.example/v1", model: "robot-model" } }
    : status({ model_service: "https://new.example/v1" })) });
  f.element("agentNameInput").value = "妞妞";
  f.element("agentBaseUrlInput").value = "https://new.example/v1";
  f.element("agentModelInput").value = "robot-model";
  f.element("agentApiKeyInput").value = "temporary-secret";
  f.element("agenticVisionEnabled").checked = true;
  await f.ui.saveSettings({ preventDefault() {} });
  await flush();
  assert.equal(f.calls.filter(call => call.url === "/api/agentic/settings").length, 0);
  assert.ok(f.calls.some(call => call.url === "/api/agent/settings" && call.options.method === "POST"));
  assert.doesNotMatch(JSON.stringify(f.writes), /temporary-secret|vision_enabled/);
});

test("missing API Key explains disabled vision even after applying local-only settings", async () => {
  const f = fixture({ fetcher: async () => response(status({ model_configured: false })) });
  f.ui.bindEvents();
  f.ui.applyAgenticStatus(status({ model_configured: false }));
  assert.equal(f.element("agenticVisionEnabled").disabled, true);
  assert.match(f.element("agenticSettingsStatus").textContent, /未保存 API Key/);
  assert.match(f.element("agenticSettingsStatus").textContent, /底部.*保存设置/);
  await f.ui.saveAgenticSettings();
  await flush();
  assert.equal(f.element("agenticVisionEnabled").disabled, true);
  assert.match(f.element("agenticSettingsStatus").textContent, /未保存 API Key/,
    "an applied consent-off message must not hide the missing prerequisite");
  assert.ok(f.calls.filter(call => call.options.method === "POST")
    .every(call => JSON.parse(call.options.body).vision_enabled === false));
});

test("saving a model Key unlocks the visual choice without granting image consent", async () => {
  const f = fixture({ fetcher: async url => response(url === "/api/agent/settings"
    ? { configured: true, settings: { agent_name: "妞妞", base_url: "https://model.example/v1", model: "robot-model" } }
    : status({ model_configured: true })) });
  f.ui.applyAgenticStatus(status({ model_configured: false }));
  assert.equal(f.element("agenticVisionEnabled").disabled, true);
  f.element("agentNameInput").value = "妞妞";
  f.element("agentBaseUrlInput").value = "https://model.example/v1";
  f.element("agentModelInput").value = "robot-model";
  f.element("agentApiKeyInput").value = "offline-fixture-key";
  await f.ui.saveSettings({ preventDefault() {} });
  await flush();
  assert.equal(f.element("agenticVisionEnabled").disabled, false);
  assert.equal(f.element("agenticVisionEnabled").checked, false);
  assert.doesNotMatch(f.element("agenticSettingsStatus").textContent, /未保存 API Key/);
  assert.equal(f.calls.filter(call => call.url === "/api/agentic/settings").length, 0);
});

test("absent model configuration disables vision and malformed or timed-out status fails closed", async () => {
  const f = fixture({ fetcher: () => new Promise(() => {}) });
  f.ui.applyAgenticStatus(status({ model_configured: false }));
  assert.equal(f.element("agenticVisionEnabled").disabled, true);
  const pending = f.ui.loadAgenticStatus();
  const deadline = [...f.timers.values()].find(timer => timer.duration === 5000);
  assert.ok(deadline);
  deadline.callback();
  await pending;
  assert.equal(f.calls[0].options.signal.aborted, true);
  assert.equal(f.element("saveAgenticSettingsButton").disabled, true);
  assert.match(f.element("agenticSettingsStatus").textContent, /无法读取/);
  assert.throws(() => f.ui.applyAgenticStatus({ enabled: true }), /状态不完整/);
});

function companionState(bodyFeedback) {
  return {
    operator: true, robot_allowed: true, robot_connected: true, robot_state: "CONNECTED_DISARMED",
    preview_state: "RUNNING", camera_name: "icspring camera", camera: {},
    agent_motion: { active: false }, safe_range: { state: "IDLE" }, base_calibration: {},
    companion: { enabled: true, state: "moving", head_visible: true, camera_ready: true,
      body_feedback: bodyFeedback, gaze: { state: "centered", calibrated: true, calibrating: false } },
  };
}

test("body diagnostics distinguish sent commands, measured movement, holding and nonresponse", () => {
  const f = fixture({ controller: "app" });
  const feedback = { state: "commanded", reason_code: "awaiting_progress", per_joint: {
    "shoulder_lift.pos": { measured: 12, target: 23 },
  }, stalled_joints: [] };
  f.ui.renderBodyFeedback(companionState(feedback));
  assert.match(f.element("companionBodyFeedback").textContent, /等待实测位置变化/);
  assert.match(f.element("companionBodyFeedback").textContent, /肩部 ID2：目标 23.00，实测 12.00/);
  feedback.state = "moving";
  f.ui.renderBodyFeedback(companionState(feedback));
  assert.match(f.element("companionBodyFeedback").textContent, /实测肩肘正在响应/);
  feedback.state = "holding";
  f.ui.renderBodyFeedback(companionState(feedback));
  assert.match(f.element("companionBodyFeedback").textContent, /保持姿态/);
  feedback.state = "stalled";
  feedback.stalled_joints = ["shoulder_lift.pos"];
  f.ui.renderCompanion(companionState(feedback));
  assert.equal(f.element("companionBadge").textContent, "肩肘等待恢复");
  assert.match(f.element("companionStatus").textContent, /肩肘已暂停/);
  assert.equal(f.element("companionBodyFeedback").classList.contains("is-error"), false);
  assert.match(f.element("companionBodyFeedback").textContent, /暂停.*保持/);
  assert.doesNotMatch(f.element("companionBodyFeedback").textContent, /未响应|目标|实测/);
});

test("legacy pages missing the new selectors remain usable and start no extra polling", async () => {
  const missing = ["agenticEnabled", "agenticVisionEnabled", "saveAgenticSettingsButton", "companionBodyFeedback"];
  const f = fixture({ missing });
  f.ui.bindEvents();
  f.ui.startAgenticPolling();
  await f.ui.loadAgenticStatus();
  f.ui.renderAgenticStatus();
  assert.equal(f.intervals.size, 0);
  assert.equal(f.calls.length, 0);
  const app = fixture({ controller: "app", missing });
  assert.doesNotThrow(() => app.ui.renderCompanion(companionState(undefined)));
});

test("read-only companion guidance describes the available recovery path", () => {
  const f = fixture({ controller: "app" });
  const state = companionState({ state: "idle" });
  state.operator = false;
  f.ui.renderCompanion(state);
  assert.match(f.element("companionStatus").textContent, /关闭其他控制台标签页/);
  assert.match(f.element("companionStatus").textContent, /按钮会自动恢复/);
  assert.doesNotMatch(f.element("companionStatus").textContent, /请先取得/);
});

test("the page explains the data, saved destination and per-restart consent before applying", () => {
  const html = fs.readFileSync(path.join(staticDir, "../templates/index.html"), "utf8");
  assert.match(html, /相机画面可能包含你的人脸和周围环境/);
  assert.match(html, /每次后端重启后，此授权默认关闭/);
  assert.match(html, /id="agenticVisionEnabled"[^>]*disabled[^>]*aria-describedby="agenticVisionNotice agenticVisionDestination"/);
  assert.doesNotMatch(html.match(/<input id="agenticVisionEnabled"[^>]*>/)[0], /\bchecked\b/);
  assert.match(html, /id="saveAgenticSettingsButton"[^>]*type="button"/);
});
