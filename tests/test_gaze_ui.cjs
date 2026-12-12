"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

// Execute the actual controller with in-memory DOM, fetch and timers. These
// tests never open a browser, start a server, or access a serial device.
const source = fs.readFileSync(path.join(__dirname, "../src/so101_human_follow/static/app.js"), "utf8");
const startup = /  pollStatus\(\);\s+window\.setInterval\(pollStatus, POLL_INTERVAL_MS\);/;
assert.match(source, startup, "controller startup is present");
const instrumented = source.replace(startup, `
  globalThis.ui = { api, pollStatus, render, renderCompanion, renderCamera, toggleCompanion,
    requestGazeCalibration, getState: () => currentState };
`);

function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

const response = value => ({ ok: true, status: 200, json: async () => value });
const stalled = () => new Promise(() => {});

async function flush() {
  // Advance promises without a wall-clock sleep or invoking real timers.
  for (let count = 0; count < 20; count += 1) await Promise.resolve();
}

function fixture(fetchImplementation = async () => response(baseState())) {
  const elements = new Map(), timers = new Map(), calls = [];
  const windowListeners = new Map();
  let timerId = 0;
  function element(id) {
    if (!elements.has(id)) {
      const classes = new Set(), attrs = new Map(), listeners = new Map();
      elements.set(id, {
        id, value: "", defaultValue: "", textContent: "", disabled: false,
        checked: false, open: false, hidden: false, title: "", className: "",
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
        addEventListener(key, callback) {
          if (!listeners.has(key)) listeners.set(key, []);
          listeners.get(key).push(callback);
        },
        dispatchEvent(event) { for (const callback of listeners.get(event.type) || []) callback(event); },
        append() {}, replaceChildren() {},
        showModal() { this.open = true; },
        close() { this.open = false; this.dispatchEvent(new Event("close")); },
        click() { if (!this.disabled) for (const callback of listeners.get("click") || []) callback({ target: this }); },
      });
    }
    return elements.get(id);
  }
  const context = {
    document: { getElementById: element, createElement: type => element(`created-${type}`) },
    window: {
      dispatchEvent() {},
      addEventListener(name, callback) {
        if (!windowListeners.has(name)) windowListeners.set(name, []);
        windowListeners.get(name).push(callback);
      },
      setInterval() {}, clearInterval() {},
      setTimeout(callback, duration) {
        timers.set(++timerId, { callback, duration });
        return timerId;
      },
      clearTimeout(id) { timers.delete(id); },
    },
    sessionStorage: { setItem() {} }, crypto: { randomUUID: () => "offline-gaze-ui-client" },
    Headers, Event, AbortController, DOMException, performance, queueMicrotask,
    MutationObserver: class { observe() {} },
    fetch(url, options) {
      calls.push({ url, options });
      return fetchImplementation(url, options);
    },
  };
  context.globalThis = context;
  vm.runInNewContext(instrumented, context, { filename: "app.js" });
  return {
    ui: context.ui, element, timers, calls,
    dispatchWindow(name) {
      for (const callback of windowListeners.get(name) || []) callback(new Event(name));
    },
    expireRead() {
      const deadline = [...timers].find(([, value]) => value.duration === 5000);
      assert.ok(deadline, "a bounded status read has a deadline");
      const [id, { callback }] = deadline;
      timers.delete(id);
      callback();
    },
  };
}

function baseState() {
  return {
    operator: true, robot_allowed: true, robot_connected: true,
    robot_state: "CONNECTED_DISARMED", preview_state: "RUNNING",
    camera_name: "icspring camera", motion_epoch: 17,
    can_connect: false, can_disconnect: true, camera: {}, joints: [],
    release_pending: false, armed: false, teach_active: false, neutral_collecting: false,
    agent_motion: { active: false },
    safe_range: { state: "IDLE", profile_ready: true }, base_calibration: {},
    companion: {
      enabled: false, state: "off", reason: "陪伴模式已关闭。",
      camera_name: "icspring camera", camera_ready: true, head_visible: true,
      gaze: { state: "uncalibrated", calibrated: false, calibrating: false,
        preparing: false, can_calibrate: true, progress: 0 },
    },
  };
}

function recoverableBodyState() {
  const state = baseState();
  state.companion.enabled = true;
  state.companion.autonomous = true;
  state.companion.state = "moving";
  state.companion.gaze = { ...state.companion.gaze, calibrated: true, state: "centered" };
  state.companion.body_feedback = { state: "stalled", stalled_joints: ["shoulder_lift.pos"], per_joint: {} };
  state.companion.body_recovery = { state: "available", active: false, can_recover: true,
    reason: "会在原范围内做一次小幅往返检查。" };
  return state;
}

test("body alerts stay quiet across polls without clearing holds or starting recovery", () => {
  const state = recoverableBodyState();
  state.companion.body_feedback.per_joint = { "elbow_flex.pos": {
    measured: -2.75, target: -3.47, error: -0.72, waiting_s: 3, state: "stalled",
  } };
  state.companion.body_feedback.stalled_joints = ["elbow_flex.pos"];
  const evidence = JSON.stringify(state.companion.body_feedback);
  const f = fixture();
  for (let poll = 0; poll < 5; poll += 1) {
    f.ui.render(state);
    assert.match(f.element("companionBodyFeedback").textContent, /暂停|保持/);
    assert.doesNotMatch(f.element("companionBodyFeedback").textContent, /未响应|目标|实测|ID3|-3\.47/);
    assert.equal(f.element("companionBodyFeedback").classList.contains("is-error"), false);
    assert.equal(f.element("companionStatus").classList.contains("is-error"), false);
    assert.equal(f.element("companionBadge").textContent, "肩肘等待恢复");
    assert.equal(f.element("companionBodyRecoveryButton").hidden, false);
    assert.equal(JSON.stringify(state.companion.body_feedback), evidence);
  }
  assert.equal(f.calls.filter(call => call.options.method === "POST").length, 0);
});

test("failed background recovery keeps a neutral state and retains explicit request errors", async () => {
  const state = recoverableBodyState();
  state.companion.body_recovery = { state: "failed", active: false, can_recover: true,
    reason: "ID3 目标 -3.47，实测 -2.75，检查未通过。" };
  const f = fixture((url, options) => options.method === "POST"
    ? { ok: false, status: 409, json: async () => ({ error: "当前距离信息不可靠" }) } : response(state));
  f.ui.render(state);
  assert.match(f.element("companionBodyRecoveryStatus").textContent, /暂停|日志/);
  assert.doesNotMatch(f.element("companionBodyRecoveryStatus").textContent, /ID3|目标|实测/);
  assert.equal(f.element("companionBodyRecoveryStatus").classList.contains("is-error"), false);
  assert.match(state.companion.body_recovery.reason, /ID3/);
  f.element("companionBodyRecoveryButton").click();
  await flush();
  assert.match(f.element("companionBodyRecoveryStatus").textContent, /距离信息不可靠/);
  assert.equal(f.calls.filter(c => c.url === "/api/companion/body/recover").length, 1);
});

test("body recovery posts one explicit epoch request and keeps both STOP controls available", async () => {
  const state = recoverableBodyState(), post = deferred();
  const f = fixture((url, options) => options.method === "POST" ? post.promise : response(state));
  f.ui.render(state);
  assert.equal(f.element("companionBodyRecoveryButton").disabled, false);
  f.element("companionBodyRecoveryButton").click();
  await flush();
  f.element("companionBodyRecoveryButton").click();
  const calls = f.calls.filter(call => call.url === "/api/companion/body/recover");
  assert.equal(calls.length, 1);
  assert.deepEqual(JSON.parse(calls[0].options.body), { expected_epoch: state.motion_epoch });
  assert.equal(f.element("stopButton").disabled, false);
  assert.equal(f.element("companionDialogStopButton").disabled, false);
  post.resolve(response({ ok: true, message: "已排队" }));
  await flush();
  assert.match(f.element("companionBodyFeedback").textContent, /未跟上|保持/);
  assert.doesNotMatch(f.element("companionBodyFeedback").textContent, /恢复成功/);
});

test("body recovery respects backend eligibility, lease loss and running checks", () => {
  for (const update of [s => { s.operator = false; },
    s => { s.companion.body_recovery.can_recover = false; },
    s => { s.companion.body_recovery.active = true; },
    s => { s.companion.enabled = false; },
    s => { s.agent_motion = { active: true }; }]) {
    const state = recoverableBodyState(); update(state);
    const f = fixture(); f.ui.render(state);
    assert.equal(f.element("companionBodyRecoveryButton").disabled, true);
    f.element("companionBodyRecoveryButton").click();
    assert.equal(f.calls.filter(c => c.url === "/api/companion/body/recover").length, 0);
  }
});

test("STOP while a recovery POST is pending wins over its late response", async () => {
  let state = recoverableBodyState();
  const post = deferred();
  const f = fixture((url, options) => {
    if (url === "/api/companion/body/recover") return post.promise;
    if (url === "/api/disarm") {
      state = { ...state, motion_epoch: state.motion_epoch + 1,
        companion: { ...state.companion, enabled: false,
          body_recovery: { state: "cancelled", active: false, can_recover: false, reason: "已停止检查。" } } };
      return response({ ok: true });
    }
    return response(state);
  });
  f.ui.render(state);
  f.element("companionBodyRecoveryButton").click();
  await flush();
  f.element("companionDialogStopButton").click();
  await flush();
  post.resolve(response({ ok: true }));
  await flush();
  assert.equal(f.ui.getState().companion.enabled, false);
  assert.equal(f.element("companionBodyRecoveryButton").disabled, true);
  assert.equal(f.calls.filter(c => c.url === "/api/companion/body/recover").length, 1);
  assert.equal(f.calls.filter(c => c.url === "/api/disarm").length, 1);
});

test("rejected body recovery remains visible and is never automatically replayed", async () => {
  const state = recoverableBodyState();
  const f = fixture((url, options) => options.method === "POST"
    ? { ok: false, status: 409, json: async () => ({ error: "当前距离信息不可靠" }) } : response(state));
  f.ui.render(state); f.element("companionBodyRecoveryButton").click();
  await flush();
  await f.ui.pollStatus();
  assert.match(f.element("companionBodyRecoveryStatus").textContent, /距离信息不可靠/);
  assert.equal(f.calls.filter(c => c.url === "/api/companion/body/recover").length, 1);
});

test("a paced trajectory wait is visible without claiming a completed movement", () => {
  const state = recoverableBodyState();
  state.companion.body_feedback = { state: "commanded", per_joint: {}, stalled_joints: [] };
  state.companion.trajectory_feedback = { state: "waiting_feedback", waiting_reason: "endpoint_feedback" };
  const f = fixture(); f.ui.render(state);
  assert.match(f.element("companionBodyFeedback").textContent, /动作进度正在等待肩肘实测反馈/);
  state.companion.enabled = false;
  f.ui.render(state);
  assert.doesNotMatch(f.element("companionBodyFeedback").textContent, /动作进度正在等待/);
});

test("a stalled GET exits after its deadline even if fetch ignores abort", async () => {
  const f = fixture(stalled);
  const parent = new AbortController();
  const pending = f.ui.api("/api/status", { signal: parent.signal });
  assert.equal(f.calls.length, 1);
  f.expireRead();
  await assert.rejects(pending, error => error.code === "READ_TIMEOUT");
  assert.equal(f.calls.length, 1, "timing out must not resend a request");
  assert.equal(f.calls[0].options.signal.aborted, true);
  assert.equal(parent.signal.aborted, false);
  assert.equal(f.timers.size, 0);
});

test("the read deadline includes an unresponsive JSON body", async () => {
  const f = fixture(async () => ({ ok: true, json: stalled }));
  const pending = f.ui.api("/api/status");
  await flush();
  f.expireRead();
  await assert.rejects(pending, error => error.code === "READ_TIMEOUT");
  assert.equal(f.timers.size, 0);
});

test("parent cancellation remains immediate and releases its abort listener", async () => {
  const f = fixture(stalled);
  const parent = new AbortController();
  let listeners = 0;
  const add = parent.signal.addEventListener.bind(parent.signal);
  const remove = parent.signal.removeEventListener.bind(parent.signal);
  parent.signal.addEventListener = (...args) => { listeners += 1; return add(...args); };
  parent.signal.removeEventListener = (...args) => { listeners -= 1; return remove(...args); };
  const pending = f.ui.api("/api/status", { signal: parent.signal });
  parent.abort(new DOMException("Dialog closed", "AbortError"));
  await assert.rejects(pending, error => error.name === "AbortError" && error.code !== "READ_TIMEOUT");
  assert.equal(listeners, 0);
  assert.equal(f.timers.size, 0);
});

test("an already cancelled parent does not wait for the read deadline", async () => {
  const f = fixture(stalled);
  const parent = new AbortController();
  parent.abort(new DOMException("Already closed", "AbortError"));
  await assert.rejects(f.ui.api("/api/status", { signal: parent.signal }),
    error => error.name === "AbortError" && error.code !== "READ_TIMEOUT");
  assert.equal(f.timers.size, 0);
  assert.ok(f.calls.length <= 1, "parent cancellation cannot trigger a retry");
  if (f.calls.length) assert.equal(f.calls[0].options.signal.aborted, true);
});

test("a successful GET removes its timer and parent abort listener", async () => {
  const f = fixture(async () => response({ state: "waiting" }));
  const parent = new AbortController();
  const listeners = new Set();
  const add = parent.signal.addEventListener.bind(parent.signal);
  const remove = parent.signal.removeEventListener.bind(parent.signal);
  parent.signal.addEventListener = (name, callback, ...args) => {
    if (name === "abort") listeners.add(callback);
    return add(name, callback, ...args);
  };
  parent.signal.removeEventListener = (name, callback, ...args) => {
    if (name === "abort") listeners.delete(callback);
    return remove(name, callback, ...args);
  };
  assert.equal((await f.ui.api("/api/status", { signal: parent.signal })).state, "waiting");
  assert.equal(listeners.size, 0);
  assert.equal(f.timers.size, 0);
  parent.abort();
  assert.equal(f.calls[0].options.signal.aborted, false, "a completed request is detached from its parent");
});

test("hardware POST has no read deadline or automatic retry", async () => {
  const post = deferred();
  const f = fixture(() => post.promise);
  const parent = new AbortController();
  const pending = f.ui.api("/api/gaze/calibrate", {
    method: "POST", signal: parent.signal, body: JSON.stringify({ action: "start" }),
  });
  await flush();
  assert.equal(f.timers.size, 0);
  assert.equal(f.calls.length, 1);
  assert.equal(f.calls[0].options.signal, parent.signal);
  assert.equal(f.calls[0].options.method, "POST");
  post.resolve(response({ ok: true }));
  assert.equal((await pending).ok, true);
});

test("a status timeout frees polling and only a fresh read restores controls", async () => {
  const state = baseState();
  let healthy = false;
  const f = fixture(() => healthy ? response(state) : stalled());
  f.ui.render(state);
  assert.equal(f.element("gazeCalibrationStartButton").disabled, false);
  const first = f.ui.pollStatus();
  const duplicate = f.ui.pollStatus();
  assert.equal(f.calls.length, 1, "in-flight status reads are shared");
  f.expireRead();
  await Promise.all([first, duplicate]);
  assert.equal(f.element("gazeCalibrationStartButton").disabled, true);
  assert.match(f.element("globalMessage").textContent, /超时|中断/);
  f.ui.render(state);
  f.ui.renderCompanion(state);
  f.ui.renderCamera(state);
  assert.equal(f.element("gazeCalibrationStartButton").disabled, true,
    "rendering a stale snapshot must not unlock hardware controls");
  healthy = true;
  const refreshed = await f.ui.pollStatus();
  assert.equal(refreshed.operator, true);
  assert.equal(f.calls.length, 2);
  assert.equal(f.element("gazeCalibrationStartButton").disabled, false);
  assert.equal(f.timers.size, 0);
});

test("a late calibration POST cannot unlock controls after a status read timed out", async () => {
  const post = deferred();
  const state = baseState();
  let healthy = false;
  const f = fixture((url, options) => options.method === "POST"
    ? post.promise : healthy ? response(state) : stalled());
  f.ui.render(state);
  const command = f.ui.requestGazeCalibration("start");
  const read = f.ui.pollStatus();
  f.expireRead();
  await read;
  post.resolve(response({ companion: state.companion }));
  await flush();
  f.expireRead();
  await command;
  assert.equal(f.calls.filter(call => call.options.method === "POST").length, 1);
  for (const id of ["gazeCalibrationStartButton", "companionConnectButton", "companionToggleButton"])
    assert.equal(f.element(id).disabled, true, `${id} waits for a fresh status`);
  healthy = true;
  await f.ui.pollStatus();
  assert.equal(f.element("gazeCalibrationStartButton").disabled, false);
});

test("invalid JSON and incomplete status cannot restore controls", async () => {
  const state = baseState();
  const responses = [
    { ok: true, json: async () => { throw new SyntaxError("Invalid JSON"); } },
    response({ operator: true }),
    response(state),
  ];
  const f = fixture(() => responses.shift());
  f.ui.render(state);
  await f.ui.pollStatus();
  assert.equal(f.element("gazeCalibrationStartButton").disabled, true);
  assert.match(f.element("globalMessage").textContent, /Invalid JSON/);
  await f.ui.pollStatus();
  assert.equal(f.element("gazeCalibrationStartButton").disabled, true);
  assert.match(f.element("globalMessage").textContent, /状态不完整/);
  await f.ui.pollStatus();
  assert.equal(f.element("gazeCalibrationStartButton").disabled, false);
  assert.equal(f.timers.size, 0);
});

test("a timed-out status response arriving late cannot overwrite a recovered state", async () => {
  const delayed = deferred();
  const state = baseState();
  let count = 0;
  const f = fixture(() => ++count === 1 ? delayed.promise : response(state));
  f.ui.render(state);
  const oldRead = f.ui.pollStatus();
  f.expireRead();
  await oldRead;
  await f.ui.pollStatus();
  assert.equal(f.element("gazeCalibrationStartButton").disabled, false);
  const stale = baseState();
  stale.operator = false;
  stale.companion.gaze = { ...stale.companion.gaze, state: "waiting", phase: "waiting_face",
    calibrating: true, preparing: true, reason: "Old waiting response" };
  delayed.resolve(response(stale));
  await flush();
  assert.equal(f.ui.getState().operator, true);
  assert.equal(f.element("gazeCalibrationStartButton").disabled, false);
  assert.doesNotMatch(f.element("gazeCalibrationStatus").textContent, /Old waiting response/);
});

test("page leave still sends existing stop and camera cleanup after a status timeout", async () => {
  const state = baseState();
  let healthy = true;
  const f = fixture((url, options) => options.method === "POST"
    ? Promise.resolve(response({})) : healthy ? response(state) : stalled());
  await f.ui.pollStatus();
  assert.equal(f.ui.getState().operator, true);
  healthy = false;
  const pending = f.ui.pollStatus();
  f.expireRead();
  await pending;
  assert.equal(f.ui.getState().operator, false, "unknown current state disables ordinary actions");
  assert.equal(f.element("gazeCalibrationStartButton").disabled, true);
  assert.equal(f.calls.filter(call => call.options.method === "POST").length, 0);
  f.dispatchWindow("pagehide");
  await flush();
  const cleanup = f.calls.filter(call => call.options.method === "POST");
  assert.deepEqual(cleanup.map(call => call.url).sort(), ["/api/camera/disconnect", "/api/disarm"]);
  assert.ok(cleanup.every(call => call.options.keepalive === true));
  assert.equal(f.element("gazeCalibrationStartButton").disabled, true,
    "page-leave cleanup does not re-enable ordinary hardware actions");
});

test("a fresh read-only status clears ownership used for page-leave cleanup", async () => {
  let state = baseState();
  let healthy = true;
  const f = fixture((url, options) => options.method === "POST"
    ? Promise.resolve(response({})) : healthy ? response(state) : stalled());
  await f.ui.pollStatus();
  healthy = false;
  const pending = f.ui.pollStatus();
  f.expireRead();
  await pending;
  state = { ...baseState(), operator: false };
  healthy = true;
  await f.ui.pollStatus();
  assert.equal(f.ui.getState().operator, false);
  f.dispatchWindow("pagehide");
  f.dispatchWindow("beforeunload");
  await flush();
  assert.equal(f.calls.filter(call => call.options.method === "POST").length, 0,
    "confirmed loss of ownership must not use the old operator fallback");
});

test("preparation labels name the waiting stage while cancellation remains available", () => {
  const f = fixture();
  for (const [phase, label] of [
    ["waiting_robot", /等待机械臂/], ["waiting_camera", /等待相机/],
    ["waiting_face", /等待人脸/], ["waiting_pose", /等待姿态|调整姿态/],
    ["waiting_distance", /等待距离|调整距离/], ["waiting_motion", /等待.*操作|等待.*动作/],
    ["stabilizing", /正在采集|稳定采集/],
  ]) {
    const state = baseState();
    state.companion.gaze = {
      ...state.companion.gaze, state: "waiting", calibrating: true, preparing: true, phase,
      reason: `当前准备阶段：${phase}`, preparation_detail: `详细原因：${phase}`,
    };
    f.ui.render(state);
    assert.match(f.element("gazeCalibrationStartButton").textContent, label);
    assert.equal(f.element("gazeCalibrationStartButton").disabled, true);
    assert.equal(f.element("gazeCalibrationCancelButton").disabled, false);
    assert.equal(f.element("gazeCalibrationCancelButton").hidden, false);
    assert.match(f.element("gazeCalibrationStatus").textContent, new RegExp(phase));
    assert.equal(f.element("gazeCalibrationLastErrorDetails").hidden, false);
    assert.match(f.element("gazeCalibrationLastError").textContent, /详细原因/);
    assert.equal(f.element("companionToggleButton").disabled, true);
  }
  assert.equal(f.calls.length, 0, "rendering a wait reason cannot issue motion requests");
});

test("a transient frame wait preserves calibration progress without restarting or sending commands", () => {
  const f = fixture();
  const state = baseState();
  state.companion.gaze = {
    ...state.companion.gaze, state: "calibrating", phase: "waiting_frame",
    calibrating: true, preparing: false, progress: 0.35,
    reason: "正在保持当前位置，等待新画面后继续本次标定。",
    face_ready: false, face_reason: "人脸画面更新较慢，等待新画面。",
  };
  f.ui.render(state);
  assert.match(f.element("gazeCalibrationBadge").textContent, /保持位置.*等待新画面/);
  assert.match(f.element("gazeCalibrationStartButton").textContent, /等待新画面/);
  assert.equal(f.element("gazeCalibrationStartButton").disabled, true);
  assert.equal(f.element("gazeCalibrationCancelButton").disabled, false);
  assert.equal(f.element("gazeCalibrationProgress").hidden, false);
  assert.equal(f.element("gazeCalibrationProgress").value, 35);
  assert.match(f.element("gazeCalibrationStatus").textContent, /继续本次标定/);
  assert.equal(f.element("companionToggleButton").disabled, true);
  assert.equal(f.calls.length, 0);
});

test("waiting for a slow motor preserves progress and lets the operator cancel without retrying", () => {
  const f = fixture();
  const state = baseState();
  state.companion.gaze = {
    ...state.companion.gaze, state: "calibrating", phase: "waiting_feedback",
    calibrating: true, preparing: false, progress: 0.15,
    face_ready: true, reason: "等待底座反馈跟上，保持已发送的探测目标。",
  };
  f.ui.render(state);
  assert.match(f.element("gazeCalibrationBadge").textContent, /等待舵机反馈/);
  assert.match(f.element("gazeCalibrationStartButton").textContent, /等待舵机跟上/);
  assert.equal(f.element("gazeCalibrationStartButton").disabled, true);
  assert.equal(f.element("gazeCalibrationCancelButton").disabled, false);
  assert.equal(f.element("gazeCalibrationProgress").value, 15);
  assert.equal(f.element("gazeCalibrationProgress").hidden, false);
  assert.match(f.element("gazeFaceStatus").textContent, /已识别人脸/);
  assert.match(f.element("gazeCalibrationStatus").textContent, /等待底座反馈/);
  assert.equal(f.element("companionToggleButton").disabled, true);
  assert.equal(f.calls.length, 0);
});

test("measured settling shows sampling and retains cancellation without restarting calibration", () => {
  const f = fixture();
  const state = baseState();
  state.companion.gaze = {
    ...state.companion.gaze, state: "calibrating", phase: "sampling_measured",
    calibrating: true, preparing: false, progress: 0.15,
    face_ready: true, reason: "正在确认实测位置稳定并采集标定数据。",
  };
  f.ui.render(state);
  assert.match(f.element("gazeCalibrationBadge").textContent, /采集标定数据/);
  assert.match(f.element("gazeCalibrationStartButton").textContent, /采集实测位置/);
  assert.equal(f.element("gazeCalibrationStartButton").disabled, true);
  assert.equal(f.element("gazeCalibrationCancelButton").disabled, false);
  assert.equal(f.element("gazeCalibrationProgress").value, 15);
  assert.equal(f.element("gazeCalibrationProgress").hidden, false);
  assert.match(f.element("gazeCalibrationStatus").textContent, /实测位置稳定/);
  assert.equal(f.element("companionToggleButton").disabled, true);
  assert.equal(f.calls.length, 0);
});

test("horizontal setup requests only the horizontal mode and exposes a real rejection", async () => {
  const state = baseState();
  const f = fixture((url, options) => options.method === "POST" ? response({}) : response(state));
  await f.ui.pollStatus();
  await f.ui.requestGazeCalibration("start");
  const request = f.calls.find(call => call.url === "/api/gaze/calibrate");
  assert.equal(JSON.parse(request.options.body).mode, "horizontal");
  state.companion.gaze = { ...state.companion.gaze, mode: "horizontal", stage: "return_yaw",
    state: "fault", phase: "aborted", reason: "左右回程画面不一致，已保持。" };
  f.ui.render(state);
  assert.match(f.element("gazeCalibrationStatus").textContent, /左右回程画面不一致/);
  assert.doesNotMatch(f.element("gazeCalibrationStatus").textContent, /上次未完成，可以重试/);
});

test("horizontal setup describes three yaw stages and never claims vertical centering", () => {
  const f = fixture();
  const state = baseState();
  state.companion.gaze = { ...state.companion.gaze, mode: "horizontal", stage: "return_yaw",
    state: "calibrating", phase: "return_yaw", calibrating: true, progress: 0.75,
    reason: "正在验证左右方向。", error: [0.12, 0.25] };
  f.ui.render(state);
  assert.match(f.element("gazeCalibrationStatus").textContent, /3\/3.*验证左右回程/);
  assert.match(f.element("gazeCenterError").textContent, /左右偏差/);
  assert.doesNotMatch(f.element("gazeCenterError").textContent, /垂直/);
  assert.equal(f.element("gazeCalibrationCancelButton").disabled, false);
  assert.equal(f.calls.length, 0);
});

test("a recognized face stays visible as recognized while distance clearance is pending", () => {
  const f = fixture();
  const state = baseState();
  state.companion.gaze = {
    ...state.companion.gaze, state: "waiting", phase: "waiting_distance",
    calibrating: true, preparing: true, face_ready: true, face_reason: "",
    reason: "离镜头稍远一点。",
    preparation_detail: "手部占画面较大，等待镜头距离检查恢复正常。",
    capture_age_s: 0.08, processing_latency_s: 0.06,
  };
  f.ui.render(state);
  assert.match(f.element("gazeFaceStatus").textContent, /已识别人脸/);
  assert.match(f.element("gazeCalibrationStartButton").textContent, /等待距离|调整距离/);
  assert.equal(f.element("gazeCalibrationCancelButton").disabled, false);
  assert.equal(f.element("gazeCalibrationCancelButton").hidden, false);
  assert.equal(f.element("companionToggleButton").disabled, true);
  assert.equal(f.calls.length, 0, "face feedback cannot initiate motion");
});

test("the displayed frame age uses capture age rather than a low result-publication age", () => {
  const f = fixture();
  const state = baseState();
  state.frame_age_s = 0.01;
  state.companion.gaze = {
    ...state.companion.gaze, face_ready: false, face_reason: "等待新的人脸画面。",
    capture_age_s: 0.32, processing_latency_s: 0.28,
  };
  f.ui.render(state);
  assert.match(f.element("frameAge").textContent, /320\s?ms/);
  assert.doesNotMatch(f.element("frameAge").textContent, /\b10\s?ms/);
  assert.match(f.element("frameAge").title, /280\s?ms/);
  state.companion.gaze.capture_age_s = 0;
  f.ui.render(state);
  assert.match(f.element("frameAge").textContent, /\b0\s?ms/,
    "a valid zero capture age must not fall back to the publication clock");
  state.companion.gaze.capture_age_s = null;
  f.ui.render(state);
  assert.match(f.element("frameAge").textContent, /—/,
    "an explicitly unavailable capture timestamp must not look fresh");
  delete state.companion.gaze.capture_age_s;
  f.ui.render(state);
  assert.match(f.element("frameAge").textContent, /\b10\s?ms/,
    "older backends without a capture age retain the legacy display");
  assert.equal(f.calls.length, 0);
});

test("an unready face displays its concrete reason independently of the preparation button", () => {
  const f = fixture();
  const state = baseState();
  const reason = "已看到人脸，等待人脸复核通过。";
  state.companion.gaze = {
    ...state.companion.gaze, state: "waiting", phase: "waiting_face",
    calibrating: true, preparing: true, face_ready: false, face_reason: reason,
    reason: "等你看向镜头，看到脸后会自动采集。",
    preparation_detail: reason, capture_age_s: 0.06, processing_latency_s: 0.04,
  };
  f.ui.render(state);
  assert.equal(f.element("gazeFaceStatus").textContent, reason);
  assert.match(f.element("gazeCalibrationStartButton").textContent, /等待人脸/);
  assert.equal(f.element("gazeCalibrationCancelButton").disabled, false);
  assert.equal(f.calls.length, 0);
});

test("a preparation timeout is retryable without silently starting companion motion", async () => {
  const f = fixture();
  const state = baseState();
  state.companion.gaze = {
    ...state.companion.gaze, state: "fault", phase: "preparation_timeout",
    reason: "等待人脸超时，本次等待已结束。", preparing: false, calibrating: false,
    diagnostics: { fault_code: "preparation_timeout" },
  };
  f.ui.render(state);
  assert.equal(f.element("gazeCalibrationStartButton").disabled, false);
  assert.match(f.element("gazeCalibrationStartButton").textContent, /重试/);
  assert.equal(f.element("gazeCalibrationCancelButton").hidden, true);
  assert.equal(f.element("companionToggleButton").disabled, true);
  assert.match(f.element("gazeCalibrationLastError").textContent, /等待人脸超时/);
  await f.ui.toggleCompanion();
  assert.equal(f.calls.length, 0);
});

test("an explicit start remains available before the face and devices are ready", async () => {
  const state = baseState();
  state.robot_connected = false;
  state.robot_state = "DISCONNECTED";
  state.can_connect = true;
  state.can_disconnect = false;
  state.preview_state = "STOPPED";
  state.companion.camera_ready = false;
  state.companion.head_visible = false;
  state.companion.gaze.can_calibrate = false;
  state.companion.gaze.calibration_block_reason = "请先连接设备，并等人脸进入画面。";
  const f = fixture((url, options) => {
    if (options.method === "POST") {
      state.companion.gaze = { ...state.companion.gaze, state: "waiting", phase: "waiting_robot",
        calibrating: true, preparing: true, reason: "先在上方连接机械臂。" };
      return response({ companion: state.companion });
    }
    return response(state);
  });
  f.ui.render(state);
  assert.equal(f.element("gazeCalibrationStartButton").disabled, false);
  await f.ui.requestGazeCalibration("start");
  const posts = f.calls.filter(call => call.options.method === "POST");
  assert.equal(posts.length, 1);
  assert.equal(posts[0].url, "/api/gaze/calibrate");
  assert.deepEqual(JSON.parse(posts[0].options.body), { action: "start", mode: "horizontal", expected_epoch: 17, confirmation: "123" });
  assert.equal(f.element("companionConnectButton").disabled, false);
  assert.equal(f.element("cameraConnectButton").disabled, false);
  assert.equal(f.element("gazeCalibrationCancelButton").disabled, false);
});

test("completed setup remains stopped until the operator clicks the actual start button", () => {
  const f = fixture();
  const state = baseState();
  state.companion.gaze = { ...state.companion.gaze, mode: "horizontal", state: "ready",
    calibrated: true, reason: "水平人脸跟随标定完成，可以开启陪伴。" };
  state.companion.allow_unoccupied_idle = true;
  f.ui.render(state);
  assert.equal(f.element("companionBadge").textContent, "尚未开始跟脸");
  assert.equal(f.element("companionToggleButton").textContent, "开始主动陪伴");
  assert.equal(f.element("companionToggleButton").disabled, false);
  assert.equal(f.element("companionEnterButton").textContent, "开启主动陪伴");
  assert.match(f.element("gazeCalibrationStatus").textContent, /还没有开始.*开始主动陪伴/);
  assert.match(f.element("companionStatus").textContent, /尚未开始.*开始主动陪伴/);
  assert.equal(f.element("companionUnoccupied").checked, false,
    "a saved backend search preference cannot opt the operator in before starting");
  assert.equal(f.calls.length, 0, "rendering setup success cannot start motors or connect devices");
});

test("active companionship describes following and only the search permission actually in use", () => {
  const f = fixture();
  const state = baseState();
  state.companion.enabled = true;
  state.companion.state = "moving";
  state.companion.gaze = { ...state.companion.gaze, mode: "horizontal", state: "centered", calibrated: true };
  f.ui.render(state);
  assert.equal(f.element("companionToggleButton").textContent, "暂停主动陪伴");
  assert.equal(f.element("companionBadge").textContent, "正在看着你");
  assert.match(f.element("companionStatus").textContent, /留在原位等你/);
  assert.doesNotMatch(f.element("companionStatus").textContent, /小幅左右找你/);
  state.companion.allow_unoccupied_idle = true;
  state.companion.gaze.state = "tracking";
  f.ui.render(state);
  assert.equal(f.element("companionBadge").textContent, "正在跟着你");
  assert.match(f.element("companionStatus").textContent, /小幅左右找你/);
  assert.doesNotMatch(f.element("companionStatus").textContent, /上下/);
  assert.equal(f.calls.length, 0);
});

test("conversation motion explains resuming face following without hiding a safety pause", () => {
  const f = fixture();
  const state = baseState();
  state.companion.enabled = true;
  state.companion.state = "waiting_motion";
  state.companion.gaze.calibrated = true;
  state.agent_motion.active = true;
  f.ui.render(state);
  assert.match(f.element("companionStatus").textContent, /互动动作结束后.*继续看着你/);
  state.companion.state = "too_close";
  state.companion.reason = "距离镜头过近，已暂停跟随。";
  f.ui.render(state);
  assert.equal(f.element("companionStatus").textContent, state.companion.reason);
  assert.match(f.element("companionBadge").textContent, /距离过近/);
  assert.equal(f.calls.length, 0);
});

test("target observation explains the real hold before companionship or conversation wording", () => {
  const f = fixture();
  const state = baseState();
  state.companion.enabled = true;
  state.companion.state = "observing_target";
  state.companion.reason = "正在观察人脸变化，保持当前目标，暂不追加纠偏。";
  state.companion.gaze = { ...state.companion.gaze, mode: "horizontal", state: "holding",
    calibrated: true, reason: state.companion.reason, diagnostics: { fault_code: "" } };
  state.agent_motion.active = true;
  f.ui.render(state);
  assert.equal(f.element("companionStatus").textContent, state.companion.reason);
  assert.equal(f.element("companionBadge").textContent, "正在观察人脸");
  assert.equal(f.element("companionToggleButton").textContent, "暂停主动陪伴");
  assert.equal(f.element("companionToggleButton").disabled, false, "manual pause remains available");
  assert.doesNotMatch(f.element("companionStatus").textContent, /随你的脸左右转动|动作结束后.*继续/);
  state.companion.gaze.diagnostics.fault_code = "target_observation_unresolved";
  state.companion.gaze.reason = "1 秒内未能确认人脸与镜头的相对移动，已保持；请暂停后手动重新开始跟脸。";
  f.ui.render(state);
  assert.equal(f.element("companionBadge").textContent, "正在观察人脸");
  assert.match(f.element("companionStatus").textContent, /继续观察.*反馈可靠后恢复/);
  assert.doesNotMatch(f.element("companionStatus").textContent, /手动|重新开始/);
  assert.equal(f.calls.length, 0, "rendering a hold must not retry, stop, or reset motion");
});

test("explicit holding shows its cause while a normal inter-frame gaze hold keeps stable attention text", () => {
  const f = fixture();
  const state = baseState();
  state.companion.enabled = true;
  state.companion.state = "moving";
  state.companion.gaze = { ...state.companion.gaze, mode: "horizontal", state: "holding",
    calibrated: true, reason: "等待新的人脸画面。", diagnostics: { fault_code: "" } };
  f.ui.render(state);
  assert.match(f.element("companionStatus").textContent, /随你的脸左右转动/);
  assert.equal(f.element("companionBadge").textContent, "正在跟着你");
  state.companion.state = "holding";
  state.companion.reason = "控制检查尚未通过，保持当前位置。";
  f.ui.render(state);
  assert.equal(f.element("companionStatus").textContent, state.companion.reason);
  assert.equal(f.element("companionBadge").textContent, "跟脸暂时暂停");
  assert.equal(f.calls.length, 0);
});

test("a soft fault preserves setup but shows the stopped reason rather than a ready-to-follow claim", () => {
  const f = fixture();
  const state = baseState();
  state.companion.state = "gaze_required";
  state.companion.reason = "陪伴动作已停止：关节实测位置持续未响应。标定已保留；调整目标或起始姿态后手动重新开启。";
  state.companion.gaze = { ...state.companion.gaze, mode: "horizontal", state: "holding", calibrated: true,
    reason: "水平注视标定已保留，可以手动重新开启陪伴。", diagnostics: { fault_code: "stalled" } };
  f.ui.render(state);
  assert.equal(f.element("companionStatus").textContent, state.companion.reason);
  assert.equal(f.element("companionBadge").textContent, "跟脸已停止");
  assert.equal(f.element("companionToggleButton").textContent, "开始主动陪伴");
  assert.equal(f.calls.length, 0, "preserved setup cannot automatically restart a stopped session");
});

test("the real click listener posts one companion start after a fresh ready status", async () => {
  const state = baseState();
  state.companion.gaze = { ...state.companion.gaze, mode: "horizontal", state: "ready", calibrated: true };
  const f = fixture((url, options) => {
    if (url === "/api/companion") {
      state.companion.enabled = JSON.parse(options.body).enabled;
      state.companion.state = state.companion.enabled ? "moving" : "off";
      return response({ ok: true });
    }
    return response(state);
  });
  f.element("companionWorkspaceDialog").open = true;
  await f.ui.pollStatus();
  assert.equal(f.element("companionToggleButton").disabled, false);
  f.element("companionToggleButton").click();
  await flush();
  await flush();
  const starts = f.calls.filter(call => call.url === "/api/companion");
  assert.equal(starts.length, 1);
  assert.deepEqual(JSON.parse(starts[0].options.body), {
    enabled: true, allow_unoccupied_idle: false, allow_vertical_search: false, autonomous: true, expected_epoch: 17,
  });
  assert.equal(f.calls.filter(call => call.url === "/api/camera/connect").length, 0);
  assert.equal(f.element("companionToggleButton").textContent, "暂停主动陪伴");
  assert.equal(f.element("companionBadge").textContent, "正在跟着你");
});

test("the real start click connects a stopped camera and waits for a ready frame before posting", async () => {
  const state = baseState();
  state.preview_state = "STOPPED";
  state.companion.camera_ready = false;
  state.companion.gaze = { ...state.companion.gaze, mode: "horizontal", state: "ready", calibrated: true };
  const f = fixture((url, options) => {
    if (url === "/api/camera/connect") {
      state.preview_state = "STARTING";
      return response({ preview_state: state.preview_state, camera_name: "icspring camera", camera_session: 3 });
    }
    if (url === "/api/companion") {
      state.companion.enabled = true;
      state.companion.state = "moving";
      return response({ ok: true });
    }
    return response(state);
  });
  f.element("companionWorkspaceDialog").open = true;
  await f.ui.pollStatus();
  f.element("companionToggleButton").click();
  await flush();
  await flush();
  assert.equal(f.calls.filter(call => call.url === "/api/camera/connect").length, 1);
  assert.equal(f.calls.filter(call => call.url === "/api/companion").length, 0);
  assert.match(f.element("companionStatus").textContent, /正在准备相机/);
  state.preview_state = "RUNNING";
  state.companion.camera_ready = true;
  const wait = [...f.timers].find(([, value]) => value.duration === 500);
  assert.ok(wait, "the start request waits for the next frame status");
  f.timers.delete(wait[0]);
  wait[1].callback();
  await flush();
  await flush();
  assert.equal(f.calls.filter(call => call.url === "/api/companion").length, 1);
  assert.equal(f.element("companionToggleButton").textContent, "暂停主动陪伴");
});

test("an epoch change cancels the actual start click visibly and never posts a stale start", async () => {
  const state = baseState();
  state.companion.gaze = { ...state.companion.gaze, mode: "horizontal", state: "ready", calibrated: true };
  const nextStatus = deferred();
  let reads = 0;
  const f = fixture(url => url === "/api/status" && ++reads > 1 ? nextStatus.promise : response(state));
  f.element("companionWorkspaceDialog").open = true;
  await f.ui.pollStatus();
  f.element("companionToggleButton").click();
  await flush();
  nextStatus.resolve(response({ ...state, motion_epoch: 18 }));
  await flush();
  assert.equal(f.calls.filter(call => call.url === "/api/companion").length, 0);
  assert.equal(f.element("companionToggleButton").textContent, "开始主动陪伴");
  assert.match(f.element("companionStatus").textContent, /控制状态.*更新.*启动.*取消/);
  assert.match(f.element("companionStatus").textContent, /重新点击/);
});

test("an explicit stop cancels a pending camera wait and cannot leak a companion start", async () => {
  const state = baseState();
  state.companion.camera_ready = false;
  state.companion.gaze = { ...state.companion.gaze, mode: "horizontal", state: "ready", calibrated: true };
  const pendingStatus = deferred();
  let reads = 0;
  const f = fixture((url) => {
    if (url === "/api/disarm") {
      state.motion_epoch += 1;
      return response({ message: "已停止机械臂动作并保持扭矩" });
    }
    if (url === "/api/status" && ++reads === 2) return pendingStatus.promise;
    return response(state);
  });
  f.element("companionWorkspaceDialog").open = true;
  await f.ui.pollStatus();
  f.element("companionToggleButton").click();
  await flush();
  assert.equal(f.element("stopButton").disabled, false);
  f.element("stopButton").click();
  await flush();
  assert.equal(f.calls.filter(call => call.url === "/api/disarm").length, 1);
  pendingStatus.resolve(response(state));
  await flush();
  await flush();
  assert.equal(f.calls.filter(call => call.url === "/api/companion").length, 0);
  assert.equal(f.element("companionToggleButton").textContent, "开始主动陪伴");
  assert.match(f.element("companionStatus").textContent, /取消本次跟脸启动/);
  assert.equal(state.companion.enabled, false);
});

test("a rejected real start click exposes the backend reason without automatically trying again", async () => {
  const state = baseState();
  state.companion.gaze = { ...state.companion.gaze, mode: "horizontal", state: "ready", calibrated: true };
  const reason = "当前操作尚未结束，请结束动作后重新开启陪伴。";
  const f = fixture((url) => url === "/api/companion"
    ? { ok: false, status: 409, json: async () => ({ error: reason }) }
    : response(state));
  f.element("companionWorkspaceDialog").open = true;
  await f.ui.pollStatus();
  f.element("companionToggleButton").click();
  await flush();
  await flush();
  assert.equal(f.calls.filter(call => call.url === "/api/companion").length, 1);
  assert.equal(f.element("companionStatus").textContent, reason);
  assert.equal(f.element("companionToggleButton").textContent, "开始主动陪伴");
  assert.equal(state.companion.enabled, false);
});

test("explicit active-companion entry starts once when devices and saved setup are ready", async () => {
  const state = baseState();
  state.companion.gaze = { ...state.companion.gaze, state: "ready", calibrated: true };
  const f = fixture((url, options) => {
    if (url === "/api/companion") {
      state.companion.enabled = true;
      state.companion.autonomous = JSON.parse(options.body).autonomous;
      state.companion.state = "moving";
    }
    return response(state);
  });
  await f.ui.pollStatus();
  f.element("companionEnterButton").click();
  await flush(); await flush();
  const starts = f.calls.filter(call => call.url === "/api/companion");
  assert.equal(starts.length, 1);
  assert.equal(JSON.parse(starts[0].options.body).autonomous, true);
  assert.equal(JSON.parse(starts[0].options.body).allow_unoccupied_idle, true);
  for (let i = 0; i < 3; i++) await f.ui.pollStatus();
  await flush();
  assert.equal(f.calls.filter(call => call.url === "/api/companion").length, 1);
  state.companion.enabled = false;
  state.companion.state = "off";
  await f.ui.pollStatus(); await flush();
  assert.equal(f.calls.filter(call => call.url === "/api/companion").length, 1, "later off snapshots never replay the entry request");
});

test("entry waits for user-connected devices and completed setup without opening hardware", async () => {
  const state = baseState();
  state.robot_connected = false;
  state.robot_state = "DISCONNECTED";
  state.preview_state = "STOPPED";
  state.companion.camera_ready = false;
  const f = fixture(async (url, options) => {
    if (url === "/api/companion") state.companion.enabled = JSON.parse(options.body).enabled;
    return response(state);
  });
  await f.ui.pollStatus();
  f.element("companionEnterButton").click();
  await flush();
  assert.equal(f.calls.filter(call => call.options.method === "POST").length, 0);
  assert.match(f.element("companionStatus").textContent, /连接机械臂和相机/);
  state.robot_connected = true;
  state.robot_state = "CONNECTED_DISARMED";
  state.preview_state = "RUNNING";
  state.companion.camera_ready = true;
  state.motion_epoch += 2; // User connection and calibration legitimately update the epoch.
  state.companion.gaze = { ...state.companion.gaze, state: "ready", calibrated: true };
  await f.ui.pollStatus(); await flush(); await flush();
  const starts = f.calls.filter(call => call.url === "/api/companion");
  assert.equal(starts.length, 1);
  assert.equal(JSON.parse(starts[0].options.body).expected_epoch, 19);
  assert.equal(f.calls.filter(call => call.url === "/api/connect" || call.url === "/api/camera/connect" || call.url === "/api/gaze/calibrate").length, 0);
});

test("STOP before readiness cancels entry intent even if calibration later succeeds", async () => {
  const state = baseState();
  const f = fixture(async url => {
    if (url === "/api/disarm") state.motion_epoch += 1;
    return response(state);
  });
  await f.ui.pollStatus();
  f.element("companionEnterButton").click();
  f.element("stopButton").disabled = false;
  f.element("stopButton").click();
  await flush(); await flush();
  state.companion.gaze = { ...state.companion.gaze, state: "ready", calibrated: true };
  await f.ui.pollStatus(); await flush();
  assert.equal(f.calls.filter(call => call.url === "/api/companion").length, 0);
});

test("fault, lease loss and workspace close permanently cancel a pending entry intent", async () => {
  for (const cancel of ["fault", "lease", "close"]) {
    const state = baseState();
    const f = fixture(async () => response(state));
    await f.ui.pollStatus();
    f.element("companionEnterButton").click();
    if (cancel === "fault") state.robot_state = "FAULT";
    if (cancel === "lease") state.operator = false;
    if (cancel === "close") f.element("companionWorkspaceDialog").close();
    await f.ui.pollStatus(); await flush();
    state.robot_state = "CONNECTED_DISARMED";
    state.operator = true;
    state.companion.gaze = { ...state.companion.gaze, state: "ready", calibrated: true };
    f.element("companionWorkspaceDialog").open = true;
    await f.ui.pollStatus(); await flush();
    assert.equal(f.calls.filter(call => call.url === "/api/companion").length, 0, cancel);
  }
});

test("a failed automatic entry start is never replayed on later polls", async () => {
  const state = baseState();
  state.companion.gaze = { ...state.companion.gaze, state: "ready", calibrated: true };
  const f = fixture(async url => url === "/api/companion"
    ? { ok: false, status: 409, json: async () => ({ error: "请确认机械臂状态后手动开始。" }) }
    : response(state));
  await f.ui.pollStatus();
  f.element("companionEnterButton").click();
  await flush(); await flush();
  for (let i = 0; i < 3; i++) await f.ui.pollStatus();
  await flush();
  assert.equal(f.calls.filter(call => call.url === "/api/companion").length, 1);
  assert.match(f.element("companionStatus").textContent, /手动开始/);
});

test("search rest stays visibly active without claiming continuous movement", () => {
  const state = baseState();
  state.companion = { ...state.companion, enabled: true, autonomous: true, state: "search_rest", reason: "稍作休息，随后再找你。" };
  const f = fixture();
  f.ui.render(state);
  assert.equal(f.element("companionBadge").textContent, "稍作休息 · 随后找你");
  assert.equal(f.element("companionStatus").textContent, state.companion.reason);
  assert.equal(f.element("companionToggleButton").textContent, "暂停主动陪伴");
});

test("the actual close button only hides active companionship and retains its camera", async () => {
  const state = baseState();
  state.companion = { ...state.companion, enabled: true, autonomous: true, state: "moving",
    reason: "正在跟着你。", gaze: { ...state.companion.gaze, calibrated: true, state: "ready" } };
  const f = fixture(async () => response(state));
  f.element("companionWorkspaceDialog").open = true;
  await f.ui.pollStatus();
  f.element("closeCompanionWorkspaceButton").click();
  await flush();
  assert.equal(f.element("companionWorkspaceDialog").open, false);
  assert.equal(f.ui.getState().companion.enabled, true);
  assert.equal(f.ui.getState().preview_state, "RUNNING");
  assert.equal(f.element("armBadge").textContent, "主动陪伴已开启");
  assert.match(f.element("globalMessage").textContent, /收起窗口后继续运行.*立即停止机械臂动作/);
  assert.equal(f.element("stopButton").disabled, false, "the main STOP remains available after hiding the workspace");
  assert.equal(f.element("stopButton").hidden, false);
  for (let index = 0; index < 3; index += 1) await f.ui.pollStatus();
  await flush();
  assert.equal(f.calls.filter(call => call.options.method === "POST").length, 0,
    "hiding and subsequent polling must not disarm, pause, disconnect or restart the active session");
});

test("a background click also hides an enabled companion without stopping a safety-held session", async () => {
  const state = baseState();
  state.companion = { ...state.companion, enabled: true, autonomous: true, state: "too_close",
    reason: "距离偏近，已保持。", body_feedback: { state: "stalled", stalled_joints: ["shoulder_lift.pos"] } };
  const f = fixture(async () => response(state));
  f.element("companionWorkspaceDialog").open = true;
  await f.ui.pollStatus();
  const dialog = f.element("companionWorkspaceDialog");
  dialog.dispatchEvent({ type: "click", target: dialog });
  await flush();
  assert.equal(dialog.open, false);
  assert.equal(f.ui.getState().companion.enabled, true);
  assert.equal(f.ui.getState().companion.body_feedback.state, "stalled",
    "hiding cannot clear a fault or remove existing motion holds");
  assert.equal(f.calls.filter(call => call.options.method === "POST").length, 0);
  assert.equal(f.element("stopButton").disabled, false);
});

test("the main STOP still stops a hidden active companion and releases its retained camera", async () => {
  const state = baseState();
  state.companion = { ...state.companion, enabled: true, autonomous: true, state: "moving" };
  const f = fixture(async url => {
    if (url === "/api/disarm") {
      state.motion_epoch += 1;
      state.companion.enabled = false;
      state.companion.state = "off";
    }
    if (url === "/api/camera/disconnect") state.preview_state = "STOPPED";
    return response(state);
  });
  f.element("companionWorkspaceDialog").open = true;
  await f.ui.pollStatus();
  f.element("closeCompanionWorkspaceButton").click();
  await flush();
  assert.equal(f.calls.filter(call => call.options.method === "POST").length, 0);
  f.element("stopButton").click();
  await flush(); await flush();
  assert.equal(f.calls.filter(call => call.url === "/api/disarm").length, 1);
  assert.equal(f.calls.filter(call => call.url === "/api/camera/disconnect").length, 1);
  assert.equal(state.companion.enabled, false);
  assert.equal(state.preview_state, "STOPPED");
  for (let index = 0; index < 3; index += 1) await f.ui.pollStatus();
  await flush();
  assert.equal(f.calls.filter(call => call.url === "/api/companion").length, 0,
    "an explicit STOP cannot be undone by a remembered entry intent");
});

test("reopening a hidden active companion only restores its controls and explicit pause still works", async () => {
  const state = baseState();
  state.companion = { ...state.companion, enabled: true, autonomous: true, state: "moving",
    gaze: { ...state.companion.gaze, calibrated: true, state: "ready" } };
  const f = fixture(async (url, options) => {
    if (url === "/api/companion") {
      state.companion.enabled = JSON.parse(options.body).enabled;
      state.companion.state = "off";
    }
    return response(state);
  });
  f.element("companionWorkspaceDialog").open = true;
  await f.ui.pollStatus();
  f.element("closeCompanionWorkspaceButton").click();
  await flush();
  f.element("companionEnterButton").click();
  await flush();
  assert.equal(f.element("companionWorkspaceDialog").open, true);
  assert.equal(f.calls.filter(call => call.options.method === "POST").length, 0,
    "restoring the workspace must not create another active session");
  f.element("companionToggleButton").click();
  await flush(); await flush();
  const pauses = f.calls.filter(call => call.url === "/api/companion");
  assert.equal(pauses.length, 1);
  assert.equal(JSON.parse(pauses[0].options.body).enabled, false);
  assert.equal(state.companion.enabled, false);
  assert.equal(f.calls.filter(call => call.url === "/api/disarm").length, 0);
});

test("closing an active workspace does not change page-leave cleanup", async () => {
  const state = baseState();
  state.companion = { ...state.companion, enabled: true, autonomous: true, state: "moving" };
  const f = fixture(async () => response(state));
  f.element("companionWorkspaceDialog").open = true;
  await f.ui.pollStatus();
  f.element("closeCompanionWorkspaceButton").click();
  await flush();
  assert.equal(f.calls.filter(call => call.options.method === "POST").length, 0);
  f.dispatchWindow("pagehide");
  await flush();
  const cleanup = f.calls.filter(call => call.options.method === "POST");
  assert.deepEqual(cleanup.map(call => call.url).sort(), ["/api/camera/disconnect", "/api/disarm"]);
  assert.ok(cleanup.every(call => call.options.keepalive === true));
});

test("closing during an in-flight entry POST sends STOP and never restarts from late results", async () => {
  const state = baseState();
  state.companion.gaze = { ...state.companion.gaze, state: "ready", calibrated: true };
  const pendingStart = deferred();
  const f = fixture(async (url) => {
    if (url === "/api/companion") return pendingStart.promise;
    if (url === "/api/disarm") {
      state.motion_epoch += 1;
      state.companion.enabled = false;
    }
    return response(state);
  });
  await f.ui.pollStatus();
  f.element("companionEnterButton").click();
  await flush(); await flush();
  assert.equal(f.calls.filter(call => call.url === "/api/companion").length, 1);
  f.element("companionWorkspaceDialog").close();
  await flush();
  assert.equal(f.calls.filter(call => call.url === "/api/disarm").length, 1);
  pendingStart.resolve(response({ ok: true }));
  await flush(); await flush();
  for (let i = 0; i < 3; i++) await f.ui.pollStatus();
  await flush();
  assert.equal(state.companion.enabled, false);
  assert.equal(f.calls.filter(call => call.url === "/api/companion").length, 1);
});

test("active companionship explains reliable gesture channels without claiming hand identity", () => {
  const state = baseState();
  state.companion = { ...state.companion, enabled: true, autonomous: true, state: "moving" };
  const f = fixture();
  f.ui.render(state);
  assert.match(f.element("companionStatus").textContent, /手势可靠时.*夹爪.*末端.*看不清时对应通道保持/);
  assert.doesNotMatch(f.element("companionStatus").textContent, /识别.*身份|认出.*手/);
  f.element("companionEnterButton").click();
  assert.equal(f.element("cameraPanelTitle").textContent, "机械臂相机 · 人脸与手势");
  assert.equal(f.element("cameraPanelKicker").textContent, "CAMERA · FACE + HAND");
});

test("automatic skills use the shared responding label and restore attention after interaction", () => {
  const state = baseState();
  state.companion = { ...state.companion, enabled: true, autonomous: true, state: "responding" };
  state.agent_motion.active = true;
  const f = fixture();
  f.ui.render(state);
  assert.equal(f.element("companionBadge").textContent, "正在回应你");
  assert.match(f.element("companionStatus").textContent, /互动动作结束后.*继续看着你/);
  assert.doesNotMatch(f.element("companionStatus").textContent, /这句话|对话动作/);
  state.companion.state = "too_close";
  state.companion.reason = "距离过近，已暂停。";
  f.ui.render(state);
  assert.equal(f.element("companionStatus").textContent, state.companion.reason);
});

test("a face recheck shows independent body activity instead of claiming the whole arm is holding", () => {
  const state = baseState();
  state.companion = { ...state.companion, enabled: true, autonomous: true, state: "body_idle",
    reason: "保持镜头方向复核人脸，肩肘继续安全摆动。" };
  state.companion.gaze.diagnostics = { fault_code: "target_observation_unresolved" };
  const f = fixture();
  f.ui.render(state);
  assert.equal(f.element("companionStatus").textContent, state.companion.reason);
  assert.equal(f.element("companionBadge").textContent, "身体陪伴中");
});

test("a local body limit remains visible while face tracking continues", () => {
  const state = baseState();
  state.companion = { ...state.companion, enabled: true, autonomous: true, state: "moving",
    reason: "持续跟脸，身体已到本轮活动范围，肩肘保持。" };
  const f = fixture();
  f.ui.render(state);
  assert.match(f.element("companionStatus").textContent, /本轮活动范围.*肩肘保持/);
  assert.doesNotMatch(f.element("companionStatus").textContent, /肩肘正在持续/);
});

test("unknown visual distance displays the actual hold reason", () => {
  const state = baseState();
  state.companion = { ...state.companion, enabled: true, autonomous: true, state: "waiting_scale",
    reason: "距离信息不足，等待可靠画面，当前保持。" };
  const f = fixture();
  f.ui.render(state);
  assert.equal(f.element("companionStatus").textContent, state.companion.reason);
  assert.equal(f.element("companionBadge").textContent, "等待可靠距离信息");
});
