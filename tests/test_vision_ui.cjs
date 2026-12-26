"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../src/so101_human_follow/static/vision-ui.js"), "utf8");
const pid = "a".repeat(32);
const flush = () => new Promise(resolve => setImmediate(resolve));

function fixture() {
  const listeners = {}, elements = new Map(), requests = [];
  const state = {operator: true, preview_state: "RUNNING"};
  const status = {
    available: true, can_edit: true, camera_ready: true, name: "示例",
    face_visible: true, body_visible: false, hand_visible: true, visible_joints: [], capture_token: "1:face-2:3",
    people: [{id: pid, name: "示例", preferred: false, samples: 1}],
  };
  const hooks = {cancelled: 0, read: () => status};
  function element() {
    const callbacks = {};
    return {
      textContent: "", value: "", checked: false, disabled: false, open: false, children: [],
      append(...children) { this.children.push(...children); },
      replaceChildren(...children) { this.children = children; },
      addEventListener(event, fn) { callbacks[event] = fn; },
      fire(event) { if (event !== "click" || !this.disabled) callbacks[event](); },
    };
  }
  function get(id) {
    if (!elements.has(id)) elements.set(id, element());
    return elements.get(id);
  }
  let time = 0;
  const window = {
    so101FollowerControl: {state},
    addEventListener(event, fn) { listeners[event] = fn; },
  };
  vm.runInNewContext(source, {window, document: {getElementById: get, createElement: element},
    performance: {now: () => time}});
  window.so101CreateVisionPanel(async (url, options = {}) => {
    requests.push([url, options.body && JSON.parse(options.body)]);
    return hooks.read();
  }, () => hooks.cancelled++);
  const poll = async () => { time += 500; await listeners["so101:follower-state"](); };
  const open = async () => {
    get("companionWorkspaceDialog").open = true;
    get("visionPanel").open = true;
    get("visionPanel").fire("toggle");
    await flush();
  };
  const button = label => get("visionPeople").children[0].children.find(v => v.textContent === label);
  return {get, state, status, hooks, open, poll, button, requests};
}

test("identity status is scoped to an open, owned camera view and requires no robot or pose", async () => {
  const f = fixture();
  await f.poll();
  f.state.operator = false;
  f.get("videoFollowDialog").open = true;
  await f.poll();
  assert.equal(f.requests.length, 0);
  f.state.operator = true;
  await f.poll();
  assert.equal(f.hooks.cancelled, 0);
  assert.match(f.get("visionIdentity").textContent, /示例/);
  assert.match(f.get("visionChannels").textContent, /关节 0.*手部可见/);
  f.status.face_visible = false;
  f.status.body_visible = true;
  f.status.visible_joints = ["左腕"];
  await f.poll();
  assert.doesNotMatch(f.get("visionIdentity").textContent, /示例/);
  assert.match(f.get("visionJoints").textContent, /左腕/);
  assert.deepEqual(f.requests.map(([url]) => url), ["/api/vision/status", "/api/vision/status"]);
});

test("one consent per explicit capture and no automatic robot or Agent requests", async () => {
  const f = fixture();
  await f.open();
  const name = f.get("visionName"), consent = f.get("visionConsent"), enroll = f.get("visionEnroll");
  name.value = "示例";
  name.fire("input");
  assert.match(enroll.textContent, /追加/);
  assert.equal(enroll.disabled, true);
  consent.checked = true;
  consent.fire("change");
  assert.equal(enroll.disabled, false);
  enroll.fire("click");
  enroll.fire("click");
  await flush();
  assert.deepEqual(f.requests, [["/api/vision/status", undefined],
    ["/api/vision/enroll", {name: "示例", consent: true, capture_token: "1:face-2:3"}]]);
  assert.equal(consent.checked, false);
  assert.equal(enroll.disabled, true);
});

test("consent follows only the continuously verified face and clears on loss or replacement", async () => {
  const f = fixture();
  await f.open();
  const name = f.get("visionName"), consent = f.get("visionConsent"), enroll = f.get("visionEnroll");
  name.value = "示例";
  name.fire("input");
  for (const change of [{capture_token: "1:face-2:4"}, {capture_token: null}, {face_visible: false}]) {
    Object.assign(f.status, {capture_token: "1:face-2:3", face_visible: true});
    await f.poll();
    assert.equal(consent.checked, false);
    consent.checked = true;
    consent.fire("change");
    await f.poll();
    assert.equal(enroll.disabled, false);
    Object.assign(f.status, change);
    await f.poll();
    assert.equal(consent.checked, false);
    assert.equal(enroll.disabled, true);
    enroll.fire("click");
  }
  assert.ok(f.requests.every(([url]) => url === "/api/vision/status"));
});

test("preference and two-step deletion use local IDs and prohibit editing during motion", async () => {
  const f = fixture();
  await f.open();
  f.button("优先关注").fire("click");
  await flush();
  f.status.people[0].preferred = true;
  await f.poll();
  f.button("取消优先").fire("click");
  await flush();
  f.button("删除").fire("click");
  assert.equal(f.requests.filter(([url]) => url === "/api/vision/delete").length, 0);
  f.button("确认删除").fire("click");
  await flush();
  assert.deepEqual(f.requests.filter(([, value]) => value), [
    ["/api/vision/prefer", {person_id: pid}], ["/api/vision/prefer", {person_id: null}],
    ["/api/vision/delete", {person_id: pid}],
  ]);
  f.status.can_edit = false;
  await f.poll();
  assert.equal(f.button("删除").disabled, true);
  assert.equal(f.get("visionConsent").disabled, true);
  assert.match(f.get("visionHint").textContent, /暂停陪伴/);
});

test("ownership loss clears personal data and invalidates late reads", async () => {
  const f = fixture();
  await f.open();
  let resolve;
  f.hooks.read = () => new Promise(done => { resolve = done; });
  const waiting = f.poll();
  f.state.operator = false;
  await f.poll();
  resolve(f.status);
  await waiting;
  assert.equal(f.get("visionPeople").children.length, 0);
  assert.doesNotMatch(f.get("visionIdentity").textContent, /示例/);
  assert.equal(f.get("visionEnroll").disabled, true);
});
