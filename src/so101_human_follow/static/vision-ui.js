// Local-only identity UI. The video and control loops never wait on this panel.
window.so101CreateVisionPanel = function (api, cancelPendingAutoStart) {
  "use strict";
  const get = id => document.getElementById(id);
  const panel = get("visionPanel");
  const views = [get("videoFollowDialog"), get("companionWorkspaceDialog")];
  const name = get("visionName"), consent = get("visionConsent"), enroll = get("visionEnroll");
  const result = get("visionResult"), people = get("visionPeople");
  const owner = () => Boolean(window.so101FollowerControl.state?.operator);
  const preview = () => window.so101FollowerControl.state?.preview_state === "RUNNING";
  const visible = () => views.some(view => view.open);
  let status = null, reading = false, saving = false, revision = 0;
  let listKey = "", confirmId = null, nextRead = 0;
  let consentToken = null;

  function notify(message = "") {
    result.textContent = message;
    result.hidden = !message;
  }

  function showPeople(editable) {
    const entries = panel.open ? status?.people || [] : [];
    const key = JSON.stringify([entries, editable, confirmId]);
    if (listKey === key) return;
    listKey = key;
    people.replaceChildren(...entries.map(person => {
      const row = document.createElement("li");
      row.className = "vision-row";
      const label = document.createElement("span");
      // Never interpolate an enrolled name into HTML, a URL or a selector.
      label.textContent = person.name + (confirmId === person.id
        ? " · 删除全部样本？"
        : ` · ${person.samples} 份样本${person.preferred ? " · 优先关注" : ""}`);
      row.append(label);
      const action = (text, handler, danger = false) => {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = text;
        button.className = danger ? "button button-danger-outline" : "button button-secondary";
        button.disabled = !editable;
        button.addEventListener("click", handler);
        row.append(button);
      };
      if (confirmId === person.id) {
        // A native confirm() would block the control-page heartbeat.
        action("取消", () => { confirmId = null; render(); });
        action("确认删除", () => save("delete", {person_id: person.id}), true);
      } else {
        action(person.preferred ? "取消优先" : "优先关注", () =>
          save("prefer", {person_id: person.preferred ? null : person.id}));
        action("删除", () => { confirmId = person.id; render(); }, true);
      }
      return row;
    }));
  }

  function render() {
    const ready = preview() && status?.camera_ready;
    const joints = ready ? status.visible_joints || [] : [];
    get("visionIdentity").textContent = !owner() ? "仅控制页可见" : !ready ? "等待相机画面"
      : status.face_visible ? `人脸 · ${status.name || "待确认"}` : "未见人脸";
    get("visionChannels").textContent = ready
      ? `身体${status.body_visible ? "可见" : "未见"}　关节 ${joints.length}　手部${status.hand_visible ? "可见" : "未见"}` : "";
    get("visionJoints").textContent = joints.length ? "可见关节　" + joints.join("、") : "";
    const editable = owner() && status?.can_edit && !saving;
    const capture = editable && status.available && ready && status.face_visible &&
      typeof status.capture_token === "string" && status.capture_token.trim().length > 0;
    if (!editable) confirmId = null;
    if (!capture || !consent.checked || consentToken !== status.capture_token) {
      if (!saving && status && consent.checked && consentToken) notify("画面或人脸有变化，请本人重新确认录入。");
      consent.checked = false;
      consentToken = null;
    }
    name.disabled = !editable || !status.available;
    consent.disabled = !capture;
    enroll.disabled = !capture || !consent.checked || !name.value.trim();
    const entered = name.value.normalize("NFKC").trim().toLowerCase();
    const existing = status?.people?.find(person => person.name.toLowerCase() === entered);
    enroll.textContent = existing ? "追加人脸样本" : "录入当前人脸";
    get("visionHint").textContent =
      !owner() ? "仅持有控制权的页面可查看本机人物。" :
      saving ? "正在更新本机人物…" :
      !status ? "等待读取本机人物状态…" :
      !status.can_edit ? "请先暂停陪伴或跟随，等标定、动作和录制结束后再编辑。" :
      !status.available ? status.reason || "本机人脸识别模型暂不可用。" :
      !ready ? "请先连接视频，等画面更新后再录入。无需连接机械臂。" :
      !status.face_visible ? "请让一张清晰完整的脸进入画面。" :
      !capture ? "请让一张人脸稳定入镜，确认后即可勾选本人同意。" :
      existing ? "将为已有姓名追加一份样本，每人最多 10 份。请确认是同一人。" :
      "画面中只保留一张清晰人脸，填写姓名并确认同意后录入。";
    showPeople(editable);
  }

  function reset() {
    revision++;
    status = null;
    nextRead = 0;
    name.value = "";
    consent.checked = false;
    confirmId = null;
    notify();
    render();
  }

  async function save(operation, payload) {
    if (!panel.open || !visible() || !owner() || !status?.can_edit || saving) return;
    const ticket = ++revision;
    saving = true;
    notify();
    render();
    try {
      const update = await api("/api/vision/" + operation, {method: "POST", body: JSON.stringify(payload)});
      if (ticket !== revision || !owner() || !visible()) return;
      status = update;
      if (operation === "enroll") name.value = "";
      notify({enroll: "人脸样本已保存到本机。", prefer: "优先关注设置已更新。", delete: "已删除此人的全部样本。"}[operation]);
    } catch (error) {
      if (ticket === revision && owner() && visible()) notify(error.message);
    } finally {
      saving = false;
      nextRead = 0;
      render();
    }
  }

  async function refresh() {
    if (!visible() || !owner()) {
      if (status || reading || saving || name.value || consent.checked) reset();
      else if (visible()) render();
      return;
    }
    if (!preview()) render();
    if (reading || saving || (!panel.open && !preview()) || performance.now() < nextRead) return;
    const ticket = revision;
    reading = true;
    nextRead = performance.now() + 400;
    try {
      const update = await api("/api/vision/status");
      if (ticket === revision && owner() && visible()) {
        status = update;
        render();
      }
    } catch {
      if (ticket === revision) {
        reset();
        get("visionHint").textContent = "人物状态暂不可用，正在重试。";
      }
    } finally {
      reading = false;
    }
  }

  name.addEventListener("input", () => { consent.checked = false; notify(); render(); });
  consent.addEventListener("change", () => {
    consentToken = consent.checked && !consent.disabled ? status?.capture_token : null;
    notify();
    render();
  });
  enroll.addEventListener("click", () => {
    if (!enroll.disabled && consent.checked && consentToken && consentToken === status?.capture_token) {
      save("enroll", {name: name.value.trim(), consent: true, capture_token: consentToken});
    }
  });
  panel.addEventListener("toggle", () => {
    if (panel.open) {
      // A user opening the editor for camera-only enrollment should not have a
      // pending auto-start take over the preview when a device becomes ready.
      cancelPendingAutoStart();
      nextRead = 0;
      render();
      void refresh();
    } else {
      reset();
    }
  });
  for (const view of views) view.addEventListener("close", () => { panel.open = false; reset(); });
  window.addEventListener("pagehide", reset);
  window.addEventListener("so101:follower-state", refresh);
};
