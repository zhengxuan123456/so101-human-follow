// The only motion destination in this panel is the isolated simulation API.
(() => {
  "use strict";
  const el = id => document.getElementById(id);
  const dialog = el("simChat");
  if (!dialog) return;
  const entry = el("openSimChat"), log = el("scLog"), form = el("scForm");
  const input = el("scInput"), mic = el("scMic"), image = el("scImage"), hint = el("scFrameHint");
  const view = el("scCamera"), azimuth = el("scAzimuth"), distance = el("scZoom");
  const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  const synth = window.speechSynthesis;
  const quick = Array.from(el("scQuick").querySelectorAll("button"));
  const joints = ["底座", "肩部", "肘部", "腕俯仰", "腕旋转", "夹爪"].map((name, i) => {
    const tile = document.createElement("div"), value = document.createElement("strong");
    const bar = document.createElement("progress");
    bar.max = 1;
    bar.setAttribute("aria-label", name + "工作范围");
    value.textContent = "—";
    tile.append(value, document.createTextNode((i + 1) + " · " + name), bar);
    el("scJoints").append(tile);
    return { value, bar, name };
  });
  let session = "", generation = 0, serial = 0, pending = null, objectUrl = null;
  let wrist = false, cameraTimer, renderTimer, startTimer, renderAbort, requestAbort;
  let voiceOn = false, recognition = null, speech = null, busy = false, language = "zh";
  let motionName = "", motionId = -1;

  function headers(token = session) {
    return { "Content-Type": "application/json", "X-Client-Id": window.so101ControlClientId,
      "X-Sim-Session": token };
  }

  async function post(command, body = {}, options = {}) {
    const token = options.token ?? session;
    const response = await fetch("/api/sim-chat/" + command, {
      method: "POST", cache: "no-store", headers: headers(options.token),
      body: JSON.stringify({ ...body, seq: ++serial }),
      signal: options.signal, keepalive: Boolean(options.keepalive),
    });
    const result = await response.json();
    if (!response.ok || !result.ok) throw new Error(result.error || "仿真请求失败");
    if (result.companion && token === session && session && !options.signal?.aborted) {
      syncSocial(result.companion);
    }
    return result;
  }

  function note(text = "", failed = false) {
    el("scNotice").textContent = text;
    el("scNotice").classList.toggle("failed", failed);
  }

  function bubble(text, kind = "", meta = "") {
    const p = document.createElement("p");
    p.className = kind;
    p.textContent = text;
    if (meta) {
      const small = document.createElement("small");
      small.textContent = meta;
      p.append(small);
    }
    log.append(p);
    while (log.childElementCount > 80) log.firstElementChild.remove();
    log.scrollTop = log.scrollHeight;
  }

  function controls() {
    const ready = Boolean(session);
    for (const b of [el("scStop"), el("scReset"), view]) b.disabled = !ready;
    for (const b of [input, el("scSend"), ...quick]) b.disabled = !ready || busy;
    azimuth.disabled = distance.disabled = !ready || wrist;
    el("scConfirmRow").hidden = !pending;
    mic.disabled = !ready || !Recognition;
    mic.setAttribute("aria-pressed", String(voiceOn));
    el("scMicLabel").textContent = !Recognition ? "浏览器不支持语音" : voiceOn ? "结束语音" : "开始语音";
    if (!synth) el("scSpeak").checked = false;
    el("scSpeak").disabled = !synth;
  }

  function render(state) {
    const name = state.id === motionId && motionName ? motionName : "仿真动作";
    el("scMotion").textContent = state.follow ? state.follow + " · " + state.follow_hint :
      state.follow_hint || (state.paused ? "已停止 · 保持当前姿势" :
      state.playing ? name : state.total ? name + " · 播放结束" : "等待指令");
    el("scProgress").hidden = Boolean(state.follow);
    el("scProgress").value = state.total ? Math.min(1, state.time / state.total) : 0;
    el("scTime").textContent = state.follow ?
      (state.active_axes.length ? "ID " + state.active_axes.join("、") : "保持") : state.total ?
      state.time.toFixed(1) + " / " + state.total.toFixed(1) + " 秒" : "接触点 " + state.contacts;
    state.joints.forEach(([angle, position, low, high], i) => {
      const tile = joints[i];
      tile.value.textContent = angle.toFixed(1) + "°";
      tile.bar.value = Math.max(0, Math.min(1, (position - low) / (high - low)));
      tile.bar.title = "归一化位置 " + position.toFixed(1) + "，范围 " + low + " ～ " + high;
    });
    if (state.error) note(state.error, true);
  }

  async function refresh(token) {
    if (!token || token !== session) return;
    let delay = 125;
    const abort = new AbortController();
    renderAbort = abort;
    const timed = setTimeout(() => abort.abort(), 8000);
    try {
      const before = performance.now();
      const response = await fetch("/api/sim-chat/frame?view=" + (wrist ? "wrist" : "external"),
        { cache: "no-store", headers: headers(token), signal: abort.signal });
      if (!response.ok) {
        const result = await response.json();
        if (response.status === 409 && token === session) {
          voice(false);
          session = "";
          clearLive();
          controls();
        }
        throw new Error(result.error || "画面暂不可用");
      }
      const state = JSON.parse(response.headers.get("X-Sim-State"));
      const frame = await response.blob();
      if (session !== token) return;
      const previous = objectUrl;
      objectUrl = URL.createObjectURL(frame);
      image.src = objectUrl;
      image.hidden = false;
      if (previous) URL.revokeObjectURL(previous);
      hint.hidden = true;
      render(state);
      delay = document.hidden ? 900 : (state.playing || state.follow) ? Math.max(12, 65 - (performance.now() - before)) : 180;
    } catch (err) {
      if (!dialog.open || (session && session !== token)) return;
      hint.hidden = false;
      hint.textContent = err.name === "AbortError" ? "画面超时，正在重试…" : err.message;
      delay = 1300;
    } finally {
      clearTimeout(timed);
      if (session === token) renderTimer = setTimeout(() => refresh(token), delay);
    }
  }

  const devices = el("scLiveDevices"), connect = el("scLiveConnect"), rescan = el("scLiveRefresh");
  const share = el("scLiveShare"), thumb = el("scLiveThumb"), preview = el("scLiveImage");
  let wristName = "", streaming = false, liveBusy = false, liveId = 0;
  let liveUrl, liveTimer, liveAbort, liveState;
  const settingsDialog = el("agentSettingsDialog"), dialogShare = el("scDialogShare");
  const marks = el("scMarks");
  let grantPending = null, grantError = "";

  // A pulse piggybacks on the visible preview only. It never acquires the
  // real robot lease or submits an invented user message to the chat history.
  const buddy = el("scBuddy"), pace = el("scPace"), autoVision = el("scAutoVision");
  const memoryDetails = el("scRemember");
  let social = null, socialRequest = null, socialSaving = false, socialSpeech = false;
  let nextPulse = 0, listeningUntil = 0, socialFailure = "";

  function syncSocial(state) {
    if (!state || (social && state.revision < social.revision)) return;
    social = state;
    renderSocial();
  }

  function renderSocial() {
    const disabled = !session || !social || socialSaving;
    buddy.disabled = pace.disabled = el("scForget").disabled = disabled;
    buddy.checked = Boolean(social?.enabled);
    pace.value = social?.pace || "normal";
    const allow = Boolean(liveState?.vision_authorized && liveState?.camera_ready && buddy.checked);
    autoVision.checked = Boolean(social?.model && liveState?.vision_authorized);
    autoVision.disabled = disabled || (!allow && !autoVision.checked);
    const text = !session ? "等待仿真就绪" : !buddy.checked ? social?.hint :
      !streaming ? "连接相机后自动问候" :
      !liveState?.camera_ready ? "等待实时画面" :
      pending || busy ? "优先响应你的指令" :
      input.value.trim() ? "等你输入完" : social?.hint;
    const hint = el("scBuddyHint");
    if (hint.textContent !== text) hint.textContent = text || "";
    const msg = liveState?.vision_authorized ?
      "开启后，举手、歪头、重新入镜或安静片刻时，可能自动发一张含人脸和环境的照片给 " +
        liveState.destination + "。切换相机或结束仿真后关闭。" :
      "默认只在本机观察，无需密钥。使用模型主动看图前，请先在上方授权发图。";
    if (el("scAutoHint").textContent !== msg) el("scAutoHint").textContent = msg;
    const memory = social ? social.memory + " 已主动问候 " + social.greetings + " 次。" : "";
    if (el("scMemory").textContent !== memory) el("scMemory").textContent = memory;
    const error = socialFailure || social?.error || "";
    el("scBuddyError").hidden = !error;
    if (el("scBuddyError").textContent !== error) el("scBuddyError").textContent = error;
  }

  function interruptSocial() {
    socialRequest?.abort();
    socialRequest = null;
    if (socialSpeech) { silence(); listenLater(); }
    socialSpeech = false;
  }

  function userPriority() {
    const active = Boolean(socialRequest || socialSpeech);
    interruptSocial();
    if (active && session && !busy && !socialSaving) changeSocial("yield");
  }

  async function changeSocial(mode) {
    if (!session || !social || socialSaving) return;
    const token = session;
    interruptSocial();
    socialSaving = true;
    socialFailure = "";
    renderSocial();
    try {
      const reply = await post("companion", { mode, revision:social.revision,
        camera_session:liveState?.camera_session, destination:liveState?.destination });
      if (token === session && reply.stale) socialFailure = "状态已更新，请再选择一次。";
    } catch (err) {
      if (token === session) socialFailure = err.message;
    } finally {
      if (token === session) { socialSaving = false; renderSocial(); }
    }
  }

  function mayInteract() {
    return Boolean(session && dialog.open && streaming && liveState?.camera_ready && social?.enabled &&
      !liveBusy && !socialSaving && !document.hidden && !settingsDialog.open && el("scErase").hidden &&
      !busy && !pending && !speech && !input.value.trim() && performance.now() >= listeningUntil);
  }

  async function observeForCompanion() {
    if (socialRequest || !mayInteract() || performance.now() < nextPulse) return;
    nextPulse = performance.now() + 230;
    const token = session, turn = new AbortController();
    socialRequest = turn;
    const timer = setTimeout(() => turn.abort(), 9000);
    try {
      const result = await post("companion-tick",
        { revision:social.revision, camera_session:liveState.camera_session }, { signal:turn.signal });
      if (token !== session || socialRequest !== turn) return;
      socialFailure = "";
      const msg = result.social;
      if (!msg || !mayInteract() || result.companion.revision !== social.revision) return;
      if (msg.motion_id) {
        motionId = msg.motion_id;
        motionName = "主动陪伴 · " + msg.skill;
      }
      const meta = ["主动陪伴", msg.event, msg.skill,
        msg.source === "cloud" ? "模型回应" : "本地回应",
        msg.image_attached ? "带图请求" : "本轮未发图"].filter(Boolean).join(" · ");
      bubble(msg.reply || "轻轻" + msg.skill + "。", "social", meta);
      if (msg.reply && el("scSpeak").checked && synth) {
        stopRecognition();
        speak(msg.reply);
        socialSpeech = Boolean(speech);
      }
    } catch (err) {
      if (socialRequest === turn && token === session) {
        socialFailure = "主动陪伴暂时中断，正在重试。";
        nextPulse = performance.now() + 2200;
        renderSocial();
      }
    } finally {
      clearTimeout(timer);
      if (socialRequest === turn) socialRequest = null;
    }
  }

  buddy.addEventListener("change", () => changeSocial(buddy.checked ? "resume" : "pause"));
  pace.addEventListener("change", () => changeSocial(pace.value));
  autoVision.addEventListener("change", () => changeSocial(autoVision.checked ? "model-on" : "model-off"));
  function askErase(show) {
    el("scForget").hidden = show;
    el("scErase").hidden = !show;
  }
  memoryDetails.addEventListener("toggle", () => {
    el("scBuddyPanel").hidden = !memoryDetails.open;
    askErase(false);
    if (memoryDetails.open) userPriority();
  });
  el("scForget").addEventListener("click", () => askErase(true));
  el("scEraseNo").addEventListener("click", () => askErase(false));
  el("scEraseYes").addEventListener("click", () => { askErase(false); changeSocial("forget"); });
  input.addEventListener("input", userPriority);
  document.addEventListener("visibilitychange", () => { if (document.hidden) userPriority(); });

  function liveNote(text, failed = false) {
    const state = el("scLiveState");
    if (state.textContent !== text) state.textContent = text;
    state.classList.toggle("failed", failed);
  }

  function liveControls() {
    rescan.disabled = !session || liveBusy || streaming;
    devices.disabled = rescan.disabled || !devices.value;
    connect.disabled = !session || liveBusy || (!streaming && !devices.value);
    connect.textContent = streaming ? "断开相机" : "连接相机";
    el("scLivePrivacy").hidden = !streaming;
    el("scMarksLabel").hidden = !streaming;
    const granted = Boolean(liveState?.vision_authorized);
    const destination = liveState?.destination;
    const draft = settingsDialog.hasAttribute("data-model-draft");
    const blocked = !streaming || liveBusy || !destination || (!granted && !liveState.camera_ready);
    share.disabled = blocked;
    dialogShare.disabled = blocked || (draft && !granted);
    share.checked = dialogShare.checked = grantPending ?? granted;
    const recipient = destination ?
      "允许本次仿真将原图（可能含人脸和环境）发送至 " + destination :
      "仅本机识别。请先在 Agent 设置里保存支持图片的模型和 API Key。";
    const target = el("scLiveRecipient");
    if (target.textContent !== recipient) target.textContent = recipient;
    const label = el("scDialogTarget");
    const detail = "相机 · " + (liveState?.name || "未连接") + "　模型 · " + (destination || "未配置");
    if (label.textContent !== detail) label.textContent = detail;
    const info = el("scDialogGrant");
    const message = grantError || (grantPending !== null ? "正在保存授权…" :
      !streaming ? "请先回到仿真窗口，选择设备并连接真实相机。" :
      draft ? "模型连接有未保存的修改，请先点底部“保存设置”，再确认授权。" :
      !destination ? "请先在底部保存模型与 API Key，再勾选上方授权。" :
      granted ? "已保存 · 本次仿真允许发图。可直接关闭设置。" :
      !liveState.camera_ready ? "请等待相机返回新画面。" :
      "发图已关闭。勾选后立即生效，无需再点保存。");
    if (info.textContent !== message) info.textContent = message;
    info.classList.toggle("failed", Boolean(grantError));
    el("scLiveError").hidden = !grantError;
    el("scLiveError").textContent = grantError;
    renderSocial();
  }

  function showPreview(blob) {
    const old = liveUrl;
    if (blob?.size) {
      liveUrl = URL.createObjectURL(blob);
      preview.src = liveUrl;
    } else {
      liveUrl = null;
      preview.removeAttribute("src");
      thumb.classList.remove("expanded");
    }
    thumb.hidden = !liveUrl;
    if (old) URL.revokeObjectURL(old);
  }

  function clearLive() {
    interruptSocial();
    ++liveId;
    clearTimeout(liveTimer);
    liveAbort?.abort();
    streaming = liveBusy = false;
    liveState = null;
    grantPending = null;
    grantError = "";
    showPreview(null);
    liveControls();
  }

  async function scanDevices() {
    if (!session || streaming || liveBusy) return;
    const token = session, previous = devices.value;
    liveBusy = true;
    devices.replaceChildren();
    liveControls();
    liveNote("正在查找本机相机…");
    try {
      const result = await fetch("/api/camera/devices", { cache:"no-store", headers:headers(token) });
      const data = await result.json();
      if (token !== session) return;
      if (!result.ok || !data.ok) throw new Error(data.error || "查找相机失败。");
      const names = data.devices.map(device => device.name);
      const wristDevice = names.find(name => name.toLowerCase() === wristName.toLowerCase());
      for (const name of names) {
        const option = document.createElement("option");
        option.value = name;
        option.textContent = (name === wristDevice ? "腕部 · " : "") + name;
        devices.append(option);
      }
      devices.value = names.includes(previous) ? previous : wristDevice || names[0] || "";
      liveNote(!names.length ? "没有找到相机。接入设备后请刷新。" :
        wristDevice ? "可选择腕部或电脑相机。连接后可问“你看到我了吗？”" :
        "未发现腕部相机，可连接所选相机，或接入腕部相机后刷新。");
    } catch (err) {
      if (token === session) liveNote(err.message, true);
    } finally {
      if (token === session) { liveBusy = false; liveControls(); }
    }
  }

  function displayLive(state) {
    if (!state.camera_ready) {
      liveNote(state.state === "starting" ? "正在启动相机和本机识别…" : "等待新的相机画面…");
      return;
    }
    const parts = [];
    if (state.face_visible) parts.push("人脸");
    if (state.body_visible) parts.push("肩部");
    if (state.arm_visible) parts.push("手臂");
    if (state.hand_visible) parts.push("手");
    if (state.hand_raised) parts.push("举手");
    el("scLiveBadge").textContent = state.person_visible ? "检测到人" : "真实相机";
    const result = parts.length ? "检测到" + parts.join("、") : "暂未检测到人";
    liveNote(result + (state.vision_authorized ? " · 已授权发图" : " · 仅本机识别"));
  }

  async function pollLive(id) {
    if (!streaming || liveId !== id) return;
    const abort = new AbortController();
    liveAbort = abort;
    const timeout = setTimeout(() => abort.abort(), 3500);
    let delay = document.hidden ? 900 : 110;
    try {
      const response = await fetch("/api/sim-chat/live-frame?landmarks=" + (marks.checked ? "1" : "0"),
        { cache:"no-store", headers:headers(), signal:abort.signal });
      if (!response.ok) throw new Error("相机预览暂时不可用，正在重试…");
      const state = JSON.parse(response.headers.get("X-Live-State"));
      const blob = await response.blob();
      if (liveId !== id) return;
      if (state.state === "error" || state.state === "off") {
        clearLive();
        liveNote(state.error || "真实相机已断开。", Boolean(state.error));
        return;
      }
      showPreview(blob);
      liveState = state;
      if (state.destination) el("scModel").textContent =
        state.vision_authorized ? "模型对话 · 已授权发图" : "模型对话 · 未授权发图";
      liveControls();
      displayLive(state);
      void observeForCompanion();
    } catch (err) {
      if (liveId !== id) return;
      showPreview(null);
      liveNote(abort.signal.aborted ? "相机预览超时，正在重试…" : err.message, true);
      delay = 950;
    } finally {
      clearTimeout(timeout);
      if (liveId === id) liveTimer = setTimeout(() => pollLive(id), delay);
    }
  }

  async function liveCommand(command, payload) {
    interruptSocial();
    const id = ++liveId;
    clearTimeout(liveTimer);
    liveAbort?.abort();
    liveBusy = true;
    grantError = "";
    grantPending = command === "live-share" ? payload.enabled : null;
    liveControls();
    liveNote(command === "live-start" ? "正在连接所选相机…" : "正在更新相机设置…");
    try {
      const result = await post(command, payload);
      if (id !== liveId) return;
      if (command === "live-share") {
        if (result.camera_session !== payload.camera_session || result.vision_authorized !== payload.enabled) {
          throw new Error("授权状态已变化，请检查相机和模型设置。");
        }
        liveState.vision_authorized = result.vision_authorized;
      }
      if (command === "live-stop") {
        clearLive();
        liveNote("真实相机已断开。可切换设备后重新连接。");
        return;
      }
      streaming = true;
    } catch (err) {
      if (id !== liveId) return;
      if (command === "live-share") grantError = err.message;
      liveNote(err.message, true);
    } finally {
      if (liveId === id) {
        grantPending = null;
        liveBusy = false;
        liveControls();
        if (streaming) pollLive(id);
      }
    }
  }

  thumb.addEventListener("click", () => thumb.classList.toggle("expanded"));
  rescan.addEventListener("click", scanDevices);
  connect.addEventListener("click", () => streaming ? liveCommand("live-stop") :
    liveCommand("live-start", { name:devices.value }));
  for (const box of [share, dialogShare]) {
    box.addEventListener("change", () => {
      if (box.disabled || !liveState || liveBusy) return;
      return liveCommand("live-share", {
        enabled:box.checked, camera_session:liveState.camera_session, destination:liveState.destination
      });
    });
  }

  function silence() {
    socialSpeech = false;
    if (!speech) return;
    speech.onend = speech.onerror = null;
    speech = null;
    synth.cancel();
  }

  function stopRecognition() {
    clearTimeout(startTimer);
    const active = recognition;
    recognition = null;
    if (active) {
      active.onspeechstart = active.onend = active.onresult = active.onerror = active.onstart = null;
      active.abort();
    }
  }

  function listenLater() {
    clearTimeout(startTimer);
    if (voiceOn && !speech && !busy && session && !recognition) startTimer = setTimeout(listen, 350);
  }

  function speak(text) {
    silence();
    if (!el("scSpeak").checked || !synth || !text) { listenLater(); return; }
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = language === "en" ? "en-US" : "zh-CN";
    speech = utterance;
    utterance.onend = utterance.onerror = () => {
      if (speech !== utterance) return;
      socialSpeech = false;
      speech = null;
      listenLater();
    };
    synth.speak(utterance);
  }

  function listen() {
    if (!session || !voiceOn || recognition || busy || speech) return;
    const rec = new Recognition();
    recognition = rec;
    rec.lang = language === "en" ? "en-US" : "zh-CN";
    rec.interimResults = true;
    rec.continuous = false;
    rec.onstart = () => note(pending ? "正在听，请说“确认”或“取消”。" : "正在听… 说“停止”可以暂停仿真。");
    rec.onspeechstart = () => {
      if (recognition !== rec) return;
      listeningUntil = performance.now() + 4000;
      userPriority();
    };
    rec.onresult = event => {
      if (recognition !== rec) return;
      const words = Array.from(event.results, item => item[0].transcript).join("").trim();
      if (!words) return;
      listeningUntil = performance.now() + 2500;
      userPriority();
      note("听到 “" + words + "”");
      if (!event.results[event.results.length - 1].isFinal) return;
      const answer = words.replace(/[。！？!?.\s]/g, "");
      if (pending && /^(确定|确认|确认执行|是的|yes)$/i.test(answer)) send("确认", "voice", true);
      else if (/^(取消|停止|停下|别动|stop)$/i.test(answer)) halt("stop");
      else send(words, "voice");
    };
    rec.onend = () => { if (recognition === rec) { recognition = null; listenLater(); } };
    rec.onerror = event => {
      if (event.error === "no-speech" || event.error === "aborted") return;
      voice(false);
      note(event.error === "not-allowed" ? "请允许本页使用麦克风，也可以输入文字。" :
        "语音识别不可用（" + event.error + "），请用文字或稍后重试。", true);
    };
    try { rec.start(); }
    catch (_) { voice(false); note("麦克风启动失败，可以使用文字。", true); }
  }

  function voice(enabled) {
    voiceOn = Boolean(enabled && Recognition && session);
    stopRecognition();
    silence();
    controls();
    if (voiceOn) listen();
    else note(Recognition ? "语音已关闭，可以输入文字。" : "可以使用文字，语音识别请用支持该功能的浏览器。");
  }
  function describe(actions) {
    const labels = { perform_greeting:"夹爪张合", open_gripper:"张开夹爪", close_gripper:"合上夹爪",
      perform_response_gesture:"姿态回应", perform_social_skill:"身体互动", perform_custom_action:"自定义动作",
      enter_pet_pose:"低头", leave_pet_pose:"抬头", perform_dance:"跳舞", return_to_neutral:"回到中位",
      start_human_follow:"仿真跟随", stop_human_follow:"停止跟随",
      return_to_action_start:"返回动作前位置", wait:"等待" };
    const gestures = { nod:"点头", wave:"挥手", wiggle:"摆动", shake_head:"摇头" };
    return actions.map(a => {
      const name = gestures[a.arguments.gesture] || labels[a.name] || "仿真动作";
      return name + (a.arguments.count > 1 ? " × " + a.arguments.count : "");
    }).join(" → ");
  }

  async function send(words, source = "text", confirming = false) {
    if (busy || !session || !words.trim()) return;
    interruptSocial();
    const token = session, turn = new AbortController();
    requestAbort = turn;
    busy = true;
    stopRecognition();
    silence();
    const task = pending;
    pending = null;
    controls();
    bubble(words, "mine");
    note("正在处理仿真指令…");
    try {
      const data = confirming ? { task_id:task } : { text:words.trim(), source };
      const answer = await post(confirming ? "confirm" : "message", data, { signal:turn.signal });
      if (token !== session || turn.signal.aborted || answer.cancelled) return;
      pending = answer.pending;
      const label = describe(answer.actions);
      if (answer.result?.motion_id) {
        motionName = label;
        motionId = answer.result.motion_id;
      }
      const reply = answer.result?.reply || (confirming ? "已确认，开始仿真。" : answer.reply);
      const meta = [answer.source === "cloud" ? "模型回复" : "本机处理",
        answer.image_attached ? "已附相机原图" : "本轮未发图",
        pending ? "待确认" : label && "仅仿真", label].filter(Boolean).join(" · ");
      bubble(reply, "", meta);
      note(pending ? "请确认或取消本次仿真动作。" : voiceOn ? "回复后继续聆听。" : "可以继续输入，或点击常用指令。");
      speak(reply);
    } catch (err) {
      if (!turn.signal.aborted && token === session) {
        bubble(err.message, "failed");
        note("本次仿真未完成。", true);
      }
    } finally {
      if (requestAbort === turn && token === session) {
        requestAbort = null;
        busy = false;
        controls();
        if (!voiceOn) input.focus({ preventScroll:true });
        listenLater();
      }
    }
  }

  async function halt(command) {
    if (!session) return;
    interruptSocial();
    const token = session;
    requestAbort?.abort();
    requestAbort = null;
    stopRecognition();
    silence();
    pending = null;
    busy = true;
    controls();
    clearTimeout(cameraTimer);
    try {
      await post(command);
      if (token !== session) return;
      if (command === "reset") {
        motionName = "";
        wrist = false;
        view.textContent = "仿真腕部视角";
        azimuth.value = 140;
        distance.value = .76;
      }
      note(command === "reset" ? "已恢复仿真初始姿势。" : "已停止仿真，待确认动作也已取消。");
    } catch (err) {
      if (token === session) note(err.message, true);
    } finally {
      if (token === session) { busy = false; controls(); listenLater(); }
    }
  }

  function cameraChanged() {
    clearTimeout(cameraTimer);
    cameraTimer = setTimeout(async () => {
      if (!session || wrist) return;
      try { await post("camera", { azimuth:+azimuth.value, distance:+distance.value, elevation:-22 }); }
      catch (err) { note(err.message, true); }
    }, 60);
  }

  function showModel(settings) {
    language = settings.language || "zh";
    el("scModel").textContent = settings.configured ? "模型对话 · 仿真专用" : "本地指令 · 未配置模型";
    el("scName").textContent = (settings.agent_name || settings.name || "小助手") + " 的对话";
  }

  async function open() {
    if (dialog.open) return;
    const id = ++generation;
    log.replaceChildren();
    image.hidden = true;
    hint.hidden = false;
    hint.textContent = "正在加载 SO-101 模型…";
    view.textContent = "仿真腕部视角";
    wrist = false;
    azimuth.value = 140;
    distance.value = .76;
    motionId = -1;
    input.value = "";
    pending = null;
    busy = false;
    controls();
    dialog.showModal();
    note("正在准备仿真对话…");
    try {
      const settings = await post("open");
      if (id !== generation || !dialog.open) {
        void post("close", {}, { token:settings.session }).catch(() => {});
        return;
      }
      session = settings.session;
      social = null;
      socialFailure = "";
      socialSaving = false;
      listeningUntil = nextPulse = 0;
      memoryDetails.open = false;
      syncSocial(settings.companion);
      wristName = settings.wrist_name || "icspring camera";
      scanDevices();
      showModel(settings);
      controls();
      bubble(social?.enabled ? "连接相机，等我先跟你打招呼吧。你也可以朝我挥挥手。" :
        "我会安静等你。想让我主动互动时，说“继续陪我”。",
        "", "仅控制虚拟机械臂。说“别打扰我”可进入安静模式。");
      note(Recognition ? "点击开始语音，或直接输入文字。" : "当前浏览器支持文字交互，语音可用 Chrome 或 Edge 尝试。");
      refresh(session);
      if (window.innerWidth > 850) input.focus({ preventScroll:true });
    } catch (err) {
      if (generation !== id) return;
      hint.textContent = err.message;
      note("仿真启动失败，请关闭后重试。", true);
    }
  }

  function close() {
    ++generation;
    const token = session;
    session = "";
    clearLive();
    voice(false);
    clearTimeout(renderTimer);
    clearTimeout(cameraTimer);
    renderAbort?.abort();
    requestAbort?.abort();
    image.removeAttribute("src");
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null;
    if (token) void post("close", {}, { token, keepalive:true }).catch(() => {});
  }

  form.addEventListener("submit", e => {
    e.preventDefault();
    const text = input.value.trim();
    if (!text) return;
    input.value = "";
    if (pending && /^(确认|确定|确认执行)$/.test(text)) send(text, "text", true);
    else if (text === "取消" || text === "停止") halt("stop");
    else send(text);
  });
  entry.addEventListener("click", open);
  dialog.addEventListener("close", close);
  window.addEventListener("pagehide", () => { if (dialog.open) close(); });
  el("scClose").addEventListener("click", () => dialog.close());
  el("scStop").addEventListener("click", () => halt("stop"));
  el("scReset").addEventListener("click", () => halt("reset"));
  el("scCancel").addEventListener("click", () => halt("stop"));
  el("scConfirm").addEventListener("click", () => send("确认", "text", true));
  mic.addEventListener("click", () => voice(!voiceOn));
  el("scSpeak").addEventListener("change", () => {
    if (!el("scSpeak").checked) { silence(); listenLater(); }
  });
  for (const btn of quick) btn.addEventListener("click", () => send(btn.dataset.command));
  for (const control of [azimuth, distance]) control.addEventListener("input", cameraChanged);
  view.addEventListener("click", () => {
    wrist = !wrist;
    view.textContent = wrist ? "切到外部视角" : "仿真腕部视角";
    controls();
  });
  el("scSettings").addEventListener("click", () => {
    userPriority();
    voice(false);
    settingsDialog.setAttribute("data-sim-vision", "");
    el("scVisionSettings").hidden = false;
    liveControls();
    el("openAgentSettingsButton").click();
  });
  settingsDialog.addEventListener("so101:sim-model-draft", liveControls);
  settingsDialog.addEventListener("so101:sim-model-saved", () => {
    grantError = "";
    liveControls();
  });
  settingsDialog.addEventListener("close", async () => {
    if (!settingsDialog.hasAttribute("data-sim-vision")) return;
    settingsDialog.removeAttribute("data-sim-vision");
    settingsDialog.removeAttribute("data-model-draft");
    el("scVisionSettings").hidden = true;
    if (!session) return;
    try { showModel(await post("settings")); }
    catch (err) { note(err.message, true); }
  });
  window.addEventListener("hashchange", () => { if (location.hash === "#sim-chat") open(); });
  if (location.hash === "#sim-chat") open();
})();
