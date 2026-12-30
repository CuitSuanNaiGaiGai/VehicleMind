"use strict";

const byId = id => document.getElementById(id);
const diagram = new WorkflowDiagram(byId("graph"), byId("node-detail"));
let view = null;
let token = null;
let stream = null;
let selectedTab = "timeline";
let nodeEvents = [];
let localSubmitting = false;
let connected = false;
let seenEvent = 0;
let evidenceFrame = null;
let realTranscript = null;
let activeScenario = null;
const speechInput = new SpeechInput({button: byId("microphone"), status: byId("speech-status"),
  textarea: byId("request"), getToken: () => token,
  onTranscript: text => { realTranscript = text; }, onError: showError,
  onInvalidToken: async () => {
    connect(await api("/api/bootstrap"));
    byId("speech-status").textContent = "会话已同步，请重新录音";
    showError("会话已变化，页面已同步；请重新录音后核对文字。");
  }});

const cockpitUI = new CockpitUI({
  request: text => submit("chat", {text}),
  simulate: async payload => {
    if (localSubmitting || view?.busy || !connected) return;
    localSubmitting = true;
    updateControls();
    try { showError(null); render(await api("/api/simulation", payload)); }
    catch (error) { showError(error.message); }
    finally { localSubmitting = false; updateControls(); }
  },
});

function showError(message) {
  byId("error").textContent = message || "";
  byId("error").hidden = !message;
}

function updateTaskOutcome(snapshot) {
  const title = byId("task-outcome-title");
  const detail = byId("task-outcome-detail");
  const status = byId("task-outcome-status");
  if (!title || !detail || !status || !snapshot) return;
  const mission = snapshot.missions?.active;
  const pending = snapshot.pending_action;
  if (snapshot.last_error) {
    title.textContent = "任务需要处理";
    detail.textContent = snapshot.last_error;
    status.textContent = "需要处理";
    status.classList.add("warning");
  } else if (pending) {
    title.textContent = "等待你的确认";
    detail.textContent = pending.display_text || "敏感动作已准备好，请确认是否执行。";
    status.textContent = "等待确认";
    status.classList.add("warning");
  } else if (mission) {
    title.textContent = mission.goal || "当前 Mission";
    detail.textContent = `${mission.status} · 任务仍由 Agent 持续管理。`;
    status.textContent = mission.status;
    status.classList.toggle("warning", ["BLOCKED", "WAITING_USER", "FAILED"].includes(mission.status));
  } else if (snapshot.busy) {
    title.textContent = "Agent 正在处理任务";
    detail.textContent = "正在读取状态、执行动作或等待下一步结果。";
    status.textContent = "处理中";
    status.classList.remove("warning");
  } else if (activeScenario) {
    title.textContent = activeScenario.title;
    detail.textContent = `场景已准备：${activeScenario.result}`;
    status.textContent = "已准备";
    status.classList.remove("warning");
  } else {
    title.textContent = "等待选择任务";
    detail.textContent = "选择一个场景后，这里会显示当前任务的处理结果。";
    status.textContent = "未开始";
    status.classList.remove("warning");
  }
}

async function api(path, payload) {
  const options = payload === undefined ? {cache: "no-store"} : {
    method: "POST", headers: {"Content-Type": "application/json", "X-VehicleMind-Token": token},
    body: JSON.stringify(payload),
  };
  const response = await fetch(path, {...options, signal: AbortSignal.timeout(15000)});
  const data = await response.json();
  if (!response.ok) {
    if (data.code === "TOKEN_INVALID" && payload !== undefined) {
      connect(await api("/api/bootstrap"));
      throw new Error("会话已变化，页面已同步；请核对当前待确认动作后重新操作。");
    }
    throw Object.assign(new Error(data.error || `HTTP ${response.status}`), {code: data.code});
  }
  return data;
}

function message(role, text, scroll = true) {
  if (!text) return;
  byId("conversation").querySelector(".empty-chat")?.remove();
  const item = document.createElement("div");
  item.className = `message ${role}`;
  const body = document.createElement("div");
  body.className = "message-text";
  body.textContent = text;
  item.append(body);
  byId("conversation").append(item);
  if (scroll) byId("conversation").scrollTop = byId("conversation").scrollHeight;
}

function hydrateConversation(snapshot) {
  byId("conversation").replaceChildren();
  snapshot.conversation.forEach(item => {
    if (item.role === "user" || item.role === "assistant") message(item.role, item.content, false);
  });
  if (!byId("conversation").children.length) {
    const empty = document.createElement("p");
    empty.className = "empty-chat";
    empty.textContent = "选择一个场景，或直接描述你想完成的座舱任务。";
    byId("conversation").append(empty);
  }
  byId("conversation").scrollTop = byId("conversation").scrollHeight;
}

function updateControls() {
  const busy = !!view?.busy || localSubmitting;
  ["send", "voice-send", "new-session", "provider", "recover"].forEach(id => { byId(id).disabled = busy || !connected; });
  byId("send").textContent = busy ? "执行中…" : "发送";
  byId("chat-form").setAttribute("aria-busy", String(busy));
  cockpitUI.controls(busy || !connected);
  speechInput.controls(!busy && connected && !!token);
  const pending = view?.pending_action;
  const expired = pending && Date.now() / 1000 >= pending.expires_at;
  byId("confirm").disabled = busy || !pending || expired || !connected;
  byId("reject").disabled = busy || !pending || expired || !connected;
  document.querySelectorAll(".scenario-card").forEach(button => { button.disabled = busy || !connected; });
  if (pending) {
    const seconds = Math.max(0, Math.ceil(pending.expires_at - Date.now() / 1000));
    byId("expiry").textContent = seconds ? `${seconds} 秒后过期` : "已过期，请重新请求";
  }
}

function render(next) {
  if (view && next.stream_id === view.stream_id) {
    next = {...next, cockpit: next.cockpit || view.cockpit, capabilities: next.capabilities || view.capabilities};
  }
  view = next;
  cockpitUI.update(next);
  const state = view.state;
  const pending = view.pending_action;
  byId("model-status").textContent = view.provider === "scripted"
    ? "离线脚本 · 模拟车机"
    : `${view.provider.toUpperCase()} · 模拟车机`;
  byId("thread-id").textContent = `thread_id: ${view.thread_id}`;
  const waiting = view.next.includes("await_confirmation");
  const statusText = view.busy ? "正在执行" : waiting ? "等待人工确认" : view.next.length ? "执行已中断" : "准备就绪";
  byId("status").textContent = statusText;
  byId("status").classList.toggle("warning", !view.busy && (waiting || view.next.length > 0));
  byId("pending").hidden = !pending;
  if (pending) {
    byId("pending-title").textContent = pending.display_text;
    byId("pending-tool").textContent = pending.tool_name;
    byId("pending-arguments").textContent = JSON.stringify({action_id: pending.action_id, arguments: pending.arguments}, null, 2);
  }
  byId("recover").hidden = !view.next.length || waiting;
  renderMissions(view.missions);
  updateTaskOutcome(view);
  if (view.last_error) showError(view.last_error);
  diagram.updateRoute(state.graph_trace);
  updateControls();
  scheduleEvidence();
}

function renderMissions(missions) {
  if (!missions) return;
  const active = missions.active;
  const status = byId("mission-status");
  const summary = byId("mission-summary");
  const timeline = byId("mission-timeline");
  const evidence = byId("mission-evidence");
  if (!status || !summary || !timeline || !evidence) return;
  if (!active) {
    status.textContent = "暂无活动任务";
    summary.textContent = "触发疲劳或安全事件后，Mission 会出现在这里。";
    timeline.textContent = "";
    evidence.textContent = JSON.stringify({world_state: view.world_state, action_lifecycle: view.action_lifecycle}, null, 2);
    return;
  }
  status.textContent = active.status;
  const executionEvidence = active.metadata?.execution_evidence || {};
  const replans = (missions.timeline || []).filter(item => item.event_type.includes("replan")).length;
  summary.textContent = `${active.goal} · ${active.mission_id} · 步骤 ${active.current_step_id || "未开始"} · 重规划 ${replans} 次${active.reason ? ` · ${active.reason}` : ""}`;
  timeline.textContent = JSON.stringify(missions.timeline || [], null, 2);
  evidence.textContent = JSON.stringify({
    world_state: view.world_state,
    action_lifecycle: view.action_lifecycle,
    safety_decisions: executionEvidence.safety_decisions || [],
    task_graph: active.metadata?.task_graph || null,
    failure_reason: active.reason || null,
  }, null, 2);
}

function scheduleEvidence() {
  if (evidenceFrame !== null) return;
  evidenceFrame = requestAnimationFrame(() => {
    evidenceFrame = null;
    renderEvidence();
  });
}

function renderEvidence() {
  const area = byId("evidence");
  if (!view) return;
  area.replaceChildren();
  if (selectedTab === "timeline") {
    if (!nodeEvents.length) {
      const empty = document.createElement("p");
      empty.className = "empty-evidence";
      empty.textContent = "执行事件将在这里实时出现。";
      area.append(empty);
    }
    nodeEvents.slice(-100).forEach(event => {
      const row = document.createElement("div");
      row.className = "event-row";
      const time = document.createElement("span");
      time.className = "event-time";
      time.textContent = event.elapsed !== undefined ? `${event.elapsed.toFixed(0)} ms` : new Date(event.timestamp * 1000).toLocaleTimeString("zh-CN", {hour12: false});
      const name = document.createElement("span");
      name.className = "event-name";
      name.textContent = event.name;
      const phase = document.createElement("span");
      phase.className = `event-phase ${event.phase}`;
      phase.textContent = {start: "开始", finish: "完成", waiting: "等待确认", error: "异常", restored: "已恢复"}[event.phase];
      row.append(time, name, phase);
      area.append(row);
    });
    area.scrollTop = area.scrollHeight;
  } else {
    const state = view.state;
    const data = selectedTab === "tools"
      ? {calls: state.tool_calls, arguments: state.arguments, result: state.tool_result, confirmation: state.confirmation_result, task_tool_results: state.task?.tool_results, vehicle: state.simulated_vehicle || null}
      : {task: state.task, pending_action: view.pending_action, budget: state.budget, model_rounds: state.model_rounds, stop_reason: state.stop_reason, next: view.next, context: state.context, messages: state.messages};
    const pre = document.createElement("pre");
    pre.textContent = JSON.stringify(data, null, 2);
    area.append(pre);
  }
}

function consume(event) {
  if (event.id <= seenEvent) return;
  seenEvent = event.id;
  const data = event.payload;
  if (event.kind === "operation_start") {
    showError(null);
    diagram.reset();
    nodeEvents = [];
    view.busy = true;
    if (data.text) message("user", data.text);
    else message("user", {confirm: "确认执行当前动作", reject: "拒绝当前动作", recover: "恢复中断执行"}[data.operation]);
    render(view);
  } else if (event.kind === "node") {
    diagram.event(data);
    nodeEvents.push({...data, timestamp: event.timestamp});
    nodeEvents = nodeEvents.slice(-100);
    view.active_node = data.phase === "start" || data.phase === "waiting" ? data.name : null;
    render(view);
  } else if (event.kind === "cockpit") {
    view.cockpit = data;
    cockpitUI.update(view);
  } else if (event.kind === "simulation") {
    render(data);
  } else if (event.kind === "state" || event.kind === "operation_end") {
    if (event.kind === "operation_end") {
      diagram.active = data.active_node;
      diagram.waiting = data.next.includes("await_confirmation");
      diagram.paint();
    }
    render(data);
  } else if (event.kind === "response") {
    message("assistant", typeof data.result === "string" ? data.result : data.result.message);
  } else if (event.kind === "operation_error") {
    showError(data.message);
  }
}

function setConnection(value, label) {
  connected = value;
  byId("connection").textContent = label;
  byId("connection-dot").classList.toggle("connected", value);
  updateControls();
}

function connect(data) {
  speechInput.cancel();
  if (realTranscript !== null) byId("request").value = "";
  byId("speech-status").textContent = "";
  realTranscript = null;
  if (view?.stream_id !== data.stream_id) {
    activeScenario = null;
    scenarioCards?.forEach(card => {
      card.classList.remove("selected");
      card.setAttribute("aria-pressed", "false");
    });
    cockpitUI.catalogKey = null;
    cockpitUI.lastCockpit = null;
  }
  if (stream) stream.close();
  setConnection(false, "连接中");
  token = data.token;
  byId("provider").value = data.provider;
  seenEvent = data.last_event_id || 0;
  nodeEvents = (data.state.graph_trace || []).map(item => ({name: item.node, phase: "restored", elapsed: item.elapsed_ms}));
  diagram.reset(data.state.graph_trace || []);
  diagram.mount(data.graph);
  diagram.active = data.active_node;
  diagram.waiting = data.next.includes("await_confirmation");
  diagram.paint();
  hydrateConversation(data);
  render(data);
  const source = new EventSource(`/api/events?cursor=${seenEvent}`);
  stream = source;
  source.addEventListener("open", () => {
    if (stream !== source) return;
    setConnection(true, "已连接");
  });
  source.addEventListener("snapshot", event => {
    if (stream !== source) return;
    const snapshot = JSON.parse(event.data);
    if (snapshot.stream_id !== view.stream_id || snapshot.resync) {
      source.close();
      setConnection(false, "同步中");
      api("/api/bootstrap").then(data => {
        if (stream === source) connect(data);
      }).catch(error => showError(error.message));
    } else if (snapshot.last_event_id === seenEvent) {
      // 有待回放事件时由事件顺序推进状态，避免先显示未来快照再倒退。
      render(snapshot);
    }
  });
  source.addEventListener("update", event => {
    if (stream === source) consume(JSON.parse(event.data));
  });
  source.addEventListener("error", () => {
    if (stream === source) setConnection(false, "重连中");
  });
}

async function submit(kind, payload) {
  if (localSubmitting || view?.busy || !connected) return false;
  localSubmitting = true;
  updateControls();
  try {
    const accepted = await api(`/api/${kind}`, kind === "voice-transcript" ? {...payload, utterance_id: realTranscript} : payload);
    if (seenEvent < accepted.event_id) view.busy = true;
    realTranscript = null;
    return true;
  } catch (error) {
    if (error.code === "SESSION_CONFLICT") {
      try {
        const snapshot = await api("/api/state");
        if (snapshot.last_event_id >= seenEvent) render(snapshot);
      }
      catch (syncError) { showError(syncError.message); return false; }
    }
    showError(error.message);
    return false;
  }
  finally { localSubmitting = false; updateControls(); }
}

const scenarioCards = [...document.querySelectorAll(".scenario-card")];

function selectScenario(card) {
  scenarioCards.forEach(item => {
    const active = item === card;
    item.classList.toggle("selected", active);
    item.setAttribute("aria-pressed", String(active));
  });
  const states = [...card.querySelectorAll(".scenario-meta span")];
  byId("task-guide-title").textContent = card.querySelector("strong").textContent;
  byId("task-guide-start").textContent = `开始状态：${states[0].textContent.replace("开始", "").trim()}`;
  byId("task-guide-result").textContent = `预期结果：${states[1].textContent.replace("预期", "").trim()}`;
  activeScenario = {
    title: card.querySelector("strong").textContent,
    result: states[1].textContent.replace("预期", "").trim(),
  };
  updateTaskOutcome(view);
  byId("request").value = card.dataset.example;
  byId("request").focus();
}

async function prepareScenario(card) {
  if (localSubmitting || view?.busy || !connected) return;
  selectScenario(card);
  const payloads = {
    fatigue: {action: "fatigue"},
    driving: {action: "driving", enabled: true},
    navigation_fault: {action: "fault", tool: "start_navigation", mode: "TIMEOUT_BEFORE"},
  };
  const payload = payloads[card.dataset.simAction];
  if (!payload) return;
  localSubmitting = true;
  updateControls();
  try {
    showError(null);
    render(await api("/api/simulation", payload));
  } catch (error) {
    showError(error.message);
  } finally {
    localSubmitting = false;
    updateControls();
  }
}

scenarioCards.forEach(card => card.addEventListener("click", () => prepareScenario(card)));
byId("chat-form").addEventListener("submit", async event => {
  event.preventDefault();
  const text = byId("request").value.trim();
  if (!text) return;
  if (await submit(realTranscript !== null ? "voice-transcript" : "chat", {text}) && byId("request").value.trim() === text) byId("request").value = "";
});
byId("voice-send").addEventListener("click", async () => {
  const text = byId("request").value.trim();
  if (text && await submit("voice", {text}) && byId("request").value.trim() === text) byId("request").value = "";
});
byId("request").addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); byId("chat-form").requestSubmit(); }
});
document.querySelectorAll("[data-example]").forEach(button => button.addEventListener("click", () => { byId("request").value = button.dataset.example; byId("request").focus(); }));
byId("confirm").addEventListener("click", () => { if (view?.pending_action) submit("confirm", {action_id: view.pending_action.action_id}); });
byId("reject").addEventListener("click", () => { if (view?.pending_action) submit("reject", {action_id: view.pending_action.action_id}); });
byId("recover").addEventListener("click", () => submit("recover", {}));
document.querySelectorAll("[data-mission-command]").forEach(button => button.addEventListener("click", async () => {
  const active = view?.missions?.active;
  if (!active) return;
  try {
    await api("/api/simulation", {
      action: "mission",
      command: button.dataset.missionCommand,
      mission_id: active.mission_id,
    });
    render(await api("/api/state"));
  } catch (error) { showError(error.message); }
}));
byId("new-session").addEventListener("click", async () => {
  if (localSubmitting || view?.busy || !connected) return;
  speechInput.cancel();
  localSubmitting = true; updateControls();
  try { const data = await api("/api/session", {provider: byId("provider").value}); showError(null); connect(data); }
  catch (error) { showError(error.message); }
  finally { localSubmitting = false; updateControls(); }
});
byId("all-edges").addEventListener("change", event => { diagram.allEdges = event.target.checked; diagram.paint(); });
const evidenceTabs = [...document.querySelectorAll("[data-tab]")];
function selectTab(button) {
  selectedTab = button.dataset.tab;
  evidenceTabs.forEach(item => {
    item.setAttribute("aria-selected", String(item === button));
    item.tabIndex = item === button ? 0 : -1;
  });
  byId("evidence").setAttribute("aria-labelledby", button.id);
  renderEvidence();
}
evidenceTabs.forEach((button, index) => {
  button.addEventListener("click", () => selectTab(button));
  button.addEventListener("keydown", event => {
    const next = {ArrowRight: (index + 1) % evidenceTabs.length, ArrowLeft: (index + evidenceTabs.length - 1) % evidenceTabs.length, Home: 0, End: evidenceTabs.length - 1}[event.key];
    if (next === undefined) return;
    event.preventDefault();
    selectTab(evidenceTabs[next]);
    evidenceTabs[next].focus();
  });
});
setInterval(updateControls, 1000);
setConnection(false, "连接中");
api("/api/bootstrap").then(connect).catch(error => showError(error.message));
