"use strict";

class CockpitUI {
  constructor(callbacks) {
    this.callbacks = callbacks;
    this.capabilities = [];
    this.locked = true;
    this.simulating = false;
    this.lastCockpit = null;
    this.names = {vehicle: "车身", climate: "空调", comfort: "舒适", navigation: "导航", media: "媒体", energy: "能源", communication: "通信", hmi: "人机交互", profile: "个人配置", perception: "感知"};
    this.get = id => document.getElementById(id);
    document.querySelectorAll("[data-view]").forEach(button => button.addEventListener("click", () => {
      document.querySelectorAll("[data-view]").forEach(item => {
        const active = item === button;
        item.setAttribute("aria-pressed", String(active));
        this.get(`view-${item.dataset.view}`).hidden = !active;
      });
    }));
    this.get("sdk-domain").addEventListener("change", () => this.selectDomain());
    this.get("sdk-capability").addEventListener("change", () => this.selectCapability());
    this.get("sdk-form").addEventListener("submit", async event => {
      event.preventDefault();
      if (this.locked) return;
      const cap = this.selected();
      if (!cap) return;
      const values = {};
      for (const [key, schema] of Object.entries(cap.parameters.properties)) {
        const input = this.get("sdk-fields").querySelector(`[name="${key}"]`);
        if (schema.type === "boolean") values[key] = input.checked;
        else if (input.value !== "" || cap.parameters.required.includes(key)) values[key] = ["number", "integer"].includes(schema.type) ? Number(input.value) : input.value;
      }
      await this.callbacks.request("车机操作：" + JSON.stringify({tool: cap.name, arguments: values}));
    });
    document.querySelectorAll("[data-sim]").forEach(button => button.addEventListener("click", () => {
      const action = button.dataset.sim;
      const payload = {advance: {action: "advance", seconds: 60}, driving: {action: "driving", enabled: true}, park: {action: "driving", enabled: false}, plug: {action: "plug", enabled: true}, unplug: {action: "plug", enabled: false}}[action] || {action};
      this.simulate(payload);
    }));
    this.get("inject-fault").addEventListener("click", () => this.simulate({action: "fault", tool: this.get("fault-tool").value, mode: this.get("fault-mode").value}));
  }
  async simulate(payload) {
    if (this.locked || this.simulating) return;
    this.simulating = true;
    this.controls();
    try { await this.callbacks.simulate(payload); }
    finally { this.simulating = false; this.controls(); }
  }
  controls(disabled = this.locked) {
    this.locked = disabled;
    document.querySelectorAll("[data-sim], [data-mission-command], #inject-fault, #sdk-submit, #sdk-domain, #sdk-capability, #sdk-fields input, #sdk-fields select, #fault-tool, #fault-mode").forEach(input => { input.disabled = disabled || this.simulating; });
    document.querySelectorAll("[data-example]").forEach(button => { button.disabled = disabled || this.simulating; });
  }
  option(value, label) {
    const item = document.createElement("option");
    item.value = value; item.textContent = label;
    return item;
  }
  selected() { return this.capabilities.find(cap => cap.name === this.get("sdk-capability").value); }
  selectDomain() {
    const select = this.get("sdk-capability");
    select.replaceChildren(...this.capabilities.filter(cap => cap.domain === this.get("sdk-domain").value && cap.name !== "ingest_perception").map(cap => this.option(cap.name, cap.name)));
    this.selectCapability();
  }
  selectCapability() {
    const cap = this.selected();
    const fields = this.get("sdk-fields");
    fields.replaceChildren();
    if (!cap) return;
    this.get("sdk-description").textContent = cap.description;
    this.get("sdk-policy").textContent = cap.requires_confirmation ? "人工确认后执行" : cap.read_only ? "只读查询" : "通过 Agent 执行";
    for (const [key, schema] of Object.entries(cap.parameters.properties)) {
      const label = document.createElement("label");
      const required = cap.parameters.required.includes(key);
      label.textContent = `${key}${required ? " · 必填" : " · 可选"}`;
      let input;
      if (schema.enum) {
        input = document.createElement("select");
        input.append(...schema.enum.map(value => this.option(value, value)));
      } else {
        input = document.createElement("input");
        input.type = schema.type === "boolean" ? "checkbox" : ["integer", "number"].includes(schema.type) ? "number" : "text";
        if (schema.minimum !== undefined) input.min = schema.minimum;
        if (schema.maximum !== undefined) input.max = schema.maximum;
        if (schema.exclusiveMinimum !== undefined) input.min = schema.exclusiveMinimum + (schema.type === "integer" ? 1 : 0.01);
        if (schema.minLength !== undefined) input.minLength = schema.minLength;
        if (schema.maxLength !== undefined) input.maxLength = schema.maxLength;
        if (schema.type === "number") input.step = "any";
      }
      input.name = key;
      input.required = required && schema.type !== "boolean";
      if (schema.default !== undefined) {
        if (schema.type === "boolean") input.checked = schema.default;
        else input.value = schema.default;
      }
      label.append(input); fields.append(label);
    }
    if (!fields.children.length) {
      const note = document.createElement("p"); note.textContent = "此能力无需参数。"; fields.append(note);
    }
    this.controls();
  }
  update(snapshot) {
    if (snapshot.capabilities && JSON.stringify(snapshot.capabilities) !== this.catalogKey) {
      this.catalogKey = JSON.stringify(snapshot.capabilities);
      this.capabilities = snapshot.capabilities;
      this.get("sdk-stats").textContent = `${this.capabilities.length} 项能力 · ${Object.keys(this.names).length} 个域`;
      this.get("sdk-domain").replaceChildren(...Object.entries(this.names).map(([key, name]) => this.option(key, name)));
      this.get("fault-tool").replaceChildren(...this.capabilities.filter(cap => cap.name !== "ingest_perception").map(cap => this.option(cap.name, cap.name)));
      this.selectDomain();
    }
    const cockpit = snapshot.cockpit;
    if (!cockpit || JSON.stringify(cockpit) === this.lastCockpit) return;
    this.lastCockpit = JSON.stringify(cockpit);
    this.get("cockpit-revision").textContent = `版本 ${cockpit.revision} · 模拟 ${cockpit.simulation_time} 秒`;
    const d = cockpit.domains;
    const summaries = {
      vehicle: v => [`${v.speed_kmh} km/h`, `${v.gear} 挡 · ${v.locked ? "已锁车" : "已解锁"}`, `驾驶员车窗 ${v.windows.driver}%`],
      climate: v => [`${v.zones.driver.target_temperature_c}° / ${v.zones.passenger.target_temperature_c}°`, `主驾 / 副驾目标温度`, `风量 ${v.fan_speed} · ${v.defrost ? "除雾中" : "除雾关闭"}`],
      comfort: v => [`加热 ${v.seats.passenger.heat} 挡`, "副驾座椅", `氛围灯 ${v.ambient.color} · ${v.ambient.brightness}%`],
      navigation: v => [v.destination ? (v.destination.display_name_zh || v.destination.name || v.destination.poi_id || String(v.destination)) : "暂无目的地", `${v.state} · 剩余 ${Number(v.remaining_km).toFixed(1)} km`, `行程进度 ${Math.round(v.progress * 100)}%`],
      media: v => [v.title || "暂无播放", `${v.playing ? "播放中" : "已暂停"} · ${v.source}`, `音量 ${v.volume} · 进度 ${Math.floor(v.position_seconds)} 秒`],
      energy: v => [`${Number(v.battery_percent).toFixed(1)}%`, `续航 ${Math.round(v.range_km)} km`, `${v.plugged_in ? "已插枪" : "未插枪"} · ${v.charging ? "充电中" : "未充电"}`],
      communication: v => [v.call ? (v.call.state === "ringing" ? "来电待接听" : "通话中") : "暂无通话", v.call ? JSON.stringify(v.call) : "模拟电话服务", `消息 ${v.messages.length} 条`],
      hmi: v => [v.speaking ? "语音播报中" : "语音空闲", `音频焦点 ${v.audio_focus}`, v.recognized_text ? `模拟识别：${v.recognized_text}` : `通知 ${v.notifications.length} 条 · 模拟音频`],
      profile: v => [v.active || "默认配置", `已保存 ${Object.keys(v.saved).length} 份`, "保存与恢复座舱偏好"],
      perception: v => [Object.keys(v.latest).length ? "已有感知事件" : "等待感知输入", `历史事件 ${v.history.length} 条`, "浏览器输入来源：模拟事件"],
    };
    this.get("domain-cards").replaceChildren(...Object.entries(this.names).map(([key, name], index) => {
      const card = document.createElement("article"); card.className = "domain-card";
      const heading = document.createElement("h3"); heading.textContent = `${String(index + 1).padStart(2, "0")} / ${name}`; card.append(heading);
      summaries[key](d[key]).forEach((text, i) => { const line = document.createElement(i === 0 ? "strong" : "p"); line.textContent = text; card.append(line); });
      const details = document.createElement("details"); const summary = document.createElement("summary"); summary.textContent = "查看原始状态";
      const pre = document.createElement("pre"); pre.textContent = JSON.stringify(d[key], null, 2); details.append(summary, pre); card.append(details);
      return card;
    }));
    const receipts = this.get("command-receipts"); receipts.replaceChildren();
    if (!cockpit.commands.length) { const empty = document.createElement("p"); empty.className = "empty-evidence"; empty.textContent = "发起一个任务，查看命令回执及实际状态。"; receipts.append(empty); }
    cockpit.commands.slice(-12).reverse().forEach(command => {
      const uncertain = !!command.data?.outcome_unknown;
      const row = document.createElement("details"); row.className = `receipt ${uncertain ? "uncertain" : command.success ? "success" : "failure"}`;
      const summary = document.createElement("summary"); const receipt = command.data?.receipt;
      summary.textContent = `${uncertain ? "结果待核验" : command.success ? "完成" : "失败"} · ${receipt?.name || "车机命令"} · ${command.message}`;
      const pre = document.createElement("pre"); pre.textContent = JSON.stringify({receipt, verified_state: command.data?.verified_state, error: command.error}, null, 2);
      row.append(summary, pre); receipts.append(row);
    });
    this.get("cockpit-events").replaceChildren(...cockpit.events.slice(-6).reverse().map(event => {
      const row = document.createElement("div"); row.textContent = `v${event.revision} · ${event.simulation_time}s · ${event.type}${event.name ? " / " + event.name : ""} · ${this.names[event.domain] || event.domain || "环境"}`; return row;
    }));
  }
}
