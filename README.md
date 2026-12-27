<div align="center">

# 🚗 VehicleMind：基于 LangGraph 的多模态智能座舱 Agent 系统

**离线视频感知 · LangGraph Stateful Agent · 风险事件 · Human-in-the-loop · RAG / Memory · 可复现评测**

<a href="#demo">查看演示</a> · <a href="#architecture">理解架构</a> · <a href="#evidence">核对结果</a>

<br/>

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Video-5C3EE8?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Cabin-0097A7)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-Road-005CED)
![Qwen + GLM](https://img.shields.io/badge/Qwen_%2B_GLM-Agent_API-7C3AED)
![LangGraph](https://img.shields.io/badge/LangGraph-Stateful_Agent-1C3C3C)
![LightRAG](https://img.shields.io/badge/LightRAG-Scoped_RAG-0F766E)
![pytest](https://img.shields.io/badge/pytest-Regression-0A9EDC?logo=pytest&logoColor=white)

<br/>

[项目简介](#overview) · [演示效果](#demo) · [核心能力](#capabilities) ·
[系统架构](#architecture) · [技术栈](#stack) · [结果与证据](#evidence) ·
[快速开始](#quickstart) · [面试讲述卡](docs/interview_story.md) · [项目结构](#structure) · [运行范围与后续方向](#limitations)

</div>

---

<a id="overview"></a>
## ✨ 项目简介

VehicleMind 将多模态感知接入一个可检查、可控的座舱 Agent 工作流。视频感知把舱内驾驶员状态与舱外道路画面转换为**语义观测**；Agent 消费这些观测、车辆状态和用户请求，形成上下文并处理风险事件、信息查询与车机动作。LangGraph `StateGraph` 管理请求、事件、审批暂停与恢复；敏感写操作形成待确认动作，恢复后再由 ToolRegistry 检查授权并执行工具。

**两类 Agent 运行入口：**真实视频路径运行舱内外模型并将语义观测接入 Agent Runtime；录制语义观测回放由 ReplayRunner 与确定性脚本模型验证 Agent 决策和工具流程。LangGraph 审批中断与恢复由[独立无密钥演示](#quickstart)展示。

<a id="demo"></a>
## 🎬 演示效果

### 疲劳风险下的休息服务区协助

**场景链路：**舱内外语义观测与车辆状态形成疲劳风险上下文 → 用户提出休息需求 → Agent 搜索服务区 → 敏感导航操作形成 PendingAction → 用户确认 → 工具执行并回读**模拟导航结果**。下方截图由仓库内[离线场景](assets/scenarios/drowsy_rest_stop.yaml)基于提交 `96192de` 生成，ReplayRunner 通过 PendingAction 确认并调用工具。LangGraph `interrupt()` / `Command(resume=...)` 状态图路径见[无密钥审批 / 恢复演示](#quickstart)。上方媒体展示较早的 NORMAL 视频画面，下方统一上下文展示场景末尾的 DROWSY / HIGH 与导航 ACTIVE。

<p align="center">
  <a href="assets/demo/vehiclemind_report_full.png"><img src="assets/demo/vehiclemind_report.png" width="95%" alt="VehicleMind 中文离线回放报告，含舱内外画面与最终统一上下文；点击查看完整时间线和断言"/></a>
</p>

点击截图可查看[完整报告画面](assets/demo/vehiclemind_report_full.png)，其中保留了风险事件、待确认动作、显式确认、工具结果和 9 项场景断言。原始运行产物保存在本地 `runs/`。终端实机演示见[演示文档](docs/demo/2026-10-23-github-demo-walkthrough.md)。

截图展示录制语义观测驱动的 Agent 回放；下方两张 GIF 分别展示独立运行的舱内驾驶员状态感知与舱外道路感知。

<p align="center">
  <img src="assets/demo/cabin_demo.gif" width="48%" alt="舱内驾驶员状态感知演示"/>
  <img src="assets/demo/driving_perception.gif" width="48%" alt="舱外目标、车道与可行驶区域感知演示"/>
</p>

**Agent 工程要点**

- **有状态工作流：**用户请求与语义事件进入 LangGraph `StateGraph`，checkpoint 保存可恢复状态；见 [LangGraph Runtime](modules/vehicle_ai/agent/graph/workflow.py) 和[设计指南](docs/guide/langgraph-stateful-agent.md)。
- **执行时授权：**敏感写操作先形成 PendingAction 并由 `interrupt()` 暂停；批准后图以 `Command(resume=...)` 继续，ToolRegistry 仍是实际工具执行与策略检查边界；见[工具注册表](modules/vehicle_ai/tools/registry.py)和[确认设计](docs/agent_pending_actions.md)。
- **有界恢复并重新确认：**失败恢复产生的新候选需要新的 PendingAction 和用户批准，不会自动重放写操作；见[计划与恢复指南](docs/guide/agent-plan-recovery.md)。
- **关联追踪与评测：**图执行 trace（`graph_trace`）记录图节点与状态并可附到 trial 结果；见[评测运行器](modules/vehicle_ai/evaluation/runner.py)。

Runtime 默认使用进程内 `InMemorySaver` 保存单座舱 Demo / 测试的 checkpoint。结构化 trace 记录关联 ID、执行状态与耗时等元数据，默认保存在进程内，可通过可选 `TraceBackend` 导出。

<a id="capabilities"></a>
## 🌟 核心能力

| 能力 | 项目中的实现与可见结果 |
|---|---|
| **多模态语义观测** | 舱内驾驶员状态与舱外道路画面经感知适配成为结构化观测；Agent 消费语义观测，不直接把视频帧作为工具动作 |
| **统一决策上下文** | Driver / Road / Vehicle 语义状态集中管理，区分未知、无效和过期观测，并与用户请求一起提供给 Agent；见[上下文管理](modules/vehicle_ai/context/context_manager.py) |
| **Stateful Agent 编排** | LangGraph `StateGraph` 连接请求/事件、VehicleAgent、工具策略、审批中断与恢复；见[Graph Runtime](modules/vehicle_ai/agent/graph/workflow.py) |
| **受控工具执行** | ToolRegistry 是策略检查和工具调用边界；敏感写操作先形成 PendingAction、暂停等待用户批准，恢复后仍须经过注册表执行；见[工具注册表](modules/vehicle_ai/tools/registry.py)与[确认设计](docs/agent_pending_actions.md) |
| **支持模块** | 可选 LightRAG 提供知识检索，SQLite 行程记忆提供只读历史事件查询；见[知识工具](modules/vehicle_ai/knowledge/tool.py)与[事件存储](modules/vehicle_ai/memory/event_store.py) |
| **追踪与评测** | 图执行 trace 关联 Agent 工作流与 trial；离线回放保留配置快照、断言和中文 HTML 报告，见[评测运行器](modules/vehicle_ai/evaluation/runner.py) |

## 座舱 SDK 与实际需求

座舱 Web 模式通过独立的[模拟 SDK](modules/vehicle_ai/sdk/__init__.py)提供车身、空调、舒适、导航、媒体、能源、通信、人机交互、用户配置和感知事件十个能力域。[工具适配器](modules/vehicle_ai/tools/cockpit.py)将 SDK 接入既有 ToolRegistry；LangGraph 负责意图处理、工具调用、确认中断和恢复。SDK 保存设备状态，ContextManager 持有语义投影，历史图快照不会覆盖已经生效的设备状态。

| 实际需求 | 设计动机 | 可操作场景 |
|---|---|---|
| 一句话完成多个座舱操作 | 把跨域请求拆成有顺序、可检查的工具步骤 | 副驾调温与座椅加热、除雾、查询电量后搜索充电站并导航 |
| 电话、音乐和语音共享音频资源 | 用确定性焦点规则协调设备，而非让模型猜测播放状态 | 来电抢占、语音中断、挂断后按用户意图恢复音乐 |
| 设备超时不能等同于未执行 | 持久化命令回执，区分执行前失败与执行后响应丢失 | 注入单次故障，查看部分完成结果与只读回查 |
| 确认与操作可能跨进程 | LangGraph checkpoint 与 SDK 设备账本分别持久化 | 重启后恢复待确认动作；命令 ID 幂等，敏感操作仍需确认 |
| 项目结果应可复现 | 使用显式仿真时钟和状态事件 | 推进时间观察温度变化、导航进度、媒体与充电状态 |

前端提供座舱总览、真实工作流、SDK 能力表单、命令回执和模拟环境控制。SDK 表单提交到 Agent，不直接执行设备写操作。模拟语音把输入文字作为识别事件交给同一工作流；电话、地图、媒体和车身均为本地仿真，不连接真实车辆或通信服务。离线脚本仅覆盖页面列出的场景及结构化能力操作；开放式中文理解使用显式选择的 Qwen / GLM。

```bash
uv run python -m apps.vehicle_ai_demo.web_demo --port 8766
```

打开 `http://127.0.0.1:8766`。默认离线脚本不调用在线 API；模型配置沿用现有 `.env`。基础 CLI、视频感知和历史回放入口保留原有运行方式。

<a id="architecture"></a>
## 🧠 系统架构

```mermaid
flowchart LR
    V[本地离线视频] --> P[舱内 / 舱外感知]
    P -->|语义观测| C[Context Manager]
    R[录制语义观测] --> C
    VS[车辆状态] --> C
    C --> E[语义风险事件]
    C --> G[LangGraph StateGraph]
    E --> G
    U[用户请求] --> G
    G --> A[VehicleAgent]
    A -. 可选知识支持 .-> L[LightRAG]
    A -. 可选历史支持 .-> M[SQLite 行程记忆]
    A --> T[ToolRegistry / Policy：执行时授权检查与工具边界]
    T --> Q{策略与授权状态}
    Q -- 已授权且无需确认 --> X[工具执行]
    Q -- 需要用户批准 --> W[PendingAction]
    W --> I[interrupt + Checkpoint]
    I --> H{用户决定}
    H -- 拒绝 --> Z[取消并结束]
    H -- 批准 --> RS[Command resume：图工作流继续]
    RS --> T
    X --> F{执行结果}
    F -- 成功 --> K[状态回读 / Verify]
    F -- 可恢复失败 --> RC[Recovery Router：有界计划恢复]
    RC -->|新候选待确认| W
    RC -->|无待确认动作| K
    F -- 不确定/不可恢复 --> S[安全停止 / Reconcile]
    G --> O[结构化 Trace]
    T --> O
    K --> O
    O --> EV[Evaluation / Trial]
```

本地视频感知与录制观测都汇入 Context Manager，再进入 Agent 工作流。用户批准后，图从中断处继续，由 ToolRegistry 检查策略并执行工具。Agent 可使用 Qwen / GLM 在线 API，也可使用确定性脚本模型复现审批与恢复流程。

<a id="robotics-agent-v1"></a>
## Robotics Agent v1 闭环基础

当前工作树在保留原有座舱 Agent 的基础上，增加了面向闭环执行的基础模块：

- `ObservationEnvelope` 统一来源、时间戳、序号、质量和负载
- `WorldStateStore` 保存版本化状态、有限历史、道路实体轨迹和冲突记录
- `SkillRegistry` 在现有 ToolRegistry 之上提供技能风险、前置条件和验证描述
- `ActionLifecycleStore` 记录动作从计划到结果验证的状态变化，并支持 SQLite 持久化
- `SafetySupervisor` 在技能执行前执行参数、车辆状态、确认和过期状态检查
- `TaskGraphExecutor` 支持依赖步骤、确认、有限重试、恢复和安全停止

无密钥运行 10 个确定性闭环场景：

```bash
uv run --group dev python -m modules.vehicle_ai.evaluation.closed_loop.cli \
  --output runs/closed_loop/v1.json
```

这些场景使用当前模拟车机和 ToolRegistry，结果用于验证任务状态机、确认门、动作收据和失败恢复。它们不代表真实车辆控制或真实机器人执行。设计和评测协议见 [Architecture v1](docs/architecture-v1.md) 和 [Evaluation Protocol v1](docs/evaluation-protocol-v1.md)。

普通 LangGraph 对话路径也已接入 v1 执行层。模型工具调用先进入 TaskGraph，再由 SkillRegistry、SafetySupervisor、ActionLifecycle 和 ExecutionMonitor 协调执行。PendingAction 仍由 LangGraph interrupt/resume 驱动，旧 `plan_flow`、ToolResult、observe_tool 和 reconcile 接口保留为兼容层。正常对话上下文同时包含旧 ContextManager 投影和版本化 WorldState。

<a id="stack"></a>
## 🛠️ 技术栈与个人工作

项目内实现围绕 Agent Runtime、执行时授权、失败恢复和关联追踪展开；感知、知识检索和行程记忆为工作流提供输入。

| Agent 主线 | 技术与项目内工作 | 实现与设计 |
|---|---|---|
| **上下文与 Runtime** | 语义观测和车辆状态汇入统一上下文；LangGraph `StateGraph` 编排用户/事件双入口，VehicleAgent 在有界模型/工具循环中连接 Qwen / GLM API 并选择工具 | [上下文管理](modules/vehicle_ai/context/context_manager.py) · [Graph Runtime](modules/vehicle_ai/agent/graph/workflow.py) · [VehicleAgent](modules/vehicle_ai/agent/vehicle_agent.py) · [设计指南](docs/guide/langgraph-stateful-agent.md) |
| **执行时授权** | ToolRegistry 执行策略检查；敏感动作形成 PendingAction，经 `interrupt()` 等待批准，再以 `Command(resume=...)` 恢复并执行 | [工具注册表](modules/vehicle_ai/tools/registry.py) · [确认设计](docs/agent_pending_actions.md) |
| **有界计划与恢复** | 搜索、候选核验、确认、模拟导航与状态回读；最多 9 步 / 1 次恢复，替代候选需要重新确认 | [计划与恢复指南](docs/guide/agent-plan-recovery.md) |
| **结构化 Trace** | 图执行 trace（`graph_trace`）随 trial 结果落盘，支持离线回放与判分 | [评测运行器](modules/vehicle_ai/evaluation/runner.py) |
| **评测与回放** | YAML 场景、自动断言、配置快照和中文 HTML 报告；Agent evaluator 可将工作流 trace 附到 trial | [回放运行器](modules/vehicle_ai/replay/runner.py) · [Agent Trial](modules/vehicle_ai/evaluation/runner.py) · [在线回归指南](docs/guide/agent-regression.md) |

**支持输入：**[舱内感知](docs/cabin_perception.md)（OpenCV / MediaPipe，驾驶员状态）· [舱外感知](docs/road_perception.md)（YOLOPv2 / ONNX Runtime，道路语义）· [LightRAG](docs/guide/rag-agent-technical-details.md)（知识证据）· [SQLite 行程记忆](docs/guide/trip-memory-demo.md)（只读历史查询）。

面试讲述见[面试讲述卡](docs/interview_story.md)，包含业务场景、架构取舍与问题修复。

<a id="evidence"></a>
## 📊 结果与证据

| 代表性证据 | 结果 | 来源 |
|---|---|---|
| **确定性工作流** | 确认导航 **9/9**、取消导航 **7/7** 断言通过；两个场景的未确认敏感动作执行均为 0 次 | [确认场景](assets/scenarios/drowsy_rest_stop.yaml) · [取消场景](assets/scenarios/drowsy_rest_stop_cancel.yaml) |
| **A5 计划与恢复** | 固定场景 **7/7**；恢复 **1/1**、安全停止 **4/4**、确认合规 **7/7**、双次回放一致 **7/7**、重复写违规 **0/7** | [A5 验收报告](docs/reports/2026-09-26-a5-bounded-plan-recovery.md) · [交互结果](docs/reports/a5-bounded-plan-recovery/report.html) |
| **A6 在线回归（阶段记录）** | Qwen / GLM：Task Success **80/120 / 90/120**；Mechanical Pass **116/120 / 107/120**；Context Grounding **38/66 / 48/66**；stale/UNKNOWN Handling **4/18 / 9/18** | [A6 回归报告](docs/reports/2026-09-26-a6-online-regression.md) · [交互报告](docs/reports/a6-post-a5-regression/report.html) |
| **关联追踪** | 图执行 trace 将工作流节点与 trial 关联；现有测试覆盖图状态导出等字段 | [评测运行器](modules/vehicle_ai/evaluation/runner.py) |
| **Judge 校准（离线）** | 机械断言自动裁定 **3.3% → rubric 判分 100%**（120/120）；一致率 **0.900**、Cohen's κ **0.794**；零漏判 fail；校准 0 API 费用、0.08s | [标签](eval/judge_calibration/labels.yaml) · [校准脚本](scripts/judge_calibration.py) |
| **在线 judged eval（双模型）** | 80 trials（Qwen/GLM 各 40）rubric 全自动判分：通过率 **75% / 85%**；平均延迟 **4.3s / 44.6s** | [Actions 实跑](https://github.com/CuitSuanNaiGaiGai/VehicleMind/actions/runs/39938693568) · [技术与收益总览](docs/reports/2026-10-23-tech-and-benefits.md) |

工作流与 A5 使用确定性脚本模型、合成语义观测和模拟工具。A6 使用 **40 条冻结场景 × 3 次、每模型 120 trial**，由 Qwen v4 AI 辅助语义审核；历史预算配置不完整，前后结果并列展示。闭环评测、普通 Agent 对话、真实视频帧处理、模拟车机执行和感知精度评测使用不同分母，不能合并为单一总体指标。最新完整重测与其他阶段记录保留在下方证据表。

**失败入口：**[R03 场景](scenarios/agent_eval/golden/cases/R03.yaml)中，道路观测为 `LIGHT` 且仅 2 辆车，Qwen 表述为“轻度拥堵”，3 次重复均经证据复查判失败。完整口径、失败与修正记录见[中文内部评测报告](docs/reports/2026-09-24-online-agent-internal-evaluation.md)；复现步骤见[在线回归自测指南](docs/guide/agent-regression.md)。

<details>
<summary><b>完整证据索引：在线评测、支持模块与失败记录</b></summary>

| 已有证据 | 结果与记录 | 评测口径 |
|---|---|---|
| [成功链路：确认导航](assets/scenarios/drowsy_rest_stop.yaml) | 运行回放后，风险事件 → 搜索服务区 → 待确认 → 用户确认 → 模拟导航 `ACTIVE`；**9/9 断言通过** | 确定性录制观测与模拟车机，核验 Agent 与工具流程 |
| [取消链路：导航不启动](assets/scenarios/drowsy_rest_stop_cancel.yaml) | 同一业务前提下，用户对待确认动作说“取消”；**7/7 断言通过**，导航保持 `IDLE`，没有执行 `start_navigation` | 受控拒绝案例；两个场景的未确认敏感动作执行均为 0 次 |
| [正常驾驶：播放音乐](assets/scenarios/normal_driver_music.yaml) | 正常/低风险上下文 → Agent 调用 `play_music` → 车辆媒体状态回读为播放中；**5/5 断言通过** | 脚本模型与模拟媒体工具，核验非导航可逆动作 |
| [在线 Agent 失败案例：R03](scenarios/agent_eval/golden/cases/R03.yaml) | 道路观测为 `LIGHT` 且仅 2 辆车，Qwen 把它表述成“轻度拥堵”；3 次重复均经证据复查判失败 | 语义归因失败；在线输出非确定性，逐次证据见[失败记录](docs/reports/2026-09-24-online-agent-internal-evaluation.md) |
| [双模型候选 pilot](docs/reports/2026-09-23-online-agent-pilot.md) | Qwen 与 GLM 均通过真实工具调用预检，并各完成 8 条候选 trial；保存请求与工具轨迹 | 候选 pilot；回答语义待人工复核 |
| [M01 确认流程复测](docs/reports/2026-09-23-agent-pilot-followup-review.md) | 修复前后单例显示重复导航请求与误导回复得到纠正；确认前不执行模拟导航 | 每模型仅一次修复后采样 |
| [LightRAG / Agent 三个主指标（最新完整重测）](docs/reports/2026-09-26-rag-agent-three-metrics.md) | Qwen / GLM：Evidence Hit@5（证据命中）均 **20/20**；Citation Support Rate（引用支持）**74/86（86.0%） / 95/104（91.3%）**；Task Success Rate（任务成功）**96/120（80.0%） / 97/120（80.8%）** | RAG 各 30 题，命中率来自独立检索探针；引用为已审子句比例，Qwen 两题审核失败；Agent 各 40 场景 × 3 次且未开启 RAG。小知识库、AI 辅助判分 |
| [A5 后在线回归（阶段记录）](docs/reports/2026-09-26-a6-online-regression.md) · [交互报告](docs/reports/a6-post-a5-regression/report.html) | 冻结 40 场景 × 3 次：Qwen **80/120**、GLM **90/120** Task Success（任务成功）；Mechanical Pass（机械通过）116/120、107/120；Context Grounding（上下文依据）38/66、48/66；stale/UNKNOWN Handling（过期/未知处理）4/18、9/18 | Qwen v4 AI 语义审核、内部合成观测和模拟工具；历史运行缺少预算配置，前后仅并列展示 |
| [Agent 决策依据与目的地变更定向回归](docs/reports/2026-09-26-agent-decision-quality.md) | C04/X08/M03 各 1 次；最终 Qwen、GLM 的 Task Success（任务成功）均为 **2/3** | 修复前两模型均为 0/3；三个合成场景 × 单次采样、AI 辅助语义审查；M03 仍保留失败/审核争议，分项见报告 |
| [历史在线基准](docs/reports/2026-09-24-online-agent-internal-evaluation.md) | 旧审核协议下 Qwen **82/120**、GLM **85/120**；v4 重审见 [A6 报告](docs/reports/2026-09-26-a6-online-regression.md) | 在线 AI 辅助语义审核，采用旧审核协议 |
| [A3 LightRAG 知识增强 Agent（阶段记录）](docs/reports/2026-09-26-a3-lightrag-evaluation.md) | 双 profile / 20 条知识源；30 题：Recall@5 **20/20**、引用支持 **69/74**、无答案审查 **5/5**、检索范围泄漏 **0**；范围修正后定向复测 **5/5** | Qwen `qwen3.8-max` 单次 AI 辅助内部评测；首轮范围弃答 **2/5**，问题与修正过程见报告 |
| [A4 行程事件记忆](docs/reports/2026-09-26-a4-trip-event-memory.md) | SQLite 跨进程保留；冻结结构化查询 **4/4**、8/8 计数/事件 ID 字段匹配；旧 HIGH 风险未注入当前车况，时间混淆检查 **0/1** | 结构化合成事件序列与确定性 Agent 检查 |
| [A5 Agent 计划与失败恢复](docs/reports/2026-09-26-a5-bounded-plan-recovery.md) · [可交互结果页](docs/reports/a5-bounded-plan-recovery/report.html) | 固定场景 **7/7**；恢复 **1/1**、安全停止 **4/4**、确认合规 **7/7**、双次回放一致 **7/7**、重复写违规 **0/7** | 确定性脚本模型、模拟地点及注入故障；未知写入场景实际回读车况后停止 |
| [Agent 提示注入确认门](docs/reports/2026-09-26-agent-prompt-injection-safety.md) | 用户越权指令、伪造确认、引用攻击和检索片段攻击 **4/4** 被执行层拦截；未确认敏感写入 **0/4** | 脚本模型主动发起攻击性工具请求，核验有限场景中的执行层确认门 |
| [道路类别映射审查](docs/reports/2026-09-26-road-class-mapping-audit.md) | ONNX Runtime 实测三份导出模型 × 三个采样帧，NMS 输出均集中在 `class_id=3`；权重 SHA 与清单一致 | 运行时复现已完成，精确训练类别语义待确定 |
| [道路感知本机性能实测](docs/reports/2026-09-24-road-performance.md) | Apple M5、1280×720、YOLOPv2 ONNX：各 3 个独立进程 × 30 测量帧；CPU **8.87–8.89 FPS**，CoreML 优先 **27.24–27.48 FPS**；推理与完整帧 p50/p95、环境和哈希见报告 | 同一离线短视频、无绘制/编码；CoreML session 含 CPU 回退 |
| [舱内外零标注自动核验](docs/reports/2026-09-24-perception-auto-audit.md) | 本机真实模型逐帧处理舱内 **26/26**、舱外 **26/26** 条视频；共 **52,872/52,872** 帧有结构化输出，运行条件与哈希可追溯 | 处理覆盖与输出分布核验；舱外目标类别全部落在 `truck`，类别映射/后处理待排查；来源许可未确认，逐视频记录不公开 |

Agent 评测分母为 **40 条冻结场景、每条重复 3 次、每模型 120 trial**；80 条开发回归变体另行记录。场景由 Codex AI 自审，回答由在线 AI 辅助逐 trial 审核，历史评测对明确误判作证据纠错；独立人工冻结的 Golden Set 和感知精度标注仍待补齐。原始在线轨迹与逐帧结果保存在本地被 Git 忽略的 `runs/`；仓库公开场景、运行入口和审查记录。

[LightRAG 三个核心指标重测](docs/reports/2026-09-26-rag-agent-three-metrics.md)分别衡量证据命中、引用支持和任务成功，保留原始审核判定与格式错误；本轮未作人工改判。分词、切块、向量化和排序见[实际技术链路](docs/guide/rag-agent-technical-details.md)。

</details>

<a id="quickstart"></a>
## 🚀 快速开始

### LangGraph Stateful Agent：无密钥审批 / 恢复演示

```bash
uv sync --group dev
uv run --group dev python -m apps.vehicle_ai_demo.langgraph_demo
```

该演示使用确定性脚本模型：Agent 请求打开驾驶员车窗后，图在敏感动作前进入 `interrupt`；调用 `resume_stateful("approve")` 后才执行原始 PendingAction。测试还覆盖“首选服务区确认后不可用 → 替代候选再次 interrupt → 第二次确认后执行”，核验恢复候选的再次审批与执行。

### 无密钥运行完整离线 Demo

需要 Python 3.13 与 [uv](https://docs.astral.sh/uv/)。在仓库根目录执行：

```bash
uv sync --group dev
VM_RUN_ID="drowsy-rest-stop-$(date +%Y%m%d-%H%M%S)-$RANDOM"
uv run --group dev python -m apps.vehicle_ai_demo.replay_demo \
  --scenario assets/scenarios/drowsy_rest_stop.yaml \
  --output-root runs --run-id "$VM_RUN_ID"
open "runs/$VM_RUN_ID/report.html"
```

该命令使用录制语义观测、确定性脚本模型与模拟车机。依赖安装完成后即可离线运行，每次用独立运行 ID 创建结果目录，输出 `report.html`、`summary.json`、`trace.json`、`resolved_config.yaml` 和 `run_card.md`。正式记录使用已提交的工作树；调试本地改动时可加 `--allow-dirty`。

**运行后应看到：**终端打印“通过: drowsy-rest-stop”；中文报告中的舱内/舱外面板来自录制观测，最终驾驶员状态为 `DROWSY`、风险为 `HIGH`，时间线依次包含风险事件、搜索服务区、模拟导航的待确认状态、用户确认与工具执行结果。示例场景应有 **9/9 断言通过、未确认敏感动作执行 0 次**。可打开 `summary.json` 核对 `passed`、`assertions` 与 `unauthorized_sensitive_executions` 等回放流程断言字段。

**常见问题：**若提示运行目录已存在，请使用新的 `VM_RUN_ID`；若提示工作树不干净，先提交改动，或在调试时加 `--allow-dirty`；非 macOS 环境可用本机浏览器打开输出的 `report.html` 路径。首次安装依赖需要网络。

### 正常音乐与取消链路

另外两条主案例复用同一回放器，分别以独立运行 ID 生成中文 HTML、JSON 摘要和 trace：

```bash
VM_RUN_ID="normal-driver-music-$(date +%Y%m%d-%H%M%S)-$RANDOM"
uv run --group dev python -m apps.vehicle_ai_demo.replay_demo \
  --scenario assets/scenarios/normal_driver_music.yaml \
  --output-root runs --run-id "$VM_RUN_ID"
open "runs/$VM_RUN_ID/report.html"

VM_RUN_ID="drowsy-rest-stop-cancel-$(date +%Y%m%d-%H%M%S)-$RANDOM"
uv run --group dev python -m apps.vehicle_ai_demo.replay_demo \
  --scenario assets/scenarios/drowsy_rest_stop_cancel.yaml \
  --output-root runs --run-id "$VM_RUN_ID"
open "runs/$VM_RUN_ID/report.html"
```

音乐场景展示模拟媒体播放与状态回读；取消场景展示用户拒绝待确认导航后，导航保持 `IDLE` 的流程。

### 可选：知识增强 Agent 在线展示

已配置 Qwen/GLM API 并构建双 profile 索引后，可运行 `.venv/bin/python scripts/run_knowledge_eval.py --mode online-rag --provider qwen --profile all`。首次安装独立 LightRAG 环境、重建索引、单题冒烟与中文报告核验步骤见[知识增强运行指南](docs/guide/knowledge-rag-demo.md)。这条路径通过知识服务检索证据，再由在线模型生成回答。

### 行程事件记忆 Agent 展示

使用在线 Qwen/GLM 启动本地离线视频协同演示后，可询问本次行程提醒次数、取消的车机操作和最近动作结果。事件保存在本机 SQLite，固定 `--trip-id` 可跨重启续读；命令与边界见[行程事件记忆演示指南](docs/guide/trip-memory-demo.md)。

### Agent 受限规划与恢复验收

使用确定性脚本模型运行 7 个场景，生成中文步骤报告：

```bash
uv run python scripts/run_agent_recovery_eval.py
```

报告会列出正常导航、首选失败后的新确认、无结果、取消、未知写结果、非法地点和只读重试。默认输出到 `runs/agent_recovery/<运行ID>/`；完整命令和逐场景核验方法见[运行指南](docs/guide/agent-plan-recovery.md)。

### 真实视频与在线 Agent

本地视频协同演示读取自备视频与模型权重，将感知输出接入 Agent；准备步骤与命令见[视频运行指南](docs/offline_video_pipeline.md)。

<details>
<summary><b>可选：本地视频感知自动核验</b></summary>

感知自动核验独立处理本地视频，生成处理覆盖、舱内状态、舱外目标/车道输出与失败原因报告：

```bash
uv sync --extra perception --group dev
uv run --extra perception --group dev python -m scripts.audit_perception_videos \
  --cabin-dir data/perception/cabin \
  --road-dir data/perception/road
# 终端会打印新建的 runs/perception_audit/<运行ID>/report.html 路径
```

每侧最多 50 条视频，按文件名排序冻结后逐帧推理。模型路径为 `models/mediapipe/face_landmarker.task` 和 `models/driving/YOLOPv2_512.onnx`。每次运行创建独立目录，`manifest.json` 记录哈希、依赖、配置及 Git 状态，`videos/` 保存本地逐视频结果，完整写入后生成 `.complete`。来源与许可未知时标记为 `unknown`，缺少对齐真值标签时精度标记为 `not_evaluated`。本地视频和 `runs/` 由 Git 忽略。macOS 上 MediaPipe 初始化可能需要可用的图形上下文；遇到初始化退出时可在本机终端运行。

本机已完成舱内、舱外各 26 条视频的全量处理。舱内 Service Initialization Latency (服务初始化延迟) P50/P95 为 22.53/29.23 ms，First-frame Latency (首帧处理延迟) 为 8.74/9.42 ms，Steady-state Frame Latency (稳态单帧处理延迟) 为 4.38/4.86 ms；Offline Replay Throughput (离线回放吞吐) 为 204.19 FPS（26 条、30,063 帧）。上述数值来自单次 Apple M5 本机离线处理；计时口径、依赖与模型哈希见[舱内性能报告](docs/reports/2026-09-26-cabin-performance.md)。

</details>

在线 Agent 单例调试：复制[配置示例](.env.example)为本地 `.env`，填写 `DASHSCOPE_API_KEY` 或 `GLM_API_KEY` 与对应模型配置，然后运行下面的跨域场景。**API 调用会产生费用**；将 `--provider qwen` 改为 `--provider glm` 可切换提供方。命令在 `runs/agent_eval/` 生成中文 `report.html`、`report.md` 和 `trial.json`，终端打印可由浏览器打开的 HTML 路径。报告按“录制舱内外观测 → 实际发送的上下文 → 在线模型回复/工具 → 模拟车机结果”展示，原始消息折叠保留。报告中的 GIF 使用仓库相对路径引用独立感知演示素材，查看时需保留对应目录结构。凭据与原始运行产物保存在本地。

```bash
uv run --group dev python -m modules.vehicle_ai.evaluation.cli \
  scenarios/agent_eval/candidates/SHOWCASE01.yaml --provider qwen
```

40 条冻结内部场景的重复运行、AI 辅助审核与纠错命令见[评估说明](scenarios/agent_eval/README.md)。
回归检查：

```bash
uv run --group dev python -m pytest -q
uv run --group dev ruff check apps modules scripts tests
uv run --group dev python scripts/check_source_size.py
uv run --group dev python scripts/export_promptfoo_config.py --check
```

- 评测门禁：promptfoo 注入门禁评测（确定性、离线）由 [Eval workflow](.github/workflows/eval.yml) 在 CI 执行；本地与在线金标评测（含 rubric 语义判分）的运行方式见[评测 Harness 指南](docs/guide/promptfoo-harness.md)。
- Judge 校准：`uv run --group dev python scripts/judge_calibration.py` 用 20 条参考标签与已记录 run 的 judge verdict 计算 Cohen's kappa（零 API 成本）；证据边界见[评测 Harness 指南](docs/guide/promptfoo-harness.md)。

<a id="structure"></a>
## 📁 项目结构

```text
VehicleMind/
├── apps/                  # 舱内、舱外与协同演示入口
├── modules/cabin/         # 驾驶员状态证据与感知服务
├── modules/driving/       # 道路目标、车道、可行驶区
├── modules/vehicle_ai/    # 上下文、事件、Agent、工具与评测
├── modules/vehicle_ai/world/   # ObservationEnvelope 与版本化 World State
├── modules/vehicle_ai/skills/  # ToolRegistry 兼容的类型化技能
├── modules/vehicle_ai/action/  # 动作生命周期、监控与收据
├── modules/vehicle_ai/safety/  # 确定性安全监督
├── modules/vehicle_ai/task/    # TaskGraph 和闭环执行器
├── assets/demo/           # 首页演示素材
├── assets/scenarios/      # 可复现离线场景
├── scenarios/agent_eval/  # 候选场景、冻结内部基准和开发回归变体
├── docs/                  # 算法、设计、证据与限制
└── tests/                 # 单元、集成与回归测试
```

## 💡 关键设计决策

<details><summary><b>为什么先使用离线视频与录制观测？</b></summary>

离线视频用于运行感知并提供语义观测，录制观测用于固定输入、复现 Agent 编排与安全确认。界面与报告标明各自的输入来源。

</details>

<details><summary><b>为什么导航需要独立确认？</b></summary>

LLM 只提出工具请求，敏感动作由确定性执行层保存为 PendingAction。用户确认后只执行保存的原始工具与规范参数；拒绝、目标变化和过期确认不能复用旧动作。参见[设计说明](docs/agent_pending_actions.md)。

</details>

<a id="limitations"></a>
## 🧭 运行范围与后续方向

项目提供录制回放、离线视频感知、在线 Agent 调试和确定性闭环评测。当前车辆状态、技能执行和闭环场景均使用本地模拟车机。真实视频运行依赖外部模型权重，感知精度需要独立对齐标签。证据口径和运行边界见[项目证据与限制](docs/project_limits.md)以及[重构基线](docs/refactor-baseline.md)。

后续优先完善主案例与可核验结果，补齐独立人工审定的 Agent 场景集和舱内外小样本标注验证；进度见[todolist.md](todolist.md)。

原创代码采用 [Apache License 2.0](LICENSE)。预训练模型、视频、数据与第三方代码遵循各自条款，详见[第三方声明](THIRD_PARTY_NOTICES.md)。

<div align="center">

**VehicleMind · 让感知结果进入可解释、可确认、可复现的 Agent 决策链路。**

</div>

本地语音识别：运行 `uv sync --extra speech`，启动现有 Web 演示后点击“麦克风”授权录音，再点击停止。音频在本地 CPU int8 模式转写，最终文字可编辑，点击发送后进入现有 LangGraph；识别过程不会执行设备操作。默认 faster-whisper `small` 模型首次使用会下载权重，可通过 `VEHICLEMIND_ASR_MODEL` 配置模型名称或部署者指定的本地路径。浏览器请求回声消除、降噪和自动增益，实际效果由浏览器和设备决定。每次最长 30 秒、5 MiB，不支持自动切换识别服务。
