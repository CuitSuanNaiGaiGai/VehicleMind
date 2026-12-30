# VehicleMind

## 让座舱 Agent 完成任务，而不是只调用一次工具

面向智能座舱的多模态 Robotics Agent。

[架构](#architecture) · [快速开始](#quickstart) · [评测结果](#evaluation) · [项目结构](#structure) · [面试讲述卡](docs/interview_story.md)

VehicleMind 研究一个具体问题：当驾驶员、道路和车辆状态持续变化时，LLM 如何安全地完成一个跨多步的座舱任务。

一次工具调用只能提出动作。一个可用的座舱 Agent 还需要知道当前环境、保存正在执行的任务、拒绝不安全操作、验证结果，并在执行失败后继续处理任务。

VehicleMind 用 LangGraph、版本化 WorldState、Mission、TaskGraph、Skill Registry 和 SafetySupervisor，把这条链路做成可运行、可回放的本地模拟系统。

项目同时支持录制语义观测、真实视频管线和确定性闭环评测，用同一条任务链路检查状态、动作和结果。

## 三个核心场景

### 1. 疲劳后主动规划休息

```text
检测到驾驶员疲劳
→ 创建 RestStopMission
→ 查询附近休息地点
→ 请求用户确认
→ 开始导航
→ 回读导航状态
```

### 2. 行驶中拦截危险动作

```text
用户请求打开车门
→ 读取车辆状态
→ SafetySupervisor 拒绝
→ 不产生执行副作用
```

### 3. 执行失败后继续处理任务

```text
动作超时或候选失效
→ 保存失败状态
→ 有限重试或重新规划
→ 重新确认
→ 完成任务或安全停止
```

<a id="architecture"></a>
## Architecture

```mermaid
flowchart LR
    S[Cabin / Road / Vehicle Observation] --> W[Versioned WorldState]
    W --> E[Event Detection]
    E --> M[Mission]
    U[User Request] --> M
    M --> T[TaskGraph]
    T --> K[Typed Skill]
    K --> G[SafetySupervisor]
    G --> A[ActionLifecycle]
    A --> X[Simulated Cockpit / Tool Backend]
    X --> R[Execution Monitor]
    R --> W
    R --> D{Verified Result}
    D -->|complete| C[Mission Completed]
    D -->|failed| P[Replan or Retry]
    D -->|unknown| Q[Wait for Reconciliation]
    G -->|confirmation| I[PendingAction]
    I --> M
```

LLM 负责理解请求、提出任务和选择技能。确定性代码负责 WorldState、任务状态、参数校验、安全规则、用户确认、动作生命周期和执行结果验证。

## What runs today

- MediaPipe 舱内感知输出驾驶员状态和疲劳相关语义
- YOLOPv2 道路管线输出道路目标、车道和可行驶区语义
- LangGraph 处理对话、工具调用、PendingAction、interrupt 和恢复
- ObservationEnvelope 统一感知、车辆状态和回放输入
- WorldStateStore 保存版本、来源、质量、道路实体、冲突和过期状态
- MissionManager 支持主动建议、持久化任务、暂停、恢复、取消和时间线
- TaskGraphExecutor 支持依赖步骤、技能执行、结果回读、有限重试和重新规划
- SkillRegistry 管理带参数契约、风险等级和验证查询的技能
- SafetySupervisor 统一处理参数、车辆状态、确认和状态新鲜度
- ActionLifecycle 记录写动作从计划到结果验证的状态
- 本地 Cockpit SDK 提供确定性模拟车机、回执和故障注入

<a id="quickstart"></a>
## Demo

### 启动 Web Demo

```bash
uv sync --group dev
uv run --group dev python -m apps.vehicle_ai_demo.web_demo --port 8766
```

打开 [http://127.0.0.1:8766](http://127.0.0.1:8766)。

建议按这个顺序演示

1. 点击“驾驶员疲劳”
2. 在 Mission 面板接受建议
3. 搜索休息地点并确认导航
4. 点击“开始行驶”后请求打开车窗，观察安全拦截
5. 在模拟环境中注入工具故障，查看失败和恢复证据

Web 页面分为四个区域

- 对话和用户确认
- 座舱状态卡片与执行回执
- Mission 和模拟环境控制
- LangGraph 工作流、工具结果和状态证据

### 离线闭环回放

```bash
VM_RUN_ID="drowsy-rest-stop-$(date +%Y%m%d-%H%M%S)-$RANDOM"
uv run --group dev python -m apps.vehicle_ai_demo.replay_demo \
  --scenario assets/scenarios/drowsy_rest_stop.yaml \
  --output-root runs --run-id "$VM_RUN_ID"
open "runs/$VM_RUN_ID/report.html"
```

这个场景使用录制语义观测、确定性脚本模型和模拟车机，展示疲劳风险、搜索服务区、PendingAction、用户确认、模拟导航和状态回读。

每次用独立运行 ID 创建结果目录，报告输出到 `runs/<run-id>/`。

### Demo Preview

<p align="center">
  <img src="assets/demo/vehiclemind_report.png" width="95%" alt="VehicleMind 闭环回放报告"/>
</p>

<p align="center">
  <img src="assets/demo/cabin_demo.gif" width="48%" alt="舱内驾驶员状态感知演示"/>
  <img src="assets/demo/driving_perception.gif" width="48%" alt="道路感知演示"/>
</p>

### 闭环评测

```bash
uv run --group dev python -m modules.vehicle_ai.evaluation.closed_loop.cli \
  --output runs/closed_loop/v1.json
```

当前 v1.1 包含 10 个确定性场景，v1.2 Mission 包含 12 个确定性场景。

检查感知模型资产清单

```bash
python scripts/verify_assets.py --schema-only
```

## Evaluation

| Evidence | Result | Protocol |
|---|---:|---|
| Offline automated tests | **919 passed, 2 deselected** | `pytest -m "not hardware and not online" --cov=modules` |
| Coverage | **77%** | Offline test run |
| Robotics Agent v1.1 closed loop | **10/10** | WorldState, TaskGraph, SafetySupervisor and simulated tools |
| Robotics Agent v1.2 Mission scenarios | **12/12** | MissionStore, EventBus and deterministic execution |
| Real video frame pipeline | **52,872/52,872 frames processed** | Frame processing record, not perception accuracy |

不同评测使用独立协议和分母。无标签帧处理记录不进入 Precision、Recall 或 F1。

<a id="structure"></a>
## Repository Structure

```text
VehicleMind/
├── apps/vehicle_ai_demo/          # Web Demo、回放和本地交互入口
├── modules/cabin/                 # 驾驶员感知
├── modules/driving/               # 道路感知
├── modules/vehicle_ai/agent/      # LangGraph、PendingAction 和对话执行
├── modules/vehicle_ai/world/      # ObservationEnvelope 和 WorldState
├── modules/vehicle_ai/mission/    # Mission 生命周期
├── modules/vehicle_ai/task/       # TaskGraph 和执行器
├── modules/vehicle_ai/skills/     # Skill Registry 和 SkillExecutor
├── modules/vehicle_ai/safety/     # SafetySupervisor
├── modules/vehicle_ai/action/     # ActionLifecycle 和 ExecutionMonitor
├── modules/vehicle_ai/sdk/        # 本地 Cockpit SDK 模拟器
├── modules/vehicle_ai/simulation/ # 动态世界和确定性故障注入
├── scenarios/                    # 回放和闭环场景
├── docs/                         # 架构、运行和评测协议
└── tests/                        # 单元、集成和回归测试
```

## Scope

VehicleMind 当前解决的是本地模拟座舱中的闭环任务编排和安全执行问题。车机动作通过本地模拟车机、Cockpit SDK 或现有工具后端执行，真实视频管线依赖外部模型权重，感知精度需要带标签的独立评测。

当前项目聚焦座舱任务执行，不提供真实车辆控制、自动驾驶控制或机器人硬件执行。

## Next steps

1. 将 UserPreference 接入 ComfortMission 的候选参数选择
2. 将 Mission Arbitration 队列和阻塞状态接入 Web Demo
3. 将故障计划接入闭环场景 YAML 和恢复指标
4. 为多步骤任务增加更多回放对比和失败恢复场景

## License

原创代码采用 [Apache License 2.0](LICENSE)。模型、视频、数据和第三方代码遵循各自许可，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
