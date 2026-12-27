# VehicleMind

面向智能座舱的多模态 Robotics Agent。

VehicleMind 把驾驶员、道路和车辆状态接入 LangGraph，使用版本化 World State、Skill Registry、Safety Supervisor 和 Action Lifecycle 推进任务执行。当前车机执行使用本地 Cockpit SDK 模拟器，系统重点验证感知输入、状态建模、任务编排、敏感动作确认、执行回读和失败重规划。

项目支持录制回放、真实视频感知、在线 Agent 调试和确定性闭环评测。

[架构](#architecture) · [快速开始](#quickstart) · [评测结果](#evaluation) · [项目结构](#structure) · [面试讲述卡](docs/interview_story.md)

## What it does

- 舱内感知使用 MediaPipe Face Landmarker，形成驾驶员在位、眼睛状态、PERCLOS、哈欠和疲劳状态
- 道路感知使用 YOLOPv2 ONNX，输出道路目标、车道和可行驶区语义
- LangGraph `StateGraph` 管理用户请求、工具调用、PendingAction、interrupt 和 resume
- WorldStateStore 记录 `ObservationEnvelope`、版本、来源、质量、道路实体和冲突
- SkillRegistry 在现有 ToolRegistry 上声明风险、前置条件、验证查询和安全停止行为
- SafetySupervisor 独立执行参数、车辆状态、确认和状态新鲜度检查
- TaskGraphExecutor 负责依赖步骤、动作生命周期、结果监控、有限重试和重新规划
- MissionManager 负责事件驱动的主动建议、跨轮次任务、暂停恢复取消和 Mission 时间线
- UserPreferenceManager 持久化已确认的温度、风量、空调、媒体和主动建议偏好

## Architecture

```mermaid
flowchart LR
    S[Cabin / Road / Vehicle Sensors] --> O[ObservationEnvelope]
    O --> W[Versioned WorldState]
    W --> E[Event and Hazard Detection]
    U[User Request] --> G[LangGraph StateGraph]
    E --> G
    W --> G
    G --> L[LLM Tool or Skill Proposal]
    L --> T[TaskGraphExecutor]
    T --> R[SkillRegistry]
    R --> P[SafetySupervisor]
    P --> A[ActionLifecycle]
    A --> X[SkillExecutor]
    X --> B[ToolRegistry / Cockpit SDK]
    B --> M[ExecutionMonitor]
    M --> W
    M --> Q{Result}
    Q -->|completed| C[Task Completion]
    Q -->|failed| RP[Replanning]
    Q -->|outcome unknown| RC[Reconciliation]
    P -->|confirmation required| PA[PendingAction]
    PA --> I[interrupt + checkpoint]
    I --> G
```

正常对话路径保留旧的 `plan_flow`、`ToolResult`、`observe_tool` 和 `reconcile` 接口。具备 v1 依赖时，工具调用优先经过 TaskGraph、SkillRegistry、SafetySupervisor、ActionLifecycle 和 ExecutionMonitor。旧 ToolRegistry 仍作为兼容执行后端。

<a id="quickstart"></a>
## Demo

### 无密钥离线回放

```bash
uv sync --group dev
VM_RUN_ID="drowsy-rest-stop-$(date +%Y%m%d-%H%M%S)-$RANDOM"
uv run --group dev python -m apps.vehicle_ai_demo.replay_demo \
  --scenario assets/scenarios/drowsy_rest_stop.yaml \
  --output-root runs --run-id "$VM_RUN_ID"
open "runs/$VM_RUN_ID/report.html"
```

这个场景使用录制语义观测、确定性脚本模型和模拟车机，展示疲劳风险、搜索服务区、PendingAction、用户确认、模拟导航和结果回读。

每次用独立运行 ID 创建结果目录，报告输出到 `runs/<run-id>/`。

### Demo Preview

<p align="center">
  <img src="assets/demo/vehiclemind_report.png" width="95%" alt="VehicleMind 闭环回放报告"/>
</p>

<p align="center">
  <img src="assets/demo/cabin_demo.gif" width="48%" alt="舱内驾驶员状态感知演示"/>
  <img src="assets/demo/driving_perception.gif" width="48%" alt="道路感知演示"/>
</p>

### Robotics Agent v1.1 闭环评测

```bash
uv run --group dev python -m modules.vehicle_ai.evaluation.closed_loop.cli \
  --output runs/closed_loop/v1.json
```

当前包含 10 个确定性场景，覆盖正常任务、用户拒绝、行驶中安全拦截、替代候选重规划、过期状态、参数漂移、确认重放、未知结果、只读重试和任务取消。

### Robotics Agent v1.2 Mission 评测

```bash
uv run --group dev python -m pytest \
  tests/vehicle_ai/test_mission_v12.py \
  tests/vehicle_ai/test_mission_eval_v12.py -q
```

Mission 层监听高风险事件，创建持久化 `RestStopMission`，支持用户接受、暂停、恢复、取消和时间线查询。v1.2 场景集包含 12 个确定性 Mission 场景。

### UserPreference

```bash
uv run --group dev python -m pytest \
  tests/vehicle_ai/test_user_preferences.py -q
```

用户可以先提出偏好候选，再通过“确认保存偏好”明确写入。偏好记录来源、更新时间和过期时间，支持删除与冲突记录。偏好只提供候选参数，不绕过确认和 SafetySupervisor。

### Web Cockpit Demo

```bash
uv run --group dev python -m apps.vehicle_ai_demo.web_demo --port 8766
```

Web 模式使用本地 Cockpit SDK，支持车辆、空调、舒适、导航、媒体、能源、通信、HMI、用户配置和感知事件等模拟能力。语音转写使用本地 faster-whisper CPU 路径。

### 真实视频感知

真实视频入口见 [离线视频运行指南](docs/offline_video_pipeline.md)。模型权重按照 [assets/model_manifest.yaml](assets/model_manifest.yaml) 准备。当前仓库的感知报告记录了 52,872/52,872 帧完成结构化处理，这是一项帧级管线核验记录。

资产 schema 检查：

```bash
python scripts/verify_assets.py --schema-only
```

## Evaluation

| 证据 | 结果 | 口径 |
|---|---:|---|
| 自动化测试 | **927 passed, 2 deselected** | 离线命令排除 hardware 和 online 标记场景 |
| 覆盖率 | **77%** | `pytest -m "not hardware and not online" --cov=modules` |
| Robotics Agent v1.1 闭环场景 | **10/10** | 当前 Cockpit SDK 和模拟工具 |
| Robotics Agent v1.2 Mission 场景 | **12/12** | MissionStore、EventBus 和当前闭环执行器 |
| A6 Qwen | **80/120** | 40 个冻结场景，每个场景 3 次，AI 辅助语义审核 |
| A6 GLM | **90/120** | 40 个冻结场景，每个场景 3 次，AI 辅助语义审核 |
| 道路感知性能 | **8.87–8.89 FPS CPU** | Apple M5，固定视频，YOLOPv2 |
| 道路感知性能 | **27.24–27.48 FPS CoreML + CPU** | 同一固定视频和模型 |

详细结果见 [评测协议](docs/evaluation-protocol-v1.md)、[A6 报告](docs/reports/2026-09-26-a6-online-regression.md)、[道路性能报告](docs/reports/2026-09-24-road-performance.md) 和 [重构基线](docs/refactor-baseline.md)。

普通 Agent 对话、闭环评测、真实视频帧处理、模拟车机执行和感知精度评测使用不同分母。当前没有将无标签帧处理记录转换为 Precision、Recall 或 F1。

<a id="structure"></a>
## Repository Structure

```text
VehicleMind/
├── apps/                          # 回放、视频、Web 和独立感知入口
├── modules/cabin/                 # 驾驶员感知
├── modules/driving/               # 道路感知
├── modules/vehicle_ai/agent/      # LangGraph、PendingAction 和旧计划兼容层
├── modules/vehicle_ai/world/      # ObservationEnvelope 和 WorldState
├── modules/vehicle_ai/skills/     # Skill Registry 和 SkillExecutor
├── modules/vehicle_ai/action/     # Action Lifecycle 和 ExecutionMonitor
├── modules/vehicle_ai/safety/     # SafetySupervisor
├── modules/vehicle_ai/task/       # TaskGraph 和 Replanner
├── modules/vehicle_ai/preferences/ # 用户偏好、确认候选和冲突记录
├── modules/vehicle_ai/sdk/        # 本地 Cockpit SDK 模拟器
├── modules/vehicle_ai/evaluation/ # 回放、在线评测和闭环评测
├── scenarios/robotics_agent/      # Robotics Agent v1 场景
├── assets/scenarios/              # 离线回放场景
├── docs/                          # 架构、运行和实验协议
└── tests/                         # 单元、集成和回归测试
```

## Current Scope

- 车辆和车机动作通过本地模拟器执行，不连接真实车辆或真实地图服务
- 真实视频感知依赖外部模型权重，权重路径和哈希由 manifest 管理
- 当前道路类别映射和感知精度仍需要对齐标签验证
- 在线 Agent 结果使用合成场景和 AI 辅助语义审核
- 当前 TaskGraph 已接入正常对话的技能调用，旧 `plan_flow` 仍保留为兼容层

## Next Steps

1. 将剩余的休息地点专用 `plan_flow` 迁移为长期 TaskGraph
2. 扩展 WorldState 的实体轨迹、来源冲突和执行后验证
3. 为道路感知补充标签和类别映射验证
4. 为 Web Cockpit 和剩余 Skill 增加更多集成测试
5. 继续完善动作取消、补偿和跨进程恢复

## License

原创代码采用 [Apache License 2.0](LICENSE)。模型、视频、数据和第三方代码遵循各自许可，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
