# Robotics Agent v1 重构基线

## 基线范围

本基线针对当前工作树 `refactor/robotics-agent-v1` 建立。工作树在重构开始前已经存在未提交修改，包含 Cockpit SDK、Web UI、语音识别、LangGraph 适配和评测相关改动。本轮保留这些改动，不覆盖、不清理、不回退。

当前工作树与基线提交之间存在未提交差异，因此本文记录的是当前工作树行为，而不是干净 `HEAD` 的行为。

## Git 状态

- 分支：`refactor/robotics-agent-v1`
- 基线提交：`52c0ffe`
- 已修改的跟踪文件：24 个
- 未跟踪文件：7 个
- 未提交改动保留在工作区

## 测试基线

### 全量测试

```text
874 passed
2 skipped
```

跳过项为本地 LightRAG live contract 测试，需要显式设置 `VEHICLEMIND_LIGHTRAG_LIVE=1`。

### 覆盖率测试

运行命令如下。

```bash
python -m pytest -m "not hardware and not online" \
  --cov=modules --cov-report=term-missing -q
```

结果如下。

```text
874 passed
2 deselected
TOTAL coverage 73%
```

覆盖率运行产生 406 个警告，主要为 SQLite 连接未关闭引起的 `ResourceWarning`。当前这些警告不会让测试失败，但需要在动作存储和测试资源释放重构中处理。

### 质量检查

以下检查在基线上通过。

- Ruff check
- Ruff format check
- 聚焦 mypy，25 个源文件
- Python 源码大小策略
- 模型清单 schema 校验

## 当前可运行入口

### 无密钥确定性回放

入口为 `apps.vehicle_ai_demo.replay_demo`。它使用录制语义观测、脚本模型和模拟车机，可以在不调用在线模型的情况下验证 Context、事件、PendingAction、工具调用和回放断言。

### LangGraph 审批演示

入口为 `apps.vehicle_ai_demo.langgraph_demo`。它使用脚本模型展示图节点、人工确认、中断和恢复。

### 在线 Agent 评测

入口为 `modules.vehicle_ai.evaluation.batch_cli`。它需要 Qwen 或 GLM 凭据，会产生 API 请求和费用。当前评测模型证据是 Qwen `qwen3.8-max` 和 GLM `glm-5.1`。

### Web 座舱演示

入口为 `apps.vehicle_ai_demo.web_demo`。当前工作树已经包含本地 Cockpit SDK、Web UI、LangGraph 会话、模拟环境注入和可选语音转写。

### 真实视频感知

入口为 `apps.vehicle_ai_demo.integrated_demo`，依赖本地视频、MediaPipe 权重和 YOLOPv2 权重。当前工作树存在舱内 MediaPipe 权重和示例视频，但缺少道路 YOLOPv2 权重。

## 当前不可完整运行的入口

完整资产校验命令如下。

```bash
python scripts/verify_assets.py
```

当前失败项如下。

- `models/driving/YOLOPv2.onnx` 缺失
- `models/driving/YOLOPv2_512.onnx` 缺失
- `models/driving/YOLOPv2_640.onnx` 缺失

当前虚拟环境中的感知依赖状态如下。

- MediaPipe 未安装
- Torch 未安装
- Ultralytics 未安装
- ONNX Runtime 已安装
- OpenCV 已安装

因此核心单元测试和确定性回放可以运行，真实舱内和道路模型链路不能在当前环境完整启动。

## 已知能力边界

- 车辆工具和 Cockpit SDK 都是本地模拟，不连接真实车辆、真实地图、真实电话或真实通信服务。
- 52,872 帧记录表示真实模型管线完成帧级处理和结构化输出，不表示感知准确率。
- 当前道路类别映射仍存在未关闭的问题，不能把全部目标映射为可信的 `truck` 结果。
- 当前 Context 是最新语义快照和有限变化历史，还不是实体级 World State。
- 当前任务计划主要覆盖休息地点搜索、确认、导航和一次替代候选恢复。
- 当前 SDK 和 `modules/vehicle_ai/tools/cockpit.py` 没有专门测试，基线覆盖率中这些文件基本未被覆盖。
- 当前在线评测包含多个历史协议。旧报告的 GLM 85/120、v4 baseline artifact 的 GLM 84/120、A6 当前重测的 GLM 90/120 不属于同一口径，后续协议必须显式记录版本和分母。

## 重构约束

后续重构必须保留当前回放、评测、Cockpit SDK 和 Web 入口的兼容性。新增确定性状态、技能、安全和动作生命周期模块，不能把安全判断、用户确认或最终执行权限交给 LLM。
