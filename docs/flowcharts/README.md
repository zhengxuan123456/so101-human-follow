# v1.4 代码运行流程图

这些图在原详细流程图的布局上更新，按 v1.4 源码于 **2026-12-12** 核对。它们说明当前已实现的模块、分支和执行边界，不是未来能力规划，也不代表已经完成全部真机验收。

## 四张图分别看什么

| 图 | 用途 | 从哪里开始读 |
| --- | --- | --- |
| [总流程](overview.svg) | 文字／语音与视觉两路输入如何进入同一控制引擎，以及反馈与恢复如何闭环 | 启动控制台 → 两路输入 → 仲裁 → 写入与反馈 |
| [语音／文字](language.svg) | 本地口令、可选模型、共享 LangGraph、任务取消、语音等待与图外派发 | `POST /api/agent/message` |
| [主动陪伴](companion.svg) | 本地跟脸、手势、连续身体表达，与低频情境决策如何配合 | 相机检测 → 已开启的陪伴会话 |
| [执行与反馈](execution.svg) | 安全检查、单串口目标下发、实际反馈、停滞保护与显式恢复边界 | ControlEngine 接到候选动作后 |

下载仓库后，可在浏览器打开 [交互离线版 index.html](index.html)：四图已内嵌，可切换、缩放、打印、导出 SVG，点击节点可查看作用、源码文件名和日志事件。文件不加载远程资源，也不连接或控制机械臂。GitHub 网页会把 HTML 显示为源码；直接在 README 中查看 SVG 即可。

## v1.4 更新到图中的内容

- 文字、语音与自主语义事件复用 `UnifiedDecisionGraph` 的四个节点：`assess_event`、`select_local`、`select_model`、`validate_result`。派发与硬件控制在图外进行。
- LLM／VLM 是可选上层服务。只有模型支持图像且用户单独授权时，画面才可能发送给模型；没有云端 Key 时仍有本地口令、跟脸、手势与连续表达。
- 优先级为安全与停止 → 语音／文字任务 → 可靠手势 → 自主表达。手势优先控制其对应关节，不代表每次识别到手势都取消肩肘基础循环。
- 肩肘候选相位只在匹配的实际写入被接受后提交。已发送目标、编码器实测、名义端点分别监督；SDK 接受不等于实际运动。
- 肩肘有限负载补偿按轴学习，原速度、范围、领先量与组合俯仰限制继续生效。
- 故障详细信息留在日志，前端仅保留简短暂停状态与恢复入口；中性显示不会清除故障或自动恢复动作。
- STS3215 写入位置目标可能自动开启扭矩。肩肘故障保位需要新鲜的上电和健康状态证明，不对关闭扭矩、报警或未知状态轴盲写 Goal。

## 肩肘检查恢复的补充流程

旧图的故障分支在 v1.4 保留布局，并在节点说明中加入显式恢复。完整条件可按下图阅读：

```mermaid
flowchart TD
    HOLD[肩肘停滞：保留故障与首次证据] --> UI[前端显示暂停，详细信息留日志]
    UI --> REQUEST[用户显式请求检查并恢复肩肘]
    REQUEST --> GATE{控制权、有效标定、新鲜可靠人脸与 SAFE 距离均满足？}
    GATE -->|否| WAIT[保持暂停，等待用户处理当前条件]
    WAIT --> UI
    GATE -->|是| CHECK[原控制线程内单次有界响应检查]
    CHECK --> PROOF{硬件目标、扭矩、状态、真实双向位移及稳定保持均通过？}
    PROOF -->|否| FAILED[保留故障，不自动重试]
    FAILED --> UI
    PROOF -->|是| RECOVER[只解除已验证轴，保留原始故障历史]
    RECOVER --> CONTINUE[原会话仍有效且陪伴已开启时继续运行]
    STOP[停止、控制权丢失或新任务抢占] --> CANCEL[取消旧检查，不自动恢复]
```

恢复要求 **SAFE**，SLOW 不能用于恢复检查。视觉距离等级是图像启发式，不是厘米级测距或无碰撞保证。

## 用日志对照图

| 要查什么 | 事件 |
| --- | --- |
| 决策路由与候选校验 | `decision.graph_node`、`agent.plan_validated` |
| 用户任务与动作派发 | `agent.task_received`、`agent.plan_dispatched` |
| 自主行为是否被接受或阻断 | `agentic.state_changed`、`behavior_accepted`、`social_skill_blocked` |
| 下发目标与实测反馈 | `companion_feedback`、`body_feedback_changed`、`social_feedback_changed` |
| 首次故障与硬件状态 | `body_fault_diagnostics` |
| 保位是否有硬件证明 | `body_held`、`body_hold_skipped` |
| 显式恢复过程 | `body_recovery_started`、`body_recovery_progress`、`body_recovery_failed`、`body_recovery_completed` |

当前带载反馈、停滞判定和互动表现仍需在实际姿态与负载下验证。图中“候选”“已接受写入”“有实际进展”“实际完成”是不同阶段，不能用某一个状态替代整段动作验收。

更多模块说明见仓库的 [架构说明](../../ARCHITECTURE.md) 和 [情境决策与日志指南](../../AGENTIC_ROBOTICS.md)。`flowchart-data.json` 是图中节点、分支及说明的结构化副本，便于对照维护。
