# SO-101 v1.5 情境决策、动作执行与日志排查

先确认问题出现在哪个入口。仿真没有串口反馈，主控制台和仿真窗口也各自管理任务。下面先列仿真入口，再说明真机控制流程。

## 仿真会话排查

`web_app.py` 注册的仿真对话蓝图以 `/api/sim-chat/` 为前缀。页面携带当前会话标识。这里列出排查时可在浏览器网络面板关注的请求，不要把请求头、会话标识和原图贴进公开日志。

| 相对接口 | 负责什么 | 出现异常时看哪里 |
| --- | --- | --- |
| `POST open`、`GET frame` | 载入虚拟场景并取模型画面 | 模型文件、六轴名称、另一窗口占用、渲染异常及返回的 `X-Sim-State` |
| `POST live-start`、`GET live-frame` | 启动真实相机并刷新预览 | 设备占用、帧有效期、`X-Live-State` 的相机状态及当前会话 |
| `POST live-share`、`POST companion` | 仿真发图设置、主动看图开关、频率及清空仿真偏好 | 模型目标、相机会话、设置修订号、写入错误提示 |
| `POST message`、`POST confirm` | 文字和语音转写任务，绑定待确认动作 | 看 `pending`、`source`、`image_attached` 及跟随启动结果 |
| `POST companion-tick` | 请求一次主动事件判断 | 无新事件时只返回状态。重点排查正在输入、已有跟随、重复帧、冷却、人数和安静模式 |
| `POST stop`、`POST reset`、`POST close` | 中断任务、清除待确认计划或结束会话 | 停止及复位会暂停主动陪伴。关闭后需重新连接相机及核对授权 |

仿真的主动图像请求受事件、时间间隔和双重授权约束。仿真摄像头在超过 10 秒没有预览续期时可自动释放。已有跟随或任务时，主动事件会让出执行机会。更多见[仿真操作与记忆](docs/SIMULATION.md)。

## 主控制台与真机

| 层 | 文件 | 输入和输出 |
| --- | --- | --- |
| 网页与 API | `web_app.py`、`static/`、`templates/` | 用户操作、文字、语音、状态读取；检查本地会话与控制权 |
| 语言任务 | `agent_service.py`、`speech_normalizer.py` | 规范化意图、任务代次、语音时钟、取消和派发 |
| 统一决策 | `interaction_graph.py` | `text/voice/autonomous` 事件；输出已校验的计划或行为候选 |
| 低频自主调度 | `agentic_runtime.py` | 缓存情境、可选模型候选；输出有时限的技能意图 |
| 模型接口与 schema | `agent_client.py`、`agent_schema.py` | 图片/文字与 Function Calling；只允许语义动作和有限参数 |
| 本地动作 | `companion.py`、`companion_skills.py`、`agent_actions.py` | 连续轮廓、手势通道、多轴关键帧和组合 |
| 仲裁与执行 | `web_engine.py`、`robot_adapter.py` | 场景、计划、位置和限位；检查后由唯一串口执行层发送 |
| 反馈与恢复 | `motion_feedback.py`、`body_recovery.py` | 实际进展、名义端点、硬件证据与单次恢复检查 |
| 诊断 | `robot_trace.py` | 脱敏、限长的 `robot_event` JSON，写入现有滚动日志 |

完整路径前缀为 `src/so101_human_follow/`。[README](README.md) 提供框架说明与上手步骤，[架构指南](ARCHITECTURE.md) 提供更完整的代码导航。

## 共享图与执行权限

以下共享关系对应主控制台。仿真的 `VirtualAgent` 独立创建服务，仿真候选不会转交给真机控制线程。

`AgentService.decision_graph` 创建 `UnifiedDecisionGraph`，`AgenticRuntime` 复用这个实例。真实节点为：

1. `assess_event`：检查请求代次和场景资格。
2. `select_local`：优先尝试完整的本地意图或本地行为。
3. `select_model`：取模型候选；自主路径通常使用后台已经完成的候选。
4. `validate_result`：校验结果并再次核对当前代次。

文字/语音先尝试本地候选，复杂请求才调用模型。自主事件可以优先采用已完成的模型候选；模型不可用或失败时保留本地调度。缺少可选 LangGraph 依赖时，使用同样有限转移的本地回退，不自动安装依赖。

图状态只包含调用标识、白名单场景和候选类型/数量。用户原文、JPEG 和完整动作对象留在短期调用注册表，请求结束即移除。没有持久检查点，也没有通过图恢复来重放机械臂动作。

图的结果在图外派发。`ControlEngine` 继续独占串口；模型和自主工作线程没有电机写接口。晚到模型结果需要再次通过 `epoch`、陪伴会话、相机会话、目标身份、当前画面与用户优先级检查。

## 模型、视觉资源与授权

`models/` 保存本地 BlazeFace/YuNet 人脸检测及 MediaPipe 人体/手部资源。它不是通用 VLM/LLM 权重目录。

- 本地检测、本地完整口令和本地陪伴节奏不需要模型 Key。
- 开放对话使用用户在 Agent 设置中填写的 OpenAI-compatible 服务、模型名和 Key。模型需要支持 Function Calling。
- 结合画面选择行为时，所选模型还需要支持图片输入。程序通过 `image_url` 携带有效 JPEG，并要求返回受限工具调用。
- 云端视觉默认关闭。需要勾选并应用画面授权，当前有效画面才可能发送到显示的服务地址。配置 Key 不等于授权相机，更不等于开始运动。
- 视觉授权只保留在当前后端进程；后端重启、更换模型配置或撤销授权会使旧视觉请求失效。已发送的网络数据无法撤回。
- JPEG 上限 256 KB，不写入图状态、任务历史或诊断日志。Key 默认只保留在进程内存中，不写项目配置。

后台模型总期限为 8 秒，正常模型请求至少间隔 12 秒，失败后退避 15–60 秒。等待模型不会阻塞本地控制循环。

自主模型只选择 `attend/greet/listen/curious/stretch/happy/rest/search` 及有限强度和有效期。对话可选择 schema 中的语义动作。模型不能直接设置任意关节坐标或修改安全阈值。本版本没有新增 VLA、世界模型训练或强化学习训练。

## 动作、优先级与中断

优先级为：**停止/安全门 → 语音和文字任务 → 可靠手势 → 自主表达**。

`AgentService.interaction_pending()` 使自主调度让出。READY 最长等待 45 秒，确认等待最长 120 秒；即使浏览器没有播放/确认回调，也会过期释放。对话结束仅恢复此前已开启的陪伴；STOP 不会自动恢复。

水平陪伴组合以下通道：

- ID1 根据实际人脸偏差左右跟随。
- 肩肘沿有进入、停留和回落节奏的轮廓协调表达。
- 可靠张手/握拳控制夹爪，可靠手掌旋转控制 ID5 的小幅相对旋转。
- 水平标定和常规跟脸不需要 ID4 上下扫描；允许的整身技能可以按配置和姿态余量使用 ID4。

八类连续轮廓是 `attend/greet/listen/curious/stretch/happy/rest/search`。七类离散多轴技能是 `greet/listen/curious/stretch/happy/acknowledge/rest`，支持 `count=1..3`、`intensity=small|normal` 和 `speed=slow|normal`，可与专用手势、夹爪和其他技能顺序组合。它们从实测进入姿态编译，在可用关节和原范围内执行，再按技能规则恢复起点。

连续肩肘基础行程为 SLOW 4、SAFE 8，速度上限分别为 1.8/s、3/s；行为、强度与余量可进一步收缩。命令领先固定上限为 3，还需与配置和编码器量化余量取交集。这些都是归一化位置单位，不是角度或厘米。

模型意图有效期不是动作时长：本地执行器会按速度和范围计算实际动作时间。显式语言任务和新手势可以打断自主技能。每个自主 `decision_id` 最多尝试一次，不因失败自动放大强度或重试。

原机械/工作限位、校准 raw 范围、会话起点预算、镜头组合俯仰余量和每次写前检查继续生效。RGB 画面大小只提供近距离风险分级，不能证明真实厘米安全距离或无碰撞空间。

## 从“目标已接受”到“关节确实完成”

需要区分四件事：

1. 规划器生成了目标。
2. 写入前检查通过，SDK 接受了目标。
3. 新的编码器反馈出现实际位置进展。
4. 两轴按对应方向运动并到达名义端点。

`CompanionMotion.acknowledge_expression_write()` 只在实际匹配的写入后提交身体相位。拒绝、过滤或被 SDK 调整的候选不能凭时间消耗动作周期。两轴实测响应后，分别学习有限带载偏差；速度、领先量、原范围和组合姿态检查仍独立生效。

`BodyMotionMonitor` 比较上一次已接受目标与当前编码器。它监督硬件目标进展，也单独监督已提交的名义端点，防止关节未到端点却无限显示保持。默认进展阈值为 0.1、位置容差为 0.6、未进展期限约 3 秒；有真实响应等条件时才允许 2.5 内的带载静差。2.5 不是所有目标的普遍到位容差。

故障被锁存后保留首次证据。暂停、晚到位置、隐藏窗口或停止发送目标都不会自动解除故障；健康跟脸和手势通道按各自条件继续。

### 前端显示与日志

后台身体告警的详细目标、实测和未响应轴继续写日志。页面用中性的“肩肘已暂停/等待恢复”保留实际状态和恢复入口，不再因轮询一直显示大段红字。恢复检查失败也保留简短暂停说明。

连接故障、通讯读取失败或用户主动操作被拒绝仍会即时提示。显示调整没有清空故障，也没有改变动作资格、阈值、停止或自动恢复规则。

## 手动检查并恢复肩肘

`POST /api/companion/body/recover` 只接收当前 `expected_epoch`。浏览器不能提交关节目标或“检查成功”的证明。请求进入原控制线程，由 `BodyRecovery` 做一次有限时间、有限范围的响应验证。

### 按钮可用条件

需要当前控制权、机械臂可用、主动水平陪伴会话、有效跟脸设置、新鲜可靠人脸与 **SAFE** 画面，且没有语言或其他动作接管。

SLOW 允许部分低幅陪伴，但不满足恢复检查的 SAFE 门禁；因此“已识别人脸、已完成标定”不保证恢复按钮立即可用。不要靠放宽距离条件或反复重新开启绕过检查。

### 检查会做什么

1. 读取同一轮的原始位置及 `Goal/Present/Torque/Status`，检查有效期、一致性和原校准范围。
2. 在原局部限位内做一次有限协调去程，要求两轴出现真实定向位移。
3. 验证真实回程与稳定窗口。
4. 发送并重新验证最终当前位置保持。
5. 只有以上证据通过，才解除对应已验证故障轴；首次故障证据与恢复历史仍保留。

检查最长 8 秒，保留原速度、目标领先量和量化余量预算，不自动重试。STOP、控制权、会话或人脸变化，以及文字/语音接管，都会使旧检查失效。

STS3215 写入位置 Goal 可能自动开启扭矩。缺少新鲜的已上电且健康状态证明时，程序不会借“保位”重新通电；未被成功替换的旧目标仍保留监督。恢复失败不能直接当作舵机损坏结论，应结合硬件状态与实际位置排查。

## 日志从哪里找

以启动窗口的 `Backend log:` 路径为准。Windows 通常位于：

```text
%LOCALAPPDATA%\so101-human-follow\<project-id>\logs\control.log
```

日志按项目目录隔离并滚动保留。`<project-id>` 由当前项目路径生成，不应照搬别人的值。复制项目目录后，已有注视状态和日志命名空间可能不同。

只读查看最新事件时，先把启动窗口显示的路径放入变量：

```powershell
$logPath = '填入启动窗口显示的 control.log 路径'
Get-Content -LiteralPath $logPath -Tail 500 |
    Select-String 'robot_event|companion activity|agent frame'
```

### 用什么字段关联事件

| 字段 | 作用 |
| --- | --- |
| `run_id` | 一次后端启动 |
| `event_id`、`generation` | 同一次图调用及其任务代次 |
| `decision_id` | 一次自主选择、提交与执行意图 |
| `epoch`、`companion_session`、`camera_session` | 控制、陪伴和相机变化后的失效检查 |
| `motion_id` | 一次动作执行 |

### 按现象选择事件

| 事件 | 排查什么 |
| --- | --- |
| `backend_ready`、`agentic.started` | 当前后端是否启动、实际使用 LangGraph 还是本地回退 |
| `decision.graph_node`、`agentic.graph_node` | 事件进入、选择及校验节点的结果 |
| `agentic.state_changed` | 因语言、手势、陈旧帧、距离还是身体故障让出 |
| `agentic.model_started/model_cancelled/local_fallback` | 请求、取消、超时及回退；保留安全错误码和 HTTP 状态 |
| `behavior_accepted/rejected` | 引擎是否接受意图，或因身份/时限/会话变化拒绝 |
| `command_queued/started/completed/rejected` | 串行命令进入、开始和返回；返回不等于动作已完成 |
| `companion_feedback` | 实际发送、编码器、SDK 接受、相位、补偿与等待原因 |
| `body_feedback_changed` | `commanded/moving/holding/stalled` 的实际变化 |
| `body_fault_diagnostics` | 首次异常的 Goal/Present、扭矩、状态及原始校准证据 |
| `body_held`、`body_hold_skipped` | 实际保位了哪些轴，或为何没有写入保位目标 |
| `body_recovery_started/progress/completed/failed/cancelled` | 本次恢复检查进度与结果 |
| `social_skill_*`、`social_feedback_changed` | 离散技能等待、执行、进展或停止 |
| `agent_motion_started/completed/cancelled` | 语言/动作计划开始、完成或取消 |
| `agent.wait_expired` | 浏览器语音或确认回调缺失时是否释放等待任务 |

新结构化诊断事件不记录 Key、原始相机图像、模型响应正文或聊天原文。分享日志前仍应检查其中的设备名称、路径和其他本地信息。

`GET /api/agentic/status` 与 `GET /api/companion/status` 是被动诊断接口，需要本机会话和客户端标识，不取得或续租控制权。不要用另一个控制页反复访问拥有控制权的 `/api/status` 来采集诊断。

## 建议的排查顺序

1. 确认运行代码版本与 `backend_ready`，排除旧后端、旧静态脚本或多个控制页争用。
2. 查看 `agentic.state_changed`：若是 `companion_inactive`，先明确开启陪伴；若是 `user_priority`，查看语言任务和等待是否完成。
3. 查看画面资格与目标身份。已检测到一个人不等于人脸已复核、画面新鲜且距离允许。
4. 查看 `behavior_accepted/rejected` 和命令事件，确认计划是否真正进入原执行层。
5. 对比 `companion_feedback.sent_targets` 与 `measured_positions`；同时检查 `write_accepted` 和轨迹等待原因。
6. 遇到 `stalled`，保留首次 `body_fault_diagnostics`。先区分原始校准、通信、目标寄存器、扭矩、状态和实际位移；不要只扩大幅度、放宽阈值或反复重启。
7. 符合恢复资格且活动区域已准备好时，由用户明确发起一次恢复检查。失败后根据该次记录继续定位。

## 离线验证与当前限制

安装所需可选依赖后，从项目根目录运行：

```powershell
$env:PYTHONPATH = 'src'
python -B -m unittest discover -s tests -p 'test_*.py'
node --test tests/test_social_ui.cjs tests/test_agentic_ui.cjs tests/test_gaze_ui.cjs tests/test_simulation_api.cjs tests/test_teaching_ui.cjs
```

覆盖内容包括共享图、上下文授权、过期模型结果、任务抢占、真实量化与延迟模拟、冻结、部分失效、负载补偿、原始证据、显式恢复、STOP、前端中性状态和不自动重放请求。发布时的实际检查结果见 [CHANGELOG.md](CHANGELOG.md)。

真机测试应在固定且与人隔离的活动区域进行，由用户手动连接、设置跟脸并开启。先观察肩肘目标与编码器，再检查手势、语言抢占、动作返回和 STOP。

当前已有实机带载记录表明：名义端点已接近容差时，补偿后的硬件目标残差仍可能触发 primary `body_no_progress`。这属于仍需设备调校和判定适配的限制，不能用离线通过或前端不再标红来宣称彻底解决。日志与恢复入口用于继续定位，不能替代真实负载、距离和空间安全验收。
