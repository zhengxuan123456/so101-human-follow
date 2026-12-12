# SO-101 Human Follow

**版本 1.4.0** · [v1.4 发布页](https://github.com/zhengxuan123456/so101-human-follow/releases/tag/v1.4) · Windows 本地网页控制台

让 SO-101 通过相机关注人、跟随手势，并使用文字、语音和协调身体动作进行陪伴互动。项目基于 Python、Flask、LeRobot 和 MediaPipe，提供视频跟随、对话、陪伴、MuJoCo 仿真、动作编排与主从臂示教入口。

1.4 的主要变化是将 **可选 VLM/LLM、共享 LangGraph 决策、本地多轴技能和实测反馈监督** 接入同一控制链。模型选择受限的技能，本地控制器决定是否执行；机械臂串口仍由一个执行层管理。

> 本版本属于需要按设备、姿态和负载调校的开发项目。离线测试通过不代表所有真机负载场景已通过验收；当前仍可能因带载静差与停滞判定不匹配而暂停肩肘。前端的中性暂停提示不解除故障保护。详见[已知限制](#已知限制)。

## 从哪里开始

- 想安装并操作：看[快速开始](#快速开始)和[陪伴模式](#陪伴模式)。
- 想理解此次重构：看[1.4 重构内容](#14-重构内容)、下面的架构图，以及 [ARCHITECTURE.md](ARCHITECTURE.md)。
- 想定位不动作、打断或暂停：看[日志与恢复](#日志与恢复)及 [AGENTIC_ROBOTICS.md](AGENTIC_ROBOTICS.md)。
- 想看完整运行流程：看[流程图](#运行流程图)；历史版本见 [CHANGELOG.md](CHANGELOG.md)。

## 1.4 重构内容

保留现有网页、视觉检测、LeRobot 适配和动作执行器，在这些基础上新增共享决策、情境调度与反馈模块。

| 部分 | 1.3 的基础 | 1.4 的变化 |
| --- | --- | --- |
| 决策入口 | 已有本地口令、模型对话和陪伴控制 | 文字、语音、自主事件共用 `UnifiedDecisionGraph`；按本地/模型路由后统一校验 |
| 情境理解 | 视觉检测结果用于跟随和距离分级 | 生成有会话、目标身份和有效期的情境摘要；可选授权模型理解当前画面 |
| 身体表达 | 已有单次回应和动作回放 | 增加八类连续轮廓、七类可组合多轴社交技能，与跟脸和手势协调 |
| 任务抢占 | 已有动作取消和停止 | 语言任务、手势、自主表达按优先级让出；过期模型结果不得重新启动旧动作 |
| 动作进度 | 已有目标发送与位置检查 | 区分计划、SDK 接受、编码器响应和名义端点；被拒绝的身体目标不提交相位 |
| 反馈与恢复 | 按运行状态保持或停止 | 新增肩肘进展监督、首次故障证据和显式往返恢复检查，仍使用原串口线程 |
| 现场排查 | 已有后台日志 | 新增可关联的 `robot_event`；目标、实测、相位、等待原因与恢复阶段分别记录 |
| 界面提示 | 身体故障会持续显示红色详情 | 身体故障详情留在日志，页面保留中性的暂停状态和恢复入口；连接或显式操作错误仍提示 |

### 当前代码框架

```mermaid
flowchart TD
    VOICE["文字 / 浏览器语音"] --> SERVICE["AgentService：任务、取消与语音时钟"]
    CAMERA["本地相机：人脸 / 手势 / 人体检测"] --> OBS["ControlEngine：缓存场景与实测位置"]
    OBS --> RUNTIME["AgenticRuntime：低频情境调度"]
    SERVICE --> GRAPH["共享 UnifiedDecisionGraph"]
    RUNTIME --> GRAPH
    MODEL["可选模型 API：画面需单独授权"] -.-> GRAPH
    GRAPH --> RESULT["图外结果：语义动作计划 / 有时限的技能意图"]
    RESULT --> SKILL["本地连续轮廓与多轴技能编译"]
    SKILL --> ENGINE["ControlEngine：优先级仲裁、限位与写前检查"]
    OBS --> ENGINE
    ENGINE --> BUS["RobotAdapter / LeRobot：唯一串口执行层"]
    BUS --> FEEDBACK["实测编码器与硬件状态"]
    FEEDBACK --> MONITOR["BodyMotionMonitor：进展和端点监督"]
    MONITOR --> ENGINE
    ENGINE --> LOG["结构化滚动日志"]
    MONITOR --> LOG
    MONITOR --> UI["前端：实际状态与手动恢复入口"]
```

### 共享 LangGraph 的真实节点

`AgentService` 创建图实例，`AgenticRuntime` 复用该实例。文字和语音先尝试完整本地意图；自主调度可以优先采用已经完成的模型候选。图只负责评估、选择和校验，派发与运动发生在图外。

```mermaid
flowchart TD
    INPUT["文字 / 语音 / 自主事件"] --> ASSESS["assess_event：检查事件、情境和代次"]
    ASSESS --> VALID_EVENT{"仍有效且允许处理？"}
    VALID_EVENT -->|否| CANCEL["结束：取消或拒绝，不派发动作"]
    VALID_EVENT -->|是| ROUTE{"优先采用已完成的模型候选？"}
    ROUTE -->|否| LOCAL["select_local：本地候选"]
    ROUTE -->|是| MODEL["select_model：模型候选"]
    LOCAL --> HIT{"本地命中？"}
    HIT -->|是| VALIDATE["validate_result：校验结果与当前代次"]
    HIT -->|否且模型可用| MODEL
    HIT -->|否且模型不可用| CANCEL
    MODEL --> MODEL_OK{"有有效候选？"}
    MODEL_OK -->|否| CANCEL
    MODEL_OK -->|是| VALIDATE
    VALIDATE --> FINAL{"结果仍有效？"}
    FINAL -->|否| CANCEL
    FINAL -->|是| OUTPUT["返回调用方，再经过本地仲裁和写前检查"]
```

未安装可选 `langgraph` 依赖时，使用同样有限路由的本地回退。图没有持久检查点，不会通过恢复图状态重放机械臂动作。JPEG、聊天原文和完整动作对象不存入图状态。

### 主要模块的作用

下表路径前缀为 `src/so101_human_follow/`。

| 文件或目录 | 负责什么 | 遇到什么问题先看 |
| --- | --- | --- |
| `web_app.py`、`templates/`、`static/` | HTTP 接口、页面、设置和本地会话校验 | 按钮不可用、接口拒绝、状态显示 |
| `interaction_graph.py` | 共享四节点决策图、代次检查和本地回退 | 路由没命中、旧计划被取消 |
| `agentic_runtime.py` | 后台观察、技能选择、模型限频和意图有效期 | 没有自主决策、模型等待或回退 |
| `agent_service.py`、`agent_client.py`、`agent_schema.py` | 对话任务、模型请求、Function Calling 和语义动作白名单 | 对话不派发、模型鉴权或返回格式错误 |
| `companion.py`、`companion_skills.py` | 跟脸、手势、连续肩肘表达和风格选择 | 只跟脸、某通道保持、循环相位等待 |
| `agent_actions.py`、`motion_profile.py` | 多轴技能、关键帧、速度与动作时序 | 技能幅度、组合、回位与音画节奏 |
| `web_engine.py` | 控制仲裁、会话失效、校准范围和唯一串口写入 | 计划被谁拦截、抢占或取消 |
| `motion_feedback.py`、`body_recovery.py` | 实测进展、故障锁存与显式恢复验证 | 肩肘暂停、目标与反馈不一致 |
| `robot_adapter.py`、`safe_range.py`、`safety.py` | LeRobot 适配、原始编码器和工作范围 | 串口、舵机校准、限位或保位 |
| `pose_detector.py`、`camera_device.py`、`gaze_controller.py`、`gaze_storage.py` | 本地检测、相机、注视测量与保存 | 人脸不可靠、相机无画面、跟脸设置失败 |
| `robot_trace.py` | 脱敏、限长的结构化诊断事件 | 对齐一次决策、写入与反馈 |
| `simulation.py`、`teach_recording.py`、`teach_trajectory.py` | 仿真、动作库、示教和轨迹回放 | 预览、录制、保存与连续回放 |
| `scripts/`、`models/`、`tests/` | 视觉资源下载、本地检测模型与离线回归 | 模型资源缺失或验证失败 |

## 运行流程图

下面保留此前整理的完整流程总览；它用于阅读代码，实际行为以当前源码和上面的版本说明为准。

![SO-101 代码运行流程总览](docs/flowcharts/overview.svg)

[查看流程图资源与交互版说明](docs/flowcharts/index.html)。GitHub 不会直接执行仓库内的 HTML；请下载或克隆仓库后，用浏览器打开 `docs/flowcharts/index.html`。README 中的 Mermaid 与 SVG 可直接在 GitHub 阅读。

## 快速开始

### 1. 准备环境

使用 **Python 3.10**。先准备一个已能识别、校准并控制 SO-101 的 [LeRobot 环境](https://huggingface.co/docs/lerobot/main/en/so101)。本项目沿用该环境的 LeRobot、OpenCV 等基础依赖；建议克隆工作环境后安装视觉依赖，避免影响原有配置。

在已激活的环境中执行：

```powershell
git clone https://github.com/zhengxuan123456/so101-human-follow.git
Set-Location so101-human-follow
python -m pip install -e ".[web,agentic]"
python -m pip install -r requirements-vision.txt
python scripts\download_pose_model.py
python scripts\download_hand_model.py
python scripts\download_face_model.py
python scripts\download_face_verifier.py
if (-not (Test-Path config.json)) {
    Copy-Item config.example.json config.json
}
```

`agentic` 是 LangGraph 可选依赖。需要 MuJoCo 仿真时，再安装：

```powershell
python -m pip install -e ".[web,agentic,simulation]"
```

仿真还需要兼容 SO-101 的 MJCF 场景和网格。默认寻找项目旁边的 `mujoco_sim\scene.xml`；也可在启动前将 `$env:SO101_MUJOCO_MODEL` 设置为场景 XML 的路径。

### 2. 配置本机设备

编辑自己的 `config.json`，至少核对：

| 项目 | 配置位置 |
| --- | --- |
| 从臂串口 | `robot.port`，以设备管理器实际串口为准 |
| 机器人校准 ID | `robot.id`，必须与 LeRobot 校准记录一致 |
| 腕部相机名称 | `camera.wrist_name` |
| 画面方向、尺寸 | `camera.rotation_degrees`、翻转、宽高与帧率 |
| 暂不使用的 Agent 关节 | `robot.agent_excluded_joints` |

示例配置是起点，不是适用于每台机械臂的已验证校准。普通对话和陪伴只需从臂；主臂用于示教录制。

### 3. 启动前端

- 预览或仿真：运行 `start_web_preview.bat`。
- 允许网页连接真机：运行 `start_web_robot.bat`，按提示确认。

也可从项目根目录运行：

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m so101_human_follow.web_app --config config.json --http-port 7860 --enable-robot
```

打开 [http://127.0.0.1:7860/](http://127.0.0.1:7860/)。服务启动本身不会连接机械臂或开启运动；由你在页面连接设备并启动对应模式。

## 本地能力与可选云端模型

| 使用方式 | 需要什么 | 能做什么 |
| --- | --- | --- |
| 本地检测与明确口令 | 本地检测资源、已配置的机械臂 | 跟脸、可靠手势、明确语义动作、已有动作与本地陪伴节奏 |
| 云端文字模型 | Base URL、模型名、用户自己的 API Key，支持 Function Calling | 开放对话、结合上下文选择已有动作 |
| 可选 VLM | 在上述基础上支持图片输入，并单独授权相机画面 | 结合当前画面和机器人情境选择有限技能 |

在「Agent 设置」中保存服务配置。Key 默认只保留在后端进程内存中；重启后需重新填写。`models/` 放的是 BlazeFace、YuNet、MediaPipe 人体/手部等检测资源，不包含通用 VLM/LLM 权重。

云端视觉默认关闭。需要时勾选「允许将相机画面发送给已配置的模型」，再点击「应用情境决策设置」。画面可能含人脸和周围环境，将发送至界面显示的服务。后端重启或模型配置变化会撤销授权；画面不写入诊断日志。API Key 或视觉开关本身不会启动机械臂。

模型只能选择 schema 允许的语义动作和有限参数；不能通过云端返回任意关节目标或改安全阈值。本版本没有加入 VLA 策略、世界模型训练或强化学习训练。

## 陪伴模式

1. 固定机械臂，清空活动范围，在页面连接从臂和腕部相机。
2. 暂停其他真机动作，点击「设置左右跟脸」。倒计时后，程序等待可靠人脸，再小幅测量底座图像响应和回程。
3. 设置有效后开启主动陪伴。底座 ID1 持续左右跟脸，肩肘在可靠画面和原范围内协调表达；可靠张手/握拳控制夹爪，手掌旋转控制末端的小幅相对转动。
4. 使用文字或语音发出指令，语言任务优先接管。动作结束后，只恢复此前已经开启的陪伴。

默认水平跟脸不使用 ID4 做上下扫描。ID4 可以参与允许的多轴技能，但仍受配置、原始校准、画面和姿态余量约束。人体模仿界面的固定关节配置与陪伴/Agent 的关节策略是不同控制模式。

开启前可选择「允许底座在原范围内左右找脸」。允许时，找脸每轮最多 8 秒，随后原位休息 12 秒再尝试；范围不会逐轮扩大。未允许时，丢脸后原位等待。STOP、暂停或控制权失效后不会因重新识别人脸而自行恢复。

### 动作优先级

**停止与安全检查 → 语音/文字任务 → 可靠手势 → 自主身体表达。**

手势接管其使用的通道，语言任务接管动作执行器。持续表达需要先明确开启陪伴；画面过期、距离未知或过近、目标歧义、控制权失效及运动反馈异常时保持。模型请求有期限和退避，不阻塞本地控制循环。

连续轮廓包括关注、招呼、倾听、好奇、舒展、开心、休息和搜索。七类离散多轴技能为 `greet/listen/curious/stretch/happy/acknowledge/rest`，可设置次数、强度和慢速/正常速度，并与其他语义动作组合。

肩肘基础行程为 SLOW 约 4、SAFE 约 8，速度上限分别为 1.8/s、3/s；实际还会按姿态余量、行为和配置缩小。这些是**归一化位置单位，不是角度或厘米**。原工作范围、量化余量、目标领先上限和写前检查始终生效。

## 对话与保留功能

| 示例 | 行为 |
| --- | --- |
| 打开夹爪 / 合上夹爪 | 保留指定夹爪开合状态 |
| 点头两次 / 左右挥一下 | 执行对应专用手势 |
| 全身打招呼 / 舒展一下 / 认真听我说 | 选择协调身体技能，检查画面及可用关节 |
| 好奇地看看 / 开心地回应 / 点头回应 | 选择对应社交表达 |
| 舒展一下，然后认真听我说 | 按顺序组合已支持的语义技能 |
| 返回原位 / 回到刚才的位置 | 恢复本次连接起点或最近动作起点，仍需通过范围检查 |
| 停止 / 别动 | 优先停止并保持；不会自动回位 |

明确本地口令不需要模型 Key。否定、引用、普通聊天不会只因含有动作词就强制执行。普通夹爪指令可以不依赖相机；显式全身社交技能需要可靠的新鲜画面。

已有视频模仿、MuJoCo 预览、动作编辑与组合、主从臂示教、从臂实测轨迹连续回放仍保留。视频模仿需采集中立姿势再 ARM；Agent 和陪伴按各自条件启动。主臂与从臂同步示教必须使用不同串口。

## 日志与恢复

启动窗口会输出 `Backend log:`。Windows 通常位于 `%LOCALAPPDATA%\so101-human-follow\<project-id>\logs\control.log`；以实际启动输出为准。

| 日志事件 | 用途 |
| --- | --- |
| `decision.graph_node`、`agentic.state_changed` | 决策路由、等待与让出原因 |
| `behavior_accepted/rejected`、`command_queued/started/completed` | 意图是否到达执行层、命令是否被接受 |
| `companion_feedback` | 计划相位、SDK 接受状态、实际发送目标、编码器与等待原因 |
| `body_feedback_changed`、`body_fault_diagnostics` | 首次未响应的关节、目标、反馈及硬件状态 |
| `body_recovery_*`、`body_hold_skipped` | 恢复阶段与取消；缺少证明时为何没有盲写保位目标 |
| `social_feedback_changed`、`agent_motion_*` | 多轴技能开始、实际进展、完成或取消 |

用 `run_id` 区分后端启动，用 `decision_id`、`motion_id` 和会话字段串联一次操作。不要把「发送了目标」等同于舵机实际运动。完整字段和排查步骤见 [AGENTIC_ROBOTICS.md](AGENTIC_ROBOTICS.md)。

发生肩肘保护后，页面保留“肩肘已暂停/等待恢复”和恢复入口，不再反复堆叠红色目标/实测详情。后台故障和首次证据仍保留；暂停、隐藏界面或晚到反馈不会自行解除。

「检查并恢复肩肘」是单次、有限范围的实际往返检查，不是清除提示按钮。需要控制权、有效跟脸设置、新鲜可靠人脸和 **SAFE** 画面；SLOW 状态不满足恢复条件。只有硬件目标、扭矩、状态、双向实测位移与最终稳定保持均验证通过，才解除相应故障轴。可随时停止；不自动重试或增大行程。

## 升级已有安装

1. 保留自己的 `config.json`、`safety_profile.json`、LeRobot 校准记录、`action_library/` 和需要的本地对话记忆。
2. 更新源码与依赖。不要用示例配置覆盖本机设备配置，也不要把本机运行数据提交到仓库。
3. 停止原控制台后重新启动，并刷新浏览器。云端 Key 需重新填写，视觉授权需重新应用。
4. 设备、相机方向、校准或项目目录变化时重新检查跟脸设置。注视状态按项目目录隔离保存，复制到另一目录不会保证继承原设置。
5. 先做小幅真机检查，再验证身体技能、语言抢占、手势和 STOP。旧关键帧动作仍可编辑；缺少从臂校准指纹的旧录制可预览，真机连续回放应重新同步示教。

## 验证

安装对应可选依赖后，可从项目根目录运行离线回归：

```powershell
$env:PYTHONPATH = 'src'
python -B -m unittest discover -s tests -p 'test_*.py'
node --test tests/test_social_ui.cjs tests/test_agentic_ui.cjs tests/test_gaze_ui.cjs tests/test_simulation_api.cjs tests/test_teaching_ui.cjs
```

测试覆盖共享图、模型错误与授权竞态、任务抢占、延迟/量化负载模拟、目标提交、冻结与恢复、停止、前端状态和示教等。具体发布验证结果见 [CHANGELOG.md](CHANGELOG.md)。测试使用模拟硬件；真机表现需要单独验收。

## 已知限制

- 不同姿态与负载下，带载静差仍可能触发停滞判定。已有实机记录出现 ID3 接近名义端点、补偿后的硬件目标仍有残差而暂停的情况；尚不能宣称所有带载连续动作已验收。
- 仅凭编码器轨迹不能完整区分静差、传动阻滞和外力。反馈报警不等于已经判定舵机损坏；应保留日志核对目标、实际位移、供电与硬件状态。
- RGB 图像的大小分级不提供厘米级安全距离、完整三维避障或工业安全保证。大幅动作需在与人隔离、固定且无障碍的活动区域验证。
- 水平跟脸只纠正左右方向，不是完整三维手眼标定；姿态、相机方向或设备变化可能使局部测量不再适用。
- VLM 是可选服务接入能力，不表示仓库捆绑了通用机器人模型，也不保证任意模型服务都支持图片和 Function Calling。
- 网页 STOP 依赖软件与通信状态；实体电源开关仍用于紧急断电。正常断开可能释放扭矩，应先支撑机械臂。

## 参考与许可

技能与组合动作参考 [YareLampGo](https://github.com/ai-maker-lab/YareLampGo/blob/main/docs/composed_skills.md)，连续表达、协调与参数化设计参考 LeLamp、Reachy Mini 和 Blossom 的思路，再由现有 SO-101 执行器适配。项目源码许可见 [LICENSE](LICENSE)；下载的模型及仿真资源遵循各自许可证。
