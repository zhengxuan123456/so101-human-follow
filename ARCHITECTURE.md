# SO-101 1.4：代码架构与重构指南

版本 **1.4.0**，发布标签 `v1.4`。安装与使用见 [README](README.md)，事件字段与排查见 [AGENTIC_ROBOTICS.md](AGENTIC_ROBOTICS.md)。

## 这次重构做了什么

1. **统一决策入口**：文字、语音和自主事件共享 `UnifiedDecisionGraph`；`AgentService` 创建图实例，`AgenticRuntime` 复用它。真实节点为 `assess_event`、`select_local`、`select_model`、`validate_result`。
2. **分开慢决策与快控制**：后台线程观察缓存场景、请求可选模型和产生有时限的行为意图；已有 `ControlEngine` 负责实时仲裁、读取编码器和发送目标。模型延迟不进入电机控制周期。
3. **把身体动作整理为技能**：保留原动作计划与动作库执行器；增加七类多轴社交技能和八类连续表达轮廓。可靠手势只优先占用它使用的关节，语言任务优先于自主行为。
4. **把发送与执行结果分开**：只有匹配的成功写入才提交身体相位；原始校准、范围、组合俯仰、速度及领先量继续约束目标。实际编码器响应和固定名义端点有独立监督。
5. **增加有证据的恢复路径**：`BodyRecovery` 是纯状态机，仍由原串口线程执行。真实往返、硬件目标、扭矩、状态和稳定保持全部通过后才允许解除相应停滞。
6. **补齐可追踪日志**：决策、接纳、拒绝、发送、实测、阻断、保位和恢复均可按事件与会话关联。前端保留简短暂停状态，详细背景报警留在日志。

保留复用的部分包括 Flask/Jinja 页面、相机与 MediaPipe/OpenCV 检测、LeRobot/Feetech 适配、原动作执行器、MuJoCo 仿真、示教和动作组合。这次发布没有引入 ROS，也没有引入 VLA、世界模型或强化学习训练。

## 目录怎么读

```text
so101-human-follow/
├── src/so101_human_follow/  # Python 业务包：下面的模块表对应这里
│   ├── static/             # 浏览器控制器、对话/示教/仿真脚本与样式
│   └── templates/          # Flask/Jinja 页面模板
├── scripts/                # 四个视觉模型下载与校验脚本
├── tests/                  # 模拟反馈、接口、图路由与前端回归
├── models/                 # 本地检测资源；不是通用 VLM 权重目录
├── docs/flowcharts/         # 四张详细 SVG 流程图与离线交互 HTML
├── config.example.json     # 可公开的配置模板
├── pyproject.toml          # 版本、可选依赖、命令行入口和资源打包
├── start_web_preview.bat   # Windows 预览入口
└── start_web_robot.bat     # Windows 真机功能入口，连接仍需网页操作
```

运行时的 `config.json`、设备校准、`safety_profile.json`、Agent 配置/记忆、动作库、日志、下载临时文件和 Python 缓存不属于公开发布包。它们由用户在本机配置或生成；升级时应保留自己的运行数据。

## 每个模块负责什么

以下文件均位于 `src/so101_human_follow/`。

| 模块 | 作用与主要排查入口 |
| --- | --- |
| `__init__.py` | 包版本标识，与 `pyproject.toml` 保持一致 |
| `web_app.py` | 创建本地 Flask 服务、接口、同源会话、模型设置与控制权检查；组装服务与运行时 |
| `web_engine.py` | `ControlEngine` 控制主循环与唯一串口执行层；命令队列、STOP、租约、优先级、写前检查与反馈 |
| `app.py` | 非网页的人体跟随命令行入口 |
| `config.py` | 配置结构、默认项、参数与兼容性校验 |
| `camera_device.py` | 按设备名称/索引采集相机画面，连接、断开与生命周期 |
| `pose_detector.py` | 本地人体、手部、人脸候选及独立复核；识别置信度和目标连续性 |
| `pose_math.py` | 从关键点计算人体/手势控制特征 |
| `gaze_controller.py` | 注视方向的局部实测标定、图像居中控制、限幅和反馈检查 |
| `gaze_storage.py` | 注视标定的保存、绑定与适用性检查 |
| `safety.py` | 人体跟随的映射、有效通道和安全限幅 |
| `safe_range.py` | 用户工作范围、基础校准与有效范围资料 |
| `robot_adapter.py` | LeRobot 适配、原始/归一化位置、校准、受保护的总线读写 |
| `agent_service.py` | 文字/语音任务、取消代次、确认、音频等待与计划派发；拥有共享决策图 |
| `interaction_graph.py` | `UnifiedDecisionGraph` 四节点、条件路由、本地优先、候选校验与过期检查 |
| `agentic_runtime.py` | 自主情境观察、模型限频、退避、候选失效与图外意图提交；不直接访问串口 |
| `agent_client.py` | OpenAI-compatible 模型请求、工具调用、可选图片输入与错误处理 |
| `agent_schema.py` | 模型可用的语义动作白名单及结构/参数校验 |
| `agent_actions.py` | 本地语言意图、关键帧计划、多轴社交技能与动作编译 |
| `agent_memory.py` | 本机 Agent 记忆与有限上下文管理，个人内容不发布 |
| `companion.py` | 跟脸、手势、连续肩肘表达、写入确认及有限逐轴负载补偿 |
| `companion_skills.py` | 根据可靠人脸/手势事件选择表达风格，不直接写电机 |
| `motion_profile.py` | 轨迹与速度曲线的时间计算 |
| `motion_feedback.py` | 已发送硬件目标与固定名义端点的实际进展监督，首次故障留证 |
| `body_recovery.py` | 肩肘单次有界响应验证状态机，不创建第二个串口连接 |
| `robot_trace.py` | 有界结构化诊断事件和关联字段，排除凭证与图像等私有载荷 |
| `speech_normalizer.py` | 语音识别文本与本地口令规范化 |
| `speech_synthesis.py` | 在线/本地音色、合成、取消与播放准备 |
| `simulation.py` | MuJoCo 渲染、动作库、动作编辑与预览 |
| `teach_recording.py` | 主臂/从臂示教录制及保存 |
| `teach_trajectory.py` | 实测轨迹、时序、连续回放及相关校验 |
| `viewer.py` | 视频跟随的图像显示与可视化辅助 |

## 正常调用链

文字/语音：`web_app → AgentService → 共享决策图 → 本地/模型候选 → 校验 → 图外派发 → ControlEngine → RobotAdapter`。

自主情境：`相机检测 → 引擎缓存场景 → AgenticRuntime → 同一个共享决策图 → 再核对当前会话 → 行为意图 → 引擎仲裁`。

基础表达：`可靠场景 + 有效行为意图 → CompanionMotion → 有界身体/跟脸/手势目标 → 写前再次校验 → 原串口执行路径 → 下一周期编码器反馈`。

优先级为：**安全与停止 → 语音/文字任务 → 可靠手势 → 自主表达**。STOP、控制权丢失和新任务可使旧计划/候选失效；图没有持久检查点，不会重放硬件副作用。

## 模型处在什么位置

`models/` 存放本地检测资源。通用 LLM/VLM 由用户配置 API，不随本项目下载或捆绑。VLM 需要服务同时支持图像输入与工具调用；画面发送需单独勾选并应用授权，默认关闭，后端重启或模型配置变化后撤销。

模型输出语义技能、强度和持续时间；电机坐标、校准、限幅和最终控制由本地执行层负责。本地明确口令、跟脸、可靠手势和本地表达不要求云端 Key；未安装 LangGraph 可选依赖时使用有限本地回退。

## 反馈与恢复为什么分开

- **规划目标**：本周期希望发送的值，可能被最终检查拒绝。
- **实际发送目标**：SDK 接受的值，才参与下一周期监督；拒写不提交相位。
- **名义端点**：表达曲线真正要到达的位置，与补偿后的硬件目标区分。
- **实际位置**：新鲜编码器读数，不能用 SDK 成功或经过的时间代替。
- **停滞证据**：首次未响应轴、目标、实测与等待时间；暂停和迟到位置不会自动清除。

缺少新鲜上电/正常状态证明时，不能靠“写当前目标保位”重新给失能舵机上扭矩。显式恢复只做一次有界检查；失败、STOP、会话/身份变化和用户任务接管会终止检查，不自动重试。

## 流程图与排查顺序

![1.4 总流程](docs/flowcharts/overview.svg)

- [语言任务流程](docs/flowcharts/language.svg)
- [主动陪伴流程](docs/flowcharts/companion.svg)
- [执行与反馈流程](docs/flowcharts/execution.svg)
- [离线交互流程图](docs/flowcharts/index.html)：下载后用浏览器打开；GitHub 文件页展示源码。

先检查启动版本和控制权，再看 `decision.*`/`agentic.*` 是否产生有效意图，接着看 `command_*`、`companion_feedback.write_accepted` 与实际关节列表，最后对照编码器和 `body_*` 首次故障。不要把“发送成功”当成动作完成。

## 本版边界

1.4 完成架构整合和离线回归；当前真机带载静差与停滞判断仍需继续适配。已有 ID3 在接近名义端点时触发保护的记录，前端改为中性暂停提示仅是显示调整。普通 RGB 的 SAFE/SLOW 等级不是厘米级测距，也不是无碰撞证明。实际运动效果应在固定、隔离的工作范围内验收。
