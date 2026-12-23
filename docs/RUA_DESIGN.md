# Rua / RobotUse — 大小脑 + 反射三层具身控制架构设计书

> **设计依据**：基于 [ruaplan.md](../ruaplan.md) 整理细化，延续 [DESIGN.md](../DESIGN.md)（`blobfish`）的极简工程哲学——扁平目录、原生 Node.js 22 `fetch` 直连 OpenRouter、纯文本流式 Opcode、零重型框架、可离线 Mock 与全量 Trace 回放。  
> **运行拓扑**：`Mac (Node.js 22+ · Rua Runtime)` ⇄ `LAN / SSH Tunnel (WebSocket + HTTP)` ⇄ `Windows PC (Python · ManiSkill3 / SAPIEN)`。

> **范围** 本文定义 ManiSkill 仿真原型。频率、力阈值、图片大小、缓存命中和响应时间均为待验证的设计参数。每次运行记录实际版本、配置与观测权限，禁止直接把仿真参数用于实体设备。  
> **运行语言约定**：本设计文档采用中文撰写以便沟通审阅，但**系统实际运行语言统一为英文（English）**——包括 Brain / Cerebellum 的 System Prompt、任务指令、Goal 字段、小脑视觉观察句、`facts_patch`、`WakeBundle`、传感器数据包、错误原因码及协议/日志文本。文中提示词与示例里的中文仅作语义示意，落地实现时一律以英文编写。

## 1. 总体架构与三层时标解耦

系统用**三层不同时间尺度的闭环**替代单一慢速 VLM 循环，每一层只解决本层时间尺度内的问题，并且**严格分离“高层意图/空间伺服”与“底层自主物理维持”**：

| 层级 | 运行节点 | 模型 / 引擎 | 频率与延迟目标 | 输入模态 | 核心职责与输出 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **L2 大脑 (Brain)** | Mac · Rua Runtime | OpenRouter（高推理档，如 `reasoning.effort=xhigh`） | 事件驱动（0.05~0.2 Hz，平时休眠） | 高分多视角（第三视角 + 腕部高清）+ 异常因果关键帧 + 原始物理传感摘要 + Append-Only 历史 / `@facts` 账本 | `GoalPlan`（多步子目标队列、验收/中止判据、反射配置如 `holdProfile`/`keepLevel`）+ 增量 `facts_patch` |
| **L1 小脑 (Cerebellum)** | Mac · Rua Runtime | OpenRouter（低推理档，如 `reasoning.effort=low` + Prompt Cache） | 按需单飞（遥测上限 1~4 Hz，首条有效动作目标 < 500ms） | 高频低分双图拼图 + **空间与抽象交互传感包**（位姿/速度/3×3 深度网格 + **反射层提炼的稳定态**如 `HOLDING` / `SOFT_TOUCH`）+ 当前 Goal | 三态直觉：`ACT`（空间位移与反射意图触发，如 `move_delta` / `grip hold`）/ `WAIT` / `ALERT` + `done` |
| **L0 反射与运动层 (Reflex & Motion)** | Windows PC · ManiSkill3 | 确定性物理与运动学引擎（零 LLM、零跨网延迟） | 采样、检测和控制分别标定（§1.3、§6） | 仿真全量原始传感（关节、3D 接触力、左右指尖力、滑移率、夹爪编码器、围栏、看门狗） | **① 自主维持反射**（握持与防滑补偿、触碰顺应软停、姿态稳定）<br>**② 保护性反射**（碰撞停止锁定、围栏、堵转、看门狗）<br>**③ 轨迹插值**（IK/PD/OSC） |

### 1.1 小脑（L1）与反射系统（L0）的职责边界

类比生物运动控制（小脑 vs 脊髓反射弧），**小脑负责“意图与空间协调”，反射系统不仅负责“安全刹车”，更负责“自主接管持续性的底层物理闭环”**：

| 物理行为 | L1 小脑（意图与空间伺服）负责什么 | L0 反射系统（自主维持 + 安全保护）负责什么 |
| :--- | :--- | :--- |
| **握持与搬运** | 对准物体后触发一次 `grip hold`；只看高层状态 **`GRIP: HOLDING`**（已握住）即可开始抬升和搬运，全程无需再操心夹爪控制；到达放置点后发 `grip release` | 接管完整握持闭环：闭合建压 → 轻微偏心时局部顺应居中 → 确认握稳上报 `HOLDING` → **搬运期间 目标 50–200 Hz 后台持续保握与防滑加力补偿**（按 `fragile/normal/firm` 限幅）；仅在彻底脱手无法挽救时上报 `GRIP_LOST` |
| **下降与轻触** | 结合视觉和 3×3 深度网格下发 `descend` 靠近桌面或目标，看到 `CONTACT: SOFT_TOUCH` 后切换下一步 | 按标定频率监控接触力，轻触即柔和止停并微卸多余下压力，防止硬砸；小脑无需手算毫米级力控 |
| **姿态保持** | 搬运期间只输出空间平移 `move_delta dx dy dz` | 若当前 Goal 开启 `keepLevel=true`，L0 在插值中自动锁住 Roll/Pitch 并平滑抑制加减速晃动 |
| **碰撞与越界** | 不负责毫秒级防撞；收到 `MINOR` 边界提醒后调整空间方向，收到 `CRITICAL` 时自动冻结 | 本地触发停止 + `REFLEX_LOCKED` 锁定并直报大脑；微越界自动安全裁剪 |
| **传感数据消费** | 消费**空间传感**（位姿、速度、3×3 深度、限位余量）+ **L0 抽象态**（`HOLDING`/`EMPTY`、`SOFT_TOUCH`/`SIDE_BRUSH`），免心算、不处理噪声与底层力矩 | 独占消费**原始高频物理传感**（左右指尖力、3D 力矢量、滑移速度、关节力矩），用于实时闭环控制，并同步归档供大脑事后诊断与 Dashboard 观测 |

持续维持与保护均在 PC 本地运行。通过回放分别测量掉件、碰撞、误停和响应延迟，验证这项分工能改善哪些场景。

### 1.2 系统总体拓扑

```mermaid
flowchart TB
    subgraph Mac["Mac · Rua Runtime (Node.js 22 / TS)"]
        User["User Task"] --> Brain["L2 Brain (OpenRouter · xhigh)"]
        Mem["Brain Facts Ledger (mergeFacts + Lazy Epoch Compaction)"] <--> Brain
        Brain -->|"GoalPlan + Reflex Profiles (goal_epoch++)"| GQ[("Goal Queue")]
        GQ --> DS["Decision Scheduler"]
        DS -->|"Single flight"| Cer["L1 Cerebellum (OpenRouter · low)"]
        Cer -->|"Observation + action lines"| Parser["Harness · Stream Parser"]
        Parser -->|"Validated opcodes"| AQ[("Action Queue")]
        Parser -->|"alert + reason code"| WM["Wake Manager"]
        Parser -->|"Visual observation"| Trace
        Det["Deterministic Detector (Timeout / Stall / Oscillation)"] --> WM
        PR["Perception Router + Keyframes"] --> Latest["Latest Frame + World State"] --> DS
        Latest --> Det
        DS --> Trace
        PR -->|"Event-Driven High-Res Multi-View + Keyframes + Raw Peaks"| WM
        WM -->|"Coalesced WakeBundle"| Brain
        Trace["Trace & 3-Track Dashboard"]
    end

    subgraph PC["Windows PC · ManiSkill3 Server (Python)"]
        GW["FastAPI + WebSocket Gateway"]
        Exec["Executor · epoch / goal / freshness / dependencies"]
        subgraph Reflex["L0 Reflex Engine (50-200Hz)"]
            AutoRef["Autonomic Reflexes (Grasp-Hold / Anti-Slip / Compliance / Keep-Level)"]
            SafeRef["Protective Reflexes (Collision E-Stop / Geofence / Stall / Watchdog)"]
        end
        Motion["Motion Controller (IK / PD / OSC)"]
        Sim["ManiSkill3 / SAPIEN Physics"]
        RawSensors["Raw Sensors (Cameras + Kinematics + Depth + 50Hz Force/Tactile/Slip)"]

        GW --> Exec
        Exec --> Reflex
        Reflex -->|"Allowed / Clamped / Sustaining Ctrl"| Motion
        Clock["Simulation Clock + Episode Budget"] --> Sim
        Motion --> Sim
        Sim --> RawSensors
        RawSensors -->|"50-200Hz Local Closed Loop"| Reflex
        Reflex -->|"Abort / Soft-Stop"| Exec
        Reflex -->|"Abstracted Reflex State + Events"| GW
        RawSensors -->|"Low-Res + Depth + Kinematics / High-Res Snapshot"| GW
    end

    AQ <-->|"LAN WebSocket (Opcodes / Receipts / Preempt / Heartbeat)"| GW
    GW -->|"Fast Telemetry Stream (Abstracted State + Spatial Sensors)"| PR
    GW -->|"MINOR Reflex Events"| DS
    GW -->|"CRITICAL Reflex Events (E-Stop / Grip Lost)"| WM

    style Brain fill:#ede9fe,stroke:#7c3aed,stroke-width:2px
    style Cer fill:#d1fae5,stroke:#059669,stroke-width:2px
    style Reflex fill:#fee2e2,stroke:#dc2626,stroke-width:3px
    style WM fill:#fef3c7,stroke:#d97706,stroke-width:2px
```

**通信与测量** 使用 WebSocket 传送动作、回执、心跳和事件，HTTP 负责重置、快照、评测与健康检查。遥测只保留最新待发帧，锁定与回执优先，图像编码不得阻塞物理循环。分别测量本地检测、停止生效和 Mac 收到事件的延迟。

### 1.3 仿真时钟与回合预算

PC 的 Simulation Clock 独占环境步进。网络线程只投递指令。按 ManiSkill 3.0.1 的 [SimConfig](https://maniskill.readthedocs.io/en/latest/_modules/mani_skill/utils/structs/types.html) 与 [BaseEnv](https://maniskill.readthedocs.io/en/latest/_modules/mani_skill/envs/sapien_env.html)，默认物理频率 100 Hz、控制频率 20 Hz，一次 `env.step()` 内含 5 个物理子步。[PickCube-v1](https://maniskill.readthedocs.io/en/latest/_modules/mani_skill/envs/tasks/tabletop/pick_cube.html) 注册上限为 50 个控制步，默认对应 2.5 秒仿真时间。实时等待期间持续发保持动作也会消耗步数。

| 模式 | 模型推理期间的时钟行为 | 主要用途 |
|---|---|---|
| Paused | 已开始的动作继续到约定边界，无可执行动作时冻结物理 | 隔离模型延迟，测决策能力 |
| Real-Time | 目标每秒墙钟推进一秒仿真时间，空闲时仍执行保持控制 | 测等待、过期和掉件 |
| Scaled-Time | 按固定比例推进，例如 0.25 倍 | 测延迟敏感性 |

- `reset` 返回实际频率、步数上限、时钟模式和倍率。记录运行时实测速率，落后时禁止跳过反射检查追帧。调整步数、倍率或暂停策略的运行按自定义协议单列。
- 物理持续时间按仿真时钟计算。心跳、请求、Goal 超时与总耗时按各端单调墙钟计算，暂停期间仍有效。PC 同时记录每帧的本地单调时间与物理步号。
- 碰到 `terminated`、`truncated` 或总预算耗尽就停止派发，封存末态与终止原因，评分前禁止自动重置。分别记录任务成功与超时，不能把截断当成成功。

---

## 2. 持续感知与分层多传感器融合（Perception Router）

> 对应 [ruaplan.md](../ruaplan.md)：「较高频率、低分辨率的图片传给小脑；事件性的低频率、高分辨率甚至第三视角的图片传给大脑」，并按 L0/L1/L2 分层原则将传感器数据分为**底层原始传感（L0 闭环 & L2 事故复盘）**与**任务级多传感包（L1 小脑实时融合）**。

### 2.1 分层传感数据流

| 传感层级 | 典型数据 | 频率 | 主要消费者 | 设计目的 |
| :--- | :--- | :--- | :--- | :--- |
| **原始高频物理传感（Raw L0）** | 左右指尖实时法向/切向力 `[fL, fR]`、3D 接触力矢量 `[fx,fy,fz]`、夹爪微滑移率 `slip_rate`、关节力矩与电流 | 50~200 Hz | **PC 侧 L0 反射引擎**（实时消费）<br>同步摘要写入 RingBuffer 供 **L2 大脑诊断** 与 **Dashboard 曲线** | 供反射层做毫秒级握持加力、防滑、触碰卸力与急停；不在正常循环中塞给小脑干扰低思考推理 |
| **小脑多传感包（`SensorPacket`）** | 末端运动学 + 局部 3×3 深度网格 + **L0 提炼的稳定交互态**（`hold_state`、`contact_state`、`active_reflexes`）+ 安全余量 | 1~4 Hz | **Mac 侧 L1 小脑** | 给小脑补齐纯 RGB 缺失的深度、速度与交互结果，同时保持语义高层、极简（~75 Tokens/帧） |

### 2.2 小脑多传感器数据包（`SensorPacket`）

PC 端每帧随低分图像同步推送 `SensorPacket`（下列为完整字段示例，实际按阶段选取，字节与 Token 以实测为准）：

| 传感域 | 字段 | 来源 | 小脑决策价值（只看空间与结果，不操心底层力控） |
| :--- | :--- | :--- | :--- |
| **1. 末端运动学** | `ee_pos_cm [x,y,z]`<br>`ee_rpy_deg [r,p,y]`<br>`ee_vel_cm_s [vx,vy,vz]` | `agent.tcp.pose` + 线速度 | 明确绝对高度与朝向；由调度器结合动作依赖判断是否等待 |
| **2. 局部 2.5D 深度** | `depth_grid_cm`（3×3 网格，9 个值）<br>`center_depth_cm`<br>`obj_relief_cm` | 腕部深度图 3×3 区域中位数（剔除无效点） | 赋予小脑局部地形直觉：正下方精确距物距离、物体相对桌面凸起高度、边缘落差 |
| **3. 握持反射态（L0 抽象）** | `hold_state`: `OPEN \| CLOSING \| COMPLIANT_SEAT \| RELEASING \| HOLDING \| SLIP_COMPENSATING \| EMPTY \| LOST`<br>`hold_profile`: `off \| fragile \| normal \| firm`<br>`grip_width_cm` | **L0 握持反射引擎状态机** | **小脑只需知道“已握住 (`HOLDING`)”或“抓空 (`EMPTY`)”**，无需关心左右指各几牛顿或如何维持夹紧力；`grip_width_cm` 仅作物体宽度确认 |
| **4. 接触反射态（L0 抽象）** | `contact_state`: `FREE \| SOFT_TOUCH \| SIDE_BRUSH \| BLOCKED \| COLLISION`<br>`contact_dir`: `none \| bottom \| left \| right \| front \| back`<br>`contact_surface`: `none \| table \| object \| obstacle` | **L0 触碰/顺应反射引擎** | 告诉小脑“已轻触底面 (`SOFT_TOUCH`)”或“左侧轻微擦碰物体 (`SIDE_BRUSH:left`)”，指导空间修正，无需小脑做力控微调 |
| **5. 激活反射与安全余量** | `active_reflexes`: `string[]`（如 `["GRASP_HOLD:normal", "KEEP_LEVEL"]`）<br>`ws_warn`（距围栏 `<5cm` 的轴）<br>`min_joint_margin`<br>`motion_state`, `reflex_locked` | **L0 ReflexEngine** | 明确哪些反射正在后台托底、是否接近围栏或关节限位 |

#### 2.2.1 喂给小脑的紧凑传感文本格式（目标约 75 Tokens，待测）

`PerceptionRouter` 将 `SensorPacket` 压缩为低推理模型可直接读取的 `[SENSOR_PACKET]`：

```text
[SENSOR_PACKET #24 t=8.2s epoch=3 goal=G3 state=IDLE]
POSE: pos=(18.4, -4.2, 14.8)cm rpy=(179, 0, -12)deg vel=(0.1, 0.0, 0.0)cm/s
DEPTH_3x3(cm): [14.2, 13.8, 14.1 | 13.9, 8.6, 13.7 | 14.3, 13.9, 14.0] (center=8.6cm, relief=+5.3cm)
GRIP: state=HOLDING profile=normal width=4.1cm
CONTACT: state=FREE dir=none surface=none
REFLEX: active=[GRASP_HOLD:normal, KEEP_LEVEL] locked=false
LIMITS: min_joint_margin=J4:28deg ws_warn=none
SIGNALS: stationary, holding_stable
```

> **语义标签（`SIGNALS`）设计**：只输出与空间决策或阶段切换直接相关的直觉信号，例如：
> - `holding_stable` → 小脑放心执行搬运，不发任何夹爪指令；
> - `slip_compensating` → L0 正在自动加力防滑，本地调度暂停相关动作 等稳定；
> - `grip_empty` → 握持反射闭合后未夹到物体，小脑决定张开重对准或 `alert`；
> - `soft_touch_bottom` → `descend` 已温和触及表面，可转为 `grip hold` 或 `grip release`；
> - `side_brush_right` → 空间位置偏左导致右侧轻擦，小脑微调水平位置。

### 2.3 双通道视觉路由与因果关键帧缓冲

| 通道 | 消费者 | 帧率 / 触发策略 | 分辨率与格式 | 视觉辅助叠层 |
| :--- | :--- | :--- | :--- | :--- |
| **Fast Channel（高频低分）** | 小脑 | 自适应 1~4 Hz：运动/画面变化期 3~4 Hz；静止防抖降为 1 Hz；动作队列排空立即补 1 帧 | `512×256` 横向拼图（左 `wrist_rgb 256×256` + 右 `base_rgb 256×256`），JPEG q=65（~15KB） | 腕部图中心绘**绿色十字准星** + 顶部紧凑 HUD（`Z:14.8 D:8.6 GRIP:HOLDING`） |
| **Deep Channel（事件高分）** | 大脑 | 仅在 `WakeManager` 唤醒时按需调用 `GET /snapshot/highres` | `base_rgb` (`640×480`, q=85) + `wrist_rgb` (`512×512`, q=85) + 可选 `side_rgb` (`640×480`, q=85) | 第三视角叠加基座坐标轴指示（`+X/+Y/+Z`）与安全工作空间边界投影 |

- **10 秒因果关键帧环（Keyframe RingBuffer）**：Mac 内存保留最近 10 秒、每 0.5 秒 1 帧低分拼图 + `SensorPacket` + **L0 原始物理力/滑移摘要**（内存 < 700KB）。当异常唤醒大脑时，自动抽取 **`[异常前 1.5s, 异常瞬间]`** 与 **`当前高分多视角帧 + 原始力/滑移峰值`** 一起打包，让大脑直接看清事故因果（例如物体滑落前左右指受力失衡趋势或碰撞受力方向）。

### 2.4 最新观测与决策调度

PC 为每次采样生成 `episodeId + observationId`，绑定时间、物理步、相机位姿、标定版本与传感摘要。Mac 按序更新 World State，保留来源、有效性和时间戳，缺失值标记为 unknown。延迟帧不得覆盖新帧。每个视角只保留最新待处理帧，异常帧与回执独立留存。半秒采样的环形缓冲只能提供最近邻帧，事件发生时 PC 另存带步号的快照或记录时间差。

**Decision Scheduler** 将图像到达与模型调用分开。每个小脑最多一个在途请求，期间合并普通更新。目标切换、前置条件满足、队列即将耗尽或需要局部修正时，取最新同步观测。已有足够动作、反射补偿、等待握持建立或锁定期间不调用小脑。仅当下一步所需信息已具备时允许提前规划。

**观测权限** 每次运行声明 `vision`、`sensors` 或 `oracle`。按模式过滤模型输入、事件、HUD、历史与诊断包。明确标记接触对象身份、目标真值、指定物体的 `is_grasping`、直接读取的滑移速度等特权信息。视觉组仍保留共用本地保护。评分真值只进入评测端。记录原始、估计、不可用三种来源，缺失的电流或触觉通道不得伪造。

---

## 3. 双队列协议、`goal_epoch` 隔离与机械臂 Opcode

> 对应 [ruaplan.md](../ruaplan.md) 的 `Brain -> Goal Queue -> Cerebellum -> Action Queue -> Motion Controller` 流水线。

### 3.1 计划切换与动作有效性

每个 episode 由 PC 分配唯一 ID。重规划替换或抢占时递增 epoch，同一计划切换子目标时更新 goalId。大脑结果绑定发起时的 episode、计划版本和目标，过期结果不得覆盖新计划或写入 facts。

1. Mac 先冻结旧目标，终止旧 SSE，丢弃迟到的增量和未发送动作。PC 收到切换请求后阻止旧动作启动，在可中断边界停止运行中动作，报告实际末态。姿态和握持维持独立于计划，不自动松爪。
2. PC 校验并原子安装新目标和约束，返回匹配的 `goal_ack`。Mac 收到 ACK 后才恢复派发。重复同步幂等，旧同步不得回滚版本。断线重连先核对当前版本、锁定状态和未决动作，禁止盲目重放。
3. PC 在入队和实际启动前检查 episode、epoch、goalId **严格相等**，再检查观测、依赖、锁定与运动约束。按 episode 和动作 ID 去重，重复请求返回现有状态，载荷冲突直接拒绝。
4. 以 PC 保存的采样时间计算 `ageMs = startMonoMs - captureMonoMs`，同时核验仿真步差、目标和接触条件。按动作类型设置有效期上限，暂停实验单列墙钟与仿真年龄。来源不明或过期回传 `STALE`，请求新观测。版本一致也不能跳过检查。
5. 失败、取消、失效或裁剪导致前提不成立时，取消后续依赖链，拒收旧批次迟到指令。流中断时保留已执行回执，重新观察后决定是否重试。每个动作只产生一个终态。

```ts
interface RobotAction {
  type: 'opcode'
  episodeId: string
  epoch: number
  goalId: string
  batchId: string
  id: number
  observationId: number
  validForMs: number
  dependsOn: number[]
  requires?: { holdState?: 'HOLDING' | 'OPEN' }
  op: string
  args: (number | string)[]
}
```

这些字段由 Harness 填写。PC 对观测 ID 查本地采样记录，不信任客户端声明的时间。动作启动后由 L0 持续监测接触、约束与停止条件。

### 3.2 Goal 数据结构（Brain → Goal Queue → Cerebellum & Reflex）

```ts
export type GoalKind =
  | 'APPROACH'    // 粗接近目标上方或前方
  | 'ALIGN'       // 精细视觉+深度对准
  | 'GRASP'       // 软下降 + 触发握持反射 + 试提验证
  | 'TRANSPORT'   // 携带物体避障搬运（由 L0 自主维持握持）
  | 'PLACE'       // 对准放置区 + 软接触轻放 + 解除握持反射撤离
  | 'PUSH'        // 可控接触推动/拨动
  | 'INSPECT'     // 移动机械臂换视角排查遮挡
  | 'RECOVER'     // 异常恢复（抬升脱困/复位）

export type HoldProfile = 'off' | 'fragile' | 'normal' | 'firm'

export interface Goal {
  goalId: string
  epoch: number
  kind: GoalKind
  objective: string                      // 供小脑直接转译的一句话子目标
  visualAnchor: string                   // 目标视觉特征描述
  relevantFacts?: string[]               // 大脑为本 Goal 精选的 0~2 条只读事实提示（Goal 内固定前缀）
  approxTargetCm?: [number, number, number]
  approachHint?: 'top_down' | 'front' | 'side' | 'any'
  constraints: {
    maxStepCm?: number                   // 默认 8cm；精调阶段可限制为 3cm
    speedScale?: number                  // 0.2 ~ 1.0
    holdProfile?: HoldProfile            // L0 握持反射默认档位（fragile/normal/firm）
    keepLevel?: boolean                  // true 时激活 L0 姿态水平稳定反射
    forceStopN?: number                  // 仅可收紧 PC 碰撞急停阈值（默认 15N）
    touchStopN?: number                  // 仅可收紧 PC 轻触软停阈值（默认 2.5N）
  }
  successCriteria: string                // 视觉验收描述，不执行自由文本
  successChecks?: { field: 'holdState' | 'zCm'; op: 'eq' | 'gte'; value: string | number }[]
  abortConditions: string[]              // 命中即触发 alert 唤醒大脑
  timeoutMs: number                      // 单 Goal 确定性超时阈值
}
```

### 3.3 机械臂流式 Opcode DSL（意图触发型，Cerebellum → Action Queue → PC）

延续 [opcode.ts](../src/opcode.ts) 的纯文本按行流式协议（遇 `\n` 立即白名单校验并推入异步 `ActionQueue`）。**夹爪与接触类指令采用“意图触发”语义，具体持续维持全部委托给 L0 反射引擎**：

```text
# 1. 空间运动意图（基座坐标系相对位移，单位 cm，硬限幅 ±10cm；+X前 +Y左 +Z上）
move_delta <dx> <dy> <dz> [speed]
align_pixel <u> <v>                    # 腕部子图像素，坐标转换见 §4.3
# 末端工具坐标系相对位移（单位 cm；+Z沿夹爪轴向探入，适合斜抓/插孔）
move_ee <dx> <dy> <dz> [speed]

# 基座绝对坐标移动（单位 cm，受工作空间围栏保护，用于快速粗定位/撤回）
move_to <x> <y> <z> [speed]

# 末端姿态调整（单位 deg；若 L0 开启 keepLevel，Roll/Pitch 自动锁定，小脑仅需 rotate）
rotate <dyaw>
orient <roll> <pitch> <yaw>

# 2. 反射原语触发（由 L0 50-200Hz 自主闭环执行与维持）
descend <dz> [touch_n]                 # 触发【触碰顺应反射】：柔和下降，轻触即停并微卸压
grip hold [fragile|normal|firm]        # 触发【握持与防滑反射】：闭合建压→确认 HOLDING→后台持续防滑保握
grip release                           # 解除【握持反射】并平稳张开夹爪
grip set <0.0..1.0>                    # 仅用于抓取前预张开宽度（不激活持续握持反射）

# 3. 复位与等待
home
wait                                   # 仅在模型判断信息不足时请求新观测
alert <reason_code>                    # 请求重规划，级别由 Harness 按事件确定
done                                   # 请求验收当前子目标

# 调度器自动决定等待稳定观测或提前规划，无需模型输出 sync / stream

```

---

## 4. 小脑直觉机制与低思考 Prompt 设计

> 对应 [ruaplan.md](../ruaplan.md)：「6 luna low；快速把计划转译为动作指令、快速把异常警告给大脑；提示词有快速输出动作的转译指示，能不怎么思考就能得知机械臂控制方法」。

### 4.1 直觉路由与验收

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Ready: goal_ack and fresh observation
    Ready --> Acting: ACT opcode
    Acting --> Ready: need next decision
    Acting --> Waiting: pending dependency
    Ready --> Waiting: wait
    Waiting --> Ready: relevant state changed
    Waiting --> WakeBrain: progress timeout
    Ready --> WakeBrain: alert
    Ready --> Verify: done
    Acting --> Verify: checkable condition reached
    Verify --> Ready: not yet satisfied
    Verify --> Idle: next goal
    Verify --> WakeBrain: plan completed
    WakeBrain --> Idle: validated plan
```

### 4.2 小脑复述视觉观察，Harness 提取动作

**默认提示词（中文示意；实际运行 Prompt 与模型观察句统一使用英文）**

> 先用一句短话说出你从画面中看到、对下一步有用的信息，例如目标相对准星的位置、两指是否对齐或哪里被遮挡。不要抄写传感器读数，也不用解释计划。然后另起一行写动作，每行一条。画面和传感器矛盾时指出矛盾，必要时用 alert 求助。

以下是三个独立的输出示例。观察与动作在同一次生成中完成，无需 `@obs`、`@mode`、`@act` 或额外确认轮次。

```text
红块中心在准星右上方。
align_pixel 148 103
```

```text
红块在两指之间，两侧间隙接近。
grip hold normal
```

```text
看起来夹住了红块，但指尖没有接触信号。
alert grip_uncertain
```

**流式提取规则**

1. Harness 只解析模型本轮可见输出。缓存跨 SSE 分块的半行，遇换行或正常结束再处理完整行。中断、超时或抢占时丢弃残行。
2. 动作前的观察文本按原样关联 observationId 写入 Trace。允许省略标签，也兼容旧的 `@obs` 前缀。观察缺失单独计数，不为补一句描述重试。观察不作为物理事实，也不直接写入长期记忆。
3. 去除首尾空白后，只有整行符合 §3.3 的指令名、参数类型、数量和范围才是候选指令。禁止在句中搜关键词、从描述推测动作或自动补参数。引号、引用块、代码围栏内的示例不得执行。若观察中出现疑似动作示例或否定指令（如“不要执行 grip release”），整轮停止派发并记录歧义。
4. 候选动作通过 §3.1 检查后逐条入队，执行前由 PC 复检。格式错误的指令或动作之间夹入说明时停止解析，取消该批未执行的依赖动作，保留实际回执。仅有观察且正常结束时记为无指令，受限重试，连续失败按 §5.1 升级。

| 提取出的指令 | Harness 的处理 |
|---|---|
| `grip hold normal` | 触发一次握持，等待 L0 返回稳定态。等待期间不重复推理 |
| `move_delta 0 0 3` | 若属于试提，执行器要求握持稳定。执行后按步长和目标条件决定是否续接 |
| `wait` | 等待相关状态变化或截止时间。连续无进展升级 P1 |
| `alert occluded` | 冻结关联批次，由 Harness 补齐关键帧、传感与回执，合并唤醒 |
| `done` | 请求验收当前 Goal，不直接宣告全任务成功 |

控制标记终止本轮解析，后续文本不执行。若已有动作，`done` 只登记验收请求。最后一个依赖动作成功且拿到动作完成后的观测才可推进。可计算条件由本地白名单谓词 successChecks 全部通过后自动验收，拒绝未知字段、类型不符及无效运算符，不为确认单独调用模型。开放式视觉条件使用下一次必要观察。无法验证时保留未决状态，超时交大脑。首次试提、释放等动作各自检查前置条件。

### 4.3 手眼转换与上下文管理

**空间转换** 小脑输出 `align_pixel 148 103`，原点是腕部子图左上角，向右为 u，向下为 v。PC 根据该 observationId 还原裁剪、缩放和相机坐标，以有效深度、内参和采集时的外参反投影到基座系，再结合当前 TCP、抓取偏置和允许移动平面生成限幅位移。首版只做横向对齐，下降由独立动作触发。标定缺失、深度无效、视角过期或目标被遮挡时拒绝移动并重新取帧。旋转腕部后重新使用对应帧的变换，禁止固定像素方向或步长表直接驱动机械臂。

**确定性等待** `CLOSING` 和 `SLIP_COMPENSATING` 期间由 L0 控制夹爪与运动约束，调度器暂缓依赖握持的动作。抓空按 Goal 重试预算处理，耗尽后产生 `alert grip_empty`。同一动作未结束时禁止重复派发，独立动作可提前规划。

**Goal 内上下文** 固定 system 和 ActiveGoal（含最多两条 relevantFacts），只追加实际送入模型的观测和输出。超过 8 帧时批量保留最新两图和近期文字，切换目标或版本时重建短上下文。语义记忆由大脑维护，异常原因码由 Harness 写入 WakeBundle。缓存断点仅在服务支持时启用，按返回的 cached_tokens / prompt_tokens 统计，缺失标为未知。

---

## 5. 大脑深度推理、长记忆与激活机制（Wake Manager）

> 对应 [ruaplan.md](../ruaplan.md)：「6 luna xhigh；输出计划给小脑执行；大脑有较长的记忆」与「大脑的激活机制」。

### 5.1 Wake Manager 分级、合并与单飞调度

`WakeManager` (`src/wake-manager.ts`) 统一汇聚三类唤醒源（**小脑 `ALERT`**、**确定性事件检测**、**PC 反射硬事件**）：

| 优先级 | 触发事件 | 本地立即动作 | 事件合并防抖窗 | 大脑推理期间小脑状态 |
| :--- | :--- | :--- | :--- | :--- |
| **P0** | 碰撞、脱手、严重堵转、看门狗停止 | PC 立即锁定，中止相关运动，Mac 冻结队列并抢占低优先级推理 | 150ms，仅合并通报 | 等待独立复位许可与有效目标 ACK |
| **P1** | 小脑 alert、目标超时、振荡、持续无进展或语法失败 | 撤销依赖链并保持当前允许的维持控制 | 400ms | 暂停，等待恢复计划 |
| **P2 (ROUTINE)** | `TASK_START` / `PLAN_COMPLETED`（GoalQueue 空）/ `LOOKAHEAD_REQUEST` | 验收等末态，提前规划读取最新观测 | `300ms` | `PLAN_COMPLETED` 暂停等验收；`LOOKAHEAD` 时小脑**继续运行** |

**恢复握手** 每次锁定由 PC 生成新的 lockId。大脑只可请求恢复。Mac 绑定当前 episode、lockId 和请求 ID。PC 独立检查触发原因是否解除、观测是否有效、通信是否恢复、是否仍有未决运动及本地复位策略。拒绝或超时保持锁定。复位获准仅进入无动作的待命态，再安装新目标。任何新锁定均使旧许可失效。防抖窗不延迟停止。

#### 确定性事件检测器（复刻升级 [guard.ts](../src/guard.ts)）
在 Mac Harness 内零 LLM 成本持续运行：
- **`GOAL_TIMEOUT`**：当前 `ActiveGoal` 超过 `goal.timeoutMs` 未完成。
- **`PROGRESS_STALL`**：连续 4 轮 已成功执行的空间移动 后末端 3D 净位移 `< 1.0cm` 且画面变化 `< 0.5%`。
- **`OSCILLATION_LOOP`**：连续 4 步位移正负来回抵消（总路程 `> 4cm` 但净位移 `< 0.6cm`），识别视觉伺服过冲振荡。
- **`SYNTAX_FAIL_STREAK`**：小脑连续 3 轮触发 Opcode 白名单校验失败。

### 5.2 大脑长记忆与 Cache 友好机制（复刻升级 CUA `@facts` + Append-Only）

延续并复用 CUA（[mode2-agent.ts](../src/mode2-agent.ts) 的 `mergeFacts()` 与 [llm.ts](../src/llm.ts) 的 `compactEpochMessages()` + 双 `ephemeral` 断点）已验证的记忆与缓存机制，兼顾**短任务极简零开销**与**长程多阶段任务防失忆**：

1. **职责原则：语义 `facts` 完全由大脑模型自己写，系统只做持久化与传感呈现**
   - 物理世界中所有不可见或跨步骤的语义信息——例如**容器/抽屉探索内容**（关上后相机看不见）、**进度计数与任务 checklist**（如已放第 2/3 个物体）、**隐式物理规律与避坑经验**（如“柜门需向左推”“某物体偏滑需用 `firm`”）、**初始参照位置**——只能由大脑自己判断并按 `key: value` 增量写入 `facts_patch`。
   - Harness 不尝试猜测或替模型写语义 fact，只负责两件事：① 用 `mergeFacts()` 持久化存储（同名 `key` 自动覆盖更新，天然适配物理世界状态变动）；② 每次唤醒时在 `WakeBundle` 中如实提供 L0 原始传感器与反射摘要，由大脑自行决定哪些值得写进长期 `facts`。
2. **KV Cache 友好：平时严格 Append-Only，绝不改写历史前缀**
   - `brainMessages[0]`：`system`（静态规划规范，**Cache 断点 1**）；
   - `brainMessages[1]`：`user`（用户任务 + 固定环境参数如工作空间与相机标定）；
   - `brainMessages[2..N]`：每次唤醒**只向尾部追加** `user(WakeBundle: 合并事件 + 高分多视角 + 因果关键帧 + L0 传感摘要 + 小脑事件码)` → `assistant(JSON 规划 + 增量 facts_patch)`，配合 [llm.ts](../src/llm.ts) 的 `prevUserIdx`（**Cache 断点 2**）。
   - **关键点**：正常唤醒期间**绝不往头部重插动态变化的记忆文本，也不逐轮删旧图**。短程任务（如 `PickCube`，大脑仅唤醒 1~3 次）仅追加必要材料，实测复用率与总费用。
3. **长程任务兜底：低频 Brain Epoch Compaction**
   - 仅当超长程任务触发阈值（大脑唤醒 `> 6~8` 次或累计高分图 `> 12` 张）时，一次性执行类似 `compactEpochMessages()` 的懒压缩：
     - 剥离早期高分图，将 Harness 累积的完整持久化 `facts`（含已完成里程碑、探索发现、最新物体状态与避坑经验）打包为单条 `[EPISODE_MEMORY]` 放在 `brainMessages[2]`；
     - 保留最近 2 次唤醒完整图文上下文，开启下一个高命中 Cache Epoch。

### 5.3 大脑输出契约（JSON）

大脑返回候选计划（实际运行时 `diagnosis`、`objective`、`visualAnchor`、`facts_patch` 等文本字段均使用英文，下方中文仅作语义示意）。Harness 校验请求版本、字段、数值边界及目标前提，为每个 Goal 注入 epoch。需要恢复时先走独立复位握手。目标安装成功后才提交本地队列和 facts。若响应丢失，先查询 PC 的活动版本再决定是否补交。

```json
{
  "diagnosis": "搬运提速阶段发生 GRIP_LOST。L0 原始传感回放显示防滑反射已加力至 normal 档上限仍持续滑移，说明目标偏滑/偏重且提速偏急。",
  "facts_patch": [
    "red_cube_state: on_table_shifted (left-front, unobstructed)",
    "red_cube_physics: slippery/heavy -> requires holdProfile=firm & speedScale<=0.4",
    "checklist: [ ] grasp red_cube, [ ] place on target"
  ],
  "queue_op": "REPLACE_ALL",
  "request_recovery": true,
  "goals": [
    {
      "goalId": "G4",
      "kind": "RECOVER",
      "objective": "解除夹爪并垂直抬升至安全观测高度 z=22cm",
      "visualAnchor": "上方安全空间",
      "constraints": { "maxStepCm": 8, "speedScale": 0.7, "holdProfile": "off" },
      "successCriteria": "ee_pos_cm.z >= 21 且 GRIP.state=OPEN",
      "abortConditions": ["触发碰撞急停"],
      "timeoutMs": 8000
    },
    {
      "goalId": "G5",
      "kind": "ALIGN",
      "objective": "移动到红块正上方约9cm处，使红块严格对齐腕部准星中心",
      "visualAnchor": "桌面左前方的红色正方体木块",
      "approachHint": "top_down",
      "constraints": { "maxStepCm": 5, "speedScale": 0.5, "holdProfile": "off" },
      "successCriteria": "红块在腕部中心 ±15px 内且 center_depth_cm 在 7~10cm",
      "abortConditions": ["红块消失或被遮挡"],
      "timeoutMs": 15000
    },
    {
      "goalId": "G6",
      "kind": "GRASP",
      "objective": "合规软下降贴近红块，触发 firm 握持反射确认握稳后抬升 6cm",
      "visualAnchor": "腕部正中心红色木块",
      "relevantFacts": [
        "red_cube_physics: slippery/heavy -> use grip hold firm and lift slowly"
      ],
      "constraints": {
        "maxStepCm": 3,
        "speedScale": 0.4,
        "holdProfile": "firm",
        "keepLevel": true,
        "touchStopN": 2.5,
        "forceStopN": 12.0
      },
      "successCriteria": "GRIP.state=HOLDING 且抬升至 z>=14cm",
      "successChecks": [{"field":"holdState","op":"eq","value":"HOLDING"},{"field":"zCm","op":"gte","value":14}],
      "abortConditions": ["grip hold 结果为 EMPTY", "触发 GRIP_LOST"],
      "timeoutMs": 15000
    }
  ]
}
```

当 `queue_op` 为 `"TASK_DONE"` 时调用 `/evaluate` 评测并结束；为 `"TASK_FAIL"` 时安全终止并落盘原因。

---

## 6. 反射引擎详细设计（Windows PC · ManiSkill3）

> 对应 [ruaplan.md](../ruaplan.md) 中红色高亮的 `Reflex Engine`，运行在 Windows PC 的 ManiSkill3 目标 50–200 Hz 物理步进闭环内。  
> L0 同时负责自主维持和保护。优先级从高到低为锁定与硬限制、接触与握持约束、普通轨迹。每个控制周期只有一个最终控制向量写入者。

**控制标定** 先记录 Panda 夹爪指令、实际开度、左右接触力及方向、物体相对运动与时间戳。改变物体质量、摩擦和步频，测量空夹、偏心、稳定接触、滑移和释放。区分单指法向力、合力和非预期碰撞，禁止将归一化位置指令解释成牛顿值。只有在测量和调节能力验证后才启用力反馈补偿，否则使用位置保持并标记降级。

**频率边界** 基线在控制步合成手臂与夹爪命令。需要更短响应时，在仿真子步钩子检测并验证能否在下一子步替换驱动目标。分别记录读取、检测、写入、运动实际停止的时刻。GPU 状态同步和渲染负载单独测量。仅观察到碰撞不代表已停止。

### 6.1 自主维持反射（Autonomic Sustaining Reflexes — 目标 50–200 Hz 主动闭环）

这部分反射直接接管“需要高频力学反馈才能做好”的底层持续性控制，向小脑屏蔽底层细节，只暴露干净的状态结果。

#### 6.1.1 握持与防滑反射（Grasp-Hold & Anti-Slip Reflex）

小脑下发一次 `grip hold [profile]` 后，L0 反射引擎接管整个握持生命周期，直到小脑下发 `grip release`：

```mermaid
stateDiagram-v2
    [*] --> OPEN
    OPEN --> CLOSING: "grip hold [profile]"
    CLOSING --> COMPLIANT_SEAT: "Single-finger contact detected (L!=R)"
    COMPLIANT_SEAT --> EMPTY: "Timeout or failed seating"
    COMPLIANT_SEAT --> HOLDING: "Both fingers seated & force >= F_min"
    CLOSING --> HOLDING: "Both fingers seated & force >= F_min"
    CLOSING --> EMPTY: "width < 0.3cm & force < F_min"
    EMPTY --> OPEN: "grip release"

    HOLDING --> SLIP_COMPENSATING: "Force drop or micro-slip detected"
    SLIP_COMPENSATING --> HOLDING: "Extra squeeze restored force (<= F_max)"
    SLIP_COMPENSATING --> LOST: "Persistent loss for calibrated duration"
    HOLDING --> LOST: "Loss of contact confirmed"

    HOLDING --> RELEASING: "grip release"
    SLIP_COMPENSATING --> RELEASING: "grip release"
    RELEASING --> OPEN: "width >= open_target"
    LOST --> OPEN: "local reset approved + grip release"
```

下表为未标定的实验候选值。PC 按任务和控制器限制允许档位，模型不能突破本地上限。三档握持策略（由大脑通过 `Goal.constraints.holdProfile` 或小脑在 `grip hold` 中指定）：

| 档位 (`holdProfile`) | 目标维持力区间 `[F_min, F_target, F_max]` | 单指先碰顺应居中 | 防滑补偿策略（50Hz 后台） | 适用物体 |
| :--- | :--- | :--- | :--- | :--- |
| `fragile` | `[0.8N, 1.5N, 3.0N]` | 开启（微调 `≤1.0cm`） | 缓慢小步增力，测量峰值与过冲 | 纸杯、薄壁/易碎件 |
| `normal`（默认） | `[1.5N, 3.5N, 8.0N]` | 开启（微调 `≤1.5cm`） | 检测受力骤降 `>25%` 或宽度收缩速率异常 → 立即阶梯增力并上报 `SLIP_COMPENSATING` | 常规木块、日常物体 |
| `firm` | `[3.0N, 6.0N, 14.0N]` | 开启（微调 `≤1.5cm`） | 快速加紧至高夹持力，验证搬运时的握持稳定性 | 重物、工具、插销 |

**关键机制细节**：
1. **单指偏心自顺应（`COMPLIANT_SEAT`）**：闭合过程中若一侧指尖先触碰物体（如 `fL > 0.6N, fR ≈ 0`），L0 自动沿夹爪开合轴向受力反方向微移末端（步进 `1~2mm`，总上限 `1.5cm`），让双指自然对称贴合后再建压，避免单指把物体推飞。
2. **持续保握独立于手臂运动**。进入 HOLDING 后，运动控制器在每个实际控制更新点合成夹爪维持量与手臂目标。取消轨迹不自动改变夹爪目标。
3. **静默防滑与升级**：轻微滑移在 `150ms` 内通过增力恢复 `HOLDING`，仅向小脑同步短暂的 `SLIP_COMPENSATING -> HOLDING` 状态，**不打扰大脑**；只有加力到 `F_max` 仍脱手或 `width < 0.3cm` 持续 `150ms`，才进入 `LOST` 并触发 `CRITICAL (GRIP_LOST)` 锁定与唤醒大脑。

#### 6.1.2 触碰顺应反射（Compliant Touch-Stop Reflex）
- 当执行 `descend` 或处于 `PLACE` 阶段时，L0 按标定频率 监测末端接触力。
- 达到经标定的轻触阈值时撤销下压目标并检查剩余运动。仅在法向可靠、路径已验证且未触发保护时允许有限卸力。碰撞锁定优先。
- 向小脑回执 `COMPLETED (note=CONTACT_STOP)` 并更新 `CONTACT: state=SOFT_TOUCH`。

#### 6.1.3 姿态稳定与阻尼反射（Postural Hold & Damping Reflex）
- 当大脑在 `Goal.constraints` 中设置 `keepLevel: true`（或指定工具姿态锁）时，L0 在每个运动插值步自动修正 Roll/Pitch 漂移，并对末端加速度做梯形/S 曲线平滑限幅，抑制搬运惯性引起的物体晃动或打滑。

---

### 6.2 保护性反射（Protective Safety Reflexes — 毫秒级硬底座）

| 反射规则 | 触发条件 | PC 本地即时动作 | 上报级别与去向 |
| :--- | :--- | :--- | :--- |
| **Action Guard** | 版本、观测、依赖或锁定检查失败 | 禁止启动，返回原因及实际状态 | STALE / CANCELLED / FAILED |
| **Workspace Geofence** | 目标越出安全盒（特别是 `z < z_table + 0.5cm`） | 越界 `≤ 3cm` 自动安全裁剪执行；严重越界直接拒绝 | `MINOR (WORKSPACE_CLAMPED)` → 小脑 |
| **Step & Speed Limiter** | 单步位移超 `maxStepCm`（硬上限 10cm） | 等比截断并平滑速度曲线插值 | `MINOR (STEP_CLAMPED)` → 小脑 |
| **IK / Joint Guard** | IK 无解或逼近关节限位 `< 3°` | 拒绝该指令并原地保持 | `MINOR (IK_UNREACHABLE)` → 小脑 |
| **Collision E-Stop** | 非预期接触超过本地限制或剧烈冲击 | 撤销运动目标并锁定，记录残余位移。禁止默认固定距离退缩 | CRITICAL / COLLISION_ESTOP |
| **Grip Lost Escalation** | 握持反射处于 `HOLDING/SLIP_COMPENSATING` 但防滑失效持续 150ms | 原地悬停 + 中止后续搬运 + 置 `REFLEX_LOCKED` | `CRITICAL (GRIP_LOST)` → 冻结小脑 + 立即唤醒大脑 |
| **Motion Stall Reflex** | 指令期望位移 `> 2cm` 但连续 500ms 实际位移 `< 2mm` | 撤销推进目标，受控保持 | 首次 `MINOR` → 小脑；连续 2 次升级 `CRITICAL` → 大脑 |
| **LAN Watchdog** | 超过 `1500ms` 未收到 Mac 心跳且控制会话有效 | 平滑减速悬停（**若正处于 `HOLDING` 则继续保握不丢件**） | `CRITICAL (WATCHDOG_STOP)` → 重连后上报大脑 |

---

### 6.3 完整执行时序

```mermaid
sequenceDiagram
    participant C as Mac Scheduler
    participant P as PC Executor
    participant L as L0 Controller
    participant S as ManiSkill
    C->>P: sync_goal E1 / 3 / G3
    P-->>C: goal_ack
    C->>P: grip hold normal
    P->>L: Activate grasp
    loop Local control updates
        L->>S: Apply combined control
        S-->>L: Contact and width
    end
    L-->>P: HOLDING
    P-->>C: COMPLETED + fresh observation
    C->>P: move_delta 0 0 3
    P->>P: Check version, freshness, holding and limits
    alt Gate rejected
        P-->>C: STALE or FAILED
    else Admitted
        P->>L: Lift while maintaining grip
        alt Collision or grip lost
            L->>L: Stop and lock
            L-->>P: CRITICAL + lockId
            P-->>C: FAILED + event, cancel dependent work
        else Lift completed
            L-->>P: Reached target
            P-->>C: COMPLETED + observation
        end
    end
```

---

## 7. OpenRouter 复用设计与跨端协议

### 7.1 保持现有 OpenRouter 架构（零破坏扩展 `src/llm.ts` & `src/config.ts`）

严格复用现有 [llm.ts](../src/llm.ts) 的原生 `fetch` 实现（SSE 流式解析、3 次指数退避重试、`AbortSignal`、`provider.only/allow_fallbacks`、`reasoning.effort`、`stream_options.include_usage`、`cache_control: { type: 'ephemeral' }` 双断点缓存）：

```ts
// src/llm.ts 仅做最小扩展：OpenRouter 支持传入可选 LlmProfile，无参时完全等价现有行为
export type LlmProfile = {
  base?: string
  key?: string
  model?: string
  providerOnly?: string[]
  providerAllowFallbacks?: boolean
  reasoningEffort?: string
  maxTokens?: number
  cache?: string
}

// 运行时实例化两个轻量客户端，共享同一套 OpenRouter 协议与计费统计：
const brainLlm = new OpenRouter(config.brain)          // e.g. effort='xhigh', maxTokens=4096
const cerebellumLlm = new OpenRouter(config.cerebellum) // e.g. effort='low',   maxTokens=256
```

对应 `.env` 配置完全向后兼容（`BRAIN_*` / `CEREBELLUM_*` 未设置时自动继承现有 `LLM_*`）：

```env
# 公共 OpenRouter 配置（完全沿用现有字段）
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_API_KEY=sk-or-v1-...
LLM_MODEL=google/gemini-2.5-pro
LLM_PROVIDER_ONLY=
CACHE_CONTROL=auto

# 大脑 Profile（覆盖模型 / 推理档位 / token 上限）
BRAIN_MODEL=
BRAIN_REASONING_EFFORT=xhigh
BRAIN_MAX_TOKENS=4096

# 小脑 Profile（覆盖模型 / 推理档位 / token 上限）
CEREBELLUM_MODEL=
CEREBELLUM_REASONING_EFFORT=low
CEREBELLUM_MAX_TOKENS=256

# Windows PC ManiSkill3 服务（局域网直连或 SSH 隧道 http://127.0.0.1:8000）
MANISKILL_URL=http://192.168.31.62:8000
MANISKILL_TASK=PickCube-v1

# 感知与反射默认参数
FAST_FPS=3
WAKE_COALESCE_MS=400
MAX_STEP_CM=8
REFLEX_FORCE_STOP_N=15
REFLEX_TOUCH_STOP_N=2.5
REFLEX_DEFAULT_HOLD_PROFILE=normal
```

### 7.2 跨端通信契约（`ws://<PC>:8000/ws/control` + HTTP）

以下为同一 episode 的传输示例，时间字段使用 PC 单调毫秒。目标切换由 PC 串行处理，Mac 每次只允许一个待确认切换。同一 epoch 通过递增的 goalSeq 拒绝迟到的旧目标。重试沿用原请求 ID。

```jsonl
{"type":"sync_goal","requestId":"s5","episodeId":"E1","epoch":3,"goalSeq":5,"goalId":"G3","constraints":{"maxStepCm":3,"holdProfile":"normal"}}
{"type":"goal_ack","requestId":"s5","episodeId":"E1","epoch":3,"goalSeq":5,"goalId":"G3","locked":false}
{"type":"telemetry","episodeId":"E1","epoch":3,"goalId":"G3","observationId":24,"captureMonoMs":8200,"physicsStep":210,"sensor":{"holdState":"OPEN"}}
{"type":"opcode","episodeId":"E1","epoch":3,"goalId":"G3","batchId":"b1","id":12,"observationId":24,"validForMs":900,"dependsOn":[],"op":"grip","args":["hold","normal"]}
{"type":"receipt","episodeId":"E1","epoch":3,"goalId":"G3","id":12,"status":"COMPLETED","note":"HOLDING","elapsedMs":190}
{"type":"telemetry","episodeId":"E1","epoch":3,"goalId":"G3","observationId":25,"captureMonoMs":8700,"physicsStep":260,"sensor":{"holdState":"HOLDING"}}
{"type":"opcode","episodeId":"E1","epoch":3,"goalId":"G3","batchId":"b2","id":13,"observationId":25,"validForMs":900,"dependsOn":[12],"requires":{"holdState":"HOLDING"},"op":"move_delta","args":[0,0,3]}
{"type":"reflex_event","episodeId":"E1","epoch":3,"goalId":"G3","lockId":"l7","code":"GRIP_LOST","severity":"CRITICAL","locked":true}
{"type":"receipt","episodeId":"E1","epoch":3,"goalId":"G3","id":13,"status":"FAILED","note":"GRIP_LOST"}
{"type":"request_recovery","episodeId":"E1","requestId":"r8","lockId":"l7"}
{"type":"recovery_ack","episodeId":"E1","requestId":"r8","lockId":"l7","approved":false,"locked":true,"reason":"state_unverified"}
```

- 每个 episode 内 goalId 唯一。动作终态为 `COMPLETED / FAILED / CANCELLED / STALE`。回执与事件用动作 ID 或 lockId 关联，更新状态时忽略旧版本，但保留历史 Trace。
- `telemetry` 可附 mosaic_jpeg_b64、raw_summary 和标定版本，按 §2.4 过滤。线上 sensor 字段采用 camelCase，适配器转换为 §2 的内部表示。PC 每 500ms 接收独立心跳，超时不依赖模型调度。定向 `preempt` 必须指定 episode、epoch、goalId 和批次，不得取消新目标。
- `sync_goal` 不包含解锁或松爪操作。恢复获准后仍需新的 `goal_ack`。本地约束优先，模型请求只能收紧参数。

- **HTTP 控制面**：
  - `POST /reset`（切换/重置 ManiSkill3 任务，返回 §1.3 的时钟参数、任务描述、工作空间围栏、手眼标定参数与初始高分帧）
  - `GET /snapshot/highres`（拉取 `base_rgb` + `wrist_rgb` + 可选 `side_rgb` + 完整 `SensorPacket` + `raw_summary`）
  - `POST /evaluate`（调用 ManiSkill3 原生 `env.evaluate()` 评分）
  - `GET /health`（服务健康检查与仿真状态、锁定、活动版本和未决动作）

> **Windows PC 连通方式**：直接复用 [WINDOWS_OSWORLD2_SETUP.md](./WINDOWS_OSWORLD2_SETUP.md) 的成熟经验，支持 **SSH 隧道**（`ssh -N -L 8000:127.0.0.1:8000 winpc`，Mac 侧填 `http://127.0.0.1:8000`）或 **局域网直连**（`http://192.168.31.62:8000`）。

---

## 8. 仓库模块规划与分阶段实施路线

### 8.1 目录结构（保持极简扁平，不破坏现有 OSWorld 模式）

```text
robotuse/
├── docs/
│   ├── WINDOWS_OSWORLD2_SETUP.md
│   └── RUA_DESIGN.md               # 本设计书
├── src/                            # Mac · Rua Runtime (Node.js 22 / TS)
│   ├── config.ts                   # [扩展] 增加 brain/cerebellum LlmProfile 与 MANISKILL_* 配置
│   ├── llm.ts                      # [小改] OpenRouter 支持可选 LlmProfile 覆盖，保留全部缓存/SSE/重试逻辑
│   ├── action-queue.ts             # [扩展] 支持 goalEpoch 隔离、PC receipt 绑定与 preempt
│   ├── trace.ts                    # [扩展] 支持 Brain / Cerebellum / Reflex 三轨事件与分脑费用统计
│   ├── dashboard.ts & .html        # [扩展] 三轨时间轴 + 双相机回放 + 实时传感/反射状态面板
│   ├── robot-env.ts                # [新增] ManiSkill3 WS+HTTP 客户端 + MockRobotEnv（离线单测）
│   ├── perception.ts               # [新增] 双通道图像路由、准星 HUD、SensorPacket 编码、10s RingBuffer（含 raw_summary）
│   ├── robot-opcode.ts             # [新增] 流式分离视觉观察、动作与控制标记，整行校验
│   ├── goal-queue.ts               # [新增] GoalQueue 与 goal_epoch 状态机
│   ├── decision-scheduler.ts       # [新增] 最新帧、单飞、动作依赖和等待条件
│   ├── cerebellum.ts               # [新增] 小脑持续空间伺服循环 + Goal 内 Append-Only Micro-Epoch + 免思考速查 Prompt
│   ├── brain.ts                    # [新增] 大脑深度规划 + Append-Only 对话 + 模型自写 facts 账本（复用 mergeFacts & 懒压缩）
│   ├── wake-manager.ts             # [新增] P0/P1/P2 分级合并、确定性异常检测、单飞抢占
│   ├── rua-agent.ts                # [新增] 三层架构总装配入口
│   └── cli.ts                      # [扩展] 新增 rua [--mock] [--ui] [--task PickCube-v1] 命令
├── pc_server/                      # Windows PC · 跑在已安装的 ManiSkill3 Python 环境中
│   ├── simulation_clock.py         # 仿真倍率、双时钟、回合预算
│   ├── action_executor.py          # 版本握手、幂等、时效与前置检查
│   ├── server.py                   # FastAPI + WebSocket 网关 + 看门狗
│   ├── maniskill_env.py            # ManiSkill3 封装、多视角渲染、原始物理传感采集与 L0->L1 抽象打包、evaluate
│   ├── motion_controller.py        # 末端增量/绝对位姿 -> pd_ee_delta_pose/IK 平滑插值 + keepLevel 姿态锁
│   ├── reflex_engine.py            # 自主维持反射（Grasp-Hold/Anti-Slip/Touch-Stop/Keep-Level）+ 保护性反射（E-Stop/Geofence/Stall）
│   └── requirements.txt            # fastapi, uvicorn[standard], pillow（复用已有 mani_skill / numpy）
└── tests/
    ├── robot-opcode.test.ts
    ├── goal-queue.test.ts
    ├── wake-manager.test.ts
    └── rua-smoke.test.ts           # 基于 MockRobotEnv 的全链路三层闭环冒烟测试
```

### 8.2 分阶段实施与验收

```mermaid
flowchart LR
    P0["0 标定"] --> P1["1 脚本闭环"] --> P2["2 固定目标与小脑"] --> P3["3 规划与恢复"] --> P4["4 进阶反射"] --> P5["5 对照评测"]
```

每阶段先写对应的单元测试和故障用例，再实现。前端不写单元测试。完整系统评测安排在最后。

| 阶段 | 范围 | 通过条件 |
|---|---|---|
| 0 标定 | PC 端时钟、传感、相机、夹爪与 Trace | 同一种子验证三种时钟下的步数和截断。腕部旋转 90°、改变高度后验证像素投影误差。记录接触力响应与实际采样周期 |
| 1 脚本闭环 | PickCube、基础位置保持、保护、版本与执行器 | 无模型完成一次抓取与试提。抓空禁止抬升，重复包只执行一次，旧版本、未来版本、旧观测和重置前的包都不得启动 |
| 2 固定目标 | MockRobotEnv、固定 GoalQueue、单飞小脑 | 自由观察句不计为语法错误。覆盖拆包、无尾换行、流中断、否定句、引用示例、缺失观察及非法参数。等待握持不额外调用模型，过期结果不能推进目标 |
| 3 规划与恢复 | 大脑、记忆、WakeManager、故障注入 | 目标被移走、脱手、断线与锁定重入可复现。旧大脑响应不写 facts，重复告警合并，旧复位许可无法解除新锁 |
| 4 进阶反射 | 标定后启用防滑、偏心顺应、姿态保持，扩展至 StackCube | 在固定扰动下分别记录补偿成功、误补偿、掉件和响应延迟。测量失效时切回已验证的基线 |
| 5 对照评测 | 三轨 Dashboard、回放、消融和费用 | 相同任务清单与种子配对，保留失败回合和配置，单独报告标准与自定义协议 |

### 8.3 实验与 Trace 口径

所有组共享执行前检查、硬限制、看门狗与基本保护。固定时钟、模型配置、观测权限、相机、控制器和预算，每次只改一个因素。先比较单脑与大小脑，再对照基础保持与主动防滑、固定视觉调用与按需调度。小脑默认先简述视觉观察，以直接输出 Opcode 为对照，保持解析器一致。按种子配对比较观察缺失率、首次抓取成功率、错误方向移动次数、首条有效动作延迟和单次成功成本，报告样本数与离散程度。

| 维度 | 记录与计算 |
|---|---|
| 任务 | 成功数 / 总回合，单列超时、拒答、截断、误报完成与掉件。累计墙钟耗时和总费用分别除以成功数，包含失败尝试，零成功单列 |
| 时钟 | wallTimeMs、simulationTimeMs、physicsSteps、controlSteps，实测倍率为仿真时间除以墙钟时间 |
| 推理 | 分层记录请求到首 Token、首条完整有效动作、实际启动的耗时。空转率为仅等待或未产出有效动作的执行请求占比，正常验收和告警另计 |
| 观测 | PC 采样到动作启动的年龄 P50/P95、仿真步差、因观测超龄拒绝的动作数 / 去重后提交动作数，版本错误另计 |
| 反射 | 介入回合占比、无需模型恢复的事件占可恢复事件比例、检测至控制生效延迟、停止残余位移、升级次数 |
| 成本 | 分层记录图片数、输入和推理 Token、费用、usage 覆盖率与缓存读占比。视觉 Token 无单独计量时标为未知 |
