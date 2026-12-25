# RUA 只读运动学预演（`PREVIEW_MOTION`）技术方案

**状态：已落地并通过离线与真 ManiSkill3 (`S12`) 验收。** 本文补充 [RUA 运动可靠性](RUA_MOTION_RELIABILITY.md)、[EXPLORE 主动观察](RUA_EXPLORE.md) 与 [区域测距](RUA_DEPTH.md)。示例数值仅用于说明协议语义。

---

## 1. 背景与定位：把“内部预演”拆成两个正交能力

在 `LiftPegUpright-v1` 与 `PegInsertionSide-v1` 的连续实测中，我们反复遇到同一类规划失误：
- 大脑能正确规划**目标姿态**（例如“把平躺插销翻转 90° 竖起”或“抓起插销后转向箱孔”），但没有提前评估**机械臂自身关节是否能沿着该路径到达目标姿态**；
- 一旦抓取前选错了转腕方向（如 `rotate +90°` 而非 `-90°` 耗尽 J7 余量），或抓取后选错了翻转方向（如 `pitch +90°` 在 `+40°` 顶死 J6 上限，而反向 `-pitch` 或 `roll` 可能余量充裕），机械臂只能在真实执行撞上 `JOINT_LIMIT` 后被迫放弃重抓。

因此，内部预演应当明确拆分为两个正交、严格零作弊的能力：

| 能力 | 解决的核心问题 | 执行方式 | 允许调用时机 |
| :--- | :--- | :--- | :--- |
| **`EXPLORE`**（已落地） | “我看不清环境几何” | 真实非接触移动 + 原生 512×512 RGB-D + 7-DoF 原路逆向返回 | 仅空爪静止态 |
| **`PREVIEW_MOTION`**（本文方案） | “我知道要做什么，但不确定自己身体/关节能不能做到” | **纯只读多步串联 IK 运动学递推**（0 物理步、0 环境修改、0 物体真值） | **任意时刻**（常规规划空爪/持物均可，**且可在 `EXPLORE` 内部预演被禁止真实执行的动作**） |
| **L0 实时保护**（已落地） | “当前这一控制步是否安全” | 单步控制预检 + 真实执行后余量复核 + 碰撞急停 | 每次真实控制步 |

---

## 2. 边界声明：什么能预演，什么不能预演

### 2.1 能预演的能力（纯运动学与安全围栏）
1. **多步串联路径可达性**：在当前真实关节构型 `q0` 与末端位姿基础上，依次推演一条包含多个动作段的候选轨迹，把上一步预测的 7-DoF 关节角 `q_k` 作为下一步 IK 的初值。
2. **支持的预演原语（白名单）**：
   - `move_delta <dx> <dy> <dz>`：基座系相对平移（cm）
   - `move_to <x> <y> <z>`：基座系绝对目标点（cm）
   - `move_ee <dx> <dy> <dz>`：工具系相对平移（按当前虚拟 `rpy` 旋转矩阵变换）
   - `descend <dz>`：基座系竖直下降（用于预演抓取/放置高度的关节可达性，**不含接触力模拟**）
   - `rotate <dyaw>`：手腕偏航相对旋转（deg，如对比 `+90°` vs `-90°`）
   - `orient <roll> <pitch> <yaw>`：目标工具三轴姿态（deg，如对比 `pitch +90°` vs `pitch -90°` vs `roll ±90°`）
3. **支持在 `EXPLORE` 模式内预演被禁物理动作**：
   - `EXPLORE` 出于安全考虑禁止真实执行 `descend`、`grip`、`home` 或大幅度接触动作；
   - 通过在 `EXPLORE` 中允许只读调用 `preview_motion`，大脑可以在**未触碰物体前**就同时预演完整链路（例如“先 `rotate +90°` → `descend` 到抓取高度 → `move_delta 0 0 12` 抬起 → `orient` 竖立”与 `rotate -90°` 方案的关节余量对比），实现真正的**抓取前可操作性规划**。
4. **能准确给出的运动学诊断**：
   - 每条候选路径是否全程运动学可达（`reachable: true | false`）；
   - 整条路径的最小关节余量（`minJointMarginDeg`）与最紧关节（`limitingJoint: { joint, side, marginDeg }`）；
   - 若中途受阻，精确报告截停在哪一段（`failedStepIndex`）、截停原因（`JOINT_LIMIT` / `IK_UNREACHABLE` / `WORKSPACE_REJECTED`）、以及截停前**实际最远可达位姿**（`reachedPosCm` / `reachedRpyDeg`）和已达进度比例（`reachedFraction`）；
   - 工作空间裁切标记（`workspaceClamped: true | false`）。

### 2.2 不能预演的能力（明确禁止伪造）
1. **环境碰撞与物体干涉（`collisionChecked: false`）**：
   - 预演不读取仿真器物体网格、位姿真值或障碍物列表，不判断机械臂、夹爪或所持物体是否会撞到桌面、箱体或其他物体。
   - 返回结果中**强制显式附带 `"collisionChecked": false`**，提醒大脑仍需结合 RGB-D 深度、高度图与空间记忆判断物理净空。
2. **接触力、夹持力学与物体动力学**：
   - 禁止在预演序列中放入 `grip`（不模拟抓取成败、防滑、物体滑落、重心倾倒或桌面反弹）。
   - 预演不模拟 `descend` 的 `CONTACT_STOP` 或 `COLLISION_ESTOP`。
3. **PD 控制器动态滞后与外力扰动**：
   - 预演给出的是准静态串联 IK 可达性；真实执行仍受 L0 实时单步关节预检、碰撞急停与失速保护约束。
4. **`vision` 模式严格禁用**：
   - 与 `VIEW_BASE_DEPTH`、`measure_pixel` 一致，`observation_mode == "vision"` 时拒绝预演请求，防止在纯视觉评测模式中泄露内部运动学求解结果。

---

## 3. 核心算法与底层实现（无副作用多步串联 IK）

### 3.1 零副作用不变量（必须通过自动化测试断言）
调用 `preview_motion` 前后，PC 端必须满足以下硬不变量：
- `backend.clock.physics_steps` 与 `backend.clock.control_steps` **完全不变**；
- `articulation.get_qpos()`、`ee_pos_cm`、`ee_rpy_deg`、`grip_width_cm`、`contact_force_n` **逐字节不变**；
- 不调用 `env.step()`、`set_qpos()`、`set_drive_target()`，不修改 `reflex` 锁状态或事件队列，不修改 `explore.session.trajectory`。

### 3.2 与单步 `predict_joint_margins` 的关键差异（避免增益放大坑）
现有 [maniskill_env.py](../pc_server/maniskill_env.py#L1656-L1676) 的单步 `predict_joint_margins()` 是为 L0 实时预检设计的，它调用 `_make_action()` 乘以了 `PD_POS_GAIN=2.8` / `PD_ROT_GAIN=2.6` 来镜像单个 20Hz 控制步的实际 PD 指令。

**多步运动学预演绝不能直接复用带比例增益的 `_make_action()`**，否则每一步虚拟目标位姿都会被放大 2.6–2.8 倍而严重失真。正确的串联递推算法如下：

```mermaid
flowchart TD
    A["读取当前真实状态 snapshot: (q_0, pos_0, rpy_0, pose_0)"] --> B["遍历候选路径 Candidate 1..K"]
    B --> C["初始化虚拟状态: q_v = q_0.clone(), pos_v = pos_0, rpy_v = rpy_0"]
    C --> D["遍历路径动作段 Step 1..M"]
    D --> E["计算段目标 (target_pos, target_rpy)，过工作空间围栏校验"]
    E --> F["按固定离散步长切分子步 (<= 2 cm, <= 5 deg)"]
    F --> G["构造子步几何目标 Pose (无 PD 增益放大)"]
    G --> H["arm.kinematics.compute_ik(pose=sub_pose, q0=q_v)"]
    H --> I{"IK 有解且 FK 校验收敛?"}
    I -- 否 --> J["记录 IK_UNREACHABLE 与当前 reachedPos/reachedRpy，结束该候选"]
    I -- 是 --> K["joint_guard.check_margins(prev_margins, next_margins)"]
    K --> L{"满足逐关节余量约束?"}
    L -- 否 --> M["记录 JOINT_LIMIT、limitingJoint 与 reachedPos/reachedRpy，结束该候选"]
    L -- 是 --> N["推进虚拟状态: q_v[:, :7] = q_next, pos_v, rpy_v, min_margin"]
    N --> O{"还有子步/动作段?"}
    O -- 是 --> F
    O -- 否 --> P["记录 reachable=true, finalPos/Rpy, minJointMarginDeg"]
```

### 3.3 关键数学与工程细节
1. **子步离散化（防止跳过中途奇异点与限位）**：
   - 每个动作段按 `PREVIEW_POS_STEP_CM = 2.0 cm` 与 `PREVIEW_ROT_STEP_DEG = 5.0°` 切分，取 `n_sub = max(1, ceil(dist / 2.0), ceil(max_rot / 5.0))`；
   - 旋转插值统一沿最短角差（`((target - cur + 180) % 360) - 180`），与 [motion_controller.py](../pc_server/motion_controller.py#L513) 完全一致；
   - 总子步数受 `PREVIEW_MAX_SUBSTEPS_PER_CANDIDATE = 80` 上限约束，确保单次批量预演（4 条候选）总耗时控制在 **`< 30 ms`**。
2. **精确几何目标位姿构造（相对 `base` 坐标系）**：
   - 从当前真实的 `arm.ee_pose_at_base`（记位置 `p_0` 与旋转矩阵 `R_0`）与 `self.ee_pos_cm` / `self.ee_rpy_deg` 出发，计算子步相对位移 `dp_m = (sub_pos - cur_pos) / 100.0` 和基座系旋转增量 `dR = R_target @ R_cur^T`，构造无增益畸变的精确子步目标 `Pose`：
     - 位置：`p_next = p_v + dp_m`
     - 姿态：`q_next_pose = quat_mul(dR_quat, q_v_pose)`（或直接由基座系目标 RPY 结合初始对齐偏置计算，确保 `sub_pos == pos_0, sub_rpy == rpy_0` 时 `sub_pose == ee_pose_at_base` 零误差）。
3. **IK 解有效性校验**：
   - `arm.kinematics.compute_ik(pose=sub_pose, q0=q_v, is_delta_pose=False, current_pose=pose_v, solver_config=...)` 返回 `None` 时直接判 `IK_UNREACHABLE`；
   - **逐关节余量判定复用单一真源**：直接调用 [joint_guard.py](../pc_server/joint_guard.py#L14) 的 `margins_deg(q_next, self.arm_limits)` 与 `check_margins(prev_margins, next_margins, ...)`，与真实执行共享完全相同的 `MIN_JOINT_MARGIN_DEG = 3.0°` 警戒区逻辑（允许低余量下改善趋势，拦截进入或恶化警戒区及 `<= 0°` 越界）；
   - **关键点**：若某段在 `k / n_sub` 子步受阻，返回上一步最后通过检查的 `(pos_v, rpy_v)` 作为 `reachedPosCm` / `reachedRpyDeg`（例如 `pitch +90°` 在 `+40°` 受阻，大脑能精确看到 `reachedRpyDeg[1] ≈ +40°` 与 `limitingJoint: { joint: 6, side: "upper" }`）。
4. **`keepLevel` 兼容**：
   - 若候选显式指定 `keepLevel: true`（或继承当前激活 Goal 的 `keepLevel`），预演期间与 `MotionController` 一致，将 `orient` 的 roll/pitch 钳位到水平参考值并拒绝破坏水平的姿态变更，保证预演与真实执行语义一致。
5. **Mock 后端支持**：
   - `MockSimBackend` 新增 `preview_motion_step(q_virtual, pos_cm, rpy_deg, next_pos_cm, next_rpy_deg)` 默认解析实现（支持在单元测试中注入自定义关节限位曲线，如模拟 `pitch > 40°` 触发 `J6 upper`、`pitch < 0°` 全程安全），使 Mac/PC 协议与调度测试可完全离线运行。

---

## 4. 协议与双入口接入设计

### 4.1 入口一：常规大脑规划（`queue_op: "PREVIEW_MOTION"`）
适用于**空爪规划抓前路线**或**持物态比较翻转/搬运方案**（例如 `LiftPegUpright-v1` 持物后比较 `pitch +90°` vs `pitch -90°` vs `roll ±90°`）。

**大脑输出 JSON 示例**：
```json
{
  "diagnosis": "The peg is held horizontally along base X at Z=15 cm. Compare kinematic reachability for +90 deg vs -90 deg pitch and +90 deg roll before choosing a flip direction.",
  "queue_op": "PREVIEW_MOTION",
  "request_recovery": false,
  "preview_candidates": [
    {
      "id": "pitch_pos90",
      "steps": [
        { "op": "orient", "args": [180, 85, 90] }
      ]
    },
    {
      "id": "pitch_neg90",
      "steps": [
        { "op": "orient", "args": [180, -85, 90] }
      ]
    },
    {
      "id": "lift_then_pitch_neg90",
      "steps": [
        { "op": "move_delta", "args": [0, 0, 5] },
        { "op": "orient", "args": [180, -85, 90] }
      ]
    }
  ],
  "goals": []
}
```

**PC 端 HTTP 端点**：`POST /preview/motion`
- 请求体：`{ episodeId, candidates, keepLevel? }`
- 响应体（结构化对比，同步写入 `trace.jsonl` 的 `motion_preview` 事件，并以 `PREVIEW_MOTION_READY` 立即唤醒大脑继续出正式计划）：

```json
{
  "type": "preview_motion_result",
  "ok": true,
  "episodeId": "episode-xxx",
  "observationId": 412,
  "physicsStep": 240,
  "startPosCm": [8.6, 2.4, 15.2],
  "startRpyDeg": [180.0, 0.0, 90.0],
  "startMinJointMarginDeg": 24.5,
  "collisionChecked": false,
  "results": [
    {
      "id": "pitch_pos90",
      "reachable": false,
      "completedSteps": 0,
      "totalSteps": 1,
      "failedStepIndex": 0,
      "blockedReason": "JOINT_LIMIT",
      "reachedPosCm": [8.6, 2.4, 15.2],
      "reachedRpyDeg": [180.0, 40.0, 90.0],
      "reachedFraction": 0.47,
      "minJointMarginDeg": 3.1,
      "limitingJoint": { "joint": 6, "side": "upper", "marginDeg": 3.1, "predictedMarginDeg": -0.4 },
      "workspaceClamped": false
    },
    {
      "id": "pitch_neg90",
      "reachable": true,
      "completedSteps": 1,
      "totalSteps": 1,
      "failedStepIndex": null,
      "blockedReason": null,
      "reachedPosCm": [8.6, 2.4, 15.2],
      "reachedRpyDeg": [180.0, -85.0, 90.0],
      "reachedFraction": 1.0,
      "minJointMarginDeg": 12.6,
      "limitingJoint": { "joint": 4, "side": "lower", "marginDeg": 12.6 },
      "workspaceClamped": false
    }
  ]
}
```

- **防刷限流**：类似 `VIEW_BASE_DEPTH`，跟踪 `consecutiveMotionPreviews`（上限 `2` 次，任何非预演计划或物理步推进后清零），避免大脑在原地无限预演。
- **KV Cache 友好**：大脑发出 `PREVIEW_MOTION` 后直接 `commitTurn`（严格 append-only），随后追加一条携带紧凑 `previewResults` 的 `PREVIEW_MOTION_READY` 消息，不破坏历史前缀缓存。

### 4.2 入口二：`EXPLORE` 模式内只读预演动作（`op: "preview_motion"`）
允许大脑在 512×512 `EXPLORE` 会话中，直接测试被 `EXPLORE` 物理禁止的动作序列（如 `descend` 到目标抓取高度 + 抬升 + `orient` 翻转，或对比 `rotate +90°` 与 `rotate -90°` 抓后的运动学余量）：

```json
{
  "thought": "Before ending EXPLORE, check whether grasping after +90 vs -90 yaw leaves enough joint margin to lift and pitch upright.",
  "actions": [
    {
      "op": "preview_motion",
      "args": [
        {
          "id": "yaw_pos90_then_flip",
          "steps": [
            { "op": "rotate", "args": [90] },
            { "op": "descend", "args": [-8] },
            { "op": "move_delta", "args": [0, 0, 12] },
            { "op": "orient", "args": [180, -85, 90] }
          ]
        },
        {
          "id": "yaw_neg90_then_flip",
          "steps": [
            { "op": "rotate", "args": [-90] },
            { "op": "descend", "args": [-8] },
            { "op": "move_delta", "args": [0, 0, 12] },
            { "op": "orient", "args": [180, -85, -90] }
          ]
        }
      ]
    }
  ]
}
```

- 在 `pc_server/config/explore.py` 中将 `"preview_motion"` 加入 `EXPLORE_READONLY_OPS`：
  - 不消耗 `EXPLORE_MAX_ACTIONS` 物理运动预算；
  - 不推进物理步、不写入返程轨迹 `session.trajectory`；
  - 预演结论可直接沉淀进 `explore_summary.inferences` 与 `facts_patch`，指导随后的正式规划。

---

## 5. 职责分工与通用规划原则（同步写入 `src/prompts.ts`）

### 5.1 大小脑与 PC 职责矩阵
| 能力 | 负责方 |
| :--- | :--- |
| 选择抓取位置、抓取朝向（`+90°` vs `-90°`）、翻转方向与中间策略姿态 | **大脑（L2）** |
| 构造候选动作序列并解读预演对比结果（兼顾 `collisionChecked: false` 的视觉/深度净空） | **大脑（L2）** |
| 纯只读多步串联 IK 求解、工作空间与逐关节余量计算 | **PC 端（运动学引擎）** |
| 按大脑指定的策略方向执行局部对齐、旋转微调与视觉/触觉闭环 | **小脑（L1）** |
| 实时单步关节限位拦截、碰撞急停、接触停机、防滑持握 | **本能反射（L0）** |

### 5.2 补入大脑提示词的 4 条通用规划原则（严格零任务作弊）
1. **抓取前考虑后续操作**：能抓起只是第一步，抓取点与初始手腕偏航（例如 `+90°` 与 `-90°` 在夹爪上等价，但关节余量不同）应优先保留后续搬运、翻转、插入所需的可操作性。
2. **区分目标姿态与到达路径**：同一物理目标往往存在多条等价姿态或旋转方向（如 `+pitch` vs `-pitch`、`roll` vs `pitch`）；遇到大角度翻转或复杂构型前，优先用 `PREVIEW_MOTION` 比较候选路径的运动学可达性与最小关节余量。
3. **关节限位具有方向性**：某方向触发 `JOINT_LIMIT` 时，不要简单重复或放弃，应考虑反向旋转、换轴翻转、先平移/抬高 TCP 改变臂形、或调整抓取姿态。
4. **向小脑明确策略性方向**：Goal 的 `objective` 应给出已验证的策略方向（如明确偏航/俯仰方向符号与顺序），而不仅仅描述最终静态目标；同时区分“局部小端面倾角”与“完整物体主轴”，切勿将局部端面垂直当成整根物体竖立。

---

## 6. 集中配置与代码接入点

### 6.1 新增配置常量（`pc_server/config/motion.py`）
- `PREVIEW_MAX_CANDIDATES: int = 4`
- `PREVIEW_MAX_STEPS_PER_CANDIDATE: int = 8`
- `PREVIEW_MAX_SUBSTEPS_PER_CANDIDATE: int = 80`
- `PREVIEW_POS_STEP_CM: float = 2.0`
- `PREVIEW_ROT_STEP_DEG: float = 5.0`
- `PREVIEW_ALLOWED_OPS = frozenset({"move_delta", "move_to", "move_ee", "descend", "rotate", "orient"})`

### 6.2 文件改造清单
| 模块 | 文件 | 改动内容 |
| :--- | :--- | :--- |
| 配置 | `pc_server/config/motion.py`, `pc_server/config/explore.py` | 新增预演预算与步长常量；`EXPLORE_READONLY_OPS` 加入 `preview_motion` |
| 运动学引擎 | `pc_server/motion_preview.py`（新模块） | 纯只读多步串联 IK 推演器、子步离散化、逐关节余量汇总与格式化 |
| 后端适配 | `pc_server/maniskill_env.py` | `ManiSkillBackend` 提供无副作用 `compute_ik_at(pose_pos_cm, pose_rpy_deg, q_virtual)`；`MockSimBackend` 提供可测试运动学桩 |
| 执行器与网关 | `pc_server/action_executor.py`, `pc_server/server.py` | 暴露 `preview_motion()`、`POST /preview/motion` 及 `explore_action` 的只读 `preview_motion` 分支；`vision` 模式严格拒绝 |
| Mac 协议与代理 | `src/robot-types.ts`, `src/robot-env.ts`, `src/brain.ts`, `src/rua-agent.ts`, `src/prompts.ts` | 新增 `PREVIEW_MOTION` `queue_op`、`preview_candidates` 校验、`previewMotion()` HTTP 调用、连续调用上限、`EXPLORE` 只读分发与 4 条通用规划原则 |

---

## 7. 验收测试计划

### 7.1 离线单元测试（Mac & WinPC）
1. **零副作用不变量**：预演前后 `physics_steps`、`control_steps`、`ee_pos_cm`、`ee_rpy_deg`、`reflex.events`、`explore.trajectory` 完全不变；
2. **多候选比较**：同一初始姿态下，受阻候选准确报告 `reachable=false`、`blockedReason="JOINT_LIMIT"`、`limitingJoint` 与截停角度；可行候选报告 `reachable=true` 与 `minJointMarginDeg`；
3. **白名单与安全拦截**：拒绝 `grip`/`home`/超长候选列表；`vision` 模式在常规规划和 `EXPLORE` 中均拒绝预演；`collisionChecked` 恒为 `false`；
4. **`EXPLORE` 集成**：`EXPLORE` 内调用 `preview_motion` 预演 `descend + orient` 不消耗物理运动步、不破坏返程验证。

### 7.2 WinPC 真 ManiSkill3 无 LLM 物理验收（新增 `S12` 场景）
在真实 `LiftPegUpright-v1` / `PegInsertionSide-v1` 环境中，**不调用大模型**：
1. 将机械臂移至 `z=15 cm, yaw=90°`；
2. 同时预演 `pitch +85°`、`pitch -85°`、`roll +85°`、`roll -85°` 与 `rotate +90°` vs `rotate -90°`；
3. 再真实执行其中一条受阻路径与一条可行路径，核对：
   - 预演判定受阻的方向，真实执行也在相近角度触发同一关节（如 J6）的 `JOINT_LIMIT`（截停角误差 `<= 10°`）；
   - 预演判定全程可达且余量充裕的方向，真实执行能够完整到达目标姿态且实际最小关节余量与预演预测趋势一致；
   - 单次 4 候选完整预演耗时 `< 100 ms`（CPU 后端），物理步增量严格为 `0`。
