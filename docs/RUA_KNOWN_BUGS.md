# RUA 已知底层 Bug 清单（重构后复查对照）

> **记录时间**：2026-12-25
> **复现版本**：branch `robotuse` @ `cdb04b3`
> **复现实验**：`PegInsertionSide-v1`（WinPC ManiSkill3 真实物理，`runs/2026-12-25T09-43-59.593Z_rua_Pick_up_the_peg_and_insert_it_into_the_horizontal_/trace.jsonl`）
> **用途**：重构完成后，逐项对照代码与真实物理验收（`S13` 等），确认以下问题是否已根除。

---

## Bug 1：全向轻触保护（`CONTACT_STOP`）在常规移动速度下被绕过，直接触发 `COLLISION_ESTOP`

### 现象与实验证据
- 40 分钟 `PegInsertionSide-v1` 实验中，**无锁全向 `CONTACT_STOP` 触发 0 次**，反而触发了 **3 次 `COLLISION_ESTOP` + `REFLEX_LOCKED`**，直接打断接近流程并使大脑产生过度保守的避碰策略：
  | 时间 | Goal | 执行指令 | `speed` | 实际位移 (cm) | 结果 | 接触力 / 说明 |
  |---:|---|---|---:|---|---|---|
  | `1063.1s` | `G8` | `move_delta 0 2.5 0.2 0.35` | `0.35` | `[+0.13, +1.90, +0.07]` | `COLLISION_ESTOP` (`lock=l1`) | `36.64 N`（`frames/34.jpg`，插销红端已顶在孔口上缘） |
  | `1467.2s` | `G19` | `move_delta 0 4 0 0.25` | `0.25` | `[-0.20, +4.56, -0.10]` | `COLLISION_ESTOP` (`lock=l3`) | `69.58 N`（`frames/51.jpg`，插销红端距离孔口仅 1~2 cm） |
  | `1817.0s` | `G31` | `move_delta -2 0 0 0.45` | `0.45` | `[-2.11, -0.07, -0.08]` | `COLLISION_ESTOP` (`lock=l5`) | 侧移碰壁直接急停锁死 |

### 根因定位
- `pc_server/motion_controller.py`（L620-L625）与 `pc_server/config/motion.py`（`TOUCH_GUARD_MAX_STEP_CM = 0.3`, `TOUCH_GUARD_LOW_SPEED_SCALE = 0.2`）：
  - 细步长（`0.3 cm`）与柔顺增益（`gentleTouch`）**仅在 `motion_speed <= 0.2` 时开启**。
  - 模型/小脑正常持物接近箱子时普遍使用 `speedScale = 0.25 ~ 0.45`，全部高于 `0.2`，导致走大步长 + 全 PD 增益（`PD_POS_GAIN = 2.8`），单控制步（50 ms）直接从 `0 N` 撞到 `36~70 N`，跨越 `2.5 N` 轻触线直接砸入 `15 N` 急停锁死。

### 重构后修复方向与复查标准
- **修复方向**：在真实物理执行中，将细步长柔顺保护覆盖到持物移动（`HOLDING`）及常规精细速度（如 `speed <= 0.5`），不再依赖隐式的 `speed <= 0.2` 魔法阈值。
- **复查验证（WinPC ManiSkill3 `S13` 扩展）**：
  - 持物分别以 `speed = 0.2 / 0.35 / 0.45` 向刚性箱壁执行 `move_delta 0 4 0 <speed>`：
  - 期望：全部稳定触发 `note == "CONTACT_STOP"`、`locked == False`、接触力落在 `[2.5 N, 15.0 N)`，**0 次 `COLLISION_ESTOP`**；随后反向撤退与正交滑动均正常 `COMPLETED`。

---

## Bug 2：低速 `speed <= 0.2` 持物移动在半空触发虚假 `HARD_STALL` 并锁死机械臂

### 现象与实验证据
- 当大脑在急停后主动降速到 `speed = 0.2` 尝试安全撤退或微调时，机械臂在**无任何障碍物的半空中、甚至已完成 100% 以上目标位移**的情况下，多次触发 `MOTION_STALL` / `HARD_STALL` + `REFLEX_LOCKED`：
  | 时间 | Goal | 执行指令 | 实际位移 (cm) | 目标达成度 | 结果 | Z 轴下垂 |
  |---:|---|---|---|---:|---|---:|
  | `1097.2s` | `G9` | 慢速 `-Y` 撤退 (`0.2`) | `[-0.12, -1.03, -0.20]` | 103% | `COMPLETED`（险些触发） | `-0.20 cm` |
  | `1168.1s` | `G10` | `move_delta 0 -2 0 0.2` | `[-0.12, -2.03, -0.19]` | **101.5%** | **`HARD_STALL` (`lock=l2`)** | `-0.19 cm` |
  | `1569.2s` | `G21` | `move_delta 0 0 1 0.2` | `[-0.16, -0.04, +0.72]` | 72% | **`HARD_STALL` (`lock=l4`)** | `-0.28 cm` |
  | `1649.3s` | `G26` | `move_delta -1 0 0 0.2` | `[-1.12, -0.03, -0.21]` | **112%** | `MOTION_STALL`（完成） | `-0.21 cm` |
- 对照同实验内 `speed = 0.25 ~ 0.50`（正常增益 `PD_POS_GAIN = 2.8`）的自由移动：Z 轴下垂仅 `-0.06 ~ -0.10 cm`（`< 0.15 cm`），全程 0 次 stall。

### 根因定位
1. **三轴统一降增益导致持物重力下垂超标**：
   - `pc_server/config/motion.py` 中 `PD_GENTLE_TOUCH_GAIN = 1.0`（仅为正常 `PD_POS_GAIN = 2.8` 的 36%）。
   - `pc_server/maniskill_env.py` 在 `gentleTouch=True` 时把 XYZ 三轴（包括抵抗重力的 Z 轴）一起降增益，导致持物稳态重力下垂从 `~0.07 cm` 扩大到 **`0.19 ~ 0.21 cm`**，刚好超过 `POSITION_SETTLE_TOL_CM = 0.15 cm`。
2. **收敛尾段把稳态微差误判为 `HARD_STALL`**：
   - `pc_server/motion_controller.py`（L688-L726）的 settling tail 只要 `pos_err > settle_tol (0.15 cm)` 就会持续运行并调用 `reflex.observe_motion(...)`。
   - 机械臂此时早已到达目标并处于静力平衡（`pos_err ≈ 0.20 cm <= POSITION_REACHED_TOL_CM (0.35 cm)`、`vel ≈ 0`），每步实移 `~0 cm`，空转满 `2 * STALL_WINDOW_MS (1000 ms)` 后被 `pc_server/reflex_engine.py` 升级为 `HARD_STALL` + `REFLEX_LOCKED`。

### 重构后修复方向与复查标准
- **修复方向**：
  1. 柔顺接触降增益应按**运动方向**解耦，水平移动或向上移动时保持 Z 轴正常抗重力刚度（仅向下 `descend` 时降低 Z 增益），消除 `-0.20 cm` 稳态下垂。
  2. 收敛尾段（settling tail）属于到位后的阻尼精修：一旦 `pos_err <= reached_tol` 且速度已低于收敛阈值，应提前正常结束；不应把稳态重力微差累加为 `HARD_STALL`。
- **复查验证（单元测试 + WinPC ManiSkill3 物理验收）**：
  - 持物在半空中以 `speed = 0.2` 连续执行 `move_delta 0 -2 0 0.2`、`move_delta 0 0 1 0.2`、`move_delta -1 0 0 0.2`：
  - 期望：全部 `COMPLETED`、`locked == False`、0 次 `MOTION_STALL` / `HARD_STALL`，水平移动期间 `|actual_dz| < 0.12 cm`。

---

## 复查状态表（重构后填写）

| Bug | 代码是否已消除根因 | 单元测试覆盖 | WinPC ManiSkill3 物理复测 | 状态 |
|---|---|---|---|---|
| Bug 1：`speed > 0.2` 绕过轻触保护导致 `COLLISION_ESTOP` | [x] (`pc_server/motion/controller.py` + `TOUCH_GUARD_HOLD_SPEED_SCALE = 0.5`) | [x] (`test_p5_execution_invariants.py`) | [x] (`S13_PASS`: `speed=0.35` -> `3.61 N CONTACT_STOP`, `speed=0.45` -> `2.82 N CONTACT_STOP`, `locked=False`) | **已修复并验收** |
| Bug 2：`speed <= 0.2` 重力下垂 + settling tail 虚假 `HARD_STALL` | [x] (`pc_server/backend/maniskill.py` 保持 Z 轴抗重力刚度 + `controller.py` 到位收敛尾段不误报 stall) | [x] (`test_p5_execution_invariants.py`) | [x] (`S13_PASS`: `slow_neg_y dz=0.00 cm`, `slow_pos_z dz=+1.11 cm`, `slow_neg_x dz=+0.02 cm`, 0 stall) | **已修复并验收** |
