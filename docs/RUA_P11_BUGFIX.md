# RUA P11 · 缺陷工单与回归设计

审查基线 `a717d29` · 2026-12-26 · [阶段计划与分支放行条件](RUA_P11_STABILIZATION.md)

本页记录基线行为和建议修复，尚无工单完成修复。**已复现**表示临时探针触发了问题，文中的复现描述不是已入库的自动化测试。**待验证**表示已定位风险路径，仍需先证明它可以发生。源码链接按审查基线定位。

| 编号 | 优先级 | 问题 | 证据 | 当前状态 |
|---|---|---|---|---|
| RUA-01 | P0 | 旧目标可借探索权限运动 | `test_rua01_stale_goal_cannot_start_or_move_explore_session` 先失败后通过；WinPC 173/173 & 实机闭环通过 | 已修复并验证 |
| RUA-02 | P0 | 探索通信异常后两端控制权不一致 | `RUA-02: exploreAction transport error reconciles...` 先失败后通过；Mac 122/122 & 实机闭环通过 | 已修复并验证 |
| RUA-03 | P1 | 返程到位被误报为场景未变 | `test_rua03_verified_return_reports_unverified_scene_check_when_object_moves` 先失败后通过（含 vision 隔离） | 已修复并验证 |
| RUA-04 | P1 | 结束请求重试返回首次请求 ID | `test_rua04_explore_end_retry_correlates_request_id_without_reexecuting_return` 先失败后通过 | 已修复并验证 |
| RUA-05 | P1 | 迟到回执可能覆盖新目标上下文 | `RUA-05: late submitOpcode receipt after goal replacement...` 实证复现，先失败后通过 | 已修复并验证 |
| RUA-06 | P1 | 固定前进步数估计可能侵占返程预算 | `test_rua06_return_budget_and_trajectory_capacity_enforced_per_step` 实证复现，先失败后通过 | 已修复并验证 |
| RUA-07 | P2 | 并发增量读取重复推进游标 | `RUA-07: concurrent syncRun calls...`（offset 145 vs 101）先失败后通过 | 已修复并验证 |
| RUA-08 | P2 | 同长度重写后摘要仍显示旧任务 | `RUA-08: same-length in-place rewrite...`（AAA vs BBB）先失败后通过 | 已修复并验证 |

**工单完成规则**　先把复现加入对应测试文件，记录修复前失败输出；再做最小修复，验证受影响链路和相邻边界。每项补充测试名、提交 SHA、测试结果及仍未覆盖的场景。对待验证项，允许以“已排除”关闭，但必须说明是哪一层阻止了故障，并保留测试。

## 1. 探索控制权与网络恢复

以下三项共用一条原则。PC 决定是否允许运动；Mac 根据有身份关联的 PC 状态决定能否恢复调度。会话身份、单次请求身份与当前 Goal 代次承担不同职责。

| 标识 | 作用 | 处理要求 |
|---|---|---|
| `episodeId` | 划分环境生命周期 | reset 后拒绝跨 episode 请求和缓存回执 |
| `epoch + goalId` | 确认目标归属 | 校验有效控制代次；明确无活动目标时的准入规则 |
| `sessionId` | 标识一轮独占探索 | 同一时刻最多一个有效会话，旧会话不能继续前进 |
| `actionId` | 会话内动作去重 | 同标识同内容只执行一次；同标识不同内容拒绝 |
| `requestId` | 关联本次请求与答复 | 重用已有业务结果时仍需匹配本次请求 |

### RUA-01 · 旧 Goal 可以驱动机械臂

**入口**　[目标安装](../pc_server/action_executor.py#L225) · [探索启动](../pc_server/action_executor.py#L1252) · [探索动作](../pc_server/action_executor.py#L1285)

**复现**　使用 `MockSimBackend` 和暂停时钟，控制步预算 400，空爪 TCP 初始为 `(0, 0, 18) cm`。较大的测试预算用于避开返程预留对本用例的干扰。两个用例分别 reset。

1. 安装 G1 / epoch 1，随后安装 G2 / epoch 2。用 G1 启动探索，按会话首帧提交 `move_delta 1 0 0`。
2. 安装 G1 并启动探索。随后同步 G2，再使用旧会话和 epoch 1 提交相同运动。

两种顺序下，PC 当前 epoch 均已为 2，旧动作仍为 `COMPLETED`，TCP 到达 `(1, 0, 18) cm`。普通动作入口已有当前目标校验，探索启动仅核对 episode，动作只与会话保存的版本比较。

**建议修复**　在同一执行锁下完成准入、代次核对与权限授予。探索期间拒绝相冲突的普通目标安装，或者先完成受控撤销再交权；首选前者，除非现有抢占语义要求撤销。急停和已有恢复流程始终优先。撤销后的必要返程走独立受控路径，不能继续接收旧探索动作。

首个 Goal 前 Mac 和 PC 的初始 epoch 可能不同。明确首轮无目标、已完成目标、已撤销目标三种状态。不得用“没有活动 Goal 就接受任意旧请求”作为兼容分支。

**回归**　在 [test_explore.py](../pc_server/tests/test_explore.py) 覆盖上述两种顺序、同代次不同 Goal、首次无目标、reset 旧会话和紧急抢占。断言没有“新目标已获准、旧会话仍可移动”的组合。被拒请求不产生物理步、不改变位姿、不占用新会话。

### RUA-04 · 结束重试的请求关联错误

**入口**　[PC end_and_return](../pc_server/explore_session.py#L370) · [Mac exploreEnd](../src/transport/robot-env.ts#L545)

**复现**　同一探索会话先用 `requestId=first` 结束，再用 `requestId=retry` 查询结束结果。第二次返回的 ID 仍为 `first`。Mac 匹配器同时要求 sessionId 和本次 requestId 一致，因而可能等待至超时。实际复现的是 ID 不匹配。

**建议修复**　先确认会话归属，再查缓存。区分“返程的不可重复执行结果”和“这次请求的答复信封”。复制业务结果并填入本次 ID，禁止就地修改首次缓存。历史返程结果不能充当当前会话已经释放的证明。

**回归**　相同 ID 重试、新 ID 重试、错误会话复用旧 ID、首次回执丢失、摘要已提交后再查。比对返程前后物理步和轨迹，确认没有再次移动。用 [跨端协议测试](../tests/phase2-wire-contract.test.ts) 验证 Mac 能收到对应结果。

### RUA-02 · 通信异常导致 Mac 恢复而 PC 仍独占

**入口**　[Mac 探索流程](../src/runtime/rua-agent.ts#L789) · [调度冻结与恢复](../src/runtime/decision-scheduler.ts#L256) · [PC 独占判断](../pc_server/action_executor.py#L459)

**复现证据分两段**。在 Mac 替身中让 `exploreStart` 成功，随后 `exploreAction` 抛出丢回执异常。观察到 `exploreEnd` 调用 0 次，`resumeFromExplore` 调用 1 次。另在 PC Mock 执行探索动作后不结束会话，提交有效普通动作，返回 `explore_session_active`。尚需用同一个连接故障用例把两段串起来。

**建议修复**　区分清理本地资源与恢复运动权限。保留会话、请求和最近命令身份，结果不明时先停止派发。先复用现有可查询信息；若不能证明会话身份与返回结果，增加最小只读状态查询或明确终止本轮，不能猜测已恢复。

```mermaid
flowchart TD
  A["已申请探索，响应丢失或中断"] --> B["停止普通派发，核对 PC 会话与锁"]
  B --> C{"PC 权威状态"}
  C -->|同一会话仍在探索| D["检查保护与终止条件，再请求受控结束"]
  C -->|返程或复核中| E["等待或查询已有结果"]
  C -->|REVIEWING| F["幂等提交摘要或既有回退摘要"]
  C -->|已释放| G["核对 episode、目标、锁与最新观测"]
  C -->|锁定、身份未知或已封存| H["进入受控恢复或明确终止"]
  D --> E
  E -->|已验证返程| F
  E -->|受阻或超时| H
  F -->|PC 确认释放| G
  G -->|仍有有效权限| I["恢复普通调度"]
  G -->|无法确认| H
```

**回归**　分别在 start、action、end、summary 注入发送前失败、服务端成功后丢包、超时、重复回复和断连。启动回执丢失时可能尚无 sessionId，须依原请求身份核对。每次确认普通调度何时恢复、PC 最终状态和实际运动次数；不允许用异常前的旧帧恢复派发。测试覆盖 [探索状态机](../pc_server/explore_session.py) 与 [运行时测试](../tests/rua-smoke.test.ts)。

## 2. 观测与目标状态

### RUA-03 · 起点复核被当成场景复核

**入口**　[返程验证](../pc_server/explore_session.py#L490) · [大脑回顾](../src/runtime/rua-agent.ts#L927)

**复现**　探索期间将 Mock 的方块 B 从 `(8, 0, 2)` 改到 `(6, -4, 2) cm`。机械臂起点复核通过，仍收到 `UNCHANGED_WITHIN_OBSERVED_AREA`。当前代码检查关节、TCP、姿态、夹宽和保护状态，没有比较场景。

**建议修复**　现阶段不增加视觉算法。返程通过时仍报告 `returnResult=VERIFIED`，没有独立的场景证据就报告 `sceneCheck=UNVERIFIED`。检查回顾提示词、摘要、锚点和日志消费者，禁止把旧位置提升为新实测。无需将所有旧事实一律删除。

**回归**　场景未测、物体移动、局部遮挡、无动作探索、返程失败。验证 Mac 收到并传给模型的字段。Mock 直接改方块只用于故障注入，不得把模拟器真值引入运行逻辑。

### RUA-05 · 迟到回执可能污染新目标

**入口**　[提交和写入回执](../src/runtime/decision-scheduler.ts#L420) · [运行时反馈](../src/runtime/rua-agent.ts#L332)

**验证实验**　用可手动完成的 Promise 暂停 G1 的 `submitOpcode`。经正式调度入口执行目标替换、抢占或冻结，再释放旧回执。分别让回执迟于取消、目标确认、下一次观测。先检查单飞与等待机制是否已经排除某些顺序，不强行修改私有状态制造结论。

**若可复现**　在异步返回点重新验证 episode、epoch、goalId 和派发代次。物理事实与目标局部反馈分开处理。保留真实运动的审计信息、当前 episode 的有效实测观测和保护事件。禁止旧回执覆盖新目标测量、推进新目标完成判定、触发依赖动作或增加新目标失败计数。

**回归**　对照正常返回、旧成功、旧失败、旧回执伴随急停以及换 episode。验证 [小脑调度](../tests/cerebellum-phase2.test.ts) 和 [唤醒](../tests/wake-manager.test.ts) 中的实际下一条输入与派发序列。

## 3. 运动与返程预算

### RUA-06 · 固定前进估算可能不足

**入口**　[预算检查](../pc_server/explore_session.py#L335) · [记录轨迹点](../pc_server/explore_session.py#L310) · [探索执行与钩子](../pc_server/action_executor.py#L1370)

当前默认估计前进 12 个控制步，预留返程余量。真实开销还受动作长度、速度、转角、尾步和后端进展影响。轨迹缓冲满或关节反馈缺失时 `record_point()` 可以返回 false。需要验证调用方是否会继续运动。

**验证实验**　从相同起点选取短平移、低速长平移、大角度旋转和收敛偏慢的 Mock。测量各自前进与返回开销，再把剩余步数设置在准入边界上下。另让轨迹容量接近耗尽、关节反馈在途中消失。记录准入、已执行步数、记录点数、返程状态与锁状态。

**若可复现**　优先复用运动控制器的限幅与步进计算。每步前确认下一个点有记录空间，执行后仍保有返回已记录路径及复核的预算。记录失败时停止继续探索，明确报告轨迹不完整，按保护状态进入恢复。禁止把静态 12 改成另一个笼统常量，也不能依据预测保证一定安全返程。

**回归**　正常短动作仍可启动，预算不足时无新增前进步；途中不足时不静默丢轨迹、不在封存后再步进。覆盖 [运动可靠性](../pc_server/tests/test_motion_reliability.py) 和 [探索测试](../pc_server/tests/test_explore.py)，WinPC 复测低速探触和正常速度运输。

## 4. 控制台索引

### RUA-07 · 同一文件被并发重复消费

**入口**　[RunIndex.syncRun](../dashboard/server/run-index.ts#L572)

**复现**　在临时目录建立有效 RUA 日志并完成首次索引，追加一条带换行的 frame 事件，使用 `Promise.all` 对同一 ID 并发调用两次 `syncRun`。一次复现中实际文件 81 字节、索引 offset 112。两个调用在异步读取前取得相同偏移，随后修改同一个累加器。

**建议修复**　按 runId 串行化读、解析和提交。并发调用可共享在途结果，但读取期间到达的新变更必须能触发下一轮校验。异常时释放在途标记，不能让过时读取重新插入已失效条目。保留不同实验之间的有限并发。

**回归**　用可控读取屏障覆盖同 ID 并发、读取中追加、读取中替换和读取抛错后重试。稳定后摘要等于一次完整解析，offset 不超过本轮可读长度，逐事件计数不重复。

### RUA-08 · 同长度重写导致列表和详情冲突

**入口**　[增量判断](../dashboard/server/run-index.ts#L600) · [详情缓存](../dashboard/server/run-index.ts#L705)

**复现**　原地把任务名 AAA 改为 BBB，保持 inode 和文件长度不变，确保修改时间已变化。列表返回 AAA，详情返回 BBB。当前增量条件允许从文件末尾读取零字节并更新修改时间，旧摘要因此被当成新版本。

**建议修复**　相同大小但修改信息变化时重建摘要并同时失效详情。只有可信追加才走增量路径。截断重写后长度又变大时也要检查旧前缀连续性；无法确定时退回完整解析。文件正在变化时避免发布相互矛盾的版本。

**回归**　在 [控制台隔离测试](../tests/dashboard-isolation.test.ts) 加入原地等长重写、截断后增长、替换 inode、半行 UTF-8、并发详情和列表。稳定后摘要与详情一致，未变化的日志仍不重复解析。所有测试只使用临时目录。

## 5. 关闭记录模板与本轮实施记录

每项修复在评审中记录以下内容，并更新本页顶部状态。本轮所有 8 项工单均已完成“先写失败回归测试 → 最小修复 → 双端全量单测 + WinPC 实机验证”：
- **Mac 侧**：`npx tsc --noEmit` 通过；`npm test` **122/122 全通过**（含 3 个回环 HTTP 控制台用例）。
- **WinPC 侧**（`D:\PhysicalAI\rua_pc_server`，conda `.conda-env`）：Python 单元测试 **173/173 全通过（0 跳过，含 Pillow/NumPy 像素用例）**；真物理脚本 `verify_s12_preview_maniskill`（`S12_DONE`）、`verify_s13_omnidirectional_touch_stop`（`S13_PASS`）、`verify_s14_body_memory_maniskill`（`S14_PASS`）全部通过。
- **WinPC 真实闭环验证**：`PickCube-v1`（run `2026-12-25T19-04-29.216Z_rua_Pick_up_the_red_cube_and_move_it_to_the_green_sphe`）一次通关，`score=1`、`success=true`、`is_obj_placed=true`、`is_robot_static=true`，耗时 `202.2s`，`5` 次大脑唤醒，`26` 帧，KV Cache 命中 `72.9%`，花费 `$0.015`，零卡死/循环告警。

- **RUA-01（已修复）**：在 [action_executor.py](../pc_server/action_executor.py) 的 `sync_goal`（探索期拒绝 `explore_session_active`）、`explore_start`（严格校验首轮无目标 / 当前代次 / 目标匹配）和 `explore_action`（二次核对 `active_epoch` 及 `actionId` 载荷一致性）加锁守卫；回归测试 `test_rua01_stale_goal_cannot_start_or_move_explore_session`（[test_explore.py](../pc_server/tests/test_explore.py)）修复前 `AssertionError: True is not false`，修复后通过；同步补齐 [test_motion_preview.py](../pc_server/tests/test_motion_preview.py) 的前置 `sync_goal`。
- **RUA-04（已修复）**：在 [explore_session.py](../pc_server/explore_session.py) 的 `end_and_return` 中先校会话归属再查缓存，复用 `last_result` 时浅拷贝并填入本次 `requestId`、不修改首次缓存；回归测试 `test_rua04_explore_end_retry_correlates_request_id_without_reexecuting_return` 修复前 `AssertionError: 'first' != 'retry'`，修复后通过。
- **RUA-02（已修复）**：在 [rua-agent.ts](../src/runtime/rua-agent.ts) 的 `runExploreSession` 中增加 `reconcileAfterError`，通信异常时查 `env.health()` 权威状态并按 `EXPLORING` / `REVIEWING` / `RECOVERY_REQUIRED` / `NORMAL` 收敛，未确认 PC 释放前绝不调用 `resumeFromExplore`；同步在 [decision-scheduler.ts](../src/runtime/decision-scheduler.ts) 的 `syncActiveGoal`（仅在 PC 确认接受且未锁定时）和 [robot-env.ts](../src/transport/robot-env.ts) 的 `MockRobotEnv.health()` 对齐 `exploreState`；回归测试 `RUA-02`（[rua-smoke.test.ts](../tests/rua-smoke.test.ts)）修复前失败，修复后通过。
- **RUA-05（实证可复现 → 已修复）**：在 [decision-scheduler.ts](../src/runtime/decision-scheduler.ts) `executeOne` 的 `await submitOpcode` 返回与异常分支后重新校验 `episodeId` 与 `dispatchIsCurrent`，过期回执标记 `meta.stale = true`，不覆盖新目标的 `lastReceipt`/`lastAction`/`lastMeasurement`/`recentGoalRegions` 也不触发旧目标升级；[rua-agent.ts](../src/runtime/rua-agent.ts) 对 `stale` 回执只保留审计和同 episode 传感记录；回归测试 `RUA-05`（[cerebellum-phase2.test.ts](../tests/cerebellum-phase2.test.ts)）修复前失败（`['G1'] !== []`），修复后通过。
- **RUA-03（已修复）**：[explore_session.py](../pc_server/explore_session.py) 与 [robot-env.ts](../src/transport/robot-env.ts) 返程通过时均报告 `returnResult=VERIFIED`、`sceneCheck=UNVERIFIED`；同时在 [rua-agent.ts](../src/runtime/rua-agent.ts) 的探索与回顾输入补齐 `filterTelemetryByMode`，防止 `vision` 模式透传传感/运动反馈；回归测试 `test_rua03_verified_return_reports_unverified_scene_check_when_object_moves` 修复前 `'UNCHANGED_WITHIN_OBSERVED_AREA' != 'UNVERIFIED'`，修复后通过。
- **RUA-06（实证可复现 → 已修复）**：在 [explore_session.py](../pc_server/explore_session.py) 新增按操作距离/角度与 `speedScale` 计算的 `estimate_forward_steps` 及逐控制步预算/容量守卫 `can_afford_next_step`，在 [action_executor.py](../pc_server/action_executor.py) 步进钩子中每步前检查预算与容量、每步后检查 `record_point()` 返回值，失败立即置 `RECOVERY_REQUIRED` 并中断运动；回归测试 `test_rua06_return_budget_and_trajectory_capacity_enforced_per_step` 修复前 `'COMPLETED' != 'FAILED'`，修复后通过。
- **RUA-07 & RUA-08（已修复）**：在 [run-index.ts](../dashboard/server/run-index.ts) 中按 `runId` 串行化 `syncRun`（保留不同实验并发），增量读取改为严格要求 `st.size > existing.offset` 并校验前 64 字节尾部连续性（原地同长度重写或截断增长自动回退完整解析）；回归测试 `RUA-07`（修复前 `offset 145 !== 101`）与 `RUA-08`（修复前 `'AAA' !== 'BBB'`）（[dashboard-isolation.test.ts](../tests/dashboard-isolation.test.ts)）均通过。
