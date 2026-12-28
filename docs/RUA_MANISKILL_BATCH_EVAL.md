# ManiSkill 批量评测备忘：隐藏目标与视觉输入

2026-12-27 · 供后续批跑脚本使用 · 尚未实现自动检查

**先判断任务有没有把目的地告诉策略，再决定是否批跑。** 视觉策略可以接收目标指令。对比成绩时要说明对照组能否拿到相同信息。本文的标签是 RUA 内部记录约定，具体评测以指定版本和赛道规则为准。

## 已知例外

依据 ManiSkill 3.0.1 文档中的任务实现。运行前复核 WinPC 安装版本、环境包装器和最终策略输入。

| 任务 | RGB-D 观测中的目标 | 批跑建议 |
|---|---|---|
| [PickCube-v1](https://maniskill.readthedocs.io/en/latest/_modules/mani_skill/envs/tasks/tabletop/pick_cube.html) | 绿球隐藏，原生 extra 提供 goal_pos | 可直接使用。转成厘米或写成文字都不改变信息来源 |
| [TwoRobotPickCube-v1](https://maniskill.readthedocs.io/en/latest/_modules/mani_skill/envs/tasks/tabletop/two_robot_pick_cube.html) | 每局随机生成目标，绿球隐藏。RGB-D 的任务额外字段只有左右臂 TCP，state 模式才增加物体位姿和物体到目标的相对向量 | 若无其他获准目标通道，标记目标缺失。严格对照保留原输入，工程实验可另行下发本局目标 |

两幅相同的相机画面可能对应不同目的地。模型能看见红块，也可能凭分布先验偶然成功，但仅靠画面和本体状态无法可靠确定本局目标。追加“找到绿色球”不会补足信息。该限制只针对这种输入组合，不能推断其他视觉任务都不可做，也不能据此认定官方实现有误。

## 批跑脚本的决策顺序

1. **启动前核验**。记录任务 ID、环境版本、包装器、观测模式、指令和步数上限。对每种任务先 reset，核对最终策略能看到的字段与画面。检查目标是否由物理实体、公开观测或任务指令唯一指定。不能仅凭缺少 goal_pos 跳过任务。
2. **目标已经公开**。沿用原输入。若从公开字段生成文字，校验坐标系、单位、三维有限值及 episode 归属。已有结构化目标时避免重复拼接。RUA 已有 [后端读取](../pc_server/backend/maniskill.py#L856) 和 [大脑输入](../src/brain/context.ts#L417) 路径。不要把整个 extra 直接传给模型。
3. **目标缺失且要求严格对照**。不读取环境内部对象补题。正式全量评测按指定规则运行、计分，不能悄悄删掉难题。内部筛查可暂缓并记为 missing_goal，分别报告计划数、运行数、跳过数、原因和覆盖率。未运行的任务不算模型执行失败，也不能将子集成绩称为全量成绩。
4. **另做带目标的工程实验**。仅在自定义实验允许时，由脚本在同一次 reset 后读取本局目标并生成一次用户指令。若取自隐藏 goal_site，明确标记来源。禁止二次 reset、跨局沿用、从 seed 反推目标，或额外给出物体真值、到目标的实时距离、交接点及规划路线。严格模式不得静默切换到此路径。
5. **评分与汇总**。保持环境原有成功判定。TwoRobotPickCube 检查方块到目标的距离及右臂静止，未强制空中交接。交接行为另作诊断。按任务、输入来源、观测模式、步数预算和成功统计口径分组。比较方法时使用同一组种子与输入权限。

## 最小记录示例

复用现有实验日志。以下是扩展预算实验的配置示例，不代表运行结果。

```yaml
task: TwoRobotPickCube-v1
seed: 0
obs_mode: rgbd
goal_source: supplied_from_hidden_goal_site
goal_delivery: user_prompt
goal_frame: world
goal_unit: cm
max_episode_steps: 2500
```

建议将来源和表达方式分开。来源可为 visible_scene、native_observation、official_instruction、supplied_from_hidden_goal_site 或 missing_goal。表达方式可为 image、structured 或 user_prompt。原生目标也可以写进提示词，单凭 goal-conditioned 无法判断是否增加了信息。

示例指令：“把红色方块的中心移动到世界坐标（{x}，{y}，{z}）厘米处，并使右臂保持静止。目标位置没有可见标记。”

该版本 TwoRobotPickCube 注册上限为 100 个环境步。2500 步属于扩展预算，记录实际 env.step 上限，避免与物理子步、模型调用次数混用。即使输入相同，扩展预算结果也要单列。
