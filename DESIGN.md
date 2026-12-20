# blobfish — 极简 Node.js Computer-Use Agent 设计书

> **设计风格**：参考 [miniAgent](file:///Users/waynewong/code/miniAgent/README.md) 的极简哲学——**扁平目录、最少依赖、原生 `fetch` 直连、每个文件单一职责（~50–150 行）、错误文本回传让模型自纠**。  
> **技术栈**：Node.js 22+（原生 `fetch` / `AbortController` / `node:test`）+ TypeScript + `sharp`（图像缩放/差分/光标绘制）  
> **运行拓扑**：Windows PC 跑 OSWorld 2.0（VMware / Docker-KVM，暴露 `:5000`），MacBook Pro 跑本 Node.js Agent 局域网直连。

---

## 1. 目标：OSWorld 2.0 双范式公平对比

基于同一套 OpenRouter 模型路由、OSWorld 环境客户端和指标采集器，对比两种 Computer-Use 范式（均使用**通用多模态模型，无特化微调**）：

| 维度 | 方式一：传统 Computer Use (`mode1`) | 方式二：类 Skydive 流式操作码 (`mode2`) |
| :--- | :--- | :--- |
| **感知输入** | 每轮动作后按需截 1 张图 | 持续高频录屏轮询（3~5 FPS），检测到**画面变化且稳定**才发图 |
| **输出格式** | OpenAI `tools`（JSON Function Calling） | 纯文本流式操作码（如 `move 500,500`），**不走 Tool Calling** |
| **执行时机** | 等待整条响应结束 → 串行执行工具 → `sleep` | SSE **检测到 `\n` 立即校验并推入异步动作队列**，推理与执行重叠 |
| **状态反馈** | 标准 `role: "tool"` 结果回传 | 发送新截图时，附带**已完成 / 队列中 / 被拒绝动作列表** |

---

## 2. 极简目录结构（对标 `miniAgent`）

整个项目只需 **11 个核心源文件**，无框架、无过度抽象：

```text
blobfish/
├── .env.example             # LLM_API_KEY / LLM_MODEL / OSWORLD_URL
├── package.json             # 核心运行时依赖仅 sharp + tsx（零重型 SDK）
├── tsconfig.json
├── src/
│   ├── config.ts            # 环境变量加载（对齐 miniAgent/app/config.py）
│   ├── llm.ts               # 原生 fetch 调 OpenRouter：chat() + chatStream()
│   ├── env.ts               # OSWorld :5000 客户端（截图 / 2K缩放 / 红十字光标 / 执行 / 评测）
│   ├── tools.ts             # 方式一 ToolRegistry + Computer-Use 工具集（对齐 miniAgent/app/tools.py）
│   ├── mode1-agent.ts       # 方式一：传统 Tool-Calling 循环
│   ├── opcode.ts            # 方式二：操作码 DSL、流式按行切分与白名单校验
│   ├── screen-watch.ts      # 方式二：高频截图轮询 + 画面变化检测（灰度差分 + 防抖）
│   ├── action-queue.ts      # 方式二：异步动作队列 + 完成回执 + 抢占清空
│   ├── mode2-agent.ts       # 方式二：类 Skydive 流式调度循环
│   ├── trace.ts             # JSONL 指标与关键帧落盘（耗时 / TTFA / 重叠率 / 费用）
│   └── cli.ts               # CLI 入口：单任务运行 / mode1 vs mode2 批量对比
└── tests/
    ├── opcode.test.ts
    ├── screen-watch.test.ts
    └── action-queue.test.ts
```

---

## 3. 总体数据流

```mermaid
flowchart LR
    subgraph Env["OSWorld 2.0 (Windows PC :5000)"]
        VM["Ubuntu Desktop"]
    end

    subgraph Shared["共享基础设施 (MBP Node.js)"]
        EnvClient["env.ts\n截图缩放(1280px) + 0~1000坐标 + 光标绘制"]
        LLM["llm.ts\nOpenRouter fetch / SSE + AbortSignal"]
        Trace["trace.ts\nJSONL Trace + 成本/延迟指标"]
    end

    subgraph M1["方式一: mode1-agent.ts"]
        M1Loop["Turn Loop"] --> Tools["tools.ts\nToolRegistry"]
    end

    subgraph M2["方式二: mode2-agent.ts"]
        Watch["screen-watch.ts\n轮询 + 差分 + 防抖"]
        Parser["opcode.ts\n遇 \\n 即校验"]
        Queue["action-queue.ts\n异步执行 + 完成回执"]
    end

    VM <--> EnvClient
    EnvClient --> M1Loop
    M1Loop <--> LLM
    Tools --> EnvClient

    EnvClient --> Watch
    Watch -- "画面变化 + 新截图" --> M2
    Queue -- "已完成/挂起动作" --> M2
    M2 <--> LLM
    LLM -- "SSE 文本流" --> Parser
    Parser -- "合法操作码" --> Queue
    Queue --> EnvClient

    M1 --> Trace
    M2 --> Trace
```

---

## 4. 核心模块设计

### 4.1 图像缩放与 `0~1000` 坐标系 (`src/env.ts`)
针对 2K 显示器（`2560x1440`）或 OSWorld `1920x1080` 桌面，统一做两件事：
1. **发图前等比缩放**：用 `sharp` 将截图缩放到 **宽 `1280px`（JPEG quality 80）**，既保留清晰文字，又把单帧体积和视觉 Token 压低 60%~75%。
2. **`0~1000` 归一化坐标 + 红十字光标**：
   - 模型始终在 `0~1000` 坐标系下输出坐标（如 `move 500,500` 表示屏幕中心），彻底消除不同分辨率和模型内部二次缩放导致的点击漂移。
   - 执行动作前由 `env.ts` 映射回真实分辨率：`realX = Math.round(nx / 1000 * screenWidth)`。
   - 发给模型的每张图都会在当前鼠标位置绘制一个**高对比度红色十字准星**，并在文本中附带 `cursor=nx,ny`，让非特化模型一眼看清鼠标此刻停在哪。
3. **OSWorld HTTP 封装**：
   - `captureScreenshot()`：调用 `GET /screenshot` + `GET /cursor_position`。
   - `executeAction(action)`：把标准动作转成 PyAutoGUI 命令调用 `POST /execute`。
   - `evaluate()`：对接 OSWorld 任务评测接口。

---

### 4.2 OpenRouter 极简客户端 (`src/llm.ts`)
延续 `miniAgent/app/llm.py` 的风格，直接用 Node.js 原生 `fetch` 请求 `https://openrouter.ai/api/v1/chat/completions`，提供两个方法：

1. **`chat(messages, tools)`（方式一用）**：
   - 非流式返回 `{ content, tool_calls, usage }`，错误直接抛 `LlmError`。
2. **`chatStream(messages, { signal, onDelta })`（方式二用）**：
   - `stream: true`，逐行解析 SSE `data: {...}`，每收到文本片段立刻回调 `onDelta(text)`。
   - 传入 `AbortSignal`，当画面剧烈变化需要抢占时，可毫秒级中断当前 HTTP 流。
   - 开启 `stream_options: { include_usage: true }`，在流尾精准采集 `prompt_tokens`、`completion_tokens` 和 OpenRouter 返回的费用/耗时（`ttftMs`、`totalMs`）。
   - 对支持缓存的模型（Claude / Gemini）自动在 `system` prompt 附加 `cache_control: { type: "ephemeral" }`。

---

### 4.3 方式一：传统 Computer Use (`src/tools.ts` + `src/mode1-agent.ts`)
结构与 `miniAgent/app/agent.py` 几乎一一对应，极易阅读：
- **`ToolRegistry`**：注册一套 Computer-Use 工具（`move`、`click`、`double_click`、`right_click`、`drag`、`type`、`key`、`hotkey`、`scroll`、`wait`、`finish`），所有参数校验或执行异常都返回 `"error: ..."` 字符串给模型自纠。
- **主循环**：
  1. 截图（缩放 + 光标绘制）并追加为 `user` 消息；
  2. 裁剪历史图像（仅保留最近 `K=4` 张图片，更早的替换为 `[image omitted]`，保留文本与工具记录）；
  3. 调用 `llm.chat(messages, tools.openaiSpecs())`；
  4. 顺序执行 `tool_calls`，每个动作后 `sleep(400ms)`，将结果写入 `role: "tool"`；
  5. 直到模型调用 `finish` 或触达最大步数/超时上限。

---

### 4.4 方式二：类 Skydive 流式操作码引擎

#### 1) 持续录屏与画面变化检测 (`src/screen-watch.ts`)
- 后台以 **3~5 FPS** 持续轮询 `env.captureScreenshot()`（HTTP Keep-Alive）。
- 用 `sharp` 将当前帧与「上次发给模型的基准帧」缩成 `160x90` 灰度裸像素做极速差分（单次耗时 < 3ms）：
  - **噪点屏蔽**：忽略顶部/底部任务栏时钟小区域与极小闪烁光标（变化像素占比 `< 0.3%` 且变化网格 `< 2` 个时视为无变化）。
- **三种触发发图条件**：
  1. **画面变化 + 防抖**：检测到有效变化后，等待画面连续稳定 `200ms`（避免动画中途发图，最长防抖等待 `800ms`），且距离上次发图间隔 `>= 600ms`。
  2. **队列排空确认**：动作队列执行完一批动作变空后，等待 `300ms` 强制发一帧确认界面结果。
  3. **心跳保底**：空闲超过 `5000ms` 无变化则发一帧防卡死。

#### 2) 操作码协议与流式解析器 (`src/opcode.ts`)
每行一条纯文本指令（坐标均为 `0~1000`）：
```text
move 500,320
click left
click 500,320
double_click 500,320
right_click 500,320
down left
up left
drag 100,200 500,400
type "hello world"
key enter
hotkey ctrl+c
scroll 0,-300
wait 500
sync
done
fail "reason"
```
- **流式行切分**：`feed(chunk)` 维护一个字符串 buffer，每遇到 `\n` 立即吐出一整行。
- **非特化模型容错**：
  - 自动跳过空行、Markdown 代码块围栏（```` ``` ````）、`#` 注释行以及 `<think>...</think>` 思考块。
  - 严格白名单校验：坐标必须在 `0~1000`、键名在允许集合内（自动映射常见别名如 `return -> enter`）、`wait` 不超过 `5000ms`。
  - 校验通过 → 立刻推入 `ActionQueue`；校验失败 → 记录到 `rejected` 列表，随下一张截图回传模型自纠。
  - 遇到 `sync` → 表示模型主动等待本批动作执行完并看新画面，解析器可停止后续解析。

#### 3) 异步动作队列与状态回执 (`src/action-queue.ts`)
- 每条入队指令分配递增 ID（`#1`, `#2`, ...），内部维护串行消费协程：只要队列非空就立刻调用 `env.executeAction()`，**完全不需要等 LLM 流结束**。
- 维护状态：`QUEUED` → `RUNNING` → `COMPLETED` / `FAILED` / `CANCELLED`。
- **发新截图时的动作回执**：每次 `mode2-agent.ts` 准备发新截图给 OpenRouter 时，调用 `queue.drainReport()` 拿到上次发帧以来的状态快照，拼在截图消息里：
  ```text
  [FRAME #12 t=9.4s diff=5.8% cursor=500,320]
  [COMPLETED_ACTIONS]
  - #7 move 500,320 (ok, 15ms)
  - #8 click left (ok, 42ms)
  [PENDING_ACTIONS]
  - #9 type "osworld" (RUNNING)
  [REJECTED_OR_FAILED]
  - none
  ```
- **抢占开关（`PREEMPT_ON_MAJOR_CHANGE`）**：当正在流式生成时画面突然发生剧烈变化（如 `diff > 15%`，页面跳转/弹窗），若开启抢占则 `abortController.abort()` 中断当前流并清空队列中未执行的 `QUEUED` 动作（标记为 `CANCELLED` 并在下一帧告知模型）；默认提供开关方便做消融对比。

#### 4) 滑动上下文管理（与方式一共享规则）
- 同样只保留最近 `K=4` 张图片，历史消息剥离 `image_url` 但完整保留 `[FRAME ...]` + `[COMPLETED_ACTIONS]` 文本，控制 Token 稳定不爆炸。

---

## 5. 实验对比指标 (`src/trace.ts`)

每次运行生成 `runs/<timestamp>_<mode>_<task>/`（含 `trace.jsonl` 与发给模型的 `frames/*.jpg`），汇总对比：
1. **成功率（OSWorld Evaluator Score）**
2. **端到端耗时（Wall-clock Time）**
3. **首动作延迟（TTFA：发帧 → 第一个动作开始执行）**
4. **推理-执行重叠率（方式二核心指标：动作执行与 SSE 生成并行的时间占比）**
5. **指令合法率（Tool Call 合法率 vs 操作码合法率）**
6. **Token 消耗与 OpenRouter 费用（USD）**

---

## 6. 环境变量配置 (`.env.example`)

与 `miniAgent` 保持同样直观的配置方式：

```env
# OpenRouter
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_API_KEY=sk-or-v1-...
LLM_MODEL=google/gemini-2.5-flash

# OSWorld 2.0 (Windows PC)
OSWORLD_URL=http://192.168.1.100:5000

# 图像与实验参数
IMAGE_MAX_WIDTH=1280
IMAGE_HISTORY_LIMIT=4
MAX_WALL_TIME_SEC=180
PREEMPT_ON_MAJOR_CHANGE=false
```

---

## 7. 实施步骤
1. **Step 1**：初始化工程 + `config.ts` / `llm.ts` / `env.ts` / `trace.ts`（含本地 Mock 模式，没开 Windows PC 也能跑单测和冒烟测试）。
2. **Step 2**：实现 `tools.ts` + `mode1-agent.ts`（方式一），打通 OSWorld 截图与工具调用。
3. **Step 3**：实现 `opcode.ts` + `screen-watch.ts` + `action-queue.ts` + `mode2-agent.ts`（方式二）及单元测试。
4. **Step 4**：在 Windows PC 的 OSWorld 2.0 任务上跑通 `mode1` vs `mode2` 对比，根据真实 Trace 调优防抖阈值、Prompt 和抢占策略。
