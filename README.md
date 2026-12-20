# blobfish

同一个多模态模型控制 OSWorld 桌面。mode1 等整轮工具调用返回后依次执行，每次等待 400 ms。mode2 在 SSE 收到完整指令行时立即入队，后台每秒约采集四帧，画面稳定、队列排空或心跳到期时反馈截图与执行回执。

## 本地运行

使用 Node.js 22+，在项目根目录运行以下命令。离线模式内置模型和桌面，不需要 API Key 或 Windows PC。

```sh
npm install
npx tsc --noEmit
npm test
npm start -- compare --mock
```

## 实时观测与 A/B 对比面板

内置零依赖本地观测台（默认监听 `http://127.0.0.1:3456`，可通过 `DASHBOARD_PORT` 或 `--port` 修改），支持实时 SSE 事件流、帧回放、推理与执行重叠甘特图以及 `mode1` vs `mode2` 同时间轴对比。

```sh
npm start -- dashboard --port 3456
npm start -- compare --mock --ui
npm start -- mode2 --ui --port 3456 --task "打开计算器"
```

## 连接真实桌面

首次配置时将 .env.example 复制为 .env，填写 LLM_API_KEY 和 OSWORLD_URL。已有环境变量优先。选择同时支持图像和工具调用的 OpenRouter 模型。CACHE_CONTROL 默认为 auto，Claude 和 Gemini 的系统提示会启用临时缓存，可设为 true 或 false。

```sh
npm start -- mode1 --task "打开计算器"
npm start -- mode2 --task "打开计算器"
npm start -- compare --task "打开计算器" --task "打开文件管理器"
```

请在隔离的测试桌面上运行。真实运行会将截图和操作历史发送到模型，模型可以操作该桌面。服务需提供 GET /screenshot（图像）、GET /cursor_position（x、y 或坐标数组）、POST /execute（command 参数数组和 shell=false）。POST /evaluate 为可选接口，返回 404 或 405 时记录 score 为 null，由外部评测程序评分。来宾系统需有 python3 和 PyAutoGUI。每条命令会关闭该进程的 PyAutoGUI 角落急停功能，以允许操作屏幕边角。type 使用 PyAutoGUI write，适用于英文键盘可输入的文本。

compare 顺序运行两种模式，逐次输出 JSON。真实环境的任务初始化和虚拟机快照恢复由外部提供。若服务无法在评测后自动重置，请分别运行两个模式并在中间恢复同一快照，以保证起点一致。Mock 评分只检查是否执行了动作。

## 控制与指标

- 截图最大宽度 1280，JPEG 质量 80。左上角为原点，两个轴均归一化至 0–1000，边界落在最后一个有效像素。历史默认保留四张图。
- mode2 以 sync 等待动作完成并查看反馈，以 done 或 fail "原因" 结束。PREEMPT_ON_MAJOR_CHANGE=true 时，画面变化超过 15% 会中断生成并取消尚未执行的动作。完整语法和阈值见 [DESIGN.md](DESIGN.md)。
- MAX_STEPS 默认 50 轮，MAX_WALL_TIME_SEC 默认 180 秒。评测单独限时 10 秒。每次运行在 runs/ 下保存 trace.jsonl 和实际发送的 frames/*.jpg，这些文件可能包含敏感内容。
- wallMs 为评测前耗时，ttfaMs 从首帧到首动作开始。overlapRatio 为动作执行时间中与推理重叠的比例。validActionRate 计算通过校验的指令比例，执行错误单独记录。Token 和美元费用仅累计服务返回的 usage，中断或缺失时可能低估。
