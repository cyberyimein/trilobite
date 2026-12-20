# Windows PC 部署 OSWorld 2.0 并供 MBP 远程联调指南

> **架构**：Windows PC（x86_64 硬件虚拟化）跑 OSWorld 2.0 Ubuntu 虚拟机 → 通过 SSH 隧道或局域网端口转发暴露 `:5000` → MacBook Pro 跑 `blobfish` 直连联调。

---

## 一、Windows PC 环境准备（VMware Workstation Pro）

> **前置确认**：Windows PC 预留 **40 GB 以上磁盘空间**、BIOS 开启虚拟化（Intel VT-x / AMD-V），且与 MBP 在同一局域网下。

### 1. 安装基础软件
1. **VMware Workstation Pro**（17.x+，个人免费版）：安装完成后，将安装目录（通常为 `C:\Program Files (x86)\VMware\VMware Workstation`）加入系统 `PATH`。
2. **验证 `vmrun` 可用**（打开 PowerShell）：
   ```powershell
   vmrun -T ws list
   ```
   能正常输出 `Total running VMs: 0` 即成功（找不到命令时重启 PowerShell）。
3. **安装 `uv`**（会自动管理 Python 3.12+，OSWorld 2.0 要求 Python >= 3.12）：
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

### 2. 拉取 OSWorld 2.0 仓库并安装依赖
```powershell
git clone --branch osworld-v2.1 https://github.com/xlang-ai/OSWorld-V2.git
cd OSWorld-V2
uv sync --frozen
```

### 3. 首次拉取 Ubuntu 镜像并启动验证（不消耗模型 API）
```powershell
uv run python -c "from desktop_env.desktop_env import DesktopEnv; env = DesktopEnv(provider_name='vmware', action_space='pyautogui', headless=False); print('VM IP:', env.vm_ip); input('看到桌面后按回车退出...'); env.close()"
```
- 首次会自动下载并解压官方 Ubuntu 镜像（十几个 GB），请耐心等待。
- 看到弹出 Ubuntu 桌面且终端打印出 `VM IP: 192.168.x.x` 即底层就绪。

---

## 二、把 `:5000` 端口暴露给 MBP（推荐方式 A：SSH 隧道）

OSWorld 虚拟机内部默认在 **5000 端口**运行控制服务（`/screenshot`、`/cursor_position`、`/execute`）。

### 方式 A：SSH 端口转发（最省事，免配防火墙与 portproxy）
确认 Windows 已开启 OpenSSH Server 后，在 **MBP** 终端执行（将 `<VM-IP>` 替换为上面打印出的 VM IP）：
```sh
ssh -N -L 5000:<VM-IP>:5000 winpc
```
- 此时 MBP 上 `.env` 直接填 `OSWORLD_URL=http://127.0.0.1:5000` 即可。

### 方式 B：Windows NAT 端口转发（管理员 PowerShell）
```powershell
# 1. 把 Windows 本机 5000 转发给 VM 的 5000（替换 <VM-IP>）
netsh interface portproxy add v4tov4 listenaddress=0.0.0.0 listenport=5000 connectaddress=<VM-IP> connectport=5000

# 2. 放行 Windows 防火墙 5000 端口（Private 和 Public 同时放行）
New-NetFirewallRule -DisplayName "OSWorld-5000" -Direction Inbound -Protocol TCP -LocalPort 5000 -Action Allow -Profile Private,Public

# 3. 查看 Windows PC 局域网 IP
ipconfig
```
> **备选方式 C**：在 VMware 虚拟机设置中将网络适配器改为 **桥接模式（Bridged）**，VM 直接获取局域网 IP，MBP 直连 `http://<VM局域网IP>:5000`。

### MBP 连通性验收（开跑前必测）
```sh
# 方式 A 用 127.0.0.1；方式 B/C 用对应局域网 IP
curl -s http://127.0.0.1:5000/cursor_position
curl -s -o /tmp/test.png http://127.0.0.1:5000/screenshot && file /tmp/test.png
```
返回坐标 JSON 且 `/tmp/test.png` 为 `PNG image data` 即打通。

---

## 三、10 题公平对比标准流程（快照重置 + 官方自动判分）

在 Windows PC 的 `OSWorld-V2` 目录下新建 `bridge.py`：
```python
import json, sys
from desktop_env.desktop_env import DesktopEnv

task_file = sys.argv[1]  # 例如 evaluation_examples/examples/os/xxx.json
with open(task_file, "r", encoding="utf-8") as f:
    task_cfg = json.load(f)

# 若通过 SSH 远程运行，建议把 headless 改为 True
env = DesktopEnv(provider_name="vmware", action_space="pyautogui", headless=False)
try:
    for mode in ("mode1", "mode2"):
        print(f"\n=== 正在恢复快照并初始化题目 ({mode}) ===")
        env.reset(task_config=task_cfg)
        print("VM IP:", env.vm_ip)
        print("TASK PROMPT:\n", task_cfg["instruction"])
        input(f"\n>>> 请在 MBP 跑完 {mode}，结束后回这里按回车自动判分...")
        score = env.evaluate()
        print(f">>> [{mode}] 官方得分: {score}")
finally:
    env.close()
```

### 单题执行节奏
1. **Windows PC** 启动题目：
   ```powershell
   uv run python bridge.py evaluation_examples/examples/os/<某道题>.json
   ```
2. **MBP** 跑 `mode1`：
   ```sh
   npm start -- mode1 --task "<复制上面的 TASK PROMPT>"
   ```
3. 回 **Windows PC** 按回车 → 打印 `mode1` 官方 `score`，脚本自动回滚同一快照并重布环境。
4. **MBP** 跑 `mode2`：
   ```sh
   npm start -- mode2 --task "<同一个 TASK PROMPT>"
   ```
5. 回 **Windows PC** 按回车 → 打印 `mode2` 官方 `score`。

---

## 四、MBP 端配置与实时控制台

1. **配置 `.env`**：
   ```sh
   cp .env.example .env
   ```
   ```env
   LLM_API_KEY=sk-or-v1-你的OpenRouterKey
   LLM_MODEL=你的模型ID
   OSWORLD_URL=http://127.0.0.1:5000
   MAX_STEPS=50
   MAX_WALL_TIME_SEC=300
   ```
2. **常驻启动观测与对比控制台**：
   ```sh
   npm start -- dashboard
   ```
   浏览器打开 `http://127.0.0.1:3456`，在 **Live & Replay** 盯实时帧与操作流，在 **Compare** 页面直接截取 Mode 1 vs Mode 2 同轴甘特图与指标对比表。

---

## 五、常见踩坑速查
- **SSH 远程启 VM**：把 `bridge.py` 里的 `headless=False` 改为 `headless=True`，防止 SSH 会话弹出 VMware GUI 报错；VM 内部桌面照常渲染，截图完全不受影响。
- **MBP `curl` 超时**：优先改用方式 A（SSH 隧道）；若用 `portproxy`，检查 Windows 防火墙是否同时放行了 `Private,Public` 以及 `VM IP` 重启后是否变化。
- **单题超时**：OSWorld 2.0 长程任务可将 `.env` 的 `MAX_WALL_TIME_SEC` 调至 `300`~`600`，`MAX_STEPS` 调至 `50`~`80`。
