# blender-ai v0.1 ｜ 本地三维实时创作工作台（原 WorldForge）

blender-ai v0.1 是一个本地优先的三维建筑/校园创作工作台，聚焦 **实时三维观察、运行中干预、时间轴与局部撤销**，以及 **按需上下文与高层工具的 Token 节省机制**。

- 前端：Vite + TypeScript + Three.js（本地 Draco 解码器、按需重绘、TransformControls 地面平面拖动、支持轨道 / 飞行 / 第一人称漫游与对象拾取）
- 服务：Python 3.12 + FastAPI + Uvicorn + SQLite（仅绑定 `127.0.0.1` 回环地址，HTTP 命令 + SSE 增量流）
- 几何构建：受控 Python 构件库 + 本地 Blender 4.5 后台导出不可变内容寻址 GLB（子进程剥离 API 密钥环境变量）
- 模型接入：统一受控 5 窄工具编排（`plan / inspect / apply / view / diagnose`），支持 **DeepSeek 官方 Chat Completions（主路径，仅合成文本）**、**Google GenAI SDK（可选）** 与 **本地回放（结构化）** 严格隔离

## 一、环境要求

- Windows x64 / Linux / macOS。建议 Python 3.12、Node.js 22 或 24（含 npm）、Blender 4.5 LTS。浏览器端到端测试需要 Google Chrome。
- 可用 `WORLDFORGE_BLENDER_PATH` 指定 Blender 可执行文件的完整路径。Windows 自动查找项目内的便携版、默认安装目录及 PATH。

## 二、安装和启动

### Windows x64

安装 Python 3.12 和 Node.js 后，在仓库根目录打开 PowerShell。首次安装需要联网，建议使用较短的本地路径。

```powershell
.\windows.cmd install --download-blender
.\windows.cmd start
```

已有 Blender 4.5 时可直接执行 `.\windows.cmd install`。如未检测到 Blender，`--download-blender` 会从 Blender 官网下载 4.5.18 LTS Windows x64 便携版（约 398 MB），核对 SHA-256 后解压到 `.runtime\blender`。中断后重跑安装命令可续传。Python 依赖安装到 `.venv`，前端按锁文件安装并构建。

以后可双击 `windows.cmd`，启动后会打开 [本地工作台](http://127.0.0.1:8765)。保持窗口开启。默认仅监听本机，使用离线回放。可在项目根目录的 `.env` 中设置 `WORLDFORGE_BLENDER_PATH`、`WORLDFORGE_PORT` 等，格式见 `.env.example`。

```powershell
.\windows.cmd start --no-browser   # 只启动服务
.\windows.cmd stop                 # 从另一个终端停止本项目启动的服务
.\windows.cmd test --skip-xiangyang # 自带示例的 Python 和 Chrome 测试（M0–M4）
.\windows.cmd test                 # 含 M5，需要配置襄阳四中参考工程
.\windows.cmd reset                # 先停止服务，确认后重置示例并清理临时观测
```

如 Chrome 安装在其他目录，设置 `$env:WORLDFORGE_CHROME` 指向 `chrome.exe`。M5 还需将 `WORLDFORGE_XIANGYANG_DIR` 指向独立的襄阳四中 Git 工程（含 `data/osmData.json` 和 `export/campus_normal.glb`）。这些数据没有随仓库发布。

### Linux / macOS

在工程根目录执行：

```bash
# 1. 安装 Python (.venv)、Node 依赖并复制本地 Draco 解码器
bash scripts/install.sh

# 2. 启动本地工作台（默认 http://127.0.0.1:8765，仅监听 localhost）
bash scripts/start.sh

# 3. 运行全套验证（前端构建 + 22 项 pytest [含 DeepSeek MockTransport] + Chrome E2E [端口 8766]）
bash scripts/test.sh

# 4. 重置示例校园至初始底图（不修改交接包原件）
bash scripts/reset.sh
```

> pytest 默认使用隔离目录（Windows 为 `.runtime/pytest-data`，Linux / macOS 为 `.supervision/iteration2/devdata`）。Chrome E2E 使用端口 `8766` 和独立的 `data/e2e_run-*` 临时目录。

## 三、快速上手

1. 启动服务后打开：`http://127.0.0.1:8765`
2. 默认加载 `示例校园 (demo-school)` 初始底图，默认镜头完整覆盖教学楼 A 与图书馆。工作台优先展示画布；任务、诊断、历史默认收起。顶部「对象」「属性」可显示或隐藏两侧面板，窄屏以互斥抽屉呈现，Esc 可关闭。
3. **离线结构化体验（无需 API 密钥、零外部计费）**：
   - 点击底部蓝色主按钮 `开始建造示例校园` 逐步观察地面、道路、教学楼 A（Blender GLB）与图书馆依次出现。
   - 点击任意建筑可查看可读中文属性、使用右侧快速修改或顶部 `拖动建筑`（0.5 m 吸附，松开提交），并支持对实际存在的字段点击 `锁定` / `解锁`。
   - 点击右下角 `历史` 展开时间轴，点选历史版本进入只读预览（保持视角不重置、全部写入入口禁用），或点击单条变更的 `局部撤销` 仅回退指定操作。
4. **查看上下文、本地裁图与隐私边界**：
   - 顶部「更多」可切换按需上下文 / 完整上下文；右侧折叠区 `诊断与上下文` 区分显示 `当前阶段`、`本轮真实用量`、`模型等待耗时`、`项目累计请求`、`上次实际发送` 与 `当前上下文预览（未发送）`。
   - 底部勾选 `附带视口图` 会采集当前视口真实 PNG 裁图/全图上传至本地观测接口；**DeepSeek 路径仅发送合成文本（强制不传图）**，襄阳四中及任何非合成项目均由服务端硬拦截禁止外传。
5. **襄阳四中只读兼容案例**：
   - 顶部下拉框切换至 `襄阳四中（只读）`，加载只读 `campus_normal.glb` 与 `osmData.json`，可点选明德楼（A5，`1124148387`）与至美楼（A4，`789741119`）核对源 ID、层数与最近 3 邻居。严格只读，不修改原工程任何文件。

## 四、真实模型配置与 DeepSeek 最小独立 Smoke 复测指导

运行时模型凭据与开发者工具登录态严格隔离；**密钥绝不提交仓库、不写入日志/报告/截图、不继承给 Blender 子进程**。

### 1. DeepSeek 官方 Chat Completions（当前默认验证供应商）

```bash
# 在隔离环境或临时 shell 中注入（不要把真实密钥提交到代码库）
export WORLDFORGE_DATA_DIR=/tmp/worldforge-deepseek-smoke
export WORLDFORGE_PORT=8767
export WORLDFORGE_LLM_PROVIDER=deepseek
export WORLDFORGE_DEEPSEEK_MODEL=deepseek-flash
export WORLDFORGE_DEEPSEEK_API_KEY="<由用户独立持有的已授权密钥>"
export WORLDFORGE_MAX_MODEL_CALLS_PER_RUN=4

bash scripts/start.sh
```

固定协议约束（服务端硬编码保障）：
- 端点：固定官方 `https://api.deepseek.com/chat/completions`
- 参数：`thinking={"type":"disabled"}`、`temperature=0`、`max_tokens=512`、超时 `30s`、**零自动重试**、单轮硬上限 **4 次请求**
- 隐私：仅允许 `provenance="synthetic"` 的合成项目文本上下文；强制禁止外传图像、私有校园、原始日志与密钥

最小端到端 Smoke 步骤：
1. 打开 `http://127.0.0.1:8767`，先在离线模式点击 `开始建造示例校园`，建完教学楼 A 与图书馆，并点击锁定教学楼 A 的 `北侧外廊 · 开放`。
2. 顶部切换至 `真实模型（deepseek · 仅文本）`，确认选中 **教学楼 A**，在底部输入框发送自然语言（不传预制 `ops`）：
   > 先检查这栋楼现在的窗户配置，再把南侧每层改成十一扇，其他保持不变，完成后告诉我结果。
3. 核验完整链路：`inspect → apply → Blender 导出新 GLB → 场景提交 → 模型续接确认 → WebGL 新帧`。
4. 核对：`teach-a` 南侧窗数由 10 变为 11 且 `assetKey` 哈希变化；`lib-b` 资源与 `corridors.ta-n=open` 锁定保持不变；`GET /usage?runId=...` 记录真实模型 ID、请求次数与 Token 用量。

### 2. Google GenAI SDK（可选路径）

```bash
export WORLDFORGE_LLM_PROVIDER=gemini
export WORLDFORGE_GEMINI_API_KEY="<独立已授权密钥>"
export WORLDFORGE_GEMINI_MODEL="<须显式指定经核验的真实模型 ID>"
```

未配置密钥或未显式指定 Gemini 模型 ID 时，服务端明确返回 `MODEL_NOT_CONFIGURED` / `MODEL_NOT_SELECTED`，保留现有场景，不伪造成功、不产生默认扣费。

## 五、目录结构与交付证据

- `server/`：本地 FastAPI 服务、场景引擎、单写入队列、按需上下文、DeepSeek/Gemini 统一工具编排、襄阳四中只读加载器
- `builders/`：受控 Blender 4.5 后台构件导出脚本与隔离目录校验发布器
- `web/`：Vite + TypeScript + Three.js 中文三维工作台
- `tests/`：22 项 pytest（含 DeepSeek `httpx.MockTransport` 3 轮与 9 项故障合约、Gemini 离线契约、Blender 导出、场景负例/竞态、四中只读）与 Chrome Playwright E2E
- `evidence/`：随源码提交的第三轮验收报告、合成场景截图及在线/浏览器测试摘要；其他运行日志、数据与生成产物不默认提交。
- 第三方组件及参考出处：`THIRD_PARTY_NOTICES.md`。

本软件是独立第三方项目，非 Blender Foundation 官方软件。
