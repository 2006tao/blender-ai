# blender-ai v0.1 ｜ 本地三维实时创作工作台（原 WorldForge）

blender-ai v0.1 是一个本地优先的三维建筑/校园创作工作台，聚焦 **实时三维观察、运行中干预、时间轴与局部撤销**，以及 **按需上下文与高层工具的 Token 节省机制**。

- 前端：Vite + TypeScript + Three.js（本地 Draco 解码器，支持轨道 / 飞行 / 第一人称漫游与对象拾取）
- 服务：Python 3.12 + FastAPI + Uvicorn + SQLite（仅绑定 `127.0.0.1` 回环地址，HTTP 命令 + SSE 增量流）
- 几何构建：受控 Python 构件库 + 本地 Blender 4.5 后台导出不可变内容寻址 GLB
- 模型接入：DeepSeek 官方 Chat Completions（默认；5 个受控工具）和可选 `google-genai` SDK，支持“本地回放（结构化）”与“真实模型”严格区分

## 一、环境要求

- Linux / macOS（本机实测 Ubuntu Linux + Python 3.12.14 + Node v22.24.0 + Blender 4.5.18 LTS + Google Chrome）
- Blender 路径优先读取环境变量 `WORLDFORGE_BLENDER_PATH`，其次检查 `/home/tmz/.local/blender/blender`，再次查找 `PATH` 中的 `blender`。

## 二、四条核心命令

在工程根目录执行：

```bash
# 1. 安装 Python (.venv)、Node 依赖并复制本地 Draco 解码器
bash scripts/install.sh

# 2. 启动本地工作台（默认 http://127.0.0.1:8765，仅监听 localhost）
bash scripts/start.sh

# 3. 运行全套验证（前端构建 + Python 单元/集成/Blender/四中只读测试 + Chrome E2E）
bash scripts/test.sh

# 4. 重置示例校园至初始底图（不修改交接包原件）
bash scripts/reset.sh
```

（也可通过 `npm run install:all`、`npm start`、`npm test`、`npm run reset` 调用。）

## 三、快速上手

1. 启动服务后打开：`http://127.0.0.1:8765`
2. 默认加载「示例校园」初始底图（未生成成品网格）。工作台优先展示画布；任务、诊断、历史默认收起。顶部「对象」「属性」可显示或隐藏两侧面板，窄屏以互斥抽屉呈现，Esc 可关闭。
3. **离线结构化回放（无需 API 密钥、零外部计费）**：
   - 点击底部「本地回放」中的「按布局建校」 逐步观察地面、道路、教学楼 A（Blender GLB）与图书馆依次出现。
   - 在三维画布点击选中 **教学楼 A**，可在轨道模式按「拖动建筑」启用 Three.js 地面平移控件；也可点击「东移并开放北廊」，并在右侧「锁定属性」中锁定北侧外廊。纯平移仅更新根节点，不重导 GLB。
   - 点击「修改南窗」 触发教学楼 A 局部 Blender 重导（图书馆资源保持不变）。
   - 点击底部「历史」展开时间轴，再选择任意历史版本 `v0 / v1 ...` 只读预览（视角不重置），或点击对应平移变更旁的 **局部撤销**，验证教学楼 A 回到 `[0, 12, 0]` 且图书馆、12 扇窗与开放外廊锁定均完整保留。
4. **查看 Token 节省、实拍附图与实际发送内容**：
   - 顶部「更多」可切换按需上下文 / 完整上下文；右侧「诊断与上下文」可展开当前上下文预览（未发送），「同机位对照」单独提供本地比较。
   - 底部勾选 `附带视口图` 会先采集当前视口真实 PNG 裁图/全图上传至本地观测接口；**默认零外传图像像素**，DeepSeek 永不发送图像；可选 Gemini 路径仅当项目为合成数据（`provenance="synthetic"`）且用户显式勾选右侧 `允许向外部模型发送合成裁图` 时，才会向外部模型附加真实 PNG 内容块；襄阳四中及私有素材强制禁止外传。
   - 运行 A/B 本地上下文载荷代理对照脚本：`.venv/bin/python scripts/run_ab_benchmark.py`（输出 `evidence/usage.csv` 与 `evidence/ab_summary.json`，真实 API Token 列在无密钥时留空）。
5. **襄阳四中只读兼容案例**：
   - 顶部下拉框切换至 `襄阳四中（只读兼容案例）`，加载只读 `campus_normal.glb` 与 `osmData.json`，可点选明德楼（A5，`1124148387`）与至美楼（A4，`789741119`）核对源 ID、层数与局部 3 邻居上下文。严格只读，不修改原工程任何文件。

## 四、真实模型配置（可选）

运行时模型凭据与开发者工具登录态严格隔离。默认本地回放，无外部计费。需要在线测试时，在本机终端安全配置获授权的密钥（不要发送给聊天或开发 Agent），例如：

```bash
read -rsp "DeepSeek API key: " WORLDFORGE_DEEPSEEK_API_KEY; echo
export WORLDFORGE_DEEPSEEK_API_KEY
export WORLDFORGE_LLM_PROVIDER=deepseek WORLDFORGE_DEEPSEEK_MODEL=deepseek-flash
bash scripts/start.sh
# 结束后 unset WORLDFORGE_DEEPSEEK_API_KEY
```

- DeepSeek 已使用真实在线 API 验证合成场景的 inspect → apply → 模型续接 → Blender GLB 与 WebGL 更新（见 `evidence/online-smoke/summary.json`）。每任务至多 4 次请求、单次 512 输出 Token、不自动重试；不发送图像或私有校园场景。密钥未配置时明确拒绝真实模型模式。
- Gemini SDK 为可选适配器，须显式配置 `WORLDFORGE_GEMINI_API_KEY` 与经提供方核验的 `WORLDFORGE_GEMINI_MODEL`；在线未验收。
- 本软件是独立第三方项目，非 Blender Foundation 官方软件。

- 本地回放模式绝不通过中文关键词伪装自然语言理解，仅执行明确的结构化操作或验收步骤。

## 五、目录结构与交付证据

- `server/`：本地 FastAPI 服务、场景引擎、单写入队列、上下文构建、模型供应商工具编排、襄阳四中只读加载器
- `builders/`：受控 Blender 4.5 后台构件导出脚本与隔离目录验证发布器
- `web/`：Vite + TypeScript + Three.js 中文三维工作台
- `tests/`：Python 单元/集成/负例/竞态/四中只读测试与 Chrome Playwright 端到端测试
- `evidence/`：随源码提交的第三轮验收报告、合成场景实机截图及在线/浏览器测试摘要。运行测试后会生成额外的本地日志和用量表，不默认提交。

- 开源组件及参考出处：`THIRD_PARTY_NOTICES.md`。
