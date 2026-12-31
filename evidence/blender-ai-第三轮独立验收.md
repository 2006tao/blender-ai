# blender-ai v0.1（原 WorldForge）第三轮独立验收

2026-12-31 08:11，北京时间

## 交付

- 工程保留在原独立路径 `/home/tmz/Documents/Codex/2026-12-31/worldforge`，显示名、网页标题、README 更新为 blender-ai。未移动目录、未修改原校园工程。
- 本机工作台已重新启动，`http://127.0.0.1:8765` 健康检查正常；默认离线回放，不持久化或注入测试密钥。需要在线使用时遵循 README 本机隐藏录入授权密钥。
- Astra High 做设计规划、Gemini Neon High 实现主要代码。后者在 UI 收尾阶段因网络 TLS 错误中断，停止重试；由独立验收方补齐必要前端接线、品牌与说明，检验现有结果。
- 只复用核实 1k+ Stars 的开源参考；本轮实际用 Three.js 0.172.0 官方 TransformControls（MIT），未复制限制性许可证代码，见 THIRD_PARTY_NOTICES.md。

## 真实 DeepSeek 在线端到端

逐步通过真实页面自然语言输入（无预置 ops、无模拟供应商）：

1. 本地准备两栋合成建筑，教学楼 A 南墙 10 窗/层，北廊锁定。
2. DeepSeek Flash 实际收到文本，发出 inspect、apply、view 工具调用，最终续接文本确认；4 次实际 API 请求，模型等待累计约 3.80 秒，未发送图像像素。
3. Blender 实际生成新 GLB：glb_teach-a_f7ecb1646c242983.glb → glb_teach-a_2f556c5076f21a5a.glb；南墙每层 10→11，图书馆 GLB 哈希保持 glb_lib-b_41d135eb92db9cb6.glb，北廊锁定保留。
4. 版本 2→3；浏览器真实绘制 v3，观察到 7 个新渲染帧，页面无 JS 异常。
5. 模型最终回复中的窗数、版本、锁定与实际状态一致。模型额外声称生成同机位对比图，但 view 实际仅返回本地观察引用和未配准合成参考图，并非模型亲眼查看图像；已补充明确的工具反馈与系统指令限制误报，仅完成离线回归，未再消耗在线额度。

本次仅测试一个用户授权合成场景；不做付费 Token A/B，不代表真实项目或图像理解已验收。DeepSeek 仅文本且拒绝非合成场景。临时在线服务已经停止，暂存密钥已删除，建议用户轮换曾在对话中分享的密钥。

## 开源控件真实拖动

从浏览器选中教学楼后启用官方 Three.js TransformControls，实际鼠标拖红色轴，教学楼位置从 [0,12,0] 变为 [7.5,12,0]，提交 v3。教学楼和图书馆 GLB 均不重导，历史预览中控件解绑且发送按钮禁用。768×700 窗口属性抽屉实际可打开。没有引入新的大型库。

## 独立复测

- 全套 `scripts/test.sh` 成功，12/12 Python 测试 + Chrome 端到端通过；后续新增视图真实性提示后 12/12 Python 再通过。
- 软件 WebGL 1440×900，热身后 20 次纯移动：受理 P95 180.3 ms（≤300），事件至实际绘制 P95 109.8 ms（≤200）。不代表 RTX 3080 硬件测试。
- 原襄阳四中只读导入 46 个建筑 ID / 36 映射 / 10 未映射 / 0 歧义；HEAD 与初始 git status 一致。原工程未推送、未改写。

证据：`evidence/online-smoke/{before.png,after.png,summary.json}`；`evidence/gizmo-smoke/summary.json`；`evidence/e2e_summary_blender_ai_independent.json`；`THIRD_PARTY_NOTICES.md`。

## 仍待打磨（如实区分）

- UI 画布、窄窗抽屉、真实状态、选中对象和平移交互已改善，响应式仍可进一步减少顶部横向滚动与日志、时间轴占用；首次体验、证据管理尚未达到完整 Astra 设计。
- 实景照片与视频绑定建筑部件的证据工作流、自动对照并定位真实差异、图片 VLM 在线验证未实现完整闭环。现阶段四中仅为只读导入，不能声称真实校园建模完全自动化。
- Token API A/B、大场景长时间运行、RTX 3080 硬件、真实模型高并发专项按用户决定延期；不开发独立 Benchmark。
