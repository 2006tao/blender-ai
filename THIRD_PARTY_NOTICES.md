# blender-ai 第三方组件与开源参考

核验日期：2026-12-31。参考库均来自官方公开仓库、可核查 Stars ≥ 1,000。不代表上游认可、赞助或官方隶属。

## 本轮实际复用

- Three.js（约 124k Stars）：https://github.com/mrdoob/three.js ，安装版本 0.172.0 (r172)。直接以现有 npm 依赖引入 `three/addons/controls/TransformControls.js`（上游 `examples/jsm/controls/TransformControls.js`）、OrbitControls 与 GLTFLoader。未复制或修改上游源码。产品侧限制地面位移并通过统一场景提交，遵守 MIT 许可证。完整上游许可证如下。

```text
The MIT License

Copyright © 2010-2024 three.js authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.

```

## 已核验的设计参考候选（未复制源码、未引入依赖）

- MCP for Blender（42.7k）：https://github.com/ahujasid/mcp-for-blender ，紧凑场景摘要、多视角观察工具设计。当前 GPL-3.0-or-later（≤2.3.4 MIT），未混入 GPL 代码。
- COLMAP（13.6k）：https://github.com/colmap/colmap ，BSD-3-Clause；相机位姿与多视角重建，未引入或执行。
- OpenUSD（7.8k）：https://github.com/PixarAnimationStudios/OpenUSD ，分层场景表达与覆盖思想，未引入。
- BlenderGIS（10k）：https://github.com/domlysz/BlenderGIS ，地理坐标与场景数据转换思想，未引入。
- OpenDroneMap（6.7k）：https://github.com/OpenDroneMap/ODM ，AGPL-3.0；航拍数据流参考，未引入。
- IfcOpenShell（3.2k）：https://github.com/IfcOpenShell/IfcOpenShell ，建筑语义结构参考，未引入。

需复用新代码时，先固定具体版本和核验文件许可，保留版权和适用声明。
