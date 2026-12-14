# 中冶赛迪 · ROI 视频渲染台（免安装）

一个文件夹装完：**模型、ROI 配置、判位脚本、网页界面、启动器全在里面**。
换台机器、拷走整个文件夹就能用，不再依赖外面的工程目录。

---

## 一、怎么用

### 方式 A（推荐，一步到位）

双击文件夹里的 **`① 点我启动.cmd`**

- 会弹出一个黑色命令行窗口 —— 那就是推理引擎，**别关**，关了服务就停。
- 浏览器会自动打开渲染台。
- 已经有一个引擎在跑时，再双击它只会把页面打开，不会起第二个。

### 方式 B（先看页面）

双击 **`打开渲染台.html`**

- 引擎已经跑着 → 2 秒后自动进主界面。
- 引擎没跑 → 页面会告诉你怎么起，并每 2 秒自己重试；你双击 `① 点我启动.cmd` 后它会自动跳进去。

> 浏览器（Chrome / Edge）不允许网页直接启动本机程序，所以推理引擎必须由那个 `.cmd` 启动一次。
> 引擎起来后，两个入口都直达同一个界面。

### 渲染三步

1. **选视频**：拖进网页，或把视频丢进 `videos\` 目录（刷新页面后出现在下拉框）。
2. **选品牌**：建邦 / 镔鑫。
3. **选 ROI 配置** → 选模型 → 「开始渲染」。

---

## 二、目录里都是什么

```
中冶赛迪-ROI渲染台\
├─ ① 点我启动.cmd          ← 双击这个启动引擎（GBK 编码，别用记事本另存为 UTF-8）
├─ 打开渲染台.html          ← 引导页：引擎就绪就自动进主界面
├─ server.py               ← 本地服务（只用标准库，端口 8765）
├─ runner.py               ← 渲染执行器：把两支现场脚本的推理+判位跑起来
├─ index.html              ← 渲染台界面
├─ pipelines\
│   ├─ jianbang\batch_render.py     ← 建邦判位脚本（原样收录，未改动）
│   └─ binxin\pushsteel_mvp.py      ← 镔鑫判位脚本（原样收录，未改动）
├─ models\
│   ├─ jianbang\2lianzhu.onnx / 3lianzhu.onnx
│   └─ binxin\bx_steelSeg_input_704_260818.onnx
├─ configs\                ← ROI JSON 库（建邦 4 套 / 镔鑫 15 套随包预置）
│   ├─ jianbang\  2_left 2_right 3_left 3_right
│   ├─ binxin\    2qh/2sg/2tg/3qh/3tg/5qh/5sg/5tg × left/right
│   └─ _history\   ← 每次覆盖/删除前的自动备份
├─ uploads\                ← 网页里上传的视频
├─ videos\                 ← 你手工丢进来的视频（可选）
└─ outputs\<作业号>\        ← 渲染产物
```

---

## 三、两个品牌的口径

| | 建邦 | 镔鑫 |
|---|---|---|
| 到场事件 | `PUSH_STEEL` / `PUSH_CLEARED` | `ARRIVED` / `LEFT` |
| 关键参数名 | `confidence_threshold`、`overlap_ratio_threshold`、`place_count_threshold` | `conf`、`overlap_ratio`、`m_in_place_count_th` |
| 输入尺寸 | 704×704 | 704×704 |
| 位姿几何 | 折线 + 到位线 | bbox 矩形 |

参数**全部从所选 ROI JSON 里读**，网页上改不了也不需要改 —— 想调阈值就改 JSON 再上传覆盖。

---

## 四、ROI 配置（JSON）怎么更新

- 「上传 JSON」= 覆盖同名配置，旧文件自动备份进 `configs\_history\`。
- 「查看 / 编辑」= 网页里直接改，保存时同样留备份。
- 「下载」= 取回当前生效的这份。
- 「删除」= 移到 `_history\`，不是真删。
- 上传时会校验：必须是合法 JSON、且含 `roi_N` 多边形，否则拒收并提示原因。

换成另一台机位的配置时注意看网页上的 **`ROI 画幅`** 标签：
它和视频分辨率差太多会弹黄字警告（假到位的典型原因），确认机位后再跑。

---

## 五、产物

`outputs\<作业号>\` 里：

| 文件 | 内容 |
|---|---|
| `annotated.mp4` | 标注视频（原分辨率） |
| `preview.webm` | 网页可边下边播的预览（VP8，约 12fps，可关掉） |
| `events.json` | 事件清单 |
| `frames.jsonl` | 逐帧证据（每帧 ROI 重叠率、候选数、是否到位） |
| `summary.json` | 帧数、耗时、fps、事件数 |
| `render.log` | 引擎原始日志 |

历史作业在网页里能直接翻回来重看。

---

## 六、常见问题

**Q：黑窗口一闪就没了？**
没装 Python 或没加到 PATH。装 Python 3.10+，安装时勾 `Add Python to PATH`。

**Q：提示端口 8765 被占用？**
已经有一个引擎在跑（双击 cmd 会自动识别并只开页面）。要重启就先关掉那个黑窗口。

**Q：为什么不用 GPU？**
界面右上角会显示 `GPU Tensorrt / CUDA` 或 `CPU`。显示 CPU 说明这台机器的 onnxruntime 没装 GPU 版，速度会慢很多，但结果口径一致。

**Q：视频下半截是黑的？**
渲染时只跑 ROI 裁剪区，底部画布是补黑的，不影响事件。

**Q：能拷到别的电脑吗？**
整个文件夹拷走即可。目标机需要：Python 3.10+、`pip install opencv-python numpy onnxruntime`（要 GPU 就装 `onnxruntime-gpu` 并配好 CUDA/TensorRT）。
