# 像素重排 · Day-5 MVP 开发文档

> 目标读者：Trae / Cursor 等 AI IDE 的 Builder 模式，以及写代码的人。
> 前置：Day-1 ~ Day-4 均已通过验收（`rank_assignment`、`swap_assignment`（含 numba 引擎）、`build_weights`、每图裁切、`anim.render_*_gif` 可用；128×128 一次搜索 1–4 s）。
> 用法：与前面文档并列放在 `docs/mvp-day5.md`，`AGENTS.md` 追加第 12 节条目。
> 核心约束不变：`assignment` 仍是唯一算法契约；代价函数、权重公式、窗口衰减、终止判据、`on_gen` 语义、`io.py`、`weights.py`、`fast.py` 的 PRNG 全部不动。**GUI 层不许出现一行算法。**

---

## 1. Day-4 留下的状态与 Day-5 的动机

Day-4 之后，这个项目已经有了全部"里子"：排序映射（Day-1）、2-opt 交换搜索（Day-2）、自动权重与构图（Day-3）、秒级提速 + 两套动画（Day-4）。但它仍然只有一条命令行。

而用户最初说的是"**做一个本地的小软件**，在本地展现图片的变换过程"。Day-1 把 GUI 列进"不做"，理由只有一个：当时 128×128 一次要 5–15 分钟，窗口只能干等，GUI 没有意义。Day-4 把一次运行压到 1–4 秒之后，这个理由消失了：

- 拖进两张图 → 拖滑块调 `P` / `strength` / 裁切 → 几秒出脸 → 当场播放过程回放和飞行插值；
- 参数改一下马上能重跑，"调参"从等 10 分钟变成等 3 秒。

Day-5 就做这一件事：**用 PySide6 把 Day-1~4 的整套流程包成本地桌面软件**。

> 一句话原则：**GUI 是外壳，不是新算法。** 它只负责"收集参数 → 调已有函数 → 显示结果"，同一组参数在 GUI 和 CLI 里出来的 `assignment` 必须逐位相同。

---

## 2. Day-5 范围

### 必做

1. **`fast.py` 内核加 `nogil=True`**（一行改动）：`@njit(cache=True, nogil=True)`。否则后台线程跑搜索时 GIL 不释放，界面照样卡。另加 `fast.warmup()` 在启动时提前触发编译。
2. **`anim.py` 抽两个纯取帧函数**：`process_frames(...)`、`fly_frames(...)`；Day-4 的 `render_*_gif` 改为调用它们再保存（行为不变，Day-4 的 8.5 验收仍绿）。GUI 播放直接消费这两个函数，不重复实现插值。
3. **`mapping.total_cost(source, target, assignment, *, weights=None, proximity=13) -> int`**：向量化 int64 总代价，与标量 `cost()` 同式，供状态栏显示。
4. **`src/ppm/gui/` 包**（PySide6）：
   - `app.py`：`QApplication` 入口、`main()`、启动期 warmup；
   - `main_window.py`：主窗口布局、参数面板、图像加载与裁切预览、状态机；
   - `worker.py`：`SearchWorker(QThread)` + 信号 + 取消 + 预览节流；
   - `canvas.py`：`Canvas(QWidget)` 像素画布（最近邻放大，不糊）+ `to_qimage` 转换 + 播放定时器。
5. **图像准备与 CLI 完全同链路**：`io.crop_square`（每图独立 x/y/zoom）→ `io.resize(side)` → `weights.build_weights`（或 uniform / 文件）。
6. **两种回放**：过程回放（消费 `snapshots`）/ 飞行插值（消费 `fly_frames`），带 播放/暂停、帧滑杆、fps 调节、循环。
7. **导出**：结果 PNG、`fly.gif`、`process.gif`、运行记录 `run.json`（参数 + 指标 + 版本）。
8. **入口**：`python -m ppm.gui`；`pyproject.toml` 增加可选依赖 `gui = ["PySide6>=6.6"]` 与脚本 `ppm-gui = "ppm.gui.app:main"`；`requirements.txt` 追加 `PySide6>=6.6`。
9. 验收：第 10 节全部通过（含 offscreen 无头测试和 GUI/CLI 逐位对拍）。

### 明确不做

- ❌ 任何算法逻辑进 GUI 层（cost、衰减、PRNG、权重公式、位移计算）——发现即打回
- ❌ MP4 编码 / ffmpeg / imageio（仍只出 GIF + PNG）
- ❌ 批量队列、多窗口多文档、账号/云/网络
- ❌ PyInstaller 打包 exe（Day-7 可选）
- ❌ 换 GUI 框架（只用 PySide6；不引入 tkinter / pygame / Tauri）
- ❌ 改动 `swap_assignment` 的参数语义、`assignment` 契约、PRNG、代价公式

### 可选（不阻塞验收）

- `QSettings` 记住上次目录与上次参数
- "复制为命令行"按钮：按当前控件拼出等价 CLI 命令（写报告和复现很有用）
- 拖放图片文件到窗口（`setAcceptDrops(True)`）
- 结果画布上叠加显隐"位移矢量"（只做可视化，不改数据）

---

## 3. 架构与规范（逐字实现）

### 3.1 分层与铁律

```
┌────────────────────────── src/ppm/gui/ ──────────────────────────┐
│  main_window.py   控件状态、图像加载/预览、结果展示、导出          │
│  worker.py        QThread：调 weights/swap_assignment，发信号      │
│  canvas.py        ndarray → QImage/QPixmap，播放定时器             │
└───────────────┬──────────────────────────────────────────────────┘
                │ 只允许向下调用（不得反向 import gui）
┌───────────────▼──────────────────────────────────────────────────┐
│ io.py   weights.py   mapping.py   fast.py   anim.py   （Day1–4）  │
└──────────────────────────────────────────────────────────────────┘
```

**铁律**（验收时用 grep 判定，见 10.2）：

1. `gui/` 只能 `from .. import io, weights, mapping, fast, anim` 和标准库 + PySide6 + numpy；禁止自己实现任何公式。
2. `gui/` 里不得出现：`0.99`、`splitmix`、`np.random`、`default_rng`、`0x9E3779B9`、代价函数表达式。
3. `swap_assignment` 只允许在 `worker.py` 的 `SearchWorker.run()` 里被调用；主线程不许调。
4. `gui/` 不改任何 Day1–4 已有函数的签名（只允许 2 处加法：`nogil=True`、`anim` 抽帧函数）。

### 3.2 线程模型

**信号定义（`worker.py` 顶层）**：

```python
class SearchCancelled(Exception):
    """仅用于从 on_gen 回调里中止 swap_assignment；不对外暴露。"""

class SearchWorker(QThread):
    progressed = Signal(int, int, int, float)    # gen, max_dist(镜像), swapped, elapsed_s
    preview    = Signal(object)                  # np.ndarray (side, side, 3) uint8，已 copy
    done       = Signal(object, object, dict)    # assignment(np.int32), snapshots(list), meta
    cancelled  = Signal(object, dict)            # partial_assignment, meta
    failed     = Signal(str)                     # 给人看的错误信息
```

**`run()` 的流程（照抄）**：

```python
def run(self):
    p = self.p
    side, n = p["side"], p["side"] * p["side"]
    t0 = time.perf_counter()
    snaps = [np.arange(n, dtype=np.int32)]          # gen 0：初始置换
    md = side                                       # max_dist 的显示用镜像
    state = {"gen": 0}
    stride = p.get("preview_stride", 4)

    def on_gen(gen, arr, swapped):
        self._last_a = arr                          # 活引用：取消时靠它拿回部分结果
        state["gen"] = gen
        if self._abort:
            raise SearchCancelled()
        if len(snaps) < p["max_snapshots"]:
            snaps.append(arr.copy())
        if gen % stride == 0:
            img = self.src.reshape(-1, 3)[arr].reshape(side, side, 3).copy()
            self.preview.emit(img)
            self.progressed.emit(gen, int(md), int(swapped), time.perf_counter() - t0)
        # 镜像衰减，顺序与 mapping 内部一致：先判/发，再衰减
        md = max(2, int(md * 0.99))

    try:
        a = swap_assignment(self.src, self.tgt,
                            proximity=p["proximity"], weights=self.w,
                            seed=p["seed"], engine=p["engine"], on_gen=on_gen)
    except SearchCancelled:
        self.cancelled.emit(self._last_a.copy(), {"gens": state["gen"], "elapsed": ...})
        return
    except Exception as e:                          # noqa
        self.failed.emit(f"{type(e).__name__}: {e}")
        return

    meta = build_meta(src=self.src, tgt=self.tgt, a=a, w=self.w, p=p,
                      gens=state["gen"], elapsed=time.perf_counter() - t0)
    self.done.emit(a, snaps, meta)
```

要点：

- **取消**：`on_gen` 里检查 `self._abort` 并 `raise SearchCancelled()`，异常穿出 `swap_assignment` 被 `run()` 捕获。`self._last_a` 是活缓冲区引用，异常后仍指向那个数组 → 取消也能出"跑到一半的结果"。取消**只在代与代之间生效**（128 一代内核 1–10 ms，感知是即时的）；不要把中止检查塞进 numba 内核。
- **预览节流**：每 `preview_stride=4` 代才发一次缩略图 + 进度信号；345 代 → 约 86 次更新，每次转换 < 5 ms。`premax` 不可省：`arr` 是活数组，发出去必须 `.copy()`，否则 UI 拿到的是下一刻已经被改掉的数据。
- **进度百分比**：`pct = min(99, gen / expected_gens(side) * 100)`，其中 `expected_gens(side) = ceil(log(4/side)/log(0.99))`（128 → 345）。这只是估计，真值由 `swapped<10` 决定，跑完置 100。
- **`nogil=True`**：numba 内核默认不释放 GIL。`@njit(cache=True, nogil=True)` 后，每代内核执行期间主线程可以正常重绘——这是"运行时窗口还能拖动"的唯一依据。外层 Python（每代一次回调）短暂持 GIL，可忽略。
- **py 引擎兜底**：`engine="py"` 时内核是纯 Python，释放不了 GIL；CPython 每 5 ms 会切换线程，所以界面仍能刷新但明显卡顿。选中 `py` 时在状态栏给提示："纯 Python 引擎较慢且可能卡顿，建议 side ≤ 64 或安装 numba"。
- **首次编译**：`app.py` 启动后调用 `fast.warmup()`（用 side=8 的假数据跑一次 `swap_generation`，`proposals=1`），把 1–3 s 的 JIT 编译挪到启动阶段，并在状态栏显示"正在预热内核… / 就绪"。
- **重复运行 / 关窗**：`closeEvent` 里 `worker.cancel(); worker.wait(3000)`；运行中禁用"运行"按钮，只留"取消"。

### 3.3 图像准备（与 CLI 同一条链）

主线程负责（都在毫秒级，不需要线程）：

1. 用户选图（`QFileDialog.getOpenFileName`，过滤 `*.png *.jpg *.jpeg *.bmp *.webp`）→ `io.load_rgb(path)` → 存原始数组 `raw_src` / `raw_tgt`（只存一份）。
2. 左侧预览：`io.resize(io.crop_square(raw, x, y, zoom), 256)` → 显示（裁切滑块变化时用 80 ms 的 `QTimer` 去抖后刷新）。
3. 点"运行"时，把裁切后的图缩到 `side`：`src = io.resize(io.crop_square(raw_src, sx, sy, sz), side)`，`tgt` 同理 —— **与 CLI 的 `--source-crop-* / --target-crop-* → resize` 顺序完全相同**。
4. 权重：`weights="auto"` → `weights.build_weights(tgt, strength=p["strength"], w_min=p["w_min"])`；`uniform` → `np.full(n, 255, np.int64)`；`file` → `weights.load_weights(path, side)`。
5. 把 `src, tgt, w, params` 交给 `SearchWorker`，`start()`。

注意：任何参数（side / crop / strength）变化后，`w` 和 `src/tgt` 必须在**运行前**重新构建，不允许复用上一次的缓存（`side` 变而权重是旧 side 的，是典型崩溃点）。

### 3.4 画布与播放（`canvas.py`）

**ndarray → QImage 的三个坑（照抄）**：

```python
def to_qimage(arr: np.ndarray) -> QImage:
    a = np.ascontiguousarray(arr)                    # ① 必须连续内存
    h, w, _ = a.shape
    img = QImage(a.data, w, h, 3 * w, QImage.Format.Format_RGB888)   # ② stride = 3*w
    return img.copy()                                # ③ copy 脱离 numpy 缓冲，否则悬空
```

**画布 `Canvas(QWidget)`**：

- 存 `self._img: QImage | None`，`set_frame(arr)` 里 `self._img = to_qimage(arr); self.update()`。
- `paintEvent`：`QPainter(self)`，**不要** `setRenderHint(SmoothPixmapTransform)`（保持最近邻 → 像素块清晰），把 `_img` 画进等比居中的 `QRect`（信件框，黑底填充其余区域）。
- 空状态：画一行灰字"请选择源图和目标图"。

**播放**：

- `QTimer`，间隔 `1000 // fps` ms；每次 tick `idx = (idx + 1) % len(frames)`，`set_frame(frames[idx])`，同步更新帧滑杆（`blockSignals` 防回环）。
- 两种模式共用一段逻辑，只是 `frames` 来源不同：
  - **过程回放**：`frames = anim.process_frames(src, snapshots, frames=60)`；
  - **飞行插值**：`frames = anim.fly_frames(src, a, frames=90)`。
- 帧列表在 `done` 信号后一次性预算好（90 帧 × 128×128×3 ≈ 4.4 MB），切换模式时现算（< 0.3 s）。
- 搜索阶段（SEARCHING）：`preview` 信号直接 `set_frame` 到画布，不经过定时器，形成"边算边长出来"的直播效果。
- 播放 fps 控件：1–60，默认随模式（过程 12 / 飞行 20）；帧滑杆拖动时暂停定时器、松手不自动恢复（用户点播放才继续）。

### 3.5 导出与运行记录

| 按钮 | 行为 |
|---|---|
| 导出结果 PNG | `result = mapping.apply_assignment(src, a)`（side×side）→ `io.save_rgb(result, path)`；可选"×4 放大"复选框：`anim.upsample_nearest(result, 4)` 再存 |
| 导出过程 GIF | `anim.render_process_gif(src, snapshots, "process.gif", frames=60, fps=12, scale=4)` |
| 导出飞行动画 GIF | `anim.render_fly_gif(src, a, "fly.gif", frames=90, fps=20, scale=4)` |
| 导出运行记录 | 写 `run.json`（见下） |

`run.json` 字段（写成扁平 dict，方便以后 `experiments/` 汇总）：

```json
{
  "side": 128, "proximity": 13, "weights_mode": "auto", "weight_strength": 0.8,
  "weight_min": 64, "seed": 0, "engine": "numba",
  "source_crop": [0.0, 0.0, 1.0], "target_crop": [0.0, 0.0, 1.0],
  "gens": 345, "elapsed_s": 2.81, "final_cost": 3204000000,
  "mean_displacement": 5.37, "frac_w_ge_200": 0.31,
  "source_path": "...", "target_path": "...", "out_dir": "..."
}
```

`final_cost` 来自 `mapping.total_cost(...)`；`mean_displacement = mean(sqrt((x_t−x_s)² + (y_t−y_s)²))`（纯统计，允许写在 `worker.py` 的 `build_meta` 里，它不属于算法热路径）。

### 3.6 状态机

```
IDLE ──点运行──▶ SEARCHING ──done──▶ DONE ──改参数──▶ IDLE
                   │  ├─cancelled──▶ CANCELLED ──▶ IDLE
                   │  └─failed─────▶ IDLE（弹 QMessageBox）
                   ▼
              导出/播放仅在 DONE 或 CANCELLED 可用
```

- SEARCHING：参数控件、运行按钮禁用；取消按钮可用；状态栏显示 `gen=120  max_dist=38  cost=…  elapsed=1.2s` + QProgressBar。
- DONE：显示耗时/代数/最终代价；画布切到结果图；播放按钮可用。
- CANCELLED：画布显示部分结果；**禁用导出 GIF**（快照不完整），允许导出 PNG 与 run.json。
- FAILED：`QMessageBox.critical`，回到 IDLE，**不留半死线程**。

---

## 4. 接口契约（Day-5 新增 / 改动）

```python
# src/ppm/fast.py   ← 一行改动 + 一个新增
@njit(cache=True, nogil=True)
def swap_generation(...): ...                      # 签名、语义、返回完全不变

def warmup() -> None: ...                          # 用 side=8 假数据跑一次内核（proposals=1），触发 JIT 编译

# src/ppm/mapping.py   ← 新增一个纯函数，不动已有函数
def total_cost(source, target, assignment, *, weights=None, proximity=13) -> int:
    """向量化 int64 总代价；与 cost() 标量版同式同值（验收 10.1 要对拍）。
       weights=None 视为全 255。"""

# src/ppm/anim.py   ← 抽出两个纯取帧函数，render_*_gif 改为调用它们（行为不变）
def process_frames(source, snapshots, *, frames=60) -> list[np.ndarray]:
    """返回已抽样、未放大的 (side, side, 3) uint8 帧列表；含首尾；与 Day-4 的抽样规则一致。"""

def fly_frames(source, assignment, *, frames=90, supersample=1) -> list[np.ndarray]:
    """返回 (side, side, 3) uint8 帧列表；第 0 帧 == source，末帧 == apply_assignment(source, assignment)。"""

# src/ppm/gui/   ← 新包（接口级契约）
class Canvas(QWidget):
    def set_frame(self, arr: np.ndarray) -> None: ...
    def clear(self) -> None: ...

class SearchWorker(QThread):
    progressed = Signal(int, int, int, float)
    preview    = Signal(object)
    done       = Signal(object, object, dict)
    cancelled  = Signal(object, dict)
    failed     = Signal(str)
    def __init__(self, src, tgt, weights, params: dict, parent=None): ...
    def cancel(self) -> None: ...
    def run(self) -> None: ...

class MainWindow(QMainWindow):
    def run_sync(self) -> dict: ...
        """测试专用：跳过线程、同步跑完当前参数，返回 meta；完成后 self.result/a/snapshots 与线程路径一致。"""
    def set_raw(self, raw_src: np.ndarray, raw_tgt: np.ndarray) -> None: ...
        """测试专用：直接注入已读好的原始图像数组，等价于选好两张图。"""
    def set_params(self, **kw) -> None: ...
        """测试专用：把控件设成指定参数（side / proximity / weights_mode / seed / engine / crop…）。"""

def main() -> int: ...                              # app.py 入口
```

**不变的东西**：`swap_assignment` 签名（Day-4 版）、`on_gen` 语义（每代结束、终止判据之前、gen 1-based、活数组）、`assignment` 方向 `a[t]=s`、`build_weights` 默认值、`apply_assignment`、`io.*`、`fast.splitmix64`、CLI 全部参数。

---

## 5. 文件结构（Day-5 结束后）

```
pixel-permute/
├─ AGENTS.md                      # 追加第 13 节
├─ README.md                      # 加 GUI 启动方式与截图
├─ pyproject.toml                 # [project.optional-dependencies] gui = ["PySide6>=6.6"]
├─ requirements.txt               # 追加 PySide6>=6.6
├─ src/ppm/
│  ├─ __init__.py  io.py  color.py  mapping.py  weights.py  fast.py  anim.py  cli.py
│  └─ gui/
│     ├─ __init__.py
│     ├─ app.py                   # QApplication、warmup、main()
│     ├─ main_window.py           # 布局、参数面板、裁剪预览、状态机、导出
│     ├─ worker.py                # SearchCancelled、SearchWorker、build_meta
│     └─ canvas.py                # to_qimage、Canvas
├─ tests/
│  ├─ test_mapping.py  test_swap.py  test_weights.py  test_anim.py   # 既有
│  ├─ test_gui_core.py            # offscreen：GUI/CLI 对拍、total_cost 对拍、nogil、取消、导出
│  └─ conftest.py                 # 顶部 os.environ["QT_QPA_PLATFORM"] = "offscreen"
└─ out/
```

---

## 6. 窗口与控件规格

### 6.1 布局（`QSplitter(Horizontal)` 三栏，窗口默认 1280×800，最小 1024×640）

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ 文件  帮助                                                                    │
├──────────────────┬──────────────────────────────────┬────────────────────────┤
│ [源图] 选择/拖入  │                                  │ 参数                   │
│ ┌──────────────┐ │                                  │  边长  [128 ▾]         │
│ │ 源图预览 256² │ │           画布 Canvas            │  P     [—●———] 13      │
│ └──────────────┘ │        (结果 / 直播 / 回放)       │  权重  [auto ▾]        │
│  x ─●──  y ─●──  │                                  │  strength [—●—] 0.80   │
│  zoom ─●──       │                                  │  最小权重 [ 64 ]       │
│                  │                                  │  seed  [ 0 ]           │
│ [目标图] 选择/拖入│                                  │  引擎  [auto ▾]        │
│ ┌──────────────┐ │                                  │  ─────────────         │
│ │ 目标图预览    │ │                                  │  [ ▶ 播放 ] [ 运行 ]   │
│ └──────────────┘ │  ◀ ▶  [过程回放 ▾] fps[12] [■]    │  [ 取消 ]              │
│  x ─●──  y ─●──  │  帧 ──────●──────  12 / 60        │  ─────────────         │
│  zoom ─●──       │                                  │  [导出 PNG][导出 GIF]  │
│                  │                                  │  [导出记录 run.json]   │
├──────────────────┴──────────────────────────────────┴────────────────────────┤
│ 状态：gen=120  max_dist=38  cost=…  elapsed=1.2s      [████████░░░ 42%]      │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 6.2 控件 → 参数 → CLI 对照表（默认值必须与 CLI 一致）

| 控件 | Qt 类型 | 范围 / 步长 | 默认 | 对应 CLI 参数 |
|---|---|---|---|---|
| 源图 / 目标图 | `QPushButton` + `QLabel`（可拖放） | — | — | `-s` / `-t` |
| 源图裁切 x / y | `QSlider` | −1.0 ~ 1.0，步 0.05 | 0 / 0 | `--source-crop-x/y` |
| 源图 zoom | `QSlider` | 1.0 ~ 3.0，步 0.05 | 1.0 | `--source-zoom` |
| 目标图裁切 x / y / zoom | 同上 | 同上 | 0 / 0 / 1.0 | `--target-crop-x/y --target-zoom` |
| 边长 side | `QComboBox`（可编辑） | 32 / 64 / 128 / 256 | 128 | `--side` |
| P | `QSlider` | 5 ~ 40，步 1 | 13 | `--proximity` |
| 权重模式 | `QComboBox` | auto / uniform / file | auto | `--weights` |
| strength | `QDoubleSpinBox` | 0 ~ 1，步 0.05 | 0.80 | `--weight-strength` |
| 最小权重 | `QSpinBox` | 1 ~ 254 | 64 | `--weight-min` |
| weights 文件 | 按钮（仅 file 可见） | — | — | `--weights-file` |
| seed | `QSpinBox` | 0 ~ 2³¹−1 | 0 | `--seed` |
| 引擎 | `QComboBox` | auto / numba / py | auto | `--engine` |
| 播放模式 | `QComboBox` | 过程回放 / 飞行插值 | 过程回放 | `--anim` |
| 播放 fps | `QSpinBox` | 1 ~ 60 | 过程 12 / 飞行 20 | `--anim-fps` |
| 帧滑杆 | `QSlider` | 0 ~ len(frames)−1 | 0 | — |
| 结果放大导出 ×4 | `QCheckBox` | — | 关 | — |

> 若 CLI 还没有 `--proximity` / `--seed` 两个开关（Day-2 的 `swap_assignment` 一直有这两个参数，但 CLI 未必暴露），Day-5 顺手在 `cli.py` 补上，默认值与上表相同——**这是唯一允许的 CLI 改动**。

### 6.3 交互细则

- 未同时选好源图/目标图时，"运行"禁用。
- `side` 改变时：清空已缓存的 `tl` 目标预览与权重，下次运行重建。
- 运行中改任何控件：允许改（不影响当前 worker，因为参数在启动时已快照进 `params` dict），但"运行"要等当前结束。
- 双击画布：在"适应窗口"与"1:1 像素"之间切换（可选）。

---

## 7. 数值、内存与线程边界

| 项 | 值 |
|---|---|
| 代价 / 权重 / 距离 | 与 Day-1~4 完全一致（公式、int64、上下限都没动） |
| `total_cost` 溢出 | 与标量同式 int64；上限 ≈ 2.88×10¹⁵，安全 |
| 快照内存 | 默认 `max_snapshots=1000`；128×128、345 代 ≈ 22.7 MB |
| 预览帧拷贝 | 每次 `preview` 发射 1 张 `side×side×3`（128 → 49 KB），约 86 次 → < 5 MB，全部瞬时释放 |
| 帧列表内存 | 飞行 90 帧 128² ≈ 4.4 MB；过程 60 帧 ≈ 2.9 MB；画布放大在 `paintEvent` 里做，不预存 512² |
| Qt 对象线程归属 | `SearchWorker` 的信号连接到 `MainWindow` 的槽（默认 `QueuedConnection`）→ 槽在主线程执行，**槽里不许再碰 worker 内部数组**（已 copy） |
| 数值线程安全 | `nogil=True` 只影响 GIL，不影响确定性：同 seed 同 engine → 与 CLI 逐位相同（10.1 强制测） |

---

## 8. 失败模式与排查表

| 现象 | 原因 | 处理 |
|---|---|---|
| 点运行后窗口完全卡死 | 内核没加 `nogil=True`；或主线程直接调了 `swap_assignment` | 内核加 `nogil=True`；只允许 `SearchWorker.run()` 调 |
| 预览图花屏 / 颜色错位 | `QImage` 的 stride 传错（应 `3*width`）、数组不连续、没 `.copy()` | 按 3.4 的 `to_qimage` 照抄；`ascontiguousarray` + `img.copy()` |
| 放大后像素发糊 | `QPainter` 开了 `SmoothPixmapTransform` | 不开该 hint，默认最近邻 |
| 预览显示的是上一帧 / 闪烁 | `preview.emit(arr)` 发的是活数组没 copy | `arr.copy()`（或 `src.flat[arr].reshape(...).copy()`） |
| 运行到一半崩溃：weight shape 不对 | 改了 `side` 但权重还是旧 side 的缓存 | 运行前现算 `w`；`side` 变化清缓存 |
| 第二次点运行直接闪退 | 上一个 `QThread` 还没结束就被复用/销毁 | SEARCHING 禁用运行；`closeEvent` 里 `cancel(); wait(3000)` |
| 取消后要等很久 | 取消只在代与代之间检查 | 属预期；128 一代 1~10 ms，感知即时；不要往 numba 内核里塞检查 |
| 首次运行卡 1–3 秒 | numba JIT 编译 | 启动时 `fast.warmup()`，状态栏显示"预热内核" |
| GUI 结果与 CLI 不一样 | 默认参数不一致（init / seed / weights / crop 顺序）；或 GUI 改了 RNG | 10.1 对拍测试兜底；检查 crop→resize→weights 的顺序 |
| 选 `py` 引擎后界面很卡 | 纯 Python 无法释放 GIL | 状态栏警告；建议 side ≤ 64 或装 numba |
| `failed` 信号后线程还在跑 | `run()` 里异常没包在 try 里 | 整个 `run()` 用 try/except 包住，异常一律 `failed.emit(str(e))` |
| 退出程序时终端报 `QThread: destroyed while running` | 关窗没 wait | `closeEvent` 里 cancel + wait |

---

## 9. 性能预算

| 项 | 预算 |
|---|---|
| 冷启动（含 PySide6 import + warmup） | < 3 s（warmup ≤ 1 s，仅首次） |
| 选图 / 拖动裁切滑块刷新预览 | < 100 ms（80 ms 去抖） |
| 128×128 搜索（numba，后台线程） | 1–4 s（与 Day-4 相同，不因 GUI 变慢） |
| 单次 preview 转换 + 重绘 | < 5 ms；节流后总开销 < 0.5 s |
| 生成播放帧列表（process 60 / fly 90） | 各 < 0.3 s |
| 128 端到端（选好图到可播放） | < 10 s |
| 常驻内存峰值 | < 300 MB（含 Qt 与快照） |

---

## 10. 验收标准（全部可机器判定，除 10.8 手工项）

### 10.1 GUI / CLI 逐位对拍（核心）
```python
# tests/test_gui_core.py 顶部：os.environ["QT_QPA_PLATFORM"] = "offscreen"
app = QApplication.instance() or QApplication([])
win = MainWindow(); win.set_raw(raw_src32, raw_tgt32)                                # 注入两张 32×32 原图
win.set_params(side=32, proximity=13, weights_mode="uniform", seed=0, engine="numba")
meta_gui = win.run_sync()
a_cli = swap_assignment(src32, tgt32, proximity=13, weights=None, seed=0, engine="numba")
assert np.array_equal(win.result_assignment, a_cli)
assert meta_gui["gens"] == 预期代数
```

另测 `mapping.total_cost(...) == 手动按标量 cost() 逐格累加`（随机 5 组 assignment，32×32 与 64×64）。

### 10.2 分层铁律（grep 判定）
```bash
# 以下两条在 src/ppm/gui/ 下必须无输出（除注释与控件标签文本外）
rg -n "0\.99|splitmix|default_rng|np\.random|0x9E3779B9|def cost|cost\(" src/ppm/gui/
rg -n "swap_assignment\(" src/ppm/gui/ | grep -v worker.py
```

### 10.3 `nogil` 证据（机器判定）
```python
counter = 0
done = threading.Event()
def tick():                       # 主线程模拟 UI 心跳
    global counter
    while not done.is_set():
        counter += 1; time.sleep(0.01)
t = threading.Thread(target=tick); t.start()
swap_assignment(src128, tgt128, engine="numba", max_gen=150)
done.set(); t.join()
assert counter > 30               # 跑搜索期间主线程确实在被调度（GIL 被释放）
```
（若未加 `nogil=True`，150 代 128×128 纯在内核里跑，`counter` 会明显偏小/为 0。）

### 10.4 取消
在 `side=128` 启动 worker，100 ms 后 `cancel()`：`cancelled` 信号 1 s 内到达；`partial` 是合法置换（`sorted == range(n)`）；`len(snapshots) ≤ max_snapshots`。

### 10.5 Day-4 动画重构不回归
`anim.render_process_gif` / `render_fly_gif` 仍通过 Day-4 第 8.5 节全部断言（首帧 == source、末帧 == 结果、帧数、尺寸）；`process_frames` / `fly_frames` 长度与抽样规则一致。

### 10.6 导出
在临时目录导出 PNG / 两个 GIF / `run.json`：文件存在且非空；`run.json` 含 3.5 节列出的全部键；UI 显示的结果图与 `apply_assignment(src, a)` 逐像素相同。

### 10.7 无头冒烟
`QT_QPA_PLATFORM=offscreen python -m pytest tests/test_gui_core.py` 全绿；`win.close()` 后无 `QThread: destroyed` 警告。

### 10.8 手工清单（128×128 跑一次）
- [ ] 启动 < 3 s，状态栏从"预热内核"变为"就绪"
- [ ] 选图后可拖裁切滑块，预览 100 ms 内跟手
- [ ] 点运行期间窗口可拖动、可缩放，画布每几代更新一次，进度条走到 100%
- [ ] 完成后点播放：过程回放 / 飞行插值切换正常，帧滑杆可拖，fps 可调
- [ ] 取消一次：1 s 内回到可操作状态，画布显示部分结果，导出 GIF 禁用、PNG 可用
- [ ] 导出四个文件均可打开
- [ ] 关闭窗口进程干净退出

---

## 11. 任务拆解（建议按此顺序）

| # | 任务 | 交付 | 预估 |
|---|---|---|---|
| 1 | `fast.py`：`njit(..., nogil=True)` + `warmup()`；`mapping.total_cost`（向量化） | 10.1 后半、10.3 绿 | 35 min |
| 2 | `anim.py`：抽 `process_frames` / `fly_frames`，`render_*_gif` 改调它们 | 10.5 绿 | 30 min |
| 3 | `gui/canvas.py`：`to_qimage`、`Canvas`（paintEvent 最近邻）、空状态 | 离屏截图正常 | 30 min |
| 4 | `gui/worker.py`：`SearchWorker`（信号、取消、节流、镜像 md）、`build_meta` | 10.4 绿 | 60 min |
| 5 | `gui/main_window.py`：三栏布局、参数面板、选图与裁切预览、状态机、播放定时器、导出 | 6.x 规格全实现 | 100 min |
| 6 | `gui/app.py` + 入口 + `pyproject.toml`/`requirements.txt` + `run_sync` | `python -m ppm.gui` 可启动 | 25 min |
| 7 | 测试：conftest（offscreen）、`test_gui_core.py`（10.1–10.7）+ 手工清单 10.8 | 全绿 | 50 min |
| 8 | 128 实测记录（启动时间、搜索耗时、内存、导出大小）+ README 截图 + AGENTS.md | 一张记录表 | 20 min |

提交信息建议：`feat(fast): nogil kernel + warmup`、`refactor(anim): extract frame generators`、`feat(gui): PySide6 desktop app`、`test(gui): offscreen parity, nogil, cancel, export`。

---

## 12. `AGENTS.md` 追加条目

```
## Day-5 追加约束
- GUI 只用 PySide6（src/ppm/gui/）；禁止 tkinter / pygame / Tauri / 其它 GUI 库。
- 分层铁律：gui/ 只能 import io/weights/mapping/fast/anim 与标准库、PySide6、numpy；
  gui/ 内禁止出现 0.99、splitmix、default_rng、np.random、代价函数表达式；
  swap_assignment 只允许在 worker.py 的 SearchWorker.run() 里调用，主线程禁止调用。
- fast.swap_generation 必须保持 @njit(cache=True, nogil=True)；app 启动先调 fast.warmup()。
- on_gen 回调里：先检查 self._abort 并 raise SearchCancelled，再做 snapshot/preview；
  preview.emit 前必须 .copy()；采样 stride=4；快照上限 max_snapshots=1000。
- 取消 = 代间生效（不要往 numba 内核里塞中止检查）；取消后允许导出 PNG/run.json，禁用 GIF。
- 图像准备顺序必须与 CLI 一致：crop_square(x,y,zoom) → resize(side) → build_weights；参数变更后禁止复用旧缓存。
- ndarray→QImage：ascontiguousarray + stride=3*w + Format_RGB888 + img.copy()；画布禁止开 SmoothPixmapTransform。
- 动画播放只消费 anim.process_frames / anim.fly_frames；render_*_gif 必须继续调它们（不得分叉）。
- 测试一律在 QT_QPA_PLATFORM=offscreen 下跑；必须包含 GUI/CLI 逐位对拍（10.1）与 nogil 心跳测试（10.3）。
- GUI 默认参数必须与 CLI 默认完全一致；GUI 与 CLI 同参同 seed 同 engine → assignment 逐位相同。
- 不引入 ffmpeg / imageio / opencv；不改 swap_assignment 签名、代价公式、PRNG、权重公式、io.py。
- 关窗 closeEvent 必须 cancel + wait(3000)；SEARCHING 状态禁用运行按钮。
```

---

## 13. Day-5 结束应能回答（也是 Day-6 的输入）

1. 冷启动、128×128 从点运行到可播放端到端、导出 4 个文件各花了多久？内存峰值多少？
2. 运行中拖动窗口是否流畅（`nogil` 是否真的起效）？py 引擎下是什么表现？
3. 取消后拿到的部分结果，质量大概停在哪个阶段（对比 gen 0 / 100 / 200 / 最终）？
4. GUI 与 CLI 同参数的结果是否逐位一致？这条测试如果失败，最常见的原因是什么（crop→resize→weights 顺序 / 默认值不同 / RNG 被绕过）？
5. Day-6 要做的参数扫描（`experiments/sweep.py`）应该直接调 `swap_assignment` 还是复用 GUI 的 `run_sync`？——按分层原则，**直接调 `swap_assignment`**，GUI 只做演示；`run_sync` 只为测试存在。
6. 演示视频/答辩截图准备用哪几张：GUI 主界面（搜到一半的直播态）、过程回放某帧、飞行插值某帧、导出的 `run.json`。