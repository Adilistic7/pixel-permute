# 像素重排 · Day-4 MVP 开发文档

> 目标读者：Trae / Cursor 等 AI IDE 的 Builder 模式，以及写代码的人。
> 前置：Day-1 ~ Day-3 均已通过验收（`rank_assignment`、`swap_assignment`、`build_weights`、每图裁切可用，128×128 已能出"脸浮现"的成品图）。
> 用法：与前面文档并列放在 `docs/mvp-day4.md`，`AGENTS.md` 追加第 11 节条目。
> 核心约束不变：`assignment` 仍是唯一算法契约（`(n,) int32`，`assignment[t] = s`）；代价函数、窗口衰减、终止判据、`weights` 语义、`apply_assignment`、`io.py` 全部不动；`on_gen` 仍是唯一动画钩子。

---

## 1. Day-3 留下的状态与 Day-4 的动机

Day-3 把权重场和构图接上之后，"脸浮现"的质量问题基本解决。但还剩两个卡点：

1. **太慢，调不动**。128×128 纯 Python 跑一次 5–15 分钟（Day-2 基线），每改一个 `P` / `strength` / `zoom` 都要等一轮，参数敏感性实验根本没法定量做；动画更是无从谈起。
2. **用户最初的核心诉求还没做**："在本地展现图片的变换过程"。Day-1 留的 `--frames` 只是线性插值的雏形，Day-2 留的 `on_gen(gen, assignment, swapped)` 钩子一直在等今天。

Day-4 就两件事：**把一代搜索搬进 numba 内核（目标 50–100×）**，以及**基于 `on_gen` 快照做两套动画（过程回放 + 飞行插值）**。

> 为什么提速和动画必须同一天做：动画需要逐代快照（345 代 × 16384 个 int32 ≈ 22.6 MB），纯 Python 下连"录一遍"都要 10 分钟；numba 化之后既让参数实验变得可行，也让录快照、渲染、预览整条链在秒级内完成。

---

## 2. Day-4 范围

### 必做

1. `src/ppm/fast.py`：可移植的 **splitmix64** 随机源 + **numba `@njit` 内核** `swap_generation`；`mapping.swap_assignment` 新增 `engine="auto"|"numba"|"py"` 参数。
2. Python 参考实现（`engine="py"`）改为消费同一套 splitmix64 随机流，保证 **numba 与 py 两引擎逐位一致**（第 8 节的 8.1 是硬验收）。
3. 快照录制：在 `on_gen` 回路中 `assignment.copy()`；首帧为初始置换（gen 0），之后每代一帧。
4. `src/ppm/anim.py`：两套渲染
   - **过程回放**（`process`）：逐代快照 → 抽样 → GIF；
   - **飞行插值**（`fly`）：源图 → 最终置换，像素按位置线性插值飞行 → GIF。
5. CLI：`--engine`、`--anim`、`--anim-frames`、`--anim-fps`、`--anim-scale`、`--anim-dir`、`--anim-keep-frames`、`--max-snapshots`。
6. 性能：128×128 端到端（含动画）< 10 s，其中搜索 < 5 s。
7. 第 8 节全部验收项；`AGENTS.md` 追加。

### 明确不做（不要写进代码，也不要"顺手加上"）

- ❌ GUI 窗口播放器 / PySide6 / tkinter（Day-5 再谈）
- ❌ MP4 编码、ffmpeg、imageio、imageio-ffmpeg（不引入新依赖；GIF + PNG 序列足够本地演示）
- ❌ GPU / `parallel=True` / 多线程改写搜索流程（原因见 3.2）
- ❌ 改动代价函数公式、窗口衰减率、终止条件、`weights` 语义
- ❌ 改动 `apply_assignment` / `io.py` 既有函数签名
- ❌ 光流/神经插帧（不需要，线性插值已经够看）

### 可选（不阻塞验收）

- 飞行动画加 `smoothstep` 缓动（默认线性，`--anim-ease` 开关）
- 飞行动画 2× 超采样降噪（`--anim-ss 2`）
- 生成一个自包含的 `out/anim/frames.html`（JS 轮播帧目录），方便在浏览器里逐帧看

---

## 3. 算法规范（逐字实现）

### 3.1 提速：把"一代"整体搬进一个 njit 内核

**切分边界**（这是整个提速设计的关键）：

| 层 | 由谁负责 | 内容 |
|---|---|---|
| 外层循环 | Python（保持 Day-2 一字不差） | `gen` 计数、`max_dist` 衰减 `max(2, int(max_dist*0.99))`、终止判据 `max_dist<4 and swapped<10`、`max_gen`、`on_gen` 回调 |
| 内层"一代" | numba 内核 | 连续做 `m = swaps_per_pixel * n` 次"提议 → 判代价 → 交换"，返回 `(新 RNG 状态, swapped)` |

为什么这么切：① 衰减/终止/回调是**语义**，留在 Python 里不用 numba 重写，最大程度避免回归；② 内核调用次数只有 ~345 次，Python 开销可忽略（< 1 ms）；③ 内核无返回值分配、原地改 `a`，零拷贝。

**内核伪代码（与 Day-2 主循环逐行等价）**：

```python
@njit(cache=True)
def swap_generation(a, state, max_dist, n, side, P,
                    sx, sy, sr, sg, sb, tx, ty, tr, tg, tb, w, proposals):
    swapped = 0
    span = 2 * max_dist + 1
    for _ in range(proposals):
        state, r0 = _next_u64(state)
        state, r1 = _next_u64(state)
        state, r2 = _next_u64(state)

        i  = np.int64(r0 % np.uint64(n))                      # 目标格
        dx = np.int64(r1 % np.uint64(span)) - max_dist        # ∈ [-max_dist, max_dist]
        dy = np.int64(r2 % np.uint64(span)) - max_dist
        ix = i % side;  iy = i // side
        jx = ix + dx
        if jx < 0: jx = 0
        elif jx >= side: jx = side - 1
        jy = iy + dy
        if jy < 0: jy = 0
        elif jy >= side: jy = side - 1
        j  = jy * side + jx
        if j == i:
            continue

        ai = np.int64(a[i]); aj = np.int64(a[j])
        old = _cost(i, ai, ...) + _cost(j, aj, ...)
        new = _cost(i, aj, ...) + _cost(j, ai, ...)
        if new < old:
            a[i] = aj
            a[j] = ai
            swapped += 1
    return state, swapped
```

`_cost` 与 Day-2 的标量 `cost()` 完全同式：`w[t]*(dr²+dg²+db²) + (P*(dx²+dy²))²`，全 int64。

**numba 落地注意点（照抄）**：

- `@njit(cache=True)`：首次运行编译 1–3 s，之后走磁盘缓存；**不要**加 `parallel=True`（见 3.2）。
- 所有 RNG 常量都写成 `np.uint64(...)` 字面量（`MASK` / `GOLDEN` / `M1` / `M2` / 移位量 30、27、31），否则 numba 会把 `uint64 >> int64` 提升成 int64 引发类型错误或静默错算。
- 内核里**禁止**出现 Python 对象（list / dict / tuple 返回值以外的容器）、`np.random`、`print`；返回只能是 `(state, swapped)` 两个标量。
- `a` 必须在入口是 `np.int32`、C 连续；`sx…w` 是 `np.int64` 一维数组。传进去之前 `np.ascontiguousarray`。
- 不安装 numba 时：`import numba` 失败 → `numba_available() == False`，`engine="auto"` 退回 `py` 并打一行 warning，不报错。

**为什么不并行**（报告里可写）：每次交换会原地改 `a[i], a[j]`，下一条提议的判代价依赖前面的结果——这是**串行依赖**。强行多线程会出现写冲突，轻则结果不可复现，重则置换被破坏（理论手册 §10.5）。内核本身已经把 45M 次提议压到秒级，并行没有收益。

### 3.2 可移植随机源：splitmix64（Day-4 唯一改动旧约定的地方）

**为什么必须换**：numba `nopython` 模式**不支持** NumPy 的 `Generator`（`default_rng`）。三条备选路的对比如下：

| 方案 | 问题 |
|---|---|
| 内核里用 numba 支持的旧版 `np.random.seed/randint` | 与 `default_rng` 是两套流 → 和 Day-2/3 结果也不一致；且全局状态，多线程会串 |
| 在 Python 侧用 `default_rng` 预生成全部随机数再传进内核 | 45M 次提议 × 3 个整数 = 1.08 GB 内存；且内核无法按 Day-2 的"逐次调用"顺序消费，逐位一致无从保证 |
| **自实现 splitmix64（选它）** | 纯 64 位整数运算，Python int 与 numba uint64 都能精确复现；**两引擎共用同一套流 → 逐位一致**；零额外内存 |

**规格（照抄，两引擎必须一字不差）**：

```
MASK   = 0xFFFFFFFFFFFFFFFF
GOLDEN = 0x9E3779B97F4A7C15
M1     = 0xBF58476D1CE4E5B9
M2     = 0x94D049BB133111EB

next_u64(state):
    state = (state + GOLDEN) & MASK          # numba 里 uint64 自动回绕
    z = state
    z = ((z ^ (z >> 30)) * M1) & MASK
    z = ((z ^ (z >> 27)) * M2) & MASK
    return state, z ^ (z >> 31)
```

- **状态初值**：`state = seed & MASK`（seed=0 也安全，因为第一步先加 GOLDEN）。
- **有界取值**：`bounded(r, m) = r % m`（直接取模，不做拒绝采样——两引擎实现最简单且必然一致）。
- **每次提议消耗 3 个 u64，顺序固定**：`r0 → i`、`r1 → dx`、`r2 → dy`。顺序变了结果就不一样，改内核时第一个要核对的就是这个。
- **偏置量级**：n ≤ 16384、span ≤ 257，模偏置 ≤ 2⁻⁴⁸，统计上不可感知，不需要处理。

**对"可复现"口径的影响（必须写进 README / 报告）**：

- Day-2/3 用 `default_rng(seed)` 跑出来的数值**不再逐位复现**——这是换取 numba 的一次性代价。视觉与统计结论不受影响（随机流只决定"先提议哪一对"，不改变目标函数）。
- 从 Day-4 起，可复现口径改为两条：**① 同 seed 同 engine 两次运行逐位一致；② numba 与 py 两引擎逐位一致**。
- Day-3 的 `strength=0 → 全 255` 回归仍然有效（它验的是权重路径，不依赖 RNG）。

### 3.3 外层循环（`mapping.swap_assignment` 改动后）

```python
a = np.arange(n, dtype=np.int32) if init == "identity" else rank_assignment(source, target)
state = seed & 0xFFFFFFFFFFFFFFFF
gen_fn = _pick_engine(engine)          # 返回 swap_generation（numba）或 swap_generation_py
max_dist, gen = SIDE, 0
while True:
    gen += 1
    state, swapped = gen_fn(a, state, np.int64(max_dist), ...)
    if on_gen is not None:
        on_gen(gen, a, swapped)        # gen 从 1 起；在终止判据之前调用
    if max_dist < 4 and swapped < 10:
        break
    max_dist = max(2, int(max_dist * 0.99))
    if max_gen and gen >= max_gen:
        break
```

`on_gen` 语义今天起冻结：**每代完成、终止判据之前调用一次**，`gen` 1-based，`a` 是活缓冲区（回调内要持有必须 `.copy()`）。

### 3.4 快照录制

```python
snapshots = [a.copy()]                              # gen 0：初始置换（identity 即源图）
on_gen = lambda g, arr, sw: snapshots.append(arr.copy()) if len(snapshots) < max_snapshots else None
```

- 128×128、345 代：`346 × 16384 × 4 B ≈ 22.7 MB`，可全量录。
- `--max-snapshots` 默认 1000；超限后不再追加（只保留前 1000 帧），日志打 warning。
- 必须 `.copy()`：不 copy 的话所有条目都指向同一个 `a`，最后全是终态。

### 3.5 动画 A：过程回放（`render_process_gif`）

**回答的问题**：算法是怎么一步步收敛的（大范围乱 → 轮廓浮现 → 精修）。

1. 抽样：`len(snapshots) > frames` 时按等间隔取索引，**必须含首尾**：
   `idx = np.unique(np.rint(np.linspace(0, len-1, frames)).astype(int))`
2. 每帧渲染：`img = source.reshape(-1,3)[snap].reshape(S,S,3)` → NEAREST 放大 `scale` 倍 → uint8 RGB。
3. 编码 GIF（Pillow）：
   ```python
   frames[0].save(path, save_all=True, append_images=frames[1:],
                  duration=int(round(1000 / fps)), loop=0, disposal=2)
   ```
   `disposal=2`（每帧整幅替换）必写，否则 GIF 播放会残影叠帧。

### 3.6 动画 B：飞行插值（`render_fly_gif`）

**回答的问题**：最终置换把每个像素搬去了哪里——像素像粒子一样从原位飞到终点。

1. **求终态位置**（把 `assignment[t]=s` 反过来）：
   ```python
   inv = np.empty(n, dtype=np.int32)
   inv[a] = np.arange(n, dtype=np.int32)        # inv[s] = 像素 s 的终点格 t
   dest_x = pos_x[inv]; dest_y = pos_y[inv]     # 每个像素 s 的终点坐标
   ```
   （`pos_x[s], pos_y[s]` 是像素 s 的**起点**坐标，Day-2 已有。）
2. **逐帧插值**，帧序号 `k = 0..F-1`，`t = k / (F - 1)`：
   ```python
   fx = np.rint((1 - t) * pos_x + t * dest_x).astype(np.int32)   # clip 到 [0, SIDE-1]
   fy = np.rint((1 - t) * pos_y + t * dest_y).astype(np.int32)
   canvas = np.zeros((SIDE, SIDE, 3), dtype=np.uint8)
   canvas[fy, fx] = source.reshape(-1, 3)        # 后写覆盖；按 s 升序，完全确定
   ```
3. `t=0` 时每个像素落在自己原位 → `canvas == source`（逐像素相等，8.5 要测）；`t=1` 时每个像素落在 `inv[s]`，因 `a` 是置换，终点格两两不同 → `canvas == apply_assignment(source, a)`（8.5 也要测）。
4. 中间帧的**碰撞与空洞是正常现象**：多个像素落在同一格 → 后写覆盖（s 大的赢）；有的格没像素 → 黑底。视觉上就是"像素飞散再聚拢"，不需要修。
5. 可选：`--anim-ss 2` 用 2× 画布减速碰撞抖动（先 splat 到 2S×2S 再 2×2 均值下采样）；默认关闭。
6. 编码同 3.5，`frames` 默认 90、`fps` 默认 20（约 4.5 s）。

### 3.7 产物目录

```
out/
├─ weighted.png                 # 结果（Day-3 已有）
└─ anim/
   ├─ process.gif               # 过程回放（默认 ≤ 60 帧，12 fps）
   ├─ fly.gif                   # 飞行插值（默认 90 帧，20 fps）
   └─ frames/                   # 仅 --anim-keep-frames 时保留：fly_0000.png … / process_0000.png …
```

`--anim` 取值：`none`（跳过动画）/ `fly` / `process` / `both`（默认）。GIF 体积预算：512×512×90 帧 ≤ 20 MB。

---

## 4. 接口契约（Day-4 新增 / 变更）

```python
# src/ppm/fast.py   ← 新文件
def numba_available() -> bool: ...

def swap_generation(a, state, max_dist, n, side, P,
                    sx, sy, sr, sg, sb, tx, ty, tr, tg, tb, w, proposals):
    """numba @njit(cache=True)。原地改动 a（int32[n]）。
       返回 (new_state: uint64, swapped: int64)。"""

def swap_generation_py(a, state, max_dist, n, side, P,
                       sx, sy, sr, sg, sb, tx, ty, tr, tg, tb, w, proposals):
    """纯 Python 参考实现；与 numba 版逐位一致（同 PRNG、同运算顺序、同 int64 语义）。"""

def _next_u64_py(state: int) -> tuple[int, int]: ...               # splitmix64，Python 版（每步 & MASK）
def _next_u64_nb(state: np.uint64) -> tuple[np.uint64, np.uint64]: ...   # 同式 numba @njit 版，供对拍测试

# src/ppm/mapping.py   ← 只加一个关键字参数，其余不变
def swap_assignment(source, target, *,
                    proximity=13, swaps_per_pixel=8, seed=0, max_gen=None,
                    init="identity", weights=None,
                    engine="auto",        # "auto" | "numba" | "py"；auto=有 numba 用 numba
                    on_gen=None) -> np.ndarray: ...

# src/ppm/anim.py   ← 新文件
def render_process_gif(source, snapshots, path, *, frames=60, fps=12, scale=4,
                       keep_frames_dir=None) -> Path: ...

def render_fly_gif(source, assignment, path, *, frames=90, fps=20, scale=4,
                   supersample=1, keep_frames_dir=None) -> Path: ...

def upsample_nearest(img: np.ndarray, scale: int) -> np.ndarray: ...   # (S,S,3)→(S*scale,S*scale,3)
```

**契约不变**：`assignment` 仍是唯一算法接口；`on_gen` 仍是唯一动画接口（快照由调用方在回调里 copy 收集）；`apply_assignment` / `io.py` / `weights.py` 一行不改。

---

## 5. CLI 变更

| 新增参数 | 默认 | 说明 |
|---|---|---|
| `--engine` | `auto` | `auto`（有 numba 用 numba）\| `numba`（无则报错返回 1）\| `py`（纯 Python 参考实现） |
| `--anim` | `both` | `none` \| `fly` \| `process` \| `both` |
| `--anim-frames` | `0`（auto） | 0 = 自动（fly 90 / process 60）；>0 则两个动画统一用该帧数 |
| `--anim-fps` | `0`（auto） | 0 = 自动（fly 20 / process 12）；>0 统一按该 fps |
| `--anim-scale` | `4` | 1–8；每格放大为 scale×scale 像素（NEAREST），默认 512×512 |
| `--anim-dir` | `out/anim` | GIF 与帧输出目录（父目录自动创建） |
| `--anim-keep-frames` | 关 | 保留逐帧 PNG 到 `out/anim/frames/` |
| `--max-snapshots` | `1000` | 快照上限；`--anim none` 时不录快照 |

依赖变更：`requirements.txt` 追加 `numba>=0.59`（可选依赖；未装时 `--engine auto` 自动回落 `py` 并 warning）。其它依赖不变（numpy + pillow）。

命令示例：

```bash
# 一次跑完：numba 提速 + 自动权重 + 两套动画
python -m ppm.cli -s assets/source.jpg -t assets/target.jpg --engine auto --weights auto --anim both

# 只要飞行效果，保留帧做报告图
python -m ppm.cli -s assets/source.jpg -t assets/target.jpg --anim fly --anim-frames 120 --anim-fps 24 --anim-keep-frames

# 32×32 快速验证引擎等价（不开动画）
python -m ppm.cli -s assets/source.jpg -t assets/target.jpg --side 32 --engine numba --anim none
python -m ppm.cli -s assets/source.jpg -t assets/target.jpg --side 32 --engine py    --anim none
```

日志（在 Day-3 基础上改/加行）：

```
[ppm] engine=numba  rng=splitmix64  seed=0  side=128  P=13  weights=auto(0.80)
[ppm] gen=345  max_dist=2  swapped=3  snapshots=346  cost=3.204e9  elapsed=2.8s
[ppm] anim: fly     120 frames @24fps -> out/anim/fly.gif (4.1 MB)
[ppm] anim: process  60 frames @12fps -> out/anim/process.gif (2.7 MB)
```

---

## 6. 数值边界与随机源说明

| 项 | 值 / 说明 |
|---|---|
| cost / 总代价 / 位移半径 | 与 Day-2、Day-3 完全相同（公式、int64、w≤255 都没动） |
| RNG 状态 | `uint64` 回绕（mod 2⁶⁴），Python 侧用 `& MASK` 模拟，两引擎位级一致 |
| 有界取值 | `r % m`，偏置 ≤ 2⁻⁴⁸（m ≤ 16384） |
| 每代消耗随机数 | `3 × swaps_per_pixel × n` 个 u64；45M 提议 → 135M 个 → 约 1.08 GB 随机流"流过"，但不驻留（逐次生成） |
| 快照内存 | `(gens+1) × n × 4 B`：128×128、345 代 ≈ 22.7 MB；上限 `--max-snapshots 1000` → 65 MB |
| GIF 预算 | `(S·scale)² × frames` 帧，默认 512²×90；≤ 20 MB |

**一个必须核对的一致性点**：`next_u64` 的 Python 版每一步都要 `& MASK`（因为 Python int 不会自动回绕）；numba 版的 `np.uint64` 自动回绕。写测试时先单独对拍前 1000 个输出（8.1 内），对拍不过就别跑内核。

---

## 7. 性能预算

| 项（128×128，n = 16384，约 345 代，45M 提议） | Day-2/3 纯 Python | Day-4 numba | 备注 |
|---|---|---|---|
| 搜索总耗时 | 5–15 min（基线） | **1–4 s**（目标 < 5 s） | 约 50–100×；以实测为准 |
| 首次启动编译 | — | +1–3 s（仅首次，`cache=True` 后消失） | 写进日志 `compile=...` 可选 |
| 快照录制 | 22.7 MB 内存 | 同左 | copy 开销 < 0.2 s |
| `fly.gif` 渲染（90 帧 512²） | — | < 1.5 s | 每帧一次 numpy scatter + 放大 |
| `process.gif` 渲染（60 帧 512²） | — | < 1 s | 每帧一次 gather + 放大 |
| GIF 编码（两次） | — | < 1.5 s | Pillow |
| 端到端（搜索 + 两 GIF） | — | **< 10 s** | 验收线 |

规则不变：32/64 上做逻辑验证与调参，128 出成品；现在 128 也只要几秒，敏感性扫描可以直接上 128。

---

## 8. 验收标准（全部可机器判定）

### 8.1 两引擎逐位一致（Day-4 的核心新不变量）
```python
# 先单点对拍 PRNG（fast.py 里两套 next_u64 分别导出为 _next_u64_py / _next_u64_nb，仅测试用）
s_py = s_nb = 0
for _ in range(1000):
    s_py, r_py = _next_u64_py(s_py)
    s_nb, r_nb = _next_u64_nb(np.uint64(s_nb))
    assert int(r_py) == int(r_nb)
assert int(s_py) == int(s_nb)                      # 连状态都要一致

# 再整跑对拍（32×32，seed=0）
a_nb = swap_assignment(src32, tgt32, seed=0, engine="numba")
a_py = swap_assignment(src32, tgt32, seed=0, engine="py")
assert np.array_equal(a_nb, a_py)
```
要求：**同一输入、同 seed 下两引擎的最终 assignment、代数、每代 `swapped` 计数全部相同**。

### 8.2 可复现
同 engine、同 seed、同输入，两次运行 `np.array_equal`；与 Day-3 一样跑在 32×32 上。

### 8.3 既有不变量在 numba 引擎下全绿
Day-1 的置换性 / 像素多重集守恒、Day-2 的代价单调非增 / 位移有界、Day-3 的权重建模与 `strength=0` 回归（注意：回归对象改为"同版本两引擎一致"，不再要求复现 Day-2 的 default_rng 数值）。**整套旧测试把 `engine` 参数化成 `["py", "numba"]` 各跑一遍。**

### 8.4 快照完整性
```python
assert snapshots[0] is 初始置换（identity/rank）
assert len(snapshots) == gens + 1
assert np.array_equal(snapshots[-1], final_assignment)
for snap in snapshots:  assert 是置换（sorted == range(n)）
```

### 8.5 动画产物
```python
# fly
frames = 读取 fly.gif 的全部帧（PIL：ImageSequence.Iterator）
assert len(frames) == 请求帧数
assert frames[0].size == (SIDE*scale, SIDE*scale)
assert 帧 0 下采样回 SIDE 后 == source
assert 帧末下采样回 SIDE 后 == apply_assignment(source, final_assignment)
# process
assert 帧 0 == source（init="identity" 时）
assert 帧末 == 最终结果
```

### 8.6 性能
- 128×128 `--engine auto --anim both` 端到端 **< 10 s**（不含首次 JIT 编译）；
- 32×32 全部单测 < 60 s；
- 日志里打印 `elapsed=`，与 Day-2 基线一起写进 `metrics.md`（这就是"提速 50–100×"的证据）。

### 8.7 降级
卸载 numba / 强制 `--engine py` 时：`auto` 能退回 py 并 warning；`--engine numba` 且无 numba → 返回 1 并给出安装提示，不抛 traceback。

---

## 9. 任务拆解（建议按此顺序提交，每步可独立验证）

| # | 任务 | 交付 | 预估 |
|---|---|---|---|
| 1 | `fast.py`：`next_u64` + `swap_generation_py`，PRNG 单点对拍 | 8.1 前半绿 | 45 min |
| 2 | `fast.py`：numba 内核 `swap_generation`；`mapping` 加 `engine` 参数 + 外层改造 | 8.1 后半、8.2 绿 | 60 min |
| 3 | `anim.py`：`render_process_gif` / `render_fly_gif` / `upsample_nearest` | 8.5 绿 | 60 min |
| 4 | CLI：`--engine` / `--anim*` / 快照收集 / 日志 | 三条示例命令可跑 | 30 min |
| 5 | 旧测试参数化 `engine × {py, numba}` + 新增 `tests/test_anim.py` | 8.1–8.6 全绿 | 40 min |
| 6 | 128 实测 + 记录 metrics（耗时、代数、GIF 大小）+ AGENTS.md | 一张对照表 | 25 min |

提交信息建议：`perf(fast): splitmix64 + numba swap kernel, bit-identical to py engine`、`feat(anim): process replay and fly-interpolation GIF`、`test(anim): frame endpoints and engine parity`。

---

## 10. 参数建议与报告素材

### 10.1 动画参数默认值

| 参数 | fly（飞行） | process（过程回放） | 理由 |
|---|---|---|---|
| 帧数 | 90（可 60–120） | 60（抽到 ~60 帧） | fly 要顺滑；process 要看出阶段变化即可 |
| fps | 20–24 | 12 | fly 像粒子流；process 像"生长" |
| scale | 4（512²） | 4 | 像素块清晰可见，GIF 不超 20 MB |

### 10.2 报告用的两张图

- **过程关键帧拼图**：从 `snapshots` 取 gen ∈ {0, 50, 100, 200, 300, final} 六帧拼成 6 联图 → 直接证明"大乱 → 轮廓 → 精修"三阶段（呼应理论手册 §6.4 的 coarse-to-fine）。
- **飞行帧拼图**：取 t ∈ {0, 0.25, 0.5, 0.75, 1} 五帧 → 展示"同一批像素的位移被压在局部"。

### 10.3 两种动画的分工（写进报告的一句话）

> 过程回放回答"算法如何收敛"（逐代离散快照，反映目标函数下降）；飞行插值回答"最终置换把像素搬到了哪里"（连续位置插值，反映位移约束）。两者共用同一份 `assignment` 契约与 `on_gen` 钩子，互不依赖。

---

## 11. `AGENTS.md` 追加条目

```
## Day-4 追加约束
- 随机源统一为 splitmix64（u64；state 初值 = seed & MASK；每提议消耗 3 个 u64，顺序 i→dx→dy；有界取值 r % m）。
  热路径禁止出现 np.random / default_rng。
- numba 内核只允许 @njit(cache=True)；禁止 parallel=True、禁止 objmode、禁止 Python 对象进内核；
  RNG 常量一律写 np.uint64(...)，防止 numba 按 int64 提升。
- 外层（gen 计数、max_dist ×0.99 衰减、终止判据 max_dist<4 且 swapped<10、max_gen、on_gen）留在 Python，语义与 Day-2 一致。
- numba 与 py 两引擎必须逐位一致（同 seed 同输入 array_equal，含代数与每代 swapped 计数）；内核任何改动都要先跑这条。
- on_gen(gen, assignment, swapped) 每代结束、终止判据之前调用一次；gen 从 1 起；回调持有必须 .copy()；快照首帧在循环前录（gen 0）。
- 快照上限 --max-snapshots 默认 1000；128×128 345 代 ≈ 22.7 MB。
- 动画只输出 GIF + PNG 序列（Pillow），禁止引入 ffmpeg / imageio / opencv / GUI 库。
- 不改 cost 公式、weights 语义、apply_assignment、io.py 既有签名。
- 128×128 --engine auto --anim both 端到端 < 10 s；32×32 单测 < 60 s。
```

---

## 12. Day-4 结束应能回答（也是 Day-5 的输入）

1. 128×128 numba 实测总耗时、搜索耗时、加速比（对照 Day-2 的 5–15 min 基线）分别是多少？
2. 345 代里，脸从第几代开始可辨？关键帧拼图能不能用来支撑"粗到细"的结论？
3. `fly.gif` / `process.gif` 的帧数、大小、时长各是多少？GIF 体积是否在 20 MB 以内？
4. 换用 splitmix64 后，双指标（低频对齐、高频保留）与 Day-3 的数值差异是否在随机噪声范围内？
5. 如果 Day-5 要做本地 GUI（PySide6 窗口播放 / 拖入图片 / 滑块调 `P`、`strength`、`zoom`）：
   - `on_gen` 逐代回调 + 实时渲染单帧（`source[arr]` + NEAREST 放大）是否足够？
   - 现在一次 128 搜索只要 1–4 s，GUI 是否需要"后台线程 + 进度条"？快照是边算边播还是算完再播？