# 像素重排 · Day-3 MVP 开发文档

> 目标读者：Trae / Cursor 等 AI IDE 的 Builder 模式，以及写代码的人。
> 前置：Day-1、Day-2 均已通过验收（`rank_assignment`、`swap_assignment` 可用，128×128 已能出"脸浮现"的效果）。
> 用法：与 Day-1/Day-2 文档并列放在 `docs/mvp-day3.md`，`AGENTS.md` 追加第 12 节条目。
> 核心约束不变：`assignment` **是唯一算法契约**（`(n,) int32`，语义 `assignment[t] = s`）。Day-3 只新增 `src/ppm/weights.py`、给 `swap_assignment` 传入 `weights`（签名 Day-2 已预留）、给 CLI 加裁切与权重参数；代价函数与主循环**一行不改**，渲染层不改。

---

## 1. Day-2 留下的状态与 Day-3 的动机

Day-2 用统一的 `w[t] = 255` 跑通了成对交换搜索，效果已出。但代价函数里那个逐格权重 `w_t` 一直被浪费着：

```
cost(t, s) = w[t] * |I_T(t) - I_S(s)|²  +  (p * ‖x_t - x_s‖²)²
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^    ^^^^^^^^^^^^^^^^^^^^^
             位置 t 的"颜色保真度"旋钮        位移惩罚（与 w 无关）
```

$w_t$ 的语义（理论手册 §3.2）：它决定**这个位置值不值得为颜色付位移代价**。
- $w_t$ 大（255）→ 色差项压过空间项 → 该格"必须"拿到接近目标颜色的像素 → 目标的结构在这里显形；
- $w_t$ 小 → 色差项弱、空间项主导 → 该格基本不动 → 保留源图的原始纹理与色相。

原作把默认目标图（奥巴马脸）的重要性掩码预先烘焙成一张 256×256 灰度图随程序分发（`weights256.png`），用户自备目标图时则退化成 uniform 255。**Day-3 就是把这张图对任意目标图自动生成出来**，并顺手补上原作的第二个旋钮：源图 / 目标图**各自独立**的裁切缩放（原作 `source_crop_scale` / `target_crop_scale`）。

两个旋钮解决同一个问题：**让"注意力"落在脸上**。
- 自动权重：把保真度预算分配给目标图的结构密集区（主体中心 + 边缘梯度），背景让位给源图；
- 独立裁切：把目标脸放大到占满网格，让两眼间距稳定 ≥ 25 格（理论手册 §8.4 的分辨率阈值）。

Day-3 不改算法，只改**输入给算法的权重场与构图**，属"质量调优日"。

---

## 2. Day-3 范围

### 必做

1. `weights.build_weights(target, ...)`：自动重要性权重图，返回 `(n,) int64 ∈ [1, 255]`，确定性（无随机）、仅用 numpy + PIL。
2. 权重接入 `swap_assignment(..., weights=...)`：入口校验形状/dtype/范围；`weights=None` 等价全 255（= Day-2 行为）。
3. CLI：`--weights uniform|auto|file`、`--weight-strength`、`--weight-min`、`--weights-file`、`--save-weights`。
4. 每图独立裁切：`--source-crop-x/y`、`--source-zoom`、`--target-crop-x/y`、`--target-zoom`（未给时回退到共享的 `--crop-x/y/--zoom`）。
5. 产物：权重热图 `weights.png`、四联图 `weighted_contact.png`（源 / 目标 / 权重 / 结果）、`metrics.md` 增加 uniform vs auto 两行对照。
6. 回归：`--weight-strength 0` 必须**逐位复现** Day-2 的同 seed 结果。
7. 通过第 9 节全部验收项。

### 明确不做（不要写进代码，也不要"顺手加上"）

- ❌ opencv / scipy / scikit-image / 任何人脸检测或显著性模型（只允许 numpy + PIL）
- ❌ 神经网络权重图、训练任何东西
- ❌ GUI、动画、视频、GIF（Day-4）
- ❌ numba / Cython（Day-4；本日仍要保持热循环无 Python 容器对象）
- ❌ 修改 `cost()` 公式、`swap_assignment` 的窗口衰减 / `swaps_per_pixel` / 随机流程
- ❌ 权重超过 255（见第 6 节）
- ❌ 修改 `rank_assignment`、`apply_assignment`、`io.py` 既有函数签名

### 可选（不阻塞验收）

- `--weights-file` 支持 `.npy` 与灰度图两种输入（灰度图按 LANCZOS resize 到 `side×side`）
- 肤色先验实验（YCbCr 肤色掩码乘进权重图）：只做记录，不进默认路径

---

## 3. 算法规范（逐字实现）

### 3.1 权重图生成（新增 `src/ppm/weights.py`）

四步，全部 numpy（高斯模糊复用 PIL，与 Day-2 指标口径一致）。输入 `target: (S, S, 3) uint8`。

**Step 1 · 灰度**
```python
gray = luminance(target)            # (S, S) float64 0..255，Rec.601，复用 color.py
```

**Step 2 · 边缘能量（"哪里结构重要"）**

先低频、再求梯度，避免把噪点/细纹当结构：

```python
def _blur(gray, sigma=4.0):
    img = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    pil = Image.fromarray(img, mode="L").filter(ImageFilter.GaussianBlur(radius=sigma))
    return np.asarray(pil, dtype=np.float64)

def _sobel_mag(g):
    p  = np.pad(g, 1, mode="edge")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])
    return np.sqrt(gx * gx + gy * gy)

mag = _sobel_mag(_blur(gray, sigma=4.0))
hi  = np.percentile(mag, 95)                        # 95 分位归一化，抗离群
g   = np.clip(mag / hi, 0.0, 1.0) if hi > 1e-6 else np.zeros_like(mag)
```

**Step 3 · 中心先验（"主体通常在哪"）**

```python
yy, xx = np.mgrid[0:S, 0:S]
cx = (xx - (S - 1) / 2) / ((S - 1) / 2)             # -1..1
cy = (yy - (S - 1) / 2) / ((S - 1) / 2)
center = np.exp(-(cx * cx + cy * cy) / (2 * CENTER_SIGMA ** 2))   # CENTER_SIGMA = 0.6
# 中心 = 1.0；四角 r²=2 → ≈ 0.06；半半径 r=0.5 → ≈ 0.71
```

**Step 4 · 合成并插值到 uniform**

```python
s      = np.clip(EDGE_W * g + CENTER_W * center, 0.0, 1.0)   # EDGE_W=0.65, CENTER_W=0.35
s      = s ** GAMMA                                           # GAMMA=0.7（<1 抬升中间值，让权重不那么稀疏）
w_auto = np.rint(W_MIN + (255 - W_MIN) * s)                   # W_MIN=64 → 范围 [64, 255]
w      = np.rint(255.0 * (1.0 - strength) + w_auto * strength) # strength∈[0,1]
w      = np.clip(w, 1, 255).astype(np.int64).reshape(-1)      # (n,)
```

**三条硬性性质（测试要覆盖）**

| 性质 | 说明 |
|---|---|
| `strength == 0` → 全 255 | `rint(255.0 + 0)` 恒为 255，与 Day-2 逐位一致 |
| 输出 ∈ [1,255] 的 int64 | 上限 255 是刻意选的，理由见第 6 节 |
| 确定性 | 全流程无随机数，同一 target 两次调用 `np.array_equal` |

**合成图自检**（写完先跑这个再看真图）：
128×128 黑底、中心一个半径 30 的白色圆盘 →
- `w[中心]` 接近 255（中心先验 + 圆盘内平坦但 center=1）；
- `w[圆环边缘]` > `w[四角]`（梯度项 > 中心先验衰减到 0.06）；
- `w[四角]` 接近 `W_MIN` 经 strength 插值后的值。
若圆环边缘不高于四角，说明 Sobel 或归一化写错了，回去查。

### 3.2 接入 `swap_assignment`（最小改动）

Day-2 的签名里已经预留了 `weights: np.ndarray | None = None`，本日只做"真正接上 + 入口校验"：

```python
def swap_assignment(..., weights=None, on_gen=None) -> np.ndarray:
    ...
    if weights is None:
        w = np.full(n, 255, dtype=np.int64)
    else:
        w = np.asarray(weights, dtype=np.int64)
        assert w.shape == (n,), f"weights shape {w.shape} != ({n},)"
        assert w.min() >= 1 and w.max() <= 255, "weights must be in [1, 255]"
    ...
    # 热循环里 cost() 调用原样不变，只是 w[t] 换成传入的 w
```

**禁止事项**：不要重构 `cost()`、不要改 `min(max(...))` 夹取、不要动 `if new < old`、不要改 `rng` 的调用次数与顺序。任何一处改动都会改变随机序列，导致"uniform 回归"（9.2）与 Day-2 结果不可比。

### 3.3 每图独立裁切（对应原作 CropScale）

`io.crop_square(img, x, y, scale)` 在 Day-1 已实现，语义：`x, y ∈ [-1, 1]`（-1 全左/上，0 居中，1 全右/下），`scale ≥ 1`（>1 是放大裁切）。本日只在 CLI 组装参数时拆成两套：

```python
src_crop = (first_not_none(args.source_crop_x, args.crop_x),
            first_not_none(args.source_crop_y, args.crop_y),
            first_not_none(args.source_zoom,   args.zoom))
tgt_crop = (first_not_none(args.target_crop_x, args.crop_x),
            first_not_none(args.target_crop_y, args.crop_y),
            first_not_none(args.target_zoom,   args.zoom))
```

- **顺序不变**：先 `crop_square` 再 `resize(side)`。
- **算法零改动**：两图各自裁完都落在同一个 `S×S` 网格里，坐标语义天然对齐。
- **工作流建议**：目标图 `--target-zoom 1.5~2.0` 把正脸放大到两眼间距 ≥ 25 格（理论手册 §8.4）；源图默认不动。若目标图主体不在中心，先调 `--target-crop-x/y` 再谈权重。

### 3.4 权重可视化与产物

```
out/
├─ weighted.png            # 结果图（S×S）
├─ weights.png             # 权重热图：w.reshape(S,S).astype(uint8)，不做伪彩
└─ weighted_contact.png    # 四联：源 | 目标 | 权重灰度图 | 结果
```

四联用现有 `make_contact_sheet` 的拼图逻辑（把权重图堆成 3 通道 `(S,S,3)` 再传进去即可，不要为它新写一套拼图代码）。

---

## 4. 接口契约（在 Day-2 基础上新增）

```python
# src/ppm/weights.py   ← 新文件，唯一的功能新增
def build_weights(
    target: np.ndarray,          # (S, S, 3) uint8
    *,
    strength: float = 0.8,       # ∈ [0, 1]；0 → 全 255（Day-2 基线）
    w_min: int = 64,             # 自动权重下限；范围 [1, 255)
    gamma: float = 0.7,
    center_sigma: float = 0.6,
    edge_weight: float = 0.65,
    center_weight: float = 0.35,
    blur_sigma: float = 4.0,
) -> np.ndarray:
    """返回 (S*S,) int64，1 <= w <= 255，确定性。strength=0 时恒为全 255。"""

def load_weights(path: str, side: int) -> np.ndarray:
    """外部权重图：.npy 直接展平；图片则转 L → LANCZOS resize 到 side → 展平。
       返回 (side*side,) int64，clip 到 [1, 255]。"""

# src/ppm/mapping.py  —— 签名与 Day-2 完全一致，只补实现校验，不改任何调用方
def swap_assignment(
    source, target, *,
    proximity=13, swaps_per_pixel=8, seed=0, max_gen=None,
    init="identity",
    weights: np.ndarray | None = None,       # (n,) int64 ∈ [1,255]；None = 全 255
    on_gen=None,
) -> np.ndarray: ...

# src/ppm/io.py  —— 既有函数签名不动；crop_square / resize / make_contact_sheet 直接复用
```

**契约不变宣言**：`assignment` 仍是唯一算法接口；Day-4 的动画钩子 `on_gen` 仍是唯一动画接口；本日没有第三个契约。

---

## 5. CLI 变更

| 新增参数 | 默认 | 说明 |
|---|---|---|
| `--weights` | `auto` | `uniform`（全 255，= Day-2）\| `auto`（自动生成）\| `file`（配合 `--weights-file`） |
| `--weight-strength` | `0.8` | ∈ [0, 1]；0 等价 uniform，且必须逐位复现 Day-2 |
| `--weight-min` | `64` | 自动权重下限 ∈ [1, 255)；想加大"脸 vs 背景"对比就调小它 |
| `--weights-file` | 空 | `--weights file` 时的外部权重图（灰度图或 `.npy`） |
| `--save-weights` | 空 | 把权重存为 `.npy` 并另存热图 png |
| `--source-crop-x` / `--source-crop-y` / `--source-zoom` | 空 | 源图独立裁切；空时回退共享 `--crop-x/--crop-y/--zoom` |
| `--target-crop-x` / `--target-crop-y` / `--target-zoom` | 空 | 目标图独立裁切；同上 |

参数校验：`--weight-strength` 夹到 [0,1] 并 warning；`--weight-min` 夹到 [1,254]；`--weights file` 且 `--weights-file` 为空 → 返回 2；裁切参数范围沿用 Day-1（`x/y ∈ [-1,1]`，`zoom ≥ 1`，越界夹取 + warning）。

命令示例：

```bash
# A/B：同一对图、同一 seed，只看权重
python -m ppm.cli -s assets/source.jpg -t assets/target.jpg --weights uniform --out out/uniform.png
python -m ppm.cli -s assets/source.jpg -t assets/target.jpg --weights auto --weight-strength 0.8 --out out/weighted.png --save-weights out/weights

# 构图：把目标脸放大，眼距拉到 25 格以上
python -m ppm.cli -s assets/source.jpg -t assets/target.jpg --target-zoom 1.8 --out out/weighted_zoom.png
```

日志（在 Day-2 基础上多一行权重摘要）：

```
[ppm] weights=auto  strength=0.80  w_min=64  mean=187.4  min=113  max=255
[ppm] algorithm=swap  side=128  n=16384  P=13  seed=0  swaps=8n
[ppm] gen=345  max_dist=2  swapped=3  cost=3.204e9  elapsed=96.3s
[ppm] wrote out/weighted.png, out/weighted_contact.png, out/weights.png
```

`uniform` 模式的权重行写成 `weights=uniform  mean=255  min=255  max=255`。

---

## 6. 数值边界（为什么权重上限是 255，不是"越高越好"）

| 项 | 表达式 | Day-2（w=255） | Day-3（w≤255） |
|---|---|---|---|
| 色差项上限 | `w_max · 3 · 255²` | 4.97×10⁷ | 仍 4.97×10⁷（w≤255） |
| 空间项上限 | `(P · 2·127²)²` | 1.76×10¹¹ | 不变 |
| 单次 `cost` 上限 | — | ≈ 1.76×10¹¹ | 不变 |
| 全图总代价 | — | ≈ 2.9×10¹⁵ | 不变 |
| 有效位移半径 `d*` | `(C_max / P²)^(1/4)` | 23.3 格 | 不变 |

三条推论，写进报告能直接用：

1. **w ≤ 255 不是保守，是设计。** 如果把"脸上权重"放大到 512 来加强效果，`C_max` 翻倍 → `d*` 变成 27.7 格，等价于偷偷把 `P` 调小（`d* ∝ w_max^(1/4)`）。想加大"脸 vs 背景"的对比，**调小 `w_min`（把下限拉低），不要抬高上限**——这样全图最坏情况的边界论证原封不动。
2. **`w[t] ≥ 1`。** 允许 w=0 会让该格色差项恒为 0，等于冻结成恒等；虽然语义上说得通（"完全不管"），但会让"置换与位移"统计出现大片零位移死区，徒增解释成本。下限 1 即可近似"不管"。
3. **`w` 仍是 int64。** 权重本身是小整数，但乘上 `Δrgb²`（最大 195 075）后进 `cost` 累加，继续走 int64；不要为了省内存把权重转成 int32 后在乘法里混用——numpy 的 int32 × int64 会提升到 int64，但若哪天有人把整条链路改回 int32，就是 Day-2 踩过的溢出坑。

另外提醒：`build_weights` 内部用 float64 计算完全没问题——它在热循环外，跑完一次性转成 int64 就与热路径无关。

---

## 7. 质量指标（在 Day-2 第 7 节基础上扩展）

保留 Day-2 的三项（低频对齐、高频保留、位移 mean/p90），新增"按权重分区"的对照，用来回答"权重到底有没有把注意力放到脸上"：

| 指标 | 计算 | 期望（auto vs uniform） |
|---|---|---|
| 高权区低频对齐 | `corrcoef(low_out, low_target)`，只取 `w >= 200` 的格子 | auto **高于** uniform（脸更清楚） |
| 低权区高频保留 | `corrcoef(high_out, high_source)`，只取 `w <= 128` 的格子 | auto **不低于** uniform（背景还是原图） |
| 高权区平均位移 | `mean(d_t)`，`w >= 200`，`d_t = ‖x_t − x_{a[t]}‖` | 显著大于全图均值（高权重"愿意付位移代价"） |
| 权重统计 | mean / min / max / `frac(w>=200)` | 记录；`frac>=200` 应在 0.15–0.45，太稀疏说明 gamma 太大或边缘阈值太高 |

阈值说明沿用 Day-2 原则：**先跑一次记录真实数值，再写死进测试**；不要先定数再凑结果。分区阈值 `200 / 128` 是建议值，跑完看分布可调。

`metrics.md` 格式（两行对照，直接当报告第一张表）：

```
| weights | strength | low_freq_all | low_freq_hi | high_freq_lo | disp_mean | disp_hi | frac_w>=200 |
| uniform | -        | 0.82         | 0.79        | 0.51         | 14.2      | 14.2    | 1.00        |
| auto    | 0.8      | 0.84         | 0.86        | 0.56         | 11.8      | 20.4    | 0.31        |
```

---

## 8. 性能预算

| 项 | 预算（128×128） | 说明 |
|---|---|---|
| `build_weights` | < 20 ms | 1 次 GaussianBlur + 1 次 Sobel + 若干逐元素运算，全是 numpy |
| `swap_assignment`（auto 权重） | 与 Day-2 同量级（±5%） | 热循环仍是 4 次 `cost` 求值，只是 `w[t]` 从常量变成数组读 |
| 峰值内存 | 不变（< 50 MB） | 权重是 `(n,) int64` = 128 KB |
| 调参规则 | 32×32 / 64×64 上扫参数，128 只出最终图 | 与 Day-2 相同 |

---

## 9. 验收标准（全部可机器判定）

### 9.1 权重图的形状、类型、范围、确定性
```python
w = build_weights(tgt)
assert w.shape == (n,) and w.dtype == np.int64
assert 1 <= w.min() and w.max() <= 255
assert np.array_equal(w, build_weights(tgt))          # 确定性
```

### 9.2 uniform 回归（最重要的一条）
```python
w0 = build_weights(tgt, strength=0.0)
assert np.all(w0 == 255)
a1 = swap_assignment(src, tgt, seed=0)                # weights=None
a2 = swap_assignment(src, tgt, seed=0, weights=w0)    # 显式全 255
assert np.array_equal(a1, a2)                         # 与 Day-2 逐位一致
```
这条同时验证了"权重接入没有改动主循环的随机序列"。

### 9.3 权重确实进了代价
```python
# 同一对 (t, s)，色差非零时，权重越大 cost 越大，且差值恰为 (w1-w0)*Δrgb²
```

### 9.4 合成图方向性
128×128 黑底 + 中心白圆盘：
```python
assert w[center] > w[corner]
assert w[ring_edge] > w[corner]
assert w.min() >= 1 and w.max() <= 255
```

### 9.5 32×32 上权重产生可观测差异
同 seed、同其他参数：`uniform` 与 `auto(strength=0.8)` 的 assignment **不相同**；且 on_gen 记录的加权总代价单调非增（注意：单调断言必须用**同一份 w** 计算，不能拿 uniform 的总代价去断言 auto 的运行）。

### 9.6 既有不变量全部保持
Day-1 的 9.1/9.2（置换性、像素多重集守恒）、Day-2 的 9.1–9.4（置换性、代价单调、可复现、位移有界）在 `--weights auto` 下全部仍须通过。

### 9.7 CLI 与产物
- `--weights uniform|auto|file` 三条路径都能跑通；
- `--save-weights out/weights` 产出 `out/weights.npy` 与 `out/weights.png`；
- 四联图 `weighted_contact.png` 存在、四格内容正确（源 / 目标 / 权重 / 结果）；
- `--source-zoom` 与 `--target-zoom` 互相独立：只改 target 侧时源图裁切结果不变（日志里的 `crop` 尺寸/描述可查）。

### 9.8 目视（最终判据）
auto(0.8) vs uniform 并排：**五官/脸部边缘更清晰，背景更接近源图纹理**；若只有前者变而没有后者变，检查 `w_min` 是否太大（strength 插值后背景权重没降下来）。

---

## 10. 任务拆解（建议按此顺序提交，每步可独立验证）

| # | 任务 | 交付 | 预估 |
|---|---|---|---|
| 1 | `weights.py`：`build_weights` + 合成图自检 | 9.1、9.4 两条测试绿 | 45 min |
| 2 | 接入 `swap_assignment`（入口校验）+ uniform 回归 | 9.2、9.3、9.5 绿 | 25 min |
| 3 | CLI：权重参数 + 每图裁切 + 日志行 | 三条命令可跑 | 35 min |
| 4 | 产物：`weights.png`、四联图、`metrics.md` 分区指标 | 一份 uniform/auto 对照表 | 30 min |
| 5 | `tests/test_weights.py`（9.1–9.6）+ 回归 Day-2 测试 | 新测试 32×32 上 < 30 s | 35 min |
| 6 | A/B 实验：strength × zoom 两组扫描，填表 | 第 11 节的表填完 | 45 min（多为等 128 出图） |

提交信息建议：`feat(weights): auto importance map (edge + center prior, int64)`、`feat(cli): per-image crop and weight strength`、`test(weights): uniform regression and determinism`。

---

## 11. 参数敏感性与实验设计（写进报告的核心素材）

### 11.1 权重强度扫描（固定图对、固定 seed）

| `strength` | 预期现象 | 用途 |
|---|---|---|
| 0 | 全 255，= Day-2 基线 | 对照组，必须逐位一致 |
| 0.4 | 背景略"松"，五官略清晰 | 保守档 |
| **0.8** | 默认；五官更清楚、背景更像源图 | 候选默认 |
| 1.0 | 背景权重压到 `w_min`，背景几乎不动 | 极端档，证明权重的"保背景"作用 |

### 11.2 构图（`--target-zoom`）扫描

| `target-zoom` | 现象 | 说明 |
|---|---|---|
| 1.0 | 眼距约 25–35 格（若原图正脸占比小则不足） | 基线 |
| 1.8 | 眼距 40+ 格，五官明显更可辨 | 推荐；代价是目标图边缘被裁掉 |
| 2.5 | 只剩脸，背景结构丢失 | 过度，用于展示"分辨率阈值"不是唯一因素 |

### 11.3 失败模式与对策（写在文档里，省得以后排查）

| 症状 | 最可能原因 | 对策 |
|---|---|---|
| 权重图一片亮、几乎全 255 | `gamma` 太大或 `w_min` 太高 / strength 太小 | 看 `frac(w>=200)`，降到 0.15–0.45；调小 `w_min` |
| 脸没浮出来、背景也没变 | 目标脸没居中 → 中心先验把权重撒到空处 | `--weights uniform` 先确认脸能出来，再用 `--target-crop` 把脸居中 |
| 输出变成"背景冻结" | `w_min` 过小（如 8）+ strength 1.0 | `w_min` 回到 64；或降 strength |
| 脸清楚了但边缘有锯齿/空洞 | 高权区集中在边缘但权重过渡太硬 | 加 `blur_sigma`（4→8）让权重场更平滑，或降 strength |
| `--weights file` 传灰度图结果不对 | 图不是 1:1 或 channel 不是 L | `load_weights` 统一 `convert("L")` 后 resize 到 `side` |

---

## 12. `AGENTS.md` 追加条目

```
## Day-3 追加约束
- 权重 w 为 (n,) int64，范围 [1, 255]；禁止 >255（会改变 C_max 与 int64 边界论证，等价于调小 P）。
- w[t] 只乘色差项；不得改为乘总代价；不得改 cost 公式与 swap_assignment 主循环结构/随机序列。
- 权重生成只允许 numpy + PIL；禁止 opencv/scipy/人脸模型；必须确定性（无随机数）。
- --weight-strength 0 必须逐位复现 Day-2 的同 seed 结果（全 255 回归，测试 9.2 必须绿）。
- 每图独立裁切：source 与 target 各自 (crop_x, crop_y, zoom)；未指定时回退共享 --crop-x/--crop-y/--zoom；仍先裁后缩放。
- 新增代码只允许放在 src/ppm/weights.py 与 CLI 组装处；不改 apply_assignment / io 既有函数签名 / 渲染层。
- 调权重与裁切参数在 32/64 上做，128 只出最终图。
- 总代价单调断言必须用同一份 w 计算（不能拿 uniform 的 total cost 断言 auto 的运行）。
```

---

## 13. Day-3 结束应能回答

1. auto 权重是否让"高权区低频对齐"超过 uniform？涨了多少？背景指标有没有掉？
2. 高权区平均位移是否显著大于低权区？（验证理论预测："高 w = 愿意付位移代价"）
3. `strength` 与 `target-zoom` 的推荐默认是多少？依据是哪一行指标？
4. `frac(w>=200)` 落在什么区间？权重场的空间分布长什么样（中心 + 边缘是否真的是主体）？
5. 加权 run 的耗时与 Day-2 差异是否在 ±5%？（Day-4 numba 提速的对照分母）
6. Day-4 动画：`on_gen(gen, assignment, swapped)` 每代拿到的是完整置换，能否直接驱动 345 代的播放？若帧太多需要抽样（如每 3 代取一帧），插值方式是什么（建议：像素位置线性插值，不是置换插值）？