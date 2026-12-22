# 像素重排 · Day-2 MVP 开发文档

> 目标读者：Trae / Cursor 等 AI IDE 的 Builder 模式，以及写代码的人。
> 前置：Day-1 已通过验收（`rank_assignment` 可用，`apply_assignment` 与 IO 层不动）。
> 用法：与 Day-1 文档并列放在 `docs/mvp-day2.md`，`AGENTS.md` 追加第 10 节条目。
> 核心约束不变：**`assignment` 是唯一算法契约**，`(n,) int32`，语义 `assignment[t] = s`。Day-2 只新增一个 `swap_assignment`，渲染层一行不改。

---

## 1. Day-1 留下的结论（Day-2 的输入）

Day-1 的排序映射在数学上只是一次**全局单调色调映射**：它把目标图的亮度直方图换成源图的，位移无上限，色度被打散到全图。因此输出必然读成"原图 + 滤镜"，不可能出现"源图身份 + 目标轮廓"的叠加效果。

要同时得到两个效果，必须满足：

- **位移有界** → 局部色度与纹理跟着走 → 原图还认得出（source 身份保留）
- **局部明暗被对齐目标** → 目标轮廓从明暗关系里浮出来（face 浮现）

这两件事的解药是同一条：在代价函数里加入**空间项**，再在这个代价下搜索一个**位移有界的置换**。这就是原作默认的 "Genetic" 算法。

---

## 2. Day-2 范围

### 必做
1. 实现带空间项的代价函数 `cost(t, s)`，`int64` 全程，惰性求值。
2. 实现 2-opt 交换搜索（原作称 Genetic，实为 pairwise-swap 局部搜索 + 窗口退火）。
3. CLI 增加 `--algorithm rank|swap`，两种算法输出可直接对比。
4. 通过第 9 节不变量测试；产出 A/B 对照图与指标表。
5. 固定随机种子，同一输入同一输出（可复现）。

### 明确不做
- ❌ 匈牙利 / Kuhn–Munkres（精确解，128×128 不可行）
- ❌ GUI、动画、视频、GIF
- ❌ 自动生成重要性掩码（Day-3；本日 `w` 全为 255）
- ❌ numba / Cython / GPU。**但要把性能结构留好**（第 8 节），Day-4 再提速
- ❌ 任何 N×N×N×N 矩阵

### 可选（不阻塞验收）
- `--save-assignment PATH`：把 `assignment` 存 `.npy`，便于续跑与 Day-4 复用
- `--max-gen N`：代数上限，防止调参时跑飞

---

## 3. 算法规范（逐字实现）

### 3.1 数据准备（一次，循环外）

```python
SIDE = 128
n = SIDE * SIDE

pos_x = np.tile(np.arange(SIDE, dtype=np.int64), SIDE)      # (n,) 每格的列号
pos_y = np.repeat(np.arange(SIDE, dtype=np.int64), SIDE)    # (n,) 每格的行号
src   = src_img.reshape(-1, 3).astype(np.int64)             # (n, 3)
tgt   = tgt_img.reshape(-1, 3).astype(np.int64)             # (n, 3)
w     = np.full(n, 255, dtype=np.int64)                     # 重要性掩码，Day-2 均匀
P     = 13                                                  # proximity_importance
```

`src_img` / `tgt_img` 必须是 Day-1 已裁切、已缩放到 `SIDE×SIDE` 的 `uint8` 结果，两者分辨率一致。

### 3.2 代价函数（与源码一致，符号别弄反）

```
cost(t, s) = w[t] * [(Rt-Rs)^2 + (Gt-Gs)^2 + (B t-Bs)^2]
           + ( P * [(xt-xs)^2 + (yt-ys)^2] )^2
```

- `t`：目标格子（决定"这个位置该多亮"），`s`：源像素（决定"拿谁的颜色"）
- 空间项是**四次方**，不是二次：不要"化简"成 `P²·d²`，那会把有效位移半径放大到几百格，等于把 Day-1 的毛病重写一遍
- 权重 `w[t]` 乘在**色差**上（不是乘在总代价上）。乘错位置会让 `w` 失去"局部保真"的作用

标量实现（性能关键，见第 8 节）：

```python
def cost(t, s, sx, sy, sr, sg, sb, tx, ty, tr, tg, tb, w, P):
    dr = tr[t] - sr[s]; dg = tg[t] - sg[s]; db = tb[t] - sb[s]
    c = w[t] * (dr * dr + dg * dg + db * db)
    dx = tx[t] - sx[s]; dy = ty[t] - sy[s]
    d = dx * dx + dy * dy
    return c + (P * d) * (P * d)
```

把 RGB 拆成 6 个 Python `list`/`array` 传参，是为了避开每次调用都走 numpy 的数组开销。这一步是 128×128 跑得动的分水岭。

### 3.3 初始解
`assignment = arange(n)`，即恒等（每个像素先待在自己原位）。与原作一致：此时空间项为 0，色差项最大，搜索从"最不像目标、但最像自己"的点出发。

> 可选实验：用 Day-1 的 `rank_assignment` 作初始解（A/B 各跑一次）。理论上空间代价极高，收敛更慢，但可能跳出更好的局部最优。记录数据，不预设结论。

### 3.4 交换搜索（主循环）

```python
a = np.arange(n, dtype=np.int32)
rng = np.random.default_rng(seed)          # 必须固定 seed
max_dist = SIDE                            # 窗口从整图开始
gen = 0
while True:
    gen += 1
    swapped = 0
    for _ in range(SWAPS_PER_PIXEL * n):                      # 默认 8*n
        i = int(rng.integers(n))
        ix, iy = pos_x[i], pos_y[i]
        jx = min(max(ix + int(rng.integers(-max_dist, max_dist + 1)), 0), SIDE - 1)
        jy = min(max(iy + int(rng.integers(-max_dist, max_dist + 1)), 0), SIDE - 1)
        j = jy * SIDE + jx
        if j == i:
            continue
        old = cost(i, a[i], ...) + cost(j, a[j], ...)          # 两个位置当前总代价
        new = cost(i, a[j], ...) + cost(j, a[i], ...)          # 交换后的总代价
        if new < old:                                         # 严格小于
            a[i], a[j] = a[j], a[i]
            swapped += 1
    if max_dist < 4 and swapped < 10:
        break
    max_dist = max(2, int(max_dist * 0.99))
    if max_gen and gen >= max_gen:
        break
```

**六个必须遵守的点**

| 约束 | 违反后的症状 |
|---|---|
| 判据用**两个位置的总变化** `new < old` | 单个位置改善、另一个恶化，总代价不降，画面持续抖动且不收敛 |
| 严格 `<`，不要 `<=` | 平局交换导致永不终止，`swaps` 数恒大于阈值 |
| `max_dist` 从 `SIDE` 起步 | 从 4 起步会锁死在邻域，脸永远不出来 |
| 窗口是**方形邻域**（`jx/jy` 各自夹取） | 一维窗口会让图案沿一个方向拖成拉丝 |
| 交换后 `a[i], a[j]` 同时更新 | 只更新一半会把置换破坏成重复/缺失 |
| `int64` 全程 | `int32` 在 `(13·d²)²` 上溢出（最大 1.76×10¹¹ > 2.1×10⁹），代价变负 → 接受任意交换 → 输出纯噪声 |

### 3.5 终止与产物
收敛判据严格照原作：`max_dist < 4` 且单代交换数 `< 10`。此时输出 `a`，`apply_assignment` 直接渲染。

---

## 4. 接口契约（在 Day-1 基础上新增）

```python
# src/ppm/mapping.py
def rank_assignment(source: np.ndarray, target: np.ndarray) -> np.ndarray: ...   # Day-1，不动

def swap_assignment(
    source: np.ndarray,
    target: np.ndarray,
    *,
    proximity: int = 13,
    swaps_per_pixel: int = 8,
    seed: int = 0,
    max_gen: int | None = None,
    init: str = "identity",          # "identity" | "rank"
    weights: np.ndarray | None = None,   # (n,) int64，None 视为 255
    on_gen: Callable[[int, np.ndarray, int], None] | None = None,  # 供 Day-4 复用
) -> np.ndarray:
    """返回 (n,) int32 置换。保证置换性；总代价随代数非增。"""
```

`on_gen(gen, assignment, swapped_count)` 这个回调是**给 Day-4 动画预留的唯一钩子**：动画只需要每代拿到当前置换做插值，不需要重算任何东西。现在不设计它，Day-4 必然回来重写主循环。

`apply_assignment`、`io.py`、`contact sheet` 全部不改。

---

## 5. CLI 变更

```bash
# A/B 对照（同一对图、同一 seed、同一 side）
python -m ppm.cli -s assets/source.jpg -t assets/target.jpg --algorithm rank --out out/rank.png
python -m ppm.cli -s assets/source.jpg -t assets/target.jpg --algorithm swap --out out/swap.png
```

| 新增参数 | 默认 | 说明 |
|---|---|---|
| `--algorithm` | `swap` | `rank` \| `swap` |
| `--proximity` | 13 | 即 `P`；范围 1–60，超出夹取并 warning |
| `--swaps-per-pixel` | 8 | 每代交换尝试数 = 该值 × n；128 上想更快就用 numba 再调 128 |
| `--seed` | 0 | 固定，写进日志 |
| `--max-gen` | 空 | 代数上限 |
| `--save-assignment` | 空 | 存 `.npy` |

日志格式（第三行新增代价与代信息，便于跨版本对比）：

```
[ppm] algorithm=swap  side=128  n=16384  P=13  seed=0  swaps=8n
[ppm] gen=312  max_dist=3  swapped=7  cost=3.204e9  elapsed=96.3s
[ppm] wrote out/swap.png, out/swap_contact.png
```

---

## 6. 数值边界（必须核对，不要靠直觉）

| 项 | 最大值 | 类型要求 |
|---|---|---|
| 色差项 `w·Δrgb²` | 255 × 195 075 ≈ 4.98×10⁷ | int64 |
| 空间项 `(P·d²)²` | `(13 × 32 258)²` ≈ 1.76×10¹¹ | **int64 必须**，int32 溢出 |
| 单次 `cost` 上限 | ≈ 1.76×10¹¹ | int64 |
| 全图总代价 | ≈ 2.9×10¹⁵ | int64 |

`1.76×10¹¹ / 4.98×10⁷ ≈ 3530`，说明**空间项能比色差项大三个半数量级**——这就是"位移被钉住"的算术根据。同理可反解有效位移半径：`(13d²)² ≤ 4.98×10⁷` 推出 `d ≈ 23 格`（约图宽 18%）。

---

## 7. 质量指标（双指标：低频看目标，高频看源图）

Day-1 的验收指标（与目标灰度相关）在 Day-2 会失效，因为空间项故意不追求逐点亮度一致。改用一对指标：

| 指标 | 计算 | 期望 | 含义 |
|---|---|---|---|
| 低频结构对齐 | 两图各自 8px 高斯模糊后取灰度，算 `corrcoef` | > 0.80 | 大结构来自目标（脸有没有浮出来） |
| 高频纹理保留 | 两图各自 `img - gaussian_blur(img, 2)`，算 `corrcoef`（与**源图**比） | > 0.45 | 局部纹理来自源图（原图还认不认得） |
| 位移分布 | `d = |a - arange(n)|` 的 mean / p90 | mean 显著小于 Day-1 | 位移是否有界 |

阈值是**待标定**的经验值：先跑通一次，记录实际数值，再把阈值写死进测试。不要先写测试再去凑结果——那样等于什么都没测。

高斯模糊用 `PIL.ImageFilter.GaussianBlur`，不引入 scipy。

---

## 8. 性能预算与提速路径

| 规模 | 每代耗时（标量 Python） | 收敛代数（经验） | 端到端 |
|---|---|---|---|
| 32×32（n=1024） | ~0.05 s | 200–500 | **< 30 s**，用于跑通与调参 |
| 64×64（n=4096） | ~0.3 s | 300–600 | 2–4 min |
| 128×128（n=16384） | ~1.0 s | 400–800 | 5–15 min |

规则：**先用 32×32 把效果和参数调对，再上 128**。128 只用于最终出图，不用于调参。

Day-4 提速的两条路（本日不做，但要保证可插拔）：
1. 把 3.4 的主循环整体搬进 `@numba.njit` 函数，输入全 `int64` array，速度提升 50–100 倍。
2. 或把循环移到 C 扩展 / Rust。

因此 3.4 里**不要**写任何 Python 对象（列表、字典、dataclass）进热路径，全部用裸数组与整数——否则 numba 化时要重写。

---

## 9. 验收标准（可机器判定）

### 9.1 置换性与守恒
沿用 Day-1 的两条：`sorted(a) == range(n)`；`apply_assignment` 后像素多重集不变。

### 9.2 总代价单调非增
逐代记录 `cost_total`，断言序列非增（允许相等）。任何一代上升即为 bug（判据写错或溢出）。

```python
costs = []
# ... on_gen 里 costs.append(total_cost(a))
assert all(costs[k + 1] <= costs[k] for k in range(len(costs) - 1))
```

### 9.3 可复现
同一 `seed`、同一输入、同一 `swaps_per_pixel`，两次运行 `np.array_equal(a1, a2)`。

### 9.4 位移有界
`mean(|a - arange(n)|) < 0.25 * SIDE`（128 上 < 32 格）。Day-1 的典型值在 40–80 格，两者必须能区分开。

### 9.5 效果（双指标）
第 7 节两条指标达标，且目视满足：**源图整体观感仍在，目标图轮廓可辨**。

### 9.6 A/B 对照产出
`out/rank.png`、`out/swap.png`、`out/ab_contact.png`（四联：源 / 目标 / rank / swap），以及一份 `out/metrics.md` 记录第 7 节三项数值。这份表就是课程报告的第一张实验数据。

---

## 10. 任务拆解

| # | 任务 | 交付 | 预估 |
|---|---|---|---|
| 1 | `cost()` 标量实现 + 数值边界单测 | `cost(t,s)`；断言 `(P=13, d²=32258)` 时返回值 > 1e11 且为 int | 30 min |
| 2 | `swap_assignment()` 主循环 + `on_gen` 钩子 | 32×32 能收敛，总代价单调 | 70 min |
| 3 | CLI 接入 `--algorithm/--proximity/--seed/--max-gen` | A/B 两条命令可跑 | 30 min |
| 4 | 四联对比图 + `metrics.md` 生成 | 一次跑出三张图 + 一张表 | 40 min |
| 5 | `tests/test_swap.py`（9.1–9.4） | 四条测试，32×32 上跑，全绿 < 60s | 40 min |
| 6 | 参数敏感性小实验 | `P ∈ {5, 13, 20, 40}` 四张图 | 30 min |

提交信息建议：`feat(cost): spatial penalty term (int64)`、`feat(mapping): 2-opt swap search with window annealing`、`test(swap): monotone cost + reproducibility`。

---

## 11. 参数敏感性（写进报告的核心实验）

同一对图、同一 seed，只改 `P`：

| `P` | 预期现象 | 用途 |
|---|---|---|
| 5 | 轮廓更像目标，但纹理碎、原图身份弱 | 说明空间项是"保身份"的旋钮 |
| **13** | 原作默认，两者平衡 | 基线 |
| 20 | 更像原图，脸只隐约可见 | 用户说"没效果"时的对照 |
| 40 | 几乎等于原图 | 反向极端，证明 `P→∞` 退化为恒等 |

这张表能直接回答"为什么我的图脸不明显"——不是算法坏了，是 `P` 选大了。

---

## 12. `AGENTS.md` 追加条目

```markdown
## Day-2 追加约束
- cost 全程 int64；禁止 int32 或 float 累加（(13·d²)² 最大 1.76e11，int32 会溢出）。
- 空间项必须四次方：(P·d²)²，不得化简为 P²·d² 或 P·d²。
- 交换判据是两位置总代价严格下降：cost(i,aj)+cost(j,ai) < cost(i,ai)+cost(j,aj)。
- max_dist 从 SIDE 起步，×0.99 衰减；终止条件 max_dist<4 且单代 swaps<10。
- 热循环内禁止 Python 容器对象（为 Day-4 numba 化保留可能）。
- 所有随机数走 np.random.default_rng(seed)，禁止全局 np.random。
- apply_assignment / io.py / contact sheet 不得修改；只替换 rank_assignment 的实现入口。
```

---

## 13. Day-2 结束应能回答

1. `P` 的双向极端（5 / 40）分别退化成什么？边界是否单调？
2. 128×128 的收敛代数与耗时基线是多少？（Day-4 用 numba 后的对照分母）
3. 低频/高频双指标的实际数值落在什么区间？（决定 Day-3 自动权重图的目标）
4. `on_gen` 钩子拿到的中间置换，是否足以驱动动画？若不足以，Day-4 需要补什么？
