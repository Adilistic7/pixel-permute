# 像素重排 · Day-6 MVP 开发文档

> 目标读者：Trae / Cursor 等 AI IDE 的 Builder 模式，以及写代码的人。
> 前置：Day-1 ~ Day-5 均已通过验收（CLI、numba 引擎、两套动画、PySide6 桌面应用可用）。
> 用法：与前面文档并列放在 `docs/mvp-day6.md`，`AGENTS.md` 追加第 12 节条目。
> 核心约束不变：**Day-6 不改任何算法**——代价函数、权重公式、窗口衰减、终止判据、PRNG、`assignment` 契约、CLI/GUI 默认参数（side=128、P=13、strength=0.8）一个都不动。Day-6 只做三件事：**统一指标口径、做对照与敏感性实验、整理交付材料**。

---

## 1. Day-5 留下的状态与 Day-6 的动机

Day-5 之后，这个项目已经"能演示"了：一条命令或一个窗口，128×128 几秒出图，两套动画随手播。但作为毕业项目它还缺三样"证据"：

1. **证明启发式够好**。我们一直在说"精确解 n³ 不可行，所以用 2-opt + 退火"，但从来没有给出"启发式离最优差多少"的数字。原作有 Optimal（匈牙利）选项，我们也要在小图上算一次，拿 **gap** 说话。
2. **证明参数不是拍脑袋**。`P=13`、`strength=0.8`、`side=128` 目前是"文档里定的默认值"。答辩一定会被问"换个 P 会怎样"——需要一张敏感性表/曲线来回答。
3. **口径统一 + 可复现**。现在指标散落在 CLI 的 `metrics.md`、GUI 的 `build_meta`、Day-4 日志里；README 也还是骨架。需要一份唯一的 `metrics.py`、一个能一键重跑的实验目录、一份能交给老师的 README/复现说明/报告大纲/答辩问答。

> 一句话原则：**Day-6 不生产新功能，只生产证据。** 所有脚本都在 `experiments/` 下，允许引入仅实验用的可选依赖 `scipy`（求最优解）与 `matplotlib`（画曲线），**运行时依赖（numpy / Pillow / numba / PySide6）一个不加**。

---

## 2. Day-6 范围

### 必做

1. **`src/ppm/metrics.py`**（新，唯一指标口径）：
   - `luma`、`gaussian_blur`（纯 numpy 可分离高斯，reflect 边界，不依赖 scipy/PIL 的滤波）
   - `dual_band(source, target, result)` → `low_align`、`high_retain`、`psnr`
   - `displacement_stats(assignment, side)` → `mean_disp`、`max_disp`、`disp_p95`、`mean_disp_norm`
   - `weight_region_stats(source, target, result, weights, side)` → `frac_w_ge200`、`low_align_hi`、`high_retain_lo`、`mean_disp_hi`
   - `evaluate(source, target, assignment, *, weights=None, proximity=13)` → 汇总 dict（内部自己调 `apply_assignment` 和 `mapping.total_cost`，保证口径一致）
   - **去重**：CLI 的 `metrics.md` 生成改为调用 `metrics.evaluate(...)`；GUI 的 `build_meta` 改为调用同一函数。数值以 `metrics.py` 为准（若与旧实现有差异，只在 CHANGELOG 里记一条口径统一，不改算法）。
2. **`src/ppm/optimal.py`**（新，仅实验/测试用）：
   - `optimal_assignment(source, target, *, proximity=13, weights=None) -> (assignment, J_opt)`：构 n×n int64 代价矩阵 → `scipy.optimize.linear_sum_assignment` → 返回 `col_ind` 作为 `assignment`（`a[t]=s`）。
   - **规模闸门**：`side > 32` 直接 `raise ValueError`（n=1024 时矩阵 1024²×8 B ≈ 8.4 MB；side=64 → 64 MB 起跳，不做）。
3. **`experiments/` 实验目录**：
   - `common.py`：工况定义（输入图对）、配置哈希 `run_id`、`runs.csv` 追加写、结果目录布局；
   - `eval_gap.py`：启发式 vs 最优解 gap；
   - `sweep_p.py`：P 敏感性；
   - `sweep_weights.py`：strength 敏感性；
   - `sweep_side.py`：边长 / 耗时缩放；
   - `sweep_seed.py`：随机种子方差；
   - `run_all.py`：顺序跑全部 + 生成 `summary.md`；
   - `make_report_figs.py`：生成报告用 4 张图到 `report/figs/`。
4. **交付文档**：`README.md`（重写）、`docs/REPORT_OUTLINE.md`（报告/论文大纲，章节 ↔ 理论手册 ↔ 图/表）、`docs/DEFENSE_QA.md`（12 道答辩问答+要点）、`REPRODUCE.md`（从零复现步骤 + 环境锁定）。
5. **依赖声明**：`pyproject.toml` 增加可选依赖 `eval = ["scipy>=1.11", "matplotlib>=3.8"]`；`requirements.txt` 不变；新增 `constraints.txt`（`pip freeze` 快照，含版本号）。
6. **验收**：第 10 节全部通过（含 metrics 构造单测、最优解暴力对拍、gap 非负不变量、重跑逐位一致）。

### 明确不做

- ❌ 改动任何算法/默认参数/CLI 参数/GUI 行为
- ❌ 引入新的运行时依赖（scipy/matplotlib 只能出现在 `eval` extras 与 `experiments/`、`tests/` 中，`src/ppm/` 里出现 `import scipy` 即打回）
- ❌ 自动调参/把实验里"最好看"的参数写成新默认值（默认仍是 P=13、strength=0.8、side=128；想要新参数，在报告里写"建议值"，不动代码）
- ❌ 训练/微调任何模型、做视频编码、打包 exe
- ❌ 追求"论文级"实验数量：每个脚本只回答一个问题

### 可选（不阻塞验收）

- `experiments/results/runs.csv` 之外再导出 `runs.jsonl`（方便贴进报告）
- `CITATION.cff` 与 `LICENSE`（MIT，注明致敬 Spu7Nix/obamify 的 MIT 许可）
- 给 `report/figs/fig4_curves.png` 同时导出一份 SVG

---

## 3. 指标口径（逐字实现，`metrics.py` 是唯一权威）

所有指标都在 **side×side 分辨率**、**float64** 下计算；输入三张图都是 `(side, side, 3) uint8`，`result = mapping.apply_assignment(source, assignment)`。

### 3.1 亮度与高斯模糊

```
luma(I)[y,x] = 0.299·R + 0.587·G + 0.114·B            # 与 color.luminance 同式
gaussian_blur(A, σ):
    r   = ceil(3σ)
    k   = exp(−t²/(2σ²)), t ∈ [−r, r]；k /= k.sum()    # 1D 核
    pad A（reflect）→ 沿行卷积 k → 沿列卷积 k           # 可分离；纯 numpy，不用 scipy/PIL
```

σ 取值固定：`σ_low = max(1.0, side / 16)`（128 → 8.0，64 → 4.0，32 → 2.0）。

### 3.2 双频指标（Day-2 的正式版）

```
L(I) = gaussian_blur(luma(I), σ_low)          # 低频图：明暗大块与轮廓
H(I) = luma(I) − L(I)                          # 高频图：细节与纹理

low_align   = pearson( L(result), L(target) )  # 脸像不像：低频要对齐目标
high_retain = pearson( H(result), H(source) )  # 纹理还在不在：高频要保留源图
psnr        = 10·log10( 255² / MSE(result, target) )   # 仅作"反例"展示，不参与判定
```

`pearson(a, b) = cov(a,b) / sqrt(var(a)·var(b))`；任一方方差 < 1e-12 时返回 0.0。

阈值（沿用 Day-2 文档，作为"合格线"）：`low_align > 0.80`、`high_retain > 0.45`。

### 3.3 位移统计

```python
inv = np.empty(n, int32); inv[a] = np.arange(n, dtype=np.int32)   # inv[s] = 像素 s 的终点格
dx = pos_x[inv] - pos_x;  dy = pos_y[inv] - pos_y
mean_disp      = mean(sqrt(dx² + dy²))        # 单位：格
max_disp       = max(sqrt(dx² + dy²))
disp_p95       = percentile(sqrt(dx² + dy²), 95)
mean_disp_norm = mean_disp / side
```

阈值：`mean_disp_norm < 0.25`（Day-2 的"mean < 0.25·N"）。

### 3.4 加权分区指标（Day-3 的正式版）

```
hi = w >= 200      (若 hi 为空 → 相关指标返回 None)
lo = w <  100      (若 lo 为空 → 相关指标返回 None)

frac_w_ge200  = mean(w >= 200)                       # 期望 0.15–0.45（记录项，不设硬失败）
low_align_hi  = pearson( L(result)[hi], L(target)[hi] )   # 高权区低频对齐
high_retain_lo= pearson( H(result)[lo], H(source)[lo] )   # 低权区高频保留
mean_disp_hi  = mean_disp(hi)                              # 高权区平均位移
```

说明：分区上的皮尔逊相关就是把掩码内的格子平铺成一维再算，不带空间结构。

### 3.5 `evaluate()` 汇总的 key（`runs.csv` 的列）

`total_cost`（来自 `mapping.total_cost`）、`low_align`、`high_retain`、`psnr`、`mean_disp`、`max_disp`、`disp_p95`、`mean_disp_norm`、`frac_w_ge200`、`low_align_hi`、`high_retain_lo`、`mean_disp_hi`。

---

## 4. 最优解对照（`optimal.py`）

### 4.1 代价矩阵

```python
def build_cost_matrix(source, target, *, proximity=13, weights=None) -> np.ndarray:
    # source/target: (side, side, 3) uint8 → (n, 3) int64
    # 返回 (n, n) int64：M[t, s] = w[t]·Σ_c (T[t,c] − S[s,c])² + (P·((x_t−x_s)² + (y_t−y_s)²))²
    # 与 mapping.cost(t, s) 标量版必须逐项相等（10.1 对拍）
```

`side ≤ 32 → n ≤ 1024`，矩阵最大 8.4 MB。

### 4.2 求解与回填

```python
row, col = scipy.optimize.linear_sum_assignment(M)   # 内部转 float64 运算
a_opt = col.astype(np.int32)                          # 第 t 行选了第 s 列 → a[t] = s，方向与契约一致
J_opt = int(M[np.arange(n), a_opt].sum())             # 用 int64 原矩阵回算，避免浮点求和误差
```

**为什么 float64 不会算错**：单格代价上限 `1.7586e11 < 2⁵³ ≈ 9.0e15`；n=1024 时总代价上限 `1024 × 1.7586e11 ≈ 1.80e14 < 2⁵³` —— 全部整数在 double 里精确可表示，求出的指派是真最优；`J_opt` 仍用 int64 回算。

### 4.3 gap 定义

```
gap_abs = J_heur − J_opt          # 不变量：必须 ≥ 0；若 < 0 → 说明启发式有 bug 或两边代价口径不一致，直接 fail
gap_pct = gap_abs / J_opt × 100
```

报告里同时记录：两边各自的 `low_align / high_retain / mean_disp`、耗时、代数。

---

## 5. 实验设计（`experiments/`）

### 5.1 目录与归档约定

```
experiments/
├─ common.py            # 工况、run_id、写 runs.csv、结果目录
├─ eval_gap.py  sweep_p.py  sweep_weights.py  sweep_side.py  sweep_seed.py
├─ run_all.py           # 顺序跑全部 → experiments/results/summary.md
├─ make_report_figs.py  # → report/figs/fig1..fig4
└─ results/
   ├─ runs.csv          # 所有单次运行的汇总表（一行一次运行）
   ├─ summary.md        # 按实验分组的 markdown 表
   └─ <script>/<run_id>/{config.json, metrics.json, result.png, contact.png}
report/figs/
```

- `run_id = script 名 + 配置哈希前 8 位`（哈希对象：side、proximity、weights_mode、weight_strength、weight_min、seed、engine、init、max_gen、输入图 sha1 前 16 位）。
- **每条记录必须含 seed 与 engine**；`runs.csv` 列顺序固定（见 3.5 的 key + 前面加 `run_id, script, side, proximity, weights_mode, weight_strength, weight_min, seed, engine, gens, elapsed_s, gap_pct`）。
- 工况输入：默认 `assets/source.jpg` + `assets/target.jpg`；`eval_gap.py` 为了快，用 `--side 16/24/32` 对应侧把原图 resize 后的结果（同一条 `io.resize` 链路），**不要**另外造图。

### 5.2 五个实验（每个只回答一个问题）

| 脚本 | 回答的问题 | 自变量 | 固定项 | 运行数 | 预计耗时 |
|---|---|---|---|---|---|
| `eval_gap.py` | 启发式离最优差多少？ | `side ∈ {16, 24, 32}` × `P ∈ {13, 20, 40}` | seed=0，weights=auto（side≥24 时）或 uniform，engine=numba | 9 启发式 + 9 最优 | ~1–3 min |
| `sweep_p.py` | P 怎么影响"像脸"与"像自己"？ | `P ∈ {8, 10, 13, 16, 20, 26, 32, 40}` | side=128，seed ∈ {0,1,2}，weights=auto(0.8)，engine=numba | 24 | ~3–4 min |
| `sweep_weights.py` | 权重强度怎么权衡？ | `strength ∈ {0, 0.25, 0.5, 0.75, 1.0}` × `w_min ∈ {64, 128}` | P=13，side=128，seed=0 | 10 | ~1 min |
| `sweep_side.py` | 边长与耗时怎么缩放？ | `side ∈ {64, 128, 192, 256}` | P=13，seed=0，auto(0.8) | 4 | ~1 min（256 约 15–25 s） |
| `sweep_seed.py` | 随机种子带来的抖动多大？ | `seed ∈ {0,1,2,3,4}` | 默认参数（P=13、0.8、128） | 5 | ~1 min |

合计 52 次运行，**`run_all.py` 端到端预算 < 10 min**。

### 5.3 `eval_gap.py` 特别注意

- side=16/24 时不做权重（`uniform`），避免 `frac_w_ge200` 小样本噪声；side=32 用 auto。
- 最优解只算一次一个 `(side, P)`，和启发式同 `weights`、同 `proximity`。
- 结果表列：`side, P, J_opt, J_heur, gap_abs, gap_pct, gens_heur, elapsed_heur, elapsed_opt, low_align_opt→heur, high_retain_opt→heur, mean_disp_opt→heur`。
- **不设 gap 的硬阈值**（我们不预设结论），但 `gap_pct > 30` 时在 summary 里加一行 ⚠ 提示人工复查（退火代数学/实现口径）。

### 5.4 `sweep_p.py` / `sweep_weights.py` 的聚合

每组重复（3 seeds 或 2 个 w_min）输出 `mean ± std`（std 为总体标准差即可），写入 `summary.md`。`sweep_p.csv` 是画曲线的直接输入。

### 5.5 `make_report_figs.py` 的 4 张图

1. `fig1_pipeline.png`：四联图 —— 源图 | Day-1 排序映射结果 | Day-2 无权重 2-opt 结果 | Day-3/4 加权最终结果（横向拼，8px 白边，无文字，复用 `io.make_contact_sheet` 风格）。
2. `fig2_process_strip.png`：过程关键帧 `gen ∈ {0, 50, 100, 200, 300, final}` 六联（从同一次运行的 snapshots 取，PIL 默认字体在每格左上角标 `gen=…`，ASCII）。
3. `fig3_fly_strip.png`：飞行帧 `t ∈ {0, 0.25, 0.5, 0.75, 1}` 五联。
4. `fig4_curves.png`：横轴 P，三个子图：`low_align`、`high_retain`、`mean_disp_norm`，带误差棒（±std），并在 P=13 画一条竖虚线（默认值）。

（若没有 matplotlib 则 `fig4` 输出 CSV 并提示安装 `pip install -e ".[eval]"`。）

### 5.6 结果怎么解读（写结论时对照"假设"，不要预写结论）

以下都是**待实测验证的假设**；只有 `runs.csv` 里的数字支持哪条，报告里才写哪条：

- H1（P↑，越保守）：`high_retain ↑`、`mean_disp_norm ↓`、`low_align ↓`；
- H2（strength↑，权重越"势利"）：高权区 `low_align_hi ↑`、低权区 `high_retain_lo ↑`，但对整体 `low_align` 的影响可能不单调（权重归一化的效果）；
- H3（side↑）：单次耗时大致超线性增长（提议次数 ∝ n，代数随衰减到 4 而增加，log 级），且 `low_align` 上限受分辨率影响——报告只写实测值；
- H4（seed 抖动）：默认参数下 5 个 seed 的 `low_align` 极差应远小于 P 变化带来的差异（否则说明搜索还太不稳定，要回看代数/温度）；
- H5（PSNR）：加权后的最终结果 PSNR 往往**低于**排序映射/无权重版本——这正是"PSNR 不适用"的实证素材，可与理论手册 §10 呼应。

---

## 6. 交付文档

### 6.1 `README.md`（重写，一页讲完）

顺序固定：一句话定位（复现 Spu7Nix/obamify 的像素重排：把任意源图的像素重排成目标图的样子，并本地展示变换过程）→ 效果动图（`out/anim/fly.gif` 链接）→ 安装（`pip install -e .`，`pip install -e ".[gui]"`，`pip install -e ".[eval]"`）→ 快速开始（CLI 一条、GUI `python -m ppm.gui` 一条）→ 参数表（`--side --proximity --weights --weight-strength --engine --anim` 等默认值）→ 算法三句话 + 三个数字（`d*≈23.3`、`345 代`、`n³≈4.4×10¹²`）→ 项目结构树 → 实验结果摘要（指向 `experiments/results/summary.md`，列一张 4–6 行的总表）→ 复现（指向 `REPRODUCE.md`）→ 已知限制（启发式非最优、不支持 >256、GIF 256 色等）→ 许可与致谢（MIT；致敬 Spu7Nix/obamify 的 MIT 开源工作，链接 `https://github.com/Spu7Nix/obamify`）。

### 6.2 `docs/REPORT_OUTLINE.md`（报告/论文大纲）

| 章 | 内容 | 对应理论手册 | 图表 |
|---|---|---|---|
| 1 引言 | 问题、来源、贡献 | §1 | — |
| 2 问题定义 | 置换、代价函数、LAP vs QAP | §2–§4 | fig1 |
| 3 算法 | 排序映射 → 2-opt + 退火 → 权重场 | §5–§6 | fig1、fig2、Day-3 的 weighted_contact.png |
| 4 工程实现 | numba 内核、splitmix64、GUI、动画 | §10–§11 | — |
| 5 评测 | 指标口径、gap、P/strength/side/seed 敏感性 | §10–§11 | fig4 + summary 表 |
| 6 讨论 | 局限、与原作差异、失败案例（滤镜、权重上限、RNG） | §12–§13 | — |
| 7 结论 | 三个数字 + 结论 | — | — |

### 6.3 `docs/DEFENSE_QA.md`（12 问，每题 2–3 句要点 + 对应文档章节）

1. 为什么不是滤镜？（只搬不调色 + 位置项；第一版滤镜是排序映射的数学必然）
2. 为什么是线性指派不是 QAP？为什么不用精确解？（三个数字）
3. `P=13` 什么意思？怎么定的？（`d*≈23.3`，敏感性表）
4. 权重为什么上限 255？（等价于调 P，归一化刻度）
5. 为什么 2-opt 只重算两个格子？为什么一定终止？（O(1) 增量 + 严格下降 + 整数下界）
6. 窗口 `0.99` 和 `345 代` 怎么来的？
7. 启发式离最优差多少？（gap 表）
8. 为什么不看 PSNR / 为什么用双频指标？（H5 实证）
9. 为什么随机源从 `default_rng` 换成 splitmix64？（numba 限制 + 两引擎逐位一致）
10. 为什么不能 `parallel=True`？（串行依赖、写冲突）
11. 结果可复现吗？怎么保证？（同 seed 同 engine；GUI/CLI 对拍；run_id 哈希）
12. 和原作 obamify 的异同？（同：代价函数、2-opt+收缩窗口、权重图、裁切；异：Python/numba/PySide6 而非 Rust/egui/wgpu，动画路线是"录快照回放 + 飞行插值"而非 `drawing_process` 逐帧重跑）

### 6.4 `REPRODUCE.md`

从零到全部图表：环境（Python 3.11+、`pip install -e ".[gui,eval]"`、`constraints.txt`）→ 单次出图命令 → 动画命令 → GUI 启动 → `python experiments/run_all.py` → `python experiments/make_report_figs.py` → 预期产物清单与耗时（< 10 min）→ 如果数值与本文档不一致先查 `engine`（numba/py 不可混对）、再查 numpy 版本。

### 6.5 依赖声明

```toml
# pyproject.toml（节选）
[project.optional-dependencies]
gui  = ["PySide6>=6.6"]
eval = ["scipy>=1.11", "matplotlib>=3.8"]
```

`requirements.txt` 保持运行时四项（numpy / pillow / numba / PySide6）；`constraints.txt` 由 `pip freeze > constraints.txt` 生成并提交。

---

## 7. 接口契约（Day-6 新增）

```python
# src/ppm/metrics.py   ← 新文件（唯一口径）
def luma(img: np.ndarray) -> np.ndarray: ...                       # (H,W) float64
def gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray: ...  # reflect 边界、可分离
def dual_band(source, target, result) -> dict: ...
    # keys: low_align, high_retain, psnr
def displacement_stats(assignment, side: int) -> dict: ...
    # keys: mean_disp, max_disp, disp_p95, mean_disp_norm
def weight_region_stats(source, target, result, weights, side) -> dict: ...
    # keys: frac_w_ge200, low_align_hi, high_retain_lo, mean_disp_hi
def evaluate(source, target, assignment, *, weights=None, proximity=13) -> dict: ...
    # keys: total_cost + 以上全部（weights=None 时分区三项为 None）

# src/ppm/optimal.py   ← 新文件（仅实验/测试；import scipy 只允许出现在这里与 experiments/、tests/）
def build_cost_matrix(source, target, *, proximity=13, weights=None) -> np.ndarray: ...   # (n,n) int64
def optimal_assignment(source, target, *, proximity=13, weights=None) -> tuple[np.ndarray, int]: ...
    # 返回 (a_opt int32, J_opt int)；side > 32 抛 ValueError

# src/ppm/cli.py       ← 改动仅限：metrics.md 字段改由 metrics.evaluate() 产出；不新增/不改 CLI 参数
# src/ppm/gui/worker.py← 改动仅限：build_meta 改调 metrics.evaluate()；GUI 行为不变
# src/ppm/mapping.py   ← 若 total_cost 已存在则不动；若不存在，Day-5 已定义，此处禁止再造
```

**不变清单**：`swap_assignment`、`rank_assignment`、`build_weights`、`apply_assignment`、`io.*`、`fast.*`、`anim.*`、`cli` 参数与默认值、`gui` 布局与控件。

---

## 8. 数值与边界

| 项 | 值 |
|---|---|
| optimal 矩阵规模 | side ≤ 32（n ≤ 1024）；矩阵 ≤ 8.4 MB |
| optimal 精度 | 单格 ≤ 1.7586e11 < 2⁵³；总和 ≤ 1.80e14 < 2⁵³ → float64 精确 |
| gap 不变量 | `gap_abs ≥ 0`；为负即 fail（实现/口径错） |
| `sweep_side` 的 256 | n=65536；快照 346×65536×4 B ≈ 90.7 MB（在 `max_snapshots=1000` 内，单次运行即可释放）；耗时期望 4× 于 128 量级，必须实测 |
| `runs.csv` 数值格式 | 浮点保留 6 位小数；`total_cost`、`J_opt` 为整数原样写；`elapsed_s` 单列且**不参与**一致性比对 |
| 复现性 | 同一脚本两次运行：除 `elapsed_s` 外所有列逐字符相同（`run_id` 也应相同） |

---

## 9. 性能预算

| 项 | 预算 |
|---|---|
| `run_all.py`（52 次运行 + 聚合） | < 10 min（numba 引擎）；其中 `eval_gap` ≤ 3 min、`sweep_p` ≤ 4 min |
| `make_report_figs.py` | < 30 s（含一次 128 运行取快照） |
| `metrics.evaluate` 单次（side=128） | < 50 ms |
| `optimal_assignment`（side=32） | < 2 s（scipy Jonker–Volgenant，实测记录） |
| 额外运行时依赖 | 0 |

---

## 10. 验收标准（全部可机器判定）

### 10.1 metrics 构造测试（已知答案）
构造 32×32 假图：
- `result == target` → `low_align == 1.0`（±1e-9）、`psnr == inf`；
- `result == source` → `high_retain == 1.0`（±1e-9）；
- `assignment = identity` → `mean_disp == 0`、`max_disp == 0`、`mean_disp_norm == 0`；
- 随机置换：`mean_disp ≤ 0.5·side` 且 `disp_p95 ≥ mean_disp`；
- `weights = full(255)` → `frac_w_ge200 == 1.0`、`low_align_hi == low_align`（±1e-9）；`lo` 为空 → `high_retain_lo is None`；
- `gaussian_blur`：常数图模糊后不变（±1e-9）；对称核总权为 1（Σk == 1 ±1e-12）。

### 10.2 最优解正确性
- **暴力对拍**：`side=3`（n=9，9! = 362880 可枚举但稍慢）改用 `side=2`（4! = 24）与随机 `side=3` 用抽样 2 组：`build_cost_matrix` + `linear_sum_assignment` 的 `J_opt` == 暴力枚举的最小总代价；`a_opt` 满足 `sorted == range(n)`；`M[arange(n), a_opt].sum() == J_opt`。
- **与标量 cost 对拍**：`build_cost_matrix(S,T)[t,s] == mapping.cost(t,s,...)` 抽 200 对随机 `(t, s)` 全等。
- **闸门**：`optimal_assignment(side=64)` 抛 `ValueError`。

### 10.3 gap 不变量
`eval_gap.py` 的每一行输出 `gap_abs >= 0`；若 `< 0` 测试 fail。side=16/24/32 的 gap 值写进 `summary.md`。

### 10.4 全量可复现
`run_all.py` 连续跑两次：两次 `runs.csv` 去掉 `elapsed_s` 列后**完全一致**（`diff` 为空）；`run_id` 集合相同。

### 10.5 无算法回归
Day-1 ~ Day-5 的全部测试仍绿；`git diff --stat src/ppm/` 里不出现 `mapping.py / fast.py / weights.py / color.py / io.py / anim.py` 的实质改动（仅允许 `cli.py`、`gui/worker.py` 改为调 `metrics.evaluate`，以及新增 `metrics.py`、`optimal.py`）。

### 10.6 依赖边界
- `rg -n "import scipy|from scipy" src/ppm/` → 只允许命中 `optimal.py`，且 `optimal.py` 不得被 `cli.py / gui/` 导入；
- `rg -n "import matplotlib|from matplotlib" src/ppm/` → 无输出；
- `requirements.txt` 不含 scipy/matplotlib；`pip install -e .`（不带 extras）后 `python -m ppm.cli` 可跑。

### 10.7 产物齐全
以下文件存在且非空：`README.md`、`REPRODUCE.md`、`constraints.txt`、`docs/REPORT_OUTLINE.md`、`docs/DEFENSE_QA.md`、`experiments/results/runs.csv`、`experiments/results/summary.md`、`report/figs/fig1_pipeline.png`、`fig2_process_strip.png`、`fig3_fly_strip.png`、`fig4_curves.png`；`runs.csv` 行数 == 52（或脚本实际配置数），表头 == 固定列顺序。

### 10.8 时间预算
`time python experiments/run_all.py` < 600 s。

---

## 11. 任务拆解（按此顺序，每步可独立验收）

| # | 任务 | 交付 | 预估 |
|---|---|---|---|
| 1 | `metrics.py`：luma/gaussian_blur/dual_band/displacement/region/evaluate + 10.1 单测 | 10.1 绿 | 50 min |
| 2 | CLI 与 GUI `build_meta` 切到 `metrics.evaluate`；跑一遍 Day-3 回归看数值是否一致（不一致记 CHANGELOG） | 10.5 绿 | 25 min |
| 3 | `optimal.py`：代价矩阵 + LSA + 闸门 + 暴力对拍测试 | 10.2 绿 | 40 min |
| 4 | `experiments/common.py` + `eval_gap.py` + `sweep_seed.py` | gap 表、10.3 绿 | 45 min |
| 5 | `sweep_p.py` / `sweep_weights.py` / `sweep_side.py` + `run_all.py` 聚合 `summary.md` | 10.4、10.8 绿 | 50 min |
| 6 | `make_report_figs.py` 四张图 | 10.7 图部分 | 40 min |
| 7 | README / REPORT_OUTLINE / DEFENSE_QA / REPRODUCE / constraints.txt / pyproject extras | 10.6、10.7 全 | 50 min |

提交信息建议：`feat(metrics): canonical metrics module`、`feat(eval): optimal gap and parameter sweeps`、`docs: README, report outline, defense QA, reproduce guide`。

---

## 12. `AGENTS.md` 追加条目

```
## Day-6 追加约束
- metrics.py 是唯一指标口径；cli.py 的 metrics.md 与 gui/worker.py 的 build_meta 必须调用 metrics.evaluate()，禁止各写一份。
- 指标定义不得改：σ_low = max(1.0, side/16)；low_align = pearson(L(res), L(tgt))；high_retain = pearson(H(res), H(src))；
  H = luma − L；mean_disp_norm = mean_disp/side；hi = w>=200，lo = w<100；PSNR 只展示不判定。
- optimal.py 仅实验/测试可用：side > 32 必须 raise；import scipy 只允许出现在 optimal.py 与 experiments/、tests/。
- 运行时依赖不变（numpy/pillow/numba/PySide6）；scipy、matplotlib 只在 [eval] extras。
- experiments/ 下禁止修改算法、禁止改默认参数；每次运行必须落 config（含 seed、engine）与 run_id 哈希；
  runs.csv 列顺序固定，elapsed_s 不参与复现比对。
- gap_abs = J_heur − J_opt 必须 >= 0；为负直接 fail，先查启发式与代价口径，不许改公式迁就。
- 每条实验结论必须能在 runs.csv 里找到对应数字；假设（H1–H5）只能写"实测支持/不支持"，禁预写结论。
- 不改 swap_assignment / rank_assignment / build_weights / apply_assignment / io / fast / anim 的语义与默认值；
  实验里"更好看"的参数只写进报告建议，不许改成默认值。
- run_all.py 端到端 < 10 min；两次运行除 elapsed_s 外逐字符一致。
```

---

## 13. Day-6 结束应能回答（也是 Day-7 的输入）

1. 32×32、P=13 下 gap_pct 是多少？启发式用了多少代、比最优慢了/快了多少倍？
2. P 从 8 扫到 40，`low_align / high_retain / mean_disp_norm` 三条曲线怎么走？默认 P=13 在曲线上的什么位置？H1 被支持了吗？
3. strength 从 0 到 1，高权区低频对齐与低权区高频保留怎么变？0.8 是否处在合理区间？H2 呢？
4. side=256 实测多少秒？256 的 `low_align` 能否仍然过 0.80？内存峰值多少？
5. 5 个 seed 的 `low_align` 抖动范围 vs P 变化引起的差异范围，哪个大？（H4）
6. PSNR 的"反例"图（H5）有没有拿到真实数字？准备怎么在报告里讲"为什么不用 PSNR"？
7. Day-7 可选方向现在选哪个：drawing_process 式逐帧重跑动画 / MP4 导出 / PyInstaller 打包 exe / 网页版对照？依据：gap 与敏感性实验里暴露出的最大短板是什么。