# 答辩问答（Day-6）

> 每题 2–4 句要点 + 可指给老师看的文件/章节。所有数字都能在
> `experiments/results/summary.md` 与 `experiments/results/runs.csv` 里找到出处。

## 1. 为什么说它不是滤镜？

像素只搬位置、不改颜色：结果图的颜色多重集与源图**完全相同**，没有调色、插值或邻域混合，
代码里只有 `apply_assignment` 的一次 `flat[a]` 取值（[mapping.py](../src/ppm/mapping.py)）。
之所以"第一版看起来像滤镜"，是排序映射（按亮度同名次对齐）的数学必然，而不是做了色彩变换——
`fig1_pipeline.png` 第二格就是那个"滤镜"版本，第三、四格才是 2-opt 与加权的结果。

## 2. 为什么是线性指派，不是 QAP？为什么不用精确解？

代价只耦合 `(t, s)` 这一对，所以它确实是标准线性指派问题（LAP），`n³` 可解；
但 n=16384 时 `n³ ≈ 4.4×10¹²`，不可接受，因此用交换式启发式。
交换只改两个格子，增量评估是 O(1)，不需要全局重算——把它讲成 QAP 是错的（[docs/DESIGN.md §2](DESIGN.md)）。

## 3. `P=13` 是什么意思？怎么定出来的？

空间项是 `(P·d²)²`，与色差项同量纲的交点 `d* = sqrt(3·255²·255)/13 ≈ 23.3` 格：
位移小于 23 格时颜色主导，大于 23 格时位置主导。P=13 取自"128 边长下 `d*` 约为边长的 1/5"，
Day-6 的 P 扫描（8→40，`summary.md` §2）显示默认值落在曲线中段：不是最优点，也不是坏点。

## 4. 权重为什么上限 255？

单格代价上限 `255·(3·255²) + (13·32258)² ≈ 1.76×10¹¹`；若允许 `w > 255`，这个上限与 int64 的安全论证都要重做。
更本质的是：`w[t]` 只乘色差项，等价于"在该格把 P 调小"，允许更大的 w 就是在偷偷调算法参数，
所以权重被钉在 `[1,255]`，并以 255 = uniform 作为中性刻度（[weights.py](../src/ppm/weights.py)）。

## 5. 为什么 2-opt 只重算两个格子？为什么一定终止？

交换 `(i, j)` 只改这两格的映射，其它格子的代价不变，所以增量是 O(1) token（`cost(i,a_j)+cost(j,a_i)` 对 `cost(i,a_i)+cost(j,a_j)`）。
交换判据是两格总代价**严格下降**，总代价是整数且有下界，严格下降序列有限 ⇒ 必然终止（[mapping.py](../src/ppm/mapping.py)）。

## 6. 窗口的 `0.99` 和 `345 代` 怎么来的？

每代 `max_dist = max(2, int(max_dist * 0.99))`，从 128 收缩到 4 以下需要
`ceil(ln(4/128)/ln 0.99) = 345` 代（`mapping.expected_gens`，只用于进度估计）。
终止判据是 `max_dist < 4 且 swapped < 10`；128×128 实测通常在第 ~130 代就因为 `swapped < 10` 提前结束（`summary.md` §4）。

## 7. 启发式离最优差多少？

side=16/24/32 × P=13/20/40 九组：`gap_pct` **1.73%–3.26%**，`gap_abs` 全部 ≥ 0
（`experiments/results/gap.csv`，精确解由 `src/ppm/optimal.py` 的 scipy LSA 给出，side ≤ 32 闸门）。
精确解耗时 0.006–0.145 s，启发式 0.001–0.01 s，但启发式在更大网格上只能给上界、没有 gap。

## 8. 为什么不看 PSNR？

PSNR 奖励逐像素接近目标，而本问题硬约束是"颜色必须来自源图"，两者方向不同：
加权后 PSNR 反而从 9.30 dB 降到 9.11 dB（`summary.md` §3 / §6 H5），视觉上却更"像脸"。
所以我们用双频指标：低频 `low_align` 对目标（结构），高频 `high_retain` 对源（纹理）。

## 9. 为什么随机源从 `default_rng` 换成 splitmix64？

numba 内核里不能放 numpy 生成器（性能 + 全局状态），需要一个能内联、纯整数的 u64 PRNG。
splitmix64 只有三行、无全局状态、给定 seed 序列完全确定，于是 `numba` 与 `py` 两引擎能逐位一致
（`tests/test_engine.py`），代价是 Day-2/3 的 `default_rng` 数值不再逐位复现（视觉与统计结论不变）。

## 10. 为什么不能 `parallel=True`？

同一代内的提议共享一个随机状态，且交换直接写同一份 `assignment`，存在读写依赖与写冲突；
可并行的粒度只有"代"，而代数距今状态强相关，内核必须串行。
内核保留了 `nogil=True`，所以 GUI 的主线程在搜索期间仍然响应（`tests/test_gui_core.py` 的心跳测试）。

## 11. 结果可复现吗？怎么保证？

同 seed 同 engine 逐位一致；两引擎同 seed 逐位一致；GUI 与 CLI 同参同 seed 的 `assignment` 逐位相同（有专门对拍测试）。
实验每次运行都落 `config.json`（含 seed、engine）与内容哈希 `run_id`，`run_all.py` 连跑两次的 `runs.csv`
除 `elapsed_s` 外逐字符相同（doc §10.4）。

## 12. 和原作 obamify 的异同？

同：代价函数（色差 + `(P·d²)²`）、2-opt + 收缩窗口退火、权重图、裁切交互。
异：Python / numba / PySide6 而非 Rust / egui / wgpu；动画是"录快照回放 + 飞行插值"，
不是原作 `drawing_process` 式的逐帧重跑（[README](../README.md) 的"许可与致谢"一节）。
