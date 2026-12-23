# pixel-permute (ppm)

**把任意源图的像素重排成目标图的样子——只搬位置、不改颜色，并在本地展示整个变换过程。**
A clean-room Python re-implementation of [Spu7Nix/obamify](https://github.com/Spu7Nix/obamify): rearrange the pixels of any
source image so the result's structure follows a target image, with CLI, GIF playback, a PySide6 desktop app and a
52-run experiment suite.

[![ci](https://github.com/Adilistic7/pixel-permute/actions/workflows/ci.yml/badge.svg)](https://github.com/Adilistic7/pixel-permute/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

![过程回放：逐代快照，结构从源图逐渐变成目标人脸](docs/images/demo_process.gif)

<sub>过程回放：每一代记录一张快照，回放时能看到结构逐代"长"成目标图。飞行插值版本见
[docs/images/demo\_fly.gif](docs/images/demo_fly.gif)。</sub>

## English TL;DR

- **What**: pixel sorting / pixel permutation — the output is a permutation of the source pixels, so its colours are
  exactly the source's; only positions change to form the target's structure.
- **How**: 1-brightness-rank mapping → 2-opt pairwise swaps with a shrinking window (×0.99 per generation) →
  an importance-weight field from the target's edges and a centre prior. Cost is
  `w·‖T−S‖² + (P·d²)²`, all integer (int64).
- **Quick start**: `pip install -e ".[fast,gui]"` then
  `ppm -s assets/source.jpg -t assets/target.jpg` or `python -m ppm.gui`.
- **Evidence**: exact-optimum gap 1.7–3.3 % (side 16/24/32), 52 recorded runs, `experiments/results/summary.md`.

## 安装

```bash
pip install -e .                 # 运行时：numpy + Pillow
pip install -e ".[fast]"         # 可选加速器 numba（未装时自动退回纯 Python，结果逐位一致，只是慢）
pip install -e ".[gui]"          # 桌面应用 PySide6
pip install -e ".[eval]"         # 实验/报告：scipy + matplotlib（只在 experiments/ 与 tests/ 使用）
```

需要 Python ≥ 3.11。版本锁定见 [constraints.txt](constraints.txt)。

## 快速开始

```bash
ppm -s assets/source.jpg -t assets/target.jpg -o out/result.png
# 等价于：python -m ppm.cli -s assets/source.jpg -t assets/target.jpg -o out/result.png

python -m ppm.gui      # 或安装后直接：ppm-gui
```

第一条输出 `out/result.png`、四联对照图（源图 | 目标图 | 权重 | 结果）与两套动画 `out/anim/{process,fly}.gif`，
并在终端打印统一口径的指标（`low_align / high_retain / mean_disp_norm / frac_w>=200 / psnr`）。
第二条打开三栏桌面应用：左侧选图与裁切、中间画布与播放条、右侧参数与运行/导出。

![GUI](docs/images/gui.png)

> 截图：offscreen 模式下用 Microsoft YaHei 渲染，参数为默认值（side=128、P=13、auto 权重、numba），
> 画布停在过程回放的最后一帧（即最终结果）。

## 参数

| 参数                         | 默认        | 说明                                                  |
| -------------------------- | --------- | --------------------------------------------------- |
| `--side`                   | 128       | 方格边长 N（8..512），n = N² 个像素                           |
| `--proximity`              | 13        | P，位置项权重；P 越大越"保守"，位移越小                              |
| `--weights`                | auto      | `uniform` / `auto` / `file`；auto = 目标图边缘 + 中心先验的权重场 |
| `--weight-strength`        | 0.8       | auto 权重的混合强度，0 = 退化成 uniform                        |
| `--weight-min`             | 64        | auto 权重下界（1..254）                                   |
| `--seed`                   | 0         | 随机种子（splitmix64）                                    |
| `--engine`                 | auto      | `auto` / `numba` / `py`；两引擎逐位一致                     |
| `--anim`                   | both      | `none` / `fly` / `process` / `both`                 |
| `--crop-x/--crop-y/--zoom` | 0 / 0 / 1 | 裁切偏移与缩放；`--source-*` / `--target-*` 可分别指定           |

## 算法开发流程

1. **排序映射**：目标图与源图各按亮度排序（Rec.601，`argsort(kind="stable")`），第 i 名对第 i 名。
2. **2-opt + 收缩窗口退火**：随机挑一对格子，仅当两格代价**严格下降**才交换；窗口半径 `max_dist`
   从 N 起每代 ×0.99 收缩，`max_dist < 4 且 swapped < 10` 时停止。
3. **权重场**：按目标图的边缘强度与中心先验给每格 `w ∈ [1,255]`，它决定**这个位置值不值得为颜色付位移代价，用于让算法把注意力放在人的脸上**。最终损失函数`w·‖T−S‖² + (P·d²)²`P 是一个 “像不像目标” 和 “动不动原图纹理” 的调节参数，P越大，像素的位移就越受限，原图纹理更得以保留。

<br />

### 效果与原理

![pipeline](report/figs/fig1_pipeline.png)

从左到右：源图（只提供颜色）→ 排序映射 → 无权重 2-opt → 加权最终结果。
过程帧与飞行帧分别是 [fig2](report/figs/fig2_process_strip.png) 与 [fig3](report/figs/fig3_fly_strip.png)。

## 实验结果摘要

完整表格见 [experiments/results/summary.md](experiments/results/summary.md)，逐次运行明细见
[experiments/results/runs.csv](experiments/results/runs.csv)（52 次运行，固定列）。

| 实验                        | 实际数据                                                                                   |
| ------------------------- | -------------------------------------------------------------------------------------- |
| 启发式 vs 精确最优（P=13）         | gap\_pct：side=16 **3.26%** / 24 **2.80%** / 32 **1.73%**（`gap`的绝对值全部 大于等于 0）           |
| P 从 8 扫到 40               | high\_retain 0.012 → 0.100，mean\_disp\_norm 0.0360 → 0.0154，low\_align −0.318 → −0.411 |
| strength 0 → 1（w\_min=64） | total\_cost 9.86e10 → 5.84e10，frac\_w≥200 1.00 → 0.15                                  |
| side 64 → 256             | 0.08 s → 20.3 s（n×16，耗时约 ×260；随机器负载波动）                                                 |
| 5 个 seed（默认参数）            | low\_align 极差 **0.0026**（P 扫描的极差 0.0931）                                               |

![P sensitivity](report/figs/fig4_curves.png)

结论只以 `runs.csv` 里的数字为准；`summary.md` 第 6 节逐条标注 H1–H5 是"支持 / 不支持 / 部分支持"。

## 已知限制

- **启发式不是最优**：side ≤ 32 上 gap 为 1.7–3.3%（[gap.csv](experiments/results/eval_gap/gap.csv)）；更大网格求不出精确解，只能给上界。
- **`low_align` 可能为负**：它衡量"结果的低频亮度是否与目标同向"。本仓库的示例源图是**黑白航拍**，
  亮度直方图与彩色目标图不匹配——置换无法把整张脸变亮（亮像素数量不够），结构只能靠纹理/边缘体现，
  所以整图皮尔逊相关会落到 0 附近甚至为负（`summary.md` §2）。旧文档里 `low_align > 0.80` / `high_retain > 0.45`
  是早期文档里的参考线，现在只作相对比较；硬指标保留 `mean_disp_norm < 0.25`。
- **`high_retain` 在 128 上很低**（0.01–0.10）：整幅置换会打散任何固定尺度的邻域，该指标只适合相对比较。
- **PSNR 不适用**：加权后 PSNR 反而从 9.30 dB 降到 9.11 dB，视觉却更"像脸"——这正是按感知指标排序的证据。
- 未做 >256 边的性能/内存实测；CLI 上限是 512。
- GIF 是 256 色格式，编码器会合并与上一帧完全相同的帧（时长累加），所以 `--anim-frames` 是请求帧数上限。
- 精确解求解器（`scipy`）只用于实验与测试，不在运行时依赖里。

## 复现

```bash
python -m pytest tests/ -q                 # 71 项验收测试（约 25 s）
python experiments/run_all.py              # 52 次运行 + summary.md（约 50 s）
python experiments/make_report_figs.py     # report/figs/fig1..fig4（约 16 s）
```

从零开始的完整步骤、环境锁定与"数字对不上怎么查"见 [REPRODUCE.md](REPRODUCE.md)。

## 项目结构

```
src/ppm/
├─ cli.py       命令行入口（参数校验、组装、指标输出、动画/权重落盘）
├─ mapping.py   唯一算法契约：rank_assignment / swap_assignment / cost / total_cost
├─ fast.py      splitmix64 + py 参考内核 + numba njit 内核（nogil）
├─ weights.py   auto 权重场（numpy + PIL，确定性）
├─ metrics.py   唯一指标口径（双频、位移、分区、evaluate）
├─ optimal.py   精确解（scipy LSA，side ≤ 32，仅实验/测试）
├─ io.py        PIL 边界（load/crop/resize/save/contact sheet）
├─ anim.py      process / fly 两套回放 → GIF + PNG 序列
├─ ab.py abw.py 排序映射 / 加权版本的 A/B 对照脚本（生成 metrics.md）
└─ gui/         PySide6 三栏桌面应用（worker 是唯一调用 swap_assignment 的地方）
experiments/    gap + P/strength/side/seed 敏感性 + 报告图生成
tests/          71 项验收测试（pytest tests/）
docs/           FAQ.md、images/（README 用的演示图）
report/figs/    报告用四张图
```

## 文档

- [REPRODUCE.md](REPRODUCE.md)：从零复现 + 环境锁定
- [experiments/results/summary.md](experiments/results/summary.md)：全部实验表格与 H1–H5 核对
- [docs/FAQ.md](docs/FAQ.md)：12 个常见技术问题（为什么不是滤镜、为什么不用精确解、P=13 怎么来……）
- [assets/CREDITS.md](assets/CREDITS.md)：演示素材的来源与许可

## 许可与致谢

代码以 [MIT](LICENSE) 许可发布（`Copyright (c) 2026 Adilistic7`）。
算法思路致敬 [Spu7Nix/obamify](https://github.com/Spu7Nix/obamify)（MIT）：代价函数、2-opt + 收缩窗口、
权重图与裁切交互；本项目是独立的 Python / numba / PySide6 实现，动画走"录快照回放 + 飞行插值"，
而不是原作 `drawing_process` 式的逐帧重跑。

`assets/` 下的两张演示图是第三方素材，不随代码的 MIT 许可授权，来源与许可见 [assets/CREDITS.md](assets/CREDITS.md)。
