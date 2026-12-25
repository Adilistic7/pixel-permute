# 复现指南

从零到"全部图表 + 全部数字"的步骤。所有命令在仓库根目录执行。

## 0. 环境

- Python ≥ 3.11（本机验收：3.13.12，Windows）
- 锁定版本：`constraints.txt`（本机实测通过的组合：numpy 2.4.6 / Pillow 12.2.0 / numba 0.68.1 / scipy 1.17.1 / matplotlib 3.10.9 / PySide6 6.12.1）

```bash
# bash / zsh
python -m venv .venv && source .venv/bin/activate
pip install -e ".[gui,eval]" -c constraints.txt
```

```powershell
# Windows PowerShell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -e ".[gui,eval]" -c constraints.txt
```

只跑 CLI/库（不带 GUI 与实验依赖）时：`pip install -e . -c constraints.txt`。

不装 numba 也能跑（`--engine auto` 会退回 py 内核并 warning，结果逐位一致，只是慢）。
scipy 与 matplotlib **只在** `experiments/`、`tests/` 使用，`src/ppm/` 里只有 `optimal.py` 允许 import scipy。

## 1. 单次出图（CLI）

```bash
python -m ppm.cli -s assets/source.jpg -t assets/target.jpg -o out/result.png
```

产物：`out/result.png`、`out/result_contact.png`（源图 | 目标图 | 权重 | 结果）、`out/anim/{process,fly}.gif`。
耗时（128×128，numba）：约 5–8 s，其中搜索 ~0.7 s，其余是两份 GIF 的编码（默认合计 ~13 MB）。

## 2. 动画

```bash
python -m ppm.cli -s assets/source.jpg -t assets/target.jpg --anim both \
    --anim-frames 90 --anim-fps 20 --anim-scale 4 --anim-keep-frames
```

`--anim-frames` 是请求上限（GIF 编码器会合并与上一帧完全相同的帧）。
逐帧 PNG 落在 `out/anim/frames/`。

## 3. 桌面应用

```bash
python -m ppm.gui        # 或：ppm-gui
```

无显示环境下用 `QT_QPA_PLATFORM=offscreen python -m ppm.gui` 只能验证启动，看不到画面。

## 4. 验收测试

```bash
python -m pytest tests/ -q
```

预期：`71 passed`（全部验收测试；约 25 s）。GUI 测试由 `tests/conftest.py` 强制 offscreen。

## 5. 全部实验

```bash
python experiments/run_all.py            # 52 次运行 + summary.md，本机约 50 s（预算 < 600 s）
python experiments/make_report_figs.py   # report/figs/fig1..fig4，本机约 16 s（预算 < 30 s）
```

产物清单：

| 路径 | 内容 |
|---|---|
| `experiments/results/runs.csv` | 52 行 × 固定列（含 seed、engine、gap_pct 与全部指标） |
| `experiments/results/summary.md` | gap 表、P / strength / side / seed 四张表、H1–H5 核对 |
| `experiments/results/eval_gap/gap.csv` | 9 组 (side, P) 的 J_opt / J_heur / gap_abs / gap_pct |
| `experiments/results/<script>/<run_id>/` | 每次运行的 `config.json`、`metrics.json`、`result.png`、`contact.png`、`assignment.npy` |
| `report/figs/fig1_pipeline.png` | 源图 \| 排序映射 \| 无权重 2-opt \| 加权最终 |
| `report/figs/fig2_process_strip.png` | 一次搜索的关键帧（gen 标注） |
| `report/figs/fig3_fly_strip.png` | 飞行插值 5 帧 |
| `report/figs/fig4_curves.png` | P 敏感性三条曲线 + P=13 竖线 |

单个实验也可以单独跑：`python experiments/eval_gap.py`、`sweep_p.py`、`sweep_weights.py`、`sweep_side.py`、`sweep_seed.py`。
大图耗时实测（不参与上面的 600 s 预算，按机器性能决定）：`python experiments/bench_large.py`，结果追加到
`runs.csv` 并另写 `experiments/results/bench_large.md`。

## 6. 复现性怎么验

同一脚本跑两次，`runs.csv` 除 `elapsed_s` 外逐字符相同（含 `run_id`）：

```bash
cp experiments/results/runs.csv /tmp/runs1.csv
python experiments/run_all.py
python - <<'PY'
import csv
def load(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return [{k: v for k, v in row.items() if k != "elapsed_s"} for row in csv.DictReader(fh)]
print(load("/tmp/runs1.csv") == load("experiments/results/runs.csv"))
PY
```

本机实测输出 `True`（52 行，`run_id` 集合相同）。`elapsed_s` 单列且不参与比对，是因为它受机器负载影响。

## 7. 数字对不上怎么查

按这个顺序排查：

1. **`engine` 是否混用**：`numba` 与 `py` 同 seed 逐位一致，但和其它实现（早期的 `default_rng` 版本）不一致。
   `runs.csv` 的 `engine` 列必须是 `numba`。
2. **numpy 版本**：`argsort(kind="stable")` 与浮点求和的实现细节可能随版本变化；先对齐 `constraints.txt`。
3. **输入图**：实验固定用 `assets/source.jpg` + `assets/target.jpg`，链路是 `crop_square → resize`（与 CLI 相同）。
   换图后 `run_id` 会变（输入 sha1 参与了哈希）。
4. **`high_retain` 低得可疑**：当前口径是 `H = luma − blur(luma, σ_low=8)`。用下面的命令核对
   "不是实现偏差，而是这个指标在 128 上本来就接近 0"：

```bash
python - <<'PY'
import numpy as np, glob
from ppm.io import load_rgb, crop_square, resize
from ppm import metrics as M
src = resize(crop_square(load_rgb("assets/source.jpg")), 128)
res = load_rgb(sorted(glob.glob("experiments/results/sweep_seed/*/result.png"))[0])
for s in (2.0, 4.0, 8.0):
    print(s, M.pearson(M.luma(res) - M.gaussian_blur(M.luma(res), s),
                       M.luma(src) - M.gaussian_blur(M.luma(src), s)))
PY
```

三个尺度都接近 0 是预期结果：整幅置换会打散任何固定尺度的邻域。

5. **gap 出现负值**：说明启发式与精确解的代价口径不一致，直接停下查 `mapping.total_cost` 与
   `optimal.build_cost_matrix`（`tests/test_optimal.py` 的 200 对随机点对拍必须绿）。
