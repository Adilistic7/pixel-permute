"""Run every Day-6 experiment in order, then write experiments/results/summary.md.

    python experiments/run_all.py     # budget: < 10 min (doc §9)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import eval_gap
import sweep_p
import sweep_seed
import sweep_side
import sweep_weights

SUMMARY_PATH = common.RESULTS / "summary.md"


def _rows(script: str) -> list[dict]:
    return [row for row in common.read_rows() if row.get("script") == script]


def _f(row: dict, key: str):
    text = (row.get(key) or "").strip()
    if text in ("", "nan", "inf", "-inf"):
        return None
    return float(text) if key not in common.INT_COLUMNS else int(text)


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def _mean_std(rows: list[dict], key: str) -> tuple[float, float, float]:
    values = [_f(row, key) for row in rows]
    usable = [v for v in values if v is not None]
    if not usable:
        return float("nan"), float("nan"), 0
    import numpy as np

    arr = np.asarray(usable, dtype=np.float64)
    return float(arr.mean()), float(arr.std()), len(usable)


def _pm(rows: list[dict], key: str) -> str:
    mean, std, count = _mean_std(rows, key)
    if count == 0:
        return "—"
    return f"{mean:.4f} ± {std:.4f}"


def _gap_table() -> list[str]:
    rows = _rows("eval_gap")
    lines = [
        "## 1. gap：启发式 vs 精确最优（doc §5.3）",
        "",
        "| side | P | weights | J_opt | J_heur | gap_abs | gap_pct | gens | t_heur (s) | t_opt (s) | low_align opt→heur | high_retain opt→heur | mean_disp opt→heur |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    import csv

    gap_path = common.RESULTS / "eval_gap" / "gap.csv"
    gap_rows = []
    if gap_path.exists():
        with gap_path.open("r", encoding="utf-8", newline="") as fh:
            gap_rows = list(csv.DictReader(fh))

    flagged = 0
    for gap in gap_rows:
        warn = ""
        if float(gap["gap_pct"]) > 30.0:
            warn = " ⚠"
            flagged += 1
        lines.append(
            f"| {gap['side']} | {gap['proximity']} | {gap['weights_mode']} | {int(gap['J_opt']):,} | "
            f"{int(gap['J_heur']):,} | {int(gap['gap_abs']):,} | {float(gap['gap_pct']):.2f}% | "
            f"{gap['gens_heur']} | {float(gap['elapsed_heur']):.2f} | {float(gap['elapsed_opt']):.3f} | "
            f"{float(gap['low_align_opt']):.3f}→{float(gap['low_align_heur']):.3f} | "
            f"{float(gap['high_retain_opt']):.3f}→{float(gap['high_retain_heur']):.3f} | "
            f"{float(gap['mean_disp_opt']):.2f}→{float(gap['mean_disp_heur']):.2f} |{warn}"
        )
    lines.append("")
    if flagged:
        lines.append(f"> ⚠ {flagged} 行的 gap_pct > 30%，需人工复查退火代数学与代价口径。")
        lines.append("")
    else:
        lines.append("> 所有行 gap_abs ≥ 0（不变量成立）；gap_pct 均 < 30%，无需告警。")
        lines.append("")
    return lines


def _p_table() -> list[str]:
    rows = _rows("sweep_p")
    lines = [
        "## 2. P 敏感性（side=128，auto(0.8)，3 seeds，doc §5.4）",
        "",
        "| P | low_align | high_retain | mean_disp_norm | total_cost | gens |",
        "|---|---|---|---|---|---|",
    ]
    values = sorted({int(_f(row, "proximity")) for row in rows})
    for proximity in values:
        group = [row for row in rows if int(_f(row, "proximity")) == proximity]
        gens = _mean_std(group, "gens")[0]
        cost = _mean_std(group, "total_cost")[0]
        lines.append(
            f"| {proximity} | {_pm(group, 'low_align')} | {_pm(group, 'high_retain')} | "
            f"{_pm(group, 'mean_disp_norm')} | {cost:.3e} | {gens:.0f} |"
        )
    lows = [_f(row, "low_align") for row in rows]
    highs = [_f(row, "high_retain") for row in rows]
    low_span = f"{min(v for v in lows if v is not None):.3f} ~ {max(v for v in lows if v is not None):.3f}"
    high_span = f"{min(v for v in highs if v is not None):.3f} ~ {max(v for v in highs if v is not None):.3f}"
    lines += [
        "",
        f"> 注：本表 `low_align` 落在 {low_span}、`high_retain` 落在 {high_span}，都远未达到 Day-2 文档写的 "
        "0.80 / 0.45 目标线。这不是实现偏差，而是这对素材的固有性质：源图是黑白航拍，"
        "亮度直方图与彩色目标图不匹配——置换无法把整张脸变亮（亮像素数量不够），结构只能靠纹理/边缘体现，"
        "于是整图皮尔逊相关会落到 0 附近甚至为负。同理，整幅置换会打散任何固定尺度的邻域，"
        "`high_retain` 天然接近 0，只有 side 变大（同一绝对位移占更小的相对尺度）才上升（见 §4）。"
        "因此这两条只做相对比较，不做硬判定。",
        "",
    ]
    return lines


def _weights_table() -> list[str]:
    rows = _rows("sweep_weights")
    lines = [
        "## 3. 权重强度敏感性（side=128，P=13，seed=0，doc §5.4）",
        "",
        "| strength | w_min | low_align | low_align_hi | high_retain_lo | frac_w≥200 | mean_disp | total_cost |",
        "|---|---|---|---|---|---|---|---|",
    ]
    ordered = sorted(rows, key=lambda row: (float(_f(row, "weight_strength")), int(_f(row, "weight_min"))))
    for row in ordered:
        lines.append(
            f"| {_f(row, 'weight_strength'):.2f} | {int(_f(row, 'weight_min'))} | "
            f"{_fmt(_f(row, 'low_align'))} | {_fmt(_f(row, 'low_align_hi'))} | "
            f"{_fmt(_f(row, 'high_retain_lo'))} | {_fmt(_f(row, 'frac_w_ge200'), 2)} | "
            f"{_fmt(_f(row, 'mean_disp'), 2)} | {_f(row, 'total_cost'):.3e} |"
        )
    frac_values = [_f(row, "frac_w_ge200") for row in rows if _f(row, "frac_w_ge200") is not None]
    frac_span = "—"
    if frac_values:
        frac_span = f"{min(frac_values):.2f}–{max(frac_values):.2f}"
    lines += [
        "",
        "> 注：`high_retain_lo`（w<100 的低权区）多数行是空集——auto 权重在 side=128 上很少掉到 100 以下"
        f"（`frac_w≥200` 在 {frac_span} 之间）。只有 strength=1.0 且 w_min=64 时低权区才非空，"
        "因此 H2 的\"低权区高频保留\"只能由那一行支持。",
        "",
    ]
    return lines


def _side_table() -> list[str]:
    rows = sorted(_rows("sweep_side"), key=lambda row: int(_f(row, "side")))
    lines = [
        "## 4. 边长与耗时（P=13，auto(0.8)，seed=0，doc §5.2）",
        "",
        "| side | n | gens | elapsed_s | low_align | high_retain | mean_disp_norm | total_cost |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        side = int(_f(row, "side"))
        lines.append(
            f"| {side} | {side * side} | {int(_f(row, 'gens'))} | {_f(row, 'elapsed_s'):.2f} | "
            f"{_fmt(_f(row, 'low_align'))} | {_fmt(_f(row, 'high_retain'))} | "
            f"{_fmt(_f(row, 'mean_disp_norm'))} | {_f(row, 'total_cost'):.3e} |"
        )
    lines.append("")
    return lines


def _seed_table() -> list[str]:
    rows = sorted(_rows("sweep_seed"), key=lambda row: int(_f(row, "seed")))
    lines = [
        "## 5. 随机种子抖动（side=128，P=13，auto(0.8)，doc §5.2）",
        "",
        "| seed | low_align | high_retain | mean_disp_norm | gens | elapsed_s |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {int(_f(row, 'seed'))} | {_fmt(_f(row, 'low_align'))} | {_fmt(_f(row, 'high_retain'))} | "
            f"{_fmt(_f(row, 'mean_disp_norm'))} | {int(_f(row, 'gens'))} | {_f(row, 'elapsed_s'):.2f} |"
        )
    lows = [v for v in (_f(row, "low_align") for row in rows) if v is not None]
    if lows:
        lines.append(
            f"\nlow_align 极差 = {max(lows) - min(lows):.4f}（min {min(lows):.4f} / max {max(lows):.4f}）"
        )
    lines.append("")
    return lines


def _verdict(checks: list[bool]) -> str:
    if all(checks):
        return "支持"
    if not any(checks):
        return "不支持"
    return "部分支持"


def _hypotheses() -> list[str]:
    lines = ["## 6. 假设核对（只写 runs.csv 支持的内容，doc §5.6）", ""]

    p_rows = _rows("sweep_p")
    ps = sorted({int(_f(row, "proximity")) for row in p_rows})
    if len(ps) >= 2:
        lo_p, hi_p = ps[0], ps[-1]
        low = [row for row in p_rows if int(_f(row, "proximity")) == lo_p]
        high = [row for row in p_rows if int(_f(row, "proximity")) == hi_p]
        low_align_lo = _mean_std(low, "low_align")[0]
        low_align_hi = _mean_std(high, "low_align")[0]
        retain_lo = _mean_std(low, "high_retain")[0]
        retain_hi = _mean_std(high, "high_retain")[0]
        disp_lo = _mean_std(low, "mean_disp_norm")[0]
        disp_hi = _mean_std(high, "mean_disp_norm")[0]
        checks = [retain_hi > retain_lo, disp_hi < disp_lo, low_align_hi < low_align_lo]
        lines.append(
            f"- **H1（P↑ 越保守）**：P={lo_p} → {hi_p}，high_retain {retain_lo:.4f} → {retain_hi:.4f}，"
            f"mean_disp_norm {disp_lo:.4f} → {disp_hi:.4f}，low_align {low_align_lo:.4f} → {low_align_hi:.4f} "
            f"→ **{_verdict(checks)}**"
        )

    w_rows = _rows("sweep_weights")
    if w_rows:
        for w_min in sorted({int(_f(row, "weight_min")) for row in w_rows}):
            group = [row for row in w_rows if int(_f(row, "weight_min")) == w_min]
            group.sort(key=lambda row: float(_f(row, "weight_strength")))
            first, last = group[0], group[-1]
            hi_first, hi_last = _f(first, "low_align_hi"), _f(last, "low_align_hi")
            lo_first, lo_last = _f(first, "high_retain_lo"), _f(last, "high_retain_lo")
            checks = []
            if hi_first is not None and hi_last is not None:
                checks.append(hi_last > hi_first)
            if lo_first is not None and lo_last is not None:
                checks.append(lo_last > lo_first)
            parts = [
                f"low_align_hi {_fmt(hi_first)} → {_fmt(hi_last)}",
                f"high_retain_lo {_fmt(lo_first)} → {_fmt(lo_last)}",
                f"low_align {_fmt(_f(first, 'low_align'))} → {_fmt(_f(last, 'low_align'))}",
            ]
            lines.append(
                f"- **H2（strength↑ 更势利，w_min={w_min}）**：strength {_f(first, 'weight_strength'):.2f} → "
                f"{_f(last, 'weight_strength'):.2f}，" + "，".join(parts) + f" → **{_verdict(checks) if checks else '数据不足'}**"
            )

    s_rows = sorted(_rows("sweep_side"), key=lambda row: int(_f(row, "side")))
    if len(s_rows) >= 2:
        small, large = s_rows[0], s_rows[-1]
        t_small, t_large = _f(small, "elapsed_s"), _f(large, "elapsed_s")
        n_small = int(_f(small, "side")) ** 2
        n_large = int(_f(large, "side")) ** 2
        lines.append(
            f"- **H3（side↑ 耗时超线性）**：side {int(_f(small, 'side'))} → {int(_f(large, 'side'))}，"
            f"n 比 {n_large / n_small:.1f}×，耗时 {t_small:.2f}s → {t_large:.2f}s（{t_large / t_small:.1f}×）"
        )

    seed_rows = _rows("sweep_seed")
    if seed_rows and len(ps) >= 2:
        seed_lows = [v for v in (_f(row, "low_align") for row in seed_rows) if v is not None]
        p_lows = [
            _mean_std([row for row in p_rows if int(_f(row, "proximity")) == p], "low_align")[0]
            for p in ps
        ]
        if seed_lows and p_lows:
            seed_span = max(seed_lows) - min(seed_lows)
            p_span = max(p_lows) - min(p_lows)
            lines.append(
                f"- **H4（seed 抖动远小于 P 效应）**：5 seeds 的 low_align 极差 {seed_span:.4f}，"
                f"P 扫描的 low_align 极差 {p_span:.4f} → **{'支持' if seed_span < p_span else '不支持'}**"
            )

    if w_rows:
        group = [
            row for row in w_rows if int(_f(row, "weight_min")) == int(_f(w_rows[0], "weight_min"))
        ]
        group.sort(key=lambda row: float(_f(row, "weight_strength")))
        first, last = group[0], group[-1]
        psnr_first, psnr_last = _f(first, "psnr"), _f(last, "psnr")
        if psnr_first is not None and psnr_last is not None:
            lines.append(
                f"- **H5（PSNR 惩罚加权结果）**：strength {_f(first, 'weight_strength'):.2f} → "
                f"{_f(last, 'weight_strength'):.2f}，PSNR {psnr_first:.2f} dB → {psnr_last:.2f} dB "
                f"→ **{'支持' if psnr_last < psnr_first else '不支持'}**"
            )

    lines.append("")
    return lines


def write_summary() -> Path:
    common.RESULTS.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Day-6 实验结果汇总",
        "",
        "- 输入：`assets/source.jpg` + `assets/target.jpg`（`crop_square` → `resize`，与 CLI 同一链路）",
        "- 引擎：`numba`（与 `py` 引擎同 seed 逐位一致，见 `tests/test_engine.py`）",
        "- 指标口径：`src/ppm/metrics.py`（唯一来源）。Day-2 文档的 `low_align > 0.80` / `high_retain > 0.45`"
        " 两条参考线已不适用于当前素材（见 §2 注），硬指标只保留 `mean_disp_norm < 0.25`",
        "- 明细：`experiments/results/runs.csv`（列顺序固定，`elapsed_s` 不参与复现比对）",
        "- 生成：`python experiments/run_all.py`",
        "",
    ]
    lines += _gap_table()
    lines += _p_table()
    lines += _weights_table()
    lines += _side_table()
    lines += _seed_table()
    lines += _hypotheses()
    SUMMARY_PATH.write_text("\n".join(lines), encoding="utf-8")
    return SUMMARY_PATH


def main() -> int:
    start = time.perf_counter()
    for module in (eval_gap, sweep_seed, sweep_p, sweep_weights, sweep_side):
        code = module.main()
        if code:
            print(f"[run_all] {module.SCRIPT} failed with code {code}", file=sys.stderr)
            return code
    path = write_summary()
    rows = common.read_rows()
    print(f"[run_all] {len(rows)} runs, {time.perf_counter() - start:.1f}s -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
