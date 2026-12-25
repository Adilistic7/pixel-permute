"""Large-grid timing benchmark: measure side 64..512 on a machine with headroom.

The gap experiment (``eval_gap.py``) can only compare against the exact optimum
for side <= 32; for bigger grids the runtime is measured here instead of being
extrapolated. Records use exactly the same columns as the other experiments and
are appended to ``experiments/results/runs.csv``.

    python experiments/bench_large.py
    python experiments/bench_large.py --sides 64,128,256 --save
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common

SCRIPT = "bench_large"
DEFAULT_SIDES = "64,128,192,256,512"
MAX_SIDE = 512


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bench_large",
        description="Time the heuristic on large grids (same metric columns as the other experiments).",
    )
    parser.add_argument("--sides", default=DEFAULT_SIDES, help=f"comma separated, 8..{MAX_SIDE} (default {DEFAULT_SIDES})")
    parser.add_argument("--proximity", type=int, default=13, help="P (default 13)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--engine", choices=("auto", "numba", "py"), default="numba", help="swap kernel (default numba)")
    parser.add_argument("--weights", choices=("auto", "uniform"), default="auto", help="importance weights (default auto)")
    parser.add_argument("--strength", type=float, default=0.8, help="auto weight strength (default 0.8)")
    parser.add_argument("--weight-min", type=int, default=64, help="auto weight lower bound (default 64)")
    parser.add_argument("--save", action="store_true", help="also write result/contact/assignment per run")
    return parser


def _parse_sides(text: str) -> list[int]:
    sides = sorted({int(part) for part in text.replace(" ", "").split(",") if part})
    if not sides:
        raise SystemExit("[bench_large] error: --sides 不能为空")
    bad = [side for side in sides if not 8 <= side <= MAX_SIDE]
    if bad:
        raise SystemExit(f"[bench_large] error: --sides 必须在 8..{MAX_SIDE} 之间，收到 {bad}")
    return sides


def _markdown(rows: list[dict]) -> str:
    base = rows[0]
    lines = [
        "# 大图耗时实测（bench_large）",
        "",
        f"- 参数：P={base['proximity']}，seed={base['seed']}，weights={base['weights_mode']}"
        f"({base['weight_strength']}/{base['weight_min']})，engine={base['engine']}",
        "- 输入：`assets/source.jpg` + `assets/target.jpg`（与 CLI 同一条 crop → resize 链路）",
        "- 指标口径：`src/ppm/metrics.py`（与其它实验一致）",
        "- 生成：`python experiments/bench_large.py`",
        "",
        "| side | n | gens | elapsed_s | 耗时/侧边² (µs) | 相对 side=" + str(base["side"]) + " | total_cost | low_align | high_retain | mean_disp_norm |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        side = int(row["side"])
        n = side * side
        per_px = float(row["elapsed_s"]) / n * 1e6
        ratio = float(row["elapsed_s"]) / float(base["elapsed_s"]) if float(base["elapsed_s"]) else float("nan")
        lines.append(
            f"| {side} | {n} | {int(row['gens'])} | {float(row['elapsed_s']):.3f} | {per_px:.3f} | "
            f"×{ratio:.2f} | {int(row['total_cost'])} | {row['low_align']:.4f} | "
            f"{row['high_retain']:.4f} | {row['mean_disp_norm']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    sides = _parse_sides(args.sides)

    engine = args.engine
    from ppm.fast import numba_available

    if engine == "auto":
        engine = "numba" if numba_available() else "py"
    if engine == "numba" and not numba_available():
        print("[bench_large] error: 需要 numba（pip install -e \".[fast]\"）或用 --engine py", file=sys.stderr)
        return 2

    rows: list[dict] = []
    for side in sides:
        source, target = common.load_pair(side)
        started = time.perf_counter()
        record = common.run_case(
            SCRIPT,
            side=side,
            proximity=args.proximity,
            weights_mode=args.weights,
            weight_strength=args.strength,
            weight_min=args.weight_min,
            seed=args.seed,
            engine=engine,
            source=source,
            target=target,
            save=args.save,
        )
        rows.append(record)
        print(
            f"[{SCRIPT}] side={side:>3} n={side * side:>6} gens={record['gens']:>3} "
            f"elapsed={record['elapsed_s']:.2f}s (wall={time.perf_counter() - started:.2f}s) "
            f"low={record['low_align']:.4f} high={record['high_retain']:.4f} "
            f"disp_norm={record['mean_disp_norm']:.4f}",
            flush=True,
        )

    common.save_rows(SCRIPT, rows)
    summary_path = common.RESULTS / f"{SCRIPT}.md"
    summary_path.write_text(_markdown(rows), encoding="utf-8")
    print(f"[{SCRIPT}] {len(rows)} runs -> {common.CSV_PATH} + {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
