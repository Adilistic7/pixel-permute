"""Experiment 1 (doc §5.2/§5.3): how far is the heuristic from the exact optimum?

    python experiments/eval_gap.py
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from ppm.mapping import apply_assignment
from ppm.metrics import evaluate
from ppm.optimal import optimal_assignment

SCRIPT = "eval_gap"
SIDES = (16, 24, 32)
PROXIMITIES = (13, 20, 40)
SEED = 0
ENGINE = "numba"

GAP_COLUMNS = (
    "side",
    "proximity",
    "weights_mode",
    "gap_abs",
    "gap_pct",
    "J_opt",
    "J_heur",
    "gens_heur",
    "elapsed_heur",
    "elapsed_opt",
    "low_align_opt",
    "low_align_heur",
    "high_retain_opt",
    "high_retain_heur",
    "mean_disp_opt",
    "mean_disp_heur",
)


def _weights_mode(side: int) -> str:
    # side >= 24 uses the auto weight field; smaller grids stay uniform to avoid
    # tiny-sample noise in frac_w_ge200 (doc §5.3).
    return "auto" if side >= 24 else "uniform"


def main() -> int:
    rows: list[dict] = []
    gap_rows: list[dict] = []

    for side in SIDES:
        source, target = common.load_pair(side)
        mode = _weights_mode(side)
        weights = common.make_weights(mode, target, 0.8, 64)
        for proximity in PROXIMITIES:
            start = time.perf_counter()
            record = common.run_case(
                SCRIPT,
                side=side,
                proximity=proximity,
                weights_mode=mode,
                seed=SEED,
                engine=ENGINE,
                source=source,
                target=target,
            )

            start = time.perf_counter()
            a_opt, j_opt = optimal_assignment(source, target, proximity=proximity, weights=weights)
            opt_elapsed = time.perf_counter() - start

            j_heur = int(record["total_cost"])
            gap_abs = j_heur - j_opt
            if gap_abs < 0:
                print(
                    f"[eval_gap] FAIL side={side} P={proximity}: gap_abs={gap_abs} < 0 "
                    f"(J_heur={j_heur}, J_opt={j_opt}); check cost parity before trusting anything",
                    file=sys.stderr,
                )
                return 1
            gap_pct = 100.0 * gap_abs / j_opt if j_opt else 0.0
            record["gap_pct"] = gap_pct
            rows.append(record)

            opt_values = evaluate(source, target, a_opt, weights=weights, proximity=proximity)
            gap_rows.append(
                {
                    "side": side,
                    "proximity": proximity,
                    "weights_mode": mode,
                    "gap_abs": gap_abs,
                    "gap_pct": gap_pct,
                    "J_opt": j_opt,
                    "J_heur": j_heur,
                    "gens_heur": int(record["gens"]),
                    "elapsed_heur": record["elapsed_s"],
                    "elapsed_opt": round(opt_elapsed, 6),
                    "low_align_opt": opt_values["low_align"],
                    "low_align_heur": record["low_align"],
                    "high_retain_opt": opt_values["high_retain"],
                    "high_retain_heur": record["high_retain"],
                    "mean_disp_opt": opt_values["mean_disp"],
                    "mean_disp_heur": record["mean_disp"],
                }
            )

            common.save_artifacts(
                SCRIPT,
                f"{record['run_id']}-opt",
                source=source,
                target=target,
                result=apply_assignment(source, a_opt),
                assignment=a_opt,
                config={"script": SCRIPT, "side": side, "proximity": proximity, "solver": "scipy-lsa"},
                values={key: opt_values[key] for key in common.METRIC_KEYS},
                extra={"J_opt": j_opt, "elapsed_s": round(opt_elapsed, 6)},
            )

            print(
                f"[{SCRIPT}] side={side} P={proximity} weights={mode} "
                f"J_heur={j_heur:.3e} J_opt={j_opt:.3e} gap={gap_abs:.3e} ({gap_pct:.2f}%) "
                f"gens={record['gens']} heur={record['elapsed_s']:.2f}s opt={opt_elapsed:.2f}s"
            )

    common.save_rows(SCRIPT, rows)

    out_dir = common.RESULTS / SCRIPT
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "gap.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(GAP_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for row in gap_rows:
            writer.writerow(
                {
                    key: ("" if row[key] is None else (f"{row[key]:.6f}" if isinstance(row[key], float) else row[key]))
                    for key in GAP_COLUMNS
                }
            )

    worst = max(row["gap_pct"] for row in gap_rows)
    print(f"[{SCRIPT}] {len(gap_rows)} (side, P) cells, worst gap {worst:.2f}% -> {out_dir / 'gap.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
