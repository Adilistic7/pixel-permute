"""Experiment 5 (doc §5.2): how much does the random seed move the result?

    python experiments/sweep_seed.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common

SCRIPT = "sweep_seed"
SIDE = 128
SEEDS = (0, 1, 2, 3, 4)
ENGINE = "numba"


def main() -> int:
    source, target = common.load_pair(SIDE)
    rows = []
    for seed in SEEDS:
        record = common.run_case(
            SCRIPT,
            side=SIDE,
            proximity=13,
            weights_mode="auto",
            weight_strength=0.8,
            weight_min=64,
            seed=seed,
            engine=ENGINE,
            source=source,
            target=target,
        )
        rows.append(record)
        print(
            f"[{SCRIPT}] seed={seed} gens={record['gens']} cost={record['total_cost']:.3e} "
            f"low={record['low_align']:.4f} high={record['high_retain']:.4f} "
            f"disp_norm={record['mean_disp_norm']:.4f} {record['elapsed_s']:.2f}s"
        )

    common.save_rows(SCRIPT, rows)
    low_mean, low_std = common.mean_std([r["low_align"] for r in rows])
    low_min = min(r["low_align"] for r in rows)
    low_max = max(r["low_align"] for r in rows)
    print(
        f"[{SCRIPT}] low_align mean={low_mean:.4f} std={low_std:.4f} "
        f"range={low_max - low_min:.4f} (seeds {SEEDS})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
