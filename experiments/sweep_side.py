"""Experiment 4 (doc §5.2): side length vs elapsed time.

    python experiments/sweep_side.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common

SCRIPT = "sweep_side"
SIDES = (64, 128, 192, 256)
ENGINE = "numba"


def main() -> int:
    rows = []
    for side in SIDES:
        source, target = common.load_pair(side)
        record = common.run_case(
            SCRIPT,
            side=side,
            proximity=13,
            weights_mode="auto",
            weight_strength=0.8,
            weight_min=64,
            seed=0,
            engine=ENGINE,
            source=source,
            target=target,
        )
        rows.append(record)
        print(
            f"[{SCRIPT}] side={side:>3} n={side * side:>6} gens={record['gens']:>3} "
            f"elapsed={record['elapsed_s']:.2f}s low={record['low_align']:.4f} "
            f"high={record['high_retain']:.4f} disp_norm={record['mean_disp_norm']:.4f}"
        )

    common.save_rows(SCRIPT, rows)
    print(f"[{SCRIPT}] {len(rows)} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
