"""Experiment 2 (doc §5.2): P sensitivity — "face-like" vs "self-like".

    python experiments/sweep_p.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common

SCRIPT = "sweep_p"
SIDE = 128
PROXIMITIES = (8, 10, 13, 16, 20, 26, 32, 40)
SEEDS = (0, 1, 2)
ENGINE = "numba"


def main() -> int:
    source, target = common.load_pair(SIDE)
    rows = []
    for proximity in PROXIMITIES:
        for seed in SEEDS:
            record = common.run_case(
                SCRIPT,
                side=SIDE,
                proximity=proximity,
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
                f"[{SCRIPT}] P={proximity:>2} seed={seed} gens={record['gens']:>3} "
                f"low={record['low_align']:.4f} high={record['high_retain']:.4f} "
                f"disp_norm={record['mean_disp_norm']:.4f} cost={record['total_cost']:.3e} "
                f"{record['elapsed_s']:.2f}s"
            )

    common.save_rows(SCRIPT, rows)
    print(f"[{SCRIPT}] {len(rows)} runs ({len(PROXIMITIES)} P x {len(SEEDS)} seeds)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
