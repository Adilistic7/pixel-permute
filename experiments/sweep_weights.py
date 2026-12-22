"""Experiment 3 (doc §5.2): weight-strength sensitivity.

    python experiments/sweep_weights.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common

SCRIPT = "sweep_weights"
SIDE = 128
STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)
W_MINS = (64, 128)
ENGINE = "numba"


def main() -> int:
    source, target = common.load_pair(SIDE)
    rows = []
    for strength in STRENGTHS:
        for w_min in W_MINS:
            record = common.run_case(
                SCRIPT,
                side=SIDE,
                proximity=13,
                weights_mode="auto",
                weight_strength=strength,
                weight_min=w_min,
                seed=0,
                engine=ENGINE,
                source=source,
                target=target,
            )
            rows.append(record)
            print(
                f"[{SCRIPT}] strength={strength:.2f} w_min={w_min:>3} gens={record['gens']:>3} "
                f"low={record['low_align']:.4f} low_hi={record['low_align_hi']:.4f} "
                f"high_lo={'nan' if record['high_retain_lo'] is None else format(record['high_retain_lo'], '.4f')} "
                f"frac={record['frac_w_ge200']:.2f} {record['elapsed_s']:.2f}s"
            )

    common.save_rows(SCRIPT, rows)
    print(f"[{SCRIPT}] {len(rows)} runs ({len(STRENGTHS)} strengths x {len(W_MINS)} w_min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
