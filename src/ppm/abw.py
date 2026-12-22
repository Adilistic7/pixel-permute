"""Day-3 weights A/B: uniform vs auto on the same pair, plus a partitioned metrics table.

Usage:
    python -m ppm.abw -s assets/source.jpg -t assets/target.jpg --side 64 -o out
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .ab import make_quad_sheet
from .io import crop_square, load_rgb, resize, save_rgb
from .mapping import apply_assignment, swap_assignment
from .metrics import (
    HI_T,
    LO_T,
    displacement_map,
    evaluate,
    high_band,
    low_band,
    pearson,
)
from .weights import build_weights


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ppm-abw", description="Day-3 A/B: uniform vs auto weights.")
    parser.add_argument("-s", "--source", required=True, help="source image (provides colors)")
    parser.add_argument("-t", "--target", required=True, help="target image (provides structure)")
    parser.add_argument("--side", type=int, default=64, help="grid side N (8..512, default 64)")
    parser.add_argument("-o", "--out", default="out", help="output directory (default out)")
    parser.add_argument("--proximity", type=int, default=13, help="P (1..60, default 13)")
    parser.add_argument("--swaps-per-pixel", type=int, default=8, help="swap attempts per pixel per gen")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--max-gen", type=int, default=None, help="optional generation cap")
    parser.add_argument("--strength", type=float, default=0.8, help="auto weight strength in [0, 1]")
    parser.add_argument("--weight-min", type=int, default=64, help="auto weight lower bound")
    parser.add_argument("--crop-x", type=float, default=0.0, help="crop offset x in [-1, 1]")
    parser.add_argument("--crop-y", type=float, default=0.0, help="crop offset y in [-1, 1]")
    parser.add_argument("--zoom", type=float, default=1.0, help="zoom >= 1")
    return parser


def _stage(path: str, side: int, crop_x: float, crop_y: float, zoom: float) -> np.ndarray:
    return resize(crop_square(load_rgb(path), x=crop_x, y=crop_y, scale=zoom), side)


def _fmt(value: float) -> str:
    return "nan" if value != value else f"{value:.3f}"


def _row(
    label: str,
    strength: str,
    assignment: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray,
    mask_hi: np.ndarray,
    mask_lo: np.ndarray,
    side: int,
    proximity: int,
    elapsed: float,
) -> dict:
    result = apply_assignment(source, assignment)
    values = evaluate(source, target, assignment, weights=weights, proximity=proximity)

    l_res = low_band(result, side)
    l_tgt = low_band(target, side)
    h_res = high_band(result, side)
    h_src = high_band(source, side)
    low_hi = pearson(l_res.ravel()[mask_hi], l_tgt.ravel()[mask_hi]) if mask_hi.any() else float("nan")
    high_lo = pearson(h_res.ravel()[mask_lo], h_src.ravel()[mask_lo]) if mask_lo.any() else float("nan")

    disp = displacement_map(assignment, side)
    disp_hi = float(disp[mask_hi].mean()) if mask_hi.any() else float("nan")

    return {
        "label": label,
        "strength": strength,
        "low_all": values["low_align"],
        "low_hi": low_hi,
        "high_lo": high_lo,
        "disp_mean": values["mean_disp"],
        "disp_hi": disp_hi,
        "frac_hi": float((weights >= HI_T).mean()),
        "cost": values["total_cost"],
        "elapsed": elapsed,
        "image": result,
    }


def _metrics_section(rows: list[dict], side: int, proximity: int, seed: int) -> str:
    header = (
        "## Day-3 权重对照\n\n"
        f"- side={side}, P={proximity}, seed={seed}\n"
        f"- 分区掩码统一取 auto 权重场（w>={HI_T} 为高权区，w<{LO_T} 为低权区，Day-6 §3.4 口径），两行同区域对比。\n"
        "- disp_hi 为高权区平均位移；frac_w>=200 按各自权重统计。\n\n"
        "| weights | strength | low_freq_all | low_freq_hi | high_freq_lo | disp_mean | disp_hi | frac_w>=200 |\n"
        "|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for row in rows:
        lines.append(
            f"| {row['label']} | {row['strength']} | {_fmt(row['low_all'])} | {_fmt(row['low_hi'])} | "
            f"{_fmt(row['high_lo'])} | {row['disp_mean']:.2f} | {_fmt(row['disp_hi'])} | {row['frac_hi']:.2f} |"
        )
    return header + "\n".join(lines) + "\n"


def _append_section(path: Path, section: str) -> None:
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    marker = "## Day-3 权重对照"
    if marker in existing:
        existing = existing.split(marker)[0].rstrip() + "\n"
    head = existing.rstrip()
    path.write_text((head + "\n\n" if head else "") + section, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if not 8 <= args.side <= 512:
        print(f"[ppm] error: --side must be within 8..512, got {args.side}", file=sys.stderr)
        return 2
    if args.swaps_per_pixel < 1:
        print(f"[ppm] error: --swaps-per-pixel must be >= 1, got {args.swaps_per_pixel}", file=sys.stderr)
        return 2
    if args.max_gen is not None and args.max_gen < 1:
        print(f"[ppm] error: --max-gen must be >= 1, got {args.max_gen}", file=sys.stderr)
        return 2

    proximity = args.proximity
    if not 1 <= proximity <= 60:
        clamped = min(60, max(1, proximity))
        print(f"[ppm] warning: --proximity {proximity} out of 1..60, clamped to {clamped}", file=sys.stderr)
        proximity = clamped

    strength = args.strength
    if not 0.0 <= strength <= 1.0:
        clamped = min(1.0, max(0.0, strength))
        print(f"[ppm] warning: --strength {strength} out of [0, 1], clamped to {clamped}", file=sys.stderr)
        strength = clamped

    w_min = args.weight_min
    if not 1 <= w_min <= 254:
        clamped = min(254, max(1, w_min))
        print(f"[ppm] warning: --weight-min {w_min} out of 1..254, clamped to {clamped}", file=sys.stderr)
        w_min = clamped

    zoom = args.zoom
    if zoom < 1.0:
        print(f"[ppm] warning: --zoom {zoom} < 1.0, clamped to 1.0", file=sys.stderr)
        zoom = 1.0

    try:
        source = _stage(args.source, args.side, args.crop_x, args.crop_y, zoom)
        target = _stage(args.target, args.side, args.crop_x, args.crop_y, zoom)
    except FileNotFoundError as exc:
        print(f"[ppm] error: file not found: {exc.filename}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"[ppm] error: cannot read image: {exc}", file=sys.stderr)
        return 1

    n = args.side * args.side
    weights_uniform = np.full(n, 255, dtype=np.int64)
    weights_auto = build_weights(target, strength=strength, w_min=w_min)
    mask_hi = weights_auto >= HI_T
    mask_lo = weights_auto < LO_T

    print(f"[ppm] abw side={args.side}  P={proximity}  seed={args.seed}  strength={strength:.2f}  w_min={w_min}")

    stats = {"gen": 0, "swapped": 0}

    def on_gen(gen: int, assignment: np.ndarray, swapped: int) -> None:
        stats["gen"] = gen
        stats["swapped"] = swapped

    def run(weights: np.ndarray) -> tuple[np.ndarray, float]:
        stats["gen"] = 0
        stats["swapped"] = 0
        start = time.perf_counter()
        assignment = swap_assignment(
            source,
            target,
            proximity=proximity,
            swaps_per_pixel=args.swaps_per_pixel,
            seed=args.seed,
            max_gen=args.max_gen,
            weights=weights,
            on_gen=on_gen,
        )
        return assignment, time.perf_counter() - start

    uniform_a, uniform_elapsed = run(weights_uniform)
    uniform_row = _row(
        "uniform", "-", uniform_a, source, target, weights_uniform, mask_hi, mask_lo, args.side, proximity, uniform_elapsed
    )
    print(f"[ppm] uniform gen={stats['gen']} elapsed={uniform_elapsed:.1f}s cost={uniform_row['cost']:.3e}")

    auto_a, auto_elapsed = run(weights_auto)
    auto_row = _row(
        "auto", f"{strength:.2f}", auto_a, source, target, weights_auto, mask_hi, mask_lo, args.side, proximity, auto_elapsed
    )
    print(
        f"[ppm] auto    gen={stats['gen']} elapsed={auto_elapsed:.1f}s cost={auto_row['cost']:.3e} "
        f"frac_w>=200={auto_row['frac_hi']:.2f}"
    )

    out_dir = Path(args.out)
    try:
        uniform_path = out_dir / "uniform.png"
        weighted_path = out_dir / "weighted.png"
        weights_path = out_dir / "weights.png"
        contact_path = out_dir / "weighted_contact.png"
        metrics_path = out_dir / "metrics.md"

        save_rgb(uniform_row["image"], str(uniform_path))
        save_rgb(auto_row["image"], str(weighted_path))
        weights_img = np.repeat(weights_auto.astype(np.uint8).reshape(args.side, args.side, 1), 3, axis=2)
        save_rgb(weights_img, str(weights_path))
        make_quad_sheet(source, target, weights_img, auto_row["image"], str(contact_path))
        _append_section(metrics_path, _metrics_section([uniform_row, auto_row], args.side, proximity, args.seed))
    except OSError as exc:
        print(f"[ppm] error: cannot write outputs: {exc}", file=sys.stderr)
        return 1

    print(
        f"[ppm] wrote {uniform_path}, {weighted_path}, {weights_path}, {contact_path}, {metrics_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
