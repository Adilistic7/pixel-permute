"""Day-2 A/B report: rank vs swap on the same pair, plus metrics.md.

Usage:
    python -m ppm.ab -s assets/source.jpg -t assets/target.jpg --side 64
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .io import crop_square, load_rgb, resize, save_rgb
from .mapping import (
    apply_assignment,
    max_dist_at,
    rank_assignment,
    swap_assignment,
)
from .metrics import evaluate


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ppm-ab", description="Day-2 A/B: rank vs swap.")
    parser.add_argument("-s", "--source", required=True, help="source image (provides colors)")
    parser.add_argument("-t", "--target", required=True, help="target image (provides structure)")
    parser.add_argument("--side", type=int, default=64, help="grid side N (8..512, default 64)")
    parser.add_argument("-o", "--out", default="out", help="output directory (default out)")
    parser.add_argument("--proximity", type=int, default=13, help="P (1..60, default 13)")
    parser.add_argument("--swaps-per-pixel", type=int, default=8, help="swap attempts per pixel per gen")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--max-gen", type=int, default=None, help="optional generation cap")
    parser.add_argument("--crop-x", type=float, default=0.0, help="crop offset x in [-1, 1]")
    parser.add_argument("--crop-y", type=float, default=0.0, help="crop offset y in [-1, 1]")
    parser.add_argument("--zoom", type=float, default=1.0, help="zoom >= 1")
    return parser


def _stage(path: str, side: int, crop_x: float, crop_y: float, zoom: float) -> np.ndarray:
    return resize(crop_square(load_rgb(path), x=crop_x, y=crop_y, scale=zoom), side)


def make_quad_sheet(
    source: np.ndarray, target: np.ndarray, rank_img: np.ndarray, swap_img: np.ndarray, path: str, gap: int = 8
) -> None:
    panels = [source, target, rank_img, swap_img]
    height = max(p.shape[0] for p in panels)
    width = sum(p.shape[1] for p in panels) + gap * (len(panels) - 1)
    sheet = np.full((height, width, 3), 255, dtype=np.uint8)

    x = 0
    for panel in panels:
        sheet[: panel.shape[0], x : x + panel.shape[1]] = panel
        x += panel.shape[1] + gap

    save_rgb(sheet, path)


def _fmt(value: float) -> str:
    return "nan" if value != value else f"{value:.3f}"


def _metrics_md(
    side: int,
    proximity: int,
    seed: int,
    rank_values: dict,
    swap_values: dict,
) -> str:
    rows = [
        ("低频结构对齐（vs 目标）", _fmt(rank_values["low_align"]), _fmt(swap_values["low_align"]), "> 0.80"),
        ("高频纹理保留（vs 源图）", _fmt(rank_values["high_retain"]), _fmt(swap_values["high_retain"]), "> 0.45"),
        ("位移均值（格）", f"{rank_values['mean_disp']:.2f}", f"{swap_values['mean_disp']:.2f}", "swap 显著更小"),
        ("位移 p95（格）", f"{rank_values['disp_p95']:.2f}", f"{swap_values['disp_p95']:.2f}", "swap 显著更小"),
        ("位移归一化（/side）", f"{rank_values['mean_disp_norm']:.3f}", f"{swap_values['mean_disp_norm']:.3f}", "< 0.25"),
        ("总代价", f"{rank_values['total_cost']:.3e}", f"{swap_values['total_cost']:.3e}", "swap 更低"),
        ("收敛代数", "-", str(swap_values["gen"]), "-"),
        ("耗时（s）", f"{rank_values['elapsed']:.3f}", f"{swap_values['elapsed']:.3f}", "-"),
    ]
    lines = [
        "# Day-2 A/B 指标",
        "",
        f"- side={side}, P={proximity}, seed={seed}",
        "- 算法：rank（Day-1 排序映射） vs swap（2-opt 窗口退火）",
        "",
        "| 指标 | rank | swap | 期望 |",
        "|---|---|---|---|",
    ]
    lines += [f"| {name} | {a} | {b} | {want} |" for name, a, b, want in rows]
    lines += [
        "",
        "说明：低频看目标结构是否浮出；高频看源图纹理是否保留。",
        "阈值 >0.80 / >0.45 为 Day-2 待标定的经验值，本表数值即标定结果。",
        "",
    ]
    return "\n".join(lines)


def _collect(
    assignment: np.ndarray, source: np.ndarray, target: np.ndarray, proximity: int, elapsed: float
) -> dict:
    values = evaluate(source, target, assignment, proximity=proximity)
    values["image"] = apply_assignment(source, assignment)
    values["elapsed"] = elapsed
    return values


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

    print(f"[ppm] ab side={args.side}  P={proximity}  seed={args.seed}")

    start = time.perf_counter()
    rank_a = rank_assignment(source, target)
    rank_values = _collect(rank_a, source, target, proximity, time.perf_counter() - start)
    print(f"[ppm] rank elapsed={rank_values['elapsed']:.3f}s cost={rank_values['total_cost']:.3e}")

    stats = {"gen": 0, "swapped": 0}

    def on_gen(gen: int, assignment: np.ndarray, swapped: int) -> None:
        stats["gen"] = gen
        stats["swapped"] = swapped

    start = time.perf_counter()
    swap_a = swap_assignment(
        source,
        target,
        proximity=proximity,
        swaps_per_pixel=args.swaps_per_pixel,
        seed=args.seed,
        max_gen=args.max_gen,
        on_gen=on_gen,
    )
    swap_values = _collect(swap_a, source, target, proximity, time.perf_counter() - start)
    swap_values["gen"] = stats["gen"]
    print(
        f"[ppm] swap gen={stats['gen']} max_dist={max_dist_at(args.side, stats['gen'])} "
        f"swapped={stats['swapped']} elapsed={swap_values['elapsed']:.1f}s cost={swap_values['total_cost']:.3e}"
    )

    out_dir = Path(args.out)
    try:
        rank_path = out_dir / "rank.png"
        swap_path = out_dir / "swap.png"
        sheet_path = out_dir / "ab_contact.png"
        metrics_path = out_dir / "metrics.md"

        save_rgb(rank_values["image"], str(rank_path))
        save_rgb(swap_values["image"], str(swap_path))
        make_quad_sheet(source, target, rank_values["image"], swap_values["image"], str(sheet_path))

        out_dir.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(
            _metrics_md(args.side, proximity, args.seed, rank_values, swap_values), encoding="utf-8"
        )
    except OSError as exc:
        print(f"[ppm] error: cannot write outputs: {exc}", file=sys.stderr)
        return 1

    print(f"[ppm] wrote {rank_path}, {swap_path}, {sheet_path}, {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
