"""CLI entry point: python -m ppm.cli -s source.jpg -t target.jpg -o out/result.png."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from . import __version__
from .ab import make_quad_sheet
from .anim import render_fly_gif, render_process_gif
from .fast import numba_available
from .io import crop_square, load_rgb, make_contact_sheet, resize, save_rgb
from .mapping import max_dist_at, rank_assignment, swap_assignment, total_cost
from .metrics import evaluate
from .render import render, render_frames
from .weights import build_weights, load_weights


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ppm", description="Pixel-permute: target structure, source colors.")
    parser.add_argument("-s", "--source", required=True, help="source image (provides colors)")
    parser.add_argument("-t", "--target", required=True, help="target image (provides structure)")
    parser.add_argument("--side", type=int, default=128, help="grid side N (8..512, default 128)")
    parser.add_argument("-o", "--out", default="out/result.png", help="result path (default out/result.png)")
    parser.add_argument(
        "--algorithm", choices=("rank", "swap"), default="swap", help="mapping algorithm (default swap)"
    )
    parser.add_argument("--proximity", type=int, default=13, help="P, spatial importance (1..60, default 13)")
    parser.add_argument("--swaps-per-pixel", type=int, default=8, help="swap attempts per pixel per gen (default 8)")
    parser.add_argument("--seed", type=int, default=0, help="random seed for swap (default 0)")
    parser.add_argument("--max-gen", type=int, default=None, help="optional generation cap for swap")
    parser.add_argument("--save-assignment", default=None, help="optional: save assignment as .npy")
    parser.add_argument("--no-contact", action="store_true", help="skip the contact sheet")
    parser.add_argument(
        "--weights", choices=("uniform", "auto", "file"), default="auto", help="importance weights (default auto)"
    )
    parser.add_argument("--weight-strength", type=float, default=0.8, help="auto weight strength in [0, 1]")
    parser.add_argument("--weight-min", type=int, default=64, help="auto weight lower bound in [1, 254]")
    parser.add_argument("--weights-file", default=None, help="external weights (.npy or grayscale image)")
    parser.add_argument("--save-weights", default=None, help="save weights as .npy plus a .png heat map")
    parser.add_argument("--crop-x", type=float, default=0.0, help="shared crop offset x in [-1, 1]")
    parser.add_argument("--crop-y", type=float, default=0.0, help="shared crop offset y in [-1, 1]")
    parser.add_argument("--zoom", type=float, default=1.0, help="shared zoom >= 1")
    parser.add_argument("--source-crop-x", type=float, default=None, help="source-only crop x")
    parser.add_argument("--source-crop-y", type=float, default=None, help="source-only crop y")
    parser.add_argument("--source-zoom", type=float, default=None, help="source-only zoom >= 1")
    parser.add_argument("--target-crop-x", type=float, default=None, help="target-only crop x")
    parser.add_argument("--target-crop-y", type=float, default=None, help="target-only crop y")
    parser.add_argument("--target-zoom", type=float, default=None, help="target-only zoom >= 1")
    parser.add_argument("--frames", default=None, help="optional: directory for intermediate frames")
    parser.add_argument(
        "--engine",
        choices=("auto", "numba", "py"),
        default="auto",
        help="swap kernel: auto (numba if installed) | numba | py (default auto)",
    )
    parser.add_argument(
        "--anim", choices=("none", "fly", "process", "both"), default="both", help="animation output (default both)"
    )
    parser.add_argument("--anim-frames", type=int, default=0, help="frames per animation, 0 = auto (fly 90 / process 60)")
    parser.add_argument("--anim-fps", type=float, default=0.0, help="fps per animation, 0 = auto (fly 20 / process 12)")
    parser.add_argument("--anim-scale", type=int, default=4, help="pixel scale 1..8 (default 4 -> 512x512)")
    parser.add_argument("--anim-dir", default="out/anim", help="GIF output directory (default out/anim)")
    parser.add_argument("--anim-keep-frames", action="store_true", help="keep per-frame PNGs under <anim-dir>/frames")
    parser.add_argument("--max-snapshots", type=int, default=1000, help="snapshot cap for process replay (default 1000)")
    parser.add_argument("--version", action="version", version=f"ppm {__version__}")
    return parser


def _load_stage(path: str, side: int, crop_x: float, crop_y: float, zoom: float) -> tuple:
    img = load_rgb(path)
    squared = crop_square(img, x=crop_x, y=crop_y, scale=zoom)
    return resize(squared, side), img.shape[1], img.shape[0], squared.shape[0]


def _pick(value, fallback):
    return fallback if value is None else value


def _clamp_zoom(value: float, label: str) -> float:
    if value < 1.0:
        print(f"[ppm] warning: --{label} {value} < 1.0, clamped to 1.0", file=sys.stderr)
        return 1.0
    return value


def _weights_image(weights: np.ndarray, side: int) -> np.ndarray:
    gray = np.asarray(weights, dtype=np.uint8).reshape(side, side, 1)
    return np.repeat(gray, 3, axis=2)


def _weights_paths(prefix: str) -> tuple[Path, Path]:
    path = Path(prefix)
    if path.suffix.lower() == ".npy":
        return path, path.with_suffix(".png")
    return Path(f"{prefix}.npy"), Path(f"{prefix}.png")


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if not 8 <= args.side <= 512:
        print(f"[ppm] error: --side must be within 8..512, got {args.side}", file=sys.stderr)
        return 2
    if args.swaps_per_pixel < 1:
        print(f"[ppm] error: --swaps-per-pixel must be >= 1, got {args.swaps_per_pixel}", file=sys.stderr)
        return 2
    if args.max_gen is not None and args.max_gen < 1:
        print(f"[ppm] error: --max-gen must be >= 1, got {args.max_gen}", file=sys.stderr)
        return 2
    if args.weights == "file" and not args.weights_file:
        print("[ppm] error: --weights file requires --weights-file", file=sys.stderr)
        return 2
    if args.anim_frames != 0 and args.anim_frames < 2:
        print(f"[ppm] error: --anim-frames must be 0 or >= 2, got {args.anim_frames}", file=sys.stderr)
        return 2
    if args.anim_fps < 0.0:
        print(f"[ppm] error: --anim-fps must be >= 0, got {args.anim_fps}", file=sys.stderr)
        return 2
    if args.max_snapshots < 1:
        print(f"[ppm] error: --max-snapshots must be >= 1, got {args.max_snapshots}", file=sys.stderr)
        return 2

    engine = args.engine
    if engine == "numba" and not numba_available():
        print(
            "[ppm] error: --engine numba requires the optional dependency numba; "
            "install it with: pip install 'numba>=0.59' (or use --engine py)",
            file=sys.stderr,
        )
        return 1
    if engine == "auto":
        if numba_available():
            engine = "numba"
        else:
            print("[ppm] warning: numba not installed, --engine auto falls back to the py kernel", file=sys.stderr)
            engine = "py"

    anim_scale = args.anim_scale
    if not 1 <= anim_scale <= 8:
        clamped = min(8, max(1, anim_scale))
        print(f"[ppm] warning: --anim-scale {anim_scale} out of 1..8, clamped to {clamped}", file=sys.stderr)
        anim_scale = clamped

    proximity = args.proximity
    if not 1 <= proximity <= 60:
        clamped = min(60, max(1, proximity))
        print(f"[ppm] warning: --proximity {proximity} out of 1..60, clamped to {clamped}", file=sys.stderr)
        proximity = clamped

    strength = args.weight_strength
    if not 0.0 <= strength <= 1.0:
        clamped = min(1.0, max(0.0, strength))
        print(f"[ppm] warning: --weight-strength {strength} out of [0, 1], clamped to {clamped}", file=sys.stderr)
        strength = clamped

    w_min = args.weight_min
    if not 1 <= w_min <= 254:
        clamped = min(254, max(1, w_min))
        print(f"[ppm] warning: --weight-min {w_min} out of 1..254, clamped to {clamped}", file=sys.stderr)
        w_min = clamped

    zoom = _clamp_zoom(args.zoom, "zoom")
    src_x = _pick(args.source_crop_x, args.crop_x)
    src_y = _pick(args.source_crop_y, args.crop_y)
    tgt_x = _pick(args.target_crop_x, args.crop_x)
    tgt_y = _pick(args.target_crop_y, args.crop_y)
    src_zoom = _clamp_zoom(_pick(args.source_zoom, zoom), "source-zoom")
    tgt_zoom = _clamp_zoom(_pick(args.target_zoom, zoom), "target-zoom")

    try:
        source, src_w, src_h, src_crop = _load_stage(args.source, args.side, src_x, src_y, src_zoom)
        target, tgt_w, tgt_h, tgt_crop = _load_stage(args.target, args.side, tgt_x, tgt_y, tgt_zoom)
    except FileNotFoundError as exc:
        print(f"[ppm] error: file not found: {exc.filename}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"[ppm] error: cannot read image: {exc}", file=sys.stderr)
        return 1

    per_image_crop = any(
        value is not None
        for value in (
            args.source_crop_x,
            args.source_crop_y,
            args.source_zoom,
            args.target_crop_x,
            args.target_crop_y,
            args.target_zoom,
        )
    )
    if per_image_crop:
        print(
            f"[ppm] crop source={src_w}x{src_h}->{src_crop}x{src_crop}  "
            f"target={tgt_w}x{tgt_h}->{tgt_crop}x{tgt_crop}"
        )

    n = args.side * args.side
    weights_arr: np.ndarray | None = None
    swap_weights: np.ndarray | None = None
    if args.algorithm == "swap" or args.save_weights:
        if args.weights == "uniform":
            weights_arr = np.full(n, 255, dtype=np.int64)
        elif args.weights == "file":
            try:
                weights_arr = load_weights(args.weights_file, args.side)
            except (OSError, ValueError) as exc:
                print(f"[ppm] error: cannot load weights: {exc}", file=sys.stderr)
                return 1
        else:
            weights_arr = build_weights(target, strength=strength, w_min=w_min)
        if args.algorithm == "swap" and args.weights != "uniform":
            swap_weights = weights_arr

    stats = {"gen": 0, "swapped": 0, "overflow": False}
    want_anim = args.algorithm == "swap" and args.anim != "none"
    snapshots: list[np.ndarray] = []
    if want_anim:
        # gen 0: the initial permutation (CLI always starts from identity).
        snapshots.append(np.arange(n, dtype=np.int32))

    def on_gen(gen: int, assignment: np.ndarray, swapped: int) -> None:
        stats["gen"] = gen
        stats["swapped"] = swapped
        if not want_anim:
            return
        if len(snapshots) < args.max_snapshots:
            snapshots.append(assignment.copy())
        elif not stats["overflow"]:
            stats["overflow"] = True
            print(
                f"[ppm] warning: --max-snapshots {args.max_snapshots} reached, "
                "later generations are not recorded",
                file=sys.stderr,
            )

    start = time.perf_counter()
    if args.algorithm == "rank":
        assignment = rank_assignment(source, target)
    else:
        assignment = swap_assignment(
            source,
            target,
            proximity=proximity,
            swaps_per_pixel=args.swaps_per_pixel,
            seed=args.seed,
            max_gen=args.max_gen,
            weights=swap_weights,
            engine=engine,
            on_gen=on_gen,
        )
    elapsed = time.perf_counter() - start

    out = render(source, assignment)

    try:
        save_rgb(out, args.out)
        written = [args.out]
        if not args.no_contact:
            stem = Path(args.out).stem
            name = f"{stem}_contact.png" if args.algorithm == "swap" else "contact.png"
            contact_path = str(Path(args.out).parent / name)
            if args.algorithm == "swap" and weights_arr is not None and args.weights != "uniform":
                make_quad_sheet(source, target, _weights_image(weights_arr, args.side), out, contact_path)
            else:
                make_contact_sheet(source, target, out, contact_path)
            written.append(contact_path)
        if args.save_assignment:
            assign_path = Path(args.save_assignment)
            assign_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(assign_path, assignment)
            written.append(str(assign_path))
        if args.save_weights:
            npy_path, png_path = _weights_paths(args.save_weights)
            npy_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(npy_path, weights_arr)
            save_rgb(_weights_image(weights_arr, args.side), str(png_path))
            written.extend([str(npy_path), str(png_path)])
    except OSError as exc:
        print(f"[ppm] error: cannot write output: {exc}", file=sys.stderr)
        return 1

    if weights_arr is not None:
        if args.weights == "uniform":
            print("[ppm] weights=uniform  mean=255  min=255  max=255")
        elif args.weights == "auto":
            print(
                f"[ppm] weights=auto  strength={strength:.2f}  w_min={w_min}  "
                f"mean={weights_arr.mean():.1f}  min={int(weights_arr.min())}  max={int(weights_arr.max())}"
            )
        else:
            print(
                f"[ppm] weights=file  mean={weights_arr.mean():.1f}  "
                f"min={int(weights_arr.min())}  max={int(weights_arr.max())}"
            )

    if args.algorithm == "rank":
        print(
            f"[ppm] source={args.source} {src_w}x{src_h} -> crop {src_crop}x{src_crop} -> {args.side}x{args.side}"
        )
        print(f"[ppm] mapping=rank  n={n}  elapsed={elapsed * 1000.0:.1f}ms")
    else:
        final_cost = total_cost(assignment, source, target, weights=weights_arr, proximity=proximity)
        weight_tag = f"{args.weights}({strength:.2f})" if args.weights == "auto" else args.weights
        print(
            f"[ppm] algorithm=swap  engine={engine}  rng=splitmix64  side={args.side}  n={n}  "
            f"P={proximity}  seed={args.seed}  swaps={args.swaps_per_pixel}n  weights={weight_tag}"
        )
        snap_tag = f"  snapshots={len(snapshots)}" if want_anim else ""
        print(
            f"[ppm] gen={stats['gen']}  max_dist={max_dist_at(args.side, stats['gen'])}  "
            f"swapped={stats['swapped']}{snap_tag}  cost={final_cost:.3e}  elapsed={elapsed:.1f}s"
        )
    values = evaluate(source, target, assignment, weights=weights_arr, proximity=proximity)
    frac = "-" if values["frac_w_ge200"] is None else f"{values['frac_w_ge200']:.2f}"
    print(
        f"[ppm] metrics (Day-6 口径)  low_align={values['low_align']:.3f}  "
        f"high_retain={values['high_retain']:.3f}  mean_disp_norm={values['mean_disp_norm']:.4f}  "
        f"frac_w>=200={frac}  psnr={values['psnr']:.2f}dB"
    )
    print(f"[ppm] wrote {', '.join(written)}")

    if want_anim:
        anim_dir = Path(args.anim_dir)
        keep_dir = anim_dir / "frames" if args.anim_keep_frames else None
        try:
            if args.anim in ("fly", "both"):
                fly_frames = args.anim_frames or 90
                fly_fps = args.anim_fps or 20.0
                fly_path = render_fly_gif(
                    source,
                    assignment,
                    anim_dir / "fly.gif",
                    frames=fly_frames,
                    fps=fly_fps,
                    scale=anim_scale,
                    keep_frames_dir=keep_dir,
                )
                print(
                    f"[ppm] anim: fly  {fly_frames} frames @{fly_fps:g}fps -> {fly_path} "
                    f"({fly_path.stat().st_size / 1e6:.1f} MB)"
                )
            if args.anim in ("process", "both"):
                proc_frames = args.anim_frames or 60
                proc_fps = args.anim_fps or 12.0
                proc_path = render_process_gif(
                    source,
                    snapshots,
                    anim_dir / "process.gif",
                    frames=proc_frames,
                    fps=proc_fps,
                    scale=anim_scale,
                    keep_frames_dir=keep_dir,
                )
                print(
                    f"[ppm] anim: process  {proc_frames} frames @{proc_fps:g}fps -> {proc_path} "
                    f"({proc_path.stat().st_size / 1e6:.1f} MB)"
                )
        except (OSError, ValueError) as exc:
            print(f"[ppm] error: cannot write animation: {exc}", file=sys.stderr)
            return 1

    if args.frames:
        try:
            frames = render_frames(source, assignment, args.frames)
        except OSError as exc:
            print(f"[ppm] error: cannot write frames: {exc}", file=sys.stderr)
            return 1
        print(f"[ppm] frames={len(frames)} dir={args.frames}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
