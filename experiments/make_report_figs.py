"""Day-6 report figures (doc §5.5): four PNGs under report/figs/.

    python experiments/make_report_figs.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from ppm.anim import fly_frames, upsample_nearest
from ppm.mapping import apply_assignment, rank_assignment, swap_assignment
from ppm.weights import build_weights

FIGS = common.ROOT / "report" / "figs"
SIDE = 128
SCALE = 2


def _sheet(panels: list[np.ndarray], gap: int = 8, labels: list[str] | None = None) -> Image.Image:
    height = max(panel.shape[0] for panel in panels)
    width = sum(panel.shape[1] for panel in panels) + gap * (len(panels) - 1)
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    x = 0
    for panel in panels:
        canvas[: panel.shape[0], x : x + panel.shape[1]] = panel
        x += panel.shape[1] + gap
    image = Image.fromarray(canvas)
    if labels:
        draw = ImageDraw.Draw(image)
        x = gap
        for panel, label in zip(panels, labels):
            draw.text((x, gap), label, fill=(0, 0, 0))
            x += panel.shape[1] + gap
    return image


def _up(img: np.ndarray) -> np.ndarray:
    return upsample_nearest(img, SCALE)


def fig1_pipeline() -> Path:
    """source | Day-1 rank | Day-2 unweighted 2-opt | Day-3/4 weighted final."""
    source, target = common.load_pair(SIDE)
    rank = rank_assignment(source, target)
    plain = swap_assignment(source, target, seed=0, engine="numba")
    weights = build_weights(target)
    weighted = swap_assignment(source, target, seed=0, engine="numba", weights=weights)

    panels = [
        _up(source),
        _up(apply_assignment(source, rank)),
        _up(apply_assignment(source, plain)),
        _up(apply_assignment(source, weighted)),
    ]
    path = FIGS / "fig1_pipeline.png"
    _sheet(panels).save(path)
    return path


def _keyframe_gens(last: int) -> list[int]:
    wanted = [gen for gen in (0, 50, 100, 200, 300) if gen <= last]
    if last not in wanted:
        wanted.append(last)
    if len(wanted) < 6:
        step = max(1, last // 5)
        for gen in range(0, last, step):
            if gen not in wanted:
                wanted.append(gen)
            if len(wanted) >= 6:
                break
    return sorted(set(wanted))[:6]


def fig2_process_strip() -> Path:
    """Key frames of one search: gen 0 → final (snapshots, ASCII labels)."""
    side = 256
    source, target = common.load_pair(side)
    weights = build_weights(target)
    n = side * side
    snaps: list[np.ndarray] = [np.arange(n, dtype=np.int32)]

    def on_gen(gen: int, assignment: np.ndarray, swapped: int) -> None:
        snaps.append(assignment.copy())

    swap_assignment(
        source,
        target,
        seed=0,
        engine="numba",
        weights=weights,
        on_gen=on_gen,
    )
    last = len(snaps) - 1
    gens = _keyframe_gens(last)
    panels = [_up(apply_assignment(source, snaps[gen])) for gen in gens]
    labels = [f"gen={gen}" if gen < last else f"gen={gen} (final)" for gen in gens]
    path = FIGS / "fig2_process_strip.png"
    _sheet(panels, labels=labels).save(path)
    return path


def fig3_fly_strip() -> Path:
    """Flight frames at t = 0, 0.25, 0.5, 0.75, 1."""
    source, target = common.load_pair(SIDE)
    weights = build_weights(target)
    weighted = swap_assignment(source, target, seed=0, engine="numba", weights=weights)
    frames = [_up(img) for img in fly_frames(source, weighted, frames=5)]
    path = FIGS / "fig3_fly_strip.png"
    _sheet(frames, labels=["t=0", "t=0.25", "t=0.5", "t=0.75", "t=1"]).save(path)
    return path


def fig4_curves() -> Path:
    """P sensitivity curves with ±std error bars and the P=13 default line."""
    rows = [row for row in common.read_rows() if row.get("script") == "sweep_p"]
    proximities = sorted({int(float(row["proximity"])) for row in rows})

    def series(key: str):
        means, stds = [], []
        for proximity in proximities:
            group = [row for row in rows if int(float(row["proximity"])) == proximity]
            values = [float(row[key]) for row in group if row.get(key) not in ("", "nan")]
            means.append(float(np.mean(values)) if values else float("nan"))
            stds.append(float(np.std(values)) if values else float("nan"))
        return np.asarray(means), np.asarray(stds)

    path = FIGS / "fig4_curves.png"
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        csv_path = FIGS / "fig4_curves.csv"
        FIGS.mkdir(parents=True, exist_ok=True)
        columns = ["proximity", "low_align", "high_retain", "mean_disp_norm"]
        lines = [",".join(columns)]
        for proximity in proximities:
            group = [row for row in rows if int(float(row["proximity"])) == proximity]
            values = [
                str(proximity),
                *[f"{np.mean([float(r[key]) for r in group]):.6f}" for key in columns[1:]],
            ]
            lines.append(",".join(values))
        csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("[figs] matplotlib not installed, wrote fig4_curves.csv instead; pip install -e \".[eval]\"")
        return csv_path

    panels = (
        ("low_align", "low-freq align vs target (want high)", "low_align"),
        ("high_retain", "high-freq retain vs source", "high_retain"),
        ("mean_disp_norm", "mean displacement / side (want low)", "mean_disp_norm"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), dpi=150)
    for ax, (key, title, ylabel) in zip(axes, panels):
        mean, std = series(key)
        ax.errorbar(proximities, mean, yerr=std, marker="o", capsize=3, linewidth=1.2)
        ax.axvline(13, color="crimson", linestyle="--", linewidth=1.0, label="P=13 (default)")
        ax.set_xlabel("P (proximity)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> int:
    FIGS.mkdir(parents=True, exist_ok=True)
    for maker in (fig1_pipeline, fig2_process_strip, fig3_fly_strip, fig4_curves):
        path = maker()
        print(f"[figs] {path.relative_to(common.ROOT)}  {path.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
