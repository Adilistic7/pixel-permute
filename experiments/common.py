"""Shared plumbing for the Day-6 experiments (doc §5.1).

Every run records its config (including seed and engine), a content-hashed
``run_id``, the canonical ``metrics.evaluate`` record, and one row in
``experiments/results/runs.csv``. Algorithm code and default parameters are
never touched here.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from ppm.io import crop_square, load_rgb, make_contact_sheet, resize, save_rgb
from ppm.mapping import swap_assignment
from ppm.metrics import evaluate
from ppm.weights import build_weights

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
RESULTS = ROOT / "experiments" / "results"
CSV_PATH = RESULTS / "runs.csv"

METRIC_KEYS = (
    "total_cost",
    "low_align",
    "high_retain",
    "psnr",
    "mean_disp",
    "max_disp",
    "disp_p95",
    "mean_disp_norm",
    "frac_w_ge200",
    "low_align_hi",
    "high_retain_lo",
    "mean_disp_hi",
)

COLUMNS = (
    "run_id",
    "script",
    "side",
    "proximity",
    "weights_mode",
    "weight_strength",
    "weight_min",
    "seed",
    "engine",
    "gens",
    "elapsed_s",
    "gap_pct",
) + METRIC_KEYS

INT_COLUMNS = frozenset({"side", "proximity", "weight_min", "seed", "gens", "total_cost"})


def _sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def input_digest(source: np.ndarray, target: np.ndarray) -> str:
    """First 16 hex chars of sha1 over the resized input pair."""
    h = hashlib.sha1()
    h.update(np.ascontiguousarray(source).tobytes())
    h.update(np.ascontiguousarray(target).tobytes())
    return h.hexdigest()[:16]


def load_pair(side: int, source_path: Path | None = None, target_path: Path | None = None):
    """Same image chain as the CLI: crop_square → resize (doc §5.1)."""
    src_path = Path(source_path) if source_path else ASSETS / "source.jpg"
    tgt_path = Path(target_path) if target_path else ASSETS / "target.jpg"
    source = resize(crop_square(load_rgb(str(src_path))), side)
    target = resize(crop_square(load_rgb(str(tgt_path))), side)
    return source, target


def make_weights(mode: str, target: np.ndarray, strength: float, w_min: int) -> np.ndarray:
    """Weights for a run; ``uniform`` is the all-255 field used by Day-2."""
    n = target.shape[0] * target.shape[1]
    if mode == "uniform":
        return np.full(n, 255, dtype=np.int64)
    if mode == "auto":
        return build_weights(target, strength=strength, w_min=w_min)
    raise ValueError(f"weights_mode must be 'uniform' or 'auto', got {mode!r}")


def make_run_id(script: str, config: dict, digest: str) -> str:
    payload = json.dumps({"config": config, "input": digest}, sort_keys=True, separators=(",", ":"))
    return f"{script}-{_sha1(payload.encode('utf-8'))[:8]}"


def _format_value(column: str, value) -> str:
    if value is None:
        return ""
    if column in INT_COLUMNS:
        return str(int(value))
    if isinstance(value, str):
        return value
    f = float(value)
    if math.isnan(f):
        return "nan"
    if math.isinf(f):
        return "inf" if f > 0 else "-inf"
    return f"{f:.6f}"


def format_row(record: dict) -> dict:
    return {column: _format_value(column, record.get(column)) for column in COLUMNS}


def read_rows() -> list[dict]:
    if not CSV_PATH.exists():
        return []
    import csv

    with CSV_PATH.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return [{column: (row.get(column) or "") for column in COLUMNS} for row in reader]


def write_rows(rows: list[dict]) -> Path:
    """Rewrite ``runs.csv`` keeping the fixed column order (doc §5.1)."""
    import csv

    RESULTS.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(COLUMNS), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in COLUMNS})
    return CSV_PATH


def save_rows(script: str, records: list[dict]) -> Path:
    """Replace this script's rows in ``runs.csv`` in place (stable ordering)."""
    existing = read_rows()
    first = next((i for i, row in enumerate(existing) if row.get("script") == script), len(existing))
    kept = [row for row in existing if row.get("script") != script]
    merged = kept[:first] + [format_row(rec) for rec in records] + kept[first:]
    return write_rows(merged)


def save_artifacts(
    script: str,
    run_id: str,
    *,
    source: np.ndarray,
    target: np.ndarray,
    result: np.ndarray,
    assignment: np.ndarray,
    config: dict,
    values: dict,
    extra: dict | None = None,
) -> Path:
    """Write ``config.json``, ``metrics.json``, ``result.png`` and ``contact.png``."""
    out_dir = RESULTS / script / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps({**config, "run_id": run_id}, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    metrics = {**values, **(extra or {}), "run_id": run_id, "side": int(source.shape[0])}
    (out_dir / "metrics.json").write_text(
        json.dumps(_jsonable(metrics), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    save_rgb(result, str(out_dir / "result.png"))
    make_contact_sheet(source, target, result, str(out_dir / "contact.png"))
    np.save(out_dir / "assignment.npy", np.asarray(assignment, dtype=np.int32))
    return out_dir


def _jsonable(values: dict) -> dict:
    out = {}
    for key, value in values.items():
        if isinstance(value, (np.integer,)):
            out[key] = int(value)
        elif isinstance(value, (np.floating,)):
            out[key] = None if not np.isfinite(value) else float(value)
        elif isinstance(value, float) and not math.isfinite(value):
            out[key] = None
        else:
            out[key] = value
    return out


def run_case(
    script: str,
    *,
    side: int,
    proximity: int = 13,
    weights_mode: str = "auto",
    weight_strength: float = 0.8,
    weight_min: int = 64,
    seed: int = 0,
    engine: str = "numba",
    max_gen: int | None = None,
    init: str = "identity",
    gap_pct: float | None = None,
    source: np.ndarray | None = None,
    target: np.ndarray | None = None,
    save: bool = True,
) -> dict:
    """Run one heuristic configuration and return its CSV record."""
    if source is None or target is None:
        source, target = load_pair(side)
    _ensure_warm(engine)
    weights = make_weights(weights_mode, target, weight_strength, weight_min)

    config = {
        "script": script,
        "side": int(side),
        "proximity": int(proximity),
        "weights_mode": weights_mode,
        "weight_strength": float(weight_strength),
        "weight_min": int(weight_min),
        "seed": int(seed),
        "engine": engine,
        "init": init,
        "max_gen": None if max_gen is None else int(max_gen),
        "swaps_per_pixel": 8,
    }
    run_id = make_run_id(script, config, input_digest(source, target))

    gens = {"value": 0}

    def on_gen(gen: int, assignment: np.ndarray, swapped: int) -> None:
        gens["value"] = gen

    start = time.perf_counter()
    assignment = swap_assignment(
        source,
        target,
        proximity=int(proximity),
        seed=int(seed),
        max_gen=max_gen,
        init=init,
        weights=weights if weights_mode == "auto" else None,
        engine=engine,
        on_gen=on_gen,
    )
    elapsed = time.perf_counter() - start

    values = evaluate(source, target, assignment, weights=weights, proximity=int(proximity))
    record = {
        **config,
        "run_id": run_id,
        "gens": int(gens["value"]),
        "elapsed_s": round(float(elapsed), 6),
        "gap_pct": None if gap_pct is None else float(gap_pct),
        **values,
    }

    if save:
        from ppm.mapping import apply_assignment

        save_artifacts(
            script,
            run_id,
            source=source,
            target=target,
            result=apply_assignment(source, assignment),
            assignment=assignment,
            config=config,
            values={key: record[key] for key in METRIC_KEYS},
            extra={"gens": record["gens"], "elapsed_s": record["elapsed_s"], "gap_pct": record["gap_pct"]},
        )
    return record


def mean_std(values: list[float]) -> tuple[float, float]:
    """Mean and population std over the available (non-None) values."""
    usable = [float(v) for v in values if v is not None]
    if not usable:
        return float("nan"), float("nan")
    arr = np.asarray(usable, dtype=np.float64)
    return float(arr.mean()), float(arr.std())


_WARMED = {"done": False}


def _ensure_warm(engine: str) -> None:
    """Compile the numba kernel once so the first timed run is not polluted."""
    if _WARMED["done"] or engine == "py":
        return
    from ppm.fast import warmup

    warmup()
    _WARMED["done"] = True
