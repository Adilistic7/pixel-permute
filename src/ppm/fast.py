"""Day-4 speed layer: splitmix64 random source + one-generation swap kernel.

Two engines share the exact same random stream and integer semantics:

- ``swap_generation_py``: pure-Python reference (portable, used as the oracle).
- ``swap_generation``: numba ``@njit(cache=True)`` kernel, bit-identical to py.

``next_u64`` is splitmix64 (doc 3.2). The Python version masks every step with
``MASK`` because Python ints do not wrap; numba's ``uint64`` wraps on its own.
Every RNG constant is written as an inline ``np.uint64(...)`` literal inside the
kernel so numba never widens ``uint64 >> int64`` into int64.

The state argument must be typed ``uint64`` on every call. In the Python outer
loop pass ``np.uint64(state)``: numba specialises on the runtime type of the
argument, and a plain Python int would compile an int64 variant with different
overflow behaviour.
"""

from __future__ import annotations

import numpy as np

MASK = 0xFFFFFFFFFFFFFFFF
GOLDEN = 0x9E3779B97F4A7C15
M1 = 0xBF58476D1CE4E5B9
M2 = 0x94D049BB133111EB

try:  # pragma: no cover - exercised through numba_available()
    from numba import njit

    _NUMBA = True
except Exception:  # noqa: BLE001 - any import failure means "accelerator absent"
    njit = None  # type: ignore[assignment]
    _NUMBA = False


def numba_available() -> bool:
    """True when the numba accelerator can be used."""
    return _NUMBA


def _next_u64_py(state: int) -> tuple[int, int]:
    """splitmix64 step, pure Python; returns ``(new_state, output)``."""
    state = (state + GOLDEN) & MASK
    z = state
    z = ((z ^ (z >> 30)) * M1) & MASK
    z = ((z ^ (z >> 27)) * M2) & MASK
    return state, z ^ (z >> 31)


def swap_generation_py(
    a,
    state,
    max_dist,
    n,
    side,
    P,
    sx,
    sy,
    sr,
    sg,
    sb,
    tx,
    ty,
    tr,
    tg,
    tb,
    w,
    proposals,
):
    """Pure-Python reference for one generation (doc 3.1 pseudo-code).

    Mutates ``a`` in place, returns ``(new_state, swapped)``. Bit-identical to
    the numba kernel: same PRNG, same consumption order (i, dx, dy), same int64
    cost expression.
    """
    md = int(max_dist)
    span = 2 * md + 1
    total = int(n)
    width = int(side)
    p = int(P)
    swapped = 0
    next_u64 = _next_u64_py
    for _ in range(int(proposals)):
        state, r0 = next_u64(state)
        state, r1 = next_u64(state)
        state, r2 = next_u64(state)

        i = r0 % total
        ix = i % width
        iy = i // width
        jx = ix + (r1 % span - md)
        jy = iy + (r2 % span - md)
        if jx < 0:
            jx = 0
        elif jx >= width:
            jx = width - 1
        if jy < 0:
            jy = 0
        elif jy >= width:
            jy = width - 1
        j = jy * width + jx
        if j == i:
            continue

        ai = int(a[i])
        aj = int(a[j])
        old = _cost_py(i, ai, p, sx, sy, sr, sg, sb, tx, ty, tr, tg, tb, w) + _cost_py(
            j, aj, p, sx, sy, sr, sg, sb, tx, ty, tr, tg, tb, w
        )
        new = _cost_py(i, aj, p, sx, sy, sr, sg, sb, tx, ty, tr, tg, tb, w) + _cost_py(
            j, ai, p, sx, sy, sr, sg, sb, tx, ty, tr, tg, tb, w
        )
        if new < old:
            a[i] = aj
            a[j] = ai
            swapped += 1
    return state, swapped


def _cost_py(t, s, p, sx, sy, sr, sg, sb, tx, ty, tr, tg, tb, w):
    """Scalar int-only cost, identical to ``mapping.cost``."""
    dr = tr[t] - sr[s]
    dg = tg[t] - sg[s]
    db = tb[t] - sb[s]
    c = w[t] * (dr * dr + dg * dg + db * db)
    dx = tx[t] - sx[s]
    dy = ty[t] - sy[s]
    d = dx * dx + dy * dy
    return c + (p * d) * (p * d)


if _NUMBA:

    @njit(cache=True)
    def _next_u64_nb(state):
        """splitmix64 step inside numba; returns ``(new_state, output)`` as uint64."""
        state = state + np.uint64(0x9E3779B97F4A7C15)
        z = state
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return state, np.uint64(z ^ (z >> np.uint64(31)))

    @njit(cache=True)
    def _cost_nb(t, s, p, sx, sy, sr, sg, sb, tx, ty, tr, tg, tb, w):
        dr = tr[t] - sr[s]
        dg = tg[t] - sg[s]
        db = tb[t] - sb[s]
        c = w[t] * (dr * dr + dg * dg + db * db)
        dx = tx[t] - sx[s]
        dy = ty[t] - sy[s]
        d = dx * dx + dy * dy
        return c + (p * d) * (p * d)

    @njit(cache=True, nogil=True)
    def _swap_generation_nb(
        a,
        state,
        max_dist,
        n,
        side,
        P,
        sx,
        sy,
        sr,
        sg,
        sb,
        tx,
        ty,
        tr,
        tg,
        tb,
        w,
        proposals,
    ):
        """One generation of 2-opt proposals; in-place on int32 ``a``."""
        swapped = np.int64(0)
        span = np.int64(2) * max_dist + np.int64(1)
        for _ in range(proposals):
            state, r0 = _next_u64_nb(state)
            state, r1 = _next_u64_nb(state)
            state, r2 = _next_u64_nb(state)

            i = np.int64(r0 % np.uint64(n))
            ix = i % side
            iy = i // side
            jx = ix + np.int64(r1 % np.uint64(span)) - max_dist
            jy = iy + np.int64(r2 % np.uint64(span)) - max_dist
            if jx < 0:
                jx = np.int64(0)
            elif jx >= side:
                jx = side - np.int64(1)
            if jy < 0:
                jy = np.int64(0)
            elif jy >= side:
                jy = side - np.int64(1)
            j = jy * side + jx
            if j == i:
                continue

            ai = np.int64(a[i])
            aj = np.int64(a[j])
            old = _cost_nb(i, ai, P, sx, sy, sr, sg, sb, tx, ty, tr, tg, tb, w) + _cost_nb(
                j, aj, P, sx, sy, sr, sg, sb, tx, ty, tr, tg, tb, w
            )
            new = _cost_nb(i, aj, P, sx, sy, sr, sg, sb, tx, ty, tr, tg, tb, w) + _cost_nb(
                j, ai, P, sx, sy, sr, sg, sb, tx, ty, tr, tg, tb, w
            )
            if new < old:
                a[i] = np.int32(aj)
                a[j] = np.int32(ai)
                swapped += np.int64(1)
        return state, swapped

    def swap_generation(
        a,
        state,
        max_dist,
        n,
        side,
        P,
        sx,
        sy,
        sr,
        sg,
        sb,
        tx,
        ty,
        tr,
        tg,
        tb,
        w,
        proposals,
    ):
        """numba kernel wrapper: normalises dtypes, returns ``(int_state, int_swapped)``."""
        new_state, swapped = _swap_generation_nb(
            np.ascontiguousarray(a, dtype=np.int32),
            np.uint64(state),
            np.int64(max_dist),
            np.int64(n),
            np.int64(side),
            np.int64(P),
            np.ascontiguousarray(sx, dtype=np.int64),
            np.ascontiguousarray(sy, dtype=np.int64),
            np.ascontiguousarray(sr, dtype=np.int64),
            np.ascontiguousarray(sg, dtype=np.int64),
            np.ascontiguousarray(sb, dtype=np.int64),
            np.ascontiguousarray(tx, dtype=np.int64),
            np.ascontiguousarray(ty, dtype=np.int64),
            np.ascontiguousarray(tr, dtype=np.int64),
            np.ascontiguousarray(tg, dtype=np.int64),
            np.ascontiguousarray(tb, dtype=np.int64),
            np.ascontiguousarray(w, dtype=np.int64),
            np.int64(proposals),
        )
        return int(new_state), int(swapped)

    def warmup() -> None:
        """Compile the kernel once on throwaway side=8 data (one proposal)."""
        side = 8
        n = side * side
        a = np.arange(n, dtype=np.int32)
        zeros = np.zeros(n, dtype=np.int64)
        w = np.full(n, 255, dtype=np.int64)
        _swap_generation_nb(
            a,
            np.uint64(0),
            np.int64(side),
            np.int64(n),
            np.int64(side),
            np.int64(13),
            zeros,
            zeros,
            zeros,
            zeros,
            zeros,
            zeros,
            zeros,
            zeros,
            zeros,
            zeros,
            w,
            np.int64(1),
        )

else:  # pragma: no cover - only without the optional dependency

    def _next_u64_nb(state):
        raise RuntimeError("numba is not installed; cannot call _next_u64_nb")

    def warmup() -> None:
        """No accelerator to warm up."""
        return None

    def swap_generation(
        a,
        state,
        max_dist,
        n,
        side,
        P,
        sx,
        sy,
        sr,
        sg,
        sb,
        tx,
        ty,
        tr,
        tg,
        tb,
        w,
        proposals,
    ):
        raise RuntimeError("numba is not installed; use engine='py'")
