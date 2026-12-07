"""Build alongside this module: clang++ -O3 -std=c++17 -shared -fPIC layercake_solver.cpp -o liblayercake.so"""

import ctypes
import time
from pathlib import Path

import numpy as np
from scipy.special import softmax

lib = ctypes.CDLL(str(Path(__file__).with_name("liblayercake.so")))
F = np.ctypeslib.ndpointer(dtype="float64", ndim=1, flags="C_CONTIGUOUS")
I = np.ctypeslib.ndpointer(dtype="int32", ndim=1, flags="C_CONTIGUOUS")
lib.project.argtypes = [ctypes.c_int, F, I, I, F, F]
lib.project_witness.argtypes = [*lib.project.argtypes, F]
lib.temperature.argtypes = [ctypes.c_int, F, F, ctypes.c_double, ctypes.c_double, ctypes.c_double, F]


def solve_tie_floor(p, w, admissible):
    start = time.perf_counter_ns()
    p = np.ascontiguousarray(p, dtype=float)
    weights = np.asarray(w)
    a = np.ascontiguousarray(admissible, dtype="int32")
    if (
        p.ndim != 1
        or not len(p)
        or weights.shape != p.shape
        or a.shape != p.shape
        or not np.all(np.isfinite(p))
        or np.min(p) < 0
        or not a[-1]
        or not np.isin(admissible, [0, 1]).all()
        or not np.all(weights == np.floor(weights))
        or not np.all((weights >= 1) & (weights <= 2**31 - 1))
    ):
        raise ValueError("invalid densities, integer weights or admissible endpoints")
    w = np.ascontiguousarray(weights, dtype="int32")
    if abs(np.sum(p * w) - 1) > 1e-11:
        raise ValueError("weighted densities must have unit mass")
    r = np.empty_like(p)
    stats = np.zeros(3)
    kernel_start = time.perf_counter_ns()
    alpha = np.zeros(1)
    code = lib.project_witness(len(p), p, w, a, r, stats, alpha)
    kernel_us = (time.perf_counter_ns() - kernel_start) / 1000
    diff = np.diff(r)
    mass = abs(np.sum(w * r) - 1)
    mono = diff.max(initial=0.0)
    tie = np.abs(diff[a[:-1] == 0]).max(initial=0.0)
    P = 0.5 * np.sum(w * abs(p - r))
    D = stats[1]
    if code or not (-1e-11 < P - D < 1e-9 and mass < 1e-11 and max(mono, tie) <= 1e-12 and r.min() >= 0):
        raise ArithmeticError(f"projection certificate failed: {code=} {P-D=} {mass=} {mono=} {tie=}")
    return dict(
        r=r,
        dual_alpha=float(alpha[0]),
        P=float(P),
        D=float(D),
        computed_gap=float(P - D),
        mass_err=float(mass),
        mono_err=float(mono),
        tie_err=float(tie),
        sweeps=int(stats[2]),
        kernel_us=kernel_us,
        us=(time.perf_counter_ns() - start) / 1000,
    )


def _inputs(p, z):
    p = np.asarray(p, dtype=float)
    z = np.asarray(z, dtype=float)
    if (
        p.ndim != 1
        or not len(p)
        or p.shape != z.shape
        or not np.isfinite(z).all()
        or not np.isfinite(p).all()
        or p.min() < 0
        or abs(p.sum() - 1) > 1e-11
    ):
        raise ValueError("expected finite score vector and aligned probability vector")
    return p, z


def solve_via_ascending_reorder(p, z):
    start = time.perf_counter_ns()
    p, z = _inputs(p, z)
    order = np.lexsort((p, -z))
    zz = z[order]
    ones = np.ones(len(z), dtype=np.int32)
    fit = solve_tie_floor(p[order], ones, ones)
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(zz))]
    counts = np.diff(np.r_[starts, len(z)])
    r = np.empty_like(p)
    r[order] = np.repeat(np.add.reduceat(fit["r"], starts) / counts, counts)
    diff = np.diff(r[order])
    fit.update(
        r=r,
        P=0.5 * np.abs(p - r).sum(),
        mass_err=abs(r.sum() - 1),
        mono_err=diff.max(initial=0.0),
        tie_err=np.abs(diff[zz[:-1] == zz[1:]]).max(initial=0.0),
        us=(time.perf_counter_ns() - start) / 1000,
    )
    fit["computed_gap"] = fit["P"] - fit["D"]
    return fit


def cert_global_temp(p, z, tol=1e-7, beta_init=None, *, certified_mode=False):
    """By default return the fast binary64 estimate. Certified mode encloses
    the optimum for p normalized by its exact binary sum, using proved bounds.
    For a softmax of logits, validated_cert.target_box also encloses its exp/normalization.
    """
    start = time.perf_counter_ns()
    p, z = _inputs(p, z)
    if beta_init is not None and (not np.isfinite(beta_init) or beta_init < 0):
        raise ValueError("beta_init must be finite and nonnegative")
    if not np.isfinite(tol) or tol <= 1e-12 or tol >= 1:
        raise ValueError("tol must be between 1e-12 and 1")
    if certified_mode:
        from validated_cert import certified_input_temperature

        return certified_input_temperature(p, z, tol, beta_init)
    order = np.lexsort((p, -z))
    s = np.empty(5)
    beta, incumbent = -1.0, 0.0
    if beta_init is not None:
        beta = float(beta_init)
        q = softmax(z / (1.0 / beta)) if beta else np.full_like(z, 1.0 / len(z))
        incumbent = float(0.5 * np.abs(p - q).sum())
    if lib.temperature(len(z), p[order], z[order], tol, beta, incumbent, s):
        raise ArithmeticError("global temperature solve failed")
    u, l, b, B, e = s
    if not -1e-12 <= u - l < tol:
        raise ArithmeticError("invalid temperature bracket")
    return dict(
        **({"incumbent_tv": incumbent} if beta_init is not None else {}),
        ub=float(u),
        lb=float(l),
        gap=float(u - l),
        beta_hat=float(b),
        B=float(B),
        evals=int(e),
        us=(time.perf_counter_ns() - start) / 1000,
    )


def solve_topk_certs(p_head, w_head, adm_head, tau_K, V):
    start = time.perf_counter_ns()
    w = np.asarray(w_head)
    n = V - int(w.sum())
    if n < 1 or not len(w) or not adm_head[-1] or not 0 <= tau_K <= 1:
        raise ValueError("K must end on an admissible boundary below V")

    def tail(density, weights, tail_ends):
        return solve_tie_floor(
            np.r_[p_head, density], np.r_[w, weights], np.r_[adm_head, tail_ends]
        )["P"]

    low = tail([tau_K / n], [n], [True])
    high = tail([0, tau_K], [n - 1, 1], [False, True]) if n > 1 else low
    return dict(
        L_K=low,
        U_K_star=high,
        U_K_tri=low + tau_K * (1 - 1 / n),
        us=(time.perf_counter_ns() - start) / 1000,
    )
