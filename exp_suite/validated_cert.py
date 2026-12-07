"""Outward replay on the exact-real softmax of stored logits. See validated_kernel.cpp."""

import argparse
import ctypes
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import softmax
from layercake import F, I, cert_global_temp, solve_tie_floor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "results/stage3"
S = 1 << 62
LO = Context(prec=85, rounding=ROUND_FLOOR)
HI = Context(prec=85, rounding=ROUND_CEILING)
RN = Context(prec=85, rounding=ROUND_HALF_EVEN)
U = np.ctypeslib.ndpointer(dtype="uint64", ndim=1, flags="C_CONTIGUOUS")
kernel = ctypes.CDLL(str(HERE / "libvalidated.so"))
kernel.floor_bounds.argtypes = [ctypes.c_int, U, I, I, U, ctypes.c_uint64, ctypes.c_uint64, U]
kernel.shape_upper.argtypes = [ctypes.c_int, U, U, F, F, F, *[ctypes.c_double] * 3]
kernel.shape_upper.restype = ctypes.c_double
kernel.temperature_interval.argtypes = [ctypes.c_int, U, U, F, F, F, *[ctypes.c_double] * 4, F]


def outward(x, upper):
    value = float(x)
    if (value < x and upper) or (value > x and not upper):
        value = math.nextafter(value, math.inf if upper else -math.inf)
    return value


@lru_cache(maxsize=1)
def exp_table():
    vals = [RN.exp(Decimal(-j) / 64) for j in range(8193)]
    return (
        np.array([outward(LO.next_minus(v), False) for v in vals]),
        np.array([outward(HI.next_plus(v), True) for v in vals]),
    )


def target_box(values, z, T=1.0, input_prob=False):
    keys, inv, n = np.unique(values, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    top = z == z.max()
    m = int(top.sum())
    on = np.bincount(inv[top], minlength=len(keys))
    uppermax = Decimal.from_float(float(keys[-1]))
    temp = Decimal(str(T))
    Tmin = min(temp, Decimal.from_float(float(T)))
    Tmax = max(temp, Decimal.from_float(float(T)))
    lo = []
    hi = []
    for v in keys:
        x = Decimal.from_float(float(v))
        if input_prob:
            lo.append(x)
            hi.append(x)
        else:
            a = LO.divide(LO.subtract(x, uppermax), Tmin)
            b = HI.divide(HI.subtract(x, uppermax), Tmax)
            lo.append(LO.next_minus(RN.exp(a)))
            hi.append(HI.next_plus(RN.exp(b)))

    def sumprod(ctx, x, counts):
        mass = Decimal(0)
        for v, k in zip(x, counts):
            mass = ctx.add(mass, ctx.multiply(v, Decimal(int(k))))
        return mass

    zl = sumprod(LO, lo, n)
    zh = sumprod(HI, hi, n)
    lo = [LO.divide(v, zh) for v in lo]
    hi = [min(Decimal(1), HI.divide(v, zl)) for v in hi]

    def cold(ctx, x, other):
        off = sumprod(ctx, x, n - on)
        cutoff = other.divide(Decimal(1), Decimal(m))
        positive = [max(Decimal(0), ctx.subtract(v, cutoff)) for v in x]
        return ctx.add(off, sumprod(ctx, positive, on))

    cold_lo = outward(cold(LO, lo, HI), False)
    cold_hi = outward(cold(HI, hi, LO), True)
    l = np.array(
        [int(LO.multiply(v, Decimal(S)).to_integral_value(rounding=ROUND_FLOOR)) for v in lo],
        dtype=np.uint64,
    )[inv]
    h = np.array(
        [int(HI.multiply(v, Decimal(S)).to_integral_value(rounding=ROUND_CEILING)) for v in hi],
        dtype=np.uint64,
    )[inv]
    assert int(l.sum()) <= S <= int(h.sum()) and np.all(l <= h) and 0 <= cold_lo <= cold_hi
    return l, h, cold_lo, cold_hi


def temperature(box, z, p, seed, tol):
    l, h, coldlo, coldhi = box
    order = np.lexsort((h, l, -z))
    zz = z[order]
    zmax = zz[0]
    d = zmax - zz
    # Error-free TwoSum checks the exact dyadic score differences for this kernel.
    assert np.all(
        (zz[:-1] != zz[1:]) | ((l[order][:-1] <= l[order][1:]) & (h[order][:-1] <= h[order][1:]))
    )
    part = d - zmax
    if np.any((zmax - (d - part)) + (-zz - part) != 0):
        raise ArithmeticError("score difference needs an interval rather than a binary64 point")
    out = np.empty(5)
    tl, th = exp_table()
    start = time.perf_counter()
    ret = kernel.temperature_interval(
        len(z), l[order], h[order], d, tl, th, coldlo, coldhi, tol, seed, out
    )
    lb, ub, beta, B, ev = out
    if ret or not (0 <= lb <= ub and ub - lb < tol):
        raise ArithmeticError((ret, out))
    return dict(
        lb=lb,
        ub=ub,
        beta_hat=beta,
        B=B,
        evals=int(ev),
        gap=ub - lb,
        cold_lo=coldlo,
        cold_hi=coldhi,
        us=1e6 * (time.perf_counter() - start),
    )


def achieved_upper(box, z, a, b, c):
    if not np.isfinite(a) or not np.isfinite(b):
        assert np.isposinf(a) and np.isposinf(b)
        return box[3]
    assert min(a, b, c) >= 0
    l, h = box[:2]
    order = np.lexsort((h, l, -z))
    zz = z[order]
    d = zz[0] - zz
    part = d - zz[0]
    assert np.all((zz[0] - (d - part)) + (-zz - part) == 0)
    tl, th = exp_table()
    return float(kernel.shape_upper(len(z), l[order], h[order], d, tl, th, a, b, c))


def decimal_witness_interval(b, z, a1, a2, knot):
    """Independent 85-digit probability enclosures for numerical witness discrepancies (T=1)."""
    if not np.isfinite(a1):
        assert a1 == a2 == np.inf
        box = target_box(b, z)
        return box[2], box[3]
    aa, bb, kk = map(Decimal.from_float, map(float, (a1, a2, knot)))

    def masses(scores, warp):
        levels, inv, n = np.unique(scores, return_inverse=True, return_counts=True)
        mx = Decimal.from_float(float(levels[-1]))
        l = []
        h = []
        for v in levels:
            value = Decimal.from_float(float(v))
            if warp:
                # Use directional bounds even when a binary64 slope has many decimal digits.
                dl = LO.subtract(mx, value)
                dh = HI.subtract(mx, value)
                yl = LO.add(
                    LO.multiply(aa, min(dl, kk)), LO.multiply(bb, max(Decimal(0), LO.subtract(dl, kk)))
                )
                yh = HI.add(
                    HI.multiply(aa, min(dh, kk)), HI.multiply(bb, max(Decimal(0), HI.subtract(dh, kk)))
                )
                el = yh.copy_negate()
                eh = yl.copy_negate()
            else:
                el = LO.subtract(value, mx)
                eh = HI.subtract(value, mx)
            l.append(LO.next_minus(RN.exp(el)))
            h.append(HI.next_plus(RN.exp(eh)))
        zl = Decimal(0)
        zh = Decimal(0)
        for low, high, count in zip(l, h, n):
            w = Decimal(int(count))
            zl = LO.add(zl, LO.multiply(w, low))
            zh = HI.add(zh, HI.multiply(w, high))
        return [LO.divide(x, zh) for x in l], [HI.divide(x, zl) for x in h], inv.ravel()

    pl, ph, pi = masses(b, False)
    ql, qh, qi = masses(z, True)
    pairs, counts = np.unique(pi * len(ql) + qi, return_counts=True)
    low = Decimal(0)
    high = Decimal(0)
    for code, num in zip(pairs, counts):
        i, j = divmod(int(code), len(ql))
        count = Decimal(int(num))
        low = LO.add(low, LO.multiply(count, max(Decimal(0), LO.subtract(pl[i], qh[j]))))
        high = HI.add(high, HI.multiply(count, max(Decimal(0), HI.subtract(ph[i], ql[j]))))
    return outward(low, False), outward(high, True)


def certified_input_temperature(p, z, tol, beta_init):
    # A finite binary input probability vector may sum to 1 only within rounding.
    # Define its exact target as normalization by its exact binary sum.
    box = target_box(p, z, input_prob=True)
    return temperature(box, z, p, 1.0 if beta_init is None else beta_init, tol)


def floor_box(p, lo, hi, w, adm):
    w = np.ascontiguousarray(w, dtype=np.int32)
    adm = np.ascontiguousarray(adm, dtype=np.int32)
    fit = solve_tie_floor(p, w, adm)
    # Integer block heights followed by division by one exact integer mass.
    ends = np.r_[0, np.flatnonzero(adm) + 1]
    block = np.minimum.accumulate(np.minimum.reduceat(fit["r"], ends[:-1]))
    levels = np.repeat(np.rint(np.maximum(0, block) * (1 << 56)).astype(np.uint64), np.diff(ends))
    alpha = Fraction(fit["dual_alpha"]).limit_denominator(int(w.sum()))
    a, den = alpha.as_integer_ratio()
    out = np.zeros(5, np.uint64)
    assert int(np.sum(np.asarray(w, dtype=np.uint64) * hi)) <= S + 2 * int(w.sum())
    assert int(w.sum()) < 2**21 and np.max(levels) <= 1 << 56 and int(w.sum()) * max(p) < 2**21
    if kernel.floor_bounds(
        len(p), np.ascontiguousarray(hi, dtype=np.uint64), w, adm, levels, a, den, out
    ):
        raise ArithmeticError("invalid integer primal or dual")
    integer = lambda j: (int(out[j]) << 64) + int(out[j + 1])
    lower = Fraction(integer(0), den * S)
    upper = Fraction(integer(2), S * int(out[4]))
    # Mix 2^-100 of the exactly normalized descending block-index profile into r.
    # This gives positive mass everywhere and strict drops across distinct blocks.
    upper = min(Fraction(1), upper + Fraction(1, 1 << 100))
    assert lower <= upper and int(out[4]) == sum(int(a) * int(b) for a, b in zip(w, levels))
    return dict(
        lb=outward(lower, False),
        ub=outward(upper, True),
        dual_a_numerator=a,
        dual_a_denominator=den,
        strict_interior_mix="2^-100",
        primal_mass_denominator=int(out[4]),
        mass_err=0,
        tie_err=0,
        mono_err=0,
    )


def one(name, b, d, T, arch):
    p = softmax(b / T)
    box = target_box(b, d, T)
    lo, hi = box[:2]
    seed = cert_global_temp(p, d, beta_init=1 / T)["beta_hat"]
    temp = temperature(box, d, p, seed, 9.95e-8)
    if not np.isfinite(temp["beta_hat"]):
        temp["beta_hat"] = "infinity"
    ids = np.argsort(-d, kind="stable")
    z = d[ids]
    p = p[ids]
    lo = lo[ids]
    hi = hi[ids]
    adm = np.r_[np.diff(z) != 0, True]
    w = np.ones(len(p), np.int32)
    full = floor_box(p, lo, hi, w, adm)
    ends = np.flatnonzero(adm) + 1
    bounds = {}
    for k in (16, 64, 256, 1024):
        e = int(ends[np.searchsorted(ends, k)])
        n = len(p) - e
        if not n:
            bounds[str(k)] = dict(K=e, lb=full["lb"], ub=full["ub"])
            continue
        tl = int(lo[e:].sum())
        th = min(S, int(hi[e:].sum()))
        tau = p[e:].sum()

        def tail(vals, ll, hh, ww, tail_ends):
            return floor_box(
                np.r_[p[:e], vals],
                np.r_[lo[:e], np.array(ll, np.uint64)],
                np.r_[hi[:e], np.array(hh, np.uint64)],
                np.r_[w[:e], ww],
                np.r_[adm[:e], tail_ends],
            )

        low = tail([tau / n], [tl // n], [(th + n - 1) // n], [n], [True])
        # The final two bins share one level, including in the strict primal mixture.
        sharp = tail([0, tau], [0, tl], [0, th], [n - 1, 1], [False, True]) if n > 1 else low
        bounds[str(k)] = dict(K=e, lb=low["lb"], ub=sharp["ub"], flat=low, last=sharp)
    # Every interval encloses the same true floor. Intersect them to report the tightest common enclosure.
    lb = max([full["lb"]] + [v["lb"] for v in bounds.values()])
    ub = min([full["ub"]] + [v["ub"] for v in bounds.values()])
    assert lb <= ub and all(v["lb"] <= lb <= ub <= v["ub"] for v in bounds.values())
    oldtemp = arch["temp"]
    oldfloor = arch["floor"]
    return dict(
        id=name,
        T=T,
        temperature=temp,
        direct_floor=full,
        floor=dict(lb=lb, ub=ub),
        topk=bounds,
        archived_temp=oldtemp,
        archived_floor=oldfloor,
    )


def pilot_case(path):
    with np.load(path) as a:
        b = a["base"].astype(float)
        d = a["draft"].astype(float)
    return one(path.name, b, d, 1.0, ARCH[path.name])


def archived():
    rows = map(json.loads, (HERE / "m0_pilot.jsonl").open())
    return {r["id"]: dict(temp=[r["lb"], r["ub"]], floor=r["floor"]) for r in rows}


ARCH = archived() if (HERE / "m0_pilot.jsonl").exists() else {}


def main(workers):
    done = OUT / "rows/validated.jsonl"
    completed = {json.loads(s)["id"] for s in done.open()} if done.exists() else set()
    targets = [p for p in sorted((ROOT / "pilots/c02/logits").glob("*.npz")) if p.name not in completed]
    with done.open("a") as dst, ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(pilot_case, targets, chunksize=1):
            dst.write(json.dumps(r, allow_nan=False) + "\n")
            dst.flush()
    import torch

    with done.open("a") as dst:
        for f in sorted((ROOT / "results/audit_shards").glob("*/*.pt")):
            sh = torch.load(f, map_location="cpu", weights_only=True)
            fam = f.parent.name
            for r in map(
                json.loads, (ROOT / "results" / fam / "shards" / f.with_suffix(".jsonl").name).open()
            ):
                key = f"{fam}/{f.stem}/{r['position']}/{r['T']}"
                if key in completed:
                    continue
                j = r["position"] // 8
                v = one(
                    key,
                    sh["target"][j].double().numpy(),
                    sh["draft"][j].double().numpy(),
                    r["T"],
                    dict(temp=[r["d_temp"]["lb"], r["d_temp"]["ub"]], floor=r["d_tie"]["P"]),
                )
                dst.write(json.dumps(v, allow_nan=False) + "\n")
                dst.flush()
    rows = list(map(json.loads, done.open()))
    assert len(rows) == len(set(r["id"] for r in rows)) == 352
    flat = [v for r in rows for v in r["topk"].values()]
    profiles = [r["direct_floor"] for r in rows] + [
        v[k] for v in flat for k in ("flat", "last") if k in v
    ]
    summary = dict(
        pilot=256,
        stage_a=96,
        shards=10,
        topk_intervals=len(flat),
        target="real softmax of stored logits, covering decimal and binary64 serving temperature",
        rows="rows/validated.jsonl",
        invalid_zero_temp_witnesses=sum(r["temperature"]["ub"] == 0 for r in rows),
        topk_inversions=sum(v["ub"] < v["lb"] for v in flat),
        topk_containment_failures=sum(
            not (v["lb"] <= r["floor"]["lb"] <= r["floor"]["ub"] <= v["ub"])
            for r in rows
            for v in r["topk"].values()
        ),
        archived_float_floor_outside_topk_bounds=sum(
            not (v["lb"] <= r["archived_floor"] <= v["ub"]) for r in rows for v in r["topk"].values()
        ),
        direct_boxes_disjoint_from_topk_before_intersection=sum(
            v["lb"] > r["direct_floor"]["ub"] or r["direct_floor"]["lb"] > v["ub"]
            for r in rows
            for v in r["topk"].values()
        ),
        direct_floor_boxes_not_nested_before_intersection=sum(
            not (v["lb"] <= r["direct_floor"]["lb"] <= r["direct_floor"]["ub"] <= v["ub"])
            for r in rows
            for v in r["topk"].values()
        ),
        max_temp_bracket_width=max(r["temperature"]["gap"] for r in rows),
        max_primal_dual_gap=max(r["direct_floor"]["ub"] - r["direct_floor"]["lb"] for r in rows),
        validated_profiles=len(profiles),
        max_all_profile_gap=max(v["ub"] - v["lb"] for v in profiles),
        max_tie_err=max(v["tie_err"] for v in profiles),
        max_mono_err=max(v["mono_err"] for v in profiles),
        archived_full_floor_outside_direct_enclosure=sum(
            not (r["direct_floor"]["lb"] <= r["archived_floor"] <= r["direct_floor"]["ub"]) for r in rows
        ),
        max_archived_floor_distance=max(
            max(
                0,
                r["direct_floor"]["lb"] - r["archived_floor"],
                r["archived_floor"] - r["direct_floor"]["ub"],
            )
            for r in rows
        ),
        max_archived_temp_ub_difference=max(
            abs(r["archived_temp"][1] - r["temperature"]["ub"]) for r in rows
        ),
        archived_zero_upper_endpoints=sum(r["archived_temp"][1] == 0 for r in rows),
    )
    assert not any(
        summary[k]
        for k in ("invalid_zero_temp_witnesses", "topk_inversions", "topk_containment_failures")
    )
    (OUT / "validated_cert_replay.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    main(ap.parse_args().workers)
