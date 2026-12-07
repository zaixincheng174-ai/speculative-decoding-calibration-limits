"""Literal rational primal/dual equality for the weighted monotone simplex."""

import json
import random
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
from scipy.special import softmax

from layercake import solve_tie_floor


def solve_exact_rational(values, weights, allowed, edge=0):
    p = list(map(Q, values))
    w = list(map(int, weights))
    n = len(p)
    W = sum(w)
    if (
        not n
        or len(w) != n
        or len(allowed) != n
        or not allowed[-1]
        or min(w) < 1
        or min(p) < 0
        or sum(a * b for a, b in zip(p, w)) != 1
    ):
        raise ValueError("invalid weighted simplex")
    order = sorted(range(n), key=p.__getitem__, reverse=True)
    size = 1 << (n - 1).bit_length()
    sweeps = 0

    def sweep(a, right):
        nonlocal sweeps
        sweeps += 1
        num, den = a.numerator, a.denominator
        total = [0] * (2 * size)
        best = [None] * (2 * size)
        end = [0] * (2 * size)

        def merge(i):
            l, r = 2 * i, 2 * i + 1
            total[i] = total[l] + total[r]
            rb = None if best[r] is None else total[l] + best[r]
            take = rb is not None and (best[l] is None or rb > best[l] or (right and rb == best[l]))
            best[i], end[i] = (rb, end[r]) if take else (best[l], end[l])

        for i in range(n):
            total[size + i] = -num * w[i]
            end[size + i] = i + 1
            if allowed[i]:
                best[size + i] = total[size + i]
        for i in range(size - 1, 0, -1):
            merge(i)
        ends = [Q(0)] * (n + 1)
        dual = 1 - a
        for j, i in enumerate(order):
            v = size + i
            total[v] += den * w[i]
            if allowed[i]:
                best[v] = total[v]
            v //= 2
            while v:
                merge(v)
                v //= 2
            height = p[i] - (p[order[j + 1]] if j < n - 1 else 0)
            if height and (best[1] > 0 or (right and best[1] == 0)):
                ends[end[1]] += height
                dual -= height * best[1] / den
        r = [Q(0)] * n
        h = Q(0)
        for i in range(n - 1, -1, -1):
            h += ends[i + 1]
            r[i] = h
        return r, sum(v * b for v, b in zip(r, w)), dual

    lo, hi = Q(0), Q(1)
    # Endpoint optima occur for already feasible densities. Exercise both explicitly.
    a = Q(edge)
    _, ml, _ = sweep(a, False)
    _, mh, _ = sweep(a, True)
    if not ml <= 1 <= mh:
        while hi - lo >= Q(1, 2 * W**2):
            mid = (lo + hi) / 2
            if sweep(mid, False)[1] > 1:
                lo = mid
            else:
                hi = mid
        a = ((lo + hi) / 2).limit_denominator(W)
    r0, m0, D = sweep(a, False)
    r1, m1, D1 = sweep(a, True)
    assert D == D1 and m0 <= 1 <= m1
    u = (1 - m0) / (m1 - m0) if m1 != m0 else Q(0)
    r = [(1 - u) * x + u * y for x, y in zip(r0, r1)]
    P = sum(b * abs(x - y) for x, y, b in zip(p, r, w)) / 2
    assert sum(x * y for x, y in zip(r, w)) == 1 and all(x >= y for x, y in zip(r, r[1:]))
    assert all(allowed[i] or r[i] == r[i + 1] for i in range(n - 1)) and r[-1] >= 0 and P == D
    return dict(r=r, P=P, D=D, a=a, sweeps=sweeps)


def main():
    here = Path(__file__).resolve().parent
    files = sorted((here.parent / "pilots/c02/logits").glob("*.npz"))
    rng = random.Random(17031)
    rows = []
    for i in range(50):
        n = [1, 2, 3, 9, 32, 64, 127, 256, 512, 1024][i % 10]
        w = [rng.randrange(1, 9) for _ in range(n)]
        allowed = [rng.random() < 0.22 for _ in range(n)]
        allowed[-1] = True
        mode = i // 10
        if mode == 0:
            p = [Q(1)] * n
            name = "uniform endpoint"
        elif mode == 1:
            p = [Q(100000 // (j + 1)) for j in range(n)]
            rng.shuffle(p)
            name = "permuted Zipf"
        elif mode == 2:
            p = [Q(rng.choices([0, 1, 2, 99], weights=[8, 3, 2, 1])[0]) for _ in range(n)]
            p[-1] += 1
            name = "sparse plateaus"
        elif mode == 3:
            p = [Q(rng.randrange(1, 100)) for _ in range(n)]
            allowed = [False] * (n - 1) + [True]
            name = "single tied block"
        else:
            f = files[(i * 17) % len(files)]
            with np.load(f) as z:
                top = np.argsort(-z["draft"], kind="stable")[:n]
                p = list(map(Q, softmax(z["base"][top].astype(float)).tolist()))
                allowed = np.r_[np.diff(z["draft"][top]) != 0, True]
            w = [1] * n
            name = f.name
        mass = sum(x * b for x, b in zip(p, w))
        p = [x / mass for x in p]
        sol = solve_exact_rational(p, w, allowed, edge=i % 2)
        dbl = solve_tie_floor(np.array(p, float), w, allowed)
        diff = abs(dbl["P"] - float(sol["P"]))
        assert diff < 1e-11
        rows.append(
            dict(
                index=i,
                n=n,
                case=name,
                a=str(sol["a"]),
                exact_gap=str(sol["P"] - sol["D"]),
                P=float(sol["P"]),
                cpp_difference=diff,
                primal_vector_linf=float(max(abs(x - float(y)) for x, y in zip(dbl["r"], sol["r"]))),
                sweeps=sol["sweeps"],
            )
        )
    vector_diff = max(r["primal_vector_linf"] for r in rows)
    assert vector_diff < 1e-11
    result = dict(
        passes=len(rows),
        max_diff=max(r["cpp_difference"] for r in rows),
        max_primal_linf=vector_diff,
        cases=rows,
    )
    (here / "rational_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"50/50 literal P == D; maximum C++ objective difference {result['max_diff']!r}")


if __name__ == "__main__":
    main()
