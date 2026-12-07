"""Independent small exact optima, cold tails, and high-precision attained witnesses."""

from decimal import Decimal, localcontext
from fractions import Fraction
import json, math
import numpy as np
from layercake import cert_global_temp
from rational_exact_verify import solve_exact_rational
from validated_cert import target_box, floor_box, achieved_upper, S, OUT


def main():
    rng = np.random.default_rng(76401)
    floor_count = temp_count = shape_count = 0
    for n in (2, 3, 7, 13, 31):
        for _ in range(8):
            nums = rng.integers(0, 100, n)
            nums[-1] += 1
            w = rng.integers(1, 5, n)
            den = sum(int(a) * int(b) for a, b in zip(nums, w))
            p = [Fraction(int(a), den) for a in nums]
            z = np.sort(rng.integers(-3, 4, n))[::-1].copy()
            adm = np.r_[np.diff(z) != 0, True]
            lo = np.array([math.floor(a * S) for a in p], np.uint64)
            hi = np.array([math.ceil(a * S) for a in p], np.uint64)
            exact = solve_exact_rational(p, w, adm)["P"]
            b = floor_box(np.array(p, float), lo, hi, w, adm)
            assert Fraction(b["lb"]) <= exact <= Fraction(b["ub"])
            floor_count += 1
    for a in (0.01, 0.25, 0.5, 0.81, 1 - 1e-12):
        p = np.array([a, 1 - a])
        for z in (np.array([1.0, 0.0]), np.zeros(2)):
            exactp = Fraction(p[0]) / sum(map(Fraction, p))
            exact = abs(exactp - Fraction(1, 2)) if z[0] == 0 else max(0, Fraction(1, 2) - exactp)
            r = cert_global_temp(p, z, certified_mode=True)
            assert Fraction(r["lb"]) <= exact <= Fraction(r["ub"]) and r["gap"] < 1e-7
            temp_count += 1
    cold = []
    for eps in (1e-16, 1e-18, 1e-25):
        p = np.array([1.0, eps, eps / 100])
        z = np.array([2.0, 0.0, -1.0])
        fast = cert_global_temp(p, z)
        r = cert_global_temp(p, z, certified_mode=True)
        assert math.isinf(fast["beta_hat"]) and fast["ub"] == math.fsum(p[1:]) and r["ub"] > 0
        cold.append(
            dict(
                epsilon=eps,
                fast_cold=fast["ub"],
                true_cold_interval=[r["cold_lo"], r["cold_hi"]],
                global_interval=[r["lb"], r["ub"]],
            )
        )
    with localcontext() as ctx:
        ctx.prec = 110
        for _ in range(50):
            z = rng.integers(-30, 30, 23).astype(float) / 8
            b = rng.integers(-200, 200, 23).astype(float) / 8
            coeff = rng.random(2) * 8
            k = float(rng.choice([1, 2, 4, 8]))
            box = target_box(b, z, 0.6)
            upper = achieved_upper(box, z, *coeff, k)
            target = [(Decimal(x) / Decimal(".6")).exp() for x in b]
            td = sum(target)
            scores = []
            for v in z:
                d = Decimal(z.max()) - Decimal(v)
                scores.append(
                    (
                        -Decimal(coeff[0]) * min(Decimal(k), d)
                        - Decimal(coeff[1]) * max(Decimal(0), d - Decimal(k))
                    ).exp()
                )
            qd = sum(scores)
            witness = sum(abs(t / td - q / qd) for t, q in zip(target, scores)) / 2
            assert Decimal(upper) >= witness and float(witness) + 1e-10 >= upper
            shape_count += 1
    (OUT / "logs/certificate_selfcheck.json").write_text(
        json.dumps(
            dict(
                exact_weighted_floors=floor_count,
                analytic_temperature_optima=temp_count,
                high_precision_shape_witnesses=shape_count,
                cold_regressions=cold,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
