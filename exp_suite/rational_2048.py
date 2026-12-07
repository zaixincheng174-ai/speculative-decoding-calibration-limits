"""Reproduce the separate 2,048-entry weighted case cited in Appendix E."""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from layercake import solve_tie_floor
from rational_exact_verify import solve_exact_rational


def main():
    n = 2048
    weights = [1 + i % 3 for i in range(n)]
    numerators = [(37 * i + 23) % 97 for i in range(n)]
    denominator = sum(w * x for w, x in zip(weights, numerators))
    p = [Fraction(x, denominator) for x in numerators]
    allowed = [i % 7 == 0 or i == n - 1 for i in range(n)]

    sol = solve_exact_rational(p, weights, allowed)
    gap = sol["P"] - sol["D"]
    mass = sum(w * r for w, r in zip(weights, sol["r"]))
    assert gap == 0 and mass == 1
    native = solve_tie_floor(np.array(p, dtype=float), weights, allowed)
    result = {
        "n": n,
        "input": {
            "indexing": "i = 0, ..., 2047",
            "weight": "1 + i % 3",
            "target_density": "((37*i + 23) % 97) / denominator",
            "denominator": denominator,
            "admissible_endpoint_after_i": "i % 7 == 0 or i == 2047",
        },
        "solver": "rational_exact_verify.solve_exact_rational",
        "reproduce_from_exp_suite": "python rational_2048.py",
        "arithmetic": "fractions.Fraction",
        "P": str(sol["P"]),
        "D": str(sol["D"]),
        "exact_gap": str(gap),
        "P_equals_D": sol["P"] == sol["D"],
        "weighted_primal_mass": str(mass),
        "dual_multiplier": str(sol["a"]),
        "sweeps": sol["sweeps"],
        "cpp_abs_diff_from_float_P": abs(native["P"] - float(sol["P"])),
    }
    path = Path(__file__).resolve().parents[1] / "results/stage3/rational_2048.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
