import argparse
import json
import time
from pathlib import Path
import numpy as np
from scipy.special import softmax
import torch
from layercake import solve_tie_floor, solve_via_ascending_reorder
from m0_benchmark import order_data, lp_reference


def run(out):
    samples = torch.load(out / "native_fp32_head_samples.pt", weights_only=True, map_location="cpu")
    assert len(samples) == 5
    rows = []
    for s in samples:
        assert s["draft"].dtype == torch.float32 and s["draft"].shape == (151936,)
        p = softmax(s["target"].double().numpy())
        z = s["draft"].numpy()
        start = time.perf_counter_ns()
        pp, adm = order_data(p, z)
        fit = solve_tie_floor(pp, np.ones(len(z), int), adm)
        elapsed = (time.perf_counter_ns() - start) / 1e9
        reorder = solve_via_ascending_reorder(p, z)
        lp = lp_reference(p, z, 60)
        row = dict(
            index=s["index"],
            source=s["id"],
            position=s["position"],
            V=len(z),
            distinct_scores=int(adm.sum()),
            direct_e2e_seconds=elapsed,
            direct_solve_seconds=fit["kernel_us"] / 1e6,
            lp=lp,
            reorder_diff=abs(fit["P"] - reorder["P"]),
            **{k: fit[k] for k in ("P", "D", "computed_gap", "mass_err", "mono_err", "tie_err")},
        )
        if lp["status"] == 0:
            row.update(
                lp_abs_diff=abs(lp["P"] - fit["P"]),
                paired_e2e_speedup=lp["seconds"] / elapsed,
                paired_solver_speedup=lp["solve_seconds"] / row["direct_solve_seconds"],
            )
        rows.append(row)
        print(s["index"], lp["status"], lp["seconds"], flush=True)
        (out / "native_fp32_lp_rows.json").write_text(json.dumps(rows, indent=2) + "\n")
    good = [r for r in rows if r["lp"]["status"] == 0]
    maxes = {
        k: max(abs(r[k]) for r in rows)
        for k in ("reorder_diff", "computed_gap", "mass_err", "mono_err", "tie_err")
    }
    summary = dict(
        rows=rows,
        completed=len(good),
        timeouts=sum(r["lp"]["status"] == 1 for r in rows),
        max_residuals=maxes,
        max_lp_abs_diff=max((r["lp_abs_diff"] for r in good), default=None),
        median_paired_e2e_speedup=float(np.median([r["paired_e2e_speedup"] for r in good]))
        if good
        else None,
        median_paired_solver_speedup=float(np.median([r["paired_solver_speedup"] for r in good]))
        if good
        else None,
    )
    (out / "native_fp32_lp.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    run(ap.parse_args().out)
