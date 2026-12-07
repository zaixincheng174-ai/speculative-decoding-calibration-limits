"""Local CPU R002. Each JSONL row is an independently resumable measured instance."""

import argparse
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import sparse, __version__ as scipy_version
from scipy.optimize import linprog
from scipy.special import softmax

from layercake import cert_global_temp, solve_tie_floor, solve_topk_certs, solve_via_ascending_reorder

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "pilots" / "c02"
FILES = sorted((PILOT / "logits").glob("*.npz"))
KS = (16, 64, 256, 1024)


def load_logits(f):
    with np.load(f) as a:
        return softmax(a["base"].astype(float)), a["draft"].astype(float)


def order_data(p, z):
    ids = np.argsort(-z, kind="stable")
    z = z[ids]
    return p[ids], np.r_[z[:-1] != z[1:], True]


def topk(p, allowed, k):
    # Move right to the end of the intersected score block, record actual rank.
    ends = np.flatnonzero(allowed) + 1
    aligned = int(ends[np.searchsorted(ends, k)])
    if aligned == len(p):
        return dict(K=aligned, L_K=None, U_K_star=None, U_K_tri=None, us=0.0)
    res = solve_topk_certs(
        p[:aligned], np.ones(aligned, int), allowed[:aligned], p[aligned:].sum(), len(p)
    )
    return dict(K=aligned, **res)


def dense_grid(p, z, B):
    # Independent reference: vectorize over beta, accumulate the L1 objective,
    # using searchsorted against each block rather than the solver's B&B.
    grid = np.geomspace(1e-4, B, 5000)
    order = np.lexsort((p, z))
    ordered = z[order]
    pp = p[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ordered)) + 1]
    counts = np.diff(np.r_[starts, len(p)])
    dist = ordered[-1] - ordered[starts]
    partition = np.zeros_like(grid)
    for d, w in zip(dist, counts):
        partition += w * np.exp(-d * grid)
    l1 = np.zeros_like(grid)
    for i, w, d in zip(starts, counts, dist):
        vals = pp[i : i + w]
        cum = np.r_[0, np.cumsum(vals)]
        q = np.exp(-d * grid) / partition
        idx = np.searchsorted(vals, q)
        l1 += q * (2 * idx - w) + cum[-1] - 2 * cum[idx]
    return l1 * 0.5


def audit(name):
    f = PILOT / "logits" / name
    p, z = load_logits(f)
    cert = cert_global_temp(p, z, beta_init=1.0)
    assert 0 <= cert["lb"] <= cert["ub"] <= cert["incumbent_tv"] and cert["gap"] < 1e-7
    grid = dense_grid(p, z, cert["B"])
    pp, adm = order_data(p, z)
    floor = solve_tie_floor(pp, np.ones(len(pp), int), adm)["P"]
    certs = {str(k): topk(pp, adm, k) for k in KS}
    for v in certs.values():
        assert (
            v["L_K"] <= floor + 1e-9
            and floor <= v["U_K_star"] + 1e-9
            and v["U_K_star"] <= v["U_K_tri"] + 1e-9
        )
    violations = int(np.sum(grid < cert["lb"] - 1e-12))
    assert violations == 0
    return dict(
        id=name,
        **{k: (v if np.isfinite(v) else "infinity") for k, v in cert.items()},
        grid_size=len(grid),
        grid_min=float(grid.min()),
        grid_minus_lb=float(grid.min() - cert["lb"]),
        grid_violations=int(np.sum(grid < cert["lb"])),
        floor=floor,
        topk=certs,
    )


def lp_reference(p, z, limit):
    # Independent sparse LP: one density and one overlap variable per tie block.
    # The hypograph of sum_i min(p_i,r_j) is the intersection of its affine pieces.
    t = time.perf_counter()
    perm = np.lexsort((p, -z))
    pp = p[perm]
    zz = z[perm]
    n = len(z)
    starts = np.r_[0, np.flatnonzero(np.diff(zz)) + 1]
    weights = np.diff(np.r_[starts, n])
    j = len(starts)
    block = np.repeat(np.arange(j), weights + 1)
    m = len(block)
    offsets = starts + np.arange(j)
    k = np.arange(m) - np.repeat(offsets, weights + 1)
    rhs = np.empty(m)
    for s, w, o in zip(starts, weights, offsets):
        rhs[o] = 0
        rhs[o + 1 : o + w + 1] = np.cumsum(pp[s : s + w]) * n
    rows = np.arange(m)
    adj = np.arange(j - 1)
    A = sparse.coo_matrix(
        (
            np.r_[k - weights[block], np.ones(m), -np.ones(j - 1), np.ones(j - 1)],
            (np.r_[rows, rows, m + adj, m + adj], np.r_[block, j + block, adj, adj + 1]),
        ),
        shape=(m + j - 1, 2 * j),
    ).tocsr()
    cost = np.r_[np.zeros(j), -np.ones(j)]
    ub = np.r_[rhs, np.zeros(j - 1)]
    eq = sparse.csr_matrix(np.r_[weights, np.zeros(j)][None, :])
    solve_start = time.perf_counter()
    sol = linprog(
        cost,
        A_ub=A,
        b_ub=ub,
        A_eq=eq,
        b_eq=[n],
        method="highs",
        options=dict(
            time_limit=limit,
            dual_feasibility_tolerance=1e-9,
            primal_feasibility_tolerance=1e-9,
            ipm_optimality_tolerance=1e-10,
        ),
    )
    end = time.perf_counter()
    return dict(
        solve_seconds=end - solve_start,
        status=int(sol.status),
        message=sol.message,
        seconds=end - t,
        limit_seconds=limit,
        P=1 + sol.fun / n if sol.success else None,
    )


def benchmark(key):
    n, rep = map(int, key.split(":")[:2])
    distinct = key.endswith(":fp32")
    rng = np.random.default_rng(800000 + n + rep)
    if rep % 2:
        f = FILES[(7 * rep + n) % len(FILES)]
        p, z = load_logits(f)
        idx = rng.choice(len(p), n, replace=False)
        p = p[idx]
        p /= p.sum()
        z = z[idx]
        source = f.name
    else:
        rank = np.arange(1, n + 1)
        p = rank ** (-rng.uniform(0.75, 1.6))
        p /= p.sum()
        z = np.round((-np.log(rank) + rng.normal(0, 0.6, n)) * 32) / 32
        source = "synthetic Zipf + noisy tied scores"
    if distinct:
        # Rank-matched control: preserve the tied instance's stable order.
        # Integer ranks through V are exactly representable in float32.
        ranks = np.empty(n, np.float32)
        ranks[np.argsort(-z, kind="stable")] = np.arange(n, 0, -1, dtype=np.float32)
        z = ranks
    timed = time.perf_counter_ns()
    pp, adm = order_data(p, z)
    w = np.ones(n, int)
    fit = solve_tie_floor(pp, w, adm)
    e2e_us = (time.perf_counter_ns() - timed) / 1000
    reorder = solve_via_ascending_reorder(p, z)
    ref = lp_reference(p, z, 60 if distinct or n < 131072 else 30)
    return dict(
        id=key,
        V=n,
        source=source,
        regime="fp32_distinct" if distinct else "tied",
        score_blocks=int(adm.sum()),
        end_to_end_us=e2e_us,
        lp=ref,
        reorder_diff=abs(fit["P"] - reorder["P"]),
        lp_diff=None if ref["P"] is None else abs(fit["P"] - ref["P"]),
        **{k: v for k, v in fit.items() if k != "r"},
    )


def run(name, ids, fn, workers):
    output = HERE / (name + ".jsonl")
    done = {json.loads(s)["id"] for s in output.read_text().splitlines()} if output.exists() else set()
    with ProcessPoolExecutor(max_workers=workers) as ex, output.open("a") as f:
        for row in ex.map(fn, (i for i in ids if i not in done), chunksize=1):
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()


def report():
    data = lambda file: [json.loads(s) for s in (HERE / file).read_text().splitlines()]
    a = data("m0_pilot.jsonl")
    lp = data("m0_lp.jsonl")
    rat = json.loads((HERE / "rational_results.json").read_text())
    assert len(a) == len({r["id"] for r in a}) == 256 and len(lp) == len({r["id"] for r in lp}) == 75
    special = next(r for r in a if r["id"] == "gsm8k_44_3.npz")
    old = {
        (r["domain"], r["index"], r["bits"]): r["continuous_tv"]
        for r in map(json.loads, (PILOT / "c02_positions.jsonl").read_text().splitlines())
    }
    stats = lambda x: dict(median=float(np.median(x)), p95=float(np.percentile(x, 95)))
    bysize = {}
    for n, regime in sorted({(r["V"], r["regime"]) for r in lp}):
        rows = [r for r in lp if r["V"] == n and r["regime"] == regime]
        ok = [r for r in rows if r["lp"]["status"] == 0]
        label = str(n) if regime == "tied" else f"{n} FP32 distinct"
        bysize[label] = dict(
            blocks=[r["score_blocks"] for r in rows],
            ours_solve_ms=stats([r["kernel_us"] / 1000 for r in rows]),
            lp_solve_ms=stats([r["lp"]["solve_seconds"] * 1000 for r in rows]),
            n=len(rows),
            completed=len(ok),
            ours_ms=stats([r["end_to_end_us"] / 1000 for r in rows]),
            lp_ms=stats([r["lp"]["seconds"] * 1000 for r in rows]),
            paired_speedup=stats([r["lp"]["seconds"] * 1e6 / r["end_to_end_us"] for r in ok])
            if ok
            else None,
        )
    quality = {
        k: max(abs(r[k]) for r in lp if r[k] is not None)
        for k in ("lp_diff", "reorder_diff", "computed_gap", "mass_err", "mono_err", "tie_err")
    }
    bybits = {}
    for bits in (3, 2):
        rows = [r for r in a if r["id"].endswith(f"_{bits}.npz")]
        bounded = [old[(r["id"].split("_")[0], int(r["id"].split("_")[1]), bits)] for r in rows]
        bybits[bits] = dict(
            n=len(rows),
            global_lb=np.mean([r["lb"] for r in rows]),
            global_ub=np.mean([r["ub"] for r in rows]),
            old=np.mean(bounded),
        )
    widths = {}
    for k in KS:
        vs = [r["topk"][str(k)] for r in a]
        widths[k] = dict(
            sharp=np.mean([x["U_K_star"] - x["L_K"] for x in vs]),
            triangle=np.mean([x["U_K_tri"] - x["L_K"] for x in vs]),
            us=stats([x["us"] for x in vs]),
            strict=sum(x["U_K_tri"] - x["U_K_star"] > 1e-10 for x in vs),
        )
    witness = solve_topk_certs([0.5], [1], [1], 0.5, 3)
    assert max(abs(witness[k] - 0.25) for k in ("U_K_star", "U_K_tri")) < 1e-12
    d = dict(
        platform=platform.platform(),
        python=sys.version,
        scipy=scipy_version,
        numpy=np.__version__,
        benchmark=bysize,
        quality=quality,
        means=bybits,
        grid_violations=sum(r["grid_violations"] for r in a),
        grid_points=256 * 5000,
        max_temp_gap=max(r["gap"] for r in a),
        special=special,
        widths=widths,
        equality=witness,
        rational=rat,
        lp_instances=lp,
        pilot_instances=a,
    )
    (HERE / "m0_solver_bench.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    lines = [
        "# M0 CPU verification",
        "",
        f"All {rat['passes']} rational cases attained literal P = D. The largest differences from the C++ solver were {rat['max_diff']!r} in objective and {rat['max_primal_linf']!r} in any optimizer coordinate.",
        "",
        f"All 256 global temperature certificates closed below 1e-7. The widest bracket was {d['max_temp_gap']!r}. Across {d['grid_points']:,} independent dense-grid evaluations, {d['grid_violations']} fell below the computed lower bound. The temperature brackets use double precision.",
        f"The gsm8k_44_3 bracket is [{special['lb']!r}, {special['ub']!r}] with cold-tail cutoff B = {special['B']!r}.",
        "",
        "| Key bits | Old bounded mean | Global mean LB | Global mean UB |",
        "|---|---:|---:|---:|",
    ]
    for b, v in bybits.items():
        lines.append(f"| {b} | {v['old']:.12g} | {v['global_lb']:.12g} | {v['global_ub']:.12g} |")
    lines += [
        "",
        "## Independent LP benchmark",
        "",
        "Inputs alternate noisy tied Zipf scores and samples of archived logits. Both end-to-end timers start from the same unsorted probability and score arrays and include their respective sorting, setup and solve. The JSON additionally records time inside the C++ solver and inside scipy.optimize.linprog after sparse assembly. The five FP32-style controls use unique float32 scores preserving the paired tied instances’ stable ranks. Ratios use paired successful solves. The JSON records every LP status, time limit and wall time. These are local elapsed-time measurements.",
        "",
        "| V | LP completed/attempts | Ours ms median / p95 | LP ms median / p95 | Speedup median / p95 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for n, v in bysize.items():
        pair = lambda x: "—" if x is None else f"{x['median']:.4g} / {x['p95']:.4g}"
        lines.append(
            f"| {n} | {v['completed']}/{v['n']} | {pair(v['ours_ms'])} | {pair(v['lp_ms'])} | {pair(v['paired_speedup'])} |"
        )
    large = bysize["151936"]
    distinct = bysize["151936 FP32 distinct"]
    lines += (
        [
            "",
            f"At V = 151,936 the paired median speedup is {large['paired_speedup']['median']:.3f}× against this tie-aware LP. This comparison covers the tied-score condition.",
        ]
        if large["paired_speedup"]
        else []
    )
    if distinct["paired_speedup"]:
        lines.extend(
            [
                "",
                f"With 151,936 distinct FP32-style scores, {distinct['completed']}/5 LPs completed. "
                f"The median paired end-to-end speedup among those completions was {distinct['paired_speedup']['median']:.3f}×. "
                "Timed-out cases do not enter the speedup estimate.",
            ]
        )
    timeouts = [r for r in lp if r["lp"]["status"] == 1]
    for r in timeouts:
        lines.append(
            f"- {r['id']} reached its {r['lp']['limit_seconds']} s LP limit; "
            f"observed end-to-end times were {r['end_to_end_us'] / 1e6:.6f} s (direct) and {r['lp']['seconds']:.6f} s (LP)."
        )
    lines.extend(
        [
            "",
            "Median solver-call times exclude sorting and input assembly. HiGHS times include the SciPy interface. LP times include attempts that reached the limit.",
            "",
            "| V and score regime | C++ solve, ms | HiGHS solve, ms | Score blocks, range |",
            "|---|---:|---:|---:|",
        ]
    )
    for label, v in bysize.items():
        lines.append(
            f"| {label} | {v['ours_solve_ms']['median']:.4g} | {v['lp_solve_ms']['median']:.4g} | {min(v['blocks'])}–{max(v['blocks'])} |"
        )
    lines += ["", "Maximum observed residuals and discrepancies.", ""] + [
        f"- {k}: {v!r}" for k, v in quality.items()
    ]
    lines += [
        "",
        "## Sharp tail certificates",
        "",
        "Nominal K advances to the next score-block endpoint. Widths average all 256 positions. Strict improvements use a 1e-10 comparison tolerance.",
        "",
        "| K | Mean sharp width | Mean triangle width | Strict improvements | µs median / p95 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for k, v in widths.items():
        lines.append(
            f"| {k} | {v['sharp']:.12g} | {v['triangle']:.12g} | {v['strict']}/256 | {v['us']['median']:.4g} / {v['us']['p95']:.4g} |"
        )
    lines += [
        "",
        f"Equality witness: sharp {witness['U_K_star']!r}, triangle {witness['U_K_tri']!r}.",
        "",
        "## Reproduction",
        "",
        "Compile using the command in layercake.py, then run rational_exact_verify.py and m0_benchmark.py with the project research Python. m0_pilot.jsonl and m0_lp.jsonl store resumable, per-instance measurements.",
        "",
        "M1–M4 are staged for cross-model review. GPU compatibility, model access, throughput, and learnability require later execution. This task used local CPU only.",
    ]
    lines += [
        "",
        "The largest rational case has 1,024 weighted entries. All 1,024 pilot Top-K intervals contain their measured full floor, and the sharp upper bound is at most the triangle bound within 1e−9. For exact rational equality, inspect rational_results.json. m0_solver_bench.json includes unrounded LP comparisons, direct/reordered differences, and all global temperature and tail certificates.",
        "",
        "## GPU review handoff",
        "",
        "Use Transformers 4.57.6, PyTorch 2.8, NumPy, SciPy, datasets, accelerate and bitsandbytes. Model and dataset revisions are pinned in experiment_common.py. Run the following entry points only in a subsequently authorized GPU environment, with OUT pointing to Pod-local data storage and the compiled native library beside layercake.py.",
        "",
        "```sh",
        "g++ -O3 -std=c++17 -shared -fPIC layercake_solver.cpp -o liblayercake.so",
        'python m1_smoke.py --out "$OUT/m1.json"',
        'python m2_capture_and_decompose.py --out "$OUT" --family all',
        'python m3_learnability.py --out "$OUT" --family all',
        'python m4_live_speculative.py --out "$OUT" --family qwen3_cross',
        'python m4_live_speculative.py --out "$OUT" --family secondary',
        "```",
        "",
        "M2 writes per-prompt BF16 logits, full position records and a matched-state precision audit. M3 freezes temperature-specific calibrators on validation before scoring test prompts. Conditional temperature and global two-slope calibration each embed in conditional two-slope calibration. The constant feature and explicit bias give the specified 6/12 nominal coefficient counts with a redundant intercept. M4 records synchronized wall time and CUDA events. It measures component costs in a separate pass.",
        "",
        "KIVI uses BF16 prefill attention and packs all complete 32-token key groups after prefill. Study prompts are padded to 1,152 or 1,280 tokens, so this prefill rule agrees with the upstream 128-token residual boundary on every measured input. During decoding the BF16 key remainder flushes at 128 tokens. Values retain a rolling 128-token window. M2 records actual packed key and value fractions for each prompt and sampled position. The PyTorch backend dequantizes for SDPA. [Original implementation](https://github.com/jy-yuan/KIVI/blob/main/models/llama_kivi.py)",
    ]
    if (HERE / "cpu_contract_results.json").exists():
        tests = json.loads((HERE / "cpu_contract_results.json").read_text())
        sampler = json.loads((HERE / "m1_cpu_sampler.json").read_text())["sampler"]
        lines += [
            "",
            "### Local checks of the staged code",
            "",
            f"Packed 3- and 4-bit decode matched direct asymmetric quantization. {tests['live_history_replays']} cached decoding runs agreed token-for-token and round-for-round with a full-history CPU reference. A small untrained Qwen3 exercised capture, FP32 head comparison, both temperatures, and fitting in the CPU software checks.",
            "",
            "Each sampler used 20,000 CPU draws. Pearson p-values were "
            + ", ".join(f"{k} {v['pvalue']:.6f}" for k, v in sampler.items())
            + ".",
            "",
            "Both public cross-size pairs had identical token-ID maps and equal LM-head sizes within their pair. The pinned datasets produced 360 capture prompts and 128 extra live prompts, with KIVI contexts ranging from 1,152 to 1,280 tokens. See tokenizer_check.log and prompt_check.log.",
        ]
    if (HERE / "cpu_contract_results.json").exists() and "disjoint_fillers" in tests:
        fillers = tests["disjoint_fillers"]
        packed = tests["minimum_packed_fractions"]
        lines += [
            "",
            "## Pre-GPU review fixes",
            "",
            "The CPU checks covered the 3-/4-bit key flush, rolling value window and snapshot replay. "
            "The split filler pools have zero shared passages. Across all prompt pairs, the longest common prefixes were "
            + ", ".join(f"{v['max_pairwise_lcp']} tokens on {k}" for k, v in fillers.items())
            + ".",
            "",
            f"The minimum packed fractions across the CPU cache-layout check at prefill and all eight measured positions were {packed['packed_key_fraction']:.6%} for keys and {packed['packed_value_fraction']:.6%} for values.",
            "",
            "Both two-slope models retain an exact temperature embedding in validation and start restart 0 from it. "
            "L-BFGS allows 30 iterations and records the final full-training gradient norms and stopping status per fitted candidate. "
            "Held-out test scoring still follows validation selection.",
            "",
            "The verification counter records each examined proposal. In the two-accept, three-examined, five-proposed check, alpha was 2/3 and utilization was 2/5. "
            "Live timing intervals resample whole prompts with all three sweeps and the paired AR baseline.",
            "",
            "The raw law is a feasible temperature incumbent at both T=1.0 and T=0.6. Identical target/draft logits gave zero recoverable TV. "
            "M2 checks prompt tokens, shard metadata, positions, temperatures and coverage on resume. "
            "The draft commit and rejection replay advance the backbone without an LM-head call.",
            "",
            f"On the small CPU BF16 model, the six-token AR/block check measured maximum logit difference {tests['ar_vs_block_bf16_cpu']['max_logit_diff']:.8g} "
            f"and maximum TV {tests['ar_vs_block_bf16_cpu']['max_tv_diff']:.8g} at T=1. "
            "M1 records both metrics on each pretrained CUDA target when authorized.",
        ]
    if (HERE / "linux_compile.log").exists():
        lines += [
            "",
            "The C++17 source built with Apple clang++ for local execution and GNU g++ 15.2 for x86-64 Linux by cross-compilation. Numerical benchmarks ran on macOS. All Python entry points passed py_compile.",
        ]
    (HERE / "M0_REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["all", "pilot", "lp", "report"], nargs="?", default="all")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    if args.stage in ("all", "pilot"):
        assert len(FILES) == 256
        run("m0_pilot", [f.name for f in FILES], audit, args.workers)
    if args.stage in ("all", "lp"):
        run(
            "m0_lp",
            [
                f"{n}:{i}"
                for n in (1000, 10000, 32768, 131072, 151936)
                for i in range(5 if n >= 131072 else 20)
            ]
            + [f"151936:{i}:fp32" for i in range(5)],
            benchmark,
            1,
        )
    if args.stage in ("all", "report"):
        report()
