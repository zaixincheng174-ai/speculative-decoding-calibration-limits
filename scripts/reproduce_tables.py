"""Reproduce all main and key supplementary paper tables from archived results/."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
EXP = ROOT / "exp_suite"


def load_json(path: Path):
    return json.loads(path.read_text())


def table_solver():
    m0_rows = [json.loads(l) for l in (EXP / "m0_lp.jsonl").read_text().splitlines() if l.strip()]
    tied = [r for r in m0_rows if r["V"] == 151936 and r["regime"] == "tied"]
    dist = [r for r in m0_rows if r["V"] == 151936 and r["regime"] == "fp32_distinct"]
    nat = load_json(RESULTS / "stage3/native_fp32_lp.json")
    rat2048 = load_json(RESULTS / "stage3/rational_2048.json")
    vcert = load_json(RESULTS / "stage3/validated_cert_replay.json")

    def summarize_m0(rows):
        ok = [r for r in rows if r["lp"]["status"] == 0]
        e2e_ms = np.median([r["end_to_end_us"] / 1000.0 for r in rows])
        e2e_sp = np.median([r["lp"]["seconds"] / (r["end_to_end_us"] / 1e6) for r in ok])
        sol_sp = np.median([r["lp"]["solve_seconds"] / (r["kernel_us"] / 1e6) for r in ok])
        mdiff = max(abs(r["P"] - r["lp"]["P"]) for r in ok)
        return len(ok), len(rows), e2e_ms, e2e_sp, sol_sp, mdiff

    t_ok, t_n, t_ms, t_e2e, t_sol, t_md = summarize_m0(tied)
    d_ok, d_n, d_ms, d_e2e, d_sol, d_md = summarize_m0(dist)
    n_ms = np.median([r["direct_e2e_seconds"] * 1000.0 for r in nat["rows"]])

    print("\n=== Table 1: Solver Exactness and Paired Runtime vs. HiGHS LP (V = 151,936) ===")
    print(f"{'Regime':<44} {'LP':>4} {'Ours (ms)':>10} {'E2E':>9} {'Solver':>9} {'Max diff':>12}")
    print(f"{'Tied scores (2 BF16 + 3 synthetic)':<44} {t_ok}/{t_n:>2} {t_ms:10.1f} {t_e2e:8.2f}x {t_sol:8.2f}x {t_md:12.2e}")
    print(f"{'Native FP32-head Qwen3-0.6B (real)':<44} {nat['completed']}/5 {n_ms:10.1f} {nat['median_paired_e2e_speedup']:8.2f}x {nat['median_paired_solver_speedup']:8.2f}x {nat['max_lp_abs_diff']:12.2e}")
    print(f"{'Constructed rank-distinct controls':<44} {d_ok}/{d_n:>2} {d_ms:10.1f} {d_e2e:8.2f}x {d_sol:8.2f}x {d_md:12.2e}")
    print(f"Rational 2,048-entry exact check: P={rat2048['P']}, D={rat2048['D']}, P==D: {rat2048['P_equals_D']}")
    total_rec = vcert["pilot"] + vcert["stage_a"]
    print(f"Validated Layer (c) replay: {total_rec} records ({vcert['stage_a']} Stage A + {vcert['pilot']} pilot), "
          f"{vcert['topk_intervals']} top-K intervals, inversions={vcert['topk_inversions']}, "
          f"max_d_temp_width={vcert['max_temp_bracket_width']:.2e}, max_gap={vcert['max_primal_dual_gap']:.2e}")


def table_decomposition_and_precision():
    fams = [
        ("kivi4", "1.0", "KIVI-4"),
        ("kivi3", "1.0", "KIVI-3"),
        ("nf4", "1.0", "NF4"),
        ("llama3_cross", "1.0", "Llama 1B->8B"),
        ("qwen3_cross", "1.0", "Qwen3 0.6B->4B"),
        ("qwen3_cross", "0.6", "Qwen3, T=0.6"),
    ]
    print("\n=== Table 2: Four-Term Rejection Decomposition (360 prompts, 2,880 positions/row) ===")
    print(f"{'Configuration':<16} {'Temp':>7} {'G':>7} {'Tie':>7} {'Rank':>7} {'Raw TV':>7} {'Rank%':>7} {'G%':>7} {'G% Wiki':>8}")
    for fam, temp, lbl in fams:
        d = load_json(RESULTS / fam / "decomposition_summary.json")
        m = dict(zip(d[f"{temp}/all"]["terms"], d[f"{temp}/all"]["mean"]))
        mw = dict(zip(d[f"{temp}/wikitext"]["terms"], d[f"{temp}/wikitext"]["mean"]))
        raw = sum(m.values())
        r_pct = 100.0 * m["d_iso_id"] / raw
        g_pct = 100.0 * m["nonlinear_gap"] / (m["nonlinear_gap"] + m["temperature_recoverable"])
        gw_pct = 100.0 * mw["nonlinear_gap"] / (mw["nonlinear_gap"] + mw["temperature_recoverable"])
        print(f"{lbl:<16} {m['temperature_recoverable']:7.4f} {m['nonlinear_gap']:7.4f} {m['tie_penalty']:7.4f} "
              f"{m['d_iso_id']:7.4f} {raw:7.4f} {r_pct:6.1f}% {g_pct:6.1f}% {gw_pct:7.1f}%")

    sd = load_json(RESULTS / "logs/stage_a_derived.json")
    print("\n=== Supplement Precision Table: Matched-Hidden-State BF16 vs. FP32 Draft Head (240 pos/config) ===")
    print(f"{'Configuration':<16} {'BF16 nonsing':>12} {'FP32 nonsing':>12} {'BF16 mass':>10} {'FP32 mass':>11} {'BF16 tie':>10} {'FP32 tie':>11}")
    for fam, lbl in [("qwen3_cross", "Qwen3 0.6B->4B"), ("llama3_cross", "Llama 1B->8B"), ("kivi4", "KIVI-4"), ("kivi3", "KIVI-3"), ("nf4", "NF4")]:
        bf = sd[fam]["precision"]["native_bf16"]
        fp = sd[fam]["precision"]["bf16_target_fp32_draft"]
        print(f"{lbl:<16} {bf['nonsingleton_block_fraction']['mean']:12.4f} {fp['nonsingleton_block_fraction']['mean']:12.4f} "
              f"{bf['target_mass_in_nonsingletons']['mean']:10.4f} {fp['target_mass_in_nonsingletons']['mean']:11.2e} "
              f"{bf['tie_penalty']['mean']:10.5f} {fp['tie_penalty']['mean']:11.2e}")


def table_learnability_headroom_ood():
    print("\n=== Table 3(a): Primary Held-Out Learnability (pp of TV, 120 test prompts, 10,000 bootstrap) ===")
    rows = [
        ("qwen3_cross", "1.0", "Qwen3 0.6B->4B, T=1"),
        ("qwen3_cross", "0.6", "Qwen3 0.6B->4B, T=0.6"),
        ("llama3_cross", "1.0", "Llama 1B->8B"),
        ("kivi4", "1.0", "KIVI-4"),
        ("kivi3", "1.0", "KIVI-3"),
        ("nf4", "1.0", "NF4"),
    ]
    print(f"{'Configuration':<23} {'G (pp)':>8} {'Raw-CT (pp)':>24} {'E[L_CT - L_CM] (pp)':>26} {'Knot':>10}")
    for fam, t, lbl in rows:
        ts = load_json(RESULTS / fam / "fits" / t / "test_summary.json")
        fr = load_json(RESULTS / fam / "fits" / t / "frozen.json")
        g_pp = ts["G"]["mean"] * 100.0
        rt = ts["Raw_minus_T"]
        gn = ts["T_minus_M"]
        cm_cfg = fr["Cond-Monotone"]
        knot = "embedding" if cm_cfg.get("source") == "embedded" or "embed" in str(cm_cfg.get("source", "")) else str(int(cm_cfg["knot"]))
        print(f"{lbl:<23} {g_pp:8.4f} {rt['mean']*100:7.4f} [{rt['ci95'][0]*100:7.4f}, {rt['ci95'][1]*100:7.4f}] "
              f"{gn['mean']*100:7.4f} [{gn['ci95'][0]*100:7.4f}, {gn['ci95'][1]*100:7.4f}] {knot:>10}")

    hd = load_json(RESULTS / "stage3/two_slope_headroom.json")
    print("\n=== Table 3(b): Target-Informed Two-Slope Headroom & 5-Fold OOF Ridge Probe (T=1, 960 pos/config) ===")
    print(f"{'Configuration':<16} {'Fixed knot (pp)':>18} {'Best knot (pp)':>18} {'Pos.':>6} {'Ridge R2 (s1/s2)':>18} {'Ridge - frozen (pp)':>24}")
    for fam, lbl in [("qwen3_cross", "Qwen3 0.6B->4B"), ("llama3_cross", "Llama 1B->8B"), ("nf4", "NF4"), ("kivi3", "KIVI-3")]:
        f = hd["families"][fam]
        m = f["summary"]["all"]["metrics"]
        g = m["G"]["mean"]
        fk = m["frozen_knot_headroom"]["mean"]
        bk = m["best_knot_headroom"]["mean"]
        pos = f["strict_improvement_certified_counts"]["frozen_knot"]
        r2_s1, r2_s2 = f["probe"]["oof_R2_log_slopes"]
        rf = m["probe_tv_minus_frozen_monotone"]
        print(f"{lbl:<16} {fk*100:6.3f} ({100*fk/g:4.1f}%)   {bk*100:6.3f} ({100*bk/g:4.1f}%)   {pos:6d} "
              f"{r2_s1:7.3f} / {r2_s2:6.3f}   {rf['mean']*100:6.3f} [{rf['ci95'][0]*100:5.3f}, {rf['ci95'][1]*100:5.3f}]")

    oc = load_json(RESULTS / "stage3/ood_clamped_ablation.json")
    print("\n=== Supplement OOD Table: WikiText-2 Transfer (40 prompts, 320 pos; trained on GSM8K+MBPP) ===")
    print(f"{'Calibrator':<24} {'Qwen3 0.6B->4B TV':>24} {'KIVI-3 TV':>24}")
    for mk in ["Raw", "Global-Temp", "Cond-Temp", "Cond-Temp_clamped", "Cond-Monotone", "Cond-Monotone_clamped"]:
        q = oc["qwen3_cross"]["methods"][mk]
        k = oc["kivi3"]["methods"][mk]
        print(f"{mk:<24} {q['mean']:.4f} [{q['ci95'][0]:.4f}, {q['ci95'][1]:.4f}]   {k['mean']:.4f} [{k['ci95'][0]:.4f}, {k['ci95'][1]:.4f}]")


def table_live_and_kernel():
    ps = load_json(RESULTS / "stage3/pilot_sensitivity.json")
    ka = load_json(RESULTS / "stage3/bf16_kernel_audit.json")
    l1 = load_json(RESULTS / "qwen3_cross/live/1.0_summary.json")
    l6 = load_json(RESULTS / "qwen3_cross/live/0.6_summary.json")

    def gt_raw(temp_str, dom):
        rows = [json.loads(l) for l in (RESULTS / f"qwen3_cross/live/{temp_str}.jsonl").read_text().splitlines() if l.strip()]
        pm = {}
        for r in rows:
            if r.get("domain") != dom:
                continue
            tok = len(r["tokens"]) if isinstance(r["tokens"], list) else int(r["tokens"])
            pm.setdefault(int(r["index"]), {}).setdefault(r["method"], []).append((tok, r["wall_s"]))
        pids = sorted(p for p, d in pm.items() if "Global-Temp" in d and "Raw" in d)
        tA = np.array([sum(t for t, _ in pm[p]["Global-Temp"]) for p in pids], dtype=float)
        wA = np.array([sum(w for _, w in pm[p]["Global-Temp"]) for p in pids], dtype=float)
        tB = np.array([sum(t for t, _ in pm[p]["Raw"]) for p in pids], dtype=float)
        wB = np.array([sum(w for _, w in pm[p]["Raw"]) for p in pids], dtype=float)
        pt = float((tA.sum() / wA.sum()) / (tB.sum() / wB.sum()))
        rng = np.random.default_rng(42)
        idx = rng.integers(0, len(pids), size=(10000, len(pids)))
        br = (tA[idx].sum(axis=1) / wA[idx].sum(axis=1)) / (tB[idx].sum(axis=1) / wB[idx].sum(axis=1))
        return pt, float(np.quantile(br, 0.025)), float(np.quantile(br, 0.975))

    print("\n=== Table 4: Live Qwen3-0.6B->4B Decoding (gamma=5, 64 prompts/domain x 3 sweeps) & BF16 Kernel Audit ===")
    conds = [("wikitext", "1.0", l1), ("wikitext", "0.6", l6), ("gsm8k", "1.0", l1), ("gsm8k", "0.6", l6)]
    for dom, tstr, ls in conds:
        c_ct = ps["live"][f"{tstr}/{dom}"]["all"]["comparisons"]["Cond-Temp_vs_Raw"]["wall_throughput_ratio"]
        c_cm = ps["live"][f"{tstr}/{dom}"]["all"]["comparisons"]["Cond-Monotone_vs_Cond-Temp"]["wall_throughput_ratio"]
        gt_pt, gt_lo, gt_hi = gt_raw(tstr, dom)
        tg = ls[f"{dom}/Target-AR"]
        rw = ls[f"{dom}/Raw"]
        gt = ls[f"{dom}/Global-Temp"]
        ct = ls[f"{dom}/Cond-Temp"]
        cm = ls[f"{dom}/Cond-Monotone"]
        print(f"  [{dom}, T={tstr}] Target={tg['wall_tokens_s']:.2f} | "
              f"Raw={rw['wall_tokens_s']:.2f} (a={rw['alpha']:.4f}) | "
              f"GT={gt['wall_tokens_s']:.2f} (a={gt['alpha']:.4f}) | "
              f"CT={ct['wall_tokens_s']:.2f} (a={ct['alpha']:.4f}) | "
              f"CM={cm['wall_tokens_s']:.2f} (a={cm['alpha']:.4f})")
        print(f"    Ratios: GT/Raw={gt_pt:.3f} [{gt_lo:.3f}, {gt_hi:.3f}] | "
              f"CT/Raw={c_ct['mean']:.3f} [{c_ct['ci95'][0]:.3f}, {c_ct['ci95'][1]:.3f}] | "
              f"CM/CT={c_cm['mean']:.3f} [{c_cm['ci95'][0]:.3f}, {c_cm['ci95'][1]:.3f}]")

    print("  Kernel audit (length-6 block vs. sequential AR, mean / max TV):")
    for dom, T in [("wikitext", 1.0), ("wikitext", 0.6), ("gsm8k", 1.0), ("gsm8k", 0.6)]:
        def fg(rb, hd):
            return next(g for g in ka["groups"] if g["domain"] == dom and abs(g["T"] - T) < 1e-9 and g["block_len"] == 6 and g["rollback"] == rb and g["head_dtype"] == hd)
        b = fg("clean", "bf16")
        f = fg("clean", "fp32")
        r = fg("retain_pending_plus_two", "bf16")
        print(f"    [{dom}, T={T}] BF16 clean={b['mean']:.4f} (max {b['max']:.4f}) | "
              f"FP32 clean={f['mean']:.4f} (max {f['max']:.4f}) | "
              f"BF16 retain-3={r['mean']:.4f} (max {r['max']:.4f})")


def main():
    ap = argparse.ArgumentParser(description="Reproduce paper tables from archived results.")
    ap.add_argument("--section", choices=["all", "solver", "anatomy", "learnability", "live"], default="all")
    args = ap.parse_args()
    if args.section in ("all", "solver"):
        table_solver()
    if args.section in ("all", "anatomy"):
        table_decomposition_and_precision()
    if args.section in ("all", "learnability"):
        table_learnability_headroom_ood()
    if args.section in ("all", "live"):
        table_live_and_kernel()


if __name__ == "__main__":
    main()
