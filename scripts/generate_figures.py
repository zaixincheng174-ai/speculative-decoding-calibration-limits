"""Reproduce Figs. 2–5 (vector PDFs) from archived results/ and exp_suite/."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
EXP = ROOT / "exp_suite"

PALETTE = {
    "navy": "#1f4e79",
    "teal": "#008080",
    "amber": "#d9822b",
    "coral": "#c94c4c",
    "slate": "#5b6c7d",
    "purple": "#6c5b7b",
}


def apply_style():
    plt.rcParams.update({
        "font.size": 8.2,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.labelsize": 8.4,
        "axes.titlesize": 8.6,
        "xtick.labelsize": 7.7,
        "ytick.labelsize": 7.7,
        "legend.fontsize": 7.4,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e5e9ef",
        "grid.linewidth": 0.55,
        "grid.linestyle": "-",
        "axes.axisbelow": True,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "standard",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def render_fig2(out_dir: Path):
    apply_style()
    m0_rows = [json.loads(line) for line in (EXP / "m0_lp.jsonl").read_text().splitlines() if line.strip()]
    v151_tied = [r for r in m0_rows if r["V"] == 151936 and r["regime"] == "tied"]
    v151_dist = [r for r in m0_rows if r["V"] == 151936 and r["regime"] == "fp32_distinct"]
    native_fp32 = json.loads((RESULTS / "stage3/native_fp32_lp_rows.json").read_text())

    regimes = [
        ("Tied-score\n(359–1,109 blk)\n5/5 LP", [r["end_to_end_us"] / 1e6 for r in v151_tied], [r["lp"]["seconds"] for r in v151_tied], [r["lp"]["status"] == 0 for r in v151_tied]),
        ("Native FP32\n(151k blk, real)\n5/5 LP", [r["direct_e2e_seconds"] for r in native_fp32], [r["lp"]["seconds"] for r in native_fp32], [r["lp"]["status"] == 0 for r in native_fp32]),
        ("Rank-distinct\n(151,936 blk)\n3/5 LP, 2 cap", [r["end_to_end_us"] / 1e6 for r in v151_dist], [r["lp"]["seconds"] for r in v151_dist], [r["lp"]["status"] == 0 for r in v151_dist]),
    ]

    sd = json.loads((RESULTS / "logs/stage_a_derived.json").read_text())
    Ks = [16, 64, 256, 1024]
    TOPK_FAMS = [
        ("qwen3_cross", "Qwen3 0.6B→4B", PALETTE["navy"], "o"),
        ("llama3_cross", "Llama 1B→8B", PALETTE["amber"], "s"),
        ("nf4", "NF4 (Qwen3-4B)", PALETTE["teal"], "^"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.58), gridspec_kw={"width_ratios": [1.06, 1.0]})
    fig.subplots_adjust(left=0.075, right=0.985, top=0.80, bottom=0.24, wspace=0.26)

    x_pos = np.arange(len(regimes))
    offsets = np.linspace(-0.06, 0.06, 5)
    w = 0.30

    for idx, (lbl, d_times, lp_times, ok_flags) in enumerate(regimes):
        d_med = float(np.median(d_times))
        lp_ok = [t for t, ok in zip(lp_times, ok_flags) if ok]
        lp_med = float(np.median(lp_ok))
        paired_ratios = [lt / dt for dt, lt, ok in zip(d_times, lp_times, ok_flags) if ok]
        med_speedup = float(np.median(paired_ratios))

        ax1.bar(idx - w / 2, d_med, width=w, color=PALETTE["teal"], alpha=0.88, label="C++ layer-cake (E2E)" if idx == 0 else None)
        ax1.bar(idx + w / 2, lp_med, width=w, color=PALETTE["coral"], alpha=0.88, label="HiGHS LP (completed)" if idx == 0 else None)

        for j, (dt, lt, ok) in enumerate(zip(d_times, lp_times, ok_flags)):
            ax1.scatter(idx - w / 2 + offsets[j] * 0.7, dt, color="#123d3d", s=14, zorder=4)
            if ok:
                ax1.scatter(idx + w / 2 + offsets[j] * 0.7, lt, color="#6e1f1f", s=14, zorder=4)
            else:
                ax1.scatter(
                    idx + w / 2 + offsets[j] * 0.7, lt, marker="^", facecolors="none",
                    edgecolors="#6e1f1f", linewidths=1.1, s=28, zorder=5,
                    label="60 s timeout" if (idx == 2 and j == [k for k, o in enumerate(ok_flags) if not o][0]) else None,
                )

        if idx == 0:
            ax1.text(idx, max(lp_times) * 1.55, f"{med_speedup:.2f}×", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#222222")
        elif idx == 1:
            ax1.text(idx, max(lp_times) * 1.55, f"{med_speedup:.1f}×", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#222222")
        else:
            ax1.text(idx, 105.0, f"{med_speedup:.1f}× (3/5)", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#222222")

    ax1.axhline(60.0, color=PALETTE["slate"], linestyle=":", linewidth=0.85)
    ax1.text(-0.44, 70.0, "60 s cap", fontsize=7.2, color=PALETTE["slate"], ha="left", va="bottom")
    ax1.set_yscale("log")
    ax1.set_ylim(0.04, 340.0)
    ax1.set_xlim(-0.50, 2.52)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([r[0] for r in regimes], fontsize=7.4, linespacing=1.05)
    ax1.set_ylabel("Runtime at V = 151,936 (s, log)")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, frameon=False, columnspacing=0.7, handlelength=1.2)

    for fam, lbl, col, mk in TOPK_FAMS:
        tk = sd[fam]["topk"]["1.0"]
        sharp_w = [tk[str(k)]["sharp"]["mean"] for k in Ks]
        tri_w = [tk[str(k)]["triangle"]["mean"] for k in Ks]
        ax2.plot(Ks, tri_w, color=col, linestyle="--", marker=mk, markersize=4.0, linewidth=1.05, alpha=0.65, label=f"{lbl} (tri.)")
        ax2.plot(Ks, sharp_w, color=col, linestyle="-", marker=mk, markersize=4.4, linewidth=1.65, label=f"{lbl} ($U_K$)")

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(Ks)
    ax2.set_xticklabels([str(k) for k in Ks])
    ax2.set_xlabel(r"Observed draft-ranked tokens ($K$)")
    ax2.set_ylabel(r"Mean width ($U_K - L_K$, TV)")
    ax2.set_ylim(0.0, 0.095)
    ax2.legend(loc="upper right", frameon=False, fontsize=7.1, ncol=1, handlelength=1.6, labelspacing=0.30)

    fig.text(0.008, 0.91, "(a)", fontweight="bold", fontsize=9.2)
    fig.text(0.515, 0.91, "(b)", fontweight="bold", fontsize=9.2)
    out = out_dir / "fig2_solver_and_topk.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def render_fig3(out_dir: Path):
    apply_style()
    FAMILIES = [
        ("kivi4", "1.0", "KIVI-4 (1.0)"),
        ("kivi3", "1.0", "KIVI-3 (1.0)"),
        ("nf4", "1.0", "NF4 (1.0)"),
        ("llama3_cross", "1.0", "Llama (1.0)"),
        ("qwen3_cross", "1.0", "Qwen3 (1.0)"),
        ("qwen3_cross", "0.6", "Qwen3 (0.6)"),
    ]
    labels, rank_vals, tie_vals, g_vals, temp_vals, raw_vals = [], [], [], [], [], []
    for fam, temp, lbl in FAMILIES:
        d = json.loads((RESULTS / fam / "decomposition_summary.json").read_text())
        blk = d[f"{temp}/all"]
        m = dict(zip(blk["terms"], blk["mean"]))
        labels.append(lbl)
        rank_vals.append(m["d_iso_id"])
        tie_vals.append(m["tie_penalty"])
        g_vals.append(m["nonlinear_gap"])
        temp_vals.append(m["temperature_recoverable"])
        raw_vals.append(sum(blk["mean"]))

    rank_vals, tie_vals, g_vals, temp_vals, raw_vals = map(np.array, (rank_vals, tie_vals, g_vals, temp_vals, raw_vals))
    sd = json.loads((RESULTS / "logs/stage_a_derived.json").read_text())
    PREC_FAMS = [
        ("kivi4", "KIVI-4"),
        ("kivi3", "KIVI-3"),
        ("nf4", "NF4"),
        ("llama3_cross", "Llama\n1B→8B"),
        ("qwen3_cross", "Qwen3\n0.6B→4B"),
    ]
    bf16_pen, fp32_pen, bf16_lo, bf16_hi, fp32_lo, fp32_hi = [], [], [], [], [], []
    for fam, _ in PREC_FAMS:
        p_bf = sd[fam]["precision"]["native_bf16"]["tie_penalty"]
        p_fp = sd[fam]["precision"]["bf16_target_fp32_draft"]["tie_penalty"]
        bf16_pen.append(p_bf["mean"])
        bf16_lo.append(max(p_bf["mean"] - p_bf["ci95"][0], 0.0))
        bf16_hi.append(max(p_bf["ci95"][1] - p_bf["mean"], 0.0))
        fp32_pen.append(p_fp["mean"])
        fp32_lo.append(max(p_fp["mean"] - p_fp["ci95"][0], 0.0))
        fp32_hi.append(max(p_fp["ci95"][1] - p_fp["mean"], 0.0))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.62), gridspec_kw={"width_ratios": [1.24, 1.0]})
    fig.subplots_adjust(left=0.115, right=0.985, top=0.79, bottom=0.21, wspace=0.28)

    y = np.arange(len(labels))
    h = 0.62
    ax1.barh(y, rank_vals, height=h, color=PALETTE["navy"], label=r"Rank ($d_{\mathrm{iso}}^{(\mathrm{id})}$)")
    ax1.barh(y, tie_vals, left=rank_vals, height=h, color=PALETTE["coral"], label="Tie pen.")
    ax1.barh(y, g_vals, left=rank_vals + tie_vals, height=h, color=PALETTE["amber"], label=r"Gap $G$")
    ax1.barh(y, temp_vals, left=rank_vals + tie_vals + g_vals, height=h, color=PALETTE["teal"], label="Temp-rec.")

    for i in range(len(labels)):
        r_pct = 100.0 * rank_vals[i] / raw_vals[i]
        g_pct = 100.0 * g_vals[i] / (g_vals[i] + temp_vals[i])
        ax1.text(raw_vals[i] + 0.005, y[i], f"{raw_vals[i]:.4f} ({r_pct:.1f}%R, {g_pct:.1f}%G)", va="center", ha="left", fontsize=6.9, color="#222222")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.4)
    ax1.set_xlabel("Mean one-step rejection (TV)")
    ax1.set_xlim(0.0, 0.410)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, frameon=False, columnspacing=0.8, handlelength=1.1, fontsize=7.3)

    x = np.arange(len(PREC_FAMS))
    w = 0.36
    ax2.bar(x - w / 2, bf16_pen, width=w, color=PALETTE["coral"], label="BF16 draft head")
    ax2.errorbar(x - w / 2, bf16_pen, yerr=[bf16_lo, bf16_hi], fmt="none", ecolor="#222222", elinewidth=0.75, capsize=2.0)
    ax2.bar(x + w / 2, fp32_pen, width=w, color=PALETTE["teal"], label="FP32 draft head")
    ax2.errorbar(x + w / 2, fp32_pen, yerr=[fp32_lo, fp32_hi], fmt="none", ecolor="#222222", elinewidth=0.75, capsize=2.0)
    ax2.axhline(1e-8, color=PALETTE["slate"], linestyle="--", linewidth=0.8, alpha=0.85)
    ax2.text(4.48, 2.2e-8, r"$10^{-8}$", ha="right", va="bottom", fontsize=7.6, color=PALETTE["slate"])

    ax2.set_yscale("log")
    ax2.set_ylim(1e-12, 3e-2)
    ax2.set_xticks(x)
    ax2.set_xticklabels([p[1] for p in PREC_FAMS], fontsize=7.4, linespacing=1.05)
    ax2.set_ylabel(r"Mean tie penalty $d_{\mathrm{tie}} - d_{\mathrm{iso}}^{(\mathrm{id})}$")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=2, frameon=False, columnspacing=0.8, handlelength=1.1, fontsize=7.3)

    fig.text(0.008, 0.91, "(a)", fontweight="bold", fontsize=9.2)
    fig.text(0.545, 0.91, "(b)", fontweight="bold", fontsize=9.2)
    out = out_dir / "fig3_rejection_anatomy.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def render_fig4(out_dir: Path):
    apply_style()
    ts = json.loads((RESULTS / "stage3/two_slope_headroom.json").read_text())
    FAMS = [
        ("qwen3_cross", "Qwen3\n0.6B→4B"),
        ("llama3_cross", "Llama\n1B→8B"),
        ("nf4", "NF4\n(Qwen3)"),
        ("kivi3", "KIVI-3\n(Qwen3)"),
    ]

    def get_metric(fam, key):
        m = ts["families"][fam]["summary"]["all"]["metrics"][key]
        val = m["mean"] * 100.0
        lo = max((m["mean"] - m["ci95"][0]) * 100.0, 0.0)
        hi = max((m["ci95"][1] - m["mean"]) * 100.0, 0.0)
        return val, lo, hi

    oc = json.loads((RESULTS / "stage3/ood_clamped_ablation.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.68), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(left=0.072, right=0.988, top=0.75, bottom=0.21, wspace=0.25)

    x = np.arange(len(FAMS))
    w = 0.20
    series_specs = [
        ("G", "Total gap $G$", PALETTE["navy"], -1.5 * w),
        ("best_knot_headroom", "Best-knot 2-slope", PALETTE["amber"], -0.5 * w),
        ("frozen_knot_headroom", "Fixed-knot 2-slope", PALETTE["teal"], 0.5 * w),
        ("frozen_5feature_gain", r"Frozen $\mathbb{E}[L_{\mathrm{CT}}-L_{\mathrm{CM}}]$", PALETTE["coral"], 1.5 * w),
    ]

    for key, lbl, col, dx in series_specs:
        vals, los, his = [], [], []
        for fam, _ in FAMS:
            v, lo, hi = get_metric(fam, key)
            vals.append(v); los.append(lo); his.append(hi)
        ax1.bar(x + dx, vals, width=w, color=col, label=lbl)
        ax1.errorbar(x + dx, vals, yerr=[los, his], fmt="none", ecolor="#222222", elinewidth=0.7, capsize=1.8)

    for i in range(len(FAMS)):
        ax1.annotate(
            "≈0", xy=(x[i] + 1.5 * w, 0.08), xytext=(x[i] + 1.5 * w, 0.72 if i >= 2 else 0.85),
            ha="center", va="bottom", fontsize=6.9, color=PALETTE["coral"], fontweight="bold",
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["coral"], lw=0.65, shrinkA=0, shrinkB=1),
        )

    ax1.axhline(0.5, color=PALETTE["coral"], linestyle="--", linewidth=0.85, alpha=0.85, label=r"Margin $\delta_{\mathrm{prac}}=0.5$ pp")
    ax1.axhline(0.0, color="#333333", linewidth=0.55)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f[1] for f in FAMS], fontsize=7.5, linespacing=1.05)
    ax1.set_ylabel("Mean TV reduction (pp)")
    ax1.set_ylim(-0.25, 6.0)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, frameon=False, fontsize=7.0, columnspacing=0.65, handlelength=1.1)

    METHODS = [
        ("Raw", "Raw", PALETTE["slate"]),
        ("Global-Temp", "Global-Temp", PALETTE["navy"]),
        ("Cond-Temp", "Cond-Temp (uncl.)", PALETTE["coral"]),
        ("Cond-Temp_clamped", "Cond-Temp (clamped)", PALETTE["teal"]),
        ("Cond-Monotone", "Cond-Mono. (uncl.)", PALETTE["amber"]),
        ("Cond-Monotone_clamped", "Cond-Mono. (clamped)", PALETTE["purple"]),
    ]

    groups = [("qwen3_cross", "Qwen3 0.6B→4B\n(WikiText-2 OOD)"), ("kivi3", "KIVI-3 (Qwen3-4B)\n(WikiText-2 OOD)")]
    gx = np.arange(len(groups))
    bw = 0.13
    offs = (np.arange(len(METHODS)) - (len(METHODS) - 1) / 2.0) * bw

    for j, (mkey, mlbl, col) in enumerate(METHODS):
        vals, los, his = [], [], []
        for gkey, _ in groups:
            d = oc[gkey]["methods"][mkey]
            vals.append(d["mean"])
            los.append(max(d["mean"] - d["ci95"][0], 0.0))
            his.append(max(d["ci95"][1] - d["mean"], 0.0))
        ax2.bar(gx + offs[j], vals, width=bw * 0.92, color=col, label=mlbl)
        ax2.errorbar(gx + offs[j], vals, yerr=[los, his], fmt="none", ecolor="#222222", elinewidth=0.7, capsize=1.7)

    ax2.set_xticks(gx)
    ax2.set_xticklabels([g[1] for g in groups], fontsize=7.5, linespacing=1.05)
    ax2.set_ylabel("Held-out WikiText-2 TV (lower better)")
    ax2.set_ylim(0.0, 0.78)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, frameon=False, fontsize=6.8, columnspacing=0.55, handlelength=1.0)

    fig.text(0.008, 0.91, "(a)", fontweight="bold", fontsize=9.2)
    fig.text(0.515, 0.91, "(b)", fontweight="bold", fontsize=9.2)
    out = out_dir / "fig4_headroom_vs_learnability.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def render_fig5(out_dir: Path):
    apply_style()
    ps = json.loads((RESULTS / "stage3/pilot_sensitivity.json").read_text())
    CONDITIONS = [
        ("1.0/wikitext", "WikiText-2\n(T=1.0)"),
        ("1.0/gsm8k", "GSM8K\n(T=1.0)"),
        ("0.6/wikitext", "WikiText-2\n(T=0.6)"),
        ("0.6/gsm8k", "GSM8K\n(T=0.6)"),
    ]

    def load_gt_raw(temp_str, dom):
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
        return pt, pt - float(np.quantile(br, 0.025)), float(np.quantile(br, 0.975)) - pt

    ct_raw_val, ct_raw_lo, ct_raw_hi = [], [], []
    gt_raw_val, gt_raw_lo, gt_raw_hi = [], [], []
    cm_ct_val, cm_ct_lo, cm_ct_hi = [], [], []
    for ckey, _ in CONDITIONS:
        tstr, dom = ckey.split("/")
        c1 = ps["live"][ckey]["all"]["comparisons"]["Cond-Temp_vs_Raw"]["wall_throughput_ratio"]
        c2 = ps["live"][ckey]["all"]["comparisons"]["Cond-Monotone_vs_Cond-Temp"]["wall_throughput_ratio"]
        ct_raw_val.append(c1["mean"]); ct_raw_lo.append(c1["mean"] - c1["ci95"][0]); ct_raw_hi.append(c1["ci95"][1] - c1["mean"])
        cm_ct_val.append(c2["mean"]); cm_ct_lo.append(c2["mean"] - c2["ci95"][0]); cm_ct_hi.append(c2["ci95"][1] - c2["mean"])
        gv, glo, ghi = load_gt_raw(tstr, dom)
        gt_raw_val.append(gv); gt_raw_lo.append(glo); gt_raw_hi.append(ghi)

    ka = json.loads((RESULTS / "stage3/bf16_kernel_audit.json").read_text())

    def find_group(domain, T, block_len, rollback, head_dtype):
        for g in ka["groups"]:
            if (g["domain"] == domain and abs(g["T"] - T) < 1e-9 and g["block_len"] == block_len
                    and g["rollback"] == rollback and g["head_dtype"] == head_dtype):
                return g
        raise KeyError((domain, T, block_len, rollback, head_dtype))

    K_CONDS = [
        ("wikitext", 1.0, "WikiText-2\n(T=1.0)"),
        ("wikitext", 0.6, "WikiText-2\n(T=0.6)"),
        ("gsm8k", 1.0, "GSM8K\n(T=1.0)"),
        ("gsm8k", 0.6, "GSM8K\n(T=0.6)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.62), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.subplots_adjust(left=0.095, right=0.985, top=0.77, bottom=0.21, wspace=0.28)

    y = np.arange(len(CONDITIONS))
    dy = 0.24
    ax1.axvline(1.0, color="#333333", linestyle="--", linewidth=0.85)
    ax1.errorbar(ct_raw_val, y + dy, xerr=[ct_raw_lo, ct_raw_hi], fmt="o", color=PALETTE["teal"], markersize=4.4, elinewidth=1.2, capsize=2.4, label="Cond-Temp / Raw")
    ax1.errorbar(gt_raw_val, y, xerr=[gt_raw_lo, gt_raw_hi], fmt="D", color=PALETTE["navy"], markersize=3.9, elinewidth=1.2, capsize=2.4, label="Global-Temp / Raw")
    ax1.errorbar(cm_ct_val, y - dy, xerr=[cm_ct_lo, cm_ct_hi], fmt="s", color=PALETTE["coral"], markersize=4.1, elinewidth=1.2, capsize=2.4, label="Cond-Mono. / Cond-Temp")

    for i in range(len(CONDITIONS)):
        ax1.text(ct_raw_val[i] + ct_raw_hi[i] + 0.004, y[i] + dy, f"{ct_raw_val[i]:.3f}×", va="center", ha="left", fontsize=7.0, color=PALETTE["teal"])
        ax1.text(cm_ct_val[i] - cm_ct_lo[i] - 0.004, y[i] - dy, f"{cm_ct_val[i]:.3f}×", va="center", ha="right", fontsize=7.0, color=PALETTE["coral"])

    ax1.set_yticks(y)
    ax1.set_yticklabels([c[1] for c in CONDITIONS], fontsize=7.4, linespacing=1.05)
    ax1.set_xlabel("Paired throughput ratio (95% CI)")
    ax1.set_xlim(0.930, 1.138)
    ax1.set_ylim(-0.55, 3.60)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, frameon=False, fontsize=7.0, columnspacing=0.6, handlelength=1.1)

    kx = np.arange(len(K_CONDS))
    kw = 0.25
    MODES = [
        ("clean", "bf16", "BF16 clean blk-6", PALETTE["amber"], -kw),
        ("retain_pending_plus_two", "bf16", "BF16 retain-3 blk-6", PALETTE["coral"], 0.0),
        ("clean", "fp32", "FP32-head clean blk-6", PALETTE["teal"], kw),
    ]

    for rb, hd, mlbl, col, dx in MODES:
        means = [find_group(dom, T, 6, rb, hd)["mean"] for dom, T, _ in K_CONDS]
        p95s = [find_group(dom, T, 6, rb, hd)["p95"] for dom, T, _ in K_CONDS]
        ax2.bar(kx + dx, means, width=kw * 0.90, color=col, alpha=0.88, label=mlbl)
        ax2.scatter(kx + dx, p95s, marker="D", s=19, facecolors="white", edgecolors=col, linewidths=1.2, zorder=5)

    ax2.scatter([], [], marker="D", s=19, facecolors="white", edgecolors="#444444", linewidths=1.1, label="p95 TV")
    ax2.set_xticks(kx)
    ax2.set_xticklabels([c[2] for c in K_CONDS], fontsize=7.4, linespacing=1.05)
    ax2.set_ylabel("AR vs. block-6 TV (mean / p95)")
    ax2.set_ylim(0.0, 0.066)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, frameon=False, fontsize=7.0, columnspacing=0.6, handlelength=1.1)

    fig.text(0.008, 0.91, "(a)", fontweight="bold", fontsize=9.2)
    fig.text(0.515, 0.91, "(b)", fontweight="bold", fontsize=9.2)
    out = out_dir / "fig5_live_and_kernel_audit.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    ap = argparse.ArgumentParser(description="Generate Figs. 2–5 from archived results.")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "figures_out")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    render_fig2(args.out_dir)
    render_fig3(args.out_dir)
    render_fig4(args.out_dir)
    render_fig5(args.out_dir)


if __name__ == "__main__":
    main()
