# Order-Preserving Calibration Limits, Exact Layer-Cake Projection, and Achievable Speculative Drafting

This repository is the official code and archived-results release accompanying the manuscript:

> **Order-Preserving Calibration Limits, Exact Layer-Cake Projection, and Achievable Speculative Drafting**  
> Zaixin Cheng (Western University)  
> Submitted to *IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)*, 2026.

## Overview

In lossless speculative decoding, a small draft model proposes candidate tokens and a larger target model verifies them in parallel. Each proposed token is accepted with one-step probability $1 - \mathrm{TV}(p, q)$, where $p$ and $q$ are the target and draft next-token probability distributions and $\mathrm{TV}$ is total variation distance.

This repository provides:
1. **An exact layer-cake projection solver (`exp_suite/layercake_solver.cpp`, `exp_suite/layercake.py`)** and an outward-rounded validation kernel (`exp_suite/validated_kernel.cpp`, `exp_suite/validated_cert.py`) for computing:
   - the rank-irreducible floor $d_{\mathrm{iso}}^{(\pi)}(p)$,
   - the tie-constrained monotone floor $d_{\mathrm{tie}}(p)$,
   - the sharp partial-observation top-$K$ bracket $[L_K, U_K]$, and
   - the globally certified per-position inverse-temperature optimum $d_{\mathrm{temp}}(p)$.
2. **An exact rational reference implementation (`exp_suite/rational_exact_verify.py`, `exp_suite/rational_2048.py`)** verifying literal primal–dual equality ($P = D$) in arbitrary-precision arithmetic.
3. **End-to-end evaluation and calibration scripts** covering five draft regimes (`Qwen3-0.6B -> 4B`, `Llama-3.2-1B-Instruct -> 8B-Instruct`, `NF4` weight quantization, and `KIVI-4` / `KIVI-3` KV-cache quantization), held-out two-slope calibration vs. target-informed headroom, out-of-domain transfer with slope clamping, live full-vocabulary speculative decoding, and a paired BF16 target-kernel audit.
4. **Archived JSON/JSONL result summaries (`results/`)** and reproduction scripts (`scripts/reproduce_tables.py`, `scripts/generate_figures.py`) that reproduce every paper table and data figure (Figs. 2–5) on CPU in seconds.

---

## Requirements and Installation

### 1. Core CPU Environment (Solver, Exact Checks, Tables, and Figures)
Requires Python 3.10+ and a C++17 compiler (`clang++` or `g++`).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make build
```

`make build` compiles two C++17 shared libraries in place:
- `exp_suite/liblayercake.so` (fast double-precision layer-cake projection and temperature-bracket solver)
- `exp_suite/libvalidated.so` (outward-rounded integer/rational certification kernel)

### 2. Optional GPU Environment (Regenerating Raw LLM Logits and Live Runs)
To re-run the full LLM capture, calibrator fitting, headroom search, live speculative decoding, and BF16 kernel audit from scratch on an NVIDIA GPU (tested on a single A100 80GB PCIe with CUDA 12.8), install the optional GPU packages commented in `requirements.txt`:

```bash
pip install torch==2.8.0 transformers==4.57.6 bitsandbytes==0.48.2 datasets accelerate
```

All model and dataset configurations are recorded in `configs/experiments.yaml` and pinned by commit revision in `exp_suite/experiment_common.py`.

---

## Quick Start: Reusing the Layer-Cake Projection Solver

After running `make build`, you can compute the exact tie-constrained monotone TV projection on any target distribution `p` and draft logit vector `z`:

```python
import numpy as np
from exp_suite.layercake import solve_via_ascending_reorder, cert_global_temp

# Example target probabilities p and draft logits z (with a tie on tokens 1 and 2)
p = np.array([0.45, 0.15, 0.25, 0.15], dtype=np.float64)
z = np.array([2.0, 1.0, 1.0, -0.5], dtype=np.float64)

proj = solve_via_ascending_reorder(p, z)
temp = cert_global_temp(p, z, tol=1e-7)

print(f"Tie-constrained monotone floor d_tie = {proj['P']:.8f} (gap={proj['computed_gap']:.2e})")
print(f"Certified per-position temperature floor d_temp in [{temp['lb']:.8f}, {temp['ub']:.8f}]")
print(f"Nonlinear calibration gap G = d_temp - d_tie ~= {temp['ub'] - proj['P']:.8f}")
```

---

## Reproducing Paper Results

Every command below runs from the root of this repository.

### 1. Exact Rational & Validated-Certificate Self-Checks (CPU, < 5 seconds)

```bash
make verify-exact
```

This runs:
- `python3 exp_suite/rational_2048.py` — verifies literal primal–dual equality on the 2,048-entry weighted instance (`P = D = 8275/32718`, exact weighted primal mass `1`, exact gap `0`) and compares against `liblayercake.so`.
- `python3 exp_suite/s3_certificate_checks.py` — verifies 40 exact weighted-floor outward enclosures against exact rational optima, 10 analytic global-temperature optima, 3 cold-tail underflow regressions (`1e-16`, `1e-18`, `1e-25`), and 50 high-precision (110-digit) two-slope witness upper bounds.

Expected outputs: exits with code `0`, updating `results/stage3/rational_2048.json` (`"P_equals_D": true`, `"P": "8275/32718"`) and `results/stage3/logs/certificate_selfcheck.json` (`exact_weighted_floors: 40`, `analytic_temperature_optima: 10`, `high_precision_shape_witnesses: 50`).

### 2. Reproduce All Paper Tables (CPU, < 3 seconds)

```bash
python3 scripts/reproduce_tables.py
```

Or restrict to one section (`solver`, `anatomy`, `learnability`, `live`):

```bash
python3 scripts/reproduce_tables.py --section live
```

Prints formatted tables matching the paper's main tables (Tables 1–4) and supplementary breakdown tables (matched-hidden-state precision audit, WikiText-2 out-of-domain transfer & clamping, and 64-prefix BF16 kernel audit).

### 3. Reproduce Data Figures Figs. 2–5 (CPU, < 5 seconds)

```bash
python3 scripts/generate_figures.py --out-dir figures_out
```

Generates publication-scale vector PDFs:
- `figures_out/fig2_solver_and_topk.pdf` — Solver paired runtimes vs. HiGHS LP at $V=151{,}936$ and sharp top-$K$ certificate widths.
- `figures_out/fig3_rejection_anatomy.pdf` — Four-term rejection decomposition and BF16 vs. FP32 draft-head tie penalty audit.
- `figures_out/fig4_headroom_vs_learnability.pdf` — Target-informed two-slope headroom vs. frozen draft-only gains and WikiText-2 out-of-domain transfer.
- `figures_out/fig5_live_and_kernel_audit.pdf` — Live full-vocabulary `Qwen3-0.6B -> 4B` throughput ratios and paired BF16 target-kernel audit.

### 4. Re-running the Native FP32-Head LP Benchmark (CPU, ~1 minute)

The five real native FP32-head `Qwen3-0.6B` logit vectors (`15 MB`) are included in `results/stage3/native_fp32_head_samples.pt`. With `torch` installed, you can re-run the paired C++ vs. HiGHS LP comparison directly:

```bash
python3 exp_suite/s3_native_fp32_lp.py --out results/stage3
```

### 5. Full GPU Pipeline & Regenerating Omitted Large Artifacts (> 50 MB)

To keep the repository lightweight, raw per-position logit tensors and capture shards whose directories exceed 50 MB (`pilots/c02/logits/*.pt`, `results/audit_shards/*.pt`, and per-prompt `results/*/shards/*.jsonl`) are omitted from `results/`. They can be regenerated on a CUDA GPU with:

```bash
# 1. GPU accept-reject sampler sanity check
python3 exp_suite/m1_smoke.py

# 2. Stage A capture, four-term decomposition, and BF16 vs. FP32 head-precision audit
python3 exp_suite/m2_capture_and_decompose.py

# 3. Stage B calibrator training (Raw, Global-Temp, Cond-Temp, Global-Monotone, Cond-Monotone) & OOD transfer
python3 exp_suite/m3_learnability.py

# 4. Target-informed two-slope headroom search & 5-fold OOF ridge probe
python3 exp_suite/s3_two_slope_headroom.py

# 5. Live full-vocabulary speculative decoding (Qwen3-0.6B -> 4B, gamma=5)
python3 exp_suite/m4_live_speculative.py

# 6. Paired 64-prefix BF16 vs. FP32-head target-kernel audit
python3 exp_suite/s3_bf16_kernel_audit.py

# 7. Outward-rounded Layer (c) validated certificate replay (after regenerating pilot & audit shards)
python3 exp_suite/validated_cert.py --workers 4
```

---

## Summary of Main Paper Results

### Four-Term Rejection Decomposition ($T = 1$, 360 prompts / 2,880 positions per row)

| Configuration | Raw TV | Temp.-Recov. | Nonlinear Gap $G$ | Tie Penalty | Rank Floor | Rank Share | $G$ Share (All) | $G$ Share (WikiText-2) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| KIVI-4 (padded context) | 0.0142 | 0.0065 | 0.0056 | 0.0004 | 0.0017 | 12.2% | 46.5% | 67.1% |
| KIVI-3 (padded context) | 0.0260 | 0.0110 | 0.0095 | 0.0008 | 0.0047 | 18.1% | 46.4% | 65.8% |
| NF4 (Qwen3-4B) | 0.0722 | 0.0244 | 0.0237 | 0.0018 | 0.0223 | 30.9% | 49.3% | 62.4% |
| Llama-3.2 1B $\to$ 8B | 0.1907 | 0.0405 | 0.0482 | 0.0031 | 0.0989 | 51.9% | 54.4% | 61.7% |
| Qwen3 0.6B $\to$ 4B | 0.2271 | 0.0623 | 0.0474 | 0.0031 | 0.1143 | 50.4% | 43.2% | 50.0% |
| Qwen3 0.6B $\to$ 4B ($T=0.6$) | 0.2124 | 0.0469 | 0.0441 | 0.0036 | 0.1179 | 55.5% | 48.5% | 54.5% |

### Solver Runtime vs. Tie-Aware HiGHS LP ($V = 151{,}936$)

| Regime (5 inputs each) | LPs Completed | C++ Layer-Cake (Median E2E) | Median Paired E2E Speedup | Median Solver-Only Speedup | Max $|P - P_{\mathrm{LP}}|$ |
|---|---:|---:|---:|---:|---:|
| Tied scores (2 BF16 + 3 synthetic) | 5/5 | 135.7 ms | 2.75$\times$ | 2.85$\times$ | $1.78 \times 10^{-15}$ |
| Native FP32-head Qwen3-0.6B (real) | 5/5 | 129.2 ms | 61.04$\times$ | 64.36$\times$ | $8.11 \times 10^{-13}$ |
| Constructed rank-distinct controls | 3/5 (2 at 60 s cap) | 129.5 ms | 143.96$\times$ (236.84$\times$ censored) | 152.05$\times$ | $3.31 \times 10^{-13}$ |

### Held-Out Learnability vs. Target-Informed Two-Slope Headroom ($T = 1$, percentage points of TV)

| Configuration | Gap $G$ (pp) | Target-Informed Fixed-Knot Headroom | Target-Informed Best-Knot Headroom | Frozen $\mathbb{E}[L_{\mathrm{CT}} - L_{\mathrm{CM}}]$ [95% CI] | 5-Fold Ridge $R^2$ ($s_1$ / $s_2$) |
|---|---:|---:|---:|---:|---:|
| Qwen3 0.6B $\to$ 4B | 4.7069 | 1.937 (41.2%) | 2.941 (62.5%) | $+0.0014$ [$-0.0263$, $+0.0275$] | 0.061 / 0.139 |
| Llama-3.2 1B $\to$ 8B | 4.8172 | 1.668 (34.6%) | 2.651 (55.0%) | $-0.0027$ [$-0.0569$, $+0.0502$] | 0.047 / 0.091 |
| NF4 (Qwen3-4B) | 2.1418 | 0.419 (19.6%) | 1.254 (58.5%) | $-0.0020$ [$-0.0076$, $+0.0036$] | 0.044 / 0.016 |
| KIVI-3 (Qwen3-4B) | 1.0020 | 0.428 (42.7%) | 0.516 (51.5%) | $+0.0005$ [$-0.0020$, $+0.0030$] | $-0.003$ / 0.011 |

### Live Full-Vocabulary Speculative Decoding (`Qwen3-0.6B -> 4B`, $\gamma = 5$, WikiText-2 $T = 1$)

- **Cond-Temp vs. Raw SD**: wall-clock throughput `14.01` vs. `13.21 tok/s`, paired ratio **`1.061 [1.027, 1.095]`** (acceptance `0.6793` vs. `0.6444`).
- **Global-Temp vs. Raw SD**: `13.69` vs. `13.21 tok/s`, paired ratio **`1.036 [1.001, 1.074]`**.
- **Cond-Monotone vs. Cond-Temp**: **`0.998 [0.974, 1.022]`** (all four domain/temperature conditions in `0.997–1.000`, all CIs spanning `1`).
- **BF16 Target-Kernel Audit**: clean length-6 block vs. sequential AR mean one-step TV `0.0057–0.0111` (retain-3 rollback max `0.1205`; FP32 target output head `0.0029–0.0063`).

---

## Repository Layout

```text
.
├── CITATION.cff                  # Machine-readable citation metadata
├── LICENSE                       # MIT License
├── Makefile                      # Build C++17 libraries, verify exact checks, tables, figures
├── README.md                     # This file
├── requirements.txt              # Python dependencies (CPU core + optional GPU stack)
├── configs/
│   └── experiments.yaml          # Declarative models, splits, and hyperparameters
├── exp_suite/                    # C++17 solvers, rational verifiers, and GPU experiment code
│   ├── layercake_solver.cpp      # Fast C++17 layer-cake projection & temperature-bracket solver
│   ├── validated_kernel.cpp      # Outward-rounded integer/rational certification kernel
│   ├── layercake.py              # Python ctypes wrapper & top-K / temperature certificate API
│   ├── calibration.py            # Nested temperature and two-slope calibrator definitions
│   ├── kivi_cache.py             # Serving-faithful KIVI KV-cache quantizer (R=128 residual)
│   ├── experiment_common.py      # Pinned model/dataset revisions and prompt-bank construction
│   ├── rational_exact_verify.py  # Exact fractions.Fraction layer-cake implementation
│   ├── rational_2048.py          # 2,048-entry exact primal-dual verification (P = D = 8275/32718)
│   ├── validated_cert.py         # Outward-enclosure certification replay runner
│   ├── s3_certificate_checks.py  # Automated exact-floor, cold-tail, and 110-digit checks
│   ├── m0_benchmark.py           # Solver vs. HiGHS LP scaling benchmark
│   ├── m1_smoke.py               # GPU accept-reject sampler verification
│   ├── m2_capture_and_decompose.py # Stage A capture, decomposition, and precision audit
│   ├── m3_learnability.py        # Stage B calibrator fitting, bootstrap, and domain transfer
│   ├── m4_live_speculative.py    # Full-vocabulary live speculative decoding benchmark
│   ├── ood_diagnostic.py         # Out-of-domain feature & slope-clamping analysis
│   ├── pilot_sensitivity.py      # Pilot-overlap exclusion sensitivity (N=114, N=59)
│   ├── s3_two_slope_headroom.py  # Target-informed two-slope search & 5-fold OOF ridge probe
│   ├── s3_bf16_kernel_audit.py   # Paired 64-prefix BF16 vs. FP32-head target-kernel audit
│   └── s3_native_fp32_lp.py      # Real native FP32-head Qwen3-0.6B LP benchmark
├── scripts/
│   ├── reproduce_tables.py       # Reproduces all main & key supplementary paper tables
│   └── generate_figures.py       # Reproduces Figs. 2–5 as publication vector PDFs
└── results/                      # Archived scientific JSON/JSONL summaries (< 35 MB total)
```

---

## Citation

If you find this code or analysis useful, please cite:

```bibtex
@article{cheng2026orderpreserving,
  author  = {Zaixin Cheng},
  title   = {Order-Preserving Calibration Limits, Exact Layer-Cake Projection, and Achievable Speculative Drafting},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence (Submitted)},
  year    = {2026},
  url     = {https://github.com/zaixincheng174-ai/speculative-decoding-calibration-limits}
}
```

## License

Released under the [MIT License](LICENSE).
