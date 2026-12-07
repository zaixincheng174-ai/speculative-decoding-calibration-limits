"""Recompute Stage 3 headline statistics and check all final evidence receipts."""

import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from validated_cert import achieved_upper, target_box
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/stage3"


def read(p):
    return json.loads(p.read_text())


def rows(p):
    with p.open() as f:
        return list(map(json.loads, f))


def near(a, b, tol=1e-12):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)


def run():
    canonical = read(OUT / "two_slope_headroom.json")
    exclude = {
        m["index"] for m in read(OUT / "pilot_sensitivity.json")["matches"] if m["split"] == "test"
    }
    checks = {}
    close = read(OUT / "close.json")
    assert (
        close["outcome"] == "completed" and close["filtered_list"] == [] and close["estimated_usd"] < 12
    )
    ck = read(OUT / "validated_cert_replay.json")
    assert ck["max_temp_bracket_width"] < 1e-7 and ck["topk_intervals"] == 1408
    vr = rows(OUT / "rows/validated.jsonl")
    assert len(vr) == len({r["id"] for r in vr}) == 352
    for r in vr:
        assert (
            0 <= r["temperature"]["lb"] <= r["temperature"]["ub"]
            and 0 < r["temperature"]["ub"]
            and r["temperature"]["gap"] < 1e-7
        )
        assert r["direct_floor"]["tie_err"] == r["direct_floor"]["mono_err"] == 0
        for v in r["topk"].values():
            assert (
                v["lb"] <= r["floor"]["lb"] <= r["floor"]["ub"] <= v["ub"]
                and v["lb"] <= r["archived_floor"] <= v["ub"]
            )
    checks["certified_cpu_records"] = len(vr)
    for fam, v in canonical["families"].items():
        data = rows(OUT / "rows" / f"headroom_{fam}.jsonl")
        fixed = read(ROOT / "results" / fam / "fits/1.0/frozen.json")["Cond-Monotone"]["knot"]
        ix = {(r["index"], r["position"]) for r in data}
        assert len(data) == len(ix) == 960 and len({r["index"] for r in data}) == 120
        old = {
            (r["index"], r["position"]): r
            for r in rows(ROOT / "results" / fam / "fits/1.0/test_positions.jsonl")
        }
        assert ix == old.keys()
        for r in data:
            assert (r["index"] in exclude) == r["pilot_reused"] and r["frozen_knot"]["knot"] == fixed
            assert len(r["all_knots"]) == 4 and {f["knot"] for f in r["all_knots"]} == {1, 2, 4, 8}
            assert r["d_2slope_best_knot_ach"] == min(f["tv"] for f in r["all_knots"])
            assert r["d_2slope_best_knot_ach"] <= r["d_2slope_frozen_knot_ach"] <= r["d_temp"]
            assert (
                r["outward_scalar"][0] <= r["outward_scalar"][1]
                and r["outward_scalar"][1] - r["outward_scalar"][0] < 1e-7
            )
            for k in ("frozen_knot", "best_knot"):
                f = r[k]
                if f["tv"] > f["outward_achieved_upper"]:
                    lo, hi = f["independent_decimal_tv"]
                    assert 0 <= lo <= hi <= f["outward_achieved_upper"]
                assert (
                    f["certified_achieved_headroom_lower"]
                    <= r["outward_scalar"][0] - f["outward_achieved_upper"]
                )
            assert r["source_id"] == old[r["index"], r["position"]]["id"]
        errors = {}
        for name, g in [("all", data), ("pilot_excluded", [r for r in data if not r["pilot_reused"]])]:
            clustered = defaultdict(list)
            for r in g:
                t = r["d_temp"]
                l = r["d_tie"]
                f = r["frozen_knot"]["tv"]
                b = r["best_knot"]["tv"]
                clustered[r["index"]].append(
                    (t - l, t - f, t - b, f - l, b - l, r["tv_cond_temp"] - r["tv_cond_monotone"])
                )
            assert set(map(len, clustered.values())) == {8}
            a = np.array([np.mean(clustered[i], axis=0) for i in sorted(clustered)])
            assert len(a) == (120 if name == "all" else 114)
            idx = np.random.default_rng(42).integers(len(a), size=(10000, len(a)))
            bs = a[idx].mean(1)
            expected = v["summary"][name]["metrics"]
            m = a.mean(0)
            for j, k in enumerate(
                (
                    "G",
                    "frozen_knot_headroom",
                    "best_knot_headroom",
                    "frozen_knot_residual",
                    "best_knot_residual",
                    "frozen_5feature_gain",
                )
            ):
                near(expected[k]["mean"], m[j])
                near(expected[k]["ci95"], np.quantile(bs[:, j], [0.025, 0.975]))
            for j, k in [(1, "frozen_knot_share_of_G"), (2, "best_knot_share_of_G")]:
                near(expected[k]["mean"], m[j] / m[0])
                near(expected[k]["ci95"], np.quantile(bs[:, j] / bs[:, 0], [0.025, 0.975]))
        for s in ("Cond-Temp", "Cond-Monotone"):
            field = "tv_cond_temp" if s == "Cond-Temp" else "tv_cond_monotone"
            err = max(abs(r[field] - old[r["index"], r["position"]][s]) for r in data)
            errors[s] = err
        assert all(x == 0 for x in errors.values()), (fam, errors)
        # Each prediction uses a fold assignment shared by all eight positions of a prompt.
        assert all(
            len({r["probe_fold"] for r in data if r["index"] == i}) == 1
            for i in {r["index"] for r in data}
        )
        target_labels = np.log1p(
            np.clip([[float(r["frozen_knot"][k]) for k in ("a1", "a2")] for r in data], 0, 8)
        )
        predicted = np.log1p([r["probe_slopes"] for r in data])
        r2 = 1 - ((target_labels - predicted) ** 2).sum(0) / (
            (target_labels - target_labels.mean(0)) ** 2
        ).sum(0)
        near(r2, v["probe"]["oof_R2_log_slopes"])
        if fam in ("qwen3_cross", "kivi3"):
            wiki = [r for r in data if r["domain"] == "wikitext"]
            audit = read(OUT / "ood_clamped_ablation.json")[fam]
            for method in wiki[0]["transfer"]:
                x = np.array(
                    [
                        np.mean([r["transfer"][method] for r in wiki if r["index"] == i])
                        for i in sorted({r["index"] for r in wiki})
                    ]
                )
                assert len(x) == 40
                ix = np.random.default_rng(42).integers(40, size=(10000, 40))
                near(audit["methods"][method]["mean"], x.mean())
                near(audit["methods"][method]["ci95"], np.quantile(x[ix].mean(1), [0.025, 0.975]))
        checks[fam] = dict(
            rows=len(data),
            exact_frozen_tv_replay=v["exact_frozen_tv_replays"],
            max_archived_fit_error=errors,
        )
    group = read(OUT / "bf16_kernel_audit.json")
    actual = defaultdict(list)
    kernel = list((OUT / "rows/kernel").glob("*.json"))
    assert len(kernel) == 64
    for file in kernel:
        rr = read(file)
        assert len(rr["continuation"]) == 12
        for r in rr["rows"]:
            actual[r["T"], r["domain"], r["block_len"], r["rollback"], r["head_dtype"]].append(r["tv"])
    for r in group["groups"]:
        x = actual[r["T"], r["domain"], r["block_len"], r["rollback"], r["head_dtype"]]
        near(
            [r[k] for k in ("mean", "median", "p95", "p99", "max")],
            [np.mean(x), np.median(x), np.quantile(x, 0.95), np.quantile(x, 0.99), max(x)],
        )
        assert len(x) == r["positions"]
    assert len(group["groups"]) == len(actual) == 56
    checks["kernel"] = dict(prompts=64, groups=len(actual), tv_records=sum(map(len, actual.values())))
    lp = read(OUT / "native_fp32_lp.json")
    samples = torch.load(OUT / "native_fp32_head_samples.pt", weights_only=True, map_location="cpu")
    assert len(samples) == len(lp["rows"]) == 5
    for s, r in zip(samples, lp["rows"]):
        assert (
            s["draft"].dtype == torch.float32
            and len(np.unique(s["draft"].numpy())) == r["distinct_scores"]
        )
        if r["lp"]["status"] == 0:
            near(r["lp"]["seconds"] / r["direct_e2e_seconds"], r["paired_e2e_speedup"])
            near(r["lp"]["solve_seconds"] / r["direct_solve_seconds"], r["paired_solver_speedup"])
    checks["native_lp_samples"] = len(samples)
    # Re-evaluate every stored winning slope pair for the eight independent retained prompt tensors.
    retained = []
    for fam in canonical["families"]:
        record = {(r["index"], r["position"]): r for r in rows(OUT / "rows" / f"headroom_{fam}.jsonl")}
        for file in (ROOT / "results/audit_shards" / fam).glob("*.pt"):
            sh = torch.load(file, weights_only=True, map_location="cpu")
            errs = []
            for j in range(8):
                rr = record[int(file.stem), 8 * j + 7]
                z = sh["draft"][j].double().numpy()
                b = sh["target"][j].double().numpy()
                target = softmax(b)
                box = target_box(b, z)
                dist = z.max() - z
                if fam == "qwen3_cross" and int(file.stem) == 265 and rr["position"] == 47:
                    old_q = softmax(-0.25 * np.minimum(dist, 2.0) - 4.0 * np.maximum(0.0, dist - 2.0))
                    checks["reviewer_witness"] = dict(
                        family=fam,
                        index=265,
                        position=47,
                        original_slopes=[0.25, 4.0],
                        original_tv=float(0.5 * np.abs(target - old_q).sum()),
                        original_outward_upper=achieved_upper(box, z, 0.25, 4.0, 2.0),
                        scalar_enclosure=rr["outward_scalar"],
                        achieved=rr["frozen_knot"],
                    )
                for k in ("frozen_knot", "best_knot"):
                    f = rr[k]
                    a, v, c = float(f["a1"]), float(f["a2"]), f["knot"]
                    q = (
                        softmax(-a * np.minimum(dist, c) - v * np.maximum(0, dist - c))
                        if np.isfinite(a)
                        else (dist == 0) / (dist == 0).sum()
                    )
                    errs.append(abs(0.5 * np.abs(target - q).sum() - f["tv"]))
                    uu = achieved_upper(box, z, a, v, c)
                    assert uu + 1e-12 >= f["tv"]
            assert max(errs) < 1e-10, (fam, file, max(errs))
            retained.append(dict(family=fam, index=int(file.stem), max_replay_error=float(max(errs))))
    checks["retained_witness_replays"] = retained
    (OUT / "verification.json").write_text(json.dumps(checks, indent=2) + "\n")


if __name__ == "__main__":
    run()
