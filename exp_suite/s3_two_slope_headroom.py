"""S3-1: target-informed feasible witnesses; compare with unchanged Stage B fits."""

import argparse
import gc
import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch
from torch.nn import functional as F

from calibration import standardize, warp
from experiment_common import models, encode, features, prompt_bank, write_json
from layercake import solve_tie_floor, cert_global_temp
from m2_capture_and_decompose import capture_prompt
from validated_cert import target_box, temperature, achieved_upper, floor_box, decimal_witness_interval

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results"
FAMILIES = ("qwen3_cross", "llama3_cross", "nf4", "kivi3")
KNOTS = (1.0, 2.0, 4.0, 8.0)
GRID = (0.0, 0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
SCALES = (
    1.0,
    0.5,
    0.25,
    0.125,
    0.0625,
    0.03125,
    0.015625,
    0.0078125,
    0.00390625,
    0.001953125,
    0.0009765625,
)


def read(p):
    return json.loads(p.read_text())


def lines(p):
    with p.open() as src:
        return list(map(json.loads, src))


def dump_lines(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
    tmp.replace(p)


def external(x):
    return "infinity" if math.isinf(x) else float(x)


def number(x):
    return float(x)


def loss(p, logits):
    return 0.5 * (p - logits.softmax(-1)).abs().sum(-1)


def search(p, d, beta, scalar, c, trained, mesh, directions):
    x = d.clamp_max(c)
    y = (d - c).clamp_min(0)

    def evaluate(points):
        scores = []
        for ab in points.split(32):
            logits = -ab[:, :1] * x - ab[:, 1:] * y
            scores.append(loss(p, logits))
        return torch.cat(scores)

    seeds = [mesh]
    if math.isfinite(beta):
        seeds.append(mesh.new_tensor([[min(8.0, beta)] * 2]))
    if max(trained) <= 8:
        seeds.append(mesh.new_tensor([trained]))
    pts = torch.cat(seeds)
    v = evaluate(pts)
    k = v.argmin()
    best = v[k]
    ab = pts[k]
    for step in SCALES:
        for _ in range(2):
            pts = (ab + step * directions).clamp(0, 8)
            v = evaluate(pts)
            k = v.argmin()
            if v[k] >= best:
                break
            ab, best = pts[k], v[k]
    if best.item() >= scalar:
        return dict(tv=scalar, a1=external(beta), a2=external(beta), knot=c, scalar_fallback=True)
    a, b = ab.tolist()
    return dict(tv=float(best), a1=a, a2=b, knot=c, scalar_fallback=False)


def logits_for(z, phi, spec):
    device = z.device
    theta = torch.tensor(spec["theta"], device=device, dtype=torch.float32)
    x = standardize(
        phi,
        torch.tensor(spec["feature_mean"], device=device),
        torch.tensor(spec["feature_scale"], device=device),
    )
    return warp(z, x, spec["method"], theta, spec["knot"], spec["T"]), x, theta


def trained_slopes(x, theta):
    return torch.stack([F.softplus((x * w[:5]).sum(-1) + w[5]) for w in theta], -1)


def family_run(fam, out, work, bank, fill, excluded):
    folder = out / "rows/search" / fam
    folder.mkdir(parents=True, exist_ok=True)
    cache = work / fam
    cache.mkdir(parents=True, exist_ok=True)
    target, draft, tok = models(fam)
    fits = read(BASE / fam / "fits/1.0/frozen.json")
    old = {(r["index"], r["position"]): r for r in lines(BASE / fam / "fits/1.0/test_positions.jsonl")}
    cstar = float(fits["Cond-Monotone"]["knot"])
    selected = [r for r in bank if r["split"] == "test"]
    assert len(selected) == 120
    sampleids = {selected[j]["index"]: j for j in (0, 1, 2, 3, 4)}
    mesh = torch.cartesian_prod(*[torch.tensor(GRID, device="cuda", dtype=torch.double)] * 2)
    directions = torch.cartesian_prod(
        *[torch.tensor([-1.0, 0.0, 1.0], device="cuda", dtype=torch.double)] * 2
    )
    if fam in ("qwen3_cross", "kivi3"):
        trspec = read(BASE / fam / "fits/1.0/transfer_wikitext/frozen.json")
        ood = read(BASE / "stage3/ood_breakdown.json")[fam + "/wikitext"]
        trscores = {
            (r["index"], r["position"]): r
            for r in lines(BASE / fam / "fits/1.0/transfer_wikitext/test_positions.jsonl")
        }
    for i, row in enumerate(selected):
        index = row["index"]
        path = folder / f"{index:04d}.jsonl"
        pt = cache / f"{index:04d}.pt"
        if pt.exists() and path.exists():
            continue
        ids = encode(row, tok, fill, fam == "kivi3")
        native = fam == "qwen3_cross" and index in sampleids
        original = [r for r in lines(BASE / fam / "shards" / path.name) if r["T"] == 1.0]
        assert all(
            r["id"] == row["id"] and r["context_tokens"] == len(ids) and r["seed"] == 42 + index
            for r in original
        )
        if pt.exists():
            sh = torch.load(pt, weights_only=True, map_location="cpu")
        else:
            sh = capture_prompt(target, draft, ids, fam, 42 + index, 0 if native else None)
            tmp = pt.with_suffix(".pt.tmp")
            torch.save(sh, tmp)
            tmp.replace(pt)
        if native:
            a = sh["audit"]
            assert a["position"] == 7 and a["draft_fp32"].dtype == torch.float32
            fp = out / "native_parts"
            fp.mkdir(exist_ok=True)
            torch.save(
                dict(
                    index=index,
                    id=row["id"],
                    position=7,
                    draft=a["draft_fp32"],
                    target=sh["target"][0],
                    h_draft=a["h_draft"],
                    draft_revision=draft.config._commit_hash,
                ),
                fp / pt.name,
            )
        retained = BASE / "audit_shards" / fam / pt.name
        identical = None
        if retained.exists():
            saved = torch.load(retained, weights_only=True, map_location="cpu")
            identical = (
                all(torch.equal(saved[k], sh[k]) for k in ("target", "draft"))
                and sh["continuation"] == saved["continuation"]
            )
        z = sh["draft"].float().cuda()
        tgt = sh["target"].float().cuda()
        phi = torch.tensor([r["features"] for r in original], device="cuda", dtype=torch.float32)
        current_phi = torch.cat([features(v[None, :]) for v in sh["draft"]]).cuda()
        pf = tgt.softmax(-1)
        fitted = {}
        for method in ("Cond-Temp", "Cond-Monotone"):
            warped, px, theta = logits_for(z, phi, fits[method])
            fitted[method] = loss(pf, warped).tolist()
            if method == "Cond-Monotone":
                initial = trained_slopes(px, theta).tolist()
        trans = {}
        if fam in ("qwen3_cross", "kivi3") and row["domain"] == "wikitext":
            for method in ("Raw", "Global-Temp", "Cond-Temp", "Cond-Monotone"):
                warped, px, theta = logits_for(z, phi, trspec[method])
                trans[method] = loss(pf, warped).tolist()
                if method.startswith("Cond"):
                    pred = torch.stack([(px * w[:5]).sum(-1) + w[5] for w in theta], -1)
                    lo = z.new_tensor(ood[method]["preactivation_train_min"])
                    hi = z.new_tensor(ood[method]["preactivation_train_max"])
                    slopes = F.softplus(pred.clamp(lo, hi))
                    dist = z.amax(-1, keepdim=True) - z
                    w = -dist * slopes[:, :1]
                    if method == "Cond-Monotone":
                        w = w - (dist - trspec[method]["knot"]).clamp_min(0) * (
                            slopes[:, 1:] - slopes[:, :1]
                        )
                    trans[method + "_clamped"] = loss(pf, w).tolist()
        records = []
        for j, archive in enumerate(original):
            b = tgt[j].double()
            dft = z[j].double()
            p = b.softmax(-1)
            d = dft.max() - dft
            p_cpu = softmax(sh["target"][j].double().numpy())
            zz = sh["draft"][j].double().numpy()
            order = np.argsort(-zz, kind="stable")
            adm = np.r_[np.diff(zz[order]) != 0, True]
            floor = solve_tie_floor(p_cpu[order], np.ones(len(zz), int), adm)["P"]
            fast = cert_global_temp(p_cpu, zz, beta_init=1.0)
            beta = fast["beta_hat"]
            scalar = (
                float(loss(p, -beta * d))
                if np.isfinite(beta)
                else float((p[d > 0]).sum() + (p[d == 0] - 1 / int((d == 0).sum())).clamp_min(0).sum())
            )
            found = [search(p, d, beta, scalar, c, initial[j], mesh, directions) for c in KNOTS]
            fixed = next(f for f in found if f["knot"] == cstar)
            best = min(found, key=lambda f: f["tv"])
            prev = old[index, 8 * j + 7]
            r = dict(
                family=fam,
                index=index,
                source_id=row["id"],
                domain=row["domain"],
                position=8 * j + 7,
                pilot_reused=index in excluded,
                seed=42 + index,
                features=archive["features"],
                raw_tv=float(loss(p, -d)),
                d_temp=scalar,
                fast_solver_lb=fast["lb"],
                fast_solver_ub=fast["ub"],
                beta_hat=external(beta),
                d_tie=floor,
                tv_cond_temp=fitted["Cond-Temp"][j],
                tv_cond_monotone=fitted["Cond-Monotone"][j],
                archive_raw_tv=archive["raw_tv"],
                archive_temp_ub=archive["d_temp"]["ub"],
                archive_floor=archive["d_tie"]["P"],
                archive_cond_temp=prev["Cond-Temp"],
                archive_cond_monotone=prev["Cond-Monotone"],
                recomputed_feature_max_error=float((phi[j] - current_phi[j]).abs().max()),
                retained_tensor_identical=identical,
                frozen_knot=fixed,
                best_knot=best,
                all_knots=found,
            )
            assert best["tv"] <= fixed["tv"] <= scalar
            if trans:
                r["transfer"] = {k: v[j] for k, v in trans.items()}
                r["transfer_archived"] = {
                    k: trscores[index, r["position"]][k]
                    for k in ("Raw", "Global-Temp", "Cond-Temp", "Cond-Monotone")
                }
            records.append(r)
        dump_lines(path, records)
        if i % 10 == 9:
            print(fam, i + 1, "/120", flush=True)
    assert len(list(folder.glob("*.jsonl"))) == 120


def rigorous_prompt(arg):
    fam, output, spool, idx = arg
    path = output / "rows/search" / fam / f"{idx:04d}.jsonl"
    saved = torch.load(spool / fam / f"{idx:04d}.pt", weights_only=True, map_location="cpu")
    rows = lines(path)
    for j, r in enumerate(rows):
        z = saved["draft"][j].double().numpy()
        b = saved["target"][j].double().numpy()
        p = softmax(b)
        box = target_box(b, z)
        cert = temperature(box, z, p, number(r["beta_hat"]), 9.95e-8)
        order = np.argsort(-z, kind="stable")
        adm = np.r_[np.diff(z[order]) != 0, True]
        floor = floor_box(p[order], box[0][order], box[1][order], np.ones(len(z), int), adm)
        r["outward_scalar"] = [cert["lb"], cert["ub"]]
        r["outward_floor"] = [floor["lb"], floor["ub"]]
        for field in ("frozen_knot", "best_knot"):
            f = r[field]
            ub = achieved_upper(box, z, number(f["a1"]), number(f["a2"]), f["knot"])
            f["outward_achieved_upper"] = ub
            f["certified_achieved_headroom_lower"] = math.nextafter(cert["lb"] - ub, -math.inf)
            f["certified_class_headroom_lower"] = max(0.0, f["certified_achieved_headroom_lower"])
            assert np.isfinite(f["tv"]) and 0 <= ub <= 1
    dest = output / "rows/certified" / fam / path.name
    dump_lines(dest, rows)
    return str(dest)


def probe(rows, work):
    clusters = sorted({r["index"] for r in rows})
    rng = np.random.default_rng(711)
    fold = {}
    for dom in sorted({r["domain"] for r in rows}):
        ids = sorted({r["index"] for r in rows if r["domain"] == dom})
        for j, i in enumerate(rng.permutation(ids)):
            fold[int(i)] = j % 5
    x = np.array([r["features"][1:] for r in rows])
    y = np.log1p(np.clip([[number(r["frozen_knot"][k]) for k in ("a1", "a2")] for r in rows], 0, 8))
    folds = np.array([fold[r["index"]] for r in rows])
    pred = np.empty_like(y)
    for i in range(5):
        tr = folds != i
        m = x[tr].mean(0)
        s = x[tr].std(0)
        s[s == 0] = 1
        design = np.c_[np.ones(len(x)), (x - m) / s]
        reg = np.diag([0.0, 1.0, 1.0, 1.0, 1.0]) * 1e-3 * tr.sum()
        w = np.linalg.solve(design[tr].T @ design[tr] + reg, design[tr].T @ y[tr])
        pred[~tr] = np.clip(design[~tr] @ w, 0, np.log(9.0))
    assert len(clusters) == 120
    angles = np.expm1(pred)
    for r, ab, f in zip(rows, angles, folds):
        r["probe_slopes"] = ab.tolist()
        r["probe_fold"] = int(f)
    for i in clusters:
        group = [r for r in rows if r["index"] == i]
        sh = torch.load(work / group[0]["family"] / f"{i:04d}.pt", weights_only=True, map_location="cpu")
        dft = sh["draft"].cuda().double()
        p = sh["target"].cuda().double().softmax(-1)
        d = dft.amax(-1, keepdim=True) - dft
        c = group[0]["frozen_knot"]["knot"]
        ab = d.new_tensor([r["probe_slopes"] for r in group])
        v = loss(p, -d.clamp_max(c) * ab[:, :1] - (d - c).clamp_min(0) * ab[:, 1:]).tolist()
        for r, score in zip(group, v):
            r["tv_oof_slope_probe"] = score
    den = ((y - y.mean(0)) ** 2).sum(0)
    return dict(
        folds=5,
        split_unit="prompt, stratified by domain",
        ridge=1e-3,
        label="log1p achieved slope clipped to [0,8]; infinity maps to 8",
        oof_R2_log_slopes=(1 - ((y - pred) ** 2).sum(0) / den).tolist(),
        slope_label_quantiles=np.quantile(np.expm1(y), [0, 0.25, 0.5, 0.75, 1], axis=0).tolist(),
        infinite_diagonal_witnesses=sum(r["frozen_knot"]["a1"] == "infinity" for r in rows),
    )


def aggregate(rows):
    names = [
        "G",
        "frozen_knot_headroom",
        "best_knot_headroom",
        "frozen_knot_residual",
        "best_knot_residual",
        "frozen_5feature_gain",
        "certified_frozen_class_headroom_lower",
        "certified_best_class_headroom_lower",
        "conditional_temp",
        "conditional_monotone",
        "oof_slope_probe_tv",
        "signed_frozen_achieved_lower",
        "signed_best_achieved_lower",
        "probe_tv_minus_frozen_monotone",
    ]
    by = {}
    for label in ("all", "pilot_excluded"):
        subset = [r for r in rows if label == "all" or not r["pilot_reused"]]
        arrays = []
        for i in sorted({r["index"] for r in subset}):
            g = [r for r in subset if r["index"] == i]
            assert len(g) == 8
            v = []
            for r in g:
                t = r["d_temp"]
                l = r["d_tie"]
                f = r["frozen_knot"]
                b = r["best_knot"]
                v.append(
                    [
                        t - l,
                        t - f["tv"],
                        t - b["tv"],
                        f["tv"] - l,
                        b["tv"] - l,
                        r["tv_cond_temp"] - r["tv_cond_monotone"],
                        f["certified_class_headroom_lower"],
                        b["certified_class_headroom_lower"],
                        r["tv_cond_temp"],
                        r["tv_cond_monotone"],
                        r["tv_oof_slope_probe"],
                        f["certified_achieved_headroom_lower"],
                        b["certified_achieved_headroom_lower"],
                        r["tv_oof_slope_probe"] - r["tv_cond_monotone"],
                    ]
                )
            arrays.append(np.mean(v, axis=0))
        x = np.array(arrays)
        draw = np.random.default_rng(42).integers(len(x), size=(10000, len(x)))
        m = x.mean(0)
        s = x[draw].mean(1)
        lo, hi = np.quantile(s, [0.025, 0.975], axis=0)
        by[label] = dict(
            prompts=len(x),
            positions=len(subset),
            metrics={k: dict(mean=a, ci95=[b, c]) for k, a, b, c in zip(names, m, lo, hi)},
        )
        for j, k in [(1, "frozen_knot_share_of_G"), (2, "best_knot_share_of_G")]:
            by[label]["metrics"][k] = dict(
                mean=m[j] / m[0], ci95=np.quantile(s[:, j] / s[:, 0], [0.025, 0.975]).tolist()
            )
    return by


def replay_frozen32(rows, work):
    from types import SimpleNamespace
    from m3_learnability import score

    family = rows[0]["family"]
    ids = sorted({r["index"] for r in rows})
    assert [(r["index"], r["position"]) for r in rows] == [(i, j) for i in ids for j in range(7, 64, 8)]
    target = []
    draft = []
    for i in ids:
        sh = torch.load(work / family / f"{i:04d}.pt", weights_only=True, map_location="cpu")
        target.append(sh["target"])
        draft.append(sh["draft"])
    data = SimpleNamespace(b=torch.cat(target).cuda(), z=torch.cat(draft).cuda())
    original = torch.tensor([r["features"] for r in rows], device="cuda", dtype=torch.float32)
    fits = read(BASE / family / "fits/1.0/frozen.json")

    def design(spec):
        return standardize(
            original,
            original.new_tensor(spec["feature_mean"]),
            original.new_tensor(spec["feature_scale"]),
        )

    ix = torch.arange(len(rows), device="cuda")
    for method, field in [("Cond-Temp", "tv_cond_temp"), ("Cond-Monotone", "tv_cond_monotone")]:
        spec = fits[method]
        theta = original.new_tensor(spec["theta"])
        scores = score(data, ix, design(spec), method, theta, spec["knot"], 1.0).tolist()
        for r, v in zip(rows, scores):
            r[field + "_eight_row_batch"] = r[field]
            r[field] = v
    if family not in ("qwen3_cross", "kivi3"):
        return
    tr = read(BASE / family / "fits/1.0/transfer_wikitext/frozen.json")
    oods = read(BASE / "stage3/ood_breakdown.json")[family + "/wikitext"]
    inds = [j for j, r in enumerate(rows) if r["domain"] == "wikitext"]
    ix = ix[inds]
    for method in ("Raw", "Global-Temp", "Cond-Temp", "Cond-Monotone"):
        spec = tr[method]
        theta = original.new_tensor(spec["theta"])
        phi = design(spec)
        for j, v in zip(inds, score(data, ix, phi, method, theta, spec["knot"], 1.0).tolist()):
            rows[j]["transfer"][method] = v
        if not method.startswith("Cond"):
            continue
        lo = phi.new_tensor(oods[method]["preactivation_train_min"])
        hi = phi.new_tensor(oods[method]["preactivation_train_max"])
        for indices in ix.split(32):
            z = data.z[indices].float()
            d = z.amax(-1, keepdim=True) - z
            eta = torch.stack([(phi[indices] * w[:5]).sum(-1) + w[5] for w in theta], -1)
            a = F.softplus(eta.clamp(lo, hi))
            v = -d * a[:, :1]
            if method == "Cond-Monotone":
                v = v - (d - spec["knot"]).clamp_min(0) * (a[:, 1:] - a[:, :1])
            tv = loss(data.b[indices].float().softmax(-1), v)
            for j, x in zip(indices.tolist(), tv.tolist()):
                rows[j]["transfer"][method + "_clamped"] = x


def summarize(out, work):
    families = {}
    ood = {}
    for fam in FAMILIES:
        rows = [r for f in sorted((out / "rows/certified" / fam).glob("*.jsonl")) for r in lines(f)]
        assert len(rows) == 960
        replay_frozen32(rows, work)
        cv = probe(rows, work)
        by = aggregate(rows)
        err = {
            k: max(abs(r[a] - r[b]) for r in rows)
            for k, a, b in [
                ("raw", "raw_tv", "archive_raw_tv"),
                ("floor", "d_tie", "archive_floor"),
                ("conditional_temp", "tv_cond_temp", "archive_cond_temp"),
                ("conditional_monotone", "tv_cond_monotone", "archive_cond_monotone"),
            ]
        }
        for r in rows:
            r.update(
                d_2slope_frozen_knot_ach=r["frozen_knot"]["tv"],
                d_2slope_best_knot_ach=r["best_knot"]["tv"],
            )
        floating_excess = []
        for r in rows:
            for name in ("frozen_knot", "best_knot"):
                f = r[name]
                upper = f["outward_achieved_upper"]
                if f["tv"] <= upper:
                    continue
                sh = torch.load(
                    work / fam / f"{r['index']:04d}.pt", weights_only=True, map_location="cpu"
                )
                j = r["position"] // 8
                l, h = decimal_witness_interval(
                    sh["target"][j].double().numpy(),
                    sh["draft"][j].double().numpy(),
                    number(f["a1"]),
                    number(f["a2"]),
                    f["knot"],
                )
                # The enclosure concerns the exact score law; CUDA objective evaluations have their own rounding.
                assert h <= upper, (fam, r["index"], r["position"], name, l, h, upper)
                f["independent_decimal_tv"] = [l, h]
                floating_excess.append(f["tv"] - upper)
        cold_repairs = []
        for r in rows:
            if r["archive_temp_ub"] == 0:
                sh = torch.load(
                    work / fam / f"{r['index']:04d}.pt", weights_only=True, map_location="cpu"
                )
                j = r["position"] // 8
                box = target_box(sh["target"][j].double().numpy(), sh["draft"][j].double().numpy())
                cold_repairs.append(
                    dict(
                        index=r["index"],
                        position=r["position"],
                        old_upper=0.0,
                        corrected_fast_upper=r["fast_solver_ub"],
                        cold_lo=box[2],
                        cold_hi=box[3],
                        global_outward_interval=r["outward_scalar"],
                    )
                )
        finite_slopes = {}
        for field in ("frozen_knot", "best_knot"):
            finite_slopes[field] = {}
            for key in ("a1", "a2"):
                arr = np.array([number(r[field][key]) for r in rows])
                finite_slopes[field][key] = dict(
                    infinite_count=int(np.isinf(arr).sum()),
                    finite_min_q25_median_q75_max=np.quantile(
                        arr[np.isfinite(arr)], [0, 0.25, 0.5, 0.75, 1]
                    ).tolist(),
                )
        families[fam] = dict(
            summary=by,
            repaired_archived_zero_examples=cold_repairs,
            gpu_evaluations_above_mathematical_upper=len(floating_excess),
            largest_gpu_objective_excess=max(floating_excess, default=0.0),
            maximum_recapture_feature_difference=max(r["recomputed_feature_max_error"] for r in rows),
            raw_slope_distributions=finite_slopes,
            probe=cv,
            archive_max_abs_errors=err,
            exact_frozen_tv_replays={
                method: sum(r[key] == r[ref] for r in rows)
                for method, key, ref in [
                    ("Cond-Temp", "tv_cond_temp", "archive_cond_temp"),
                    ("Cond-Monotone", "tv_cond_monotone", "archive_cond_monotone"),
                ]
            },
            strict_improvement_certified_counts={
                field: sum(r[field]["certified_achieved_headroom_lower"] > 0 for r in rows)
                for field in ("frozen_knot", "best_knot")
            },
            scalar_fallback_counts={
                field: sum(r[field]["scalar_fallback"] for r in rows)
                for field in ("frozen_knot", "best_knot")
            },
            archived_zero_temp_upper_count=sum(r["archive_temp_ub"] == 0 for r in rows),
            corrected_zero_temp_upper_count=sum(r["fast_solver_ub"] == 0 for r in rows),
            rows_with_raw_difference_gt_1e_7=sum(
                abs(r["raw_tv"] - r["archive_raw_tv"]) > 1e-7 for r in rows
            ),
            retained_tensor_checks=[
                dict(
                    index=i,
                    identical=all(r["retained_tensor_identical"] for r in rows if r["index"] == i),
                )
                for i in sorted({r["index"] for r in rows if r["retained_tensor_identical"] is not None})
            ],
            maximum_outward_temperature_width=max(
                r["outward_scalar"][1] - r["outward_scalar"][0] for r in rows
            ),
        )
        if fam in ("qwen3_cross", "kivi3"):
            g = [r for r in rows if "transfer" in r]
            assert len(g) == 320
            keys = g[0]["transfer"].keys()
            ids = sorted({r["index"] for r in g})
            x = np.array(
                [[np.mean([r["transfer"][k] for r in g if r["index"] == i]) for k in keys] for i in ids]
            )
            draw = np.random.default_rng(42).integers(len(ids), size=(10000, len(ids)))
            s = x[draw].mean(1)

            def stat(v, sm):
                return dict(mean=float(v), ci95=np.quantile(sm, [0.025, 0.975]).tolist())

            ood[fam] = dict(
                n=320,
                prompts=40,
                training_bounds="per-slope min/max preactivation on both non-Wiki training domains",
                methods={k: stat(x[:, j].mean(), s[:, j]) for j, k in enumerate(keys)},
                paired_clamped_minus_unregularized={},
            )
            for k in ("Cond-Temp", "Cond-Monotone"):
                j = list(keys).index(k)
                jj = list(keys).index(k + "_clamped")
                ood[fam]["paired_clamped_minus_unregularized"][k] = stat(
                    np.mean(x[:, jj] - x[:, j]), s[:, jj] - s[:, j]
                )
            ood[fam]["archive_max_abs_errors"] = {
                k: max(abs(r["transfer"][k] - r["transfer_archived"][k]) for r in g)
                for k in g[0]["transfer_archived"]
            }
        dump_lines(out / "rows" / f"headroom_{fam}.jsonl", rows)
    samples = [
        torch.load(f, weights_only=True, map_location="cpu")
        for f in sorted((out / "native_parts").glob("*.pt"))
    ]
    assert len(samples) == 5 and all(s["draft"].numel() == 151936 for s in samples)
    torch.save(samples, out / "native_fp32_head_samples.pt")
    write_json(
        out / "two_slope_headroom.json",
        dict(
            families=families,
            T=1.0,
            grid=GRID,
            knots=KNOTS,
            local_steps=SCALES,
            label="Achieved target-informed TV with a scalar witness fallback; no claim of global two-slope optimality.",
        ),
    )
    write_json(out / "ood_clamped_ablation.json", ood)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["capture", "certify", "summarize"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.phase == "capture":
        bank, fill = prompt_bank()
        excluded = {
            m["index"]
            for m in read(BASE / "stage3/pilot_sensitivity.json")["matches"]
            if m["split"] == "test"
        }
        for fam in FAMILIES:
            with torch.inference_mode():
                family_run(fam, args.out, args.work, bank, fill, excluded)
            gc.collect()
            torch.cuda.empty_cache()
    elif args.phase == "certify":
        jobs = [
            (f, args.out, args.work, int(p.stem))
            for f in FAMILIES
            for p in sorted((args.out / "rows/search" / f).glob("*.jsonl"))
            if not (args.out / "rows/certified" / f / p.name).exists()
        ]
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
            for i, _ in enumerate(pool.map(rigorous_prompt, jobs), 1):
                if i % 20 == 0:
                    print("outward search receipts", i, "/", len(jobs), flush=True)
    else:
        summarize(args.out, args.work)
