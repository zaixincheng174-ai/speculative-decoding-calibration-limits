"""Stage A. Use --out on Pod-local storage; --family all covers five named conditions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

from experiment_common import (
    DOMAINS,
    PAIRS,
    encode,
    features,
    feed,
    models,
    new_cache,
    probability,
    prompt_bank,
    sample,
    write_json,
)
from layercake import cert_global_temp, solve_tie_floor, solve_topk_certs


def ranks(p, z, full=True):
    idx = np.argsort(-z, kind="stable")
    pp = p[idx]
    zz = z[idx]
    adm = np.r_[zz[:-1] != zz[1:], True]
    w = np.ones(len(z), np.int32)
    fit = solve_tie_floor(pp, w, adm)
    iso = solve_tie_floor(pp, w, w)["P"]
    ends = np.flatnonzero(adm) + 1
    size = np.diff(np.r_[0, ends])
    ties = np.repeat(size > 1, size)
    result = dict(
        d_tie={k: v for k, v in fit.items() if k != "r"},
        d_iso_id=iso,
        nonsingleton_block_fraction=float(np.mean(size > 1)),
        nonsingleton_token_fraction=float(ties.mean()),
        target_mass_in_nonsingletons=float(pp[ties].sum()),
        tie_penalty=float(fit["P"] - iso),
    )
    best = np.lexsort((-p, -z))
    result["d_iso_best"] = solve_tie_floor(p[best], w, w)["P"]
    result["tie_penalty_best"] = float(fit["P"] - result["d_iso_best"])
    if full:
        certs = {}
        for k in (16, 64, 256, 1024):
            end = int(ends[np.searchsorted(ends, min(k, len(p)))])
            bound = (
                solve_topk_certs(pp[:end], w[:end], adm[:end], pp[end:].sum(), len(p))
                if end < len(p)
                else dict(L_K=fit["P"], U_K_star=fit["P"], U_K_tri=fit["P"], us=0)
            )
            assert bound["L_K"] - 1e-9 <= fit["P"] <= bound["U_K_star"] + 1e-9 <= bound["U_K_tri"] + 2e-9
            certs[str(k)] = dict(K_actual=end, **bound)
        result["topk"] = certs
    return result


def decompose(target, draft, T):
    p = softmax(target / T)
    c = cert_global_temp(p, draft, beta_init=1.0 / T)
    if np.isinf(c["beta_hat"]):
        c["beta_hat"] = "infinity"
    res = ranks(p, draft)
    raw = c["incumbent_tv"]
    floor = res["d_tie"]["P"]
    if not floor <= c["ub"] + 1e-9 or not c["ub"] <= raw:
        raise ArithmeticError("oracle nesting")
    return dict(
        raw_tv=raw,
        d_temp=c,
        greedy_tv=float(1 - p[np.argmax(draft)]),
        temperature_recoverable=raw - c["ub"],
        nonlinear_gap=c["ub"] - floor,
        **res,
    )


@torch.inference_mode()
def capture_prompt(target, draft, ids, family, seed, audit_position):
    device = next(target.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    x = torch.tensor([ids], device=device)
    bc, dc = new_cache(target), new_cache(draft, family)
    b, hb = feed(target, bc, x)
    d, hd = feed(draft, dc, x)
    kivi = family in ("kivi3", "kivi4")
    prefill_coverage = dc.coverage() if kivi else None
    coverage = []
    bs = []
    ds = []
    rolled = []
    audit = None
    for t in range(64):
        if t % 8 == 7:
            if kivi:
                coverage.append(dc.coverage())
            bs.append(b[0, -1].to(torch.bfloat16).cpu())
            ds.append(d[0, -1].to(torch.bfloat16).cpu())
            if t // 8 == audit_position:
                # Disable TF32 for the FP32 head comparison (also set once in main).
                b32 = (
                    torch.nn.functional.linear(hb.float(), target.lm_head.weight.float()).flatten().cpu()
                )
                d32 = (
                    torch.nn.functional.linear(hd.float(), draft.lm_head.weight.float()).flatten().cpu()
                )
                audit = dict(
                    position=t, h_target=hb.cpu(), h_draft=hd.cpu(), target_fp32=b32, draft_fp32=d32
                )
        x = sample(probability(b[:, -1], 1.0), generator)
        rolled.append(x.item())
        if t < 63:
            b, hb = feed(target, bc, x)
            d, hd = feed(draft, dc, x)
    return dict(
        target=torch.stack(bs),
        draft=torch.stack(ds),
        prompt_ids=ids,
        continuation=rolled,
        audit=audit,
        kivi_prefill=prefill_coverage,
        kivi_positions=coverage,
    )


def analyze(shard, meta, temperatures):
    rows = []
    audit = shard["audit"]
    for j, (bt, dt) in enumerate(zip(shard["target"], shard["draft"])):
        b = bt.double().numpy()
        d = dt.double().numpy()
        step = 8 * j + 7
        feat = features(dt[None, :])[0].tolist()
        for T in temperatures:
            row = dict(**meta, T=T, position=step, features=feat, **decompose(b, d, T))
            if shard.get("kivi_prefill"):
                row.update(kivi_prefill=shard["kivi_prefill"], kivi_coverage=shard["kivi_positions"][j])
            if audit and audit["position"] == step and T == 1:
                d32 = audit["draft_fp32"].double().numpy()
                b32 = audit["target_fp32"].double().numpy()
                row["precision_audit"] = dict(
                    bf16_target_fp32_draft=ranks(softmax(b), d32, False),
                    fp32_target_fp32_draft=ranks(softmax(b32), d32, False),
                )
            rows.append(row)
    return rows


def summarize(rows):
    out = {}
    for T in sorted({r["T"] for r in rows}):
        subset = [r for r in rows if r["T"] == T]
        for group in ["all", "test", *DOMAINS]:
            s = [r for r in subset if group == "all" or group in (r["split"], r["domain"])]
            clusters = {}
            for r in s:
                clusters.setdefault(r["index"], []).append(
                    [
                        r[k]
                        for k in ("temperature_recoverable", "nonlinear_gap", "tie_penalty", "d_iso_id")
                    ]
                )
            means = np.array([np.mean(v, axis=0) for v in clusters.values()])
            rng = np.random.default_rng(42)
            bs = np.concatenate(
                [means[rng.integers(len(means), size=(250, len(means)))].mean(1) for _ in range(40)]
            )
            out[f"{T}/{group}"] = dict(
                terms=["temperature_recoverable", "nonlinear_gap", "tie_penalty", "d_iso_id"],
                mean=means.mean(0).tolist(),
                ci95=np.quantile(bs, [0.025, 0.975], axis=0).tolist(),
                prompts=len(means),
                positions=len(s),
            )
    return out


def load_checked_shard(path, meta, ids, audit_slot):
    sh = torch.load(path, map_location="cpu", weights_only=True)
    if sh.get("meta") != meta or sh.get("prompt_ids") != ids:
        raise ValueError(f"prompt or metadata mismatch in {path}")
    if (
        sh["draft"].shape != sh["target"].shape
        or sh["draft"].shape[0] != 8
        or len(sh["continuation"]) != 64
    ):
        raise ValueError(f"incomplete capture in {path}")
    audit = sh.get("audit")
    if (audit is None) != (audit_slot is None) or (
        audit is not None and audit.get("position") != 8 * audit_slot + 7
    ):
        raise ValueError(f"precision-audit position mismatch in {path}")
    if meta["family"] in ("kivi3", "kivi4"):
        check_coverage(sh, len(ids))
    return sh


def check_coverage(sh, n):
    if not 1152 <= n <= 1280 or n % 128:
        raise ValueError(f"invalid study prefill length {n}")
    if not sh.get("kivi_prefill") or len(sh.get("kivi_positions", [])) != 8:
        raise ValueError("KIVI shard lacks measured coverage; a fresh capture is required")
    for c, step in zip([sh["kivi_prefill"], *sh["kivi_positions"]], [0, *range(7, 64, 8)]):
        length = n + step
        key_count = n // 32 * 32 + ((n % 32 + step) // 128) * 128
        value_count = length - 128
        if (
            c["tokens"] != length
            or c["packed_keys"] != key_count
            or c["packed_values"] != value_count
            or c["packed_key_fraction"] != key_count / length
            or c["packed_value_fraction"] != value_count / length
            or min(c["packed_key_fraction"], c["packed_value_fraction"]) < 0.88
        ):
            raise ValueError(f"KIVI packing or coverage mismatch at length {length}: {c}")


def reusable_records(log, meta, temps, shard, audit_slot):
    try:
        records = [json.loads(line) for line in log.read_text().splitlines()]
    except json.JSONDecodeError:
        return None
    if any(not isinstance(r, dict) for r in records):
        return None
    expected = {(step, T) for step in range(7, 64, 8) for T in temps}
    if len(records) != len(expected) or {(r.get("position"), r.get("T")) for r in records} != expected:
        return None
    for r in records:
        if any(r.get(k) != v for k, v in meta.items()):
            return None
        if ("precision_audit" in r) != (r["T"] == 1 and r["position"] // 8 == audit_slot):
            return None
        c = r.get("d_temp", {})
        if (
            not isinstance(c, dict)
            or "incumbent_tv" not in c
            or "ub" not in c
            or c["incumbent_tv"] != r.get("raw_tv")
            or c["ub"] > r["raw_tv"]
            or r.get("temperature_recoverable") != r["raw_tv"] - c["ub"]
        ):
            return None
        if shard.get("kivi_prefill") and (
            r.get("kivi_prefill") != shard["kivi_prefill"]
            or r.get("kivi_coverage") != shard["kivi_positions"][r["position"] // 8]
        ):
            return None
    return records


def run(family, out, bank, fillers, reanalyze=False):
    target, draft, tok = models(family)
    run_dir = out / family
    shards = run_dir / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    temps = (1.0, 0.6) if family == "qwen3_cross" else (1.0,)
    seen = dict.fromkeys(DOMAINS, 0)
    allrows = []
    for row in bank:
        if row["split"] == "live":
            continue
        dom = row["domain"]
        i = seen[dom]
        seen[dom] += 1
        base = shards / f"{row['index']:04d}"
        log = base.with_suffix(".jsonl")
        path = base.with_suffix(".pt")
        ids = encode(row, tok, fillers, family.startswith("kivi"))
        meta = {k: row[k] for k in ("id", "index", "domain", "split", "source")}
        meta.update(family=family, seed=42 + row["index"], context_tokens=len(ids))
        audit_slot = i % 8 if i % 3 != 2 else None
        if path.exists():
            sh = load_checked_shard(path, meta, ids, audit_slot)
            if log.exists() and not reanalyze:
                previous = reusable_records(log, meta, temps, sh, audit_slot)
                if previous is not None:
                    allrows.extend(previous)
                    continue
        else:
            sh = capture_prompt(target, draft, ids, family, meta["seed"], audit_slot)
            if family in ("kivi3", "kivi4"):
                check_coverage(sh, len(ids))
            sh["meta"] = meta
            tmp = path.with_suffix(".pt.tmp")
            torch.save(sh, tmp)
            tmp.replace(path)
        records = analyze(sh, meta, temps)
        tmp = log.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in records))
        tmp.replace(log)
        allrows.extend(records)
    assert len(allrows) == 2880 * len(temps) and sum("precision_audit" in r for r in allrows) == 240
    write_json(run_dir / "decomposition_summary.json", summarize(allrows))
    write_json(
        run_dir / "capture.json",
        dict(
            family=family,
            target=target.config._commit_hash,
            draft=draft.config._commit_hash,
            temperatures=temps,
            positions=2880,
            audits=240,
        ),
    )
    print(family, len(allrows), "rows", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--family", choices=["all", *PAIRS], default="all")
    ap.add_argument(
        "--reanalyze", action="store_true", help="regenerate decompositions from validated saved logits"
    )
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    bank, fill = prompt_bank()
    for f in PAIRS if a.family == "all" else [a.family]:
        run(f, a.out, bank, fill, a.reanalyze)
