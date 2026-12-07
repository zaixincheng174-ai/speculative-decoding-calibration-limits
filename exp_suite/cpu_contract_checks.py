"""Local regression checks for staged inference paths using small untrained CPU models."""

import json
from copy import deepcopy
from pathlib import Path
from itertools import combinations
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from calibration import Frozen, standardize, embed_temperature, warp
from experiment_common import (
    features,
    feed,
    new_cache,
    probability,
    sample,
    prompt_bank,
    encode,
    DOMAINS,
    Q4,
    REVISIONS,
)
from kivi_cache import Packed, KiviCache
from m2_capture_and_decompose import (
    analyze,
    capture_prompt,
    decompose,
    check_coverage,
    load_checked_shard,
    reusable_records,
)
from m1_smoke import ar_block_check
from m3_learnability import fit, score, study
from m4_live_speculative import accepted, decode, residual, unit_law, live_summary, LIVE


@torch.inference_mode()
def reference(target, draft, ids, family, policy, seed, cap=14, gamma=5):
    """Independent history replay, without live cache cropping or snapshots."""
    prompt = ids[0].tolist()
    result = []
    gen = torch.Generator().manual_seed(seed)
    counts = []
    examined = 0
    while len(result) < cap:
        props = []
        qs = []
        for _ in range(min(gamma, cap - len(result))):
            dc = new_cache(draft, family)
            z, _ = feed(draft, dc, ids)
            suffix = result + props
            if suffix:
                z, _ = feed(draft, dc, torch.tensor([suffix]))
            q = unit_law(policy(z[:, -1]))
            qs.append(q)
            props.append(sample(q, gen).item())
        num = 0
        for token, q in zip(props, qs):
            examined += 1
            z, _ = feed(target, new_cache(target), torch.tensor([prompt + result]))
            p = unit_law(probability(z[:, -1], 1))
            u = torch.rand((1, 1), generator=gen, dtype=torch.float64)
            if accepted(p, q, torch.tensor([[token]]), u).item():
                result.append(token)
                num += 1
            else:
                result.append(sample(residual(p, q), gen).item())
                break
        else:
            if len(result) < cap:
                z, _ = feed(target, new_cache(target), torch.tensor([prompt + result]))
                result.append(sample(unit_law(probability(z[:, -1], 1)), gen).item())
        counts.append(num)
    return result, counts, examined


def check_fillers():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(Q4, revision=REVISIONS[Q4], token=False)
    bank, pools = prompt_bank()
    answer = {}
    for dom in DOMAINS:
        grouped = pools[dom]
        assert all(set(x).isdisjoint(y) for x, y in combinations(grouped.values(), 2))
        rows = [r for r in bank if r["domain"] == dom]
        assert {r["text"] for r in rows}.isdisjoint(set().union(*grouped.values()))
        encoded = sorted((encode(r, tok, pools, True), r["split"]) for r in rows)

        def lcp(a, b):
            return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))

        # The maximum pairwise LCP is attained by adjacent lexicographically sorted strings.
        max_lcp = max(lcp(a, b) for (a, _), (b, _) in zip(encoded, encoded[1:]))
        cross_lcp = max(lcp(a, b) for (a, s), (b, t) in zip(encoded, encoded[1:]) if s != t)
        lengths = [len(a) for a, _ in encoded]
        assert set(lengths) <= {1152, 1280}
        assert max_lcp < 128 and min(lengths) >= 1152 and max(lengths) <= 1280
        answer[dom] = dict(
            prompts=len(rows),
            length_counts={n: lengths.count(n) for n in sorted(set(lengths))},
            shared_filler_passages=0,
            max_pairwise_lcp=max_lcp,
            max_cross_split_lcp=cross_lcp,
            min_length=min(lengths),
            max_length=max(lengths),
        )
    return answer


def packing_check(target, bits):
    cache = KiviCache(target.config, bits)
    length = 1165
    k = torch.randn(1, 1, length + 116, 32, dtype=torch.bfloat16)
    v = torch.randn_like(k)

    def update(start, end):
        return cache.update(k[:, :, start:end], v[:, :, start:end], 0)

    update(0, length)
    assert cache.coverage()["packed_keys"] == 1152 and cache.coverage()["packed_values"] == 1037
    for i in range(length, 1279):
        update(i, i + 1)
    snap = cache.snapshot()
    before = cache.coverage()
    assert before["packed_keys"] == 1152 and cache.layers[0].keys.shape[-2] == 127
    first = update(1279, 1280)
    assert cache.coverage()["packed_keys"] == 1280 and cache.coverage()["packed_values"] == 1152
    cache.restore(snap)
    assert cache.coverage() == before
    replay = update(1279, 1280)
    assert all(torch.equal(a, b) for a, b in zip(first, replay))
    actual_k, actual_v = update(1280, 1281)

    # Independent floating Q/DQ, without the cache or bit-packer.
    def direct(x):
        g = x.float().unflatten(-1, (-1, 32))
        lo = g.amin(-1, keepdim=True)
        delta = (g.amax(-1, keepdim=True) - lo) / ((1 << bits) - 1)
        codes = ((g - lo) / torch.where(delta > 0, delta, 1)).round().clamp(0, (1 << bits) - 1)
        return (codes * delta + lo).flatten(-2).to(x.dtype)

    assert torch.equal(
        actual_k,
        torch.cat((direct(k[:, :, :1280].transpose(-2, -1)).transpose(-2, -1), k[:, :, 1280:]), 2),
    )
    assert torch.equal(actual_v, torch.cat((direct(v[:, :, :1152]), v[:, :, 1152:]), 2))
    return dict(
        bits=bits, prefill_keys=1152, pre_flush_keys=1152, post_flush_keys=1280, snapshot_replay=True
    )


def nesting_check(data, phi):
    train = torch.arange(16)
    val = torch.arange(16, 24)
    for method in ("Global", "Cond"):
        parent = method + "-Temp"
        child = method + "-Monotone"
        coef = torch.randn((1, 6 if method == "Cond" else 1))
        embedding = embed_temperature(coef)
        for knot in (1.0, 2.0, 4.0, 8.0):
            assert torch.equal(
                warp(data.z, phi, parent, coef, knot, 1.0),
                warp(data.z, phi, child, embedding, knot, 1.0),
            )
        start = []
        orig = torch.optim.AdamW.step

        def watch(optimizer, *args, **kwargs):
            start.append(optimizer.param_groups[0]["params"][0].detach().clone())
            return orig(optimizer, *args, **kwargs)

        with patch.object(torch.optim.AdamW, "step", watch):
            fit(data, train, val, phi, child, 1.0, 2.0, 0.0, 0, steps=1, initial=embedding)
        assert torch.equal(start[0], embedding)

    # Exercise actual model selection with deliberately inferior wider fitted candidates.
    # The fitted one-slope law exactly generates these software-test targets.
    data.phi = features(data.z)
    data.b = -0.5 * (data.z.amax(-1, keepdim=True) - data.z)
    data.meta = [
        dict(
            index=i // 8, position=8 * (i % 8) + 7, domain="unit", split=("train", "val", "test")[i // 8]
        )
        for i in range(24)
    ]
    data.oracle = data.floor = np.zeros(24)

    def candidate(data, train, val, phi, method, T, knot, decay, restart, initial=None):
        shape = (2 if "Monotone" in method else 1, 6 if method.startswith("Cond") else 1)
        theta = torch.zeros(shape)
        theta[:, -1] = np.log(np.expm1(0.5)) if shape[0] == 1 else 3.0
        if shape[0] == 2:
            assert (initial is not None) == (restart == 0)
            if initial is not None:
                assert torch.equal(initial[0], initial[1]) and initial[0, -1] == np.float32(
                    np.log(np.expm1(0.5))
                )
        return float(score(data, val, phi, method, theta, knot, T).mean()), theta, dict(status="fixture")

    with TemporaryDirectory() as directory, patch("m3_learnability.fit", candidate):
        path = Path(directory)
        study(data, 1.0, path)
        selected = json.loads((path / "frozen.json").read_text())
        trial = json.loads((path / "validation.json").read_text())
        for child in ("Global-Monotone", "Cond-Monotone"):
            parent = child.replace("Monotone", "Temp")
            assert selected[child]["source"] == "exact_embedding"
            assert selected[parent]["validation_tv"] == selected[child]["validation_tv"]
            assert any(
                t["method"] == child and t["source"] == "exact_embedding" for t in trial["trials"]
            )
    return True


def review_checks(target, ids, data, phi):
    stats = dict(
        disjoint_fillers=check_fillers(), nesting_retained_and_warm_started=nesting_check(data, phi)
    )
    with torch.inference_mode():
        layout = []
        for n in (1152, 1280):
            c = KiviCache(target.config, 3)
            x = torch.zeros(1, 1, n, 32, dtype=torch.bfloat16)
            c.update(x, x, 0)
            sh = {"kivi_prefill": c.coverage(), "kivi_positions": []}
            for step in range(1, 64):
                c.update(x[:, :, :1], x[:, :, :1], 0)
                if step % 8 == 7:
                    sh["kivi_positions"].append(c.coverage())
            check_coverage(sh, n)
            layout.extend([sh["kivi_prefill"], *sh["kivi_positions"]])
        stats["minimum_packed_fractions"] = {
            k: min(r[k] for r in layout) for k in ("packed_key_fraction", "packed_value_fraction")
        }
        stats["kivi_flush"] = [packing_check(target, b) for b in (3, 4)]
        stats["ar_vs_block_cpu"] = ar_block_check(target, ids, ids[:, :6])
        assert stats["ar_vs_block_cpu"]["max_tv_diff"] < 1e-5

        bf = deepcopy(target).to(torch.bfloat16)
        stats["ar_vs_block_bf16_cpu"] = ar_block_check(bf, ids, ids[:, :6])
        assert np.isfinite(stats["ar_vs_block_bf16_cpu"]["max_tv_diff"])
        counts = []
        handle = target.lm_head.register_forward_hook(lambda *args: counts.append(1))
        try:
            c = new_cache(target)
            assert (
                feed(target, c, ids, compute_logits=False)[0] is None
                and c.get_seq_length() == ids.shape[1]
            )
            assert not counts
        finally:
            handle.remove()
        sh = capture_prompt(target, target, [1] * 1152, "kivi3", 99, 0)
        check_coverage(sh, 1152)
        meta = dict(
            id="a",
            index=1,
            context_tokens=1152,
            family="kivi3",
            domain="unit",
            split="test",
            source="unit",
            seed=99,
        )
        sh["meta"] = meta
        rows = analyze(sh, meta, [1.0, 0.6])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.pt"
            log = path.with_suffix(".jsonl")
            torch.save(sh, path)
            load_checked_shard(path, meta, [1] * 1152, 0)
            for bad_meta, bad_ids in [(dict(meta, id="wrong"), [1] * 1152), (meta, [2] * 1152)]:
                try:
                    load_checked_shard(path, bad_meta, bad_ids, 0)
                except ValueError:
                    pass
                else:
                    raise AssertionError("stale shard accepted")

            def reuse(rows):
                log.write_text("".join(json.dumps(r) + "\n" for r in rows))
                return reusable_records(log, meta, [1.0, 0.6], sh, 0)

            assert reuse(rows) == rows
            for field, wrong in (
                ("id", "other"),
                ("index", 2),
                ("context_tokens", 1),
                ("position", 0),
                ("T", 2),
            ):
                assert reuse([dict(rows[0], **{field: wrong}), *rows[1:]]) is None
            assert reuse(rows[:-1]) is None
    z = np.arange(3, dtype=float)
    for T in (1.0, 0.6):
        d = decompose(z, z, T)
        c = d["d_temp"]
        assert d["temperature_recoverable"] == 0.0 and c["ub"] == c["lb"] == c["gap"] == 0.0
        assert c["beta_hat"] == 1.0 / T
    test = []
    for i in range(64):
        for s in range(3):
            for m in LIVE:
                ar = m == "Target-AR"
                test.append(
                    dict(
                        domain="test",
                        index=i,
                        sweep=s,
                        method=m,
                        tokens=[1, 2, 3],
                        cuda_ms=1,
                        wall_s=(1 + i + s) * (2 if ar else 1),
                        target_calls=1,
                        verifier_calls=int(not ar),
                        accepted=0 if ar else 2,
                        examined=0 if ar else 3,
                        proposed=0 if ar else 5,
                    )
                )
    summary = live_summary(test)["test/Raw"]
    assert summary["alpha"] == 2 / 3 and summary["draft_utilization"] == 2 / 5
    assert summary["ci95"]["speedup"] == [2.0, 2.0] and summary["ci95"]["alpha"] == [2 / 3, 2 / 3]
    stats.update(
        acceptance_example=summary["alpha"],
        utilization_example=summary["draft_utilization"],
        paired_speedup_ci_example=summary["ci95"]["speedup"],
        raw_temperature_identity=True,
        cache_only_head_calls=0,
        resume_metadata_checks=True,
    )
    return stats


def main():
    torch.manual_seed(431)
    torch.set_num_threads(1)
    cfg = Qwen3Config(
        vocab_size=40,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        max_position_embeddings=2048,
    )
    target = Qwen3ForCausalLM(cfg).eval()
    draft = Qwen3ForCausalLM(cfg).eval()
    # A broad mismatch exercises rejection after zero, partial and full accepted blocks.
    with torch.no_grad():
        draft.lm_head.weight.mul_(10)
    ids = torch.randint(0, 40, (1, 159))
    stats = {}
    with torch.inference_mode():
        for bits in (3, 4):
            x = torch.randn(1, 2, 32, 64)
            packed = Packed.encode(x, bits)
            g = x.unflatten(-1, (-1, 32))
            lo = g.amin(-1, keepdim=True)
            step = (g.amax(-1, keepdim=True) - lo) / (2**bits - 1)
            direct = ((g - lo) / step).round() * step + lo
            assert torch.equal(direct.flatten(-2), packed.decode(x.dtype))
            assert packed.codes.numel() * 8 == x.numel() * bits
            family = f"kivi{bits}"
            sequence = torch.randint(0, 40, (1, 226))
            cache = new_cache(target, family)
            native_prompt, _ = feed(target, cache, sequence[:, :180], all_logits=True)
            native, _ = feed(target, new_cache(target), sequence[:, :180], all_logits=True)
            assert torch.equal(native_prompt, native)
            parallel, _ = feed(target, cache, sequence[:, 180:], all_logits=True)
            other = new_cache(target, family)
            feed(target, other, sequence[:, :180])
            stream = torch.cat([feed(target, other, v)[0] for v in sequence[:, 180:].split(1, 1)], 1)
            diff = float((parallel - stream).abs().max())
            assert diff < 1e-5 and cache.layers[0].packed_length == 160
            assert cache.layers[0].values.shape[-2] == 128
            bypass, _ = feed(target, new_cache(target, family, True), sequence)
            base, _ = feed(target, new_cache(target), sequence)
            assert torch.equal(bypass, base)
            stats[family + "_prefill_incremental_max"] = diff
        spec = dict(
            T=1.0,
            method="Cond-Monotone",
            theta=[[0.1, 0.05, -0.01, 0.02, 0.0, 1.0], [-0.05, 0.1, 0.2, 0.0, 0.1, -0.3]],
            feature_mean=[0.0] * 5,
            feature_scale=[1.0] * 5,
            knot=1.0,
        )
        policy = Frozen(spec, "cpu")
        counts = []

        def counted_decode(drafter, family, policy, seed):
            heads = []
            hook = drafter.lm_head.register_forward_hook(lambda *args: heads.append(1))
            try:
                row = decode(target, drafter, ids, family, policy, 1.0, seed, set(), max_new=14)
            finally:
                hook.remove()
            assert len(heads) == row["proposed"]
            return row

        for family in ("qwen3_cross", "kivi3"):
            for seed in (42, 43, 44, 45):
                out = counted_decode(draft, family, policy, seed)
                direct, hist, examined = reference(target, draft, ids, family, policy, seed)
                assert out["tokens"] == direct and out["round_accepted"] == hist
                assert out["examined"] == examined and out["accepted"] <= examined <= out["proposed"]
                counts += hist
        raw = Frozen(dict(spec, method="Raw", theta=[]), "cpu")
        same = counted_decode(deepcopy(target), "qwen3_cross", raw, 41)
        slow, hist, examined = reference(target, target, ids, "qwen3_cross", raw, 41)
        assert same["tokens"] == slow and same["round_accepted"] == hist
        assert same["examined"] == same["proposed"] == examined
        counts += hist
        assert 0 in counts and 5 in counts and any(0 < k < 5 for k in counts)
        stats["live_history_replays"] = 9
        sh = capture_prompt(target, draft, ids[0].tolist(), "kivi3", 99, 2)
        records = analyze(sh, dict(id="cpu", index=0, domain="unit", split="test"), [1.0, 0.6])
        assert len(records) == 16 and sum("precision_audit" in r for r in records) == 1
        stats["capture_analysis_rows"] = len(records)

    class Data:
        pass

    data = Data()
    data.b = torch.randn(24, 40)
    data.z = torch.randn(24, 40)
    phi = features(data.z)
    phi = standardize(phi, phi[:16].mean(0), phi[:16].std(0).clamp_min(1e-6))
    val, theta, diagnostic = fit(
        data, torch.arange(16), torch.arange(16, 24), phi, "Cond-Monotone", 1.0, 2.0, 1e-4, 0, steps=3
    )
    assert np.isfinite(val) and theta.shape == (2, 6)
    stats["cpu_fit_validation_tv"] = val
    stats["lbfgs"] = diagnostic
    assert diagnostic["max_iter"] == 30 and np.isfinite(diagnostic["gradient_l2"])
    stats.update(review_checks(target, ids, data, phi))
    Path("cpu_contract_results.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    main()
