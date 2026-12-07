"""R003 hardware/model smoke and a CPU-callable sampler exactness test."""

import argparse
import gc
from pathlib import Path

import torch
from scipy.stats import chisquare

from calibration import Frozen
from experiment_common import (
    PAIRS,
    REVISIONS,
    feed,
    model,
    models,
    new_cache,
    probability,
    sample,
    write_json,
)
from m4_live_speculative import accepted, residual, unit_law


def distribution_test(device="cpu", draws=20000):
    gen = torch.Generator(device=device).manual_seed(42)
    z = torch.linspace(-1.4, 1.5, 24, device=device)[None, :]
    spec = dict(T=1.0, knot=1.0, feature_mean=[0.0] * 5, feature_scale=[1.0] * 5)
    p = probability((z.roll(5, -1) * 0.65).double(), 1.0).double()
    # Use the same proposal/acceptance/residual code paths as live decoding.
    result = {}
    for method, theta in [
        ("Raw", []),
        ("Cond-Temp", [[0.1, 0.1, 0.1, 0.1, 0.1, -0.1]]),
        ("Cond-Monotone", [[0.1, 0.1, 0.1, 0.1, 0.1, -0.1], [-0.1, 0.05, 0.2, 0.1, 0.1, 0.8]]),
    ]:
        q = Frozen(dict(**spec, method=method, theta=theta), device)(z).double()
        q = unit_law(q)
        target = unit_law(p)
        tokens = torch.multinomial(q.expand(draws, -1), 1, generator=gen)
        keep = accepted(
            target.expand(draws, -1),
            q.expand(draws, -1),
            tokens,
            torch.rand(draws, 1, device=device, dtype=torch.double, generator=gen),
        ).flatten()
        n = int((~keep).sum())
        assert 0 < n < draws
        tokens[~keep] = sample(residual(target, q).expand(n, -1), gen)
        counts = tokens.flatten().bincount(minlength=z.shape[-1]).cpu().numpy()
        expected = target[0].cpu().numpy() * draws
        chi, prob = chisquare(counts, expected)
        result[method] = dict(
            draws=draws,
            rejections=n,
            chi2=float(chi),
            pvalue=float(prob),
            empirical_tv=float(0.5 * abs(counts - expected).sum() / draws),
            counts=counts.tolist(),
        )
    return result


@torch.inference_mode()
def ar_block_check(target, prefix, continuation):
    if continuation.shape != (1, 6):
        raise ValueError("expected a six-token continuation")
    ar_cache = new_cache(target)
    block_cache = new_cache(target)
    feed(target, ar_cache, prefix, compute_logits=False)
    feed(target, block_cache, prefix, compute_logits=False)
    ar = torch.cat([feed(target, ar_cache, x)[0] for x in continuation.split(1, 1)], 1)
    block, _ = feed(target, block_cache, continuation, all_logits=True)
    record = dict(
        continuation=continuation[0].tolist(),
        dtype=str(block.dtype),
        max_logit_diff=float((block.float() - ar.float()).abs().max()),
    )
    tv = {}
    for T in (1.0, 0.6):
        distances = 0.5 * (probability(block, T) - probability(ar, T)).abs().sum(-1)
        tv[str(T)] = dict(max_tv_diff=float(distances.max()), by_position=distances[0].tolist())
    record.update(max_tv_diff=tv["1.0"]["max_tv_diff"], temperatures=tv)
    return record


@torch.inference_mode()
def gpu_checks():
    result = {}
    for family in ("llama3_cross", "qwen3_cross"):
        from huggingface_hub import HfApi

        for repo in PAIRS[family]:
            info = HfApi(token=False).model_info(repo, revision=REVISIONS[repo])
            if info.gated or info.private:
                raise RuntimeError(f"expected public ungated model: {repo}")
        target, draft, tok = models(family)
        x = torch.tensor([tok.encode("A test of full vocabulary sampling.")], device="cuda")
        for m in (target, draft):
            z, _ = feed(m, new_cache(m), x)
            assert (
                torch.isfinite(z).all()
                and m.generation_config.top_k is None
                and m.generation_config.top_p == 1.0
            )
        result[family] = dict(
            repos=PAIRS[family],
            vocab=target.config.vocab_size,
            ar_vs_block=ar_block_check(target, x, x.repeat(1, 6)[:, :6].contiguous()),
        )
        del m, draft
        if family == "llama3_cross":
            del target
        gc.collect()
        torch.cuda.empty_cache()
    ids = x.repeat(1, 1280 // x.shape[1] + 1)[:, :1280]
    cache = new_cache(target)
    base, _ = feed(target, cache, ids)
    for family in ("kivi4", "kivi3"):
        off = new_cache(target, family, bypass=True)
        bypass, _ = feed(target, off, ids)
        diff = float((bypass.float() - base.float()).abs().max())
        assert diff < 1e-3
        on = new_cache(target, family)
        prefill, _ = feed(target, on, ids)
        assert torch.equal(prefill, base)
        prefill_packing = on.coverage()
        assert prefill_packing["packed_keys"] == 1280 and prefill_packing["packed_values"] == 1152
        z, _ = feed(target, on, ids[:, :1])
        ref, _ = feed(target, off, ids[:, :1])
        assert on.layers[0].packed_length == 1280 and torch.isfinite(z).all()
        result[family] = dict(
            max_bypass_diff=diff,
            prefill_packing=prefill_packing,
            after_decode=on.coverage(),
            quantized_max_logit_diff=float((z.float() - ref.float()).abs().max()),
        )
    nf4 = model(PAIRS["nf4"][0], True)
    z, _ = feed(nf4, new_cache(nf4), ids[:, :32])
    assert nf4.is_loaded_in_4bit and torch.isfinite(z).all()
    result["nf4"] = dict(loaded_4bit=True, compute_dtype="bfloat16")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sampler-only", action="store_true")
    args = ap.parse_args()
    result = {"sampler": distribution_test("cpu" if args.sampler_only else "cuda")}
    if not args.sampler_only:
        result["gpu"] = gpu_checks()
    write_json(args.out, result)
    if any(v["pvalue"] <= 0.05 for v in result["sampler"].values()):
        raise SystemExit("Pearson gate failed; inspect the saved counts")
