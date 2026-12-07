"""Live full-vocabulary exact SD. Start with --family qwen3_cross; secondary runs use the validation gate."""

import argparse
import json
import time
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch

from calibration import Frozen
from experiment_common import (
    encode,
    feed,
    models,
    new_cache,
    probability,
    prompt_bank,
    sample,
    write_json,
)
from kivi_cache import KiviCache

LIVE = ("Target-AR", "Raw", "Global-Temp", "Cond-Temp", "Cond-Monotone")


def unit_law(p):
    p = p.double()
    return p / p.sum(-1, keepdim=True)


def accepted(p, q, token, u):
    # Compare by multiplication; proposal sampling guarantees positive q at token.
    return u.double() * q.gather(-1, token).double() < p.gather(-1, token).double()


def residual(p, q):
    diff = (p.double() - q.double()).clamp_min(0)
    return diff / diff.sum(-1, keepdim=True)


class Components:
    def __init__(self):
        self.events = defaultdict(list)

    @contextmanager
    def section(self, name):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        yield
        b.record()
        self.events[name].append((a, b))

    def results(self):
        torch.cuda.synchronize()
        return {
            k: dict(calls=len(v), mean_us=1000 * np.mean([a.elapsed_time(b) for a, b in v]))
            for k, v in self.events.items()
        }


@torch.inference_mode()
def decode(target, draft, ids, family, policy, T, seed, eos, max_new=128, gamma=5, timer=None):
    device = ids.device
    generator = torch.Generator(device=device).manual_seed(seed)
    section = timer.section if timer else lambda _: nullcontext()
    tc = new_cache(target)
    dc = None
    output = []
    accepted_n = 0
    proposed_n = 0
    examined_n = 0
    verifications = 0
    target_prefills = 0
    rounds = []

    def done(t):
        return len(output) >= max_new or t in eos

    if policy is None:
        x = ids
        while len(output) < max_new:
            with section("target_ar_forward"):
                logits, _ = feed(target, tc, x)
            with section("target_softmax_sample"):
                x = sample(unit_law(probability(logits[:, -1], T)), generator)
            token = x.item()
            output.append(token)
            if done(token):
                break
        return dict(
            tokens=output,
            verifier_calls=0,
            target_calls=len(output),
            target_prefills=1,
            accepted=0,
            proposed=0,
            examined=0,
            alpha=None,
            draft_utilization=None,
            round_accepted=[],
        )
    dc = new_cache(draft, family)
    with section("prefill"):
        initial_target, _ = feed(target, tc, ids)
        target_prefills = 1
        initial_draft, _ = feed(draft, dc, ids)
    pending = ids[:, :0]
    while len(output) < max_new:
        committed = tc.get_seq_length()
        assert dc.get_seq_length() == committed
        snapshot = dc.snapshot() if isinstance(dc, KiviCache) else None
        x = pending
        proposals = []
        laws = []
        for _ in range(min(gamma, max_new - len(output))):
            with section("draft_forward"):
                if x.shape[-1]:
                    logits, _ = feed(draft, dc, x)
                else:
                    logits = initial_draft
            q = policy(logits[:, -1], timer)
            with section("proposal_renormalization"):
                q = unit_law(q)
            with section("proposal_sample"):
                x = sample(q, generator)
            proposals.append(x)
            laws.append(q)
            if x.item() in eos:
                break
        proposed_n += len(proposals)
        verify = torch.cat([pending, *proposals], -1)
        with section("target_verification"):
            zs, _ = feed(target, tc, verify, all_logits=True)
            if not pending.shape[-1]:
                zs = torch.cat((initial_target, zs), 1)
            ps = unit_law(probability(zs[0], T))
        verifications += 1
        count = 0
        finished = False
        rejected = False
        for j, (tok, q) in enumerate(zip(proposals, laws)):
            examined_n += 1
            p = ps[j : j + 1]
            with section("acceptance_residual"):
                u = torch.rand((1, 1), device=device, generator=generator, dtype=torch.float64)
                if accepted(p, q, tok, u).item():
                    count += 1
                    new = tok
                else:
                    rejected = True
                    new = sample(residual(p, q), generator)
            token = new.item()
            output.append(token)
            if done(token):
                finished = True
                break
            if rejected:
                break
        accepted_n += count
        rounds.append(count)
        if finished:
            break
        if not rejected:
            with section("bonus_sample"):
                new = sample(ps[-1:], generator)
            token = new.item()
            output.append(token)
            if done(token):
                break
        # Cache invariant at each round start: both cover everything before pending.
        fed = pending.shape[-1] + count
        next_length = committed + fed
        with section("cache_rollback_commit"):
            tc.crop(next_length)
            if not rejected:
                feed(draft, dc, proposals[-1], compute_logits=False)
            elif snapshot is not None:
                dc.restore(snapshot)
                if fed:
                    feed(draft, dc, verify[:, :fed], compute_logits=False)
            else:
                dc.crop(next_length)
        pending = new
    return dict(
        tokens=output,
        verifier_calls=verifications,
        target_calls=verifications + target_prefills,
        target_prefills=target_prefills,
        accepted=accepted_n,
        proposed=proposed_n,
        examined=examined_n,
        alpha=accepted_n / examined_n,
        draft_utilization=accepted_n / proposed_n,
        round_accepted=rounds,
    )


def live_summary(rows):
    summary = {}
    for dom in sorted({r["domain"] for r in rows}):
        group = [r for r in rows if r["domain"] == dom]
        prompts = sorted({r["index"] for r in group})
        by_id = {p: i for i, p in enumerate(prompts)}
        # One resample index per independent prompt. Keep all timed sweeps and
        # the reference method together when computing each ratio of totals.
        draws = np.random.default_rng(42).integers(len(prompts), size=(10000, len(prompts)))
        for method in LIVE:
            selected = [r for r in group if r["method"] == method]
            totals = np.zeros((len(prompts), 8))
            observed = {(r["index"], r["sweep"]) for r in selected}
            if len(observed) != len(selected) or observed != {(p, s) for p in prompts for s in range(3)}:
                raise ValueError(f"incomplete paired timing sweeps for {dom}/{method}")
            for r in selected:
                totals[by_id[r["index"]]] += (
                    len(r["tokens"]),
                    r["wall_s"],
                    r["cuda_ms"],
                    r["verifier_calls"],
                    r["target_calls"],
                    r["accepted"],
                    r["examined"],
                    r["proposed"],
                )
            nt, wall, cuda, calls, target, ac, exam, prop = totals.sum(0)
            bs = totals[draws].sum(1).T
            speed = nt / wall
            boot_speed = bs[0] / bs[1]
            if method == "Target-AR":
                base, boot_base = speed, boot_speed
            interval = lambda x: np.quantile(x, [0.025, 0.975]).tolist()
            summary[f"{dom}/{method}"] = dict(
                tokens=int(nt),
                prompts=len(prompts),
                prompt_sweeps=len(selected),
                accepted=int(ac),
                examined=int(exam),
                proposed=int(prop),
                wall_tokens_s=speed,
                cuda_tokens_s=nt / (cuda / 1000),
                speedup=speed / base,
                mean_accepted_per_verify=ac / calls if calls else None,
                alpha=ac / exam if exam else None,
                draft_utilization=ac / prop if prop else None,
                verifier_calls_per_128=128 * calls / nt,
                target_calls_per_128=128 * target / nt,
                ci95=dict(
                    wall_tokens_s=interval(boot_speed),
                    speedup=interval(boot_speed / boot_base),
                    mean_accepted_per_verify=interval(bs[5] / bs[3]) if calls else None,
                    alpha=interval(bs[5] / bs[6]) if exam else None,
                ),
            )
    return summary


def run(family, out, bank, fill):
    target, draft, tok = models(family)
    eos = target.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    folder = out / family / "live"
    folder.mkdir(parents=True, exist_ok=True)
    raw = [r for r in bank if r["split"] == "live"]
    assert len(raw) == 128
    prompts = [
        (r, torch.tensor([encode(r, tok, fill, family.startswith("kivi"))], device="cuda")) for r in raw
    ]
    for T in (0.6, 1.0):
        specs = json.loads((out / family / "fits" / str(T) / "frozen.json").read_text())
        policies = {m: (None if m == "Target-AR" else Frozen(specs[m], "cuda")) for m in LIVE}
        assert all(s["T"] == T for s in specs.values())
        result = folder / f"{T}.jsonl"
        tmp = result.with_suffix(".jsonl.tmp")
        rows = []
        for method, policy in policies.items():
            for i in (0, 32, 64):
                r, x = prompts[i]
                decode(target, draft, x, family, policy, T, 42 + r["index"], eos)
        with tmp.open("w") as f:
            for sweep in range(3):
                for i, (r, x) in enumerate(prompts):
                    rotation = (sweep + i) % len(LIVE)
                    for method in LIVE[rotation:] + LIVE[:rotation]:
                        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        a.record()
                        d = decode(target, draft, x, family, policies[method], T, 42 + r["index"], eos)
                        b.record()
                        torch.cuda.synchronize()
                        wall = time.perf_counter() - start
                        row = dict(
                            domain=r["domain"],
                            id=r["id"],
                            index=r["index"],
                            sweep=sweep,
                            method=method,
                            seed=42 + r["index"],
                            T=T,
                            wall_s=wall,
                            cuda_ms=a.elapsed_time(b),
                            **d,
                        )
                        f.write(json.dumps(row) + "\n")
                        rows.append(row)
        tmp.replace(result)
        summary = live_summary(rows)
        # Component events get a separate pass so instrumenting each small kernel cannot bias the primary timings.
        for method, policy in policies.items():
            timer = Components()
            for dom in ("wikitext", "gsm8k"):
                r, x = next((r, x) for r, x in prompts if r["domain"] == dom)
                decode(target, draft, x, family, policy, T, 42 + r["index"], eos, timer=timer)
            summary["components/" + method] = timer.results()
        write_json(folder / f"{T}_summary.json", summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--family", choices=["qwen3_cross", "secondary"], default="qwen3_cross")
    a = ap.parse_args()
    family = a.family
    if family == "secondary":
        from m3_learnability import second_pair

        family = second_pair(a.out)
        if family is None:
            write_json(
                a.out / "r010_live.json", dict(status="skipped", reason="validation gain <= 0.005")
            )
            raise SystemExit(0)
    bank, fill = prompt_bank()
    run(family, a.out, bank, fill)
