"""Compare actual target laws on matched, fixed token histories."""

import argparse
from collections import defaultdict
import copy
import json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
from experiment_common import (
    model,
    new_cache,
    prompt_bank,
    encode,
    Q4,
    REVISIONS,
    write_json,
    probability,
)
from m4_live_speculative import unit_law


def measure(a, b, T):
    p = unit_law(probability(a, T))
    q = unit_law(probability(b, T))
    return (0.5 * (p - q).abs().sum(-1)).cpu().tolist()


@torch.inference_mode()
def run(out):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    m = model(Q4)
    w = m.lm_head.weight.float()
    tok = AutoTokenizer.from_pretrained(Q4, revision=REVISIONS[Q4], token=False)
    bank, fill = prompt_bank()
    dest = out / "rows/kernel"
    dest.mkdir(parents=True, exist_ok=True)
    for dom in ("wikitext", "gsm8k"):
        selected = [r for r in bank if r["split"] == "live" and r["domain"] == dom][:32]
        for j, row in enumerate(selected):
            file = dest / f"{row['index']:04d}.json"
            if file.exists():
                continue
            ids = encode(row, tok, fill, False)
            device = m.device
            cache = new_cache(m)
            x = torch.tensor([ids], device=device)

            def forward(x, c):
                return m.model(input_ids=x, past_key_values=c, use_cache=True).last_hidden_state[0]

            h = forward(x, cache)[-1:]
            z = m.lm_head(h)
            snap = {}
            ys = []
            ar = []
            af = []
            rows = []
            for i in range(12):
                snap[i] = copy.deepcopy(cache)
                token = int(z.argmax())
                ys.append(token)
                h = forward(torch.tensor([[token]], device=device), cache)
                z = m.lm_head(h)
                ar.append(z)
                af.append(torch.nn.functional.linear(h.float(), w))
            ar = torch.cat(ar)
            af = torch.cat(af)
            y = torch.tensor(ys, device=device)[None, :]

            def add(a, b, kind, head, block, start, from_offset=0):
                for T in (1.0, 0.6):
                    scores = measure(a, b, T)
                    delta = (a.float() - b.float()).abs().amax(-1).tolist()
                    for k in range(from_offset, len(scores)):
                        rows.append(
                            dict(
                                index=row["index"],
                                domain=dom,
                                T=T,
                                block_len=block,
                                rollback=kind,
                                head_dtype=head,
                                position=1 + start + k,
                                block_offset=k,
                                tv=scores[k],
                                max_logit_diff=delta[k],
                            )
                        )

            for b in range(1, 7):
                covered = 0
                for off in sorted(set(min(t, 12 - b) for t in range(0, 12, b))):
                    c = copy.deepcopy(snap[off])
                    chunk = y[:, off : off + b]
                    hid = forward(chunk, c)
                    bo = m.lm_head(hid)
                    add(ar[off : off + b], bo, "clean", "bf16", b, off, covered - off)
                    if b == 6:
                        fp_block = torch.nn.functional.linear(hid.float(), w)
                        add(af[off : off + b], fp_block, "clean", "fp32", b, off)
                        # Hold the output-head GEMM shape fixed to measure differences propagated from the body.
                        fp_single = torch.cat(
                            [torch.nn.functional.linear(h.float(), w) for h in hid.split(1)]
                        )
                        bf_single = torch.cat([m.lm_head(h) for h in hid.split(1)])
                        add(af[off : off + b], fp_single, "common_single_head_shape", "fp32", b, off)
                        add(fp_single, fp_block, "head_shape_same_block_hidden", "fp32", b, off)
                        add(bf_single, bo, "head_shape_same_block_hidden", "bf16", b, off)
                        # First verification round with zero accepted proposals: discard all speculative states.
                        c = copy.deepcopy(snap[off])
                        bad = (chunk + 1) % m.config.vocab_size
                        forward(bad, c)
                        c.crop(len(ids) + off)
                        rb = m.lm_head(forward(chunk, c))
                        add(ar[off : off + b], rb, "discard_all", "bf16", b, off)
                        add(bo, rb, "clean_vs_discard_all", "bf16", b, off)
                    covered = off + b
            covered = 3
            for off in (3, 6):
                # A verification call retains the pending token and two accepted tokens. Crop three rejected/spent tokens.
                c = copy.deepcopy(snap[off - 3])
                chunk = y[:, off : off + 6]
                proposed = torch.cat([y[:, off - 3 : off], (chunk[:, :3] + 1) % m.config.vocab_size], 1)
                forward(proposed, c)
                c.crop(len(ids) + off)
                assert c.get_seq_length() == len(ids) + off
                rb = m.lm_head(forward(chunk, c))
                clean = m.lm_head(forward(chunk, copy.deepcopy(snap[off])))
                add(ar[off : off + 6], rb, "retain_pending_plus_two", "bf16", 6, off, covered - off)
                add(clean, rb, "clean_vs_retain_pending_plus_two", "bf16", 6, off, covered - off)
                covered = off + 6
            write_json(
                file,
                dict(
                    source_id=row["id"],
                    index=row["index"],
                    prompt_length=len(ids),
                    continuation=ys,
                    rows=rows,
                ),
            )
            del snap, cache
            if j % 8 == 7:
                print(dom, j + 1, "/32", flush=True)
    groups = defaultdict(list)
    files = sorted(dest.glob("*.json"))
    assert len(files) == 64
    for f in files:
        for r in json.loads(f.read_text())["rows"]:
            groups[r["T"], r["domain"], r["block_len"], r["rollback"], r["head_dtype"]].append(r["tv"])
    stats = []
    for (t, dom, b, kind, hd), values in sorted(groups.items()):
        v = np.array(values)
        assert len(v) == (9 if "retain" in kind else 12) * 32
        stats.append(
            dict(
                T=t,
                domain=dom,
                block_len=b,
                rollback=kind,
                head_dtype=hd,
                positions=len(v),
                median=float(np.median(v)),
                mean=float(v.mean()),
                p95=float(np.quantile(v, 0.95)),
                p99=float(np.quantile(v, 0.99)),
                max=float(v.max()),
            )
        )
    write_json(
        out / "bf16_kernel_audit.json",
        dict(
            model=Q4,
            revision=m.config._commit_hash,
            prompts=64,
            per_domain=32,
            continuation="12 sequential greedy BF16 tokens, shared across temperatures; position t predicts after t continuation tokens",
            law="deployed float32 temperature softmax then float64 unit normalization",
            groups=stats,
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    run(ap.parse_args().out)
