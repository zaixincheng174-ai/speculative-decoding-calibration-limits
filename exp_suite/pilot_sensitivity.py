"""Exact pilot source attribution and prompt-paired exclusion sensitivity."""

import json
import re
from pathlib import Path
from collections import defaultdict
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer
from experiment_common import prompt_bank

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results"
OUT = RESULT / "stage3"


def records(p):
    with p.open() as f:
        return list(map(json.loads, f))


def identify():
    bank, _ = prompt_bank()
    tok = AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-1.7B", revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", token=False
    )
    wiki = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        revision="b08601e04326c79dfdd32d625aee71d232d685c3",
        split="test",
    )
    gsm = load_dataset(
        "openai/gsm8k", "main", revision="740312add88f781978c0658806c59bc2815b9866", split="test"
    )
    chunks = []
    spans = []
    start = 0
    title = None
    for text in wiki["text"]:
        if not text.strip():
            continue
        if chunks:
            start += 2
        if re.fullmatch(r"= [^=].*? =", text.strip()) and not text.strip().startswith("= ="):
            title = "wikitext:" + text.strip()
        spans.append((start, start + len(text), title))
        chunks.append(text)
        start += len(text)
    enc = tok("\n\n".join(chunks), add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    evidence = defaultdict(list)
    checks = 0

    def check_ids(dom, i, ids):
        for bits in (2, 3):
            with np.load(ROOT / "pilots/c02/logits" / f"{dom}_{i:02d}_{bits}.npz") as data:
                assert np.array_equal(data["ids"], ids), (dom, i, bits)

    for i in range(64):
        start = i * 513
        end = start + 512
        check_ids("wiki", i, enc["input_ids"][start:end])
        first, last = enc["offset_mapping"][start][0], enc["offset_mapping"][end - 1][1]
        for key in sorted({title for a, b, title in spans if title and a < last and b > first}):
            evidence[key].append(f"wiki_{i:02d}")
        g = gsm[i]
        q = tok.encode(g["question"] + "\n", add_special_tokens=False)
        work = tok.encode(g["answer"].split("####")[0], add_special_tokens=False)
        check_ids("gsm8k", i, (q + work[: max(1, len(work) // 2)])[-512:])
        evidence["gsm8k:" + g["question"]].append(f"gsm8k_{i:02d}")
        checks += 4
    matches = [
        dict(
            index=r["index"],
            domain=r["domain"],
            split=r["split"],
            source_id=r["id"],
            pilot_segments=evidence[r["id"]],
        )
        for r in bank
        if r["id"] in evidence
    ]
    for split, num in [("test", 6), ("live", 5)]:
        assert sum(m["split"] == split for m in matches) == num
    test = {r["index"]: r["id"] for r in bank if r["split"] == "test"}
    live = {r["index"]: r["id"] for r in bank if r["split"] == "live"}
    trace = {}
    for f in sorted(RESULT.glob("*/capture.json")):
        metadata = [
            next(map(json.loads, p.open())) for p in sorted((f.parent / "shards").glob("*.jsonl"))
        ]
        seen = {r["index"]: r["id"] for r in metadata if r["split"] == "test"}
        assert seen == test
        trace[str(f.parent.relative_to(RESULT)) + "/stage_a"] = len(seen)
    for f in sorted(RESULT.glob("*/fits/*/test_positions.jsonl")):
        seen = {r["index"]: r["id"] for r in records(f)}
        assert seen == test
        trace[str(f.relative_to(RESULT))] = len(seen)
    for f in sorted((RESULT / "qwen3_cross/live").glob("*.jsonl")):
        seen = {r["index"]: r["id"] for r in records(f)}
        assert seen == live
        trace[str(f.relative_to(RESULT))] = len(seen)
    return matches, checks, trace


def boot(x, cols):
    x = np.asarray(x, dtype=float)
    draw = np.random.default_rng(42).integers(len(x), size=(10000, len(x)))
    means = x.mean(0)
    lo, hi = np.quantile(x[draw].mean(1), [0.025, 0.975], axis=0)
    return {k: dict(mean=m, ci95=[a, b]) for k, m, a, b in zip(cols, means, lo, hi)}


def sensitivity(matches):
    excludes = {m["index"] for m in matches if m["split"] == "test"}
    live_ex = {m["index"] for m in matches if m["split"] == "live"}
    B = {}
    C = {}
    for p in sorted(RESULT.glob("*/fits/*/test_positions.jsonl")):
        cluster = defaultdict(list)
        cols = ("T_minus_M", "Raw_minus_T", "dtemp_minus_M", "T_minus_dtemp")
        for r in records(p):
            t = r["Cond-Temp"]
            m = r["Cond-Monotone"]
            d = r["d_temp"]
            cluster[r["index"]].append((t - m, r["Raw"] - t, d - m, t - d))
        labels = sorted(cluster)
        assert len(labels) == 120 and excludes <= set(labels)
        output = {}
        for name, ids in [("all", labels), ("excluded", [i for i in labels if i not in excludes])]:
            v = boot([np.mean(cluster[i], axis=0) for i in ids], cols)
            l, h = v["T_minus_M"]["ci95"]
            output[name] = dict(
                prompts=len(ids),
                metrics=v,
                decision="below" if h < 0.005 else "above" if l > 0.005 else "inconclusive",
            )
        expected = json.loads(p.with_name("test_summary.json").read_text())
        for k in cols:
            np.testing.assert_allclose(
                output["all"]["metrics"][k]["ci95"], expected[k]["ci95"], rtol=0, atol=2e-14
            )
        B[str(p.parent.relative_to(RESULT))] = output
    for p in sorted((RESULT / "qwen3_cross/live").glob("*.jsonl")):
        rr = records(p)
        for dom in ("wikitext", "gsm8k"):
            d = [r for r in rr if r["domain"] == dom]
            labels = sorted({r["index"] for r in d})
            assert len(labels) == 64
            for name, ids in [("all", labels), ("excluded", [i for i in labels if i not in live_ex])]:
                sub = {}
                draw = np.random.default_rng(42).integers(len(ids), size=(10000, len(ids)))
                for method in ["Raw", "Cond-Temp", "Cond-Monotone"]:
                    vec = []
                    for i in ids:
                        g = [r for r in d if r["index"] == i and r["method"] == method]
                        assert len(g) == 3
                        vec.append(
                            [
                                sum(len(r["tokens"]) for r in g),
                                sum(r["wall_s"] for r in g),
                                sum(r["accepted"] for r in g),
                                sum(r["examined"] for r in g),
                                sum(r["verifier_calls"] for r in g),
                            ]
                        )
                    v = np.array(vec)
                    total = np.vstack([v.sum(0), v[draw].sum(1)]).T
                    sub[method] = (total[0] / total[1], total[2] / total[3], total[2] / total[4])
                cases = {}
                for a, b in [("Cond-Temp", "Raw"), ("Cond-Monotone", "Cond-Temp")]:
                    ar, aa, av = sub[a]
                    br, ba, bv = sub[b]
                    estimates = {}
                    for k, v in [
                        ("wall_throughput_ratio", ar / br),
                        ("alpha_difference", aa - ba),
                        ("accepted_per_verify_difference", av - bv),
                    ]:
                        l, h = np.quantile(v[1:], [0.025, 0.975])
                        ref = 1 if k.endswith("ratio") else 0
                        estimates[k] = dict(
                            mean=v[0],
                            ci95=[l, h],
                            decision="above"
                            if l > ref
                            else "below"
                            if h < ref
                            else "contains_reference",
                        )
                    cases[a + "_vs_" + b] = estimates
                C.setdefault(p.stem + "/" + dom, {})[name] = dict(prompts=len(ids), comparisons=cases)
    assert len(B) == 6 and len(C) == 4
    return B, C


if __name__ == "__main__":
    matches, n, trace = identify()
    b, c = sensitivity(matches)
    (OUT / "pilot_sensitivity.json").write_text(
        json.dumps(
            dict(
                verified_pilot_input_arrays=n,
                verified_saved_source_ids=trace,
                matches=matches,
                stage_b=b,
                live=c,
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        "source matches",
        [(m["index"], m["domain"], m["split"]) for m in matches if m["split"] in ("test", "live")],
    )
