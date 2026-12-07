import json
import random
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DynamicCache

from kivi_cache import KiviCache, cache_chunks

Q4 = "Qwen/Qwen3-4B"
QSM = "Qwen/Qwen3-0.6B"
L8 = "unsloth/Llama-3.1-8B-Instruct"
LSM = "unsloth/Llama-3.2-1B-Instruct"
PAIRS = {
    "qwen3_cross": (QSM, Q4),
    "llama3_cross": (LSM, L8),
    "kivi4": (Q4, Q4),
    "kivi3": (Q4, Q4),
    "nf4": (Q4, Q4),
}
DOMAINS = ("wikitext", "gsm8k", "mbpp")
REVISIONS = {
    QSM: "c1899de289a04d12100db370d81485cdf75e47ca",
    Q4: "1cfa9a7208912126459214e8b04321603b3df60c",
    LSM: "5a8abab4a5d6f164389b1079fb721cfab8d7126c",
    L8: "4699cc75b550f9c6f3173fb80f4703b62d946aa5",
}


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def model(repo, nf4=False):
    kwargs = {}
    if nf4:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
        )
    m = AutoModelForCausalLM.from_pretrained(
        repo,
        revision=REVISIONS[repo],
        token=False,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
        **kwargs,
    ).eval()
    m.generation_config.top_k = None
    m.generation_config.top_p = 1.0
    return m


def models(family):
    dr, tr = PAIRS[family]
    target = model(tr)
    draft = target if dr == tr and family != "nf4" else model(dr, family == "nf4")
    td = AutoTokenizer.from_pretrained(dr, revision=REVISIONS[dr], token=False)
    tt = AutoTokenizer.from_pretrained(tr, revision=REVISIONS[tr], token=False)
    if td.get_vocab() != tt.get_vocab() or draft.config.vocab_size != target.config.vocab_size:
        raise ValueError(f"incompatible tokenizer IDs or output vocabularies for {family}")
    return target, draft, tt


def new_cache(m, family=None, bypass=False):
    if family in ("kivi3", "kivi4"):
        return KiviCache(m.config, int(family[-1]), bypass=bypass)
    return DynamicCache(config=m.config)


def feed(m, cache, ids, all_logits=False, compute_logits=True):
    """Evaluate causal positions with an existing cache and return logits + the final normalized hidden state."""
    parts = []
    for chunk in cache_chunks(cache, ids):
        h = m.model(input_ids=chunk, past_key_values=cache, use_cache=True).last_hidden_state
        if all_logits and compute_logits:
            parts.append(m.lm_head(h))
    if not compute_logits:
        return None, h[:, -1]
    return (torch.cat(parts, 1) if all_logits else m.lm_head(h[:, -1:])), h[:, -1]


def features(z):
    z = z.float()
    q = z.softmax(-1)
    vals = z.topk(2, dim=-1).values
    return torch.stack(
        [
            torch.ones_like(vals[..., 0]),
            -(q * q.clamp_min(1e-38).log()).sum(-1),
            q.amax(-1),
            vals[..., 0] - vals[..., 1],
            q.topk(16, dim=-1).values.sum(-1),
        ],
        -1,
    )


def _wiki_articles(rows):
    title = None
    text = []
    for row in rows:
        s = row["text"].strip()
        if re.fullmatch(r"= [^=].*? =", s) and not s.startswith("= ="):
            if title and text:
                yield title, "\n".join(text)
            title = s
            text = []
        elif title and s:
            text.append(s)
    if title and text:
        yield title, "\n".join(text)


def prompt_bank():
    from datasets import load_dataset

    wiki = load_dataset(
        "Salesforce/wikitext", "wikitext-2-raw-v1", revision="b08601e04326c79dfdd32d625aee71d232d685c3"
    )
    gsm = load_dataset("openai/gsm8k", "main", revision="740312add88f781978c0658806c59bc2815b9866")
    mbpp = load_dataset(
        "google-research-datasets/mbpp", "sanitized", revision="4bb6404fdc6cacfda99d4ac4205087b89d32030c"
    )
    used = set()
    bank = []
    fillers = {}

    def add(domain, source, entries, splits):
        rows = list(entries)
        random.Random(42).shuffle(rows)
        it = iter(rows)
        for split, n in splits:
            for _ in range(n):
                while True:
                    key, text = next(it)
                    if (domain, key) not in used:
                        break
                used.add((domain, key))
                bank.append(
                    dict(
                        domain=domain,
                        id=f"{domain}:{key}",
                        source=source,
                        split=split,
                        text=text,
                        index=len(bank),
                    )
                )
        return [text for key, text in it if (domain, key) not in used]

    article = lambda name: list(_wiki_articles(wiki[name]))
    add(
        "wikitext",
        "test+validation",
        article("test") + article("validation"),
        [("train", 60), ("val", 20), ("test", 40)],
    )
    fillers["wikitext"] = add("wikitext", "train", article("train"), [("live", 64)])

    def math_entries(split):
        return [(r["question"], r["question"]) for r in gsm[split]]

    fillers["gsm8k"] = add("gsm8k", "train", math_entries("train"), [("train", 60), ("val", 20)])
    add("gsm8k", "test", math_entries("test"), [("test", 40), ("live", 64)])

    def code_entries(split):
        return [(str(r["task_id"]), r["prompt"] + "\n" + "\n".join(r["test_list"])) for r in mbpp[split]]

    # The sanitized training split leaves just 60 unused tasks. Preserve its
    # official split boundary when sourcing the additional MBPP filler passages.
    mbpp_unused = {}
    for split, source, n in (("train", "train", 60), ("val", "validation", 20), ("test", "test", 40)):
        mbpp_unused[split] = add("mbpp", source, code_entries(source), [(split, n)])
    for dom in DOMAINS:
        assert [
            sum(r["domain"] == dom and r["split"] == s for r in bank) for s in ("train", "val", "test")
        ] == [60, 20, 40]
    for dom in DOMAINS:
        measured = {r["text"] for r in bank if r["domain"] == dom}
        if dom == "mbpp":
            pools = {}
            excluded = set(measured)
            for split, texts in mbpp_unused.items():
                pools[split] = list(dict.fromkeys(t for t in texts if t not in excluded))
                excluded.update(pools[split])
            pools["live"] = pools["test"][1::2]
            pools["test"] = pools["test"][::2]
            if any(
                len(pools[s]) < sum(r["domain"] == dom and r["split"] == s for r in bank) for s in pools
            ):
                raise ValueError("insufficient unused MBPP passages")
            fillers[dom] = pools
            continue
        unused = list(dict.fromkeys(t for t in fillers[dom] if t not in measured))
        random.Random(42).shuffle(unused)
        splits = ("train", "val", "test", "live")
        pools = {split: [] for split in splits}
        # Each measured prompt gets a distinct first passage in its split.
        for split in splits:
            n = sum(r["domain"] == dom and r["split"] == split for r in bank)
            pools[split], unused = unused[:n], unused[n:]
            if len(pools[split]) < n:
                raise ValueError(f"Insufficient unused {dom} passages for {split}")
        for i, text in enumerate(unused):
            pools[splits[i % len(splits)]].append(text)
        fillers[dom] = pools
    return bank, fillers


def encode(row, tok, fillers, long_context=False):
    def enc(s):
        return tok.encode(s, add_special_tokens=False, verbose=False)

    # One article supplies the measured WikiText prefix. Filler comes from the prompt split’s exclusive pool.
    text = row["text"]
    if row["domain"] == "wikitext":
        ids = enc(text)[: (1280 if long_context else 512)]
    else:
        ids = tok.apply_chat_template(
            [dict(role="user", content=text)], tokenize=True, add_generation_prompt=True
        )
        ids = ids[-1280:]
    # Align study prefills so group-32 packing agrees with the reference
    # residual-length prefill boundary. Preserve the entire measured suffix.
    target_length = max(1152, ((len(ids) + 127) // 128) * 128) if long_context else len(ids)
    if len(ids) < target_length:
        pool = fillers[row["domain"]][row["split"]]
        anchor = row["index"] % len(pool)
        rest = list(range(len(pool)))
        rest.remove(anchor)
        random.Random(row["index"]).shuffle(rest)
        need = target_length - len(ids)
        fill = []
        for j in [anchor, *rest]:
            fill.extend(enc(pool[j] + "\n\n"))
            if len(fill) >= need:
                break
        if len(fill) < need:
            raise ValueError("insufficient disjoint filler tokens")
        ids = fill[:need] + ids
    if not ids:
        raise ValueError("empty prompt")
    return ids


def probability(logits, T):
    return (logits.float() / T).softmax(-1)


def sample(p, generator):
    return torch.multinomial(p, 1, generator=generator)
