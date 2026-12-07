"""Stage B. Fit on training prompts, freeze by validation, then score held-out prompts."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

from calibration import embed_temperature, METHODS, dimensions, standardize, warp
from experiment_common import DOMAINS, PAIRS, write_json
from layercake import cert_global_temp, solve_tie_floor


class Records:
    def __init__(self, directory, T, device):
        self.meta = []
        self.oracle = []
        self.floor = []
        target = []
        draft = []
        phi = []
        for path in sorted((directory / "shards").glob("*.pt")):
            sh = torch.load(path, map_location="cpu", weights_only=True)
            base = sh["target"]
            dr = sh["draft"]
            rows = [json.loads(s) for s in path.with_suffix(".jsonl").read_text().splitlines()]
            native = [r for r in rows if r["T"] == 1.0]
            by_step = {r["position"]: r for r in rows if r["T"] == T}
            assert len(native) == len(base) == len(dr) == 8
            for i, r in enumerate(native):
                self.meta.append({k: r[k] for k in ("id", "index", "domain", "split", "position")})
                phi.append(r["features"])
                if r["position"] in by_step:
                    rr = by_step[r["position"]]
                    self.oracle.append(rr["d_temp"]["ub"])
                    self.floor.append(rr["d_tie"]["P"])
                else:
                    # R010 temperature-specific targets reuse the original held-out trajectories.
                    p = softmax(base[i].double().numpy() / T)
                    z = dr[i].double().numpy()
                    self.oracle.append(cert_global_temp(p, z, beta_init=1.0 / T)["ub"])
                    ids = np.argsort(-z, kind="stable")
                    a = np.r_[np.diff(z[ids]) != 0, True]
                    self.floor.append(solve_tie_floor(p[ids], np.ones(len(z), int), a)["P"])
            target.append(base)
            draft.append(dr)
        if len(self.meta) != 2880:
            raise ValueError(f"incomplete Stage A capture for {directory}")
        self.b = torch.cat(target).to(device)
        self.z = torch.cat(draft).to(device)
        self.phi = torch.tensor(phi, device=device, dtype=torch.float32)
        self.oracle = np.asarray(self.oracle)
        self.floor = np.asarray(self.floor)


def tv(data, indices, phi, method, theta, knot, T):
    z = data.z[indices].float()
    target = (data.b[indices].float() / T).softmax(-1)
    pred = warp(z, phi[indices], method, theta, knot, T).softmax(-1)
    return 0.5 * (target - pred).abs().sum(-1)


@torch.no_grad()
def score(data, ids, phi, method, theta, knot, T):
    return torch.cat([tv(data, b, phi, method, theta, knot, T) for b in ids.split(32)])


def fit(data, train, val, phi, method, T, knot, decay, restart, steps=400, initial=None):
    device = data.z.device
    gen = torch.Generator(device=device).manual_seed(42 + restart)
    theta = torch.zeros(dimensions(method), device=device)
    theta[:, -1] = math.log(math.expm1(1 / T))
    if initial is not None:
        if restart != 0 or initial.shape != theta.shape:
            raise ValueError("invalid temperature warm start")
        theta.copy_(initial)
    if restart:
        theta += 0.2 * torch.randn(theta.shape, device=device, generator=gen)
    theta.requires_grad_()
    opt = torch.optim.AdamW([theta], lr=0.035, weight_decay=0.0)
    for _ in range(steps):
        i = train[torch.randint(len(train), (16,), generator=gen, device=device)]
        loss = tv(data, i, phi, method, theta, knot, T).mean() + 0.5 * decay * theta.square().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    # Full empirical objective in bounded-memory chunks, including the selected L2 penalty.
    opt = torch.optim.LBFGS([theta], max_iter=30, line_search_fn="strong_wolfe", tolerance_grad=1e-7)

    def closure():
        opt.zero_grad()
        value = theta.new_zeros(())
        for i in train.split(32):
            term = tv(data, i, phi, method, theta, knot, T).sum() / len(train)
            term.backward()
            value += term.detach()
        reg = 0.5 * decay * theta.square().sum()
        reg.backward()
        return value + reg.detach()

    opt.step(closure)
    final_loss = float(closure())
    grad_inf = float(theta.grad.abs().max())
    grad_l2 = float(theta.grad.norm())
    state = opt.state[theta]
    config = opt.param_groups[0]
    if grad_inf <= config["tolerance_grad"]:
        status = "gradient_tolerance_met"
    elif state["n_iter"] >= config["max_iter"]:
        status = "iteration_limit"
    elif state["func_evals"] >= config["max_eval"]:
        status = "evaluation_limit"
    else:
        status = "stopped_before_limit"
    if not all(map(math.isfinite, (final_loss, grad_inf, grad_l2))):
        raise ArithmeticError("nonfinite L-BFGS diagnostic")
    diagnostic = dict(
        status=status,
        gradient_inf=grad_inf,
        gradient_l2=grad_l2,
        objective=final_loss,
        iterations=state["n_iter"],
        evaluations=state["func_evals"],
        max_iter=config["max_iter"],
    )
    v = float(score(data, val, phi, method, theta, knot, T).mean())
    if not math.isfinite(v):
        raise ArithmeticError("nonfinite validation objective")
    return v, theta.detach(), diagnostic


def bootstrap(meta, metrics):
    ids = sorted({r["index"] for r in meta})
    groups = np.array([[i for i, r in enumerate(meta) if r["index"] == pid] for pid in ids])
    if groups.shape != (len(ids), 8):
        raise ValueError("expected eight paired positions per prompt")
    rng = np.random.default_rng(42)
    draws = rng.integers(len(ids), size=(10000, len(ids)))
    out = {}
    for key, values in metrics.items():
        cluster = np.asarray(values)[groups].mean(1)
        ci = np.quantile(cluster[draws].mean(1), [0.025, 0.975])
        out[key] = dict(mean=float(cluster.mean()), ci95=ci.tolist())
    return out


def study(data, T, directory, heldout=None):
    directory.mkdir(parents=True, exist_ok=True)

    def subset(split):
        keep = [
            i
            for i, r in enumerate(data.meta)
            if r["split"] == split and (heldout is None or (r["domain"] == heldout) == (split == "test"))
        ]
        return torch.tensor(keep, device=data.z.device)

    train, val, test = map(subset, ["train", "val", "test"])
    mean = data.phi[train].mean(0)
    scale = data.phi[train].std(0, unbiased=False)
    scale = torch.where(scale > 1e-8, scale, torch.ones_like(scale))
    phi = standardize(data.phi, mean, scale)
    selected = {}
    validation = {}
    trials = []
    for method in METHODS:
        best = math.inf
        choice = None
        embedding = None
        source = "raw"
        if method == "Raw":
            theta = data.z.new_empty(0, dtype=torch.float32)
            best = float(score(data, val, phi, method, theta, 1.0, T).mean())
            choice = (theta, 1.0, 0.0, 0)
        else:
            source = "optimized"
            if "Monotone" in method:
                parent = method.replace("Monotone", "Temp")
                embedding = embed_temperature(
                    torch.tensor(selected[parent]["theta"], device=data.z.device)
                )
                best = float(score(data, val, phi, method, embedding, 1.0, T).mean())
                if best != validation[parent]:
                    raise ArithmeticError(f"{method} failed to reproduce its selected temperature")
                choice = (embedding, 1.0, selected[parent]["decay"], None)
                source = "exact_embedding"
                trials.append(dict(method=method, source=source, parent=parent, val_tv=best, knot=1.0))
            for knot in [1.0, 2.0, 4.0, 8.0] if "Monotone" in method else [1.0]:
                for decay in (0.0, 1e-4, 1e-3, 1e-2):
                    for restart in range(3):
                        initial = embedding if restart == 0 else None
                        v, theta, diagnostic = fit(
                            data, train, val, phi, method, T, knot, decay, restart, initial=initial
                        )
                        trials.append(
                            dict(
                                method=method,
                                knot=knot,
                                decay=decay,
                                restart=restart,
                                val_tv=v,
                                source="optimized",
                                initialization="embedding"
                                if initial is not None
                                else ("raw" if restart == 0 else "random"),
                                lbfgs=diagnostic,
                            )
                        )
                        if v < best:
                            best = v
                            source = "optimized"
                            choice = (theta, knot, decay, restart)
        theta, knot, decay, restart = choice
        selected[method] = dict(
            method=method,
            T=T,
            theta=theta.tolist(),
            knot=knot,
            decay=decay,
            restart=restart,
            feature_mean=mean.tolist(),
            feature_scale=scale.tolist(),
            validation_tv=best,
            source=source,
        )
        validation[method] = best
    write_json(directory / "frozen.json", selected)
    write_json(
        directory / "validation.json",
        dict(val_gain=validation["Cond-Temp"] - validation["Cond-Monotone"], trials=trials),
    )
    losses = {}
    for method, s in selected.items():
        theta = torch.tensor(s["theta"], device=data.z.device)
        losses[method] = score(data, test, phi, method, theta, s["knot"], T).cpu().numpy().astype(float)
    ix = test.cpu().numpy()
    meta = [data.meta[i] for i in ix]
    temp = data.oracle[ix]
    ct = losses["Cond-Temp"]
    cm = losses["Cond-Monotone"]
    metrics = {
        "T_minus_M": ct - cm,
        "dtemp_minus_M": temp - cm,
        "T_minus_dtemp": ct - temp,
        "Raw_minus_T": losses["Raw"] - ct,
        "GT_minus_GM": losses["Global-Temp"] - losses["Global-Monotone"],
        "G": temp - data.floor[ix],
    }
    result = bootstrap(meta, metrics)
    lo, hi = result["T_minus_M"]["ci95"]
    result["decision_at_0.005"] = "above" if lo > 0.005 else "below" if hi < 0.005 else "inconclusive"
    result["prompts"] = len({r["index"] for r in meta})
    write_json(directory / "test_summary.json", result)
    with (directory / "test_positions.jsonl").open("w") as f:
        for i, r in enumerate(meta):
            f.write(
                json.dumps(
                    dict(
                        **r,
                        T=T,
                        d_temp=temp[i],
                        d_tie=data.floor[ix[i]],
                        **{k: float(x[i]) for k, x in losses.items()},
                    )
                )
                + "\n"
            )


def run(family, T, out, transfer=True):
    data = Records(out / family, T, "cuda")
    directory = out / family / "fits" / str(T)
    study(data, T, directory)
    if transfer and family in ("qwen3_cross", "kivi3") and T == 1:
        for domain in DOMAINS:
            study(data, T, directory / ("transfer_" + domain), domain)


def second_pair(out):
    scores = {}
    for family in PAIRS:
        if family == "qwen3_cross":
            continue
        p = out / family / "fits/1.0/validation.json"
        scores[family] = json.loads(p.read_text())["val_gain"]
    winner = max(scores, key=scores.get)
    return winner if scores[winner] > 0.005 else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--family", choices=["all", *PAIRS], default="all")
    ap.add_argument("--temperature", nargs="+", type=float, choices=[0.6, 1.0])
    a = ap.parse_args()
    for f in PAIRS if a.family == "all" else [a.family]:
        for T in a.temperature or ([1.0, 0.6] if f == "qwen3_cross" else [1.0]):
            run(f, T, a.out)
    if a.family == "all" and a.temperature is None:
        winner = second_pair(a.out)
        if winner:
            run(winner, 0.6, a.out, transfer=False)
        write_json(
            a.out / "r010_gate.json",
            dict(selected=winner, threshold=0.005, source="T=1 prompt-disjoint validation"),
        )
