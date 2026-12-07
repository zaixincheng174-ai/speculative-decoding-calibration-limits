"""Float32 gate underflows and frozen transfer losses on every held-out domain."""

import json
from pathlib import Path
import torch
from torch.nn.functional import softplus
from calibration import standardize

ROOT = Path(__file__).resolve().parents[1] / "results"


def read_rows(p):
    with p.open() as f:
        return list(map(json.loads, f))


def slope_inputs(features, spec):
    x = torch.as_tensor(features, dtype=torch.float32)
    theta = torch.tensor(spec["theta"], device=x.device, dtype=torch.float32)
    phi = standardize(
        x,
        torch.tensor(spec["feature_mean"], device=x.device),
        torch.tensor(spec["feature_scale"], device=x.device),
    )
    return torch.stack([(phi * w[:5]).sum(-1) + w[5] for w in theta], -1)


def main():
    result = {}
    for fam in ("qwen3_cross", "kivi3"):
        p = ROOT / fam
        features = {}
        for file in sorted((p / "shards").glob("*.jsonl")):
            for r in read_rows(file):
                if r["T"] == 1:
                    features[r["index"], r["position"]] = r
        for domain in ("wikitext", "gsm8k", "mbpp"):
            folder = p / "fits/1.0" / ("transfer_" + domain)
            scores = read_rows(folder / "test_positions.jsonl")
            spec = json.loads((folder / "frozen.json").read_text())
            train = [
                r["features"]
                for r in features.values()
                if r["split"] == "train" and r["domain"] != domain
            ]
            test = [features[r["index"], r["position"]]["features"] for r in scores]
            assert len(test) == 320 and len(train) == 960
            item = dict(
                n=320,
                training_positions=960,
                mean_tv={
                    k: sum(r[k] for r in scores) / len(scores)
                    for k in ("Raw", "Global-Temp", "Cond-Temp", "Global-Monotone", "Cond-Monotone")
                },
            )
            for method in ("Cond-Temp", "Cond-Monotone"):
                a = slope_inputs(train, spec[method])
                b = slope_inputs(test, spec[method])
                slopes = softplus(b)
                zero = (slopes == 0).any(1)
                outside = ((b < a.amin(0)) | (b > a.amax(0))).any(1)
                loss = torch.tensor([r[method] - r["Raw"] for r in scores], dtype=torch.float64)
                split = lambda mask: dict(
                    positions=int(mask.sum()),
                    mean_excess_tv=float(loss[mask].mean()) if mask.any() else None,
                    contribution_to_total_mean=float(loss[mask].sum() / len(loss)),
                )
                item[method] = dict(
                    preactivation_train_min=a.amin(0).tolist(),
                    preactivation_train_max=a.amax(0).tolist(),
                    train_quantile_01_99=torch.quantile(a, torch.tensor([0.01, 0.99]), dim=0).tolist(),
                    test_slope_zero_counts=(slopes == 0).sum(0).tolist(),
                    test_slope_zero_fractions=(slopes == 0).double().mean(0).tolist(),
                    outside_training_range=((b < a.amin(0)) | (b > a.amax(0))).sum(0).tolist(),
                    excess_tv_over_raw=float(loss.mean()),
                    with_zero_slope=split(zero),
                    no_zero_slope=split(~zero),
                    outside_training_range_without_underflow=split(outside & ~zero),
                    inside_training_range_without_underflow=split(~outside & ~zero),
                )
            result[fam + "/" + domain] = item
    assert result["qwen3_cross/wikitext"]["Cond-Temp"]["test_slope_zero_counts"] == [0]
    assert result["kivi3/wikitext"]["Cond-Monotone"]["test_slope_zero_counts"][0] == 165
    (ROOT / "stage3/ood_breakdown.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
