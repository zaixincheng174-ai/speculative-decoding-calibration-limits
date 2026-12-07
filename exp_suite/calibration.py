"""Identical draft-only maps for training, forward scoring and the live proposal law."""

from contextlib import nullcontext

import torch
import torch.nn.functional as F

from experiment_common import features

METHODS = ("Raw", "Global-Temp", "Cond-Temp", "Global-Monotone", "Cond-Monotone")


def dimensions(method):
    if method not in METHODS:
        raise ValueError(method)
    return (2 if "Monotone" in method else 1, 6 if method.startswith("Cond") else 1)


def standardize(phi, mean, scale):
    return torch.cat((phi[..., :1], (phi[..., 1:] - mean[1:]) / scale[1:]), -1)


def warp(z, phi, method, theta, knot, T):
    if method == "Raw":
        return z / T

    def slope(row):
        if method.startswith("Cond"):
            return F.softplus((phi * row[:5]).sum(-1, keepdim=True) + row[5])
        return F.softplus(row[0])

    d = z.amax(dim=-1, keepdim=True) - z
    first = slope(theta[0])
    if method.endswith("Temp"):
        return -d * first
    second = slope(theta[1])
    # This hinge form gives exactly the temperature logits for duplicated rows
    # while preserving distinct derivatives for both slopes at the warm start.
    return -d * first - (d - knot).clamp_min(0) * (second - first)


def embed_temperature(theta):
    if theta.ndim != 2 or theta.shape[0] != 1:
        raise ValueError("expected a single temperature coefficient row")
    return theta.detach().repeat(2, 1)


class Frozen:
    def __init__(self, spec, device):
        self.method = spec["method"]
        self.T = spec["T"]
        self.knot = spec["knot"]
        self.theta = torch.tensor(spec["theta"], device=device, dtype=torch.float32)
        self.mean = torch.tensor(spec["feature_mean"], device=device, dtype=torch.float32)
        self.scale = torch.tensor(spec["feature_scale"], device=device, dtype=torch.float32)

    def __call__(self, z, timer=None):
        section = timer.section if timer else lambda _: nullcontext()
        z = z.float()
        phi = None
        if self.method.startswith("Cond"):
            with section("features"):
                phi = standardize(features(z), self.mean, self.scale)
        with section("logit_warp"):
            warped = warp(z, phi, self.method, self.theta, self.knot, self.T)
        with section("draft_softmax"):
            return warped.softmax(-1)
