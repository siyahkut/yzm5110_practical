"""One masked BCE implementation for training and the legacy ROF wrapper."""

import math
from typing import NamedTuple

import torch
from torch.nn import functional as F


class Losses(NamedTuple):
    total: torch.Tensor
    observability: torch.Tensor
    compliance: torch.Tensor


def masked_loss(outputs, observable, compliant, observability_mask, compliance_mask, weight=1.0):
    o, c = outputs
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("Compliance weight must be finite and nonnegative")
    if o.ndim != 1 or not o.numel() or c.shape != o.shape:
        raise ValueError("Expected two nonempty [B] logit vectors")
    for tensor in (o, c):
        if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
            raise FloatingPointError("Expected finite floating-point logits")
    for tensor in (observable, compliant, observability_mask, compliance_mask):
        if tensor.shape != o.shape or not ((tensor == 0) | (tensor == 1)).all():
            raise ValueError("Targets and masks must be binary [B] tensors")
    if not torch.equal(compliance_mask.bool(), observability_mask.bool() & observable.bool()):
        raise ValueError("Compliance mask must equal applicability times ground-truth observability")

    def component(logits, target, mask):
        values = F.binary_cross_entropy_with_logits(logits, target.float(), reduction="none")
        # With no supervision the numerator remains connected to logits with zero gradient.
        return (values * mask).sum() / mask.sum().clamp_min(1)

    obs = component(o, observable, observability_mask)
    comp = component(c, compliant, compliance_mask)
    total = obs + weight * comp
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite masked loss")
    return Losses(total, obs, comp)


class EpochLoss:
    def __init__(self, weight):
        self.weight = weight
        self.sums = [0.0, 0.0]
        self.counts = [0, 0]

    def add(self, losses, obs_count, comp_count):
        for i, count in enumerate((obs_count, comp_count)):
            self.sums[i] += losses[i + 1].item() * count
            self.counts[i] += count

    def result(self):
        obs, comp = [value / max(1, n) for value, n in zip(self.sums, self.counts)]
        return {"total_loss": obs + self.weight * comp, "observability_loss": obs,
                "compliance_loss": comp, "observability_count": self.counts[0],
                "compliance_count": self.counts[1]}
