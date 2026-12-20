"""ROF experiment model factory. Old checkpoint sidecars default to rof_v1."""

import torch
from torch import nn
from torch.nn import functional as F

from ..rof import ROF
from ..training.metrics import LABELS

VARIANTS = ("majority_class", "image_only", "text_only", "mean_concat", "rof_single_head", "rof_v1")


class Majority:
    def fit(self, rows):
        counts = dict.fromkeys(LABELS, 0)
        for row in rows:
            if row["split"] != "train":
                raise ValueError("Majority fitting requires train rows only")
            index = 2 if not row["observable_target"] else int(not row["compliance_target"])
            counts[LABELS[index]] += 1
        if not sum(counts.values()):
            raise ValueError("Empty training population")
        self.counts = counts
        self.selected = max(LABELS, key=counts.get)
        return self


class Pooled(nn.Module):
    def __init__(self, variant, visual_dim, text_dim, hidden, dropout, heads):
        super().__init__()
        self.variant = variant

        def project(width):
            return nn.Sequential(nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.GELU())

        if variant != "text_only":
            self.visual = project(visual_dim)
        if variant != "image_only":
            self.text = project(text_dim)
        if variant == "mean_concat":
            self.fusion = project(hidden * 2)
        self.dropout = nn.Dropout(dropout)
        self.observable = nn.Linear(hidden, 1)
        self.compliant = nn.Linear(hidden, 1)

    def forward(self, patches=None, text=None):
        if self.variant == "image_only":
            features = self.visual(patches.mean(1))
        elif self.variant == "text_only":
            features = self.text(text if text is not None else patches)
        else:
            features = self.fusion(torch.cat((self.visual(patches.mean(1)), self.text(text)), dim=-1))
        features = self.dropout(features)
        return self.observable(features).squeeze(-1), self.compliant(features).squeeze(-1)


class SingleHead(ROF):
    def __init__(self, **architecture):
        super().__init__(**architecture)
        del self.observable, self.compliant
        self.classifier = nn.Linear(architecture["hidden"], 3)

    def forward(self, patches, text):
        visual = self.visual(patches)
        query = self.text(text).unsqueeze(1)
        attended, _ = self.attention(query, visual, visual, need_weights=False, average_attn_weights=False)
        return self.classifier(self.fusion(torch.cat((query[:, 0], attended[:, 0]), dim=-1)))


def build(name, architecture):
    if name not in VARIANTS:
        raise ValueError(f"Unknown model: {name}")
    if name == "majority_class":
        return Majority()
    if name == "rof_v1":
        return ROF(**architecture)
    if name == "rof_single_head":
        return SingleHead(**architecture)
    return Pooled(name, **architecture)


def categorical_loss(logits, observable, compliant, active):
    if logits.shape != (len(active), 3) or not torch.isfinite(logits).all():
        raise FloatingPointError("Expected finite [B,3] logits")
    target = torch.where(observable.bool(), 1 - compliant.long(), 2)
    valid = active.bool()
    loss = F.cross_entropy(logits[valid], target[valid]) if valid.any() else logits[valid].sum()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite cross entropy")
    return loss


def diagnostics(logits):
    # Conditional softmax stays defined even when both observable probabilities underflow.
    return logits.softmax(-1)[:, :2].sum(-1), logits[:, :2].softmax(-1)[:, 0], logits.argmax(-1)
