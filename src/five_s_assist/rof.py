"""ROF-V1 on frozen patch and text embeddings."""

import torch
from torch import nn

from .training.losses import masked_loss as multitask_loss


class ROF(nn.Module):
    def __init__(self, visual_dim, text_dim, hidden=256, heads=8, dropout=0.1):
        super().__init__()
        self.visual = nn.Linear(visual_dim, hidden)
        self.text = nn.Linear(text_dim, hidden)
        self.attention = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.fusion = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout)
        )
        self.observable = nn.Linear(hidden, 1)
        self.compliant = nn.Linear(hidden, 1)

    def forward(self, patches, text, *, return_attention=False):
        if return_attention and self.training:
            raise ValueError("Attention weights are available in evaluation mode only")
        visual = self.visual(patches)
        query = self.text(text).unsqueeze(1)
        attended, weights = self.attention(
            query, visual, visual, need_weights=return_attention, average_attn_weights=False
        )
        fused = self.fusion(torch.cat([query.squeeze(1), attended.squeeze(1)], dim=-1))
        logits = self.observable(fused).squeeze(-1), self.compliant(fused).squeeze(-1)
        if return_attention:
            return (*logits, weights.squeeze(2))
        return logits


def masked_loss(outputs, observable, compliant, weight=1.0):
    """Compatibility interface for batches containing only applicable rows."""
    mask = observable.bool()
    targets = torch.where(mask, compliant, torch.zeros_like(compliant))
    return multitask_loss(outputs, observable, targets, torch.ones_like(mask), mask, weight).total


def predict(outputs, observability_threshold=0.5, compliance_threshold=0.5):
    observable, compliant = (x.sigmoid() for x in outputs)
    return torch.where(observable < observability_threshold, 2,
                       torch.where(compliant >= compliance_threshold, 0, 1))
