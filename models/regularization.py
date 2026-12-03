"""Regularization methods for pretrained molecular models."""

import torch
from torch import nn


class L2SP:
    """L2 starting-point regularization for a pretrained encoder."""

    def __init__(self, encoder: nn.Module):
        self.reference = {
            name: param.detach().float().clone()
            for name, param in encoder.named_parameters()
        }

    def penalty(self, encoder: nn.Module):
        loss = torch.zeros(
            (),
            device=next(encoder.parameters()).device,
            dtype=torch.float32,
        )

        for name, param in encoder.named_parameters():
            if param.requires_grad:
                loss = loss + (
                    param.float() - self.reference[name]
                ).square().sum()

        return loss