"""Attribute the mean predicted signal over a specified part of the target."""

from functools import lru_cache

import numpy as np
import torch
from scipy.special import roots_legendre


@lru_cache(maxsize=7)
def quadrature(order):
    """Return integration nodes and weights on the interval [0, 1]."""
    nodes, weights = roots_legendre(order)
    return (nodes + 1) / 2, weights / 2


def integrated_gradients(model, codes, start, end):
    """Return 256 signed base contributions and their completeness residual.

    Coordinates refer to the 256-base output, with an exclusive end. Only
    the central sequence varies along the integration path. If present, the
    two flanks retain their observed bases at every step. Supply an FP32
    model in evaluation mode and integer codes in A, C, G, T, N order.
    """
    if model.training or next(model.parameters()).dtype != torch.float32:
        raise ValueError("Use model.float().eval() for integrated gradients.")
    if not 0 <= start < end <= 256:
        raise ValueError("The readout must lie within the 256-base output.")
    device = next(model.parameters()).device
    codes = torch.as_tensor(codes, device=device)
    if codes.ndim != 1 or len(codes) not in (256, 512):
        raise ValueError("Pass one sequence of length 256 or 512.")
    if codes.is_floating_point() or not torch.all((codes >= 0) & (codes <= 4)):
        raise ValueError("Expected integer base codes 0 to 4.")
    flank = (len(codes) - 256) // 2
    observed = (codes[:, None] == torch.arange(4, device=device)).float()
    baseline = observed.clone()
    baseline[flank:flank + 256] = 0
    change = observed - baseline

    # A consistent FP32 forward pass matters when comparing gradients against
    # the difference between two nearby predictions.
    with torch.autocast(device_type=device.type, enabled=False):
        with torch.no_grad():
            signal = model.forward_one_hot(observed[None])[0, start:end].mean()
            background = model.forward_one_hot(baseline[None])[0, start:end].mean()
            difference = (signal - background).item()
        tolerance = 0.002 + 0.02 * abs(difference)

        for order in (32, 64, 128, 256, 512, 1024, 2048):
            nodes, weights = quadrature(order)
            gradient_sum = torch.zeros_like(change)
            for first in range(0, order, 4):
                alpha = torch.as_tensor(nodes[first:first+4], device=device, dtype=torch.float32)
                weight = torch.as_tensor(weights[first:first+4], device=device, dtype=torch.float32)
                with torch.enable_grad():
                    inputs = (baseline + alpha[:, None, None] * change).requires_grad_()
                    predictions = model.forward_one_hot(inputs)
                    readouts = predictions[:, start:end].mean(dim=1)
                    gradient = torch.autograd.grad(readouts.sum(), inputs)[0]
                gradient_sum += (gradient * weight[:, None, None]).sum(dim=0)
            scores = (gradient_sum * change).sum(dim=1)[flank:flank+256]
            residual = scores.sum().item() - difference
            if abs(residual) <= tolerance:
                return scores.detach().cpu().numpy(), residual
    raise RuntimeError(f"Integrated gradients failed the completeness check (residual {residual:g}).")
