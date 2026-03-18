"""Steering hooks and hidden state capture for transformer layers."""

import torch


def make_steering_hook(direction, alpha, device):
    """Forward hook: adds alpha * direction to last token position."""
    delta = alpha * direction

    def hook(module, input, output):
        if isinstance(output, tuple):
            steered = output[0].clone()
            steered[:, -1, :] += delta.to(steered.device, dtype=steered.dtype)
            return (steered,) + output[1:]
        steered = output.clone()
        steered[:, -1, :] += delta.to(steered.device, dtype=steered.dtype)
        return steered

    return hook


def make_multi_steering_hook(directions_and_alphas, device):
    """Forward hook: adds sum of alpha_i * direction_i to last token position.

    Args:
        directions_and_alphas: list of (direction_tensor, alpha_float)
        device: target device
    """
    deltas = [alpha * d for d, alpha in directions_and_alphas]

    def hook(module, input, output):
        if isinstance(output, tuple):
            steered = output[0].clone()
            for delta in deltas:
                steered[:, -1, :] += delta.to(steered.device, dtype=steered.dtype)
            return (steered,) + output[1:]
        steered = output.clone()
        for delta in deltas:
            steered[:, -1, :] += delta.to(steered.device, dtype=steered.dtype)
        return steered

    return hook
