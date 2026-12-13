# SPDX-License-Identifier: GPL-3.0-or-later
# Derived from `nn_aes.py` of "Deep Neural Cryptography"
# (D. Gérault, A. Hambitzer, E. Ronen, A. Shamir, https://eprint.iacr.org/2025/288).
# Original code © the original authors, licensed GPL-3.0.
"""Shared neural layers: ClippingLayer, SumBumpsLayer, ARK (XOR neuron), corner ops."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from neural_ciphers.core.config import NeuralConfig
from neural_ciphers.core.corners import build_xor_weights_and_biases


def _check_epsilon(epsilon: float, layer: str) -> None:
    # epsilon == 1/4 is exactly representable in fp16 and keeps every intermediate
    # value of the protection layers on the fixed-point grid k/4 (scale-4 fixed
    # and break the bit-exact encoding, producing an incorrect cipher.
    assert epsilon == 1 / 4, (
        f"{layer}: untested epsilon={epsilon}. Some values of epsilon, such as 1/3, "
        "cause numerical precision issues and result in an incorrect implementation "
        "of the cryptographic primitive. If changing epsilon, ensure that "
        "ClippingLayer(eps)(x) == x and SumBumpsLayer(eps)(x) == 0 for x containing "
        "0s and 1s only."
    )


class ClippingLayer(nn.Module):
    """Step function with parameter epsilon as defined in the paper.

    Identity on exact 0/1 inputs; snaps inputs within epsilon of {0, 1} back onto
    {0, 1}. Two parallel ReLUs -> counts as ONE ReLU depth level.
    """

    def __init__(self, epsilon: float = 1 / 4, dtype: Optional[torch.dtype] = None):
        _check_epsilon(epsilon, "ClippingLayer")
        super().__init__()
        self.register_buffer("epsilon", torch.tensor(epsilon, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.div(
            torch.sub(
                F.relu(torch.sub(x, self.epsilon)),
                F.relu(torch.sub(x, 1 - self.epsilon)),
            ),
            (1 - 2 * self.epsilon),
        )


class SumBumpsLayer(nn.Module):
    """Sum-of-bumps function with parameter epsilon as defined in the paper.

    Returns 0 for exact 0/1 inputs and a positive penalty otherwise (used by the
    protected forward pass to blank outputs of non-boolean probing inputs).
    Parallel ReLUs -> ONE ReLU depth level.
    """

    def __init__(self, epsilon: float = 1 / 4, dtype: Optional[torch.dtype] = None):
        _check_epsilon(epsilon, "SumBumpsLayer")
        super().__init__()
        self.register_buffer("epsilon", torch.tensor(epsilon, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.mul(
            torch.add(
                F.relu(torch.sub(x, 1)),
                torch.sub(
                    torch.sub(F.relu(x), F.relu(torch.sub(x, self.epsilon))),
                    F.relu(torch.sub(x, 1 - self.epsilon)),
                ),
            ),
            1 / self.epsilon,
        ).sum(-1)


class ARK(nn.Module):
    """AddRoundKey: elementwise 2-input XOR via two corner neurons per bit.

    Weights come from :func:`build_xor_weights_and_biases`; the XOR result is the
    sum of the two ReLU corner outputs (exactly one fires on 0/1 inputs).
    """

    def __init__(self, config: NeuralConfig):
        super().__init__()
        w, b = build_xor_weights_and_biases(config.c_parameter)
        self.register_buffer("xorw", config.tensor(w))  # (2, 2)
        self.register_buffer("xorb", config.tensor(b))  # (2,)

    def forward(self, state: torch.Tensor, round_key: torch.Tensor) -> torch.Tensor:
        corner_0 = self.xorw[0, 0] * state + self.xorw[0, 1] * round_key + self.xorb[0]
        corner_1 = self.xorw[1, 0] * state + self.xorw[1, 1] * round_key + self.xorb[1]
        return F.relu(corner_0) + F.relu(corner_1)


def apply_corner_op(
    x: torch.Tensor,
    w0: torch.Tensor,
    b0: torch.Tensor,
    w1: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """ReLU corner layer followed by either a plain sum (XOR read-out) or a
    linear mapping (table read-out). This is the universal 2-layer gadget of the
    corner framework."""
    h0 = F.relu(F.linear(x, w0, b0))
    if w1 is None:
        return h0.sum(dim=-1)
    return F.linear(h0, w1)
