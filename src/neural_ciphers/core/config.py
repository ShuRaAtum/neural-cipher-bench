# SPDX-License-Identifier: GPL-3.0-or-later
"""Injected configuration for all neural cipher modules.

DTYPE / DEVICE / c_parameter / epsilon must never be module-level
globals (the reference `nn_aes.py:13-14` hardcodes them); they are injected via
a single immutable :class:`NeuralConfig` object instead.

Mathematical note: with ``c_parameter == 1.0`` the corner network
is an *integer* network (weights ±1, integer biases, one-hot {0,1} activations),
so any dtype that encodes small integers exactly (fp16/fp32/int8/int16) yields a
bit-exact cipher. The dtype here is an *encoding*, not a lossy quantisation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


def default_device() -> torch.device:
    """Best available accelerator: cuda > mps > cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass(frozen=True)
class NeuralConfig:
    """Immutable configuration injected into every core layer / cipher.

    Attributes:
        dtype:        Torch dtype used to *encode* the integer network (default fp16).
        device:       Torch device; defaults to :func:`default_device`.
        c_parameter:  Corner-function scale ``c``. ``1.0`` (benchmark default) keeps
                      all weights ±1 and biases integer.
        epsilon:      Protection parameter for ClippingLayer / SumBumpsLayer.
                      Constraint: must be 1/4 (see core/layers.py).
    """

    dtype: torch.dtype = torch.float16
    device: torch.device = field(default_factory=default_device)
    c_parameter: float = 1.0
    epsilon: float = 0.25

    def __post_init__(self) -> None:
        if not isinstance(self.device, torch.device):
            object.__setattr__(self, "device", torch.device(self.device))

    def tensor(self, array) -> torch.Tensor:
        """Encode a numpy array / nested list as a fixed (non-grad) tensor."""
        return torch.tensor(
            np.asarray(array), dtype=self.dtype, device=self.device, requires_grad=False
        )

    @property
    def precision_tag(self) -> str:
        """Schema `precision` string for this encoding (e.g. 'fp16')."""
        return {
            torch.float16: "fp16",
            torch.bfloat16: "bf16",
            torch.float32: "fp32",
            torch.float64: "fp64",
            torch.int8: "int8",
            torch.int16: "int16",
        }.get(self.dtype, str(self.dtype).replace("torch.", ""))


PRECISION_DTYPES = {
    "fp16": torch.float16,
    "fp32": torch.float32,
    "fp64": torch.float64,
    "bf16": torch.bfloat16,
}
