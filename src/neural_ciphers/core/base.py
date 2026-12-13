# SPDX-License-Identifier: GPL-3.0-or-later
# Hook structure derived from `NeuralAESImplementation` in `nn_aes.py` of
# "Deep Neural Cryptography" (D. Gérault, A. Hambitzer, E. Ronen, A. Shamir,
# https://eprint.iacr.org/2025/288). Original code © the original authors, GPL-3.0.
"""NeuralCipherBase — abstract base every cipher ref inherits.

New ciphers implement ONLY the hooks below on top of the shared corner/XOR/linear
utilities; they never re-create the framework:

    sub_bytes(state, inverse=False)   S-box layer (corner expansion + linear read-out)
    permute(state, inverse=False)     bit/byte permutation — pure indexing, 0 params
    diffuse(state, inverse=False)     linear diffusion (GF-mul / XOR-matrix + XOR corners)
    round(state, final=False, inverse=False)
                                      default composition permute∘sub_bytes∘diffuse
                                      (inverse: diffuse⁻¹∘sub_bytes⁻¹∘permute⁻¹)
    encrypt(state_tensor) / decrypt(state_tensor)
                                      full pipeline over (batch, block_bits) 0/1 tensors

The base provides: injected NeuralConfig, round-key buffer registration, the
2-input XOR AddRoundKey (`ark`), 4-input XOR corner weights (`xor4w/xor4b`),
`apply_corner_op`, and the (un)protected forward dispatch.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from neural_ciphers.core.config import NeuralConfig
from neural_ciphers.core.corners import build_xor4_weights_and_biases
from neural_ciphers.core.layers import ARK, ClippingLayer, SumBumpsLayer, apply_corner_op

DIRECTIONS = ("Encryption", "Decryption")


class NeuralCipherBase(nn.Module):
    """Abstract neural cipher. Subclasses set `cipher_name`, `block_bits`,
    `implementation` and implement the hooks documented in the module docstring."""

    cipher_name: str = "?"
    implementation: str = "?"
    block_bits: int = 128

    def __init__(
        self,
        round_keys_binary: np.ndarray,
        direction: str = "Encryption",
        config: Optional[NeuralConfig] = None,
        number_of_rounds: int = 0,
        protected: bool = False,
    ):
        """
        Args:
            round_keys_binary: host-side (numpy) binary round keys, shape
                (n_round_keys, *state_shape) — computed by `keyschedule/`,
                injected here as the only key-dependent tensor.
            direction: 'Encryption' or 'Decryption'.
            config: injected NeuralConfig (dtype/device/c_parameter/epsilon).
            number_of_rounds: cipher round count.
            protected: apply the paper's protection (ClippingLayer + SumBumps).
        """
        super().__init__()
        if direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
        self.config = config if config is not None else NeuralConfig()
        self.direction = direction
        self.number_of_rounds = number_of_rounds
        self.protected = protected
        self.c_parameter = self.config.c_parameter

        # Round keys: axis 1 broadcasts over the batch dimension of the state.
        rk = np.asarray(round_keys_binary)
        self.register_buffer(
            "buff_round_keys", self.config.tensor(rk).unsqueeze(1)
        )

        # AddRoundKey (2-input XOR corners) and 4-input XOR corners for diffusion.
        self.ark = ARK(self.config)
        xor4w, xor4b = build_xor4_weights_and_biases(self.c_parameter)
        self.register_buffer("xor4w", self.config.tensor(xor4w))
        self.register_buffer("xor4b", self.config.tensor(xor4b))

        if protected:
            self.sum_bumps = SumBumpsLayer(self.config.epsilon, dtype=self.config.dtype)
            self.step = ClippingLayer(self.config.epsilon, dtype=self.config.dtype)

    # ---- shared gadgets -------------------------------------------------
    def _buffer(self, name: str, array) -> torch.Tensor:
        """Register a fixed weight/bias buffer encoded via the injected config."""
        self.register_buffer(name, self.config.tensor(array))
        return getattr(self, name)

    @staticmethod
    def apply_op(x, w0, b0, w1=None):
        """Corner layer + read-out (see core.layers.apply_corner_op)."""
        return apply_corner_op(x, w0, b0, w1)

    def xor4(self, stacked: torch.Tensor) -> torch.Tensor:
        """4-input XOR over the last axis (size 4) via corner neurons."""
        return apply_corner_op(stacked, self.xor4w, self.xor4b)

    # ---- hooks to implement per cipher ----------------------------------
    def sub_bytes(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        raise NotImplementedError

    def permute(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        raise NotImplementedError

    def diffuse(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        raise NotImplementedError

    def round(self, state: torch.Tensor, final: bool = False, inverse: bool = False) -> torch.Tensor:
        """Default SPN round composition; override for fused variants."""
        if not inverse:
            state = self.permute(state)
            state = self.sub_bytes(state)
            if not final:
                state = self.diffuse(state)
            return state
        if not final:
            state = self.diffuse(state, inverse=True)
        state = self.sub_bytes(state, inverse=True)
        state = self.permute(state, inverse=True)
        return state

    def encrypt(self, state_tensor: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def decrypt(self, state_tensor: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def complexity_report(self):
        """Return a core.complexity.ComplexityReport for this instance."""
        raise NotImplementedError

    # ---- forward dispatch ------------------------------------------------
    def _apply_direction(self, x: torch.Tensor) -> torch.Tensor:
        return self.encrypt(x) if self.direction == "Encryption" else self.decrypt(x)

    def forward(self, state_tensor: torch.Tensor) -> torch.Tensor:
        """Apply the cipher to a (batch, block_bits) 0/1 tensor."""
        if not self.protected:
            return self._apply_direction(state_tensor)
        bumps = self.sum_bumps(state_tensor)
        out = self._apply_direction(self.step(state_tensor))
        return F.relu(torch.sub(out, bumps[:, None]))
