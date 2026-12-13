# SPDX-License-Identifier: GPL-3.0-or-later
# Built on the corner-function framework derived from `utils.py` / `nn_aes.py` of
# "Deep Neural Cryptography" (D. Gérault, A. Hambitzer, E. Ronen, A. Shamir,
# https://eprint.iacr.org/2025/288). Original code © the original authors, GPL-3.0.
"""Neural ARIA-128 reference implementation.

Operation mapping onto the shared core:
  * substitution layers SL1/SL2 -> one 256-corner one-hot expansion per byte
    (shared `byte_op` corners) + per-position linear read-outs of the four
    RFC 5794 S-boxes SB1/SB2/SB3/SB4;
  * byte permutation           -> none (ARIA has no ShiftRows analogue; the
    `permute` hook is the identity, zero parameters);
  * diffusion layer A          -> 16x16 binary XOR matrix; every output byte
    is the XOR of SEVEN input bytes, so each is decomposed into an xor4 TREE
    (xor4 of 4 inputs, then xor4 of the result with the remaining 3) to avoid
    the 2^(n-1) corner blow-up of a fan-in-7 XOR: 8+8 corners
    per bit instead of 64.

ARIA is an involutional SPN (RFC 5794 §2.3.2): decryption is the *same*
network as encryption under the derived decryption round keys, so both
directions share one unrolled structure. SL2 == SL1^-1, hence the
`sub_bytes(state, inverse=True)` hook naturally selects the even-round layer.

State layout: input/output are (batch, 128) 0/1 tensors, RFC byte order
x0 || ... || x15, MSB first. Internally (batch, 16, 8).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from neural_ciphers.core.base import NeuralCipherBase
from neural_ciphers.core.complexity import ComplexityCounter, ComplexityReport
from neural_ciphers.core.config import NeuralConfig
from neural_ciphers.core.corners import build_256_corners
from neural_ciphers.core.linear import sbox_to_weights
from neural_ciphers.golden.aria import DIFFUSION, SB1, SB2, SB3, SB4
from neural_ciphers.keyschedule.aria import (
    aria128_decryption_round_keys,
    aria128_round_keys,
    round_keys_to_binary,
)

# xor4-tree split of the fan-in-7 diffusion rows: first 4 sources feed the
# level-1 xor4, the remaining 3 join its output in the level-2 xor4.
_DIFF_IDX1 = np.array([row[:4] for row in DIFFUSION])  # (16, 4)
_DIFF_IDX2 = np.array([row[4:] for row in DIFFUSION])  # (16, 3)


class NeuralARIA(NeuralCipherBase):
    """Natural neural ARIA-128 on the shared core hooks."""

    cipher_name = "ARIA-128"
    implementation = "Natural"
    block_bits = 128

    def __init__(
        self,
        key,
        direction: str = "Encryption",
        config: Optional[NeuralConfig] = None,
        number_of_rounds: int = 12,
        protected: bool = False,
    ):
        super().__init__(
            round_keys_to_binary(self._schedule(key, direction)),
            direction=direction,
            config=config,
            number_of_rounds=number_of_rounds,
            protected=protected,
        )
        # One-hot corner expansion of a byte (shared by all four S-box read-outs).
        w, b = build_256_corners(self.c_parameter)
        self._buffer("byte_op_w", w)
        self._buffer("byte_op_b", b)
        self._buffer("sb1w_s", sbox_to_weights(SB1))
        self._buffer("sb2w_s", sbox_to_weights(SB2))
        self._buffer("sb3w_s", sbox_to_weights(SB3))
        self._buffer("sb4w_s", sbox_to_weights(SB4))
        # Diffusion source indices (pure indexing constants, not parameters).
        self.register_buffer(
            "diff_idx1", torch.tensor(_DIFF_IDX1, dtype=torch.long, device=self.config.device)
        )
        self.register_buffer(
            "diff_idx2", torch.tensor(_DIFF_IDX2, dtype=torch.long, device=self.config.device)
        )

    @staticmethod
    def _schedule(key, direction: str) -> np.ndarray:
        """Direction-appropriate classical key schedule (host-side numpy)."""
        if direction == "Decryption":
            return aria128_decryption_round_keys(key)
        return aria128_round_keys(key)

    # ---- key agility ------------------------------------------------------
    def set_key(self, key) -> None:
        """Re-key in place: classical key schedule on host, buffer upload.
        This is what `key_setup_ms` measures."""
        rk = round_keys_to_binary(self._schedule(key, self.direction))
        with torch.no_grad():
            self.buff_round_keys.copy_(
                torch.tensor(rk, dtype=self.buff_round_keys.dtype).unsqueeze(1)
            )

    # ---- hooks --------------------------------------------------------------
    def permute(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        """ARIA has no byte permutation — identity, zero parameters."""
        return state

    def sub_bytes(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        """SL1 (inverse=False, odd rounds) / SL2 = SL1^-1 (inverse=True, even rounds).

        One shared corner expansion of all 16 bytes, then the four S-box
        read-outs on their byte positions (SL1: SB1 SB2 SB3 SB4 repeating).
        """
        all_corners = F.relu(F.linear(state, self.byte_op_w, self.byte_op_b))  # (batch, 16, 256)
        readouts = (self.sb1w_s, self.sb2w_s, self.sb3w_s, self.sb4w_s)
        if inverse:  # SL2: SB3 SB4 SB1 SB2 repeating
            readouts = (self.sb3w_s, self.sb4w_s, self.sb1w_s, self.sb2w_s)
        y = torch.stack(
            [F.linear(all_corners[:, t::4], w1) for t, w1 in enumerate(readouts)], dim=2
        )  # (batch, 4, 4, 8): [g, t] = byte 4g + t
        return y.reshape(-1, 16, 8)

    def diffuse(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        """Diffusion layer A (involution: A == A^-1, so `inverse` is moot).

        Fan-in-7 XOR per output byte as a two-level xor4 tree (module docstring).
        """
        lvl1 = state[:, self.diff_idx1].transpose(-1, -2)  # (batch, 16, 8, 4)
        t = self.xor4(lvl1)  # (batch, 16, 8)
        lvl2 = torch.cat(
            (state[:, self.diff_idx2].transpose(-1, -2), t.unsqueeze(-1)), dim=-1
        )  # (batch, 16, 8, 4)
        return self.xor4(lvl2)

    def round(self, state: torch.Tensor, final: bool = False, inverse: bool = False) -> torch.Tensor:
        """ARIA round; `inverse` selects the even-round substitution SL2."""
        state = self.permute(state)
        state = self.sub_bytes(state, inverse=inverse)
        if not final:
            state = self.diffuse(state)
        return state

    # ---- full pipeline --------------------------------------------------------
    def _randomize(self, state_tensor: torch.Tensor) -> torch.Tensor:
        """RFC 5794 data-randomizing part. Decryption is the identical process
        under the decryption round keys (injected per `direction`)."""
        state = state_tensor.view(-1, 16, 8)
        for r in range(1, self.number_of_rounds):  # rounds 1..11: FO / FE alternating
            state = self.ark(state, self.buff_round_keys[r - 1])
            state = self.round(state, inverse=(r % 2 == 0))
        state = self.ark(state, self.buff_round_keys[self.number_of_rounds - 1])
        state = self.round(state, final=True, inverse=True)  # round 12: SL2, no diffusion
        state = self.ark(state, self.buff_round_keys[self.number_of_rounds])
        return state.reshape(-1, 128)

    def encrypt(self, state_tensor: torch.Tensor) -> torch.Tensor:
        if self.direction != "Encryption":
            raise RuntimeError("model holds decryption round keys; construct with direction='Encryption'")
        return self._randomize(state_tensor)

    def decrypt(self, state_tensor: torch.Tensor) -> torch.Tensor:
        if self.direction != "Decryption":
            raise RuntimeError("model holds encryption round keys; construct with direction='Decryption'")
        return self._randomize(state_tensor)

    def complexity_report(self) -> ComplexityReport:
        c = ComplexityCounter()
        R = self.number_of_rounds  # 12: R-1 full rounds + final round (SL2 + key add)

        # Stored parameters (unique buffers; round keys included, index constants
        # and epsilon excluded — pure indexing carries no parameters).
        c.add_stored("byte_op", self.byte_op_w, self.byte_op_b)
        c.add_stored("ark_xor", self.ark.xorw, self.ark.xorb)
        c.add_stored("xor4", self.xor4w, self.xor4b)
        c.add_stored("round_keys", self.buff_round_keys)
        for name in ("sb1w_s", "sb2w_s", "sb3w_s", "sb4w_s"):
            c.add_stored(name, getattr(self, name))

        # ARK: R+1 applications, 128 bits each; W is (2, 2) per bit. 1 ReLU layer each.
        c.add_linear(self.ark.xorw, applications=128 * (R + 1), corner_layer=True)
        c.add_relu_depth(R + 1)

        # Substitution: one corner expansion x 16 bytes per round; each of the
        # four S-box read-outs covers 4 byte positions per round.
        c.add_linear(self.byte_op_w, applications=16 * R, corner_layer=True)
        for name in ("sb1w_s", "sb2w_s", "sb3w_s", "sb4w_s"):
            c.add_linear(getattr(self, name), applications=4 * R)
        c.add_relu_depth(R)

        # Diffusion A: R-1 applications; xor4 tree = 2 corner levels x 128 bits.
        c.add_linear(self.xor4w, applications=2 * 128 * (R - 1), corner_layer=True)
        c.add_relu_depth(2 * (R - 1))

        return c.report(self.cipher_name, self.implementation, self.direction)
