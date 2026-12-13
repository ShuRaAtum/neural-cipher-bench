# SPDX-License-Identifier: GPL-3.0-or-later
# Built on the corner-function framework derived from `utils.py` / `nn_aes.py` of
# "Deep Neural Cryptography" (D. Gérault, A. Hambitzer, E. Ronen, A. Shamir,
# https://eprint.iacr.org/2025/288). Original code © the original authors, GPL-3.0.
"""Neural SM4 reference implementation.

SM4 (GB/T 32907-2016): 32-round unbalanced-Feistel-type cipher over four
32-bit words X0..X3:

    X_{i+4} = X_i ^ T(X_{i+1} ^ X_{i+2} ^ X_{i+3} ^ rk_i)
    T = L ∘ tau,  tau = bytewise S-box,
    L(B) = B ^ (B <<< 2) ^ (B <<< 10) ^ (B <<< 18) ^ (B <<< 24)

Operation -> network mapping:
  * input mix X1^X2^X3^rk : one 4-input XOR corner layer per bit (rk fused in).
  * tau                   : 256-corner one-hot expansion + S-box linear read-out.
  * rotations             : pure indexing — zero parameters, zero depth.
  * L (5-term XOR)        : fan-in 5 -> xor4 tree: xor4(B, B<<<2, B<<<10, B<<<18)
                            then 2-input XOR with B<<<24 (corner width control,
                            never instantiate 2^(5-1) corners).
  * Feistel combine ^ X0  : 2-input XOR corner layer.
  * final reversal R      : pure indexing.

Decryption is the identical structure with round keys in reverse order, so the
hooks take no inverse tables (`inverse` is accepted and ignored where SM4
reuses the forward transform).

State layout: input/output are (batch, 128) 0/1 tensors, bytes b0..b15 in
standard order, MSB first; internally four (batch, 32) big-endian bit words.
"""

from __future__ import annotations

from typing import Optional

import torch

from neural_ciphers.core.base import NeuralCipherBase
from neural_ciphers.core.complexity import ComplexityCounter, ComplexityReport
from neural_ciphers.core.config import NeuralConfig
from neural_ciphers.core.corners import build_256_corners
from neural_ciphers.core.linear import sbox_to_weights
from neural_ciphers.golden.sm4 import ROT_L, SBOX
from neural_ciphers.keyschedule.sm4 import round_keys_to_binary, sm4_round_keys

# Left-rotation by r on a 32-bit word as MSB-first bit indexing:
# bit j of (x <<< r) is bit (j + r) mod 32 of x.
_ROT_IDX = {r: [(j + r) % 32 for j in range(32)] for r in ROT_L}


class NeuralSM4(NeuralCipherBase):
    """Natural neural SM4 on the shared core hooks."""

    cipher_name = "SM4"
    implementation = "Natural"
    block_bits = 128

    def __init__(
        self,
        key,
        direction: str = "Encryption",
        config: Optional[NeuralConfig] = None,
        number_of_rounds: int = 32,
        protected: bool = False,
    ):
        super().__init__(
            round_keys_to_binary(sm4_round_keys(key)),
            direction=direction,
            config=config,
            number_of_rounds=number_of_rounds,
            protected=protected,
        )
        # One-hot corner expansion of a byte + S-box linear read-out.
        w, b = build_256_corners(self.c_parameter)
        self._buffer("byte_op_w", w)
        self._buffer("byte_op_b", b)
        self._buffer("sbw_s", sbox_to_weights(SBOX))

    # ---- key agility ------------------------------------------------------
    def set_key(self, key) -> None:
        """Re-key in place: classical key schedule on host, buffer upload.
        This is what `key_setup_ms` measures."""
        rk = round_keys_to_binary(sm4_round_keys(key))
        with torch.no_grad():
            self.buff_round_keys.copy_(
                torch.tensor(rk, dtype=self.buff_round_keys.dtype).unsqueeze(1)
            )

    # ---- hooks --------------------------------------------------------------
    def sub_bytes(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        """tau: bytewise S-box on (..., 32) words. SM4 decryption reuses the
        forward S-box (Feistel-type), so `inverse` is ignored."""
        shape = state.shape
        out = self.apply_op(state.reshape(-1, 4, 8), self.byte_op_w, self.byte_op_b, self.sbw_s)
        return out.reshape(shape)

    def permute(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        """Final reversal R over the (batch, 4, 32) word axis — pure indexing,
        zero parameters. Self-inverse."""
        return state[:, [3, 2, 1, 0]]

    def diffuse(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        """L(B) = B ^ B<<<2 ^ B<<<10 ^ B<<<18 ^ B<<<24 on a (batch, 32) word.

        Fan-in 5 is decomposed as an xor4 tree (4 terms) + a 2-input XOR with
        the fifth term. Rotations are pure indexing. Decryption reuses the
        forward L (Feistel-type), so `inverse` is ignored."""
        r2, r10, r18, r24 = (state[..., _ROT_IDX[r]] for r in ROT_L)
        u = self.xor4(torch.stack((state, r2, r10, r18), dim=-1))
        return self.ark(u, r24)

    # ---- full pipelines -----------------------------------------------------
    def _crypt(self, state_tensor: torch.Tensor, reverse_keys: bool) -> torch.Tensor:
        x = state_tensor.view(-1, 4, 32)
        x0, x1, x2, x3 = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
        R = self.number_of_rounds
        for i in range(R):
            rk = self.buff_round_keys[R - 1 - i if reverse_keys else i]  # (1, 32)
            t = self.xor4(torch.stack((x1, x2, x3, rk.expand_as(x1)), dim=-1))
            x0, x1, x2, x3 = x1, x2, x3, self.ark(x0, self.diffuse(self.sub_bytes(t)))
        return self.permute(torch.stack((x0, x1, x2, x3), dim=1)).reshape(-1, 128)

    def encrypt(self, state_tensor: torch.Tensor) -> torch.Tensor:
        return self._crypt(state_tensor, reverse_keys=False)

    def decrypt(self, state_tensor: torch.Tensor) -> torch.Tensor:
        return self._crypt(state_tensor, reverse_keys=True)

    def complexity_report(self) -> ComplexityReport:
        c = ComplexityCounter()
        R = self.number_of_rounds  # 32; encryption and decryption are identical

        # Stored parameters (unique buffers; round keys included, epsilon excluded).
        c.add_stored("byte_op", self.byte_op_w, self.byte_op_b)
        c.add_stored("ark_xor", self.ark.xorw, self.ark.xorb)
        c.add_stored("xor4", self.xor4w, self.xor4b)
        c.add_stored("round_keys", self.buff_round_keys)
        c.add_stored("sbw_s", self.sbw_s)

        # Input mix X1^X2^X3^rk: one xor4 corner per bit per round.
        # L tree: one xor4 corner per bit per round.
        c.add_linear(self.xor4w, applications=2 * 32 * R, corner_layer=True)
        # tau: 4 bytes per round — corner expansion + S-box read-out.
        c.add_linear(self.byte_op_w, applications=4 * R, corner_layer=True)
        c.add_linear(self.sbw_s, applications=4 * R)
        # 2-input XORs: L fifth term (B<<<24) + Feistel combine with X0.
        c.add_linear(self.ark.xorw, applications=2 * 32 * R, corner_layer=True)
        # Depth per round: input-mix xor4, tau corner, L xor4, L xor2, X0 xor2.
        c.add_relu_depth(5 * R)

        return c.report(self.cipher_name, self.implementation, self.direction)
