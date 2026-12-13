# SPDX-License-Identifier: GPL-3.0-or-later
# Built on the corner-function framework of "Deep Neural Cryptography"
# (D. Gérault, A. Hambitzer, E. Ronen, A. Shamir, https://eprint.iacr.org/2025/288).
# Original framework code © the original authors, GPL-3.0.
"""Neural Camellia-128 reference implementation.

Operation -> corner mapping:
  * key/branch/whitening XOR      -> 2-input XOR corners (`ark`)
  * S-boxes s1..s4 (s2/s3 output-rotations of s1, s4 input-rotation)
                                  -> one 256-corner one-hot expansion per byte
                                     + per-S-box linear read-out (`sbox_to_weights`)
  * P-function (byte XOR diffusion, fan-in 6/5 >= 5)
                                  -> xor4-tree decomposition:
                                     xor4 corners, then xor3 (fan-in 6) or
                                     xor2/ark (fan-in 5) corners
  * FL / FLINV bitwise AND, OR    -> corners of the boolean function
                                     (`get_f_corners`), key bits as inputs
  * FL 1-bit rotation, Feistel half-swap
                                  -> pure indexing, zero parameters

State layout: (batch, 128) 0/1 tensors, bytes in standard order, MSB first;
D1 = bits 0..63, D2 = bits 64..127 (matches golden/camellia.py).

Decryption is the identical dataflow with the subkeys permuted by
`DECRYPT_SUBKEY_ORDER` (RFC 3713 §2.3.3) — applied host-side at key setup,
so encrypt/decrypt share one network.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from neural_ciphers.core.base import NeuralCipherBase
from neural_ciphers.core.complexity import ComplexityCounter, ComplexityReport
from neural_ciphers.core.config import NeuralConfig
from neural_ciphers.core.corners import (
    build_256_corners,
    build_xor_n_weights_and_biases,
    get_corner_weights_and_biases,
    get_f_corners,
)
from neural_ciphers.core.linear import sbox_to_weights
from neural_ciphers.golden.camellia import (
    DECRYPT_SUBKEY_ORDER,
    SBOX1,
    SBOX2,
    SBOX3,
    SBOX4,
)
from neural_ciphers.keyschedule.camellia import camellia128_round_keys, subkeys_to_binary

# Output byte y_i = XOR of the four bytes _P_XOR4_IDX[i], then the remaining
# bytes _P_XOR3_* (y1..y4, fan-in 6) / _P_XOR2_IDX (y5..y8, fan-in 5).
_P_XOR4_IDX = [
    [0, 2, 3, 5], [0, 1, 3, 4], [0, 1, 2, 4], [1, 2, 3, 4],  # y1..y4
    [0, 1, 5, 6], [1, 2, 4, 6], [2, 3, 4, 5], [0, 3, 4, 5],  # y5..y8
]
_P_XOR3_B_IDX = [6, 6, 5, 5]  # y1..y4: second-stage input b
_P_XOR3_C_IDX = [7, 7, 7, 6]  # y1..y4: second-stage input c
_P_XOR2_IDX = [7, 7, 7, 6]    # y5..y8: second-stage single input

# FL 1-bit rotation on a 32-bit word: output bit i = input bit (i+1) mod 32.
_ROTL1_IDX = [(i + 1) % 32 for i in range(32)]

# Feistel output swap C = D2 || D1: pure index permutation on 128 bits.
_SWAP_IDX = list(range(64, 128)) + list(range(64))


def _bool2_weights(f, c_parameter: float) -> tuple[np.ndarray, np.ndarray]:
    """Corner weights/biases of an arbitrary 2-input boolean function."""
    W, B = [], []
    for corner in get_f_corners(f):
        w, b = get_corner_weights_and_biases(corner, c_parameter)
        W.append(w)
        B.append(b)
    return np.array(W), np.array(B)


class NeuralCamellia(NeuralCipherBase):
    """Natural neural Camellia-128 on the shared core hooks."""

    cipher_name = "Camellia-128"
    implementation = "Natural"
    block_bits = 128

    def __init__(
        self,
        key,
        direction: str = "Encryption",
        config: Optional[NeuralConfig] = None,
        number_of_rounds: int = 18,
        protected: bool = False,
    ):
        super().__init__(
            self._binary_subkeys(key, direction),
            direction=direction,
            config=config,
            number_of_rounds=number_of_rounds,
            protected=protected,
        )
        # One-hot corner expansion of a byte (shared by all four S-boxes).
        w, b = build_256_corners(self.c_parameter)
        self._buffer("byte_op_w", w)
        self._buffer("byte_op_b", b)
        # Per-S-box linear read-outs (s2/s3/s4 are rotations of s1, but as
        # read-out tables they are just different 0/1 mappings — same cost).
        self._buffer("s1w", sbox_to_weights(SBOX1))
        self._buffer("s2w", sbox_to_weights(SBOX2))
        self._buffer("s3w", sbox_to_weights(SBOX3))
        self._buffer("s4w", sbox_to_weights(SBOX4))
        # P-function second stage: 3-input XOR corners (fan-in-6 outputs).
        w3, b3 = build_xor_n_weights_and_biases(3, self.c_parameter)
        self._buffer("xor3w", w3)
        self._buffer("xor3b", b3)
        # FL / FLINV bitwise AND and OR corners (key bit = second input).
        wa, ba = _bool2_weights(lambda a, b: a & b, self.c_parameter)
        self._buffer("and_w", wa)
        self._buffer("and_b", ba)
        wo, bo = _bool2_weights(lambda a, b: a | b, self.c_parameter)
        self._buffer("or_w", wo)
        self._buffer("or_b", bo)

    @staticmethod
    def _binary_subkeys(key, direction: str) -> np.ndarray:
        rk = subkeys_to_binary(camellia128_round_keys(key))
        if direction == "Decryption":
            rk = rk[DECRYPT_SUBKEY_ORDER]
        return rk

    # ---- key agility ------------------------------------------------------
    def set_key(self, key) -> None:
        """Re-key in place: classical key schedule on host, buffer upload.
        This is what `key_setup_ms` measures."""
        rk = self._binary_subkeys(key, self.direction)
        with torch.no_grad():
            self.buff_round_keys.copy_(
                torch.tensor(rk, dtype=self.buff_round_keys.dtype).unsqueeze(1)
            )

    # ---- hooks --------------------------------------------------------------
    def permute(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        """Feistel output swap C = D2 || D1 — pure indexing, zero parameters.
        Self-inverse, so `inverse` is accepted for the hook contract."""
        return state[:, _SWAP_IDX]

    def sub_bytes(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        """S layer of F on a (batch, 64) half: one-hot corner expansion per byte
        + S-box read-outs in RFC order (s1 s2 s3 s4 s2 s3 s4 s1).
        The Feistel F-function is never inverted, so `inverse` is unused."""
        oh = F.relu(F.linear(state.view(-1, 8, 8), self.byte_op_w, self.byte_op_b))
        t1 = F.linear(oh[:, [0, 7]], self.s1w)  # bytes 1, 8
        t2 = F.linear(oh[:, [1, 4]], self.s2w)  # bytes 2, 5
        t3 = F.linear(oh[:, [2, 5]], self.s3w)  # bytes 3, 6
        t4 = F.linear(oh[:, [3, 6]], self.s4w)  # bytes 4, 7
        t = torch.cat(
            (t1[:, :1], t2[:, :1], t3[:, :1], t4[:, :1],
             t2[:, 1:], t3[:, 1:], t4[:, 1:], t1[:, 1:]),
            dim=1,
        )
        return t.reshape(-1, 64)

    def diffuse(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        """P-function on a (batch, 64) half: xor4 corners, then xor3 corners
        (y1..y4, fan-in 6) and 2-input XOR corners (y5..y8, fan-in 5).
        Only used inside F, which is never inverted (`inverse` unused)."""
        t = state.view(-1, 8, 8)
        stage1 = t[:, _P_XOR4_IDX]                        # (batch, 8, 4, 8)
        partial = self.xor4(stage1.permute(0, 1, 3, 2))   # (batch, 8, 8)
        x3 = torch.stack(
            (partial[:, :4], t[:, _P_XOR3_B_IDX], t[:, _P_XOR3_C_IDX]), dim=-1
        )
        y14 = self.apply_op(x3, self.xor3w, self.xor3b)   # (batch, 4, 8)
        y58 = self.ark(partial[:, 4:], t[:, _P_XOR2_IDX])  # (batch, 4, 8)
        return torch.cat((y14, y58), dim=1).reshape(-1, 64)

    # ---- Camellia-specific gadgets ------------------------------------------
    def _f(self, half: torch.Tensor, subkey: torch.Tensor) -> torch.Tensor:
        """F-function: key XOR -> S layer -> P layer, on a (batch, 64) half."""
        return self.diffuse(self.sub_bytes(self.ark(half, subkey)))

    def _bitwise(self, x: torch.Tensor, key_bits: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Elementwise 2-input boolean corner op of state bits with key bits."""
        pre = w[:, 0] * x.unsqueeze(-1) + w[:, 1] * key_bits.unsqueeze(-1) + b
        return F.relu(pre).sum(-1)

    def _fl(self, x: torch.Tensor, ke: torch.Tensor) -> torch.Tensor:
        """FL: x2 ^= rotl1(x1 & k1); x1 ^= (x2 | k2). Rotation is indexing."""
        x1, x2 = x[:, :32], x[:, 32:]
        k1, k2 = ke[:, :32], ke[:, 32:]
        a = self._bitwise(x1, k1, self.and_w, self.and_b)
        x2 = self.ark(x2, a[:, _ROTL1_IDX])
        x1 = self.ark(x1, self._bitwise(x2, k2, self.or_w, self.or_b))
        return torch.cat((x1, x2), dim=-1)

    def _flinv(self, x: torch.Tensor, ke: torch.Tensor) -> torch.Tensor:
        """FLINV: y1 ^= (y2 | k2); y2 ^= rotl1(y1 & k1)."""
        y1, y2 = x[:, :32], x[:, 32:]
        k1, k2 = ke[:, :32], ke[:, 32:]
        y1 = self.ark(y1, self._bitwise(y2, k2, self.or_w, self.or_b))
        a = self._bitwise(y1, k1, self.and_w, self.and_b)
        y2 = self.ark(y2, a[:, _ROTL1_IDX])
        return torch.cat((y1, y2), dim=-1)

    # ---- full pipeline --------------------------------------------------------
    def _pipeline(self, state_tensor: torch.Tensor) -> torch.Tensor:
        """RFC 3713 §2.3.1 dataflow. Subkey *order* (set at key setup)
        determines the direction — encryption and decryption are the same
        network (Feistel)."""
        rk = self.buff_round_keys
        d1 = self.ark(state_tensor[:, :64], rk[0])   # prewhitening
        d2 = self.ark(state_tensor[:, 64:], rk[1])
        ki = 2
        chunks = self.number_of_rounds // 6
        for chunk in range(chunks):
            for r in range(6):
                if r % 2 == 0:
                    d2 = self.ark(d2, self._f(d1, rk[ki]))
                else:
                    d1 = self.ark(d1, self._f(d2, rk[ki]))
                ki += 1
            if chunk < chunks - 1:
                d1 = self._fl(d1, rk[ki])
                d2 = self._flinv(d2, rk[ki + 1])
                ki += 2
        d1 = self.ark(d1, rk[ki + 1])  # postwhitening kw4
        d2 = self.ark(d2, rk[ki])      # postwhitening kw3
        return self.permute(torch.cat((d1, d2), dim=-1))  # C = D2 || D1

    def encrypt(self, state_tensor: torch.Tensor) -> torch.Tensor:
        return self._pipeline(state_tensor)

    def decrypt(self, state_tensor: torch.Tensor) -> torch.Tensor:
        # Same dataflow; the DECRYPT_SUBKEY_ORDER permutation applied at key
        # setup makes this the inverse of encryption (RFC 3713 §2.3.3).
        return self._pipeline(state_tensor)

    def complexity_report(self) -> ComplexityReport:
        c = ComplexityCounter()
        R = self.number_of_rounds        # 18 F-rounds
        FLS = R // 6 - 1                 # 2 FL/FLINV layers

        # Stored parameters (unique buffers; round keys included).
        c.add_stored("byte_op", self.byte_op_w, self.byte_op_b)
        c.add_stored("ark_xor", self.ark.xorw, self.ark.xorb)
        c.add_stored("xor4", self.xor4w, self.xor4b)
        c.add_stored("xor3", self.xor3w, self.xor3b)
        c.add_stored("and2", self.and_w, self.and_b)
        c.add_stored("or2", self.or_w, self.or_b)
        for name in ("s1w", "s2w", "s3w", "s4w"):
            c.add_stored(name, getattr(self, name))
        c.add_stored("round_keys", self.buff_round_keys)

        # 2-input XOR corners (ark): whitening (4 x 64) + per-round key XOR
        # (64) + P second stage y5..y8 (32) + Feistel branch XOR (64) + FL/FLINV
        # internal XORs (2 functions x 2 XORs x 32 bits per FL layer).
        ark_apps = 4 * 64 + R * (64 + 32 + 64) + FLS * 2 * 2 * 32
        c.add_linear(self.ark.xorw, applications=ark_apps, corner_layer=True)

        # S layer: 8 one-hot byte expansions + 8 read-outs (2 per S-box) per F.
        c.add_linear(self.byte_op_w, applications=8 * R, corner_layer=True)
        for name in ("s1w", "s2w", "s3w", "s4w"):
            c.add_linear(getattr(self, name), applications=2 * R)

        # P layer first stage: xor4 on all 8 output bytes (64 bits) per F;
        # second stage xor3 on y1..y4 (32 bits) per F.
        c.add_linear(self.xor4w, applications=64 * R, corner_layer=True)
        c.add_linear(self.xor3w, applications=32 * R, corner_layer=True)

        # FL/FLINV: one AND and one OR per function, 32 bits each.
        c.add_linear(self.and_w, applications=FLS * 2 * 32, corner_layer=True)
        c.add_linear(self.or_w, applications=FLS * 2 * 32, corner_layer=True)

        # Depth: prewhitening (1) + per round [key ark, S corners, xor4,
        # xor3/xor2 (parallel), branch ark] (5) + per FL layer [AND, ark, OR,
        # ark] (4; FL and FLINV run in parallel) + postwhitening (1).
        c.add_relu_depth(1 + 5 * R + 4 * FLS + 1)

        return c.report(self.cipher_name, self.implementation, self.direction)
