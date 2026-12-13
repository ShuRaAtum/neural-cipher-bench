# SPDX-License-Identifier: GPL-3.0-or-later
# Derived from `NeuralAESBase` / `TTablesNeuralAES` in `nn_aes.py` of
# "Deep Neural Cryptography" (D. Gérault, A. Hambitzer, E. Ronen, A. Shamir,
# https://eprint.iacr.org/2025/288). Original code © the original authors, GPL-3.0.
# Restructured onto the shared NeuralCipherBase hooks with injected NeuralConfig.
"""Neural AES-128 reference implementations.

Two implementations over the shared core:
  * NeuralAES        — natural: SubBytes and MixColumns as separate corner layers.
  * TTablesNeuralAES — T-table fusion: SubBytes+MixColumns as one corner layer
                       with fused read-out tables (MUL2∘SBOX, MUL3∘SBOX, SBOX).

State layout: input/output are (batch, 128) 0/1 tensors, bytes b0..b15 in
standard order, MSB first. Internally (batch, 4, 4, 8) with [i, j] = state
matrix row i, column j = byte b_{i+4j} (identical to the reference code).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from neural_ciphers.core.base import NeuralCipherBase
from neural_ciphers.core.complexity import ComplexityCounter, ComplexityReport
from neural_ciphers.core.config import NeuralConfig
from neural_ciphers.core.corners import build_256_corners
from neural_ciphers.core.linear import gf_mul_table, sbox_to_weights, table_compose
from neural_ciphers.golden.aes import INV_SBOX, MUL2, MUL3, MUL9, MUL11, MUL13, MUL14, SBOX
from neural_ciphers.keyschedule.aes import aes128_round_keys, round_keys_to_binary


class NeuralAES(NeuralCipherBase):
    """Natural neural AES-128 (reference `NeuralAESBase` on core hooks)."""

    cipher_name = "AES-128"
    implementation = "Natural"
    block_bits = 128

    def __init__(
        self,
        key,
        direction: str = "Encryption",
        config: Optional[NeuralConfig] = None,
        number_of_rounds: int = 10,
        protected: bool = False,
    ):
        super().__init__(
            round_keys_to_binary(aes128_round_keys(key)),
            direction=direction,
            config=config,
            number_of_rounds=number_of_rounds,
            protected=protected,
        )
        # One-hot corner expansion of a byte (shared by all byte ops).
        w, b = build_256_corners(self.c_parameter)
        self._buffer("byte_op_w", w)
        self._buffer("byte_op_b", b)
        self._init_linear_readouts()

    def _init_linear_readouts(self) -> None:
        if self.direction == "Encryption":
            self._buffer("sbw_s", sbox_to_weights(SBOX))
            self._buffer("m2w_s", sbox_to_weights(MUL2))
            self._buffer("m3w_s", sbox_to_weights(MUL3))
        else:
            self._buffer("sbiw_s", sbox_to_weights(INV_SBOX))
            self._buffer("m14w_s", sbox_to_weights(MUL14))
            self._buffer("m9w_s", sbox_to_weights(MUL9))
            self._buffer("m13w_s", sbox_to_weights(MUL13))
            self._buffer("m11w_s", sbox_to_weights(MUL11))

    # ---- key agility ------------------------------------------------------
    def set_key(self, key) -> None:
        """Re-key in place: classical key schedule on host, buffer upload.
        This is what `key_setup_ms` measures."""
        rk = round_keys_to_binary(aes128_round_keys(key))
        with torch.no_grad():
            self.buff_round_keys.copy_(
                torch.tensor(rk, dtype=self.buff_round_keys.dtype).unsqueeze(1)
            )

    # ---- hooks --------------------------------------------------------------
    def permute(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        """ShiftRows / InvShiftRows — pure indexing, zero parameters."""
        if not inverse:
            return torch.cat(
                (
                    state[:, 0:1],
                    state[:, 1:2, [1, 2, 3, 0]],
                    state[:, 2:3, [2, 3, 0, 1]],
                    state[:, 3:, [3, 0, 1, 2]],
                ),
                dim=1,
            )
        return torch.cat(
            (
                state[:, 0:1],
                state[:, 1:2, [3, 0, 1, 2]],
                state[:, 2:3, [2, 3, 0, 1]],
                state[:, 3:, [1, 2, 3, 0]],
            ),
            dim=1,
        )

    def sub_bytes(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        """SubBytes / InvSubBytes: 256-corner one-hot expansion + linear read-out."""
        w1 = self.sbiw_s if inverse else self.sbw_s
        return self.apply_op(state, self.byte_op_w, self.byte_op_b, w1)

    def diffuse(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        """MixColumns / InvMixColumns: GF-mul read-outs + 4-input XOR corners."""
        all_corners = F.relu(F.linear(state, self.byte_op_w, self.byte_op_b))
        if not inverse:
            M2 = F.linear(all_corners, self.m2w_s)
            M3 = F.linear(all_corners, self.m3w_s)
            X = torch.stack(
                (
                    M2,
                    torch.cat((M3[:, 1:], M3[:, :1]), dim=1),
                    torch.cat((state[:, 2:], state[:, :2]), dim=1),
                    torch.cat((state[:, 3:], state[:, :3]), dim=1),
                ),
                dim=-1,
            )
        else:
            M9 = F.linear(all_corners, self.m9w_s)
            M11 = F.linear(all_corners, self.m11w_s)
            M13 = F.linear(all_corners, self.m13w_s)
            M14 = F.linear(all_corners, self.m14w_s)
            X = torch.stack(
                (
                    M14,
                    torch.cat((M11[:, 1:], M11[:, :1]), dim=1),
                    torch.cat((M13[:, 2:], M13[:, :2]), dim=1),
                    torch.cat((M9[:, 3:], M9[:, :3]), dim=1),
                ),
                dim=-1,
            )
        return self.xor4(X)

    # ---- full pipelines -----------------------------------------------------
    # Note: sub_bytes is applied after permute (SR then SB) exactly as in the
    # reference; the two commute since SubBytes is bytewise.
    def encrypt(self, state_tensor: torch.Tensor) -> torch.Tensor:
        state = state_tensor.view(-1, 4, 4, 8).transpose(1, 2)
        state = self.ark(state, self.buff_round_keys[0])
        for r in range(1, self.number_of_rounds):
            state = self.round(state)
            state = self.ark(state, self.buff_round_keys[r])
        state = self.round(state, final=True)
        state = self.ark(state, self.buff_round_keys[self.number_of_rounds])
        return state.transpose(1, 2).reshape(-1, 128)

    def decrypt(self, state_tensor: torch.Tensor) -> torch.Tensor:
        state = state_tensor.view(-1, 4, 4, 8).transpose(1, 2)
        state = self.ark(state, self.buff_round_keys[self.number_of_rounds])
        state = self.round(state, final=True, inverse=True)
        for r in range(1, self.number_of_rounds):
            state = self.ark(state, self.buff_round_keys[self.number_of_rounds - r])
            state = self.round(state, inverse=True)
        state = self.ark(state, self.buff_round_keys[0])
        return state.transpose(1, 2).reshape(-1, 128)

    def complexity_report(self) -> ComplexityReport:
        c = ComplexityCounter()
        R = self.number_of_rounds  # 10: R-1 full rounds + 1 final round

        # Stored parameters (unique buffers; round keys included, epsilon excluded).
        c.add_stored("byte_op", self.byte_op_w, self.byte_op_b)
        c.add_stored("ark_xor", self.ark.xorw, self.ark.xorb)
        c.add_stored("xor4", self.xor4w, self.xor4b)
        c.add_stored("round_keys", self.buff_round_keys)
        for name in ("sbw_s", "m2w_s", "m3w_s", "sbiw_s", "m9w_s", "m11w_s", "m13w_s", "m14w_s"):
            if hasattr(self, name):
                c.add_stored(name, getattr(self, name))

        # ARK: R+1 applications, 128 bits each; W is (2, 2) per bit. 1 ReLU layer each.
        c.add_linear(self.ark.xorw, applications=128 * (R + 1), corner_layer=True)
        c.add_relu_depth(R + 1)

        if self.direction == "Encryption":
            # SubBytes corner layer: R applications x 16 bytes; MixColumns corner
            # layer: R-1 applications x 16 bytes (natural: expanded twice per round).
            c.add_linear(self.byte_op_w, applications=16 * R + 16 * (R - 1), corner_layer=True)
            c.add_linear(self.sbw_s, applications=16 * R)
            c.add_linear(self.m2w_s, applications=16 * (R - 1))
            c.add_linear(self.m3w_s, applications=16 * (R - 1))
            # xor4 corners: 128 bits per MixColumns.
            c.add_linear(self.xor4w, applications=128 * (R - 1), corner_layer=True)
            # Depth: full round = SB corner + MC corner + xor4 corner (3); final = SB (1).
            c.add_relu_depth(3 * (R - 1) + 1)
        else:
            c.add_linear(self.byte_op_w, applications=16 * R + 16 * (R - 1), corner_layer=True)
            c.add_linear(self.sbiw_s, applications=16 * R)
            for name in ("m9w_s", "m11w_s", "m13w_s", "m14w_s"):
                c.add_linear(getattr(self, name), applications=16 * (R - 1))
            c.add_linear(self.xor4w, applications=128 * (R - 1), corner_layer=True)
            c.add_relu_depth(3 * (R - 1) + 1)

        return c.report(self.cipher_name, self.implementation, self.direction)


class TTablesNeuralAES(NeuralAES):
    """T-table-fused neural AES-128 (reference `TTablesNeuralAES` on core hooks).

    Encryption fuses SubBytes+MixColumns into a single corner expansion per round
    with read-out tables MUL2∘SBOX / MUL3∘SBOX / SBOX. Decryption uses the natural
    path (as in the reference: no fused inverse tables).
    """

    implementation = "TTables"

    def _init_linear_readouts(self) -> None:
        if self.direction == "Encryption":
            self._buffer("sbw_s", sbox_to_weights(SBOX))
            self._buffer("m2w_s", sbox_to_weights(table_compose(MUL2, SBOX)))
            self._buffer("m3w_s", sbox_to_weights(table_compose(MUL3, SBOX)))
        else:
            super()._init_linear_readouts()

    def sub_bytes_diffuse(self, state: torch.Tensor) -> torch.Tensor:
        """Fused SubBytes+MixColumns: one corner expansion, three fused read-outs."""
        all_corners = F.relu(F.linear(state, self.byte_op_w, self.byte_op_b))
        SB = F.linear(all_corners, self.sbw_s)
        M2 = F.linear(all_corners, self.m2w_s)
        M3 = F.linear(all_corners, self.m3w_s)
        X = torch.stack(
            (
                M2,
                torch.cat((M3[:, 1:], M3[:, :1]), dim=1),
                torch.cat((SB[:, 2:], SB[:, :2]), dim=1),
                torch.cat((SB[:, 3:], SB[:, :3]), dim=1),
            ),
            dim=-1,
        )
        return self.xor4(X)

    def round(self, state: torch.Tensor, final: bool = False, inverse: bool = False) -> torch.Tensor:
        if inverse:
            return super().round(state, final=final, inverse=True)
        state = self.permute(state)
        if final:
            return self.sub_bytes(state)
        return self.sub_bytes_diffuse(state)

    def complexity_report(self) -> ComplexityReport:
        if self.direction == "Decryption":
            report = super().complexity_report()
            report.implementation = self.implementation
            return report

        c = ComplexityCounter()
        R = self.number_of_rounds

        c.add_stored("byte_op", self.byte_op_w, self.byte_op_b)
        c.add_stored("ark_xor", self.ark.xorw, self.ark.xorb)
        c.add_stored("xor4", self.xor4w, self.xor4b)
        c.add_stored("round_keys", self.buff_round_keys)
        for name in ("sbw_s", "m2w_s", "m3w_s"):
            c.add_stored(name, getattr(self, name))

        c.add_linear(self.ark.xorw, applications=128 * (R + 1), corner_layer=True)
        c.add_relu_depth(R + 1)

        # One corner expansion per round (fused) + final SubBytes.
        c.add_linear(self.byte_op_w, applications=16 * R, corner_layer=True)
        c.add_linear(self.sbw_s, applications=16 * (R - 1) + 16)  # fused rows 2,3 + final SB
        c.add_linear(self.m2w_s, applications=16 * (R - 1))
        c.add_linear(self.m3w_s, applications=16 * (R - 1))
        c.add_linear(self.xor4w, applications=128 * (R - 1), corner_layer=True)
        # Depth: full round = fused corner + xor4 corner (2); final = SB corner (1).
        c.add_relu_depth(2 * (R - 1) + 1)

        return c.report(self.cipher_name, self.implementation, self.direction)
