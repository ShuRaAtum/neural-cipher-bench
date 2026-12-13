# SPDX-License-Identifier: GPL-3.0-or-later
# Built on the corner-function framework derived from `utils.py` of
# "Deep Neural Cryptography" (D. Gérault, A. Hambitzer, E. Ronen, A. Shamir,
# https://eprint.iacr.org/2025/288). Original code © the original authors, GPL-3.0.
"""Neural ChaCha20 reference implementation (ARX contrast case).

Operation mapping:
  * 32-bit rotation      -> pure indexing (torch.roll on the bit axis, 0 params)
  * XOR                  -> 2-input XOR corner neurons (shared ARK gadget)
  * mod 2^32 addition    -> ripple-carry circuit: s_i = a_i XOR b_i XOR c_i,
                            c_{i+1} = MAJ(a_i, b_i, c_i). XOR3 and MAJ are
                            2-layer corner networks (4 corners each via
                            `get_f_corners`); the carry chain is inherently
                            sequential, so ONE 32-bit addition costs 32 ReLU
                            depth levels — this is the ARX depth blowup that
                            makes ChaCha the control case for RQ1.

Stream-cipher interface (runner contract): ChaCha20 encryption and decryption
are the *same* keystream generation XORed into the data, so both directions of
the model compute the ChaCha20 block function (RFC 8439 §2.3):

    input  (batch, 512): serialized 64-byte initial state, bytes in order,
                         MSB first per byte (core.encoding layout); the state
                         bytes are the RFC little-endian word serialization.
    output (batch, 512): the serialized 64-byte keystream block.

Key/counter/nonce -> initial state packing is host-side numpy
(`keyschedule.chacha.initial_state_binary`) and is what `set_key` re-uploads
(the measured `key_setup_ms`); message-level XOR with the keystream is the
byte-level XOR of RFC 8439 §2.4 and is exercised by the KAT runner
(`testvectors.chacha`).

fp16 exactness: with c_parameter == 1.0 every weight is ±1, every bias is an
integer, and every activation is 0/1; pre-activations stay within [-3, 3] and
read-outs are sums of at most 4 one-hot corners, so all intermediates are
small integers far inside the fp16 exact-integer range (±2048) — the encoding
is bit-exact by construction.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from neural_ciphers.core.base import NeuralCipherBase
from neural_ciphers.core.complexity import ComplexityCounter, ComplexityReport
from neural_ciphers.core.config import NeuralConfig
from neural_ciphers.core.corners import (
    build_xor_n_weights_and_biases,
    get_corner_weights_and_biases,
    get_f_corners,
)
from neural_ciphers.keyschedule.chacha import initial_state_binary


def _corners_to_weights(corners: list[list[int]], c_parameter: float):
    """Stack per-corner (w, b) of a boolean function into (n_corners, n_in), (n_corners,)."""
    W, B = zip(*(get_corner_weights_and_biases(c, c_parameter) for c in corners))
    return np.array(W), np.array(B)


def _input_bit_permutation() -> np.ndarray:
    """perm[32w + i] = input bit index holding value-bit (31 - i) of word w.

    Input bits are serialized bytes MSB first; state words are little-endian
    (RFC 8439 §2.3), so value-bit p (LSB = 0) of word w lives in serialized
    byte 4w + p//8 at in-byte MSB-first offset 7 - p%8. Internally the model
    keeps each word's 32 bits value-MSB-first so rotations are plain rolls.
    """
    perm = np.empty(512, dtype=np.int64)
    for w in range(16):
        for i in range(32):
            p = 31 - i
            perm[32 * w + i] = 32 * w + 8 * (p // 8) + (7 - p % 8)
    return perm


class NeuralChaCha20(NeuralCipherBase):
    """Natural neural ChaCha20 (RFC 8439 block function; 20 rounds default)."""

    cipher_name = "ChaCha20"
    implementation = "Natural"
    block_bits = 512

    def __init__(
        self,
        key,
        direction: str = "Encryption",
        config: Optional[NeuralConfig] = None,
        number_of_rounds: int = 20,
        protected: bool = False,
        counter: int = 0,
        nonce=None,
    ):
        if number_of_rounds % 2 != 0 or number_of_rounds < 2:
            raise ValueError(
                f"ChaCha round count must be even and >= 2, got {number_of_rounds}"
            )
        self._counter = counter
        self._nonce = nonce
        super().__init__(
            initial_state_binary(key, counter, nonce),
            direction=direction,
            config=config,
            number_of_rounds=number_of_rounds,
            protected=protected,
        )
        # Ripple-carry corner gadgets: XOR3 (sum bit) and MAJ (carry bit) have
        # 4 satisfying corners each; AND (carry into bit 1, since c_0 = 0) has 1.
        xor3w, xor3b = build_xor_n_weights_and_biases(3, self.c_parameter)
        self._buffer("xor3w", xor3w)
        self._buffer("xor3b", xor3b)
        majw, majb = _corners_to_weights(
            get_f_corners(lambda a, b, c: int(a + b + c >= 2)), self.c_parameter
        )
        self._buffer("majw", majw)
        self._buffer("majb", majb)
        and2w, and2b = _corners_to_weights(
            get_f_corners(lambda a, b: a & b), self.c_parameter
        )
        self._buffer("and2w", and2w)
        self._buffer("and2b", and2b)
        # Input/output bit permutations — pure indexing, zero parameters.
        in_perm = _input_bit_permutation()
        self.register_buffer(
            "in_perm", torch.tensor(in_perm, dtype=torch.long, device=self.config.device)
        )
        self.register_buffer(
            "out_perm",
            torch.tensor(np.argsort(in_perm), dtype=torch.long, device=self.config.device),
        )

    # ---- key agility --------------------------------------------------------
    def set_key(self, key) -> None:
        """Re-key in place: host-side state packing + buffer upload — for ChaCha
        the key schedule IS state initialisation. Measured as `key_setup_ms`."""
        state = initial_state_binary(key, self._counter, self._nonce)
        with torch.no_grad():
            self.buff_round_keys.copy_(
                torch.tensor(state, dtype=self.buff_round_keys.dtype).unsqueeze(1)
            )

    # ---- ARX gadgets ----------------------------------------------------------
    def _and(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Elementwise AND via its single corner neuron (carry of the half adder)."""
        return torch.relu(self.and2w[0, 0] * a + self.and2w[0, 1] * b + self.and2b[0])

    def _mod_add(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Ripple-carry mod 2^32 addition on (..., 32) value-MSB-first bit tensors.

        Depth: 32 sequential ReLU levels (level 1: s_0 and c_1 in parallel;
        level p+1: s_p = XOR3(a_p, b_p, c_p) and c_{p+1} = MAJ(a_p, b_p, c_p)).
        """
        sums = [None] * 32
        carry = None
        for p in range(32):  # p = value bit position, LSB first; tensor index 31 - p
            ap, bp = a[..., 31 - p], b[..., 31 - p]
            if p == 0:
                sums[31] = self.ark(ap, bp)
                carry = self._and(ap, bp)
            else:
                triple = torch.stack((ap, bp, carry), dim=-1)
                sums[31 - p] = self.apply_op(triple, self.xor3w, self.xor3b)
                if p < 31:  # c_32 is discarded (mod 2^32)
                    carry = self.apply_op(triple, self.majw, self.majb)
        return torch.stack(sums, dim=-1)

    def _quarter_round(self, a, b, c, d):
        """RFC 8439 §2.1 quarter round; rotations are pure index rolls (0 params)."""
        a = self._mod_add(a, b); d = self.ark(d, a); d = torch.roll(d, -16, dims=-1)
        c = self._mod_add(c, d); b = self.ark(b, c); b = torch.roll(b, -12, dims=-1)
        a = self._mod_add(a, b); d = self.ark(d, a); d = torch.roll(d, -8, dims=-1)
        c = self._mod_add(c, d); b = self.ark(b, c); b = torch.roll(b, -7, dims=-1)
        return a, b, c, d

    def _column_quarter_rounds(self, state: torch.Tensor) -> torch.Tensor:
        """4 column quarter rounds in parallel on the (batch, 16, 32) state."""
        a, b, c, d = self._quarter_round(
            state[:, 0:4], state[:, 4:8], state[:, 8:12], state[:, 12:16]
        )
        return torch.cat((a, b, c, d), dim=1)

    # ---- hooks ----------------------------------------------------------------
    # ARX has no S-box / linear-diffusion layer, so sub_bytes and diffuse stay
    # unimplemented; the quarter-round add/xor/rotate network lives in round().
    def permute(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        """Row rotations mapping diagonals onto columns — pure indexing, 0 params.

        Viewing the 16 words as a 4x4 matrix, rotating row r left by r turns the
        diagonal quadruples (0,5,10,15)... into columns, so a diagonal round is
        permute -> column quarter rounds -> permute^-1 (like ShiftRows).
        """
        rows = state.view(-1, 4, 4, state.shape[-1])
        if not inverse:
            rows = torch.cat(
                (
                    rows[:, 0:1],
                    rows[:, 1:2, [1, 2, 3, 0]],
                    rows[:, 2:3, [2, 3, 0, 1]],
                    rows[:, 3:, [3, 0, 1, 2]],
                ),
                dim=1,
            )
        else:
            rows = torch.cat(
                (
                    rows[:, 0:1],
                    rows[:, 1:2, [3, 0, 1, 2]],
                    rows[:, 2:3, [2, 3, 0, 1]],
                    rows[:, 3:, [1, 2, 3, 0]],
                ),
                dim=1,
            )
        return rows.reshape(-1, 16, state.shape[-1])

    def round(self, state: torch.Tensor, final: bool = False, inverse: bool = False) -> torch.Tensor:
        """One double round (column round + diagonal round), RFC 8439 §2.3."""
        if inverse:
            raise NotImplementedError(
                "ChaCha20 is a stream cipher: decryption re-generates the same "
                "keystream; there is no inverse round."
            )
        state = self._column_quarter_rounds(state)
        state = self.permute(state)
        state = self._column_quarter_rounds(state)
        return self.permute(state, inverse=True)

    # ---- full pipeline ----------------------------------------------------------
    def _keystream_block(self, state_tensor: torch.Tensor) -> torch.Tensor:
        x = state_tensor[:, self.in_perm].view(-1, 16, 32)
        initial = x
        for _ in range(self.number_of_rounds // 2):
            x = self.round(x)
        x = self._mod_add(x, initial)  # feed-forward add of the initial state
        return x.reshape(-1, 512)[:, self.out_perm]

    def encrypt(self, state_tensor: torch.Tensor) -> torch.Tensor:
        return self._keystream_block(state_tensor)

    def decrypt(self, state_tensor: torch.Tensor) -> torch.Tensor:
        # Stream cipher: "Decryption" is the identical keystream generation.
        return self._keystream_block(state_tensor)

    def complexity_report(self) -> ComplexityReport:
        c = ComplexityCounter()
        R = self.number_of_rounds  # ChaCha rounds (20): R/2 double rounds

        # Stored parameters. The base's xor4 buffer is registered but unused by
        # ChaCha (no 4-input XOR diffusion) and is therefore not counted. The
        # same rule excludes buff_round_keys: for ChaCha it is a host-side
        # state-packing buffer that the forward pass never reads (the full
        # initial state enters through bits_in), so it is an input, not a
        c.add_stored("ark_xor", self.ark.xorw, self.ark.xorb)
        c.add_stored("xor3", self.xor3w, self.xor3b)
        c.add_stored("maj", self.majw, self.majb)
        c.add_stored("and2", self.and2w, self.and2b)

        # Unrolled counts per block: each round has 4 parallel quarter rounds,
        # each with 4 sequential mod-adds and 4 word XORs; plus the final
        # feed-forward addition over all 16 words.
        word_adds = 16 * R + 16
        word_xors = 16 * R
        # Per word-add: 1 XOR2 + 1 AND (bit 0), 31 XOR3 (sum), 30 MAJ (carries
        # c_2..c_31; c_1 is the AND, c_32 is discarded).
        c.add_linear(self.ark.xorw, applications=32 * word_xors + word_adds, corner_layer=True)
        c.add_linear(self.and2w, applications=word_adds, corner_layer=True)
        c.add_linear(self.xor3w, applications=31 * word_adds, corner_layer=True)
        c.add_linear(self.majw, applications=30 * word_adds, corner_layer=True)

        # Depth: one 32-bit add = 32 sequential ReLU levels; a quarter round is
        # 4 adds + 4 XOR levels = 132; the 4 QRs of a round are parallel, so
        # each round costs 132; the final feed-forward add costs 32.
        c.add_relu_depth(R * (4 * 32 + 4) + 32)

        return c.report(self.cipher_name, self.implementation, self.direction)
