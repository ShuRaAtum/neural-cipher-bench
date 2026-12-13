# SPDX-License-Identifier: GPL-3.0-or-later
"""Golden Camellia-128 (plain numpy, exact integer arithmetic) — encryption and
decryption oracles for the random-equivalence gate.

Straightforward RFC 3713 implementation, vectorised over a batch of blocks.
State is kept flat: (n, 16) uint8 in standard (big-endian) byte order;
D1 = bytes 0..7, D2 = bytes 8..15.

Camellia-128 = 18-round Feistel with FL/FLINV layers after rounds 6 and 12,
plus pre-/post-whitening. Decryption is the identical procedure with the
subkeys in reverse order (RFC 3713 §2.3.3), captured by
:data:`DECRYPT_SUBKEY_ORDER` over the usage-order subkey array.
"""

from __future__ import annotations

import numpy as np

# RFC 3713 §2.4.1 SBOX1 (spec constant; SBOX2/3/4 are derived below).
SBOX1 = np.array([
    0x70, 0x82, 0x2C, 0xEC, 0xB3, 0x27, 0xC0, 0xE5, 0xE4, 0x85, 0x57, 0x35, 0xEA, 0x0C, 0xAE, 0x41,
    0x23, 0xEF, 0x6B, 0x93, 0x45, 0x19, 0xA5, 0x21, 0xED, 0x0E, 0x4F, 0x4E, 0x1D, 0x65, 0x92, 0xBD,
    0x86, 0xB8, 0xAF, 0x8F, 0x7C, 0xEB, 0x1F, 0xCE, 0x3E, 0x30, 0xDC, 0x5F, 0x5E, 0xC5, 0x0B, 0x1A,
    0xA6, 0xE1, 0x39, 0xCA, 0xD5, 0x47, 0x5D, 0x3D, 0xD9, 0x01, 0x5A, 0xD6, 0x51, 0x56, 0x6C, 0x4D,
    0x8B, 0x0D, 0x9A, 0x66, 0xFB, 0xCC, 0xB0, 0x2D, 0x74, 0x12, 0x2B, 0x20, 0xF0, 0xB1, 0x84, 0x99,
    0xDF, 0x4C, 0xCB, 0xC2, 0x34, 0x7E, 0x76, 0x05, 0x6D, 0xB7, 0xA9, 0x31, 0xD1, 0x17, 0x04, 0xD7,
    0x14, 0x58, 0x3A, 0x61, 0xDE, 0x1B, 0x11, 0x1C, 0x32, 0x0F, 0x9C, 0x16, 0x53, 0x18, 0xF2, 0x22,
    0xFE, 0x44, 0xCF, 0xB2, 0xC3, 0xB5, 0x7A, 0x91, 0x24, 0x08, 0xE8, 0xA8, 0x60, 0xFC, 0x69, 0x50,
    0xAA, 0xD0, 0xA0, 0x7D, 0xA1, 0x89, 0x62, 0x97, 0x54, 0x5B, 0x1E, 0x95, 0xE0, 0xFF, 0x64, 0xD2,
    0x10, 0xC4, 0x00, 0x48, 0xA3, 0xF7, 0x75, 0xDB, 0x8A, 0x03, 0xE6, 0xDA, 0x09, 0x3F, 0xDD, 0x94,
    0x87, 0x5C, 0x83, 0x02, 0xCD, 0x4A, 0x90, 0x33, 0x73, 0x67, 0xF6, 0xF3, 0x9D, 0x7F, 0xBF, 0xE2,
    0x52, 0x9B, 0xD8, 0x26, 0xC8, 0x37, 0xC6, 0x3B, 0x81, 0x96, 0x6F, 0x4B, 0x13, 0xBE, 0x63, 0x2E,
    0xE9, 0x79, 0xA7, 0x8C, 0x9F, 0x6E, 0xBC, 0x8E, 0x29, 0xF5, 0xF9, 0xB6, 0x2F, 0xFD, 0xB4, 0x59,
    0x78, 0x98, 0x06, 0x6A, 0xE7, 0x46, 0x71, 0xBA, 0xD4, 0x25, 0xAB, 0x42, 0x88, 0xA2, 0x8D, 0xFA,
    0x72, 0x07, 0xB9, 0x55, 0xF8, 0xEE, 0xAC, 0x0A, 0x36, 0x49, 0x2A, 0x68, 0x3C, 0x38, 0xF1, 0xA4,
    0x40, 0x28, 0xD3, 0x7B, 0xBB, 0xC9, 0x43, 0xC1, 0x15, 0xE3, 0xAD, 0xF4, 0x77, 0xC7, 0x80, 0x9E,
], dtype=np.uint8)

_IDX = np.arange(256, dtype=np.uint8)
# RFC 3713 §2.4.1: SBOX2/3 rotate the *output* of SBOX1, SBOX4 rotates the *input*.
SBOX2 = ((SBOX1 << 1) | (SBOX1 >> 7)).astype(np.uint8)  # SBOX1[x] <<< 1
SBOX3 = ((SBOX1 << 7) | (SBOX1 >> 1)).astype(np.uint8)  # SBOX1[x] <<< 7
SBOX4 = SBOX1[((_IDX << 1) | (_IDX >> 7)).astype(np.uint8)]  # SBOX1[x <<< 1]

# S-box applied to F-function byte t1..t8 (RFC 3713 §2.4.1).
SBOX_PER_BYTE = (SBOX1, SBOX2, SBOX3, SBOX4, SBOX2, SBOX3, SBOX4, SBOX1)

# Key-schedule constants (RFC 3713 §2.2), 64-bit "keys" of the sigma F-rounds.
SIGMA = (
    0xA09E667F3BCC908B,
    0xB67AE8584CAA73B2,
    0xC6EF372FE94F82BE,
    0x54FF53A5F1D36F1C,
    0x10E527FADE682D1D,
    0xB05688C2B3E6C1FD,
)

# P-function (RFC 3713 §2.4.1): output byte y_i = XOR of input bytes t_j,
# j in P_INPUTS[i] (0-based). Fan-in is 6 for y1..y4 and 5 for y5..y8.
P_INPUTS = (
    (0, 2, 3, 5, 6, 7),  # y1
    (0, 1, 3, 4, 6, 7),  # y2
    (0, 1, 2, 4, 5, 7),  # y3
    (1, 2, 3, 4, 5, 6),  # y4
    (0, 1, 5, 6, 7),     # y5
    (1, 2, 4, 6, 7),     # y6
    (2, 3, 4, 5, 7),     # y7
    (0, 3, 4, 5, 6),     # y8
)

# Usage-order subkey layout produced by keyschedule.camellia128_round_keys:
#   0: kw1  1: kw2  2-7: k1..k6  8: ke1  9: ke2  10-15: k7..k12
#   16: ke3  17: ke4  18-23: k13..k18  24: kw3  25: kw4
# Decryption = same dataflow with this permutation of the subkeys (§2.3.3).
DECRYPT_SUBKEY_ORDER = np.array(
    [24, 25] + list(range(23, 1, -1)) + [0, 1]
)


def _as_blocks(x) -> np.ndarray:
    blocks = np.atleast_2d(np.asarray(x, dtype=np.uint8))
    if blocks.shape[-1] != 16:
        raise ValueError(f"expected (n, 16) uint8 blocks, got shape {blocks.shape}")
    return blocks


def camellia_f(x: np.ndarray, subkey: np.ndarray) -> np.ndarray:
    """F-function on (n, 8) uint8 halves with an (8,) uint8 subkey."""
    t = x ^ subkey
    t = np.stack([SBOX_PER_BYTE[i][t[:, i]] for i in range(8)], axis=1)
    y = np.empty_like(t)
    for i, inputs in enumerate(P_INPUTS):
        acc = t[:, inputs[0]].copy()
        for j in inputs[1:]:
            acc ^= t[:, j]
        y[:, i] = acc
    return y


def _be_u32(b: np.ndarray) -> np.ndarray:
    """(n, 4) uint8 big-endian -> (n,) uint32."""
    b = b.astype(np.uint32)
    return (b[:, 0] << 24) | (b[:, 1] << 16) | (b[:, 2] << 8) | b[:, 3]


def _u32_be(x: np.ndarray) -> np.ndarray:
    """(n,) uint32 -> (n, 4) uint8 big-endian."""
    return np.stack([(x >> s).astype(np.uint8) for s in (24, 16, 8, 0)], axis=1)


def _rotl32(x: np.ndarray, n: int) -> np.ndarray:
    return ((x << np.uint32(n)) | (x >> np.uint32(32 - n))).astype(np.uint32)


def camellia_fl(x: np.ndarray, ke: np.ndarray) -> np.ndarray:
    """FL-function on (n, 8) uint8 halves (RFC 3713 §2.4.2)."""
    x1, x2 = _be_u32(x[:, :4]), _be_u32(x[:, 4:])
    k1, k2 = _be_u32(ke[None, :4])[0], _be_u32(ke[None, 4:])[0]
    x2 = x2 ^ _rotl32(x1 & k1, 1)
    x1 = x1 ^ (x2 | k2)
    return np.concatenate([_u32_be(x1), _u32_be(x2)], axis=1)


def camellia_flinv(x: np.ndarray, ke: np.ndarray) -> np.ndarray:
    """FLINV-function (inverse of FL) on (n, 8) uint8 halves."""
    y1, y2 = _be_u32(x[:, :4]), _be_u32(x[:, 4:])
    k1, k2 = _be_u32(ke[None, :4])[0], _be_u32(ke[None, 4:])[0]
    y1 = y1 ^ (y2 | k2)
    y2 = y2 ^ _rotl32(y1 & k1, 1)
    return np.concatenate([_u32_be(y1), _u32_be(y2)], axis=1)


def _crypt_blocks(blocks: np.ndarray, subkeys: np.ndarray, number_of_rounds: int) -> np.ndarray:
    """Shared Feistel dataflow; direction is determined by the subkey order."""
    d1 = blocks[:, :8].copy()
    d2 = blocks[:, 8:].copy()
    d1 ^= subkeys[0]  # prewhitening kw1
    d2 ^= subkeys[1]  # prewhitening kw2
    ki = 2
    for chunk in range(number_of_rounds // 6):
        for r in range(6):
            if r % 2 == 0:
                d2 ^= camellia_f(d1, subkeys[ki])
            else:
                d1 ^= camellia_f(d2, subkeys[ki])
            ki += 1
        if chunk < number_of_rounds // 6 - 1:
            d1 = camellia_fl(d1, subkeys[ki])
            d2 = camellia_flinv(d2, subkeys[ki + 1])
            ki += 2
    d2 ^= subkeys[ki]      # postwhitening kw3
    d1 ^= subkeys[ki + 1]  # postwhitening kw4
    return np.concatenate([d2, d1], axis=1)  # C = D2 || D1


def camellia128_encrypt_blocks(blocks, key, number_of_rounds: int = 18) -> np.ndarray:
    """Encrypt (n, 16) uint8 blocks under a 16-byte / int key. Returns (n, 16) uint8."""
    from neural_ciphers.keyschedule.camellia import camellia128_round_keys  # local: avoids import cycle

    return _crypt_blocks(_as_blocks(blocks), camellia128_round_keys(key), number_of_rounds)


def camellia128_decrypt_blocks(blocks, key, number_of_rounds: int = 18) -> np.ndarray:
    """Decrypt (n, 16) uint8 blocks under a 16-byte / int key. Returns (n, 16) uint8."""
    from neural_ciphers.keyschedule.camellia import camellia128_round_keys  # local: avoids import cycle

    subkeys = camellia128_round_keys(key)[DECRYPT_SUBKEY_ORDER]
    return _crypt_blocks(_as_blocks(blocks), subkeys, number_of_rounds)
