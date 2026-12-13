# SPDX-License-Identifier: GPL-3.0-or-later
# The AES S-box / Rcon constants and the binary round-key layout follow `utils.py`
# of "Deep Neural Cryptography" (Gérault, Hambitzer, Ronen, Shamir,
# https://eprint.iacr.org/2025/288), GPL-3.0; constants are FIPS-197 spec values.
"""AES-128 key schedule (classical, host-side numpy).

Runs entirely on the host; only the expanded binary round keys are injected
into the neural model as a tensor buffer.
"""

from __future__ import annotations

import numpy as np

from neural_ciphers.golden.aes import RCON, SBOX


def key_to_bytes(key) -> bytes:
    """Accept int (big-endian, as in the reference code), bytes, or uint8 array."""
    if isinstance(key, int):
        return key.to_bytes(16, "big")
    if isinstance(key, (bytes, bytearray)):
        if len(key) != 16:
            raise ValueError("AES-128 key must be 16 bytes")
        return bytes(key)
    arr = np.asarray(key, dtype=np.uint8).reshape(-1)
    if arr.size != 16:
        raise ValueError("AES-128 key must be 16 bytes")
    return bytes(arr)


def aes128_round_keys(key) -> np.ndarray:
    """FIPS-197 key expansion. Returns (11, 16) uint8, standard byte order
    (round key r = w[4r] || w[4r+1] || w[4r+2] || w[4r+3])."""
    kb = np.frombuffer(key_to_bytes(key), dtype=np.uint8)
    words = [kb[4 * i : 4 * i + 4].copy() for i in range(4)]
    for i in range(4, 44):
        temp = words[i - 1].copy()
        if i % 4 == 0:
            temp = np.roll(temp, -1)  # RotWord
            temp = SBOX[temp]  # SubWord
            temp[0] ^= RCON[i // 4]
        words.append(words[i - 4] ^ temp)
    return np.stack([np.concatenate(words[4 * r : 4 * r + 4]) for r in range(11)])


def round_keys_to_binary(round_keys_flat: np.ndarray) -> np.ndarray:
    """(11, 16) flat round keys -> (11, 4, 4, 8) binary AES state matrices.

    Layout matches the neural state: [r, i, j, k] = bit k (MSB first) of byte
    b_{i+4j} of round key r (state matrix row i, column j).
    """
    rk = np.asarray(round_keys_flat, dtype=np.uint8)
    mats = rk.reshape(-1, 4, 4).transpose(0, 2, 1)  # [r, i, j] = flat[r, i + 4j]
    return np.unpackbits(mats[:, :, :, None], axis=-1)
