# SPDX-License-Identifier: GPL-3.0-or-later
"""SM4 key schedule (classical, host-side numpy) — GB/T 32907-2016.

Runs entirely on the host; only the expanded binary round keys are injected
into the neural model as a tensor buffer.

    (K0..K3) = (MK0..MK3) ^ (FK0..FK3)
    rk_i = K_{i+4} = K_i ^ T'(K_{i+1} ^ K_{i+2} ^ K_{i+3} ^ CK_i)
    T' = L' ∘ tau,  L'(B) = B ^ (B <<< 13) ^ (B <<< 23)

Decryption uses the same keys in reverse order; the neural model indexes the
encryption-order buffer backwards, so only one layout exists.
"""

from __future__ import annotations

import numpy as np

from neural_ciphers.golden.sm4 import CK, FK, _t_key


def key_to_bytes(key) -> bytes:
    """Accept int (big-endian), bytes, or uint8 array."""
    if isinstance(key, int):
        return key.to_bytes(16, "big")
    if isinstance(key, (bytes, bytearray)):
        if len(key) != 16:
            raise ValueError("SM4 key must be 16 bytes")
        return bytes(key)
    arr = np.asarray(key, dtype=np.uint8).reshape(-1)
    if arr.size != 16:
        raise ValueError("SM4 key must be 16 bytes")
    return bytes(arr)


def sm4_round_keys(key) -> np.ndarray:
    """GB/T 32907-2016 key expansion. Returns (32,) uint32 round keys rk_0..rk_31
    (encryption order)."""
    kb = np.frombuffer(key_to_bytes(key), dtype=np.uint8).reshape(4, 4).astype(np.uint32)
    mk = (kb[:, 0] << 24) | (kb[:, 1] << 16) | (kb[:, 2] << 8) | kb[:, 3]
    k = list(mk ^ FK)
    rk = []
    for i in range(32):
        k.append(k[i] ^ _t_key(k[i + 1] ^ k[i + 2] ^ k[i + 3] ^ CK[i]))
        rk.append(k[-1])
    return np.array(rk, dtype=np.uint32)


def round_keys_to_binary(round_keys: np.ndarray) -> np.ndarray:
    """(32,) uint32 round keys -> (32, 32) binary matrix, bit k (MSB first) of
    rk_i at [i, k] — matching the (batch, 32) neural word layout."""
    rk = np.asarray(round_keys, dtype=np.uint32)
    shifts = np.arange(31, -1, -1, dtype=np.uint32)
    return ((rk[:, None] >> shifts) & np.uint32(1)).astype(np.uint8)
