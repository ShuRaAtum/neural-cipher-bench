# SPDX-License-Identifier: GPL-3.0-or-later
"""ARIA-128 key schedule (classical, host-side numpy — RFC 5794 §2.2).

Runs entirely on the host; only the expanded binary round keys are injected
into the neural model as a tensor buffer. ARIA derives its
round keys from a 3-round 256-bit Feistel pass over (KL, KR) with the odd /
even round functions FO / FE and 1/PI-derived constants, followed by 128-bit
rotations. Decryption keys reuse the encryption keys through the (involutive)
diffusion layer A, so the decryption network is structurally identical to the
encryption network (RFC 5794 §2.3.2).
"""

from __future__ import annotations

import numpy as np

from neural_ciphers.golden.aria import NUMBER_OF_ROUNDS, diffusion_a, substitution_layer

_CK = [
    np.frombuffer(bytes.fromhex(h), dtype=np.uint8)
    for h in (
        "517cc1b727220a94fe13abe8fa9a6ee0",
        "6db14acc9e21c820ff28b1d5ef5de2b0",
        "db92371d2126e9700324977504e8c90e",
    )
]


def key_to_bytes(key) -> bytes:
    """Accept int (big-endian), bytes, or uint8 array — as in keyschedule.aes."""
    if isinstance(key, int):
        return key.to_bytes(16, "big")
    if isinstance(key, (bytes, bytearray)):
        if len(key) != 16:
            raise ValueError("ARIA-128 key must be 16 bytes")
        return bytes(key)
    arr = np.asarray(key, dtype=np.uint8).reshape(-1)
    if arr.size != 16:
        raise ValueError("ARIA-128 key must be 16 bytes")
    return bytes(arr)


def _round_function(value: np.ndarray, ck: np.ndarray, layer_type: int) -> np.ndarray:
    """FO (layer_type=1) / FE (layer_type=2): A(SL(value ^ CK))."""
    return diffusion_a(substitution_layer((value ^ ck)[None, :], layer_type))[0]


def _rotr(value: np.ndarray, bits: int) -> np.ndarray:
    """Right-rotate a 16-byte value by `bits` (as one 128-bit string)."""
    as_int = int.from_bytes(bytes(value), "big")
    bits %= 128
    rotated = ((as_int >> bits) | (as_int << (128 - bits))) & ((1 << 128) - 1)
    return np.frombuffer(rotated.to_bytes(16, "big"), dtype=np.uint8)


def aria128_key_material(key) -> np.ndarray:
    """W0..W3 of RFC 5794 §2.2 for a 128-bit key (KR = 0). Returns (4, 16) uint8."""
    kl = np.frombuffer(key_to_bytes(key), dtype=np.uint8)  # KR = 0 for 128-bit keys
    w0 = kl
    w1 = _round_function(w0, _CK[0], 1)  # FO(W0, CK1) ^ KR, KR == 0
    w2 = _round_function(w1, _CK[1], 2) ^ w0
    w3 = _round_function(w2, _CK[2], 1) ^ w1
    return np.stack((w0, w1, w2, w3))


def aria128_round_keys(key) -> np.ndarray:
    """RFC 5794 §2.2 encryption round keys ek1..ek13. Returns (13, 16) uint8."""
    w0, w1, w2, w3 = aria128_key_material(key)
    # <<< 61 == >>> 67 and <<< 31 == >>> 97 on 128-bit strings.
    eks = [
        w0 ^ _rotr(w1, 19),
        w1 ^ _rotr(w2, 19),
        w2 ^ _rotr(w3, 19),
        _rotr(w0, 19) ^ w3,
        w0 ^ _rotr(w1, 31),
        w1 ^ _rotr(w2, 31),
        w2 ^ _rotr(w3, 31),
        _rotr(w0, 31) ^ w3,
        w0 ^ _rotr(w1, -61),
        w1 ^ _rotr(w2, -61),
        w2 ^ _rotr(w3, -61),
        _rotr(w0, -61) ^ w3,
        w0 ^ _rotr(w1, -31),
    ]
    return np.stack(eks)


def aria128_decryption_round_keys(key) -> np.ndarray:
    """RFC 5794 §2.2 decryption round keys dk1..dk13. Returns (13, 16) uint8.

    dk1 = ek13, dk_i = A(ek_{14-i}) for i = 2..12, dk13 = ek1.
    """
    ek = aria128_round_keys(key)
    n = NUMBER_OF_ROUNDS
    dks = [ek[n]]
    for i in range(2, n + 1):
        dks.append(diffusion_a(ek[n + 1 - i][None, :])[0])
    dks.append(ek[0])
    return np.stack(dks)


def round_keys_to_binary(round_keys_flat: np.ndarray) -> np.ndarray:
    """(13, 16) flat round keys -> (13, 16, 8) binary, RFC byte order, MSB first.

    Matches the neural state layout (batch, 16, 8): [r, i, k] = bit k of byte x_i.
    """
    rk = np.asarray(round_keys_flat, dtype=np.uint8)
    return np.unpackbits(rk[:, :, None], axis=-1)
