# SPDX-License-Identifier: GPL-3.0-or-later
"""Camellia-128 key schedule (classical, host-side numpy / Python ints).

Runs entirely on the host; only the expanded binary subkeys are injected into
the neural model as a tensor buffer. The KA derivation reuses
the golden F-function (host-side, RFC 3713 §2.2) — no neural key schedule.
"""

from __future__ import annotations

import numpy as np

from neural_ciphers.golden.camellia import SIGMA, camellia_f

_MASK64 = (1 << 64) - 1
_MASK128 = (1 << 128) - 1


def key_to_bytes(key) -> bytes:
    """Accept int (big-endian), bytes, or uint8 array. 128-bit keys only."""
    if isinstance(key, int):
        return key.to_bytes(16, "big")
    if isinstance(key, (bytes, bytearray)):
        if len(key) != 16:
            raise ValueError("Camellia-128 key must be 16 bytes")
        return bytes(key)
    arr = np.asarray(key, dtype=np.uint8).reshape(-1)
    if arr.size != 16:
        raise ValueError("Camellia-128 key must be 16 bytes")
    return bytes(arr)


def _f_int(x: int, k: int) -> int:
    """Golden F-function on 64-bit Python ints (key schedule is scalar)."""
    xb = np.frombuffer(x.to_bytes(8, "big"), dtype=np.uint8)[None, :]
    kb = np.frombuffer(k.to_bytes(8, "big"), dtype=np.uint8)
    return int.from_bytes(bytes(camellia_f(xb, kb)[0]), "big")


def _rotl128(x: int, n: int) -> int:
    n %= 128
    return ((x << n) | (x >> (128 - n))) & _MASK128 if n else x


def camellia128_ka(kl: int) -> int:
    """Derive the 128-bit KA from KL (RFC 3713 §2.2; KR = 0 for 128-bit keys)."""
    d1 = kl >> 64
    d2 = kl & _MASK64
    d2 ^= _f_int(d1, SIGMA[0])
    d1 ^= _f_int(d2, SIGMA[1])
    d1 ^= kl >> 64
    d2 ^= kl & _MASK64
    d2 ^= _f_int(d1, SIGMA[2])
    d1 ^= _f_int(d2, SIGMA[3])
    return (d1 << 64) | d2


def camellia128_round_keys(key) -> np.ndarray:
    """RFC 3713 §2.2 subkey generation for 128-bit keys.

    Returns (26, 8) uint8 in encryption *usage order*:
        0: kw1  1: kw2  2-7: k1..k6  8: ke1  9: ke2  10-15: k7..k12
        16: ke3  17: ke4  18-23: k13..k18  24: kw3  25: kw4
    (Decryption applies golden.camellia.DECRYPT_SUBKEY_ORDER to this array.)
    """
    kl = int.from_bytes(key_to_bytes(key), "big")
    ka = camellia128_ka(kl)

    def hi(x: int, n: int) -> int:
        return _rotl128(x, n) >> 64

    def lo(x: int, n: int) -> int:
        return _rotl128(x, n) & _MASK64

    subkeys = [
        hi(kl, 0), lo(kl, 0),        # kw1, kw2
        hi(ka, 0), lo(ka, 0),        # k1,  k2
        hi(kl, 15), lo(kl, 15),      # k3,  k4
        hi(ka, 15), lo(ka, 15),      # k5,  k6
        hi(ka, 30), lo(ka, 30),      # ke1, ke2
        hi(kl, 45), lo(kl, 45),      # k7,  k8
        hi(ka, 45),                  # k9
        lo(kl, 60),                  # k10
        hi(ka, 60), lo(ka, 60),      # k11, k12
        hi(kl, 77), lo(kl, 77),      # ke3, ke4
        hi(kl, 94), lo(kl, 94),      # k13, k14
        hi(ka, 94), lo(ka, 94),      # k15, k16
        hi(kl, 111), lo(kl, 111),    # k17, k18
        hi(ka, 111), lo(ka, 111),    # kw3, kw4
    ]
    return np.stack(
        [np.frombuffer(sk.to_bytes(8, "big"), dtype=np.uint8) for sk in subkeys]
    )


def subkeys_to_binary(subkeys: np.ndarray) -> np.ndarray:
    """(26, 8) uint8 subkeys -> (26, 64) binary, byte order, MSB first.

    Layout matches the flat (batch, 128)-bit neural state halves: bit index
    8*p + k = bit k (MSB first) of subkey byte p.
    """
    return np.unpackbits(np.asarray(subkeys, dtype=np.uint8), axis=-1)
