# SPDX-License-Identifier: GPL-3.0-or-later
"""Golden SM4 (plain numpy, exact integer arithmetic) — encryption and
decryption oracles for the random-equivalence gate.

Straightforward GB/T 32907-2016 implementation, vectorised over a batch of
blocks. Blocks are (n, 16) uint8 in standard byte order; internally the state
is four big-endian 32-bit words X0..X3 (X0 = bytes 0..3).

Round function (i = 0..31):
    X_{i+4} = X_i ^ T(X_{i+1} ^ X_{i+2} ^ X_{i+3} ^ rk_i)
    T = L ∘ tau,  tau = bytewise S-box,
    L(B) = B ^ (B <<< 2) ^ (B <<< 10) ^ (B <<< 18) ^ (B <<< 24)
Ciphertext is the reversed final window (X35, X34, X33, X32); decryption is
the same schedule with the round keys in reverse order.
"""

from __future__ import annotations

import numpy as np

# GB/T 32907-2016 S-box (spec constant).
SBOX = np.array([
    0xD6, 0x90, 0xE9, 0xFE, 0xCC, 0xE1, 0x3D, 0xB7, 0x16, 0xB6, 0x14, 0xC2, 0x28, 0xFB, 0x2C, 0x05,
    0x2B, 0x67, 0x9A, 0x76, 0x2A, 0xBE, 0x04, 0xC3, 0xAA, 0x44, 0x13, 0x26, 0x49, 0x86, 0x06, 0x99,
    0x9C, 0x42, 0x50, 0xF4, 0x91, 0xEF, 0x98, 0x7A, 0x33, 0x54, 0x0B, 0x43, 0xED, 0xCF, 0xAC, 0x62,
    0xE4, 0xB3, 0x1C, 0xA9, 0xC9, 0x08, 0xE8, 0x95, 0x80, 0xDF, 0x94, 0xFA, 0x75, 0x8F, 0x3F, 0xA6,
    0x47, 0x07, 0xA7, 0xFC, 0xF3, 0x73, 0x17, 0xBA, 0x83, 0x59, 0x3C, 0x19, 0xE6, 0x85, 0x4F, 0xA8,
    0x68, 0x6B, 0x81, 0xB2, 0x71, 0x64, 0xDA, 0x8B, 0xF8, 0xEB, 0x0F, 0x4B, 0x70, 0x56, 0x9D, 0x35,
    0x1E, 0x24, 0x0E, 0x5E, 0x63, 0x58, 0xD1, 0xA2, 0x25, 0x22, 0x7C, 0x3B, 0x01, 0x21, 0x78, 0x87,
    0xD4, 0x00, 0x46, 0x57, 0x9F, 0xD3, 0x27, 0x52, 0x4C, 0x36, 0x02, 0xE7, 0xA0, 0xC4, 0xC8, 0x9E,
    0xEA, 0xBF, 0x8A, 0xD2, 0x40, 0xC7, 0x38, 0xB5, 0xA3, 0xF7, 0xF2, 0xCE, 0xF9, 0x61, 0x15, 0xA1,
    0xE0, 0xAE, 0x5D, 0xA4, 0x9B, 0x34, 0x1A, 0x55, 0xAD, 0x93, 0x32, 0x30, 0xF5, 0x8C, 0xB1, 0xE3,
    0x1D, 0xF6, 0xE2, 0x2E, 0x82, 0x66, 0xCA, 0x60, 0xC0, 0x29, 0x23, 0xAB, 0x0D, 0x53, 0x4E, 0x6F,
    0xD5, 0xDB, 0x37, 0x45, 0xDE, 0xFD, 0x8E, 0x2F, 0x03, 0xFF, 0x6A, 0x72, 0x6D, 0x6C, 0x5B, 0x51,
    0x8D, 0x1B, 0xAF, 0x92, 0xBB, 0xDD, 0xBC, 0x7F, 0x11, 0xD9, 0x5C, 0x41, 0x1F, 0x10, 0x5A, 0xD8,
    0x0A, 0xC1, 0x31, 0x88, 0xA5, 0xCD, 0x7B, 0xBD, 0x2D, 0x74, 0xD0, 0x12, 0xB8, 0xE5, 0xB4, 0xB0,
    0x89, 0x69, 0x97, 0x4A, 0x0C, 0x96, 0x77, 0x7E, 0x65, 0xB9, 0xF1, 0x09, 0xC5, 0x6E, 0xC6, 0x84,
    0x18, 0xF0, 0x7D, 0xEC, 0x3A, 0xDC, 0x4D, 0x20, 0x79, 0xEE, 0x5F, 0x3E, 0xD7, 0xCB, 0x39, 0x48,
], dtype=np.uint8)

# System parameter FK and fixed parameter CK (spec constants; CK is computed:
# byte j of CK_i is (4i + j) * 7 mod 256).
FK = np.array([0xA3B1BAC6, 0x56AA3350, 0x677D9197, 0xB27022DC], dtype=np.uint32)
CK = np.array(
    [
        sum((((4 * i + j) * 7) % 256) << (24 - 8 * j) for j in range(4))
        for i in range(32)
    ],
    dtype=np.uint32,
)

# L / L' rotation amounts (encryption round vs key schedule).
ROT_L = (2, 10, 18, 24)
ROT_L_PRIME = (13, 23)


def _as_blocks(x) -> np.ndarray:
    blocks = np.atleast_2d(np.asarray(x, dtype=np.uint8))
    if blocks.shape[-1] != 16:
        raise ValueError(f"expected (n, 16) uint8 blocks, got shape {blocks.shape}")
    return blocks


def _rotl32(x: np.ndarray, r: int) -> np.ndarray:
    x = x.astype(np.uint32, copy=False)
    return (x << np.uint32(r)) | (x >> np.uint32(32 - r))


def _blocks_to_words(blocks: np.ndarray) -> np.ndarray:
    """(n, 16) uint8 -> (n, 4) uint32 big-endian words."""
    b = blocks.reshape(-1, 4, 4).astype(np.uint32)
    return (b[:, :, 0] << 24) | (b[:, :, 1] << 16) | (b[:, :, 2] << 8) | b[:, :, 3]

def _words_to_blocks(words: np.ndarray) -> np.ndarray:
    """(n, 4) uint32 -> (n, 16) uint8 big-endian bytes."""
    w = words[:, :, None]
    shifts = np.array([24, 16, 8, 0], dtype=np.uint32)
    return ((w >> shifts) & np.uint32(0xFF)).astype(np.uint8).reshape(-1, 16)


def _tau(x: np.ndarray) -> np.ndarray:
    """Bytewise S-box on (n,) uint32 words."""
    out = np.zeros_like(x)
    for shift in (24, 16, 8, 0):
        out |= SBOX[(x >> np.uint32(shift)) & np.uint32(0xFF)].astype(np.uint32) << np.uint32(shift)
    return out


def _ell(b: np.ndarray, rotations=ROT_L) -> np.ndarray:
    """Linear diffusion L (or L' with `rotations=ROT_L_PRIME`)."""
    out = b
    for r in rotations:
        out = out ^ _rotl32(b, r)
    return out


def _t_round(x: np.ndarray) -> np.ndarray:
    """T = L ∘ tau (encryption round)."""
    return _ell(_tau(x))


def _t_key(x: np.ndarray) -> np.ndarray:
    """T' = L' ∘ tau (key schedule)."""
    return _ell(_tau(x), ROT_L_PRIME)


def _crypt(blocks: np.ndarray, rk: np.ndarray) -> np.ndarray:
    """Run the 32-round schedule with the given round-key order."""
    x = _blocks_to_words(_as_blocks(blocks))
    x0, x1, x2, x3 = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
    for i in range(32):
        x0, x1, x2, x3 = x1, x2, x3, x0 ^ _t_round(x1 ^ x2 ^ x3 ^ rk[i])
    return _words_to_blocks(np.stack((x3, x2, x1, x0), axis=1))


def sm4_encrypt_blocks(blocks, key) -> np.ndarray:
    """Encrypt (n, 16) uint8 blocks under a 16-byte / int key. Returns (n, 16) uint8."""
    from neural_ciphers.keyschedule.sm4 import sm4_round_keys  # local: avoids import cycle

    return _crypt(blocks, sm4_round_keys(key))


def sm4_decrypt_blocks(blocks, key) -> np.ndarray:
    """Decrypt (n, 16) uint8 blocks under a 16-byte / int key. Returns (n, 16) uint8."""
    from neural_ciphers.keyschedule.sm4 import sm4_round_keys  # local: avoids import cycle

    return _crypt(blocks, sm4_round_keys(key)[::-1])


def sm4_encrypt_iterated(block, key, iterations: int) -> np.ndarray:
    """Iterated single-block encryption c = E_k^iterations(p) — the GB/T
    32907-2016 example 2 vector (1,000,000 rounds of encryption).

    Uses a T-table (L ∘ tau fused per byte) and pure-Python integers: the
    sequential dependency defeats numpy batching, and per-call numpy overhead
    would make 10^6 iterations impractically slow in the gate.
    """
    from neural_ciphers.keyschedule.sm4 import sm4_round_keys  # local: avoids import cycle

    # T-table i: b -> L(SBOX[b] << (24 - 8i)); tau is bytewise, so
    # T(x) = T0[x>>24] ^ T1[(x>>16)&ff] ^ T2[(x>>8)&ff] ^ T3[x&ff].
    t0, t1, t2, t3 = (
        _ell(SBOX.astype(np.uint32) << np.uint32(shift)).tolist() for shift in (24, 16, 8, 0)
    )
    rk = sm4_round_keys(key).tolist()

    b = np.asarray(block, dtype=np.uint8).reshape(16)
    x0, x1, x2, x3 = (int.from_bytes(bytes(b[4 * i : 4 * i + 4]), "big") for i in range(4))
    for _ in range(iterations):
        for k in rk:
            t = x1 ^ x2 ^ x3 ^ k
            x0, x1, x2, x3 = (
                x1,
                x2,
                x3,
                x0 ^ t0[t >> 24] ^ t1[(t >> 16) & 0xFF] ^ t2[(t >> 8) & 0xFF] ^ t3[t & 0xFF],
            )
        x0, x1, x2, x3 = x3, x2, x1, x0
    out = b"".join(x.to_bytes(4, "big") for x in (x0, x1, x2, x3))
    return np.frombuffer(out, dtype=np.uint8).copy()
