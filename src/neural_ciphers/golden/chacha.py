# SPDX-License-Identifier: GPL-3.0-or-later
"""Golden ChaCha20 (plain numpy, exact uint32 arithmetic) — keystream/encryption
oracles for the random-equivalence gate.

Straightforward RFC 8439 §2.3 implementation, vectorised over a batch of
states. The unit of computation is the ChaCha20 *block function*:
16 uint32 state words -> 16 uint32 output words (20 rounds + feed-forward
addition of the initial state). Serialization is little-endian per word
(RFC 8439 §2.3). Encryption == decryption == XOR with the keystream.

`rounds` is exposed for the round-reduced control experiments of the ARX
depth study; the RFC
value is 20 and reduced variants must be even (column/diagonal pairs).
"""

from __future__ import annotations

import numpy as np

# Column and diagonal quarter-round word indices (RFC 8439 §2.3 inner block).
_COLUMNS = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]])
_DIAGONALS = np.array([[0, 1, 2, 3], [5, 6, 7, 4], [10, 11, 8, 9], [15, 12, 13, 14]])


def rotl32(x: np.ndarray, n: int) -> np.ndarray:
    """Rotate uint32 array left by n bits."""
    x = np.asarray(x, dtype=np.uint32)
    return ((x << np.uint32(n)) | (x >> np.uint32(32 - n))).astype(np.uint32)


def quarter_round(a, b, c, d):
    """RFC 8439 §2.1 quarter round on uint32 arrays (mod 2^32 add / XOR / rotl)."""
    a = (a + b).astype(np.uint32); d = rotl32(d ^ a, 16)
    c = (c + d).astype(np.uint32); b = rotl32(b ^ c, 12)
    a = (a + b).astype(np.uint32); d = rotl32(d ^ a, 8)
    c = (c + d).astype(np.uint32); b = rotl32(b ^ c, 7)
    return a, b, c, d


def _as_states(states) -> np.ndarray:
    s = np.atleast_2d(np.asarray(states, dtype=np.uint32))
    if s.shape[-1] != 16:
        raise ValueError(f"expected (n, 16) uint32 states, got shape {s.shape}")
    return s


def chacha_rounds(states: np.ndarray, rounds: int = 20) -> np.ndarray:
    """Inner rounds only (no feed-forward add): (n, 16) uint32 -> (n, 16) uint32."""
    if rounds % 2 != 0 or rounds < 2:
        raise ValueError(f"ChaCha round count must be even and >= 2, got {rounds}")
    s = _as_states(states).copy()
    for r in range(rounds):
        idx = _COLUMNS if r % 2 == 0 else _DIAGONALS
        a, b, c, d = quarter_round(s[:, idx[0]], s[:, idx[1]], s[:, idx[2]], s[:, idx[3]])
        s[:, idx[0]], s[:, idx[1]], s[:, idx[2]], s[:, idx[3]] = a, b, c, d
    return s


def chacha20_block_words(states: np.ndarray, rounds: int = 20) -> np.ndarray:
    """ChaCha20 block function on word states: rounds + initial-state addition."""
    s = _as_states(states)
    return (chacha_rounds(s, rounds) + s).astype(np.uint32)


def words_to_bytes(words: np.ndarray) -> np.ndarray:
    """(n, 16) uint32 -> (n, 64) uint8, little-endian per word (RFC 8439 §2.3)."""
    w = np.atleast_2d(np.asarray(words, dtype=np.uint32))
    return w.astype("<u4").view(np.uint8).reshape(w.shape[0], -1)


def bytes_to_words(state_bytes: np.ndarray) -> np.ndarray:
    """(n, 64) uint8 -> (n, 16) uint32, little-endian per word."""
    b = np.atleast_2d(np.asarray(state_bytes, dtype=np.uint8))
    if b.shape[-1] != 64:
        raise ValueError(f"expected (n, 64) uint8 serialized states, got shape {b.shape}")
    return np.ascontiguousarray(b).view("<u4").astype(np.uint32)


def chacha20_block_bytes(state_bytes: np.ndarray, rounds: int = 20) -> np.ndarray:
    """Block function on serialized states: (n, 64) uint8 -> (n, 64) uint8."""
    return words_to_bytes(chacha20_block_words(bytes_to_words(state_bytes), rounds))


def chacha20_keystream(key, counter: int, nonce, n_blocks: int, rounds: int = 20) -> np.ndarray:
    """Keystream for blocks counter .. counter+n_blocks-1: (n_blocks*64,) uint8."""
    from neural_ciphers.keyschedule.chacha import chacha20_state_words  # local: avoids import cycle

    states = np.stack(
        [chacha20_state_words(key, counter + j, nonce) for j in range(n_blocks)]
    )
    return words_to_bytes(chacha20_block_words(states, rounds)).reshape(-1)


def chacha20_encrypt(data, key, counter: int, nonce, rounds: int = 20) -> np.ndarray:
    """RFC 8439 §2.4 ChaCha20 cipher. Decryption is the identical operation."""
    buf = np.frombuffer(bytes(data), dtype=np.uint8) if isinstance(data, (bytes, bytearray)) \
        else np.asarray(data, dtype=np.uint8).reshape(-1)
    n_blocks = -(-buf.size // 64)
    ks = chacha20_keystream(key, counter, nonce, n_blocks, rounds)
    return (buf ^ ks[: buf.size]).astype(np.uint8)
