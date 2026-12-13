# SPDX-License-Identifier: GPL-3.0-or-later
"""ChaCha20 "key schedule" (classical, host-side numpy).

For ChaCha the key schedule is state initialisation (RFC 8439 §2.3): the
16-word initial state is constants || key || counter || nonce. It runs
entirely on the host; only the binary encoding of the initial state is
injected into the neural model as a tensor buffer, exactly
like the AES round keys.

Key sizes: RFC 8439 defines the 256-bit key (constant "expand 32-byte k").
The original DJB ChaCha additionally defines a 128-bit-key variant (constant
"expand 16-byte k", key halves repeated); it is supported here so the shared
benchmark harness key (16 bytes) works unchanged, but all official KAT use
32-byte keys.
"""

from __future__ import annotations

import numpy as np

# "expand 32-byte k" / "expand 16-byte k" as four little-endian words each.
SIGMA = np.frombuffer(b"expand 32-byte k", dtype="<u4").astype(np.uint32)
TAU = np.frombuffer(b"expand 16-byte k", dtype="<u4").astype(np.uint32)


def key_to_bytes(key) -> bytes:
    """Accept int (big-endian, 32 bytes), bytes, or uint8 array of 32 or 16 bytes."""
    if isinstance(key, int):
        return key.to_bytes(32, "big")
    if isinstance(key, (bytes, bytearray)):
        kb = bytes(key)
    else:
        kb = bytes(np.asarray(key, dtype=np.uint8).reshape(-1))
    if len(kb) not in (32, 16):
        raise ValueError("ChaCha20 key must be 32 bytes (or 16 bytes, DJB variant)")
    return kb


def nonce_to_bytes(nonce) -> bytes:
    """Accept None (zero nonce), int (big-endian, 12 bytes), bytes, or uint8 array."""
    if nonce is None:
        return bytes(12)
    if isinstance(nonce, int):
        return nonce.to_bytes(12, "big")
    if isinstance(nonce, (bytes, bytearray)):
        nb = bytes(nonce)
    else:
        nb = bytes(np.asarray(nonce, dtype=np.uint8).reshape(-1))
    if len(nb) != 12:
        raise ValueError("ChaCha20 nonce must be 12 bytes (RFC 8439)")
    return nb


def chacha20_state_words(key, counter: int = 0, nonce=None) -> np.ndarray:
    """RFC 8439 §2.3 initial state: (16,) uint32 = constants||key||counter||nonce.

    Key/nonce bytes are loaded as little-endian words; the counter is one
    little-endian word at position 12.
    """
    kb = key_to_bytes(key)
    if len(kb) == 32:
        const, key_words = SIGMA, np.frombuffer(kb, dtype="<u4").astype(np.uint32)
    else:  # DJB 128-bit-key variant: tau constant, key halves repeated
        half = np.frombuffer(kb, dtype="<u4").astype(np.uint32)
        const, key_words = TAU, np.concatenate([half, half])
    counter_word = np.array([counter & 0xFFFFFFFF], dtype=np.uint32)
    nonce_words = np.frombuffer(nonce_to_bytes(nonce), dtype="<u4").astype(np.uint32)
    return np.concatenate([const, key_words, counter_word, nonce_words])


def state_words_to_bytes(words: np.ndarray) -> np.ndarray:
    """(16,) uint32 state -> (64,) uint8 serialized little-endian per word."""
    return np.asarray(words, dtype=np.uint32).astype("<u4").view(np.uint8).reshape(-1)


def initial_state_binary(key, counter: int = 0, nonce=None) -> np.ndarray:
    """(1, 512) binary encoding of the serialized initial state.

    Bit layout matches the model input: serialized bytes in order, each byte
    MSB first (core.encoding.blocks_to_bits). This is the `round_keys_binary`
    array injected into NeuralChaCha20 (n_round_keys == 1: the whole schedule
    is one state).
    """
    state_bytes = state_words_to_bytes(chacha20_state_words(key, counter, nonce))
    return np.unpackbits(state_bytes)[None, :]
