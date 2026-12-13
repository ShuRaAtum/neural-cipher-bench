# SPDX-License-Identifier: GPL-3.0-or-later
"""Block <-> bit-vector encodings shared by golden refs, gates and the harness.

Canonical layouts:
  * block: (n, block_bytes) uint8, standard byte order (b0 first, as in FIPS-197).
  * bits:  (n, block_bytes*8) — bytes in order, each byte MSB first
           (== np.unpackbits). This is exactly the (batch, 128) layout consumed
           by the reference `nn_aes.py` models and by NeuralCipherBase.
"""

from __future__ import annotations

import numpy as np
import torch


def hex_to_block(s: str) -> np.ndarray:
    """Hex string -> (block_bytes,) uint8."""
    return np.frombuffer(bytes.fromhex(s), dtype=np.uint8).copy()


def block_to_hex(block: np.ndarray) -> str:
    return bytes(np.asarray(block, dtype=np.uint8).reshape(-1)).hex()


def int_to_block(x: int, n_bytes: int = 16) -> np.ndarray:
    return np.frombuffer(int(x).to_bytes(n_bytes, "big"), dtype=np.uint8).copy()


def block_to_int(block: np.ndarray) -> int:
    return int.from_bytes(bytes(np.asarray(block, dtype=np.uint8).reshape(-1)), "big")


def blocks_to_bits(blocks: np.ndarray) -> np.ndarray:
    """(n, B) uint8 blocks -> (n, 8B) uint8 bit vectors (MSB first per byte)."""
    blocks = np.atleast_2d(np.asarray(blocks, dtype=np.uint8))
    return np.unpackbits(blocks, axis=1)


def bits_to_blocks(bits: np.ndarray) -> np.ndarray:
    """(n, 8B) 0/1 array -> (n, B) uint8 blocks."""
    bits = np.atleast_2d(np.asarray(bits, dtype=np.uint8))
    return np.packbits(bits, axis=1)


def tensor_to_blocks(t: torch.Tensor, strict: bool = True) -> np.ndarray:
    """Model output (n, 8B) float tensor -> (n, B) uint8 blocks.

    With strict=True (the correctness-gate setting) any output value not exactly
    0.0 or 1.0 raises — no rounding is allowed, bit-exactness is the gate.
    """
    arr = t.detach().to("cpu", torch.float32).numpy()
    if strict and not np.all((arr == 0.0) | (arr == 1.0)):
        bad = arr[(arr != 0.0) & (arr != 1.0)]
        raise ValueError(
            f"non-boolean model output (bit-exactness violated): {bad[:8]!r} ..."
        )
    return bits_to_blocks(arr.astype(np.uint8))
