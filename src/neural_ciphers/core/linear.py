# SPDX-License-Identifier: GPL-3.0-or-later
# Derived from the linear-mapping utilities in `utils.py` of "Deep Neural Cryptography"
# (D. Gérault, A. Hambitzer, E. Ronen, A. Shamir, https://eprint.iacr.org/2025/288).
# Original code © the original authors, licensed GPL-3.0.
"""Table -> linear-mapping weights: S-boxes, GF(2^8) constant multiplication, fusion.

Any byte-to-byte table T becomes the linear read-out `get_linear_mapping(T)` applied
to the one-hot corner expansion of the input byte. GF multiplications and T-table
fusions (S-box ∘ GF-mul) are just special tables.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from neural_ciphers.core.corners import get_linear_mapping


def sbox_to_weights(sbox: Sequence[int], n_output_bits: int = 8) -> np.ndarray:
    """Linear read-out weights (n_output_bits, 256) for an 8-bit S-box (or any table)."""
    return get_linear_mapping(sbox, n_output_bits)


def gf_mul_table(multiplier: int, poly: int = 0x11B) -> np.ndarray:
    """Multiplication table x -> multiplier * x in GF(2^8) mod `poly` (AES: 0x11B).

    Returns a (256,) uint8 table; replaces the hardcoded MUL2/MUL3/... tables of
    the reference implementation.
    """
    table = np.zeros(256, dtype=np.uint8)
    for x in range(256):
        a, b, acc = multiplier, x, 0
        while a:
            if a & 1:
                acc ^= b
            a >>= 1
            b <<= 1
            if b & 0x100:
                b ^= poly
        table[x] = acc
    return table


def gf_mul_to_weights(multiplier: int, poly: int = 0x11B) -> np.ndarray:
    """Linear read-out weights (8, 256) of a GF(2^8) constant multiplication."""
    return get_linear_mapping(gf_mul_table(multiplier, poly))


def table_compose(outer: Sequence[int], inner: Sequence[int]) -> np.ndarray:
    """Compose two byte tables: x -> outer[inner[x]] (T-table fusion, e.g. MUL2∘SBOX)."""
    return np.asarray(outer, dtype=np.uint8)[np.asarray(inner, dtype=np.uint8)]
