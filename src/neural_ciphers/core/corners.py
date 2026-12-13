# SPDX-License-Identifier: GPL-3.0-or-later
# Derived from `utils.py` of "Deep Neural Cryptography"
# (D. Gérault, A. Hambitzer, E. Ronen, A. Shamir, https://eprint.iacr.org/2025/288).
# Original code © the original authors, licensed GPL-3.0. Generalised here to
# arbitrary boolean functions and n-input XORs for the shared cipher core.
"""Corner-function framework.

Core insight: any boolean function f: {0,1}^n -> {0,1} is represented
bit-exactly by a 2-layer ReLU network with one "corner" neuron per satisfying input.
A corner neuron for input pattern (corner) v fires exactly 1 on x == v and <= 0 on
every other 0/1 input, so summing the neurons of all satisfying corners evaluates f.

All builders return plain numpy arrays; encoding to torch dtype/device is done by
the caller through :class:`neural_ciphers.core.config.NeuralConfig`.
"""

from __future__ import annotations

from itertools import product
from typing import Callable, Sequence

import numpy as np


def get_corner_weights_and_biases(
    corner: Sequence[int], c_parameter: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Weights/bias of the ReLU corner neuron for input pattern `corner`.

    The neuron outputs exactly 1 on x == corner and <= 0 on all other 0/1 inputs
    (before ReLU), for any c_parameter > 0. With c_parameter == 1.0 the weights
    are ±1 and the bias is an integer (integer network).
    """
    n = len(corner)
    weights = np.array([(1.0 if coord == 1 else -1.0) / c_parameter for coord in corner])
    bias = np.array(
        (-n / c_parameter) + 1.0 + sum((1.0 / c_parameter) for coord in corner if coord == 0)
    )
    return weights, bias


def build_256_corners(c_parameter: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """All 256 corner neurons over one byte (8 bits, MSB first).

    Returns (W, B) with W.shape == (256, 8), B.shape == (256,). Applied to a
    binary byte, the ReLU output is the one-hot indicator of the byte value —
    the substrate on which any 8-bit table lookup becomes a linear mapping.
    """
    B, W = [], []
    for corner in range(256):
        bits = np.unpackbits(np.uint8(corner))
        w, b = get_corner_weights_and_biases(bits, c_parameter)
        W.append(w)
        B.append(b)
    return np.array(W), np.array(B)


def get_linear_mapping(tab: Sequence[int], n_output_bits: int = 8) -> np.ndarray:
    """Linear (0/1) mapping from a one-hot table index to the table output bits.

    Returns SumW with shape (n_output_bits, len(tab)): SumW[k, x] == 1 iff output
    bit k (MSB first) of tab[x] is set. Composed after :func:`build_256_corners`
    this evaluates an arbitrary lookup table bit-exactly.
    """
    tab = np.asarray(tab, dtype=np.uint64)
    SumW = np.zeros((n_output_bits, len(tab)))
    for output_bit_index in range(n_output_bits):
        corners = np.where(((tab >> np.uint64(n_output_bits - 1 - output_bit_index)) & np.uint64(1)) > 0)
        SumW[output_bit_index, corners] = 1
    return SumW


def truth_table(f: Callable[..., int], nargs: int = -1) -> list[tuple[tuple[int, ...], int]]:
    """Truth table of a boolean function as [(input_bits, output_bit), ...].

    If f uses *args, pass nargs explicitly; otherwise the arity is inferred.
    """
    if nargs == -1:
        nargs = f.__code__.co_argcount
    return [(bits, int(bool(f(*bits)))) for bits in product((0, 1), repeat=nargs)]


def get_f_corners(f: Callable[..., int], nargs: int = -1) -> list[list[int]]:
    """Corners (satisfying inputs) of an arbitrary boolean function f."""
    return [list(bits) for bits, out in truth_table(f, nargs) if out == 1]


def build_xor_n_weights_and_biases(
    n_inputs: int, c_parameter: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Corner weights/biases of the n-input XOR.

    An n-input XOR has exactly 2^(n-1) satisfying corners (odd-parity inputs),
    hence 2^(n-1) neurons. Wide XORs
    (fan-in >= 5) should be decomposed into xor4 trees instead.

    Returns (W, B) with W.shape == (2^(n-1), n_inputs). The XOR value is the
    plain sum of the ReLU corner outputs (at most one corner fires).
    """
    corners_list = [list(bits) for bits in product((0, 1), repeat=n_inputs) if sum(bits) % 2 == 1]
    W, B = [], []
    for corner in corners_list:
        w, b = get_corner_weights_and_biases(corner, c_parameter)
        W.append(w)
        B.append(b)
    return np.array(W), np.array(B)


def build_xor_weights_and_biases(c_parameter: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """2-input XOR corners: (W, B), W.shape == (2, 2). Used by AddRoundKey."""
    return build_xor_n_weights_and_biases(2, c_parameter)


def build_xor4_weights_and_biases(c_parameter: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """4-input XOR corners: (W, B), W.shape == (8, 4). Used by MDS/diffusion layers."""
    return build_xor_n_weights_and_biases(4, c_parameter)
