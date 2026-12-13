# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for the shared corner-function core."""

from itertools import product

import numpy as np
import pytest
import torch

from neural_ciphers.core.corners import (
    build_256_corners,
    build_xor4_weights_and_biases,
    build_xor_n_weights_and_biases,
    build_xor_weights_and_biases,
    get_corner_weights_and_biases,
    get_f_corners,
    get_linear_mapping,
)
from neural_ciphers.core.layers import ClippingLayer, SumBumpsLayer
from neural_ciphers.golden.aes import SBOX


def eval_corner_network(corners_list, x_bits, c_parameter=1.0):
    """Evaluate sum of ReLU corner neurons on a 0/1 input (numpy, exact)."""
    total = 0.0
    for corner in corners_list:
        w, b = get_corner_weights_and_biases(corner, c_parameter)
        total += max(0.0, float(np.dot(w, x_bits) + b))
    return total


@pytest.mark.parametrize("c_parameter", [1.0, 0.5])
@pytest.mark.parametrize(
    "f,nargs",
    [
        (lambda x0, x1: x0 ^ x1, 2),
        (lambda x0, x1: x0 & x1, 2),
        (lambda x0, x1: x0 | x1, 2),
        (lambda x0, x1, x2: (x0 & x1) | (~x2 & 1), 3),  # arbitrary boolean function
        (lambda x0, x1, x2, x3: x0 ^ x1 ^ x2 ^ x3, 4),
    ],
)
def test_corner_network_is_bit_exact_for_any_boolean_function(f, nargs, c_parameter):
    corners = get_f_corners(f, nargs)
    for bits in product((0, 1), repeat=nargs):
        assert eval_corner_network(corners, np.array(bits), c_parameter) == f(*bits) & 1


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_xor_n_has_2_pow_n_minus_1_corners(n):
    W, B = build_xor_n_weights_and_biases(n)
    assert W.shape == (2 ** (n - 1), n)
    assert B.shape == (2 ** (n - 1),)
    for bits in product((0, 1), repeat=n):
        x = np.array(bits, dtype=float)
        out = np.maximum(W @ x + B, 0.0).sum()
        assert out == (sum(bits) % 2)


def test_xor2_xor4_shortcuts_match_general_builder():
    for shortcut, n in ((build_xor_weights_and_biases, 2), (build_xor4_weights_and_biases, 4)):
        W1, B1 = shortcut(1.0)
        W2, B2 = build_xor_n_weights_and_biases(n, 1.0)
        assert np.array_equal(W1, W2) and np.array_equal(B1, B2)


@pytest.mark.parametrize("c_parameter", [1.0, 0.5])
def test_256_corners_plus_linear_mapping_evaluate_sbox_exactly(c_parameter):
    W, B = build_256_corners(c_parameter)
    SumW = get_linear_mapping(SBOX)
    for byte in range(256):
        bits = np.unpackbits(np.uint8(byte)).astype(float)
        one_hot = np.maximum(W @ bits + B, 0.0)
        assert one_hot.sum() == 1.0 and one_hot[byte] == 1.0  # exact one-hot
        out_bits = SumW @ one_hot
        assert np.packbits(out_bits.astype(np.uint8))[0] == SBOX[byte]


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_clipping_layer_is_identity_on_binary_inputs(dtype):
    x = torch.randint(0, 2, (64, 128), dtype=dtype)
    assert torch.equal(ClippingLayer(1 / 4, dtype=dtype)(x), x)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_sum_bumps_layer_is_zero_on_binary_inputs(dtype):
    x = torch.randint(0, 2, (64, 128), dtype=dtype)
    assert torch.equal(SumBumpsLayer(1 / 4, dtype=dtype)(x), torch.zeros(64, dtype=dtype))


def test_epsilon_constraint_is_enforced():
    with pytest.raises(AssertionError):
        ClippingLayer(1 / 3)
    with pytest.raises(AssertionError):
        SumBumpsLayer(1 / 3)
