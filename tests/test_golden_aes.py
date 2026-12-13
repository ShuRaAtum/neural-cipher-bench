# SPDX-License-Identifier: GPL-3.0-or-later
"""Golden numpy AES oracle: official KAT + structural sanity."""

import numpy as np
import pytest

from neural_ciphers.core.encoding import hex_to_block
from neural_ciphers.golden.aes import aes128_decrypt_blocks, aes128_encrypt_blocks
from neural_ciphers.keyschedule.aes import aes128_round_keys, round_keys_to_binary
from neural_ciphers.testvectors.aes import KAT_VECTORS


@pytest.mark.parametrize("key_h,pt_h,ct_h,src", KAT_VECTORS, ids=[v[3] for v in KAT_VECTORS])
def test_golden_kat_both_directions(key_h, pt_h, ct_h, src):
    key, pt, ct = (hex_to_block(h) for h in (key_h, pt_h, ct_h))
    assert np.array_equal(aes128_encrypt_blocks(pt[None], bytes(key))[0], ct)
    assert np.array_equal(aes128_decrypt_blocks(ct[None], bytes(key))[0], pt)


def test_key_schedule_matches_fips197_expansion():
    rk = aes128_round_keys(0x2B7E151628AED2A6ABF7158809CF4F3C)
    assert rk.shape == (11, 16)
    assert bytes(rk[0]).hex() == "2b7e151628aed2a6abf7158809cf4f3c"
    assert bytes(rk[1]).hex() == "a0fafe1788542cb123a339392a6c7605"  # FIPS-197 A.1 w[4..7]
    assert bytes(rk[10]).hex() == "d014f9a8c9ee2589e13f0cc8b6630ca6"  # w[40..43]


def test_round_keys_binary_layout():
    rk = aes128_round_keys(0x2B7E151628AED2A6ABF7158809CF4F3C)
    binary = round_keys_to_binary(rk)
    assert binary.shape == (11, 4, 4, 8)
    # [r, i, j] = byte b_{i+4j}: state matrix row i, column j.
    assert np.packbits(binary[0, 0, 0])[0] == 0x2B  # b0
    assert np.packbits(binary[0, 1, 0])[0] == 0x7E  # b1
    assert np.packbits(binary[0, 0, 1])[0] == 0x28  # b4


def test_golden_encrypt_decrypt_roundtrip_random():
    rng = np.random.default_rng(42)
    key = bytes(rng.integers(0, 256, 16, dtype=np.uint8))
    blocks = rng.integers(0, 256, (256, 16), dtype=np.uint8)
    assert np.array_equal(aes128_decrypt_blocks(aes128_encrypt_blocks(blocks, key), key), blocks)
