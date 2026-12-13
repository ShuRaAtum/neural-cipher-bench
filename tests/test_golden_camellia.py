# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for the golden Camellia-128 oracle and its key schedule."""

import numpy as np

from neural_ciphers.core.encoding import hex_to_block
from neural_ciphers.golden.camellia import (
    DECRYPT_SUBKEY_ORDER,
    SBOX1,
    SBOX2,
    SBOX3,
    SBOX4,
    camellia128_decrypt_blocks,
    camellia128_encrypt_blocks,
    camellia_fl,
    camellia_flinv,
)
from neural_ciphers.keyschedule.camellia import (
    camellia128_round_keys,
    subkeys_to_binary,
)
from neural_ciphers.testvectors.camellia import KAT_VECTORS


def test_official_kat_both_directions():
    for key_h, pt_h, ct_h, src in KAT_VECTORS:
        key, pt, ct = (hex_to_block(h) for h in (key_h, pt_h, ct_h))
        assert np.array_equal(
            camellia128_encrypt_blocks(pt[None], bytes(key))[0], ct
        ), f"encrypt KAT failed: {src}"
        assert np.array_equal(
            camellia128_decrypt_blocks(ct[None], bytes(key))[0], pt
        ), f"decrypt KAT failed: {src}"


def test_random_roundtrip():
    rng = np.random.default_rng(42)
    key = bytes(rng.integers(0, 256, 16, dtype=np.uint8))
    blocks = rng.integers(0, 256, (256, 16), dtype=np.uint8)
    ct = camellia128_encrypt_blocks(blocks, key)
    assert np.array_equal(camellia128_decrypt_blocks(ct, key), blocks)


def test_derived_sboxes_are_rfc3713_rotations():
    # RFC 3713 §2.4.1: SBOX2/3 rotate SBOX1's output, SBOX4 rotates its input.
    for x in range(256):
        s = int(SBOX1[x])
        assert SBOX2[x] == ((s << 1) | (s >> 7)) & 0xFF
        assert SBOX3[x] == ((s << 7) | (s >> 1)) & 0xFF
        assert SBOX4[x] == SBOX1[((x << 1) | (x >> 7)) & 0xFF]
    assert SBOX1[0x3D] == 86  # RFC 3713 example


def test_fl_flinv_are_inverses():
    rng = np.random.default_rng(42)
    x = rng.integers(0, 256, (128, 8), dtype=np.uint8)
    ke = rng.integers(0, 256, 8, dtype=np.uint8)
    assert np.array_equal(camellia_flinv(camellia_fl(x, ke), ke), x)
    assert np.array_equal(camellia_fl(camellia_flinv(x, ke), ke), x)


def test_keyschedule_shapes_and_layout():
    rk = camellia128_round_keys(bytes(range(16)))
    assert rk.shape == (26, 8) and rk.dtype == np.uint8
    # kw1 || kw2 is KL itself (rotation by 0).
    assert bytes(rk[0]) + bytes(rk[1]) == bytes(range(16))
    binary = subkeys_to_binary(rk)
    assert binary.shape == (26, 64)
    assert np.array_equal(np.packbits(binary, axis=-1), rk)
    # decryption order is a permutation of all 26 subkey slots
    assert sorted(DECRYPT_SUBKEY_ORDER.tolist()) == list(range(26))


def test_key_types_are_equivalent():
    key_bytes = bytes(hex_to_block("0123456789abcdeffedcba9876543210"))
    key_int = int.from_bytes(key_bytes, "big")
    key_arr = np.frombuffer(key_bytes, dtype=np.uint8)
    ref = camellia128_round_keys(key_bytes)
    assert np.array_equal(camellia128_round_keys(key_int), ref)
    assert np.array_equal(camellia128_round_keys(key_arr), ref)
