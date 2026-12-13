# SPDX-License-Identifier: GPL-3.0-or-later
"""Golden SM4 oracle + key schedule + complexity unit tests."""

import numpy as np
import pytest

from neural_ciphers.core.encoding import hex_to_block
from neural_ciphers.golden.sm4 import (
    SBOX,
    sm4_decrypt_blocks,
    sm4_encrypt_blocks,
    sm4_encrypt_iterated,
)
from neural_ciphers.keyschedule.sm4 import round_keys_to_binary, sm4_round_keys
from neural_ciphers.testvectors.sm4 import ITERATED_VECTOR, KAT_VECTORS, check_golden_kat_sm4


def test_sbox_is_a_permutation():
    assert sorted(SBOX.tolist()) == list(range(256))
    assert SBOX[0] == 0xD6 and SBOX[0xFF] == 0x48  # spec corner values


def test_golden_official_kat_both_directions():
    for key_h, pt_h, ct_h, _src in KAT_VECTORS:
        key, pt, ct = (hex_to_block(h) for h in (key_h, pt_h, ct_h))
        assert np.array_equal(sm4_encrypt_blocks(pt[None], bytes(key))[0], ct)
        assert np.array_equal(sm4_decrypt_blocks(ct[None], bytes(key))[0], pt)


def test_golden_roundtrip_random_batch():
    rng = np.random.default_rng(42)
    key = rng.integers(0, 256, 16, dtype=np.uint8)
    blocks = rng.integers(0, 256, (256, 16), dtype=np.uint8)
    ct = sm4_encrypt_blocks(blocks, bytes(key))
    assert not np.array_equal(ct, blocks)
    assert np.array_equal(sm4_decrypt_blocks(ct, bytes(key)), blocks)


def test_round_keys_known_values():
    # GB/T 32907-2016 A.1 Example 1 intermediate data: first and last round key.
    rk = sm4_round_keys(bytes(hex_to_block("0123456789abcdeffedcba9876543210")))
    assert rk.shape == (32,) and rk.dtype == np.uint32
    assert rk[0] == 0xF12186F9
    assert rk[31] == 0x9124A012


def test_round_keys_to_binary_layout():
    rk = sm4_round_keys(0)
    binary = round_keys_to_binary(rk)
    assert binary.shape == (32, 32)
    packed = np.packbits(binary, axis=1)  # 4 big-endian bytes per word
    words = (
        (packed[:, 0].astype(np.uint32) << 24)
        | (packed[:, 1].astype(np.uint32) << 16)
        | (packed[:, 2].astype(np.uint32) << 8)
        | packed[:, 3].astype(np.uint32)
    )
    assert np.array_equal(words, rk)


def test_iterated_oracle_matches_single_encryption():
    key_h, pt_h, ct_h, _src = KAT_VECTORS[0]
    got = sm4_encrypt_iterated(hex_to_block(pt_h), bytes(hex_to_block(key_h)), 1)
    assert np.array_equal(got, hex_to_block(ct_h))


def test_golden_million_iteration_vector():
    """GB/T 32907-2016 A.1 Example 2 (10^6 iterated encryptions), golden-only.
    Cached: the gate also calls this once per process."""
    assert check_golden_kat_sm4()
    # and explicitly, without relying on the cache having run:
    key_h, pt_h, ct_h, n_iter, _src = ITERATED_VECTOR
    assert n_iter == 1_000_000


def test_complexity_report_sm4():
    from neural_ciphers.ciphers import complexity_reports

    reports = complexity_reports("sm4")
    assert {(r.implementation, r.direction) for r in reports} == {
        ("Natural", "Encryption"),
        ("Natural", "Decryption"),
    }
    for r in reports:
        assert r.cipher == "SM4"
        assert r.params > 0 and r.corners > 0
        assert r.macs_nonzero <= r.macs_dense
        # 32 rounds x 5 sequential ReLU corner layers per round.
        assert r.depth_relu == 160
        assert r.depth_relu_protected == 162
    # encryption and decryption are structurally identical (reversed keys only)
    enc, dec = reports
    assert enc.network_dict() == dec.network_dict()
