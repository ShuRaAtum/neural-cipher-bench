# SPDX-License-Identifier: GPL-3.0-or-later
"""Golden ARIA-128 + key schedule vs RFC 5794 Appendix A.1 — round-by-round."""

import numpy as np

from neural_ciphers.core.encoding import block_to_hex, hex_to_block
from neural_ciphers.golden.aria import (
    NUMBER_OF_ROUNDS,
    SB1,
    SB2,
    SB3,
    SB4,
    aria128_decrypt_blocks,
    aria128_encrypt_blocks,
    diffusion_a,
    substitution_layer,
)
from neural_ciphers.keyschedule.aria import (
    aria128_decryption_round_keys,
    aria128_key_material,
    aria128_round_keys,
    round_keys_to_binary,
)
from neural_ciphers.testvectors.aria import (
    KAT_ENCRYPTION_ROUND_KEYS,
    KAT_INTERMEDIATE_ROUNDS,
    KAT_KEY_MATERIAL_W,
    KAT_VECTORS,
    check_golden_kat_aria,
)

KEY = bytes(hex_to_block(KAT_VECTORS[0][0]))


def test_sbox_structure():
    ident = np.arange(256, dtype=np.uint8)
    assert np.array_equal(SB3[SB1], ident)  # SB3 == SB1^-1
    assert np.array_equal(SB4[SB2], ident)  # SB4 == SB2^-1
    assert SB1[0x23] == 0x26 and SB4[0xEF] == 0xD3  # RFC 5794 §2.4.2 examples


def test_sl2_is_inverse_of_sl1():
    rng = np.random.default_rng(42)
    x = rng.integers(0, 256, (256, 16), dtype=np.uint8)
    assert np.array_equal(substitution_layer(substitution_layer(x, 1), 2), x)


def test_diffusion_is_involution():
    rng = np.random.default_rng(42)
    x = rng.integers(0, 256, (256, 16), dtype=np.uint8)
    assert np.array_equal(diffusion_a(diffusion_a(x)), x)


def test_key_material_matches_rfc():
    w = aria128_key_material(KEY)
    assert [block_to_hex(wi) for wi in w] == KAT_KEY_MATERIAL_W


def test_encryption_round_keys_match_rfc():
    ek = aria128_round_keys(KEY)
    assert ek.shape == (NUMBER_OF_ROUNDS + 1, 16)
    assert [block_to_hex(k) for k in ek] == KAT_ENCRYPTION_ROUND_KEYS


def test_intermediate_round_values_match_rfc():
    ek = aria128_round_keys(KEY)
    state = hex_to_block(KAT_VECTORS[0][1])[None]
    for r in range(1, NUMBER_OF_ROUNDS):
        state = state ^ ek[r - 1]
        state = substitution_layer(state, 1 if r % 2 == 1 else 2)
        state = diffusion_a(state)
        assert block_to_hex(state[0]) == KAT_INTERMEDIATE_ROUNDS[r - 1], f"round {r}"


def test_golden_kat_both_directions():
    assert check_golden_kat_aria()


def test_golden_roundtrip_random():
    rng = np.random.default_rng(42)
    blocks = rng.integers(0, 256, (1000, 16), dtype=np.uint8)
    key = bytes(rng.integers(0, 256, 16, dtype=np.uint8))
    assert np.array_equal(
        aria128_decrypt_blocks(aria128_encrypt_blocks(blocks, key), key), blocks
    )


def test_decryption_round_keys_shape_and_endpoints():
    ek = aria128_round_keys(KEY)
    dk = aria128_decryption_round_keys(KEY)
    assert dk.shape == ek.shape
    assert np.array_equal(dk[0], ek[NUMBER_OF_ROUNDS])  # dk1 = ek13
    assert np.array_equal(dk[NUMBER_OF_ROUNDS], ek[0])  # dk13 = ek1
    for i in range(2, NUMBER_OF_ROUNDS + 1):  # dk_i = A(ek_{14-i})
        assert np.array_equal(dk[i - 1], diffusion_a(ek[NUMBER_OF_ROUNDS + 1 - i][None])[0])


def test_round_keys_to_binary_layout():
    ek = aria128_round_keys(KEY)
    binary = round_keys_to_binary(ek)
    assert binary.shape == (NUMBER_OF_ROUNDS + 1, 16, 8)
    assert np.array_equal(np.packbits(binary, axis=-1)[:, :, 0], ek)
