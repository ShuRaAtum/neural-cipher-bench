# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for the ChaCha20 ref: golden primitives vs RFC 8439 vectors,
key-schedule state packing, round-reduced neural/golden equivalence (localises
any ARX carry-depth failure), registry, and complexity accounting."""

import numpy as np
import pytest
import torch

from neural_ciphers.ciphers import complexity_reports, get_implementations
from neural_ciphers.ciphers.chacha import NeuralChaCha20, _input_bit_permutation
from neural_ciphers.core.config import NeuralConfig
from neural_ciphers.core.encoding import blocks_to_bits, hex_to_block, tensor_to_blocks
from neural_ciphers.golden.chacha import (
    bytes_to_words,
    chacha20_block_bytes,
    chacha20_encrypt,
    chacha_rounds,
    quarter_round,
    words_to_bytes,
)
from neural_ciphers.keyschedule.chacha import (
    chacha20_state_words,
    initial_state_binary,
    state_words_to_bytes,
)
from neural_ciphers.testvectors.chacha import (
    BLOCK_VECTORS,
    CIPHER_VECTORS,
    check_golden_kat_chacha,
)

CPU_FP32 = NeuralConfig(dtype=torch.float32, device=torch.device("cpu"))


# ---------------------------------------------------------------- golden
def test_quarter_round_rfc_2_1_1():
    a, b, c, d = (np.array([x], dtype=np.uint32)
                  for x in (0x11111111, 0x01020304, 0x9B8D6F43, 0x01234567))
    a, b, c, d = quarter_round(a, b, c, d)
    assert (a[0], b[0], c[0], d[0]) == (0xEA2A92F4, 0xCB1CF8CE, 0x4581472E, 0x5881C4BB)


def test_state_setup_rfc_2_3_2():
    st = chacha20_state_words(bytes(range(32)), 1, bytes.fromhex("000000090000004a00000000"))
    assert st.tolist() == [
        0x61707865, 0x3320646E, 0x79622D32, 0x6B206574,
        0x03020100, 0x07060504, 0x0B0A0908, 0x0F0E0D0C,
        0x13121110, 0x17161514, 0x1B1A1918, 0x1F1E1D1C,
        0x00000001, 0x09000000, 0x4A000000, 0x00000000,
    ]


def test_golden_passes_official_kat():
    assert check_golden_kat_chacha()
    assert len(BLOCK_VECTORS) == 6 and len(CIPHER_VECTORS) == 1


def test_golden_encrypt_decrypt_roundtrip():
    rng = np.random.default_rng(42)
    key, nonce = bytes(rng.integers(0, 256, 32, dtype=np.uint8)), bytes(12)
    msg = rng.integers(0, 256, 200, dtype=np.uint8)
    assert np.array_equal(chacha20_encrypt(chacha20_encrypt(msg, key, 7, nonce), key, 7, nonce), msg)


def test_words_bytes_roundtrip():
    rng = np.random.default_rng(42)
    w = rng.integers(0, 2**32, (5, 16), dtype=np.uint32)
    assert np.array_equal(bytes_to_words(words_to_bytes(w)), w)


def test_golden_rejects_odd_rounds():
    with pytest.raises(ValueError):
        chacha_rounds(np.zeros((1, 16), dtype=np.uint32), rounds=3)


# ---------------------------------------------------------------- keyschedule
def test_initial_state_binary_layout():
    state = initial_state_binary(bytes(range(32)), 1, bytes.fromhex("000000090000004a00000000"))
    assert state.shape == (1, 512) and set(np.unique(state)) <= {0, 1}
    expect_bytes = state_words_to_bytes(
        chacha20_state_words(bytes(range(32)), 1, bytes.fromhex("000000090000004a00000000"))
    )
    assert np.array_equal(state, blocks_to_bits(expect_bytes[None]))


def test_djb_128bit_key_variant():
    # 16-byte keys use the tau constant with the key halves repeated (DJB
    # variant) — keeps the shared 16-byte harness key usable.
    st = chacha20_state_words(bytes(16), 0, None)
    assert bytes(state_words_to_bytes(st[:4])) == b"expand 16-byte k"
    assert st[4:12].tolist() == [0] * 8


def test_key_and_nonce_validation():
    with pytest.raises(ValueError):
        chacha20_state_words(bytes(15))
    with pytest.raises(ValueError):
        chacha20_state_words(bytes(32), 0, bytes(11))


# ---------------------------------------------------------------- neural model
def _forward(model, states, cfg):
    x = torch.tensor(blocks_to_bits(states), dtype=cfg.dtype, device=cfg.device)
    with torch.inference_mode():
        return tensor_to_blocks(model(x), strict=True)


def test_bit_permutation_is_a_permutation():
    perm = _input_bit_permutation()
    assert sorted(perm.tolist()) == list(range(512))


@pytest.mark.parametrize("rounds", [2, 8, 12])
def test_neural_matches_golden_round_reduced(rounds):
    """Round-reduced equivalence — localises where the ARX carry depth would
    break bit-exactness if numerical precision were insufficient."""
    rng = np.random.default_rng(42)
    model = NeuralChaCha20(bytes(32), config=CPU_FP32, number_of_rounds=rounds).eval()
    states = rng.integers(0, 256, (8, 64), dtype=np.uint8)
    w = bytes_to_words(states)
    expect = words_to_bytes((chacha_rounds(w, rounds) + w).astype(np.uint32))
    assert np.array_equal(_forward(model, states, CPU_FP32), expect)


def test_neural_rejects_odd_rounds():
    with pytest.raises(ValueError):
        NeuralChaCha20(bytes(32), config=CPU_FP32, number_of_rounds=13)


def test_directions_generate_identical_keystream():
    rng = np.random.default_rng(42)
    states = rng.integers(0, 256, (4, 64), dtype=np.uint8)
    enc = NeuralChaCha20(bytes(32), direction="Encryption", config=CPU_FP32).eval()
    dec = NeuralChaCha20(bytes(32), direction="Decryption", config=CPU_FP32).eval()
    ks_e, ks_d = _forward(enc, states, CPU_FP32), _forward(dec, states, CPU_FP32)
    assert np.array_equal(ks_e, ks_d)
    assert np.array_equal(ks_e, chacha20_block_bytes(states))


def test_set_key_updates_round_key_buffer():
    model = NeuralChaCha20(bytes(32), config=CPU_FP32).eval()
    before = model.buff_round_keys.clone()
    model.set_key(bytes(range(32)))
    after = model.buff_round_keys
    assert not torch.equal(before, after)
    expect = initial_state_binary(bytes(range(32)), 0, None)
    assert np.array_equal(after.squeeze(1).numpy().astype(np.uint8), expect)


def test_registry_and_aliases():
    impls = get_implementations("chacha")
    assert impls == {"Natural": NeuralChaCha20}
    assert get_implementations("chacha20") == impls
    assert get_implementations("ChaCha20") == impls


# ---------------------------------------------------------------- complexity
def test_complexity_report_values():
    reports = complexity_reports("chacha")
    assert len(reports) == 2  # Natural x {Encryption, Decryption}
    for r in reports:
        assert r.cipher == "ChaCha20" and r.implementation == "Natural"
        # R = 20: word_adds = 16*20 + 16 = 336, word_xors = 320 (see
        # ciphers/chacha.py complexity_report derivation).
        assert r.depth_relu == 20 * (4 * 32 + 4) + 32 == 2672
        assert r.depth_relu_protected == 2674
        # Gate weights/biases only: the 512-bit state buffer is a host-side
        # params = weights + biases; the state enters through bits_in).
        assert r.params == 6 + 16 + 16 + 3 == 41
        assert r.corners == 2 * (320 * 32 + 336) + 1 * 336 + 4 * (31 * 336) + 4 * (30 * 336)
        assert r.macs_dense == 4 * (320 * 32 + 336) + 2 * 336 + 12 * (31 * 336) + 12 * (30 * 336)
        assert r.macs_nonzero == r.macs_dense  # all corner weights are ±1
