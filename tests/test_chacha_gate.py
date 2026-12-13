# SPDX-License-Identifier: GPL-3.0-or-later
"""Correctness gate tests for ChaCha20: official RFC 8439 KATs and random
equivalence against the golden oracle (N >= 10^4) bit-exactly in fp16 across
both directions (keystream-generation identity; unprotected ARX contrast case)."""

import pytest
import torch

from neural_ciphers.core.config import NeuralConfig, default_device
from neural_ciphers.testvectors.run import DEFAULT_EQUIV_SAMPLES, gate

CONFIG = NeuralConfig(dtype=torch.float16, device=default_device())


@pytest.mark.parametrize("direction", ["Encryption", "Decryption"])
def test_chacha_fp16_gate(direction):
    result = gate(
        "chacha",
        "Natural",
        direction,
        False,  # unprotected control case
        CONFIG,
        samples=DEFAULT_EQUIV_SAMPLES,
    )
    assert result["kat_passed"], f"official RFC 8439 KAT failed: Natural/{direction}"
    assert result["equiv_passed"], (
        f"random equivalence (N={DEFAULT_EQUIV_SAMPLES}) failed: Natural/{direction}"
    )
    assert result["equiv_samples"] >= 10_000
    assert result["vectors"] == "RFC-8439-2.3.2+2.4.2+A.1"


def test_chacha_gate_rejects_insufficient_samples():
    with pytest.raises(ValueError):
        gate("chacha", "Natural", "Encryption", False, CONFIG, samples=100)
