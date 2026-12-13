# SPDX-License-Identifier: GPL-3.0-or-later
"""Correctness gate tests for AES-128: official KATs and random equivalence
against the golden oracle (N >= 10^4) bit-exactly in fp16 across both directions,
both implementations, plain and protected."""

import pytest
import torch

from neural_ciphers.core.config import NeuralConfig, default_device
from neural_ciphers.testvectors.run import DEFAULT_EQUIV_SAMPLES, gate

CONFIG = NeuralConfig(dtype=torch.float16, device=default_device())


@pytest.mark.parametrize("protected", [False, True], ids=["plain", "protected"])
@pytest.mark.parametrize("direction", ["Encryption", "Decryption"])
@pytest.mark.parametrize("implementation", ["Natural", "TTables"])
def test_aes_fp16_gate(implementation, direction, protected):
    result = gate(
        "aes",
        implementation,
        direction,
        protected,
        CONFIG,
        samples=DEFAULT_EQUIV_SAMPLES,
    )
    assert result["kat_passed"], f"official KAT failed: {implementation}/{direction}/{protected}"
    assert result["equiv_passed"], (
        f"random equivalence (N={DEFAULT_EQUIV_SAMPLES}) failed: "
        f"{implementation}/{direction}/{protected}"
    )
    assert result["equiv_samples"] >= 10_000


def test_gate_rejects_insufficient_samples():
    with pytest.raises(ValueError):
        gate("aes", "TTables", "Encryption", False, CONFIG, samples=100)
