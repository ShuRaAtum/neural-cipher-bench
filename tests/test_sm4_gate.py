# SPDX-License-Identifier: GPL-3.0-or-later
"""Correctness gate tests for SM4: official KATs and random equivalence against
the golden oracle (N >= 10^4) bit-exactly in fp16 across both directions, plain
and protected."""

import pytest
import torch

from neural_ciphers.core.config import NeuralConfig, default_device
from neural_ciphers.testvectors.run import gate
from neural_ciphers.testvectors.sm4 import DEFAULT_EQUIV_SAMPLES

CONFIG = NeuralConfig(dtype=torch.float16, device=default_device())


@pytest.mark.parametrize("protected", [False, True], ids=["plain", "protected"])
@pytest.mark.parametrize("direction", ["Encryption", "Decryption"])
@pytest.mark.parametrize("implementation", ["Natural"])
def test_sm4_fp16_gate(implementation, direction, protected):
    result = gate(
        "sm4",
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
        gate("sm4", "Natural", "Encryption", False, CONFIG, samples=100)
