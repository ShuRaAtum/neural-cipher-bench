# SPDX-License-Identifier: GPL-3.0-or-later
"""Official ARIA-128 known-answer tests + correctness gate.

Vector source: RFC 5794 Appendix A.1 (128-bit key) — the official KAT of the
cipher, including the round-key generators W0..W3, the encryption round keys
ek1..ek13 and the intermediate round values P1..P11, all of which are checked
by the unit tests (round-by-round golden verification, not just the endpoint).

`run.py` dispatches its frozen `gate()` contract here for cipher == "aria";
the AES path in run.py is untouched.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from neural_ciphers.core.config import NeuralConfig
from neural_ciphers.core.encoding import blocks_to_bits, hex_to_block, tensor_to_blocks
from neural_ciphers.golden.aria import aria128_decrypt_blocks, aria128_encrypt_blocks

VECTORS_ID = "RFC5794-A.1"

# (key, plaintext, ciphertext, source) — ECB single-block, both directions.
KAT_VECTORS = [
    (
        "000102030405060708090a0b0c0d0e0f",
        "00112233445566778899aabbccddeeff",
        "d718fbd6ab644c739da95f3be6451778",
        "RFC 5794 Appendix A.1",
    ),
]

# RFC 5794 Appendix A.1 key-schedule and per-round expected values for the
# KAT key/plaintext above (used by the golden/keyschedule unit tests).
KAT_KEY_MATERIAL_W = [
    "000102030405060708090a0b0c0d0e0f",
    "2afbea741e1746dd55c63ba1afcea0a5",
    "7c8578018bb127e02dfe4e78c288e33c",
    "6785b52b74da46bf181054082763ff6d",
]
KAT_ENCRYPTION_ROUND_KEYS = [
    "d415a75c794b85c5e0d2a0b3cb793bf6",
    "369c65e4b11777ab713a3e1e6601b8f4",
    "0368d4f13d14497b6529ad7ac809e7d0",
    "c644552b549a263fb8d0b50906229eec",
    "5f9c434951f2d2ef342787b1a781794c",
    "afea2c0ce71db6de42a47461f4323c54",
    "324286db44ba4db6c44ac306f2a84b2c",
    "7f9fa93574d842b9101a58063771eb7b",
    "aab9c57731fcd213ad5677458fcfe6d4",
    "2f4423bb06465abada5694a19eb88459",
    "9f8772808f5d580d810ef8ddac13abeb",
    "8684946a155be77ef810744847e35fad",
    "0f0aa16daee61bd7dfee5a599970fb35",
]
KAT_INTERMEDIATE_ROUNDS = [
    "7fc7f12befd0a0791de87fa96b469f52",
    "ac8de17e49f7c5117618993162b189e9",
    "c3e8d59ec2e62d5249ca2741653cb7dd",
    "5d4aebb165e141ff759f669e1e85cc45",
    "7806e469f68874c5004b5f4a046bbcfa",
    "110f93c9a630cdd51f97d2202413345a",
    "e054428ef088fef97928241cd3be499e",
    "5734f38ea1ca3ddd102e71f95e1d5f97",
    "4903325be3e500cccd52fba4354a39ae",
    "cb8c508e2c4f87880639dc896d25ec9d",
    "e7e0d2457ed73d23d481424095afdca0",
]

DEFAULT_EQUIV_SAMPLES = 10_000  # gate minimum
DEFAULT_SEED = 42
_EQUIV_KEY = hex_to_block("000102030405060708090a0b0c0d0e0f")


def _forward_blocks(model, blocks: np.ndarray, config: NeuralConfig, batch_size: int = 2048) -> np.ndarray:
    """Run (n, 16) uint8 blocks through a neural model, strictly bit-exact."""
    out = []
    bits = blocks_to_bits(blocks)
    with torch.inference_mode():
        for i in range(0, len(bits), batch_size):
            x = torch.tensor(bits[i : i + batch_size], dtype=config.dtype, device=config.device)
            out.append(tensor_to_blocks(model(x), strict=True))
    return np.concatenate(out)


def check_golden_kat_aria() -> bool:
    """Sanity: the golden oracle itself must reproduce every official vector."""
    for key_h, pt_h, ct_h, _src in KAT_VECTORS:
        key, pt, ct = (hex_to_block(h) for h in (key_h, pt_h, ct_h))
        if not np.array_equal(aria128_encrypt_blocks(pt[None], bytes(key))[0], ct):
            return False
        if not np.array_equal(aria128_decrypt_blocks(ct[None], bytes(key))[0], pt):
            return False
    return True


def run_kat_aria(
    impl_cls,
    direction: str,
    protected: bool,
    config: NeuralConfig,
    c_parameters=(1.0, 0.5),
) -> tuple[bool, int]:
    """Official KAT in one direction. Returns (passed, n_vectors_checked)."""
    checked = 0
    for c_parameter in c_parameters:
        cfg = NeuralConfig(
            dtype=config.dtype, device=config.device, c_parameter=c_parameter, epsilon=config.epsilon
        )
        by_key: dict[str, list] = {}
        for key_h, pt_h, ct_h, _src in KAT_VECTORS:
            by_key.setdefault(key_h, []).append((pt_h, ct_h))
        for key_h, pairs in by_key.items():
            model = impl_cls(
                bytes(hex_to_block(key_h)), direction=direction, config=cfg, protected=protected
            ).eval()
            src = np.stack([hex_to_block(p if direction == "Encryption" else c) for p, c in pairs])
            expect = np.stack([hex_to_block(c if direction == "Encryption" else p) for p, c in pairs])
            try:
                got = _forward_blocks(model, src, cfg)
            except ValueError:  # non-boolean output == bit-exactness violated
                return False, checked
            if not np.array_equal(got, expect):
                return False, checked
            checked += len(pairs)
    return True, checked


def run_random_equivalence_aria(
    impl_cls,
    direction: str,
    protected: bool,
    config: NeuralConfig,
    n_samples: int = DEFAULT_EQUIV_SAMPLES,
    seed: int = DEFAULT_SEED,
    batch_size: int = 2048,
) -> bool:
    """golden(numpy, exact) vs neural implementation on N random blocks, bit-exact.

    Half the samples use the fixed RFC 5794 key, half a seeded random key
    (exercising `set_key` re-keying on the way).
    """
    rng = np.random.default_rng(seed)
    golden = aria128_encrypt_blocks if direction == "Encryption" else aria128_decrypt_blocks

    model = impl_cls(bytes(_EQUIV_KEY), direction=direction, config=config, protected=protected).eval()
    random_key = rng.integers(0, 256, 16, dtype=np.uint8)
    n_half = n_samples // 2
    for key, n in ((_EQUIV_KEY, n_half), (random_key, n_samples - n_half)):
        model.set_key(bytes(key))
        blocks = rng.integers(0, 256, (n, 16), dtype=np.uint8)
        expect = golden(blocks, bytes(key))
        try:
            got = _forward_blocks(model, blocks, config, batch_size=batch_size)
        except ValueError:
            return False
        if not np.array_equal(got, expect):
            return False
    return True


def gate(
    implementation: str,
    direction: str,
    protected: bool,
    config: Optional[NeuralConfig] = None,
    samples: int = DEFAULT_EQUIV_SAMPLES,
    seed: int = DEFAULT_SEED,
    verbose: bool = False,
    allow_small_samples: bool = False,
) -> dict:
    """Full correctness gate for one ARIA configuration (run.py `gate` contract).

    Returns the `correctness` block of the result schema:
    {"kat_passed", "equiv_passed", "vectors", "equiv_samples"}.
    """
    from neural_ciphers.ciphers import get_implementations  # local: registry imports lazily

    if not allow_small_samples and samples < DEFAULT_EQUIV_SAMPLES:
        raise ValueError(f"equivalence gate requires N >= {DEFAULT_EQUIV_SAMPLES} (got {samples})")
    config = config if config is not None else NeuralConfig()
    impl_cls = get_implementations("aria")[implementation]

    assert check_golden_kat_aria(), "golden ARIA oracle fails official KAT — fix golden first"
    kat_passed, n_vec = run_kat_aria(impl_cls, direction, protected, config)
    equiv_passed = kat_passed and run_random_equivalence_aria(
        impl_cls, direction, protected, config, n_samples=samples, seed=seed
    )
    if verbose:
        tag = f"ARIA-128 {implementation:8s} {direction:10s} {'protected' if protected else 'plain':9s} {config.precision_tag}"
        print(
            f"  {tag}: KAT[{n_vec} checks] {'PASS' if kat_passed else 'FAIL'} | "
            f"equiv[N={samples}] {'PASS' if equiv_passed else 'FAIL'}"
        )
    return {
        "kat_passed": bool(kat_passed),
        "equiv_passed": bool(equiv_passed),
        "vectors": VECTORS_ID,
        "equiv_samples": samples,
    }
