# SPDX-License-Identifier: GPL-3.0-or-later
"""Official SM4 known-answer tests + gate runner.

Sources:
  * GB/T 32907-2016 Appendix A, Example 1 — single-block ECB vector. The same
    vector appears in the IETF SM4 description referenced by RFC 8998.
  * GB/T 32907-2016 Appendix A, Example 2 — 1,000,000-fold iterated encryption
    of the same plaintext/key. Checked against the golden oracle only (a
    sequential chain of 10^6 neural forwards is not a meaningful KAT of the
    network and would take hours; the network is gated by Example 1 + random
    equivalence instead).

The gate mirrors the AES gate in `testvectors/run.py`: official KAT in both
directions AND random equivalence vs the golden numpy oracle (N >= 10^4),
bit-exact in the target encoding (fp16 default), plain and protected.
"""

from __future__ import annotations

import functools
from typing import Optional

import numpy as np

from neural_ciphers.core.config import NeuralConfig
from neural_ciphers.core.encoding import hex_to_block
from neural_ciphers.golden.sm4 import (
    sm4_decrypt_blocks,
    sm4_encrypt_blocks,
    sm4_encrypt_iterated,
)

VECTORS_ID = "GB/T 32907-2016 (RFC 8998 cipher)"

# (key, plaintext, ciphertext, source)
KAT_VECTORS = [
    (
        "0123456789abcdeffedcba9876543210",
        "0123456789abcdeffedcba9876543210",
        "681edf34d206965e86b3e94f536e4246",
        "GB/T 32907-2016 A.1 Example 1",
    ),
]

# (key, plaintext, ciphertext, iterations, source)
ITERATED_VECTOR = (
    "0123456789abcdeffedcba9876543210",
    "0123456789abcdeffedcba9876543210",
    "595298c7c6fd271f0402f804c33d3f66",
    1_000_000,
    "GB/T 32907-2016 A.1 Example 2",
)

DEFAULT_EQUIV_SAMPLES = 10_000  # gate minimum
DEFAULT_SEED = 42
_EQUIV_KEY = hex_to_block("0123456789abcdeffedcba9876543210")


@functools.lru_cache(maxsize=1)
def check_golden_kat_sm4(iterated: bool = True) -> bool:
    """Sanity: the golden oracle itself must reproduce every official vector.

    Includes the 10^6-iteration Example 2 (pure-Python T-table path); cached —
    it is deterministic and takes O(10 s) once per process.
    """
    for key_h, pt_h, ct_h, _src in KAT_VECTORS:
        key, pt, ct = (hex_to_block(h) for h in (key_h, pt_h, ct_h))
        if not np.array_equal(sm4_encrypt_blocks(pt[None], bytes(key))[0], ct):
            return False
        if not np.array_equal(sm4_decrypt_blocks(ct[None], bytes(key))[0], pt):
            return False
    if iterated:
        key_h, pt_h, ct_h, n_iter, _src = ITERATED_VECTOR
        got = sm4_encrypt_iterated(hex_to_block(pt_h), bytes(hex_to_block(key_h)), n_iter)
        if not np.array_equal(got, hex_to_block(ct_h)):
            return False
    return True


def run_kat_sm4(
    impl_cls,
    direction: str,
    protected: bool,
    config: NeuralConfig,
    c_parameters=(1.0, 0.5),
) -> tuple[bool, int]:
    """Official KAT in one direction. Returns (passed, n_vectors_checked)."""
    from neural_ciphers.testvectors.run import _forward_blocks  # shared, frozen helper

    checked = 0
    for c_parameter in c_parameters:
        cfg = NeuralConfig(
            dtype=config.dtype, device=config.device, c_parameter=c_parameter, epsilon=config.epsilon
        )
        for key_h, pt_h, ct_h, _src in KAT_VECTORS:
            model = impl_cls(
                bytes(hex_to_block(key_h)), direction=direction, config=cfg, protected=protected
            ).eval()
            src_h, expect_h = (pt_h, ct_h) if direction == "Encryption" else (ct_h, pt_h)
            try:
                got = _forward_blocks(model, hex_to_block(src_h)[None], cfg)
            except ValueError:  # non-boolean output == bit-exactness violated
                return False, checked
            if not np.array_equal(got[0], hex_to_block(expect_h)):
                return False, checked
            checked += 1
    return True, checked


def run_random_equivalence_sm4(
    impl_cls,
    direction: str,
    protected: bool,
    config: NeuralConfig,
    n_samples: int = DEFAULT_EQUIV_SAMPLES,
    seed: int = DEFAULT_SEED,
    batch_size: int = 2048,
) -> bool:
    """golden(numpy, exact) vs neural implementation on N random blocks, bit-exact.

    Half the samples use the fixed GB/T example key, half a seeded random key
    (exercising `set_key` re-keying on the way).
    """
    from neural_ciphers.testvectors.run import _forward_blocks  # shared, frozen helper

    rng = np.random.default_rng(seed)
    golden = sm4_encrypt_blocks if direction == "Encryption" else sm4_decrypt_blocks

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


def gate_sm4(
    implementation: str,
    direction: str,
    protected: bool,
    config: Optional[NeuralConfig] = None,
    samples: int = DEFAULT_EQUIV_SAMPLES,
    seed: int = DEFAULT_SEED,
    verbose: bool = False,
    allow_small_samples: bool = False,
) -> dict:
    """Full correctness gate for one SM4 configuration; returns the schema
    `correctness` block (same contract as `testvectors.run.gate`)."""
    from neural_ciphers.ciphers import get_implementations

    if not allow_small_samples and samples < DEFAULT_EQUIV_SAMPLES:
        raise ValueError(f"equivalence gate requires N >= {DEFAULT_EQUIV_SAMPLES} (got {samples})")
    config = config if config is not None else NeuralConfig()
    impl_cls = get_implementations("sm4")[implementation]

    assert check_golden_kat_sm4(), "golden SM4 oracle fails official KAT — fix golden first"
    kat_passed, n_vec = run_kat_sm4(impl_cls, direction, protected, config)
    equiv_passed = kat_passed and run_random_equivalence_sm4(
        impl_cls, direction, protected, config, n_samples=samples, seed=seed
    )
    if verbose:
        tag = f"SM4     {implementation:8s} {direction:10s} {'protected' if protected else 'plain':9s} {config.precision_tag}"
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
