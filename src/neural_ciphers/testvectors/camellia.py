# SPDX-License-Identifier: GPL-3.0-or-later
"""Official Camellia-128 known-answer tests + correctness gate.

KAT sources:
  * RFC 3713 Appendix A: the 128-bit example vector.
  * NTT/CRYPTREC official test data (t_camellia.txt, "Camellia with 128-bit
    key"): the first two plaintext vectors for each of the 10 official keys.

All vectors are ECB single-block, hex strings, exercised in BOTH directions
(encrypt: pt -> ct, decrypt: ct -> pt) by the gate below. The gate mirrors the
frozen AES gate protocol (testvectors/run.py): official KAT at c in {1.0, 0.5}
+ random equivalence vs golden (N >= 10^4, seed 42, re-keying via `set_key`),
strictly bit-exact at the configured precision.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from neural_ciphers.core.config import NeuralConfig
from neural_ciphers.core.encoding import blocks_to_bits, hex_to_block, tensor_to_blocks
from neural_ciphers.golden.camellia import (
    camellia128_decrypt_blocks,
    camellia128_encrypt_blocks,
)

VECTORS_ID = "RFC-3713+NTT-CRYPTREC"

DEFAULT_EQUIV_SAMPLES = 10_000  # gate minimum
DEFAULT_SEED = 42
_EQUIV_KEY = hex_to_block("0123456789abcdeffedcba9876543210")

# (key, plaintext, ciphertext, source)
KAT_VECTORS = [
    (
        "0123456789abcdeffedcba9876543210",
        "0123456789abcdeffedcba9876543210",
        "67673138549669730857065648eabe43",
        "RFC 3713 Appendix A (128-bit)",
    ),
    # NTT/CRYPTREC official 128-bit test data, first 2 vectors per key.
    ("00000000000000000000000000000000",
     "80000000000000000000000000000000",
     "07923a39eb0a817d1c4d87bdb82d1f1c",
     "NTT/CRYPTREC 128-bit K#001 P#001"),
    ("00000000000000000000000000000000",
     "40000000000000000000000000000000",
     "48cd6419809672d2349260d89a08d3d3",
     "NTT/CRYPTREC 128-bit K#001 P#002"),
    ("ffffffffffffffffffffffffffffffff",
     "80000000000000000000000000000000",
     "06c8bfad83aa9afd3a9ad4119bab7a5b",
     "NTT/CRYPTREC 128-bit K#002 P#001"),
    ("ffffffffffffffffffffffffffffffff",
     "40000000000000000000000000000000",
     "1e21b2a57ba81a2d08a6968b4c76701c",
     "NTT/CRYPTREC 128-bit K#002 P#002"),
    ("0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f",
     "80000000000000000000000000000000",
     "fba47572bce606e42e4cc2def9c8f724",
     "NTT/CRYPTREC 128-bit K#003 P#001"),
    ("0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f",
     "40000000000000000000000000000000",
     "38c716db171cfcb72f11c514aa70f618",
     "NTT/CRYPTREC 128-bit K#003 P#002"),
    ("f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0",
     "80000000000000000000000000000000",
     "b4fe7bcccdc91c2742afc654654d5c55",
     "NTT/CRYPTREC 128-bit K#004 P#001"),
    ("f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0",
     "40000000000000000000000000000000",
     "e9f5cd89056b7e0498958269826bbad1",
     "NTT/CRYPTREC 128-bit K#004 P#002"),
    ("00112233445566778899aabbccddeeff",
     "80000000000000000000000000000000",
     "7ca3e2c371e56a1b0ed76bab4a099992",
     "NTT/CRYPTREC 128-bit K#005 P#001"),
    ("00112233445566778899aabbccddeeff",
     "40000000000000000000000000000000",
     "774f7f1f0ed847b6e23c761e4e700d8f",
     "NTT/CRYPTREC 128-bit K#005 P#002"),
    ("ffeeddccbbaa99887766554433221100",
     "80000000000000000000000000000000",
     "e56569e065f2ee26ee7a7b9f81df2d1a",
     "NTT/CRYPTREC 128-bit K#006 P#001"),
    ("ffeeddccbbaa99887766554433221100",
     "40000000000000000000000000000000",
     "d257f745044e0557ab89edf36bcd3186",
     "NTT/CRYPTREC 128-bit K#006 P#002"),
    ("0123456789abcdeffedcba9876543210",
     "80000000000000000000000000000000",
     "44b9ce77671ea269900767f6dd5a7845",
     "NTT/CRYPTREC 128-bit K#007 P#001"),
    ("0123456789abcdeffedcba9876543210",
     "40000000000000000000000000000000",
     "a50106522c01e1dfe687cb9eabc55894",
     "NTT/CRYPTREC 128-bit K#007 P#002"),
    ("fedcba98765432100123456789abcdef",
     "80000000000000000000000000000000",
     "7a8924ff8e5c6724a353cd8c0852ba09",
     "NTT/CRYPTREC 128-bit K#008 P#001"),
    ("fedcba98765432100123456789abcdef",
     "40000000000000000000000000000000",
     "f76e4c725dbe6994f078066a25957c8a",
     "NTT/CRYPTREC 128-bit K#008 P#002"),
    ("1032547698badcfeefcdab8967452301",
     "80000000000000000000000000000000",
     "09f79a7349a335c76478c4bebc7a8474",
     "NTT/CRYPTREC 128-bit K#009 P#001"),
    ("1032547698badcfeefcdab8967452301",
     "40000000000000000000000000000000",
     "91b4f6c3d6ad4df3c06ee5166e934f8c",
     "NTT/CRYPTREC 128-bit K#009 P#002"),
    ("efcdab89674523011032547698badcfe",
     "80000000000000000000000000000000",
     "03f92e647b50c5f2b5fa558e41eeb1ea",
     "NTT/CRYPTREC 128-bit K#010 P#001"),
    ("efcdab89674523011032547698badcfe",
     "40000000000000000000000000000000",
     "b05dc698a53b0bfed38aaa53e84ed7a3",
     "NTT/CRYPTREC 128-bit K#010 P#002"),
]


def _forward_blocks(model, blocks: np.ndarray, config: NeuralConfig, batch_size: int = 2048) -> np.ndarray:
    """Run (n, 16) uint8 blocks through a neural model, strictly bit-exact."""
    out = []
    bits = blocks_to_bits(blocks)
    with torch.inference_mode():
        for i in range(0, len(bits), batch_size):
            x = torch.tensor(bits[i : i + batch_size], dtype=config.dtype, device=config.device)
            out.append(tensor_to_blocks(model(x), strict=True))
    return np.concatenate(out)


def check_golden_kat_camellia() -> bool:
    """Sanity: the golden oracle itself must reproduce every official vector."""
    for key_h, pt_h, ct_h, _src in KAT_VECTORS:
        key, pt, ct = (hex_to_block(h) for h in (key_h, pt_h, ct_h))
        if not np.array_equal(camellia128_encrypt_blocks(pt[None], bytes(key))[0], ct):
            return False
        if not np.array_equal(camellia128_decrypt_blocks(ct[None], bytes(key))[0], pt):
            return False
    return True


def run_kat_camellia(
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


def run_random_equivalence_camellia(
    impl_cls,
    direction: str,
    protected: bool,
    config: NeuralConfig,
    n_samples: int = DEFAULT_EQUIV_SAMPLES,
    seed: int = DEFAULT_SEED,
    batch_size: int = 2048,
) -> bool:
    """golden(numpy, exact) vs neural implementation on N random blocks, bit-exact.

    Half the samples use the fixed RFC 3713 key, half a seeded random key
    (exercising `set_key` re-keying on the way).
    """
    rng = np.random.default_rng(seed)
    golden = camellia128_encrypt_blocks if direction == "Encryption" else camellia128_decrypt_blocks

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
    """Full correctness gate for one Camellia-128 configuration.

    Returns the `correctness` block of the result schema:
    {"kat_passed", "equiv_passed", "vectors", "equiv_samples"}.
    """
    from neural_ciphers.ciphers import get_implementations  # local: avoids import cycle

    if not allow_small_samples and samples < DEFAULT_EQUIV_SAMPLES:
        raise ValueError(f"equivalence gate requires N >= {DEFAULT_EQUIV_SAMPLES} (got {samples})")
    config = config if config is not None else NeuralConfig()
    impl_cls = get_implementations("camellia")[implementation]

    assert check_golden_kat_camellia(), "golden Camellia oracle fails official KAT — fix golden first"
    kat_passed, n_vec = run_kat_camellia(impl_cls, direction, protected, config)
    equiv_passed = kat_passed and run_random_equivalence_camellia(
        impl_cls, direction, protected, config, n_samples=samples, seed=seed
    )
    if verbose:
        tag = (
            f"Camellia-128 {implementation:8s} {direction:10s} "
            f"{'protected' if protected else 'plain':9s} {config.precision_tag}"
        )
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
