# SPDX-License-Identifier: GPL-3.0-or-later
"""Correctness-gate runner: official KAT + random equivalence vs golden.

Usage:
    python -m neural_ciphers.testvectors.run --cipher aes --all
    python -m neural_ciphers.testvectors.run --cipher all --precision fp16

Exit code 0 iff every requested gate passes. The benchmark harness imports
:func:`gate` and refuses to measure any configuration whose gate fails.
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional

import numpy as np
import torch

from neural_ciphers.ciphers import get_implementations
from neural_ciphers.core.config import PRECISION_DTYPES, NeuralConfig, default_device
from neural_ciphers.core.encoding import blocks_to_bits, hex_to_block, tensor_to_blocks
from neural_ciphers.golden.aes import aes128_decrypt_blocks, aes128_encrypt_blocks
from neural_ciphers.testvectors.aes import KAT_VECTORS, VECTORS_ID

DEFAULT_EQUIV_SAMPLES = 10_000  # gate minimum (N >= 10^4)
DEFAULT_SEED = 42
_EQUIV_KEY = hex_to_block("2b7e151628aed2a6abf7158809cf4f3c")


def _forward_blocks(model, blocks: np.ndarray, config: NeuralConfig, batch_size: int = 2048) -> np.ndarray:
    """Run (n, 16) uint8 blocks through a neural model, strictly bit-exact."""
    out = []
    bits = blocks_to_bits(blocks)
    with torch.inference_mode():
        for i in range(0, len(bits), batch_size):
            x = torch.tensor(bits[i : i + batch_size], dtype=config.dtype, device=config.device)
            out.append(tensor_to_blocks(model(x), strict=True))
    return np.concatenate(out)


def check_golden_kat_aes() -> bool:
    """Sanity: the golden oracle itself must reproduce every official vector."""
    for key_h, pt_h, ct_h, _src in KAT_VECTORS:
        key, pt, ct = (hex_to_block(h) for h in (key_h, pt_h, ct_h))
        if not np.array_equal(aes128_encrypt_blocks(pt[None], bytes(key))[0], ct):
            return False
        if not np.array_equal(aes128_decrypt_blocks(ct[None], bytes(key))[0], pt):
            return False
    return True


def run_kat_aes(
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


def run_random_equivalence_aes(
    impl_cls,
    direction: str,
    protected: bool,
    config: NeuralConfig,
    n_samples: int = DEFAULT_EQUIV_SAMPLES,
    seed: int = DEFAULT_SEED,
    batch_size: int = 2048,
) -> bool:
    """golden(numpy, exact) vs neural implementation on N random blocks, bit-exact.

    Half the samples use the fixed FIPS-197 key, half a seeded random key
    (exercising `set_key` re-keying on the way).
    """
    rng = np.random.default_rng(seed)
    golden = aes128_encrypt_blocks if direction == "Encryption" else aes128_decrypt_blocks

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
    cipher: str,
    implementation: str,
    direction: str,
    protected: bool,
    config: Optional[NeuralConfig] = None,
    samples: int = DEFAULT_EQUIV_SAMPLES,
    seed: int = DEFAULT_SEED,
    verbose: bool = False,
    allow_small_samples: bool = False,
) -> dict:
    """Run the full correctness gate for one configuration.

    Returns the `correctness` block of the result schema:
    {"kat_passed", "equiv_passed", "vectors", "equiv_samples"}.
    """
    if cipher.lower() == "sm4":  # cipher-specific gate logic lives in testvectors/sm4.py
        from neural_ciphers.testvectors.sm4 import gate_sm4

        return gate_sm4(implementation, direction, protected,
                        config=config, samples=samples, seed=seed, verbose=verbose,
                        allow_small_samples=allow_small_samples)
    if cipher.lower() in ("aria", "aria-128"):
        from neural_ciphers.testvectors.aria import gate as aria_gate

        return aria_gate(implementation, direction, protected,
                         config=config, samples=samples, seed=seed, verbose=verbose,
                         allow_small_samples=allow_small_samples)
    if cipher.lower() in ("camellia", "camellia-128"):
        from neural_ciphers.testvectors.camellia import gate as camellia_gate

        return camellia_gate(
            implementation, direction, protected,
            config=config, samples=samples, seed=seed, verbose=verbose,
            allow_small_samples=allow_small_samples,
        )
    if cipher.lower() in ("chacha", "chacha20"):
        # Cipher-specific gate logic lives in testvectors/chacha.py; this is a
        # pure dispatch (same signature/contract as the AES path below).
        from neural_ciphers.testvectors.chacha import gate_chacha

        return gate_chacha(implementation, direction, protected, config=config,
                           samples=samples, seed=seed, verbose=verbose,
                           allow_small_samples=allow_small_samples)
    if cipher.lower() not in ("aes", "aes-128"):
        raise KeyError(f"no gate registered for cipher {cipher!r}")
    if not allow_small_samples and samples < DEFAULT_EQUIV_SAMPLES:
        raise ValueError(f"equivalence gate requires N >= {DEFAULT_EQUIV_SAMPLES} (got {samples})")
    config = config if config is not None else NeuralConfig()
    impl_cls = get_implementations("aes")[implementation]

    assert check_golden_kat_aes(), "golden AES oracle fails official KAT — fix golden first"
    kat_passed, n_vec = run_kat_aes(impl_cls, direction, protected, config)
    equiv_passed = kat_passed and run_random_equivalence_aes(
        impl_cls, direction, protected, config, n_samples=samples, seed=seed
    )
    if verbose:
        tag = f"AES-128 {implementation:8s} {direction:10s} {'protected' if protected else 'plain':9s} {config.precision_tag}"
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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Correctness gate: official KAT + random equivalence")
    parser.add_argument("--cipher", required=True, help="aes | aria | camellia | chacha | sm4 | all")
    parser.add_argument("--all", action="store_true", help="all implementations x directions x {plain,protected}")
    parser.add_argument("--precision", default="fp16", choices=sorted(PRECISION_DTYPES))
    parser.add_argument("--device", default=None, help="cuda | mps | cpu (default: best available)")
    parser.add_argument("--samples", type=int, default=DEFAULT_EQUIV_SAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--implementation", default=None, help="restrict to one implementation")
    parser.add_argument("--direction", default=None, choices=["Encryption", "Decryption"])
    args = parser.parse_args(argv)

    ciphers = ["aes"] if args.cipher.lower() in ("aes", "aes-128", "all") else None
    if args.cipher.lower() in ("sm4", "all"):
        ciphers = (ciphers or []) + ["sm4"]
    if args.cipher.lower() in ("aria", "aria-128"):
        ciphers = ["aria"]
    elif args.cipher.lower() == "all":
        ciphers = (ciphers or []) + ["aria"]
    if args.cipher.lower() in ("camellia", "camellia-128"):
        ciphers = ["camellia"]
    elif args.cipher.lower() == "all":
        ciphers = (ciphers or []) + ["camellia"]
    if args.cipher.lower() in ("chacha", "chacha20"):
        ciphers = ["chacha"]
    elif args.cipher.lower() == "all":
        ciphers = (ciphers or []) + ["chacha"]
    if ciphers is None:
        print(f"unknown cipher {args.cipher!r}", file=sys.stderr)
        return 2

    device = torch.device(args.device) if args.device else default_device()
    config = NeuralConfig(dtype=PRECISION_DTYPES[args.precision], device=device)
    print(f"Correctness gate: precision={args.precision} device={device} samples={args.samples} seed={args.seed}")

    ok = True
    for cipher in ciphers:
        if cipher == "chacha":
            # in testvectors/chacha.py to keep this a pure dispatch.
            from neural_ciphers.testvectors.chacha import run_cli_gates

            ok &= run_cli_gates(args, config)
            continue
        impls = get_implementations(cipher)
        names = [args.implementation] if args.implementation else list(impls)
        directions = [args.direction] if args.direction else ["Encryption", "Decryption"]
        for name in names:
            for direction in directions:
                for protected in (False, True):
                    res = gate(cipher, name, direction, protected, config,
                               samples=args.samples, seed=args.seed, verbose=True)
                    ok &= res["kat_passed"] and res["equiv_passed"]
    print("GATE PASSED" if ok else "GATE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
