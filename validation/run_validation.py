# SPDX-License-Identifier: GPL-3.0-or-later
"""One-command reproducible validation suite for Neural Cipher Bench.

Checks:
  1. Official standard KATs (FIPS-197, AESAVS, RFC 5794, GB/T 32907, RFC 3713, RFC 8439)
  2. Random equivalence vs golden NumPy oracles (default N=10,000, strict {0,1} outputs)
  3. Structured boundary patterns (all-0, all-1, alternating, walking-1)
  4. Off-Boolean real-valued activation-existence regression check (x in (0,1)^n)
  5. Analytical complexity metrics matching Table II
  6. Canonical JSON schema validation across results/
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

from benchmarks.harness import benchmark_key
from benchmarks.schema import validate_result_file
from neural_ciphers.ciphers import get_implementations
from neural_ciphers.core.config import NeuralConfig
from neural_ciphers.core.encoding import bits_to_blocks, blocks_to_bits
from neural_ciphers.golden.aes import aes128_decrypt_blocks, aes128_encrypt_blocks
from neural_ciphers.golden.aria import aria128_decrypt_blocks, aria128_encrypt_blocks
from neural_ciphers.golden.camellia import camellia128_decrypt_blocks, camellia128_encrypt_blocks
from neural_ciphers.golden.chacha import chacha20_block_bytes
from neural_ciphers.golden.sm4 import sm4_decrypt_blocks, sm4_encrypt_blocks
from neural_ciphers.testvectors.run import gate

EXPECTED_COMPLEXITY = {
    ("aes", "Natural"): (9902, 39, 89856),
    ("aes", "TTables"): (9902, 30, 52992),
    ("sm4", "Natural"): (5422, 160, 53248),
    ("aria", "Natural"): (12206, 47, 75008),
    ("camellia", "Natural"): (12234, 100, 55680),
    ("chacha", "Natural"): (41, 2672, 103472),
}

GOLDEN = {
    ("aes", "Encryption"): aes128_encrypt_blocks,
    ("aes", "Decryption"): aes128_decrypt_blocks,
    ("sm4", "Encryption"): sm4_encrypt_blocks,
    ("sm4", "Decryption"): sm4_decrypt_blocks,
    ("aria", "Encryption"): aria128_encrypt_blocks,
    ("aria", "Decryption"): aria128_decrypt_blocks,
    ("camellia", "Encryption"): camellia128_encrypt_blocks,
    ("camellia", "Decryption"): camellia128_decrypt_blocks,
    ("chacha", "Encryption"): lambda b, _k: chacha20_block_bytes(b),
}


def structured_boundary_blocks(block_bytes: int) -> np.ndarray:
    rows = [
        np.zeros(block_bytes, dtype=np.uint8),
        np.full(block_bytes, 0xFF, dtype=np.uint8),
        np.full(block_bytes, 0xAA, dtype=np.uint8),
        np.full(block_bytes, 0x55, dtype=np.uint8),
    ]
    for bit in range(min(block_bytes * 8, 128)):
        arr = np.zeros(block_bytes, dtype=np.uint8)
        arr[bit // 8] = 1 << (7 - (bit % 8))
        rows.append(arr)
    return np.stack(rows)


def check_off_boolean_activation_existence(cipher: str, impl_name: str, device: torch.device) -> None:
    """Verify continuous differentiable ReLU semantics on fractional inputs (x in (0,1)^n).

    State-indexed LUT or native bitwise substitutions either reject non-integer
    inputs or yield zero/undefined gradients. Checking non-binary continuous outputs,
    non-zero autograd sensitivity, and CPU-vs-device fp64 parity (or fp32 on MPS)
    validates genuine corner-ReLU evaluation.
    """
    key = benchmark_key(cipher)
    cls = get_implementations(cipher)[impl_name]
    eval_dtype = torch.float32 if device.type == "mps" else torch.float64
    m_cpu = cls(key, direction="Encryption", config=NeuralConfig(dtype=eval_dtype, device=torch.device("cpu")), protected=False).eval()
    m_dev = cls(key, direction="Encryption", config=NeuralConfig(dtype=eval_dtype, device=device), protected=False).eval()
    rng = np.random.default_rng(123)
    x_bin = rng.integers(0, 2, size=(4, m_cpu.block_bits)).astype(np.float64)
    # Small interior perturbation stays inside active corner-ReLU cones across deep rounds.
    x_pert = np.where(x_bin == 1.0, 0.9999, 0.0001)
    x_t = torch.tensor(x_pert, dtype=eval_dtype, device=device, requires_grad=True)
    y_dev = m_dev(x_t)
    y_dev.sum().backward()
    grad_norm = float(x_t.grad.abs().sum().item())
    assert grad_norm > 0.0, f"{cipher}/{impl_name} has zero off-Boolean gradient"
    with torch.inference_mode():
        y_cpu = m_cpu(torch.tensor(x_pert, dtype=eval_dtype)).numpy()
    non_bin = int((~np.isin(np.round(y_cpu, 6), (0.0, 1.0))).sum())
    assert non_bin > 0, f"{cipher}/{impl_name} snapped fractional inputs to Boolean"
    max_err = float(np.max(np.abs(y_cpu - y_dev.detach().cpu().numpy())))
    tol = 1e-3 if eval_dtype == torch.float32 else 1e-5
    assert max_err < tol, f"{cipher}/{impl_name} off-Boolean mismatch: max_err={max_err}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Neural Cipher Bench validation suite")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--skip-schema", action="store_true")
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    dtype = torch.float16 if device.type in ("cuda", "mps") else torch.float32
    cfg = NeuralConfig(dtype=dtype, device=device)

    bound_95 = -math.log(0.05) / args.samples
    print(f"=== Neural Cipher Bench Validation Suite (device={device}, dtype={dtype}, N={args.samples}) ===")
    if args.samples < 10_000:
        print("    [NOTE] Running smoke test with N < 10,000 (paper equivalence gate uses N = 10,000).")
    print(f"    95% binomial upper bound on per-block error if 0 failures: p < {bound_95:.2e}\n")

    for (cipher, impl_name), (exp_p, exp_d, exp_c) in EXPECTED_COMPLEXITY.items():
        key = benchmark_key(cipher)
        cls = get_implementations(cipher)[impl_name]

        # 1. Complexity check
        m_enc = cls(key, direction="Encryption", config=cfg, protected=False).eval()
        rep = m_enc.complexity_report()
        assert (rep.params, rep.depth_relu, rep.corners) == (exp_p, exp_d, exp_c), (
            f"Complexity mismatch for {cipher}/{impl_name}: got {(rep.params, rep.depth_relu, rep.corners)}"
        )

        # 2. Official KAT + N-sample random equivalence (plain & protected where applicable)
        dirs = ["Encryption"] if cipher == "chacha" else ["Encryption", "Decryption"]
        prot_modes = [False] if cipher == "chacha" else [False, True]
        for direction in dirs:
            for protected in prot_modes:
                res = gate(
                    cipher, impl_name, direction, protected,
                    config=cfg, samples=args.samples, allow_small_samples=True,
                )
                assert res["kat_passed"] and res["equiv_passed"], (
                    f"Gate failed for {cipher}/{impl_name} {direction} protected={protected}: {res}"
                )

        # 3. Structured boundary patterns
        block_bytes = m_enc.block_bits // 8
        b_in = structured_boundary_blocks(block_bytes)
        b_exp = GOLDEN[(cipher, "Encryption")](b_in, key)
        with torch.inference_mode():
            out_bits = m_enc(torch.tensor(blocks_to_bits(b_in), dtype=dtype, device=device)).cpu().numpy()
        assert np.isin(out_bits, (0.0, 1.0)).all(), f"Non-binary boundary output for {cipher}/{impl_name}"
        assert np.array_equal(bits_to_blocks(out_bits.astype(np.uint8)), b_exp), f"Boundary mismatch for {cipher}/{impl_name}"

        # 4. Off-Boolean real-valued activation-existence check
        check_off_boolean_activation_existence(cipher, impl_name, device)

        print(f"  [PASS] {cipher:8s} {impl_name:8s} | params={rep.params:6d} depth={rep.depth_relu:4d} corners={rep.corners:6d} | KAT + N={args.samples} + boundary + off-Boolean")

    # 5. Canonical result schema validation
    if not args.skip_schema:
        results_root = Path(__file__).resolve().parent.parent / "results"
        canonical_dirs = [results_root / d for d in ("nvidia", "apple_m4", "cpu_simd", "cortex_m4")]
        files = sorted(f for d in canonical_dirs if d.exists() for f in d.rglob("*.json"))
        errors = []
        for f in files:
            errors.extend(validate_result_file(f))
        if errors:
            for e in errors[:20]:
                print(f"  [SCHEMA FAIL] {e}", file=sys.stderr)
            return 1
        print(f"\n  [PASS] Schema validation: {len(files)}/{len(files)} canonical result files OK")

    print("\nALL VALIDATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
