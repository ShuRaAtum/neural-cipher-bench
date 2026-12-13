# SPDX-License-Identifier: GPL-3.0-or-later
# Timing protocol extracted from `run_benchmark_models` in `nn_aes.py` of
# "Deep Neural Cryptography" (D. Gérault, A. Hambitzer, E. Ronen, A. Shamir,
# https://eprint.iacr.org/2025/288). Original code © the original authors, GPL-3.0.
"""Common benchmark harness — the ONLY timing protocol of the project.

Protocol (identical for every cipher / implementation / platform runner):
  * batch sweep {1, 64, 128, 512, 1024, 2048, 4096}
  * warmup >= 50 runs, >= 100 measured repetitions
  * CUDA events on cuda; `time.perf_counter` + device synchronize elsewhere
  * torch.compile(mode='reduce-overhead', fullgraph=True, dynamic=False) on cuda
  * correctness gate (KAT + random equivalence) enforced BEFORE any timing
  * one canonical JSON per configuration, schema-validated on write

Usage:
    python -m benchmarks.harness --cipher aes --platform apple_m4 \
        --batch 1 64 128 512 1024 2048 4096
"""

from __future__ import annotations

import argparse
import json
import platform as platform_mod
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from benchmarks.schema import BATCH_SWEEP, SCHEMA_VERSION, validate_record
from neural_ciphers.ciphers import get_implementations
from neural_ciphers.core.config import PRECISION_DTYPES, NeuralConfig, default_device
from neural_ciphers.core.encoding import hex_to_block
from neural_ciphers.testvectors.run import DEFAULT_EQUIV_SAMPLES, gate

BENCHMARK_KEY = bytes(hex_to_block("2b7e151628aed2a6abf7158809cf4f3c"))
SEED = 42


def benchmark_key(cipher: str) -> bytes:
    """Per-cipher benchmark key. ChaCha20 takes the doubled 128-bit key — the
    RFC 8439 256-bit form every classical baseline already uses (openssl_evp
    KEY32 = KEY16*2, apple/cortex likewise) — so neural and baseline generate
    the same keystream and stay cross-checkable. A bare 16-byte key would
    select the DJB tau variant instead (identical architecture and timing,
    different keystream). Block ciphers take the 128-bit key unchanged."""
    return BENCHMARK_KEY * 2 if cipher.lower().startswith("chacha") else BENCHMARK_KEY


# ---------------------------------------------------------------- device utils
def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def backend_tag(device: torch.device) -> str:
    return {"cuda": "cuda", "mps": "mps"}.get(device.type, "cpu")


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if platform_mod.system() == "Darwin":
        try:
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return platform_mod.processor() or platform_mod.machine()


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=Path(__file__).parent
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# ---------------------------------------------------------------- measurement
def measure_key_setup_ms(model, key: bytes, repetitions: int = 10) -> float:
    """Key-agility cost: classical key schedule + round-key buffer upload."""
    device = model.buff_round_keys.device
    times = []
    for _ in range(repetitions):
        _synchronize(device)
        t0 = time.perf_counter()
        model.set_key(key)
        _synchronize(device)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(times))


def time_model(model, batch_size: int, block_bits: int, device: torch.device,
               dtype: torch.dtype, num_repetitions: int, warmup_runs: int) -> list[float]:
    """One batch-size measurement; returns per-repetition times in ms."""
    with torch.inference_mode():
        data = torch.randint(0, 2, (batch_size, block_bits), device=device, dtype=dtype)
        for _ in range(warmup_runs):
            _ = model(data)
        _synchronize(device)
        data = torch.randint(0, 2, (batch_size, block_bits), device=device, dtype=dtype)
        times: list[float] = []
        if device.type == "cuda":
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            for _ in range(num_repetitions):
                start_event.record()
                _ = model(data)
                end_event.record()
                end_event.synchronize()
                times.append(start_event.elapsed_time(end_event))
        else:
            for _ in range(num_repetitions):
                _synchronize(device)
                t0 = time.perf_counter()
                _ = model(data)
                _synchronize(device)
                times.append((time.perf_counter() - t0) * 1000.0)
    return times


def throughput_block(times_ms: list[float], batch_size: int, block_bits: int) -> dict:
    mean_time_ms = float(np.mean(times_ms))
    blocks_per_sec = batch_size * 1000.0 / mean_time_ms
    mbps = blocks_per_sec * block_bits / 1_000_000.0
    individual_mbps = [
        (batch_size * 1000.0 / t) * block_bits / 1_000_000.0 for t in times_ms
    ]
    return {
        "mean_time_ms": round(mean_time_ms, 6),
        "blocks_per_sec": round(blocks_per_sec, 3),
        "mbps": round(mbps, 3),
        "mbps_std": round(float(np.std(individual_mbps)), 3),
    }


def run_benchmark_models(models, batch_sizes, seed: int = SEED,
                         num_repetitions: int = 100, warmup_runs: int = 50) -> list[dict]:
    """Benchmark pre-instantiated (model, name) pairs — extracted reference protocol.

    Returns raw per-(model, batch) dicts; schema records are assembled by main().
    """
    torch.manual_seed(seed)
    results = []
    for model, model_name in models:
        model = model.eval()
        device = model.buff_round_keys.device
        dtype = model.buff_round_keys.dtype
        compiled = model
        if torch.cuda.is_available() and device.type == "cuda":
            compiled = torch.compile(model, mode="reduce-overhead", fullgraph=True, dynamic=False)
        for batch_size in batch_sizes:
            times = time_model(compiled, batch_size, model.block_bits, device, dtype,
                               num_repetitions, warmup_runs)
            results.append({
                "model": model_name,
                "batch_size": batch_size,
                "times_ms": times,
                "throughput": throughput_block(times, batch_size, model.block_bits),
            })
            t = results[-1]["throughput"]
            print(f"  {model_name} batch {batch_size}: {t['mean_time_ms']:.3f} ms "
                  f"({t['blocks_per_sec']:,.0f} blocks/s, {t['mbps']:.2f} ± {t['mbps_std']:.2f} Mbps)")
    return results


# ---------------------------------------------------------------- main driver
def result_path(out_dir: Path, platform: str, backend: str, cipher: str, implementation: str,
                direction: str, precision: str, protected: bool) -> Path:
    prot = "protected" if protected else "plain"
    return (out_dir / platform / backend /
            f"{cipher}_{implementation}_{direction}_{precision}_{prot}.json")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Common benchmark harness")
    parser.add_argument("--cipher", required=True, help="cipher name, e.g. aes")
    parser.add_argument("--platform", required=True,
                        help="hardware owner tag: nvidia | apple_m4 | cpu_simd | cortex_m4")
    parser.add_argument("--batch", type=int, nargs="+", default=BATCH_SWEEP)
    parser.add_argument("--implementation", nargs="+", default=None,
                        help="subset of implementations (default: all registered)")
    parser.add_argument("--direction", nargs="+", default=["Encryption", "Decryption"],
                        choices=["Encryption", "Decryption"])
    parser.add_argument("--precision", default="fp16", choices=sorted(PRECISION_DTYPES))
    parser.add_argument("--protected", action="store_true")
    parser.add_argument("--device", default=None, help="cuda | mps | cpu (default: best available)")
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--samples", type=int, default=DEFAULT_EQUIV_SAMPLES,
                        help="random-equivalence sample count for the gate")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args(argv)

    if args.repetitions < 100 or args.warmup < 50:
        parser.error("protocol requires repetitions >= 100 and warmup >= 50")

    device = torch.device(args.device) if args.device else default_device()
    config = NeuralConfig(dtype=PRECISION_DTYPES[args.precision], device=device)
    backend = backend_tag(device)
    impls = get_implementations(args.cipher)
    impl_names = args.implementation or list(impls)
    out_dir = Path(args.out_dir)
    commit = git_commit()
    compile_mode = "reduce-overhead" if (device.type == "cuda" and torch.cuda.is_available()) else None
    tooling = {
        "framework": f"torch {torch.__version__}",
        "compile": compile_mode,
        "commit": commit,
    }

    failures = 0
    for impl_name in impl_names:
        impl_cls = impls[impl_name]
        for direction in args.direction:
            print(f"== {impl_cls.cipher_name} {impl_name} {direction} "
                  f"{args.precision} {'protected' if args.protected else 'plain'} on {device} ==")

            correctness = gate(args.cipher, impl_name, direction, args.protected,
                               config, samples=args.samples, verbose=True)
            if not (correctness["kat_passed"] and correctness["equiv_passed"]):
                print(f"  GATE FAILED — refusing to benchmark {impl_name} {direction}")
                failures += 1
                continue

            key = benchmark_key(args.cipher)
            model = impl_cls(key, direction=direction, config=config,
                             protected=args.protected).eval()
            key_setup_ms = measure_key_setup_ms(model, key)
            network = model.complexity_report().network_dict()

            raw = run_benchmark_models([(model, f"{impl_name}_{direction}")], args.batch,
                                       num_repetitions=args.repetitions, warmup_runs=args.warmup)

            records = []
            for entry in raw:
                rec = {
                    "schema_version": SCHEMA_VERSION,
                    "cipher": impl_cls.cipher_name,
                    "implementation": impl_name,
                    "platform": args.platform,
                    "device": device_name(device),
                    "backend": backend,
                    "precision": args.precision,
                    "direction": direction,
                    "protected": args.protected,
                    "baseline": None,
                    "batch_size": entry["batch_size"],
                    "correctness": correctness,
                    "network": network,
                    "throughput": entry["throughput"],
                    "measurement": {
                        "repetitions": args.repetitions,
                        "warmup": args.warmup,
                        "transfer_included": False,  # data pre-resident on device
                        "threads": torch.get_num_threads() if device.type == "cpu" else 1,
                    },
                    "key_setup_ms": round(key_setup_ms, 6),
                    "tooling": tooling,
                }
                errors = validate_record(rec, "pre-write")
                if errors:
                    raise RuntimeError(f"harness produced schema-invalid record: {errors}")
                records.append(rec)

            path = result_path(out_dir, args.platform, backend, impl_cls.cipher_name,
                               impl_name, direction, args.precision, args.protected)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(records, indent=2) + "\n")
            print(f"  wrote {path}")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
