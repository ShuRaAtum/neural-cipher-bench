# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-batch output check of the RTX 4080 main sweep (no timing).

The correctness gate of the main sweep runs once per configuration, on 10^4
random inputs fed in batches of 2,048 (reference network vs the NumPy oracle)
or as one batch of 10^4 (fused network vs reference network), and on models
that are not yet compiled. The timed models are compiled with
`torch.compile(..., dynamic=False)`, which builds a separate graph for every
batch size of the sweep. This script closes that gap: for every fp16
configuration recorded under `results/nvidia/cuda/` it rebuilds the timed model
(same implementation class, same `torch.compile` mode with
`fullgraph=True, dynamic=False`) and, at every batch size of the recorded
sweep, compares every output block of full batches with the NumPy oracle.

At batch size B it runs max(2, ceil(10^4 / B)) full batches of fresh random
blocks, so every position of the batch is checked at least twice and at least
10^4 blocks are checked per batch size. No throughput is measured and nothing
under `results/` is written; the record goes to one diagnostic JSON file.

Run on the CUDA host from the repository root:
    PYTHONPATH=src:. python diagnostics/verify_batches.py --out <file.json>

The S-box ciphers of the main sweep were timed with the vertical-fusion kernel
(`benchmarks/platforms/nvidia/vfused.py`, which needs Triton), so their
configurations need that module. Where it cannot be imported, only the
configurations that do not use it (ChaCha20) can be rebuilt, and the others stop
with a message that says so.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from benchmarks.harness import benchmark_key
from neural_ciphers.ciphers import get_implementations
from neural_ciphers.ciphers.fused import FUSED_IMPLEMENTATIONS
from neural_ciphers.core.config import PRECISION_DTYPES, NeuralConfig
from neural_ciphers.core.encoding import bits_to_blocks, blocks_to_bits
from neural_ciphers.golden.aes import aes128_decrypt_blocks, aes128_encrypt_blocks
from neural_ciphers.golden.aria import aria128_decrypt_blocks, aria128_encrypt_blocks
from neural_ciphers.golden.camellia import (
    camellia128_decrypt_blocks,
    camellia128_encrypt_blocks,
)
from neural_ciphers.golden.chacha import chacha20_block_bytes
from neural_ciphers.golden.sm4 import sm4_decrypt_blocks, sm4_encrypt_blocks

SEED = 20261203
MIN_BLOCKS = 10_000
MIN_BATCHES = 2

# cipher_name in the result files -> (registry key, block bytes, golden(direction))
CIPHERS = {
    "AES-128": ("aes", 16, lambda d: aes128_encrypt_blocks if d == "Encryption" else aes128_decrypt_blocks),
    "SM4": ("sm4", 16, lambda d: sm4_encrypt_blocks if d == "Encryption" else sm4_decrypt_blocks),
    "ARIA-128": ("aria", 16, lambda d: aria128_encrypt_blocks if d == "Encryption" else aria128_decrypt_blocks),
    "Camellia-128": ("camellia", 16,
                     lambda d: camellia128_encrypt_blocks if d == "Encryption" else camellia128_decrypt_blocks),
    # ChaCha20: the network maps the 64-byte initial state to the keystream block
    # in both directions; the oracle ignores the key argument.
    "ChaCha20": ("chacha", 64, lambda d: (lambda blocks, key: chacha20_block_bytes(blocks))),
}


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _driver() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def load_configs(results_dir: Path) -> list[dict]:
    """One entry per fp16 neural result file of the main sweep."""
    configs = []
    for path in sorted(results_dir.glob("*_fp16_*.json")):
        recs = json.loads(path.read_text())
        r0 = recs[0]
        if r0.get("baseline") is not None or "baseline" in r0["implementation"].lower():
            continue
        configs.append({
            "file": path.name,
            "cipher": r0["cipher"],
            "implementation": r0["implementation"],
            "direction": r0["direction"],
            "protected": bool(r0["protected"]),
            "compile": r0["tooling"]["compile"],
            "batches": [r["batch_size"] for r in recs],
        })
    return configs


def build_timed_model(cfg: dict, config: NeuralConfig):
    """Instantiate and compile the timed model matching the recorded result config."""
    reg, _, _ = CIPHERS[cfg["cipher"]]
    label = cfg["compile"]
    mode = label.split("+")[0].split(":", 1)[1]            # torch.compile:<mode>
    if "vfused-kernel" in label:
        try:
            from benchmarks.platforms.nvidia.vfused import VFUSED_IMPLEMENTATIONS
        except ImportError as exc:
            raise SystemExit(
                f"{cfg['file']}: this configuration was timed with the vertical-fusion "
                "kernel (benchmarks/platforms/nvidia/vfused.py, needs Triton), which "
                f"could not be imported here ({exc}). Use --only ChaCha20 for the "
                "configurations that do not need it."
            ) from exc
        impl_cls = VFUSED_IMPLEMENTATIONS[reg][cfg["implementation"]]
    elif "fused-readout" in label:
        impl_cls = FUSED_IMPLEMENTATIONS[reg][cfg["implementation"]]
    else:
        impl_cls = get_implementations(reg)[cfg["implementation"]]
    key = benchmark_key(reg)
    model = impl_cls(key, direction=cfg["direction"], config=config,
                     protected=cfg["protected"]).eval()
    torch._dynamo.config.recompile_limit = 256
    timed = torch.compile(model, mode=mode, fullgraph=True, dynamic=False)
    return timed, key, impl_cls.__name__, mode


def check_batch(timed, golden, key: bytes, batch: int, block_bytes: int,
                config: NeuralConfig, rng: np.random.Generator) -> dict:
    n_batches = max(MIN_BATCHES, math.ceil(MIN_BLOCKS / batch))
    wrong_blocks = 0
    nonbinary_values = 0
    wrong_rows: set[int] = set()
    with torch.inference_mode():
        for _ in range(n_batches):
            blocks = rng.integers(0, 256, (batch, block_bytes), dtype=np.uint8)
            x = torch.tensor(blocks_to_bits(blocks), dtype=config.dtype, device=config.device)
            y = timed(x).detach().to("cpu", torch.float32).numpy()
            nonbinary_values += int(np.count_nonzero((y != 0.0) & (y != 1.0)))
            got = bits_to_blocks((y == 1.0).astype(np.uint8))
            expect = golden(blocks, key)
            bad = np.flatnonzero((got != expect).any(axis=1))
            wrong_blocks += int(bad.size)
            wrong_rows.update(int(i) for i in bad)
    return {
        "batch_size": batch,
        "full_batches": n_batches,
        "blocks_checked": n_batches * batch,
        "wrong_blocks": wrong_blocks,
        "nonbinary_output_values": nonbinary_values,
        "wrong_rows": sorted(wrong_rows)[:64],
        "passed": wrong_blocks == 0 and nonbinary_values == 0,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results-dir", default="results/nvidia/cuda")
    p.add_argument("--out", required=True)
    p.add_argument("--only", nargs="+", default=None,
                   help="substring filter on result file names (smoke runs)")
    p.add_argument("--batch", type=int, nargs="+", default=None,
                   help="restrict to these batch sizes (smoke runs)")
    a = p.parse_args(argv)

    device = torch.device("cuda")
    config = NeuralConfig(dtype=PRECISION_DTYPES["fp16"], device=device)
    configs = load_configs(Path(a.results_dir))
    if a.only:
        configs = [c for c in configs if any(s in c["file"] for s in a.only)]

    out = {
        "description": "Per-batch output check of the RTX 4080 main sweep: the compiled, "
                       "timed model of every fp16 configuration compared block by block "
                       "with the NumPy oracle at every batch size of the recorded sweep. "
                       "No timing.",
        "procedure": {
            "full_batches_per_size": f"max({MIN_BATCHES}, ceil({MIN_BLOCKS} / batch))",
            "inputs": "uniformly random blocks, numpy default_rng",
            "seed": SEED,
            "oracle": "neural_ciphers.golden (NumPy)",
            "model": "runner.py construction: implementation class from the recorded "
                     "compile label, torch.compile(mode, fullgraph=True, dynamic=False)",
            "note": "The check ran in a new session after the timed sweep. With "
                    "max-autotune the kernel configurations chosen by the autotuner can "
                    "differ between sessions, so the compiled graphs are those of this "
                    "run, built from the same code, compile settings, GPU and software.",
        },
        "environment": {
            "device": torch.cuda.get_device_name(0),
            "driver": _driver(),
            "framework": f"torch {torch.__version__}",
            "commit": _git_commit(),
            "started_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        },
        "configurations": [],
    }
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    failures = 0

    for cfg in configs:
        _, block_bytes, golden_of = CIPHERS[cfg["cipher"]]
        golden = golden_of(cfg["direction"])
        torch._dynamo.reset()
        torch.cuda.empty_cache()
        timed, key, cls_name, mode = build_timed_model(cfg, config)
        batches = [b for b in cfg["batches"] if (a.batch is None or b in a.batch)]
        entry = {**{k: cfg[k] for k in ("file", "cipher", "implementation", "direction",
                                         "protected", "compile")},
                 "model_class": cls_name, "batches": []}
        print(f"== {cfg['file']} [{cls_name}, {mode}] ==", flush=True)
        for batch in batches:
            t0 = time.time()
            try:
                rec = check_batch(timed, golden, key, batch, block_bytes, config, rng)
            except Exception as exc:  # noqa: BLE001  (record, do not hide)
                rec = {"batch_size": batch, "passed": False,
                       "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
            rec["seconds"] = round(time.time() - t0, 1)
            entry["batches"].append(rec)
            failures += 0 if rec["passed"] else 1
            print(f"  batch {batch:>7}: "
                  + (f"{rec['blocks_checked']:>7} blocks in {rec['full_batches']} batches, "
                     f"wrong {rec['wrong_blocks']}, non-binary {rec['nonbinary_output_values']}"
                     if "error" not in rec else rec["error"])
                  + f"  [{'PASS' if rec['passed'] else 'FAIL'}] {rec['seconds']}s", flush=True)
        entry["passed"] = all(r["passed"] for r in entry["batches"])
        out["configurations"].append(entry)
        del timed
        out["summary"] = {
            "configurations": len(out["configurations"]),
            "batch_sizes_checked": sum(len(e["batches"]) for e in out["configurations"]),
            "blocks_checked": sum(r.get("blocks_checked", 0)
                                  for e in out["configurations"] for r in e["batches"]),
            "wrong_blocks": sum(r.get("wrong_blocks", 0)
                                for e in out["configurations"] for r in e["batches"]),
            "failed_batch_sizes": failures,
            "complete": False,
        }
        out_path.write_text(json.dumps(out, indent=2) + "\n")

    out["summary"]["complete"] = True
    out["environment"]["finished_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {out_path}  failed batch sizes: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
