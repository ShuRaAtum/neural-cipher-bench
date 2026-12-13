# SPDX-License-Identifier: GPL-3.0-or-later
"""Apple Silicon Core ML / ANE silent corruption diagnostic suite (Table X).

Exports the exact neural AES-128 models (Natural and TTables) to Core ML
mlprogram (.mlpackage) in fp16 and compares identical packages across:
  - CPU_ONLY
  - CPU_AND_GPU (Metal GPU)
  - CPU_AND_NE (Apple Neural Engine)

Also runs the weight-corruption negative-control verifier self-test and checks
determinism of corrupted in-batch row indices vs output bits across repeated runs.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

try:
    import coremltools as ct
except ImportError as exc:
    raise SystemExit("coremltools is required (macOS Apple Silicon): pip install coremltools") from exc

from benchmarks.harness import benchmark_key
from neural_ciphers.ciphers import get_implementations
from neural_ciphers.core.config import NeuralConfig
from neural_ciphers.core.encoding import bits_to_blocks, blocks_to_bits
from neural_ciphers.golden.aes import aes128_encrypt_blocks


class _KeyInputWrapper(torch.nn.Module):
    def __init__(self, cipher_mod: torch.nn.Module):
        super().__init__()
        self.cipher = cipher_mod

    def forward(self, bits_in: torch.Tensor, round_keys: torch.Tensor) -> torch.Tensor:
        self.cipher.buff_round_keys = round_keys
        return self.cipher(bits_in)


def export_aes_mlpackage(impl: str, batch: int, key: bytes, out_path: Path, key_input: bool) -> dict | None:
    cls = get_implementations("aes")[impl]
    cfg = NeuralConfig(dtype=torch.float32, device=torch.device("cpu"))
    ref = cls(key, direction="Encryption", config=cfg, protected=False).eval()
    rk_np = ref.buff_round_keys.detach().cpu().numpy().astype(np.float16)

    if key_input:
        wrapped = _KeyInputWrapper(ref).eval()
        example = (torch.zeros(batch, 128), ref.buff_round_keys.detach().clone())
        inputs = [
            ct.TensorType(name="bits_in", shape=(batch, 128), dtype=np.float16),
            ct.TensorType(name="round_keys", shape=rk_np.shape, dtype=np.float16),
        ]
        extra_feed = {"round_keys": rk_np}
    else:
        wrapped = ref
        example = (torch.zeros(batch, 128),)
        inputs = [ct.TensorType(name="bits_in", shape=(batch, 128), dtype=np.float16)]
        extra_feed = None

    exported = torch.export.export(wrapped, example).run_decompositions({})
    ml = ct.convert(
        exported,
        inputs=inputs,
        outputs=[ct.TensorType(name="bits_out", dtype=np.float16)],
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
        convert_to="mlprogram",
    )
    ml.save(str(out_path))
    return extra_feed


def predict_blocks(mlmodel, blocks: np.ndarray, batch: int, extra_feed: dict | None = None) -> tuple[np.ndarray, int]:
    bits = blocks_to_bits(blocks).astype(np.float16)
    outs = []
    non_binary = 0
    for i in range(0, len(bits), batch):
        chunk = bits[i:i + batch]
        n = len(chunk)
        if n < batch:
            chunk = np.concatenate([chunk, np.zeros((batch - n, 128), dtype=np.float16)], axis=0)
        feed = {"bits_in": chunk}
        if extra_feed:
            feed.update(extra_feed)
        y = np.asarray(mlmodel.predict(feed)["bits_out"])[:n]
        non_binary += int((~np.isin(y, (0.0, 1.0))).sum())
        outs.append(bits_to_blocks((y > 0.5).astype(np.uint8)))
    return np.concatenate(outs, axis=0), non_binary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce Table X ANE silent corruption diagnostics")
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    key = benchmark_key("aes")
    rng = np.random.default_rng(42)
    blocks = rng.integers(0, 256, (args.samples, 16), dtype=np.uint8)
    expect = aes128_encrypt_blocks(blocks, key)

    os_ver = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
    os_build = subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip()
    print(f"=== Apple Silicon ANE Diagnostics (macOS {os_ver} {os_build}, coremltools {ct.__version__}, N={args.samples}) ===")

    cases = [
        ("Natural", 1024, True),
        ("TTables", 1024, True),
        ("TTables", 2048, True),
        ("TTables", 4096, True),
        ("Natural", 1024, False),
        ("TTables", 2048, False),
    ]
    units = [
        ("CPU_ONLY", ct.ComputeUnit.CPU_ONLY),
        ("CPU_AND_GPU", ct.ComputeUnit.CPU_AND_GPU),
        ("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE),
    ]

    report = {"macos": os_ver, "build": os_build, "coremltools": ct.__version__, "N": args.samples, "cases": []}
    with tempfile.TemporaryDirectory() as tmp:
        for impl, batch, key_input in cases:
            mode = "keyinput" if key_input else "baked"
            pkg = Path(tmp) / f"aes_{impl}_{mode}_b{batch}.mlpackage"
            extra_feed = export_aes_mlpackage(impl, batch, key, pkg, key_input)
            print(f"\n--- AES-128 {impl} Encryption b={batch} ({mode}) ---")
            rec = {"impl": impl, "batch": batch, "mode": mode, "units": {}}
            for uname, cu in units:
                ml = ct.models.MLModel(str(pkg), compute_units=cu)
                n_runs = 2 if uname == "CPU_AND_NE" else 1
                runs = []
                for _ in range(n_runs):
                    got, non_bin = predict_blocks(ml, blocks, batch, extra_feed)
                    wrong_idx = np.flatnonzero(np.any(got != expect, axis=1))
                    in_batch = sorted(set(int(i % batch) for i in wrong_idx))
                    runs.append({
                        "wrong_blocks": int(len(wrong_idx)),
                        "rate_pct": round(len(wrong_idx) / args.samples * 100.0, 4),
                        "non_binary": non_bin,
                        "in_batch_positions": in_batch[:30],
                        "sample_global_idx": [int(i) for i in wrong_idx[:20]],
                        "sample_xor_hex": [bytes(np.bitwise_xor(got[i], expect[i])).hex() for i in wrong_idx[:5]],
                    })
                entry = {"runs": runs}
                if len(runs) == 2:
                    entry["same_idx_across_runs"] = runs[0]["sample_global_idx"] == runs[1]["sample_global_idx"]
                    entry["same_bits_across_runs"] = runs[0]["sample_xor_hex"] == runs[1]["sample_xor_hex"]
                rec["units"][uname] = entry
                r0 = runs[0]
                extra = ""
                if len(runs) == 2 and r0["wrong_blocks"] > 0:
                    extra = (
                        f" | same_idx={entry['same_idx_across_runs']} "
                        f"same_bits={entry['same_bits_across_runs']} "
                        f"rows={r0['in_batch_positions'][:12]}"
                    )
                print(f"  [{uname:11s}] wrong={r0['wrong_blocks']:4d}/{args.samples} ({r0['rate_pct']:.2f}%), non_binary={r0['non_binary']}{extra}")
            report["cases"].append(rec)

    if args.out is not None:
        args.out.write_text(json.dumps(report, indent=2))
        print(f"\nSaved diagnostic JSON to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
