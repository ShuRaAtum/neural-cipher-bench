# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone minimal Core ML / Apple Neural Engine (ANE) silent corruption reproducer.

Requires NO project code — only PyTorch, NumPy, and coremltools on Apple Silicon.
Reproduces the six-element AES T-table graph trigger (Section VII-A, Table X):
  1. 4D state layout via view(-1, 4, 4, 8).transpose(1, 2)
  2. Shared 256-corner Linear + ReLU expansion
  3. Three linear read-outs (SB, M2, M3) from the shared one-hot tensor
  4. Slice-rotations on two read-outs via torch.cat
  5. torch.stack(..., dim=-1) followed by 4-input corner-ReLU XOR reduction
  6. Batch size at or above the ANE tiling threshold (b >= 2,048)

Verifies:
  - Identical .mlpackage passes bit-exact on CPU_ONLY and CPU_AND_GPU
  - Fails silently (valid 0/1 outputs with corrupted tile-start rows) on CPU_AND_NE
  - Fusing the three read-outs into one Linear (24x256) eliminates the bug on CPU_AND_NE
  - Verifier self-test (probe_verifier): mutating weights causes clean-pass / mutated-fail
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import coremltools as ct
except ImportError as exc:
    raise SystemExit("coremltools is required (macOS Apple Silicon): pip install coremltools") from exc


class MinimalANETrigger(nn.Module):
    """Minimal six-element graph matching the AES T-table ANE corruption trigger."""

    def __init__(self, rounds: int = 9, fuse_readouts: bool = False):
        super().__init__()
        self.rounds = rounds
        self.fuse_readouts = fuse_readouts
        rng = np.random.default_rng(7)

        # 256-corner byte expansion weights (+1/-1) and integer biases
        bits = ((np.arange(256)[:, None] >> np.arange(7, -1, -1)) & 1).astype(np.float32)
        w_exp = np.where(bits == 1, 1.0, -1.0).astype(np.float32)
        b_exp = (1.0 - bits.sum(axis=1)).astype(np.float32)
        self.register_buffer("w_exp", torch.tensor(w_exp))
        self.register_buffer("b_exp", torch.tensor(b_exp))

        # Three 0/1 read-out matrices (8 x 256 each): SB, M2, M3
        r_sb = rng.integers(0, 2, size=(8, 256)).astype(np.float32)
        r_m2 = rng.integers(0, 2, size=(8, 256)).astype(np.float32)
        r_m3 = rng.integers(0, 2, size=(8, 256)).astype(np.float32)
        self.register_buffer("r_sb", torch.tensor(r_sb))
        self.register_buffer("r_m2", torch.tensor(r_m2))
        self.register_buffer("r_m3", torch.tensor(r_m3))
        self.register_buffer("r_fused", torch.tensor(np.concatenate([r_sb, r_m2, r_m3], axis=0)))

        # XOR4 corners (8 x 4) and XOR2 corners (2 x 2)
        v4 = ((np.arange(16)[:, None] >> np.arange(3, -1, -1)) & 1).astype(np.float32)
        odd4 = v4[v4.sum(axis=1) % 2 == 1]
        self.register_buffer("w_xor4", torch.tensor(np.where(odd4 == 1, 1.0, -1.0).astype(np.float32)))
        self.register_buffer("b_xor4", torch.tensor((1.0 - odd4.sum(axis=1)).astype(np.float32)))
        self.register_buffer("w_xor2", torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float32))
        self.register_buffer("b_xor2", torch.tensor([0.0, 0.0], dtype=torch.float32))
        self.register_buffer("rk", torch.tensor(rng.integers(0, 2, size=(rounds + 2, 1, 4, 4, 8)).astype(np.float32)))

    def _xor2(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        pair = torch.stack((a, b.expand_as(a)), dim=-1)
        return F.relu(F.linear(pair, self.w_xor2, self.b_xor2)).sum(dim=-1)

    def _xor4(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(F.linear(x, self.w_xor4, self.b_xor4)).sum(dim=-1)

    @staticmethod
    def _shift_rows(s: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            (
                s[:, 0:1],
                s[:, 1:2, [1, 2, 3, 0]],
                s[:, 2:3, [2, 3, 0, 1]],
                s[:, 3:, [3, 0, 1, 2]],
            ),
            dim=1,
        )

    def forward(self, bits_in: torch.Tensor) -> torch.Tensor:
        s = bits_in.view(-1, 4, 4, 8).transpose(1, 2)
        s = self._xor2(s, self.rk[0])
        for r in range(self.rounds):
            s = self._shift_rows(s)
            oh = F.relu(F.linear(s, self.w_exp, self.b_exp))
            if self.fuse_readouts:
                all3 = F.linear(oh, self.r_fused)
                sb, m2, m3 = all3[..., 0:8], all3[..., 8:16], all3[..., 16:24]
            else:
                sb = F.linear(oh, self.r_sb)
                m2 = F.linear(oh, self.r_m2)
                m3 = F.linear(oh, self.r_m3)
            stacked = torch.stack(
                (
                    m2,
                    torch.cat((m3[:, 1:], m3[:, :1]), dim=1),
                    torch.cat((sb[:, 2:], sb[:, :2]), dim=1),
                    torch.cat((sb[:, 3:], sb[:, :3]), dim=1),
                ),
                dim=-1,
            )
            s = self._xor4(stacked)
            s = self._xor2(s, self.rk[r + 1])
        s = self._shift_rows(s)
        oh = F.relu(F.linear(s, self.w_exp, self.b_exp))
        s = F.linear(oh, self.r_sb)
        s = self._xor2(s, self.rk[self.rounds + 1])
        return s.transpose(1, 2).reshape(-1, 128)


def run_predict(mlmodel, x_np: np.ndarray, batch: int) -> np.ndarray:
    outs = []
    for i in range(0, len(x_np), batch):
        chunk = x_np[i:i + batch]
        n = len(chunk)
        if n < batch:
            chunk = np.concatenate([chunk, np.zeros((batch - n, 128), dtype=np.float16)])
        y = np.asarray(mlmodel.predict({"bits_in": chunk})["bits_out"])[:n]
        outs.append(y)
    return np.concatenate(outs, axis=0)


def probe_verifier_self_test(mlpkg_path: Path, x_np: np.ndarray, expect: np.ndarray, batch: int) -> bool:
    """Negative control: verify that corrupting the exported weight blob causes FAIL."""
    clean = ct.models.MLModel(str(mlpkg_path), compute_units=ct.ComputeUnit.CPU_ONLY)
    clean_ok = bool(np.array_equal(run_predict(clean, x_np[:batch], batch), expect[:batch]))
    bad_path = mlpkg_path.with_name("PROBE_" + mlpkg_path.name)
    if bad_path.exists():
        shutil.rmtree(bad_path)
    shutil.copytree(mlpkg_path, bad_path)
    try:
        blob = sorted(bad_path.rglob("weight.bin"))[0]
        raw = bytearray(blob.read_bytes())
        mid = len(raw) // 2
        for k in range(mid, min(mid + 64, len(raw))):
            raw[k] ^= 0xFF
        blob.write_bytes(bytes(raw))
        try:
            corrupt = ct.models.MLModel(str(bad_path), compute_units=ct.ComputeUnit.CPU_ONLY)
            corrupt_ok = bool(np.array_equal(run_predict(corrupt, x_np[:batch], batch), expect[:batch]))
        except Exception:
            corrupt_ok = False
    finally:
        shutil.rmtree(bad_path, ignore_errors=True)
    return clean_ok and not corrupt_ok


def main() -> int:
    batch = 2048
    n_samples = 4096
    rng = np.random.default_rng(42)
    x_np = rng.integers(0, 2, size=(n_samples, 128)).astype(np.float16)

    for fuse in (False, True):
        label = "fused read-out (workaround)" if fuse else "split read-outs (trigger)"
        model = MinimalANETrigger(rounds=9, fuse_readouts=fuse).eval()
        with torch.inference_mode():
            expect = model(torch.tensor(x_np, dtype=torch.float32)).numpy().astype(np.float16)

        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / f"minimal_fuse{int(fuse)}_b{batch}.mlpackage"
            exported = torch.export.export(model, (torch.zeros(batch, 128),)).run_decompositions({})
            ml = ct.convert(
                exported,
                inputs=[ct.TensorType(name="bits_in", shape=(batch, 128), dtype=np.float16)],
                outputs=[ct.TensorType(name="bits_out", dtype=np.float16)],
                compute_units=ct.ComputeUnit.CPU_AND_NE,
                compute_precision=ct.precision.FLOAT16,
                minimum_deployment_target=ct.target.macOS15,
                convert_to="mlprogram",
            )
            ml.save(str(pkg))

            trusted = probe_verifier_self_test(pkg, x_np, expect, batch)
            print(f"\n=== {label} (batch={batch}, N={n_samples}, verifier_self_test={'TRUSTED' if trusted else 'BROKEN'}) ===")
            for uname, cu in [
                ("CPU_ONLY", ct.ComputeUnit.CPU_ONLY),
                ("CPU_AND_GPU", ct.ComputeUnit.CPU_AND_GPU),
                ("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE),
            ]:
                m = ct.models.MLModel(str(pkg), compute_units=cu)
                got = run_predict(m, x_np, batch)
                non_bin = int((~np.isin(got, (0.0, 1.0))).sum())
                wrong_idx = np.flatnonzero(np.any(got != expect, axis=1))
                in_batch = sorted(set(int(i % batch) for i in wrong_idx))
                print(
                    f"  [{uname:11s}] wrong_blocks={len(wrong_idx):4d}/{n_samples} "
                    f"({len(wrong_idx)/n_samples*100:.2f}%), non_binary={non_bin}, "
                    f"in_batch_rows={in_batch[:16]}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
