# SPDX-License-Identifier: GPL-3.0-or-later
"""Timing of the two GPU controls under the common benchmark protocol.

1. Lookup AES-128 control: a table-lookup + XOR AES written with native tensor
   operators (gather, shift, XOR) in the same framework and on the same GPU as
   the corner-ReLU AES. It answers how much of the gap to a classical
   implementation remains when runtime and device are held fixed.

2. ChaCha20 adder sensitivity: the same network with a Sklansky, a Brent-Kung,
   or a ripple-carry 32-bit adder, all three written in one code path
   (`PrefixAdder32`), plus the reported bit-serial ripple-carry network
   (`NeuralChaCha20`) over the same batch sweep.

Timing is `benchmarks.harness.time_model` unchanged (50 warm-up runs, 100
timed repetitions, CUDA events). Each model passes its known-answer tests and
a 10^4-block comparison with the reference oracle before it is timed. Records
are diagnostic: they are written to one JSON file and are not part of the
schema-validated `results/` tree.

Run on the CUDA host:
    PYTHONPATH=src:. python diagnostics/measure_gpu_controls.py --part aes
    PYTHONPATH=src:. python diagnostics/measure_gpu_controls.py --part chacha
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from benchmarks.harness import benchmark_key, throughput_block, time_model
from benchmarks.schema import BATCH_SWEEP
from neural_ciphers.ciphers.chacha import NeuralChaCha20
from neural_ciphers.core.config import NeuralConfig
from neural_ciphers.core.encoding import bits_to_blocks, blocks_to_bits, hex_to_block
from neural_ciphers.golden.aes import aes128_encrypt_blocks
from neural_ciphers.golden.chacha import chacha20_block_bytes
from neural_ciphers.keyschedule.chacha import chacha20_state_words, state_words_to_bytes
from neural_ciphers.testvectors.aes import KAT_VECTORS as AES_KAT
from neural_ciphers.testvectors.chacha import BLOCK_VECTORS as CHACHA_KAT
from validation.controlled_gpu_and_prefix import NativeTensorAES128, PrefixChaCha20

WARMUP, REPETITIONS, SEED, SAMPLES = 50, 100, 42, 10_000
# The lookup control is still rising at the end of the common sweep, so its
# sweep continues until throughput falls or memory runs out.
AES_EXTENDED = list(BATCH_SWEEP) + [262_144, 524_288, 1_048_576, 2_097_152, 4_194_304]


class _LookupForHarness(nn.Module):
    """Feeds the lookup AES uniformly random bytes while keeping the harness
    call unchanged. The harness passes a (batch, 128) tensor; only its batch
    size is used, and the same number of device-resident random blocks is
    encrypted. Random bytes (not the harness's 0/1 values) keep the table
    accesses spread over all 256 entries."""

    def __init__(self, lookup: NativeTensorAES128, max_batch: int, word_dtype: torch.dtype):
        super().__init__()
        self.lookup = lookup
        g = torch.Generator().manual_seed(SEED)
        self.register_buffer(
            "blocks", torch.randint(0, 256, (max_batch, 16), generator=g).to(word_dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lookup(self.blocks[: x.shape[0]])


def _compile(model: nn.Module, mode: str | None) -> nn.Module:
    if mode is None:
        return model
    torch._dynamo.config.recompile_limit = 256
    return torch.compile(model, mode=mode, fullgraph=True, dynamic=False)


VERIFY_BATCH = 4096


def _verify_lookup_as_timed(model: nn.Module, wrapped: "_LookupForHarness", key: bytes, device) -> None:
    """Check the exact callable that is timed (compiled or eager): its output on
    the resident random blocks must equal the reference AES of those blocks."""
    with torch.inference_mode():
        x = torch.zeros((VERIFY_BATCH, 128), dtype=torch.float16, device=device)
        got = model(x).cpu().numpy().astype(np.uint8)
    blocks = wrapped.blocks[:VERIFY_BATCH].cpu().numpy().astype(np.uint8)
    assert np.array_equal(got, aes128_encrypt_blocks(blocks, key)), "timed lookup AES is not bit-exact"


def _sweep(model: nn.Module, batches, block_bits: int, device, dtype, stop_on_fall: bool = False):
    rows, best = [], 0.0
    for b in batches:
        try:
            t0 = time.perf_counter()
            times = time_model(model, b, block_bits, device, dtype, REPETITIONS, WARMUP)
            wall = time.perf_counter() - t0
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            rows.append({"batch": b, "status": "out of memory"})
            print(f"    batch {b}: out of memory", flush=True)
            break
        tp = throughput_block(times, b, block_bits)
        rows.append({"batch": b, **tp, "wall_s": round(wall, 1)})
        print(f"    batch {b}: {tp['mean_time_ms']:.4f} ms, {tp['mbps']:.2f} ± {tp['mbps_std']:.2f} Mbps "
              f"({wall:.0f} s incl. warm-up/compile)", flush=True)
        if stop_on_fall and b > BATCH_SWEEP[-1] and tp["mbps"] < 0.8 * best:
            break
        best = max(best, tp["mbps"])
    return rows


def _peak(rows):
    ok = [r for r in rows if "mbps" in r]
    top = max(ok, key=lambda r: r["mbps"])
    return {"peak_mbps": top["mbps"], "peak_std": top["mbps_std"], "peak_batch": top["batch"],
            "peak_is_last_measured_batch": top["batch"] == ok[-1]["batch"]}


# ------------------------------------------------------------------ lookup AES
def measure_aes(device, save, verify_only: bool = False) -> dict:
    key = benchmark_key("aes")
    rng = np.random.default_rng(SEED)
    rnd = rng.integers(0, 256, (SAMPLES, 16), dtype=np.uint8)
    expect = aes128_encrypt_blocks(rnd, key)
    out = {"description": "Table-lookup + XOR AES-128 with native tensor operators (gather, shift, XOR); "
                          "same framework and GPU as the corner-ReLU AES.",
           "input": "uniformly random bytes resident on the device", "variants": {}}
    for word_name, word_dtype in (("int32", torch.int32), ("int64", torch.int64)):
        for k_h, pt_h, ct_h, _ in AES_KAT:
            m = NativeTensorAES128(bytes(hex_to_block(k_h)), word_dtype).to(device).eval()
            got = m(torch.tensor(hex_to_block(pt_h)[None, :].astype(np.int64), device=device).to(word_dtype))
            assert np.array_equal(got.cpu().numpy().astype(np.uint8)[0], hex_to_block(ct_h))
        lookup = NativeTensorAES128(key, word_dtype).to(device).eval()
        with torch.inference_mode():
            got = lookup(torch.tensor(rnd.astype(np.int64), device=device).to(word_dtype))
        assert np.array_equal(got.cpu().numpy().astype(np.uint8), expect)
        print(f"[PASS] lookup AES ({word_name}): FIPS-197 KAT + N={SAMPLES}", flush=True)
        for mode in (None, "reduce-overhead", "max-autotune"):
            tag = f"{word_name}/{mode or 'eager'}"
            print(f"  == lookup AES {tag}", flush=True)
            wrapped = _LookupForHarness(lookup, AES_EXTENDED[-1], word_dtype).to(device).eval()
            timed = _compile(wrapped, mode)
            _verify_lookup_as_timed(timed, wrapped, key, device)
            print(f"  [PASS] {tag}: timed callable bit-exact at batch {VERIFY_BATCH}", flush=True)
            if verify_only:
                continue
            rows = _sweep(timed, AES_EXTENDED, 128, device, torch.float16,
                          stop_on_fall=True)
            out["variants"][tag] = {"word_dtype": word_name, "compile": mode or "eager",
                                    **_peak(rows), "sweep": rows}
            save("lookup_aes128", out)
            del wrapped
            torch.cuda.empty_cache()
    return out


# -------------------------------------------------------------- ChaCha20 adders
def _verify_chacha(model, device, dtype, name: str) -> None:
    rng = np.random.default_rng(SEED)
    st = rng.integers(0, 256, (SAMPLES, 64), dtype=np.uint8)
    expect = chacha20_block_bytes(st)
    with torch.inference_mode():
        for key_h, counter, nonce_h, ks_h, _ in CHACHA_KAT:
            words = chacha20_state_words(bytes(hex_to_block(key_h)), counter, bytes(hex_to_block(nonce_h)))
            bits = torch.tensor(blocks_to_bits(state_words_to_bytes(words)[None, :]), dtype=dtype, device=device)
            ob = model(bits).cpu().numpy()
            assert np.isin(ob, (0.0, 1.0)).all()
            assert np.array_equal(bits_to_blocks(ob.astype(np.uint8))[0], hex_to_block(ks_h))
        got = []
        for i in range(0, SAMPLES, 1000):
            ob = model(torch.tensor(blocks_to_bits(st[i:i + 1000]), dtype=dtype, device=device)).cpu().numpy()
            assert np.isin(ob, (0.0, 1.0)).all()
            got.append(bits_to_blocks(ob.astype(np.uint8)))
    assert np.array_equal(np.concatenate(got), expect)
    print(f"[PASS] ChaCha20 {name}: RFC 8439 KAT + N={SAMPLES}", flush=True)


def measure_chacha(device, batches, save, only=None) -> dict:
    dtype = torch.float16
    out = {"description": "Corner-ReLU ChaCha20 block function with different 32-bit adders, fp16, "
                          "torch.compile reduce-overhead (the mode of the reported ChaCha20 record).",
           "variants": {}}
    builders = {
        "sklansky": lambda: PrefixChaCha20("sklansky"),
        "brent_kung": lambda: PrefixChaCha20("brent_kung"),
        "ripple_same_style": lambda: PrefixChaCha20("ripple"),
        "ripple_reported_network": lambda: NeuralChaCha20(
            benchmark_key("chacha"), config=NeuralConfig(dtype=dtype, device=device)),
    }
    for name, build in builders.items():
        if only and name not in only:
            continue
        model = build().to(device).eval()
        _verify_chacha(model, device, dtype, name)
        if hasattr(model, "relu_depth"):
            net = {"depth_relu": model.relu_depth, "corners": model.corners}
        else:
            net = {k: v for k, v in model.complexity_report().network_dict().items()
                   if k in ("depth_relu", "corners")}
        print(f"  == ChaCha20 {name} {net}", flush=True)
        rows = _sweep(_compile(model, "reduce-overhead"), batches, 512, device, dtype)
        out["variants"][name] = {**net, **_peak(rows), "sweep": rows}
        save("chacha20_adders", out)
        del model
        torch.cuda.empty_cache()
        torch._dynamo.reset()
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["aes", "chacha"], required=True)
    p.add_argument("--batch", type=int, nargs="+", default=list(BATCH_SWEEP))
    p.add_argument("--only", nargs="+", default=None, help="subset of ChaCha20 variants")
    p.add_argument("--out", default=None)
    p.add_argument("--verify-only", action="store_true",
                   help="lookup AES: check every timed callable against the reference and exit")
    a = p.parse_args()
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()
    record = {
        "device": f"{torch.cuda.get_device_name(device)} (driver {driver})",
        "framework": f"torch {torch.__version__}",
        "protocol": {"timing": "benchmarks.harness.time_model (CUDA events)", "warmup": WARMUP,
                     "repetitions": REPETITIONS, "transfer_included": False},
        "date": time.strftime("%Y-%m-%d"),
        "script": "diagnostics/measure_gpu_controls.py",
    }
    out = Path(a.out or f"diagnostics/rtx4080_{a.part}_controls.json")

    def save(key: str, value: dict) -> None:
        # Rewritten after every variant, so an interrupted run keeps what it measured.
        record[key] = value
        out.write_text(json.dumps(record, indent=1) + "\n")

    if a.part == "aes":
        measure_aes(device, save, a.verify_only)
        if a.verify_only:
            return 0
    else:
        measure_chacha(device, a.batch, save, a.only)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
