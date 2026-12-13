# SPDX-License-Identifier: GPL-3.0-or-later
"""Result-schema validator.

Every result file is a JSON *array* of records (one per batch size of the sweep),
all records sharing the same configuration axes. `analysis/` and `paper/` must
only consume files that pass this validator.

Usage:
    python -m benchmarks.schema results/**/*.json
    python -m benchmarks.schema results/          # walks the tree
"""

from __future__ import annotations

import argparse
import json
import numbers
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"
WORKLOAD_SCHEMA_VERSION = "workload-1.0"  # DNN co-execution reference workloads

PRECISIONS = {"fp16", "fp32", "fp64", "bf16", "fp8", "int8", "int16", "na"}
DIRECTIONS = {"Encryption", "Decryption"}
BATCH_SWEEP = [1, 64, 128, 512, 1024, 2048, 4096,
               8192, 16384, 32768, 65536, 131072]

# Default policy: every canonical result file must cover the full BATCH_SWEEP.
# Reduced sweeps are allowed only when explicitly registered here for platforms
# or control backends with hardware or runtime limits. A cap value means the file
# must contain the BATCH_SWEEP prefix through that cap. ``None`` means the backend
# has a documented non-prefix hardware/resource-limited sweep and the validator
# records the exception instead of enforcing full-sweep coverage.
#
# Tuple fields:
#   (platform, backend, cipher, implementation, direction, precision, protected, baseline)
# Use "*" as a wildcard. Keep this list narrow: broad entries hide missing data.
SWEEP_CAPS: tuple[tuple[tuple[Any, ...], int | None, str], ...] = (
    # Control backends on AVX-512 CPU (fp16, eager fp32, and AES reference Python)
    # are capped at batch 4,096; canonical onednn and openssl-evp run the full sweep.
    (("cpu_simd", "torch-cpu-fp16", "*", "*", "*", "*", "*", "*"), 4096,
     "cpu_simd fp16 control; capped at batch 4096"),
    (("cpu_simd", "torch-cpu-avx512-fp32", "*", "*", "*", "*", "*", "*"), 4096,
     "cpu_simd eager fp32 control; capped at batch 4096"),
    (("cpu_simd", "refpy", "*", "*", "*", "*", "*", "*"), 4096,
     "cpu_simd AES reference Python control; capped at batch 4096"),
    (("cpu_simd", "refpy-fp32", "*", "*", "*", "*", "*", "*"), 4096,
     "cpu_simd AES reference Python fp32 control; capped at batch 4096"),

    # nvidia ChaCha fp16 was capped at batch 4,096 in the main sweep (extended in diagnostics/);
    # other nvidia/cuda files cover the full sweep.
    (("nvidia", "cuda", "ChaCha20", "Natural", "*", "fp16", False, None), 4096,
     "nvidia ChaCha main-sweep cap: 4096"),

    # ANE/CoreML and Cortex-M4 have platform-specific resource limits (batch <= 4,096
    # on ANE with residency >= 0.95; batch 1 on Cortex-M4 MCU). Each record is still
    # schema-validated individually.
    (("apple_m4", "ane", "*", "*", "*", "*", "*", "*"), None,
     "apple_m4 ANE platform-constrained sweep (residency >= 0.95)"),
    (("cortex_m4", "*", "*", "*", "*", "*", "*", "*"), None,
     "Cortex-M4 MCU single-batch on-device measurement"),
)

_NUM = numbers.Real


def _axis_value(rec: dict, key: str) -> Any:
    return rec.get(key)


def _matches(pattern: tuple[Any, ...], rec: dict) -> bool:
    values = (
        _axis_value(rec, "platform"),
        _axis_value(rec, "backend"),
        _axis_value(rec, "cipher"),
        _axis_value(rec, "implementation"),
        _axis_value(rec, "direction"),
        _axis_value(rec, "precision"),
        _axis_value(rec, "protected"),
        _axis_value(rec, "baseline"),
    )
    return all(p == "*" or p == v for p, v in zip(pattern, values))


def sweep_policy_for_record(rec: dict) -> tuple[list[int] | None, str]:
    """Return the expected batch list for one result record.

    ``None`` means this configuration is explicitly registered as a platform
    escape whose recorded batches are accepted as-is.
    """
    for pattern, cap, reason in SWEEP_CAPS:
        if _matches(pattern, rec):
            if cap is None:
                return None, reason
            if cap not in BATCH_SWEEP:
                raise ValueError(f"invalid SWEEP_CAPS cap {cap!r}; not in BATCH_SWEEP")
            return BATCH_SWEEP[:BATCH_SWEEP.index(cap) + 1], reason
    return list(BATCH_SWEEP), "default full batch sweep"


def _err(errors: list, rec_id: str, msg: str) -> None:
    errors.append(f"{rec_id}: {msg}")


def _reject_smoke(errors: list, rec_id: str, meas: dict) -> None:
    """Smoke records must never validate as canonical.

    The smoke escape lets dev-iteration runs drop below the warmup/repetition
    floors, but only *outside* results/. This validator is the canonical gate
    (``python -m benchmarks.schema results`` + the tests/test_schema.py tree
    scan), so a ``measurement.smoke`` marker is a hard rejection here — not just
    an exemption from the sweep-coverage check as it used to be.
    """
    if meas.get("smoke") is True:
        _err(errors, rec_id,
             "measurement.smoke record must not enter canonical results")


def _require(errors, rec_id, d: dict, key: str, types, allow_none=False):
    if key not in d:
        _err(errors, rec_id, f"missing key {key!r}")
        return None
    v = d[key]
    if v is None:
        if not allow_none:
            _err(errors, rec_id, f"{key!r} must not be null")
        return None
    # bool is a subclass of int/Real — never accept it for numeric fields.
    if not isinstance(v, types) or (isinstance(v, bool) and types is not bool):
        _err(errors, rec_id, f"{key!r} has type {type(v).__name__}, expected {types}")
        return None
    return v


def validate_record(rec: dict, rec_id: str = "record") -> list[str]:
    """Return a list of schema violations (empty == valid)."""
    errors: list[str] = []
    if not isinstance(rec, dict):
        return [f"{rec_id}: record is not an object"]

    if rec.get("schema_version") != SCHEMA_VERSION:
        _err(errors, rec_id, f"schema_version must be {SCHEMA_VERSION!r}")
    _require(errors, rec_id, rec, "cipher", str)
    _require(errors, rec_id, rec, "implementation", str)
    _require(errors, rec_id, rec, "platform", str)
    _require(errors, rec_id, rec, "device", str)
    _require(errors, rec_id, rec, "backend", str)
    precision = _require(errors, rec_id, rec, "precision", str)
    if precision is not None and precision not in PRECISIONS:
        _err(errors, rec_id, f"precision {precision!r} not in {sorted(PRECISIONS)}")
    direction = _require(errors, rec_id, rec, "direction", str)
    if direction is not None and direction not in DIRECTIONS:
        _err(errors, rec_id, f"direction {direction!r} not in {sorted(DIRECTIONS)}")
    if not isinstance(rec.get("protected"), bool):
        _err(errors, rec_id, "'protected' must be a bool")
    baseline = rec.get("baseline", "MISSING")
    if baseline == "MISSING":
        _err(errors, rec_id, "missing key 'baseline'")
        baseline = None
    if baseline is not None and not isinstance(baseline, str):
        _err(errors, rec_id, "'baseline' must be null or a string")
    batch = _require(errors, rec_id, rec, "batch_size", int)
    if batch is not None and batch < 1:
        _err(errors, rec_id, "batch_size must be >= 1")

    corr = rec.get("correctness")
    if not isinstance(corr, dict):
        _err(errors, rec_id, "missing/invalid 'correctness' block")
    else:
        if baseline is None:  # our neural implementations must have passed the gate
            if corr.get("kat_passed") is not True:
                _err(errors, rec_id, "correctness.kat_passed must be true (gate, )")
            if corr.get("equiv_passed") is not True:
                _err(errors, rec_id, "correctness.equiv_passed must be true (gate, )")
            samples = corr.get("equiv_samples")
            if not isinstance(samples, int) or samples < 10_000:
                _err(errors, rec_id, "correctness.equiv_samples must be an int >= 10000")
        _require(errors, rec_id, corr, "vectors", str, allow_none=(baseline is not None))

    net = rec.get("network")
    if not isinstance(net, dict):
        _err(errors, rec_id, "missing/invalid 'network' block")
    else:
        for key in ("params", "depth_relu", "macs_dense", "macs_nonzero", "corners"):
            _require(errors, rec_id, net, key, int, allow_none=(baseline is not None))

    thr = rec.get("throughput")
    if not isinstance(thr, dict):
        _err(errors, rec_id, "missing/invalid 'throughput' block")
    else:
        for key in ("mean_time_ms", "blocks_per_sec", "mbps", "mbps_std"):
            v = _require(errors, rec_id, thr, key, _NUM)
            if v is not None and key != "mbps_std" and v <= 0:
                _err(errors, rec_id, f"throughput.{key} must be > 0")

    meas = rec.get("measurement")
    if not isinstance(meas, dict):
        _err(errors, rec_id, "missing/invalid 'measurement' block")
    else:
        _reject_smoke(errors, rec_id, meas)
        reps = _require(errors, rec_id, meas, "repetitions", int)
        if reps is not None and reps < 100:
            _err(errors, rec_id, "measurement.repetitions must be >= 100")
        warm = _require(errors, rec_id, meas, "warmup", int)
        if warm is not None and warm < 50:
            _err(errors, rec_id, "measurement.warmup must be >= 50")
        if not isinstance(meas.get("transfer_included"), bool):
            _err(errors, rec_id, "measurement.transfer_included must be a bool")
        _require(errors, rec_id, meas, "threads", int)

    if "key_setup_ms" not in rec:
        _err(errors, rec_id, "missing key 'key_setup_ms'")
    elif rec["key_setup_ms"] is not None and not isinstance(rec["key_setup_ms"], _NUM):
        _err(errors, rec_id, "'key_setup_ms' must be null or a number")

    tooling = rec.get("tooling")
    if not isinstance(tooling, dict):
        _err(errors, rec_id, "missing/invalid 'tooling' block")
    else:
        _require(errors, rec_id, tooling, "framework", str)
        if "compile" not in tooling:
            _err(errors, rec_id, "missing tooling.compile")
        _require(errors, rec_id, tooling, "commit", str)

    return errors


def validate_workload_record(rec: dict, rec_id: str = "workload") -> list[str]:
    """DNN reference-workload record.

    Not a cipher measurement: no cipher/correctness/network axes. Time for a
    DNN to process a fixed data volume (bytes_equivalent, derived from tokens
    via an explicit convention) under the common benchmark protocol, so analysis
    can compare cipher time and pipeline time on one axis.
    """
    errors: list[str] = []
    if not isinstance(rec, dict):
        return [f"{rec_id}: record is not an object"]
    if rec.get("schema_version") != WORKLOAD_SCHEMA_VERSION:
        _err(errors, rec_id, f"schema_version must be {WORKLOAD_SCHEMA_VERSION!r}")
    _require(errors, rec_id, rec, "workload", str)
    _require(errors, rec_id, rec, "category", str)
    _require(errors, rec_id, rec, "params_millions", _NUM)
    for key in ("platform", "device", "backend"):
        _require(errors, rec_id, rec, key, str)
    precision = _require(errors, rec_id, rec, "precision", str)
    if precision is not None and precision not in PRECISIONS:
        _err(errors, rec_id, f"precision {precision!r} not in {sorted(PRECISIONS)}")
    for key in ("tokens_per_batch", "num_batches", "tokens_total", "bytes_equivalent"):
        v = _require(errors, rec_id, rec, key, int)
        if v is not None and v < 1:
            _err(errors, rec_id, f"{key} must be >= 1")
    bpt = _require(errors, rec_id, rec, "bytes_per_token", _NUM)
    if bpt is not None and bpt <= 0:
        _err(errors, rec_id, "bytes_per_token must be > 0")

    thr = rec.get("throughput")
    if not isinstance(thr, dict):
        _err(errors, rec_id, "missing/invalid 'throughput' block")
    else:
        for key in ("mean_time_ms", "time_std_ms", "tokens_per_sec", "mbps_equivalent"):
            v = _require(errors, rec_id, thr, key, _NUM)
            if v is not None and key != "time_std_ms" and v <= 0:
                _err(errors, rec_id, f"throughput.{key} must be > 0")

    meas = rec.get("measurement")
    if not isinstance(meas, dict):
        _err(errors, rec_id, "missing/invalid 'measurement' block")
    else:
        _reject_smoke(errors, rec_id, meas)
        reps = _require(errors, rec_id, meas, "repetitions", int)
        if reps is not None and reps < 100:
            _err(errors, rec_id, "measurement.repetitions must be >= 100")
        warm = _require(errors, rec_id, meas, "warmup", int)
        if warm is not None and warm < 50:
            _err(errors, rec_id, "measurement.warmup must be >= 50")
        if not isinstance(meas.get("transfer_included"), bool):
            _err(errors, rec_id, "measurement.transfer_included must be a bool")
        _require(errors, rec_id, meas, "threads", int)

    tooling = rec.get("tooling")
    if not isinstance(tooling, dict):
        _err(errors, rec_id, "missing/invalid 'tooling' block")
    else:
        _require(errors, rec_id, tooling, "framework", str)
        if "compile" not in tooling:
            _err(errors, rec_id, "missing tooling.compile")
        _require(errors, rec_id, tooling, "commit", str)
    return errors


def is_workload_file(data) -> bool:
    """A result file is a workload file iff every record declares workload-1.0."""
    return (isinstance(data, list) and bool(data)
            and all(isinstance(r, dict) and r.get("schema_version") == WORKLOAD_SCHEMA_VERSION
                    for r in data))


def validate_result_file(path: str | Path) -> list[str]:
    """Validate one result file (array of records, consistent axes, full sweep)."""
    path = Path(path)
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        return [f"{path}: cannot parse JSON ({e})"]
    if not isinstance(data, list) or not data:
        return [f"{path}: file must contain a non-empty JSON array (one record per batch size)"]

    errors: list[str] = []
    if is_workload_file(data):
        for i, rec in enumerate(data):
            errors += validate_workload_record(rec, f"{path}[{i}]")
        workloads = [r.get("workload") for r in data]
        if len(set(workloads)) != len(workloads):
            errors.append(f"{path}: duplicate workload records")
        return errors
    for i, rec in enumerate(data):
        errors += validate_record(rec, f"{path}[{i}]")

    axes = ("cipher", "implementation", "platform", "backend", "precision", "direction", "protected", "baseline")
    if all(isinstance(r, dict) for r in data):
        first = {k: data[0].get(k) for k in axes}
        for i, rec in enumerate(data[1:], 1):
            for k in axes:
                if rec.get(k) != first[k]:
                    errors.append(f"{path}[{i}]: axis {k!r} differs within one file")
        batches = sorted(r.get("batch_size") for r in data if isinstance(r.get("batch_size"), int))
        if len(set(batches)) != len(batches):
            errors.append(f"{path}: duplicate batch_size records")
        # Smoke records are rejected per-record by _reject_smoke, so the sweep
        # policy always applies to a canonical file (no smoke exemption hole).
        expected, reason = sweep_policy_for_record(data[0])
        if expected is not None:
            actual = [r.get("batch_size") for r in data]
            if actual != expected:
                errors.append(
                    f"{path}: batch sweep {actual} does not match expected "
                    f"{expected} ({reason})"
                )
    return errors


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Validate canonical result JSON files against the benchmark schema.")
    parser.add_argument("paths", nargs="+", help="result files or directories")
    args = parser.parse_args(argv)

    files: list[Path] = []
    for p in map(Path, args.paths):
        files += sorted(p.rglob("*.json")) if p.is_dir() else [p]
    if not files:
        print("no result files found", file=sys.stderr)
        return 2

    all_errors: list[str] = []
    for f in files:
        errs = validate_result_file(f)
        print(f"{'FAIL' if errs else 'OK  '} {f}")
        all_errors += errs
    for e in all_errors:
        print(f"  {e}", file=sys.stderr)
    return 1 if all_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
