# SPDX-License-Identifier: GPL-3.0-or-later
"""Result-schema validator tests."""

import copy
import json
from pathlib import Path

from benchmarks.schema import BATCH_SWEEP, validate_record, validate_result_file

VALID = {
    "schema_version": "1.0",
    "cipher": "AES-128",
    "implementation": "TTables",
    "platform": "unit_test",
    "device": "test device",
    "backend": "test-backend",
    "precision": "fp16",
    "direction": "Encryption",
    "protected": False,
    "baseline": None,
    "batch_size": 4096,
    "correctness": {
        "kat_passed": True,
        "equiv_passed": True,
        "vectors": "FIPS-197+AESAVS",
        "equiv_samples": 10000,
    },
    "network": {"params": 1, "depth_relu": 30, "macs_dense": 2, "macs_nonzero": 1, "corners": 3},
    "throughput": {"mean_time_ms": 1.0, "blocks_per_sec": 10.0, "mbps": 1.0, "mbps_std": 0.1},
    "measurement": {"repetitions": 100, "warmup": 50, "transfer_included": False, "threads": 1},
    "key_setup_ms": 0.5,
    "tooling": {"framework": "torch 2.12.1", "compile": None, "commit": "abc"},
}


def test_valid_record_passes():
    assert validate_record(copy.deepcopy(VALID)) == []


def test_gate_fields_are_enforced():
    rec = copy.deepcopy(VALID)
    rec["correctness"]["kat_passed"] = False
    assert any("kat_passed" in e for e in validate_record(rec))

    rec = copy.deepcopy(VALID)
    rec["correctness"]["equiv_samples"] = 100  # below N >= 10^4
    assert any("equiv_samples" in e for e in validate_record(rec))


def test_protocol_minimums_are_enforced():
    rec = copy.deepcopy(VALID)
    rec["measurement"]["repetitions"] = 10
    assert any("repetitions" in e for e in validate_record(rec))

    rec = copy.deepcopy(VALID)
    rec["measurement"]["warmup"] = 5
    assert any("warmup" in e for e in validate_record(rec))


def test_missing_axis_and_bad_precision_fail():
    rec = copy.deepcopy(VALID)
    del rec["backend"]
    assert any("backend" in e for e in validate_record(rec))

    rec = copy.deepcopy(VALID)
    rec["precision"] = "fp4"  # fp8 is a valid encoding since the lowprec runner
    assert any("precision" in e for e in validate_record(rec))


def test_result_file_must_be_consistent_array(tmp_path):
    records = []
    for batch in BATCH_SWEEP:
        rec = copy.deepcopy(VALID)
        rec["batch_size"] = batch
        records.append(rec)
    f = tmp_path / "ok.json"
    f.write_text(json.dumps(records))
    assert validate_result_file(f) == []

    bad_records = copy.deepcopy(records)
    bad_records[1]["direction"] = "Decryption"  # axis differs within one file
    f2 = tmp_path / "mixed.json"
    f2.write_text(json.dumps(bad_records))
    assert any("axis" in e for e in validate_result_file(f2))

    f3 = tmp_path / "obj.json"
    f3.write_text(json.dumps(VALID))  # not an array
    assert validate_result_file(f3)


VALID_WORKLOAD = {
    "schema_version": "workload-1.0",
    "workload": "gpt2-large",
    "category": "llm",
    "params_millions": 774.0,
    "platform": "nvidia",
    "device": "NVIDIA GeForce RTX 4080",
    "backend": "cuda",
    "precision": "fp16",
    "tokens_per_batch": 512,
    "num_batches": 48,
    "tokens_total": 24576,
    "bytes_per_token": 6.4,
    "bytes_equivalent": 157286,
    "throughput": {
        "mean_time_ms": 400.0,
        "time_std_ms": 2.0,
        "tokens_per_sec": 61440.0,
        "mbps_equivalent": 3.1,
    },
    "measurement": {"repetitions": 100, "warmup": 50, "transfer_included": False, "threads": 1},
    "tooling": {"framework": "torch 2.12.1; transformers 5.13.0", "compile": "reduce-overhead", "commit": "abc"},
}


def test_valid_workload_record_passes():
    from benchmarks.schema import validate_workload_record

    assert validate_workload_record(copy.deepcopy(VALID_WORKLOAD)) == []


def test_workload_protocol_minimums_enforced():
    from benchmarks.schema import validate_workload_record

    rec = copy.deepcopy(VALID_WORKLOAD)
    rec["measurement"]["repetitions"] = 5  # smoke record must never validate as canonical
    assert any("repetitions" in e for e in validate_workload_record(rec))

    rec = copy.deepcopy(VALID_WORKLOAD)
    rec["throughput"]["mean_time_ms"] = 0
    assert any("mean_time_ms" in e for e in validate_workload_record(rec))


def test_workload_file_routing(tmp_path):
    f = tmp_path / "gpt2-large.json"
    f.write_text(json.dumps([VALID_WORKLOAD]))
    assert validate_result_file(f) == []

    # duplicate workload names in one file are rejected
    f.write_text(json.dumps([VALID_WORKLOAD, VALID_WORKLOAD]))
    assert any("duplicate workload" in e for e in validate_result_file(f))

    # a cipher record file must NOT be routed to the workload validator.
    f2 = tmp_path / "cipher.json"
    cipher_records = []
    for batch in BATCH_SWEEP:
        rec = copy.deepcopy(VALID)
        rec["batch_size"] = batch
        cipher_records.append(rec)
    f2.write_text(json.dumps(cipher_records))
    assert validate_result_file(f2) == []


def test_result_file_requires_full_default_sweep(tmp_path):
    records = []
    for batch in BATCH_SWEEP[:-1]:
        rec = copy.deepcopy(VALID)
        rec["batch_size"] = batch
        records.append(rec)
    f = tmp_path / "missing_tail.json"
    f.write_text(json.dumps(records))
    errors = validate_result_file(f)
    assert any("batch sweep" in e and "does not match expected" in e for e in errors)


def test_result_file_rejects_non_prefix_default_sweep(tmp_path):
    records = []
    for batch in [64, 128, 512]:
        rec = copy.deepcopy(VALID)
        rec["batch_size"] = batch
        records.append(rec)
    f = tmp_path / "non_prefix.json"
    f.write_text(json.dumps(records))
    errors = validate_result_file(f)
    assert any("batch sweep" in e for e in errors)


def test_registered_cap_accepts_prefix(tmp_path):
    records = []
    for batch in BATCH_SWEEP[:7]:
        rec = copy.deepcopy(VALID)
        rec.update({
            "platform": "cpu_simd",
            "backend": "torch-cpu-avx512-fp32",
            "precision": "fp32",
        })
        rec["batch_size"] = batch
        records.append(rec)
    f = tmp_path / "cpu_control_cap.json"
    f.write_text(json.dumps(records))
    assert validate_result_file(f) == []


def test_smoke_records_are_rejected_at_record_level():
    # Smoke flag must fail record validation directly, not only sweep-coverage checks.
    rec = copy.deepcopy(VALID)
    rec["measurement"]["smoke"] = True
    assert any("smoke" in e for e in validate_record(rec))


def test_smoke_records_are_rejected_from_canonical_file(tmp_path):
    rec = copy.deepcopy(VALID)
    rec["measurement"]["smoke"] = True
    rec["batch_size"] = 64
    f = tmp_path / "smoke.json"
    f.write_text(json.dumps([rec]))
    errors = validate_result_file(f)
    assert any("smoke" in e for e in errors)


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def test_no_smoke_records_in_canonical_results_tree():
    # Canonical result files must contain zero smoke records.
    offenders = []
    for path in sorted(RESULTS_DIR.rglob("*.json")):
        for i, rec in enumerate(json.loads(path.read_text())):
            if isinstance(rec, dict) and (rec.get("measurement") or {}).get("smoke") is True:
                offenders.append(f"{path}[{i}]")
    assert offenders == [], f"smoke records must not enter canonical results: {offenders}"


def test_canonical_results_tree_satisfies_registered_sweep_policy():
    files = sorted(RESULTS_DIR.rglob("*.json"))
    assert files, "expected tracked canonical result files"
    errors = []
    for path in files:
        errors.extend(validate_result_file(path))
    assert errors == []
