# Neural Cipher Bench — Reproducible Validation Suite & Benchmark Artifact

Public artifact accompanying **Neural Cipher Bench: Cost and Portability of Corner-ReLU Cipher Implementations**.

## Overview

This repository provides bit-exact corner-ReLU neural network implementations of five standardized symmetric ciphers (**AES-128** Natural and T-table, **SM4**, **ARIA-128**, **Camellia-128**, and **ChaCha20**) built on a shared core under a single construction policy (one-hot S-box expansion, XOR4 tree decomposition, and ripple-carry modular addition), together with:

- An automated, reproducible validation suite (official known-answer tests, $N=10^4$ random bit-exact equivalence checks, structured boundary tests, and off-Boolean activation-existence regression tests).
- Standalone Apple Neural Engine (ANE) silent data corruption reproducers and diagnostic records.
- Controlled same-framework GPU (table-lookup AES-128) and parallel-prefix adder (Brent–Kung and Sklansky ChaCha20) evaluations.
- Schema-validated cross-platform benchmark records (`results/`) and automated LaTeX table/curve generators (`analysis/`).

## Repository Layout

| Directory | Contents |
| :--- | :--- |
| `src/neural_ciphers/` | Shared bit-exact corner-ReLU core (`core/`), five cipher implementations and read-out-fused variants (`ciphers/`), external host key schedules (`keyschedule/`), independent NumPy golden oracles (`golden/`), and official standard test vectors (`testvectors/`). |
| `validation/` | One-command validation suite (`run_validation.py`), standalone ANE minimal reproducer (`ane_minimal_reproducer.py`), full ANE diagnostic suite (`ane_diagnostics.py`), and correctness checks for the GPU table-lookup AES and parallel-prefix ChaCha20 controls (`controlled_gpu_and_prefix.py`). |
| `benchmarks/` | Common timing harness (`harness.py`), JSON result schema validator (`schema.py`), and the Triton vertical-fusion kernel (`platforms/nvidia/vfused.py`) used for RTX 4080 S-box measurements. |
| `results/` | Canonical, schema-validated JSON benchmark records across four platforms: NVIDIA RTX 4080 (`nvidia/`), Apple M4 Pro GPU/ANE (`apple_m4/`), Intel AVX-512 CPU (`cpu_simd/`), and STM32L4+ Cortex-M4 (`cortex_m4/`). |
| `diagnostics/` | Controlled-comparison and diagnostic records kept separate from the canonical `results/` tree (GPU lookup AES and parallel-prefix ChaCha20 sweeps, RTX 4080 per-batch compiled-output verification, 1-thread AVX-512 CPU measurements, M4 Pro ANE wrong-block counts/row indices, and Cortex-M4 S-box lookup split measurements). |
| `analysis/` | Automated generators for all paper tables, headline-number macros, and batch-sweep curve CSVs (`build_tables.py` and `build_revision_tables.py`). |
| `tests/` | Core `pytest` unit test suite covering golden oracles, cipher correctness gates, complexity formulas, and result-schema compliance. |

> **Platform Execution Scope:** CPU, NVIDIA CUDA/Triton, and Apple Silicon (MPS / Core ML ANE) networks execute directly from Python in this repository. For the STM32L4+ Cortex-M4 microcontroller, this repository provides the schema-validated on-device measurement records under `results/cortex_m4/` and `diagnostics/cortex_m4_sbox_lookup/`.

## Quick Start

### 1. Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Optional hardware extras: `pip install ".[gpu]"` (Triton for RTX 4080 vertical-fusion verification) or `pip install ".[apple]"` (`coremltools` on macOS Apple Silicon for ANE diagnostics).

### 2. Run the Full Validation Suite (CPU or CUDA)

```bash
PYTHONPATH=src:. python validation/run_validation.py --device cpu --samples 10000
```

This single command verifies:
1. **Analytical Complexity (Table II):** Exact parameter count, ReLU depth, dense/non-zero MACs, and corner-neuron count for all five ciphers.
2. **Official Known-Answer Tests (KATs):** FIPS 197, AESAVS, RFC 5794 (ARIA), GB/T 32907 (SM4), RFC 3713 (Camellia), and RFC 8439 (ChaCha20) across encryption/decryption and plain/protected modes.
3. **Random Equivalence ($N=10^4$):** Bit-for-bit equality against independent NumPy golden oracles with strict $\{0,1\}$ output enforcement (95% upper bound $p < 3.0 \times 10^{-4}$ for random independent errors).
4. **Structured Boundary Patterns:** All-zero, all-one, alternating (`0xAA`/`0x55`), and walking-1 blocks.
5. **Off-Boolean Activation-Existence Check:** Fractional interior perturbations ($x \in (0,1)^n$) verifying continuous piecewise-linear ReLU responses and non-zero gradients.
6. **Canonical Result Schema Validation:** Validates all 224 JSON files under `results/`.

For a fast smoke check during setup, pass `--samples 100` (the script prints a notice that $N < 10{,}000$ is below the paper's equivalence gate).

### 3. Run Core Unit Tests

```bash
PYTHONPATH=src:. pytest -q
```

## Reproducing Paper Tables and Figures

All tables, macros, and sweep curve data in the manuscript are generated programmatically from `results/` and `diagnostics/` without manual transcription:

```bash
# Validate all canonical result files
PYTHONPATH=src:. python -m benchmarks.schema results/nvidia results/apple_m4 results/cpu_simd results/cortex_m4

# Regenerate core tables (Tables II, III, IV, V) and batch-sweep curve CSVs (Fig. 3)
PYTHONPATH=src:. python -m analysis.build_tables

# Regenerate controlled-comparison, adder-sensitivity, and IoT tables (Tables VII, VIII, IX)
PYTHONPATH=src:. python -m analysis.build_revision_tables
```

Outputs are written to `analysis/generated/` (pass `--out-dir <path>` to `build_revision_tables` or `--out <path>` to `build_tables` to customize).

| Manuscript Artifact | Source Data / Script |
| :--- | :--- |
| **Table II** (Complexity metrics) | `analysis/build_tables.py` $\leftarrow$ `results/` (`table1_complexity.tex`) |
| **Table III** (Measurement conditions) | `analysis/build_tables.py` $\leftarrow$ `results/` (`table_conditions.tex`) |
| **Table IV** (Cross-platform performance map) | `analysis/build_tables.py` $\leftarrow$ `results/` (`table2_matrix.tex`) |
| **Table V** (Apple M4 Pro ANE throughput) | `analysis/build_tables.py` $\leftarrow$ `results/apple_m4/ane/` (`table4_ane.tex`) |
| **Fig. 3** (5-cipher batch sweep curves) | `analysis/build_tables.py` $\leftarrow$ `results/` (`appendix_curves/*.csv`) |
| **Table VII** (Thread-matched AVX-512 CPU control & GPU/MCU macros) | `analysis/build_revision_tables.py` $\leftarrow$ `diagnostics/{rtx4080_aes_controls.json, avx512_1thread_controlled.json, cortex_m4_sbox_lookup/}` |
| **Table VIII** (ChaCha20 parallel-prefix adders) | `analysis/build_revision_tables.py` $\leftarrow$ `diagnostics/rtx4080_chacha_controls.json` |
| **Table IX** (IoT single-block latency) | `analysis/build_revision_tables.py` $\leftarrow$ `results/{cortex_m4, nvidia, apple_m4}/` |
| **Table X** (ANE silent data corruption counts) | `diagnostics/apple_m4_ane_diagnostics.json` (reproduced by `validation/ane_diagnostics.py`) |

## Hardware-Specific Controls and Diagnostics

### NVIDIA CUDA Controls & Per-Batch Verification

```bash
# Bit-exactness of table-lookup AES-128 and Sklansky / Brent-Kung ChaCha20
PYTHONPATH=src:. python validation/controlled_gpu_and_prefix.py

# Timing measurements (50 warm-up, 100 timed calls)
PYTHONPATH=src:. python diagnostics/measure_gpu_controls.py --part aes
PYTHONPATH=src:. python diagnostics/measure_gpu_controls.py --part chacha

# Full per-batch compiled-output verification across all 22 RTX 4080 fp16 configurations
# (requires Triton; pass --only ChaCha20 to run without Triton)
PYTHONPATH=src:. python diagnostics/verify_batches.py --out /tmp/per_batch_check.json
```

### Apple Silicon ANE Silent Data Corruption

```bash
# Minimal standalone 6-element trigger (zero project imports)
python validation/ane_minimal_reproducer.py

# Full AES-128 Natural & T-table diagnostic across CPU_ONLY / CPU_AND_GPU / CPU_AND_NE
PYTHONPATH=src:. python validation/ane_diagnostics.py --samples 10000
```

## License & Attribution

Released under GPL-3.0-or-later (`LICENSE`). The corner-ReLU primitive and AES network design build upon *Deep Neural Cryptography* (Gérault, Hambitzer, Ronen, and Shamir, EUROCRYPT 2026).
