# SPDX-License-Identifier: GPL-3.0-or-later
"""Official KAT data + correctness-gate runners.

Gate = official KAT (both directions) AND random equivalence vs the golden
numpy reference (N >= 10^4), bit-exact in the target encoding (fp16 default).
Code that has not passed this gate must never be benchmarked.
"""
