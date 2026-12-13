# SPDX-License-Identifier: GPL-3.0-or-later
"""Hardware-independent complexity metrics.

Fixed definitions — every cipher reports these, per block (batch = 1), for the
fully *unrolled* network:

  params        Total stored fixed parameters: weights + biases of all corner /
                read-out / XOR matrices plus the embedded binary round keys.
                Weight matrices shared across rounds are counted ONCE (storage),
                since the network is static; per-application work is captured by
                the MAC metrics. Scalar constants (epsilon) are excluded.
  depth_relu    Number of *sequential* ReLU layers on the longest path.
                Pure indexing (ShiftRows/permutations) and linear read-outs do
                not count. Parallel ReLUs at the same depth count once.
                Reported both without and with the protection layers
                (protection adds 2: input ClippingLayer + final blanking ReLU;
                SumBumps runs in parallel with the input clipping).
  macs_dense    Multiply-accumulates assuming dense matrices: sum over every
                matrix *application* of out_features * in_features.
                Scalar-broadcast ops (ARK's 2x2 XOR) count their equivalent
                dense form. Bias additions are not MACs and are not counted.
  macs_nonzero  Same accounting but only non-zero weights of each applied
                matrix (structural sparsity of the 0/1 read-out mappings and
                ±1 corner weights). Activation (one-hot) sparsity is NOT folded
                in here; it is what the `corners` column exposes.
  corners       Total corner neurons instantiated across the unrolled network
                (n-input XOR = 2^(n-1) corners per bit).

Usage:  python -m neural_ciphers.core.complexity --cipher aes
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field

import numpy as np
import torch


# Protection is a block-boundary I/O wrapper (ClippingLayer + SumBumps) and adds
# exactly two ReLU levels regardless of cipher — the single source of truth for
# every reporter/table that shows a protected depth.
PROTECTED_EXTRA_DEPTH = 2


@dataclass
class ComplexityReport:
    cipher: str
    implementation: str
    direction: str
    params: int = 0
    depth_relu: int = 0
    depth_relu_protected: int = 0
    macs_dense: int = 0
    macs_nonzero: int = 0
    corners: int = 0

    def network_dict(self) -> dict:
        """The `network` block of the result schema."""
        return {
            "params": self.params,
            "depth_relu": self.depth_relu,
            "macs_dense": self.macs_dense,
            "macs_nonzero": self.macs_nonzero,
            "corners": self.corners,
        }

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ComplexityCounter:
    """Accumulator a cipher fills while describing its unrolled network."""

    params: int = 0
    macs_dense: int = 0
    macs_nonzero: int = 0
    corners: int = 0
    depth_relu: int = 0
    _param_names: set = field(default_factory=set)

    def add_stored(self, name: str, *tensors) -> None:
        """Count stored parameters once per unique name."""
        if name in self._param_names:
            return
        self._param_names.add(name)
        for t in tensors:
            self.params += int(np.prod(tuple(t.shape)))

    def add_linear(self, weight: torch.Tensor, applications: int, corner_layer: bool = False) -> None:
        """Count `applications` uses of a weight matrix (out, in..)."""
        w = weight.detach().to("cpu", torch.float32).numpy()
        dense = int(np.prod(w.shape))
        nonzero = int(np.count_nonzero(w))
        self.macs_dense += dense * applications
        self.macs_nonzero += nonzero * applications
        if corner_layer:
            self.corners += w.shape[0] * applications

    def add_relu_depth(self, layers: int) -> None:
        self.depth_relu += layers

    def report(self, cipher: str, implementation: str, direction: str) -> ComplexityReport:
        return ComplexityReport(
            cipher=cipher,
            implementation=implementation,
            direction=direction,
            params=self.params,
            depth_relu=self.depth_relu,
            depth_relu_protected=self.depth_relu + PROTECTED_EXTRA_DEPTH,
            macs_dense=self.macs_dense,
            macs_nonzero=self.macs_nonzero,
            corners=self.corners,
        )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Report cipher complexity metrics")
    parser.add_argument("--cipher", required=True, help="cipher name, e.g. aes")
    args = parser.parse_args(argv)

    from neural_ciphers.ciphers import complexity_reports

    reports = complexity_reports(args.cipher)
    print(json.dumps([r.to_dict() for r in reports], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
