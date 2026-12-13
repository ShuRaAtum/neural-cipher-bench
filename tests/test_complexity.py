# SPDX-License-Identifier: GPL-3.0-or-later
"""Complexity metrics: exact regression values for AES-128."""

import torch

from neural_ciphers.ciphers import complexity_reports
from neural_ciphers.ciphers.aes import NeuralAES, TTablesNeuralAES
from neural_ciphers.core.config import NeuralConfig

CPU_CFG = NeuralConfig(dtype=torch.float32, device=torch.device("cpu"))


def _report(cls, direction):
    return cls(0, direction=direction, config=CPU_CFG).complexity_report()


def test_natural_encryption_exact_counts():
    r = _report(NeuralAES, "Encryption")
    # corners: ARK 2*128*11 + byte corners 256*16*(10+9) + xor4 8*128*9
    assert r.corners == 2 * 128 * 11 + 256 * 16 * 19 + 8 * 128 * 9 == 89856
    # depth: 11 ARK + 9 full rounds x (SB corner + MC corner + xor4) + final SB
    assert r.depth_relu == 11 + 27 + 1 == 39
    assert r.depth_relu_protected == 41
    assert r.params > 0 and r.macs_dense > r.macs_nonzero > 0


def test_ttables_encryption_fusion_shrinks_network():
    nat = _report(NeuralAES, "Encryption")
    tt = _report(TTablesNeuralAES, "Encryption")
    assert tt.depth_relu == 11 + 18 + 1 == 30
    assert tt.corners == 2 * 128 * 11 + 256 * 16 * 10 + 8 * 128 * 9 == 52992
    assert tt.corners < nat.corners
    assert tt.macs_dense < nat.macs_dense
    assert tt.depth_relu < nat.depth_relu


def test_decryption_ttables_falls_back_to_natural_path():
    nat = _report(NeuralAES, "Decryption")
    tt = _report(TTablesNeuralAES, "Decryption")
    assert nat.depth_relu == tt.depth_relu == 39
    assert nat.corners == tt.corners
    assert nat.macs_dense == tt.macs_dense


def test_registry_reports_all_configurations():
    reports = complexity_reports("aes")
    assert {(r.implementation, r.direction) for r in reports} == {
        ("Natural", "Encryption"),
        ("Natural", "Decryption"),
        ("TTables", "Encryption"),
        ("TTables", "Decryption"),
    }
    for r in reports:
        net = r.network_dict()
        assert set(net) == {"params", "depth_relu", "macs_dense", "macs_nonzero", "corners"}
        assert all(isinstance(v, int) and v > 0 for v in net.values())


def test_protected_extra_depth_constant_mirrors_analysis():
    # analysis/build_tables.py duplicates the constant to stay importable
    # without torch; the two definitions must agree (Table 1 protected column).
    from analysis.build_tables import PROTECTED_EXTRA_DEPTH as analysis_const
    from neural_ciphers.core.complexity import PROTECTED_EXTRA_DEPTH

    assert analysis_const == PROTECTED_EXTRA_DEPTH
    r = _report(NeuralAES, "Encryption")
    assert r.depth_relu_protected == r.depth_relu + PROTECTED_EXTRA_DEPTH
