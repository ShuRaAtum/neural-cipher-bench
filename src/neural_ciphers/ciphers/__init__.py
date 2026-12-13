# SPDX-License-Identifier: GPL-3.0-or-later
"""Cipher registry. Each cipher module registers its neural implementations here."""

from __future__ import annotations


def get_implementations(cipher: str) -> dict:
    """Return {implementation_name: class} for a cipher name (e.g. 'aes')."""
    name = cipher.lower().replace("-128", "").replace("128", "").strip("-_ ")
    if name == "aes":
        from neural_ciphers.ciphers.aes import NeuralAES, TTablesNeuralAES

        return {"Natural": NeuralAES, "TTables": TTablesNeuralAES}
    elif name == "sm4":
        from neural_ciphers.ciphers.sm4 import NeuralSM4

        return {"Natural": NeuralSM4}
    elif name == "aria":
        from neural_ciphers.ciphers.aria import NeuralARIA

        return {"Natural": NeuralARIA}
    elif name == "camellia":
        from neural_ciphers.ciphers.camellia import NeuralCamellia

        return {"Natural": NeuralCamellia}
    elif name in ("chacha", "chacha20"):
        from neural_ciphers.ciphers.chacha import NeuralChaCha20

        return {"Natural": NeuralChaCha20}
    raise KeyError(f"unknown cipher {cipher!r}; available: aes, aria, camellia, chacha, sm4")


def complexity_reports(cipher: str) -> list:
    """Complexity reports for all (implementation x direction) of a cipher.

    Metrics are key-independent; a fixed dummy key is used.
    """
    from neural_ciphers.core.config import NeuralConfig
    import torch

    reports = []
    config = NeuralConfig(dtype=torch.float32, device=torch.device("cpu"))
    for impl_cls in get_implementations(cipher).values():
        for direction in ("Encryption", "Decryption"):
            model = impl_cls(0, direction=direction, config=config)
            reports.append(model.complexity_report())
    return reports
