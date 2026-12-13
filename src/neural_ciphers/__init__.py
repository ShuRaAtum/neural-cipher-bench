# SPDX-License-Identifier: GPL-3.0-or-later
"""neural_ciphers — shared core library for bit-exact DNN implementations of symmetric ciphers.

Derived work: the corner-function framework generalises `utils.py` / `nn_aes.py` of
"Deep Neural Cryptography" (D. Gérault, A. Hambitzer, E. Ronen, A. Shamir,
EUROCRYPT 2026, https://eprint.iacr.org/2025/288), original code GPL-3.0.
"""

__version__ = "0.1.0"

from neural_ciphers.core.config import NeuralConfig, default_device

__all__ = ["NeuralConfig", "default_device", "__version__"]
