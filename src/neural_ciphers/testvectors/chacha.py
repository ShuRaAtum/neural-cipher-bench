# SPDX-License-Identifier: GPL-3.0-or-later
"""Official ChaCha20 known-answer tests + gate runners.

Sources (RFC 8439, June 2018):
  * §2.3.2  ChaCha20 block function test vector.
  * §2.4.2  ChaCha20 cipher example ("sunscreen", 114 bytes, 2 blocks).
  * Appendix A.1 block function test vectors #1..#5.

ChaCha20 is a stream cipher: decryption re-generates the same keystream, so
the "Decryption" direction is gated as keystream-generation identity — the
model output is checked against the official keystream blocks in both
directions, and the §2.4.2 message vector is checked pt->ct for Encryption
and ct->pt for Decryption (host-side XOR, RFC 8439 §2.4).

The gate is fp16 bit-exact and unprotected-only: ChaCha is the ARX control
case of the study; the protection-layer gate applies to the
SPN/Feistel ciphers.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from neural_ciphers.ciphers import get_implementations
from neural_ciphers.core.config import NeuralConfig
from neural_ciphers.core.encoding import blocks_to_bits, hex_to_block, tensor_to_blocks
from neural_ciphers.golden.chacha import chacha20_block_bytes, chacha20_encrypt
from neural_ciphers.keyschedule.chacha import chacha20_state_words, state_words_to_bytes

VECTORS_ID = "RFC-8439-2.3.2+2.4.2+A.1"

DEFAULT_EQUIV_SAMPLES = 10_000  # gate minimum
DEFAULT_SEED = 42
_EQUIV_KEY = hex_to_block(
    "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"
)

# Block function KAT: (key, counter, nonce, keystream_block, source), all hex
# except the integer counter. Keystream is the serialized 64-byte output block.
BLOCK_VECTORS = [
    (
        "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
        1,
        "000000090000004a00000000",
        "10f1e7e4d13b5915500fdd1fa32071c4c7d1f4c733c068030422aa9ac3d46c4e"
        "d2826446079faa0914c2d705d98b02a2b5129cd1de164eb9cbd083e8a2503c4e",
        "RFC 8439 §2.3.2",
    ),
    (
        "0000000000000000000000000000000000000000000000000000000000000000",
        0,
        "000000000000000000000000",
        "76b8e0ada0f13d90405d6ae55386bd28bdd219b8a08ded1aa836efcc8b770dc7"
        "da41597c5157488d7724e03fb8d84a376a43b8f41518a11cc387b669b2ee6586",
        "RFC 8439 A.1 #1",
    ),
    (
        "0000000000000000000000000000000000000000000000000000000000000000",
        1,
        "000000000000000000000000",
        "9f07e7be5551387a98ba977c732d080dcb0f29a048e3656912c6533e32ee7aed"
        "29b721769ce64e43d57133b074d839d531ed1f28510afb45ace10a1f4b794d6f",
        "RFC 8439 A.1 #2",
    ),
    (
        "0000000000000000000000000000000000000000000000000000000000000001",
        1,
        "000000000000000000000000",
        "3aeb5224ecf849929b9d828db1ced4dd832025e8018b8160b82284f3c949aa5a"
        "8eca00bbb4a73bdad192b5c42f73f2fd4e273644c8b36125a64addeb006c13a0",
        "RFC 8439 A.1 #3",
    ),
    (
        "00ff000000000000000000000000000000000000000000000000000000000000",
        2,
        "000000000000000000000000",
        "72d54dfbf12ec44b362692df94137f328fea8da73990265ec1bbbea1ae9af0ca"
        "13b25aa26cb4a648cb9b9d1be65b2c0924a66c54d545ec1b7374f4872e99f096",
        "RFC 8439 A.1 #4",
    ),
    (
        "0000000000000000000000000000000000000000000000000000000000000000",
        0,
        "000000000000000000000002",
        "c2c64d378cd536374ae204b9ef933fcd1a8b2288b3dfa49672ab765b54ee27c7"
        "8a970e0e955c14f3a88e741b97c286f75f8fc299e8148362fa198a39531bed6d",
        "RFC 8439 A.1 #5",
    ),
]

# Cipher KAT: (key, initial counter, nonce, plaintext, ciphertext, source).
CIPHER_VECTORS = [
    (
        "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
        1,
        "000000000000004a00000000",
        "4c616469657320616e642047656e746c656d656e206f662074686520636c6173"
        "73206f66202739393a204966204920636f756c64206f6666657220796f75206f"
        "6e6c79206f6e652074697020666f7220746865206675747572652c2073756e73"
        "637265656e20776f756c642062652069742e",
        "6e2e359a2568f98041ba0728dd0d6981e97e7aec1d4360c20a27afccfd9fae0b"
        "f91b65c5524733ab8f593dabcd62b3571639d624e65152ab8f530c359f0861d8"
        "07ca0dbf500d6a6156a38e088a22b65e52bc514d16ccf806818ce91ab7793736"
        "5af90bbf74a35be6b40b8eedf2785e42874d",
        "RFC 8439 §2.4.2",
    ),
]


def _block_states(key_h: str, counter: int, nonce_h: str, n_blocks: int = 1) -> np.ndarray:
    """Serialized initial states for blocks counter .. counter+n_blocks-1: (n, 64)."""
    key, nonce = hex_to_block(key_h), hex_to_block(nonce_h)
    return np.stack(
        [
            state_words_to_bytes(chacha20_state_words(bytes(key), counter + j, bytes(nonce)))
            for j in range(n_blocks)
        ]
    )


def _forward_state_blocks(
    model, state_blocks: np.ndarray, config: NeuralConfig, batch_size: int = 2048
) -> np.ndarray:
    """Run (n, 64) uint8 serialized states through the model, strictly bit-exact."""
    out = []
    bits = blocks_to_bits(state_blocks)
    with torch.inference_mode():
        for i in range(0, len(bits), batch_size):
            x = torch.tensor(bits[i : i + batch_size], dtype=config.dtype, device=config.device)
            out.append(tensor_to_blocks(model(x), strict=True))
    return np.concatenate(out)


def check_golden_kat_chacha() -> bool:
    """Sanity: the golden oracle itself must reproduce every official vector."""
    for key_h, counter, nonce_h, ks_h, _src in BLOCK_VECTORS:
        got = chacha20_block_bytes(_block_states(key_h, counter, nonce_h))[0]
        if not np.array_equal(got, hex_to_block(ks_h)):
            return False
    for key_h, counter, nonce_h, pt_h, ct_h, _src in CIPHER_VECTORS:
        key, nonce = bytes(hex_to_block(key_h)), bytes(hex_to_block(nonce_h))
        pt, ct = hex_to_block(pt_h), hex_to_block(ct_h)
        if not np.array_equal(chacha20_encrypt(pt, key, counter, nonce), ct):
            return False
        if not np.array_equal(chacha20_encrypt(ct, key, counter, nonce), pt):
            return False
    return True


def run_kat_chacha(
    impl_cls,
    direction: str,
    protected: bool,
    config: NeuralConfig,
    c_parameters=(1.0, 0.5),
) -> tuple[bool, int]:
    """Official KAT in one direction. Returns (passed, n_vectors_checked).

    Block vectors: model(state) must equal the official keystream block
    (identical in both directions — keystream-generation identity).
    Cipher vector: pt XOR model-keystream == ct (Encryption) resp.
    ct XOR model-keystream == pt (Decryption).
    """
    checked = 0
    for c_parameter in c_parameters:
        cfg = NeuralConfig(
            dtype=config.dtype, device=config.device, c_parameter=c_parameter, epsilon=config.epsilon
        )
        model = impl_cls(
            bytes(_EQUIV_KEY), direction=direction, config=cfg, protected=protected
        ).eval()

        states = np.concatenate(
            [_block_states(k, ctr, n) for k, ctr, n, _ks, _s in BLOCK_VECTORS]
        )
        expect = np.stack([hex_to_block(ks) for _k, _c, _n, ks, _s in BLOCK_VECTORS])
        try:
            got = _forward_state_blocks(model, states, cfg)
        except ValueError:  # non-boolean output == bit-exactness violated
            return False, checked
        if not np.array_equal(got, expect):
            return False, checked
        checked += len(BLOCK_VECTORS)

        for key_h, counter, nonce_h, pt_h, ct_h, _src in CIPHER_VECTORS:
            pt, ct = hex_to_block(pt_h), hex_to_block(ct_h)
            n_blocks = -(-len(pt) // 64)
            model.set_key(bytes(hex_to_block(key_h)))  # exercise the re-key path
            try:
                ks = _forward_state_blocks(
                    model, _block_states(key_h, counter, nonce_h, n_blocks), cfg
                ).reshape(-1)[: len(pt)]
            except ValueError:
                return False, checked
            src, expect_msg = (pt, ct) if direction == "Encryption" else (ct, pt)
            if not np.array_equal(src ^ ks, expect_msg):
                return False, checked
            checked += 1
    return True, checked


def run_random_equivalence_chacha(
    impl_cls,
    direction: str,
    protected: bool,
    config: NeuralConfig,
    n_samples: int = DEFAULT_EQUIV_SAMPLES,
    seed: int = DEFAULT_SEED,
    batch_size: int = 2048,
) -> bool:
    """golden(numpy, exact) vs neural block function on N random states, bit-exact.

    Random 512-bit states exercise every carry chain of the ripple-carry
    adders across all 20 rounds — a strictly harder input distribution than
    real (structured) initial states. Half way through, `set_key` re-keying is
    exercised for interface parity (the model input carries the state, so the
    key buffer does not alter the block function).
    """
    rng = np.random.default_rng(seed)
    model = impl_cls(bytes(_EQUIV_KEY), direction=direction, config=config, protected=protected).eval()
    random_key = rng.integers(0, 256, 32, dtype=np.uint8)
    n_half = n_samples // 2
    for key, n in ((_EQUIV_KEY, n_half), (random_key, n_samples - n_half)):
        model.set_key(bytes(key))
        states = rng.integers(0, 256, (n, 64), dtype=np.uint8)
        expect = chacha20_block_bytes(states)
        try:
            got = _forward_state_blocks(model, states, config, batch_size=batch_size)
        except ValueError:
            return False
        if not np.array_equal(got, expect):
            return False
    return True


def gate_chacha(
    implementation: str,
    direction: str,
    protected: bool,
    config: Optional[NeuralConfig] = None,
    samples: int = DEFAULT_EQUIV_SAMPLES,
    seed: int = DEFAULT_SEED,
    verbose: bool = False,
    allow_small_samples: bool = False,
) -> dict:
    """Full correctness gate for one ChaCha20 configuration.

    Returns the `correctness` block of the result schema:
    {"kat_passed", "equiv_passed", "vectors", "equiv_samples"}.
    """
    if not allow_small_samples and samples < DEFAULT_EQUIV_SAMPLES:
        raise ValueError(f"equivalence gate requires N >= {DEFAULT_EQUIV_SAMPLES} (got {samples})")
    config = config if config is not None else NeuralConfig()
    impl_cls = get_implementations("chacha")[implementation]

    assert check_golden_kat_chacha(), "golden ChaCha20 oracle fails official KAT — fix golden first"
    kat_passed, n_vec = run_kat_chacha(impl_cls, direction, protected, config)
    equiv_passed = kat_passed and run_random_equivalence_chacha(
        impl_cls, direction, protected, config, n_samples=samples, seed=seed
    )
    if verbose:
        tag = (
            f"ChaCha20 {implementation:8s} {direction:10s} "
            f"{'protected' if protected else 'plain':9s} {config.precision_tag}"
        )
        print(
            f"  {tag}: KAT[{n_vec} checks] {'PASS' if kat_passed else 'FAIL'} | "
            f"equiv[N={samples}] {'PASS' if equiv_passed else 'FAIL'}"
        )
    return {
        "kat_passed": bool(kat_passed),
        "equiv_passed": bool(equiv_passed),
        "vectors": VECTORS_ID,
        "equiv_samples": samples,
    }


def run_cli_gates(args, config: NeuralConfig) -> bool:
    """CLI loop for `--cipher chacha`: implementations x directions, unprotected
    only (ChaCha20 is the ARX contrast case)."""
    impls = get_implementations("chacha")
    names = [args.implementation] if args.implementation else list(impls)
    directions = [args.direction] if args.direction else ["Encryption", "Decryption"]
    ok = True
    for name in names:
        if name not in impls:
            continue  # e.g. --cipher all --implementation TTables (AES-only)
        for direction in directions:
            res = gate_chacha(
                name, direction, False, config, samples=args.samples, seed=args.seed, verbose=True
            )
            ok &= res["kat_passed"] and res["equiv_passed"]
    return ok
