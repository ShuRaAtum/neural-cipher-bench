# SPDX-License-Identifier: GPL-3.0-or-later
"""Opt-in read-out-fused execution variants built on the shared corner-ReLU core.

Horizontal read-out fusion: wherever several linear read-outs consume the SAME
corner activation tensor, their weight matrices are concatenated into one GEMM
so the (large) activation is read once instead of N times — the network is
memory-bound, so traffic, not MACs, is the cost. The math is the concatenation
of linear maps: outputs are bit-identical by construction, and complexity
(params / depth_relu / corners) is unchanged — the fused buffer is
an execution artifact, not a new parameter (complexity_report still counts the
original per-table buffers, which are kept).

OPT-IN CONTRACT — the frozen refs in aes/aria/sm4/camellia/chacha.py stay the
canonical default; nothing changes for a platform that does not use this
module. Any benchmark runner adopting a fused class must:
  1. pass it via their runner (e.g. `run_platform(impl_overrides=...)`),
  2. re-run `verify_fused` ON THEIR STACK (N >= 10^4 bit-exact vs the ref)
     before any timing — a fused class is never measured un-gated,
  3. record the adoption in the result's `tooling.compile` label.

Portability caveat: FusedNeuralARIA / FusedNeuralCamellia select per-byte
read-out slices with advanced indexing (gather). Export stacks (CoreML/ANE,
CMSIS-NN, some ONNX backends) may not support gather well or may serialize it
slowly — verify on your artifact before adopting; the AES fusions use only
slicing/concat and are export-friendly.

SM4 has a single read-out per corner expansion (nothing to fuse); ChaCha has
no table read-outs at all. Both run the plain frozen ref everywhere.

First adopter: nvidia (RTX 4080, fp16 + torch.compile) — +48..90% at the
per-cipher peak batch vs the unfused refs.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from neural_ciphers.ciphers.aes import NeuralAES, TTablesNeuralAES
from neural_ciphers.ciphers.aria import NeuralARIA
from neural_ciphers.ciphers.camellia import NeuralCamellia

# FIPS-197 example key — same fixed key the harness benchmarks with; used only
# by verify_fused (any key works: the fusion is key-independent).
_VERIFY_KEY = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")


# --------------------------------------------------------------------- AES
class _FusedAESDiffuseMixin:
    """Fuses the MixColumns read-outs sharing one corner expansion:
    Encryption M2|M3 (2x), Decryption M14|M11|M13|M9 (4x)."""

    def _init_linear_readouts(self) -> None:
        super()._init_linear_readouts()
        with torch.no_grad():
            if self.direction == "Encryption":
                self.register_buffer(
                    "fused_mc", torch.cat((self.m2w_s, self.m3w_s), dim=0)
                )
            else:
                self.register_buffer(
                    "fused_mc",
                    torch.cat((self.m14w_s, self.m11w_s, self.m13w_s, self.m9w_s), dim=0),
                )

    def diffuse(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        all_corners = F.relu(F.linear(state, self.byte_op_w, self.byte_op_b))
        mc = F.linear(all_corners, self.fused_mc)
        if not inverse:
            M2, M3 = mc[..., 0:8], mc[..., 8:16]
            X = torch.stack(
                (
                    M2,
                    torch.cat((M3[:, 1:], M3[:, :1]), dim=1),
                    torch.cat((state[:, 2:], state[:, :2]), dim=1),
                    torch.cat((state[:, 3:], state[:, :3]), dim=1),
                ),
                dim=-1,
            )
        else:
            M14, M11, M13, M9 = (
                mc[..., 0:8], mc[..., 8:16], mc[..., 16:24], mc[..., 24:32]
            )
            X = torch.stack(
                (
                    M14,
                    torch.cat((M11[:, 1:], M11[:, :1]), dim=1),
                    torch.cat((M13[:, 2:], M13[:, :2]), dim=1),
                    torch.cat((M9[:, 3:], M9[:, :3]), dim=1),
                ),
                dim=-1,
            )
        return self.xor4(X)


class FusedNeuralAES(_FusedAESDiffuseMixin, NeuralAES):
    """Natural AES with fused MixColumns read-outs."""


class FusedTTablesNeuralAES(_FusedAESDiffuseMixin, TTablesNeuralAES):
    """T-table AES: encryption fuses the M2|M3|SB read-outs of the fused round;
    decryption uses the (fused) natural inverse path via the mixin."""

    def _init_linear_readouts(self) -> None:
        super()._init_linear_readouts()
        if self.direction == "Encryption":
            with torch.no_grad():
                self.register_buffer(
                    "fused_readout",
                    torch.cat((self.m2w_s, self.m3w_s, self.sbw_s), dim=0),
                )

    def sub_bytes_diffuse(self, state: torch.Tensor) -> torch.Tensor:
        all_corners = F.relu(F.linear(state, self.byte_op_w, self.byte_op_b))
        out = F.linear(all_corners, self.fused_readout)
        M2, M3, SB = out[..., 0:8], out[..., 8:16], out[..., 16:24]
        X = torch.stack(
            (
                M2,
                torch.cat((M3[:, 1:], M3[:, :1]), dim=1),
                torch.cat((SB[:, 2:], SB[:, :2]), dim=1),
                torch.cat((SB[:, 3:], SB[:, :3]), dim=1),
            ),
            dim=-1,
        )
        return self.xor4(X)


# --------------------------------------------------------------------- ARIA
class FusedNeuralARIA(NeuralARIA):
    """SL1/SL2 as ONE wide read-out GEMM + per-byte slice gather.

    Ref: 4 strided GEMMs `all_corners[:, t::4] @ sbXw`. Fused: one contiguous
    (256 -> 32) GEMM computing all four S-box read-outs for every byte, then a
    precomputed index selects, per byte position, the 8 outputs of the S-box
    that position actually uses (SL1: S1 S2 S3 S4 repeating; SL2 shifted by 2).
    Extra dense MACs, identical outputs — traffic beats MACs here.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        with torch.no_grad():
            self.register_buffer(
                "fused_sl",
                torch.cat((self.sb1w_s, self.sb2w_s, self.sb3w_s, self.sb4w_s), dim=0),
            )
        base = torch.arange(8, device=self.fused_sl.device)
        byte = torch.arange(16, device=self.fused_sl.device)
        self.register_buffer("_sl1_idx", (byte % 4)[:, None] * 8 + base[None, :])
        self.register_buffer("_sl2_idx", ((byte + 2) % 4)[:, None] * 8 + base[None, :])
        self.register_buffer("_byte_ar", byte[:, None])

    def sub_bytes(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        all_corners = F.relu(F.linear(state, self.byte_op_w, self.byte_op_b))
        wide = F.linear(all_corners, self.fused_sl)          # (batch, 16, 32)
        idx = self._sl2_idx if inverse else self._sl1_idx
        return wide[:, self._byte_ar, idx]                   # (batch, 16, 8)


# ----------------------------------------------------------------- Camellia
class FusedNeuralCamellia(NeuralCamellia):
    """S layer as ONE wide read-out GEMM + per-byte slice gather.

    Ref: 4 pair-GEMMs (s1..s4 on byte pairs) + a cat into RFC order. Fused: one
    (256 -> 32) GEMM; output byte k = input byte k through S-box
    [s1 s2 s3 s4 s2 s3 s4 s1][k], selected by a precomputed index (the cat
    disappears into the gather).
    """

    _SBOX_OF_BYTE = [0, 1, 2, 3, 1, 2, 3, 0]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        with torch.no_grad():
            self.register_buffer(
                "fused_s", torch.cat((self.s1w, self.s2w, self.s3w, self.s4w), dim=0)
            )
        base = torch.arange(8, device=self.fused_s.device)
        sbox = torch.tensor(self._SBOX_OF_BYTE, device=self.fused_s.device)
        self.register_buffer("_s_idx", sbox[:, None] * 8 + base[None, :])
        self.register_buffer("_byte_ar", torch.arange(8, device=self.fused_s.device)[:, None])

    def sub_bytes(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        oh = F.relu(F.linear(state.view(-1, 8, 8), self.byte_op_w, self.byte_op_b))
        wide = F.linear(oh, self.fused_s)                    # (batch, 8, 32)
        return wide[:, self._byte_ar, self._s_idx].reshape(-1, 64)


# ------------------------------------------------------------------ registry
# cipher tag -> {implementation name -> fused platform class}. Implementation
# names stay the ref names: the fused class computes the identical network.
FUSED_IMPLEMENTATIONS = {
    "aes": {"Natural": FusedNeuralAES, "TTables": FusedTTablesNeuralAES},
    "aria": {"Natural": FusedNeuralARIA},
    "camellia": {"Natural": FusedNeuralCamellia},
}


def verify_fused(cipher: str, impl_name: str, direction: str, config,
                 samples: int = 10_000, seed: int = 42, protected: bool = False) -> None:
    """Bit-exact self-gate of the fused variant against the canonical reference.
    Raises on any mismatch — adopters must call this on their stack before
    timing, once per (direction, protected) combination they measure."""
    from neural_ciphers.ciphers import get_implementations

    ref_cls = get_implementations(cipher)[impl_name]
    fused_cls = FUSED_IMPLEMENTATIONS[cipher][impl_name]
    ref = ref_cls(_VERIFY_KEY, direction=direction, config=config, protected=protected).eval()
    fused = fused_cls(_VERIFY_KEY, direction=direction, config=config, protected=protected).eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randint(0, 2, (samples, ref.block_bits), generator=g).to(
        device=config.device, dtype=config.dtype
    )
    with torch.inference_mode():
        if not torch.equal(ref(x), fused(x)):
            raise RuntimeError(
                f"fused {cipher}/{impl_name}/{direction} is NOT bit-exact vs ref"
            )
