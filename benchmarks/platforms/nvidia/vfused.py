# SPDX-License-Identifier: GPL-3.0-or-later
"""Vertical-fusion kernel for the RTX 4080 (Triton).

A corner stage followed by its read-out is, in the networks as constructed and
in the read-out-fused variants of `neural_ciphers.ciphers.fused`, a chain of two
matrix products:

    all_corners = relu(linear(state, byte_op_w, byte_op_b))   # (M, 256) one-hot
    out         = linear(all_corners, W_readout)              # (M, N_out)

`torch.compile` writes the (M, 256) one-hot activations to device memory between
the two products. The kernel below computes the corner affine map, the ReLU, and
the read-out product in one Triton kernel, so the one-hot activations stay in
registers and shared memory and are never written to device memory. Only the
state (M, 8) is read and the read-out (M, N_out) is written.

What the kernel does and does not change:
  * The corner activations are still computed at run time, by `tl.maximum(acc, 0)`
    on the corner pre-activations. Only where they are held changes.
  * The one-hot activations are multiplied densely by the read-out matrix. There
    is no value-indexed lookup or gather of them, no native bit operation, and no
    identity that skips the ReLU. The arithmetic is the same dense
    relu(Wc x + bc) @ Wr, so the parameters, ReLU depth, and corner count of the
    network are unchanged. ARIA and Camellia keep the fixed index selection that
    follows their wide read-out in `fused.py`.
  * XOR, AND, and OR corner stages (key addition, XOR4 trees, Camellia FL) are
    left to the compiled network.

The classes below are the models timed in the RTX 4080 main sweep for the S-box
ciphers (compile label `torch.compile:max-autotune+vfused-kernel`). They need a
CUDA device, Triton, and a PyTorch with `torch.library.custom_op` (2.4 or
later). `verify_vfused` compares a vertically fused model with the network as
constructed on 10^4 random inputs; `diagnostics/verify_batches.py` compares the
compiled model with the NumPy oracle at every batch size of the sweep.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from neural_ciphers.ciphers.fused import (
    FusedNeuralAES,
    FusedTTablesNeuralAES,
    FusedNeuralARIA,
    FusedNeuralCamellia,
)
from neural_ciphers.ciphers.sm4 import NeuralSM4


# --------------------------------------------------------------- triton kernel
def _configs():
    # The (BM, 256) fp32 accumulator is held in shared memory between the two
    # products. BM=128 (128 KB) exceeds the 100 KB shared-memory limit of the
    # RTX 4080, so BM is capped at 64.
    cfgs = []
    for bm in (16, 32, 64):
        for w in (2, 4, 8):
            for st in (2, 3):
                cfgs.append(triton.Config({"BM": bm}, num_warps=w, num_stages=st))
    return cfgs


@triton.autotune(configs=_configs(), key=["M", "HID", "NOUT"])
@triton.jit
def _fused_corner_readout_kernel(
    x_ptr, wc_ptr, bc_ptr, wr_ptr, out_ptr,
    M,
    KPAD: tl.constexpr,      # padded corner fan-in (>=16 for tl.dot); real cols zero-padded
    HID: tl.constexpr,       # corner count (256)
    NOUT: tl.constexpr,      # real read-out width
    NPAD: tl.constexpr,      # NOUT padded up to a multiple of 16
    BM: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    m_mask = rm < M

    # ---- load state tile (BM, KPAD); columns >= real KIN are zero in wc too ----
    kk = tl.arange(0, KPAD)
    x = tl.load(x_ptr + rm[:, None] * KPAD + kk[None, :],
                mask=m_mask[:, None], other=0.0).to(tl.float16)          # (BM, KPAD)

    # ---- corner affine: acc = x @ Wc^T ; Wc^T passed as (KPAD, HID) ----
    hcol = tl.arange(0, HID)
    wc = tl.load(wc_ptr + kk[:, None] * HID + hcol[None, :]).to(tl.float16)   # (KPAD, HID)
    acc = tl.dot(x, wc, out_dtype=tl.float32)                            # (BM, HID)
    bc = tl.load(bc_ptr + hcol).to(tl.float32)                          # (HID,)
    acc += bc[None, :]

    # ---- ReLU: the corner one-hot is held in registers, not in device memory ----
    hh = tl.maximum(acc, 0.0).to(tl.float16)                            # (BM, HID) in {0,1}

    # ---- read-out GEMM: out = hh @ Wr^T ; Wr^T passed as (HID, NPAD) ----
    ncol = tl.arange(0, NPAD)
    wr = tl.load(wr_ptr + hcol[:, None] * NPAD + ncol[None, :]).to(tl.float16)  # (HID, NPAD)
    out = tl.dot(hh, wr, out_dtype=tl.float32)                          # (BM, NPAD)

    tl.store(out_ptr + rm[:, None] * NOUT + ncol[None, :], out.to(tl.float16),
             mask=m_mask[:, None] & (ncol[None, :] < NOUT))


# ------------------------------------------------------ custom op (compile-safe)
@torch.library.custom_op("nvopt::fused_corner_readout", mutates_args=())
def fused_corner_readout(x: torch.Tensor, wc_t: torch.Tensor, bc: torch.Tensor,
                         wr_t: torch.Tensor, nout: int) -> torch.Tensor:
    """x (M,KPAD) fp16, wc_t (KPAD,HID), bc (HID,), wr_t (HID,NPAD) -> out (M,NOUT).

    Computes out = relu(x @ wc_t + bc) @ wr_t[:, :NOUT]; the one-hot activations
    stay in registers and shared memory. The compiler treats the operator as
    opaque (register_fake below)."""
    M = x.shape[0]
    HID = wc_t.shape[1]
    NPAD = wr_t.shape[1]
    out = torch.empty((M, nout), device=x.device, dtype=torch.float16)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]),)
    _fused_corner_readout_kernel[grid](x, wc_t, bc, wr_t, out, M,
                                       KPAD=x.shape[1], HID=HID, NOUT=nout, NPAD=NPAD)
    return out


@fused_corner_readout.register_fake
def _(x, wc_t, bc, wr_t, nout):
    return x.new_empty((x.shape[0], nout), dtype=torch.float16)


# ------------------------------------------------------------- weight packing
def _pack_corner(byte_op_w: torch.Tensor, byte_op_b: torch.Tensor):
    """byte_op_w (HID,KIN) -> wc_t (KPAD,HID), KPAD=roundup(KIN,16)>=16; bc (HID,)."""
    HID, KIN = byte_op_w.shape
    KPAD = max(16, (KIN + 15) // 16 * 16)
    wc_t = torch.zeros((KPAD, HID), device=byte_op_w.device, dtype=torch.float16)
    wc_t[:KIN] = byte_op_w.t().to(torch.float16)
    return wc_t.contiguous(), byte_op_b.to(torch.float16).contiguous()


def _pack_readout(w_readout: torch.Tensor):
    """(NOUT,HID) -> (wr_t (HID,NPAD) NPAD=roundup(NOUT,16), NOUT)."""
    NOUT, HID = w_readout.shape
    NPAD = (NOUT + 15) // 16 * 16
    wr_t = torch.zeros((HID, NPAD), device=w_readout.device, dtype=torch.float16)
    wr_t[:, :NOUT] = w_readout.t().to(torch.float16)
    return wr_t.contiguous(), NOUT


class _VFusedMixin:
    """Packs the shared 256-corner byte expansion once and calls the fused kernel.

    `_vf(x2d, wr_t, nout)` computes relu(byte_op(x)) @ readout with the one-hot
    activations kept in registers and shared memory. Subclasses pack their
    read-out weights and route the S-box and MixColumns stages through `_vf`;
    XOR, AND, and OR corner stages (key addition, XOR4, FL) are left to the
    compiled network."""

    def _init_vf(self) -> None:
        with torch.no_grad():
            self._wc_t, self._bc16 = _pack_corner(self.byte_op_w, self.byte_op_b)
        self._kpad = self._wc_t.shape[0]

    def _vf(self, x2d: torch.Tensor, wr_t: torch.Tensor, nout: int) -> torch.Tensor:
        x = F.pad(x2d, (0, self._kpad - x2d.shape[-1]))
        return fused_corner_readout(x, self._wc_t, self._bc16, wr_t, nout)


# ------------------------------------------------------------------- AES
class _VFusedAESDiffuse(_VFusedMixin):
    """Shared: MixColumns read-out (fused_mc) + final/inverse SubBytes via _vf."""

    def _init_aes_vf(self) -> None:
        self._init_vf()
        with torch.no_grad():
            self._wr_mc, self._n_mc = _pack_readout(self.fused_mc)
            self._wr_sb, self._n_sb = _pack_readout(
                self.sbw_s if self.direction == "Encryption" else self.sbiw_s)

    def diffuse(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        lead = state.shape[:-1]
        mc = self._vf(state.reshape(-1, 8), self._wr_mc, self._n_mc).reshape(*lead, self._n_mc)
        if not inverse:
            M2, M3 = mc[..., 0:8], mc[..., 8:16]
            X = torch.stack((M2,
                             torch.cat((M3[:, 1:], M3[:, :1]), dim=1),
                             torch.cat((state[:, 2:], state[:, :2]), dim=1),
                             torch.cat((state[:, 3:], state[:, :3]), dim=1)), dim=-1)
        else:
            M14, M11, M13, M9 = mc[..., 0:8], mc[..., 8:16], mc[..., 16:24], mc[..., 24:32]
            X = torch.stack((M14,
                             torch.cat((M11[:, 1:], M11[:, :1]), dim=1),
                             torch.cat((M13[:, 2:], M13[:, :2]), dim=1),
                             torch.cat((M9[:, 3:], M9[:, :3]), dim=1)), dim=-1)
        return self.xor4(X)

    def sub_bytes(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        lead = state.shape[:-1]
        return self._vf(state.reshape(-1, 8), self._wr_sb, self._n_sb).reshape(*lead, self._n_sb)


class VFusedNeuralAES(_VFusedAESDiffuse, FusedNeuralAES):
    """Natural AES with vertical-fused SubBytes + MixColumns read-outs."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._init_aes_vf()


class VFusedTTablesNeuralAES(_VFusedAESDiffuse, FusedTTablesNeuralAES):
    """T-table AES: encryption fuses the M2|M3|SB read-out; decryption uses the
    vertically fused Natural inverse path of _VFusedAESDiffuse."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._init_aes_vf()
        if self.direction == "Encryption":
            with torch.no_grad():
                self._wr_fused, self._n_fused = _pack_readout(self.fused_readout)

    def sub_bytes_diffuse(self, state: torch.Tensor) -> torch.Tensor:
        lead = state.shape[:-1]
        out = self._vf(state.reshape(-1, 8), self._wr_fused, self._n_fused).reshape(*lead, self._n_fused)
        M2, M3, SB = out[..., 0:8], out[..., 8:16], out[..., 16:24]
        X = torch.stack((M2,
                         torch.cat((M3[:, 1:], M3[:, :1]), dim=1),
                         torch.cat((SB[:, 2:], SB[:, :2]), dim=1),
                         torch.cat((SB[:, 3:], SB[:, :3]), dim=1)), dim=-1)
        return self.xor4(X)


# ------------------------------------------------------------------- SM4
class VFusedNeuralSM4(_VFusedMixin, NeuralSM4):
    """SM4 tau: vertical-fused byte S-box (single read-out, 4 bytes/word/round)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._init_vf()
        with torch.no_grad():
            self._wr_sb, self._n_sb = _pack_readout(self.sbw_s)

    def sub_bytes(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        shape = state.shape
        out = self._vf(state.reshape(-1, 8), self._wr_sb, self._n_sb)
        return out.reshape(shape)


# ------------------------------------------------------------------- ARIA
class VFusedNeuralARIA(_VFusedMixin, FusedNeuralARIA):
    """ARIA SL1/SL2: vertically fused wide S-box read-out, then the fixed index
    selection of the read-out-fused network."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._init_vf()
        with torch.no_grad():
            self._wr_sl, self._n_sl = _pack_readout(self.fused_sl)   # (32, 256)

    def sub_bytes(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        wide = self._vf(state.reshape(-1, 8), self._wr_sl, self._n_sl).reshape(-1, 16, self._n_sl)
        idx = self._sl2_idx if inverse else self._sl1_idx
        return wide[:, self._byte_ar, idx]


# ----------------------------------------------------------------- Camellia
class VFusedNeuralCamellia(_VFusedMixin, FusedNeuralCamellia):
    """Camellia S layer: vertically fused wide S-box read-out, then the fixed index
    selection of the read-out-fused network."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._init_vf()
        with torch.no_grad():
            self._wr_s, self._n_s = _pack_readout(self.fused_s)      # (32, 256)

    def sub_bytes(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        wide = self._vf(state.reshape(-1, 8), self._wr_s, self._n_s).reshape(-1, 8, self._n_s)
        return wide[:, self._byte_ar, self._s_idx].reshape(-1, 64)


# ------------------------------------------------------------------ registry
VFUSED_IMPLEMENTATIONS = {
    "aes": {"Natural": VFusedNeuralAES, "TTables": VFusedTTablesNeuralAES},
    "sm4": {"Natural": VFusedNeuralSM4},
    "aria": {"Natural": VFusedNeuralARIA},
    "camellia": {"Natural": VFusedNeuralCamellia},
}


def verify_vfused(cipher: str, impl_name: str, direction: str, config,
                  samples: int = 10_000, seed: int = 42, protected: bool = False) -> None:
    """Compare the vertically fused model with the network as constructed, bit for bit."""
    from neural_ciphers.ciphers import get_implementations

    key = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
    ref_cls = get_implementations(cipher)[impl_name]
    vf_cls = VFUSED_IMPLEMENTATIONS[cipher][impl_name]
    ref = ref_cls(key, direction=direction, config=config, protected=protected).eval()
    vf = vf_cls(key, direction=direction, config=config, protected=protected).eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randint(0, 2, (samples, ref.block_bits), generator=g).to(
        device=config.device, dtype=config.dtype)
    with torch.inference_mode():
        r = ref(x)
        v = vf(x)
    if not torch.equal(r, v):
        n = int((r != v).any(-1).sum())
        raise RuntimeError(f"vfused {cipher}/{impl_name}/{direction}: NOT bit-exact "
                           f"({n}/{samples} rows differ)")
