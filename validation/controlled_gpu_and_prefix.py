# SPDX-License-Identifier: GPL-3.0-or-later
"""Controlled GPU table-lookup AES-128 and parallel-prefix corner-ReLU ChaCha20.

Reproduces correctness verification for:
  - Section VI-E: Same-framework PyTorch/CUDA table-lookup + XOR AES-128 control
  - Table VIII: Bit-exact Brent-Kung (depth 890), Sklansky (depth 647), and
    generate/propagate ripple-carry (depth 2,672) corner-ReLU ChaCha20
"""

from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmarks.harness import benchmark_key, throughput_block
from neural_ciphers.core.encoding import bits_to_blocks, blocks_to_bits, hex_to_block
from neural_ciphers.golden.aes import SBOX as AES_SBOX, aes128_encrypt_blocks
from neural_ciphers.golden.chacha import chacha20_block_bytes
from neural_ciphers.keyschedule.aes import aes128_round_keys
from neural_ciphers.keyschedule.chacha import chacha20_state_words, state_words_to_bytes
from neural_ciphers.testvectors.aes import KAT_VECTORS as AES_KAT
from neural_ciphers.testvectors.chacha import BLOCK_VECTORS as CHACHA_KAT


def _xtime(a: int) -> int:
    return ((a << 1) ^ 0x1B) & 0xFF if (a & 0x80) else (a << 1) & 0xFF


def _build_aes_tables():
    sbox = np.array(AES_SBOX, dtype=np.uint8)
    mul2 = np.array([_xtime(int(s)) for s in sbox], dtype=np.uint8)
    mul3 = np.bitwise_xor(mul2, sbox)
    t0, t1, t2, t3 = [np.zeros(256, dtype=np.int64) for _ in range(4)]
    for i in range(256):
        s, m2, m3 = int(sbox[i]), int(mul2[i]), int(mul3[i])
        t0[i] = (m2 << 24) | (s << 16) | (s << 8) | m3
        t1[i] = (m3 << 24) | (m2 << 16) | (s << 8) | s
        t2[i] = (s << 24) | (m3 << 16) | (m2 << 8) | s
        t3[i] = (s << 24) | (s << 16) | (m3 << 8) | m2
    return sbox, t0, t1, t2, t3


class NativeTensorAES128(nn.Module):
    def __init__(self, key: bytes, word_dtype: torch.dtype = torch.int64):
        super().__init__()
        sbox, t0, t1, t2, t3 = _build_aes_tables()
        # int32 holds the same 32-bit words in two's complement; every byte is
        # extracted with (w >> k) & 0xFF, so the sign extension never reaches it.
        np_dtype = np.int32 if word_dtype == torch.int32 else np.int64
        self.register_buffer("sbox", torch.tensor(sbox.astype(np_dtype)))
        for name, arr in (("t0", t0), ("t1", t1), ("t2", t2), ("t3", t3)):
            self.register_buffer(name, torch.tensor(arr.astype(np_dtype)))
        rks = np.asarray(aes128_round_keys(key), dtype=np.uint8).reshape(11, 4, 4)
        rk_w = (
            (rks[:, :, 0].astype(np.int64) << 24)
            | (rks[:, :, 1].astype(np.int64) << 16)
            | (rks[:, :, 2].astype(np.int64) << 8)
            | rks[:, :, 3].astype(np.int64)
        )
        self.register_buffer("rk", torch.tensor(rk_w.astype(np_dtype)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = ((x[:, 0] << 24) | (x[:, 1] << 16) | (x[:, 2] << 8) | x[:, 3]) ^ self.rk[0, 0]
        s1 = ((x[:, 4] << 24) | (x[:, 5] << 16) | (x[:, 6] << 8) | x[:, 7]) ^ self.rk[0, 1]
        s2 = ((x[:, 8] << 24) | (x[:, 9] << 16) | (x[:, 10] << 8) | x[:, 11]) ^ self.rk[0, 2]
        s3 = ((x[:, 12] << 24) | (x[:, 13] << 16) | (x[:, 14] << 8) | x[:, 15]) ^ self.rk[0, 3]
        for r in range(1, 10):
            n0 = self.t0[(s0 >> 24) & 0xFF] ^ self.t1[(s1 >> 16) & 0xFF] ^ self.t2[(s2 >> 8) & 0xFF] ^ self.t3[s3 & 0xFF] ^ self.rk[r, 0]
            n1 = self.t0[(s1 >> 24) & 0xFF] ^ self.t1[(s2 >> 16) & 0xFF] ^ self.t2[(s3 >> 8) & 0xFF] ^ self.t3[s0 & 0xFF] ^ self.rk[r, 1]
            n2 = self.t0[(s2 >> 24) & 0xFF] ^ self.t1[(s3 >> 16) & 0xFF] ^ self.t2[(s0 >> 8) & 0xFF] ^ self.t3[s1 & 0xFF] ^ self.rk[r, 2]
            n3 = self.t0[(s3 >> 24) & 0xFF] ^ self.t1[(s0 >> 16) & 0xFF] ^ self.t2[(s1 >> 8) & 0xFF] ^ self.t3[s2 & 0xFF] ^ self.rk[r, 3]
            s0, s1, s2, s3 = n0, n1, n2, n3
        f0 = ((self.sbox[(s0 >> 24) & 0xFF] << 24) | (self.sbox[(s1 >> 16) & 0xFF] << 16) | (self.sbox[(s2 >> 8) & 0xFF] << 8) | self.sbox[s3 & 0xFF]) ^ self.rk[10, 0]
        f1 = ((self.sbox[(s1 >> 24) & 0xFF] << 24) | (self.sbox[(s2 >> 16) & 0xFF] << 16) | (self.sbox[(s3 >> 8) & 0xFF] << 8) | self.sbox[s0 & 0xFF]) ^ self.rk[10, 1]
        f2 = ((self.sbox[(s2 >> 24) & 0xFF] << 24) | (self.sbox[(s3 >> 16) & 0xFF] << 16) | (self.sbox[(s0 >> 8) & 0xFF] << 8) | self.sbox[s1 & 0xFF]) ^ self.rk[10, 2]
        f3 = ((self.sbox[(s3 >> 24) & 0xFF] << 24) | (self.sbox[(s0 >> 16) & 0xFF] << 16) | (self.sbox[(s1 >> 8) & 0xFF] << 8) | self.sbox[s2 & 0xFF]) ^ self.rk[10, 3]
        return torch.stack([
            (f0 >> 24) & 0xFF, (f0 >> 16) & 0xFF, (f0 >> 8) & 0xFF, f0 & 0xFF,
            (f1 >> 24) & 0xFF, (f1 >> 16) & 0xFF, (f1 >> 8) & 0xFF, f1 & 0xFF,
            (f2 >> 24) & 0xFF, (f2 >> 16) & 0xFF, (f2 >> 8) & 0xFF, f2 & 0xFF,
            (f3 >> 24) & 0xFF, (f3 >> 16) & 0xFF, (f3 >> 8) & 0xFF, f3 & 0xFF,
        ], dim=1)


class PrefixAdder32(nn.Module):
    """Bit-exact corner-ReLU 32-bit adder: Sklansky (ReLU depth 7), Brent-Kung
    (depth 10), or ripple-carry (depth 32) as the same-style control.

    All three share one code path (generate/propagate vectors updated stage by
    stage), so a timing difference between them reflects the carry network and
    not the way the adder is written.
    """

    def __init__(self, adder_type: str):
        super().__init__()
        stages = []
        if adder_type == "sklansky":
            for s in range(5):
                span = 1 << s
                lo_idx, g_mask, p_mask = list(range(31)), [False] * 31, [False] * 31
                for i in range(31):
                    if (i & span) != 0:
                        lo_idx[i] = (i & ~(span - 1)) - 1
                        g_mask[i] = True
                        if i >= (span << 1):
                            p_mask[i] = True
                stages.append((lo_idx, g_mask, p_mask))
        elif adder_type == "brent_kung":
            raw = [
                ([(i, i - 1) for i in range(1, 31, 2)], {i for i in range(3, 31, 2)}),
                ([(i, i - 2) for i in range(3, 31, 4)], {i for i in range(7, 31, 4)}),
                ([(i, i - 4) for i in range(7, 31, 8)], {i for i in range(15, 31, 8)}),
                ([(15, 7)], set()),
                ([(23, 15)], set()),
                ([(11, 7), (19, 15), (27, 23)], set()),
                ([(5, 3), (9, 7), (13, 11), (17, 15), (21, 19), (25, 23), (29, 27)], set()),
                ([(i, i - 1) for i in range(2, 31, 2)], set()),
            ]
            for pairs, blacks in raw:
                lo_idx, g_mask, p_mask = list(range(31)), [False] * 31, [False] * 31
                for hi, lo in pairs:
                    lo_idx[hi] = lo
                    g_mask[hi] = True
                    if hi in blacks:
                        p_mask[hi] = True
                stages.append((lo_idx, g_mask, p_mask))
        elif adder_type == "ripple":
            # c_{i+1} = g_i + p_i * c_i, one bit position per stage (30 stages).
            for i in range(1, 31):
                lo_idx, g_mask, p_mask = list(range(31)), [False] * 31, [False] * 31
                lo_idx[i] = i - 1
                g_mask[i] = True
                stages.append((lo_idx, g_mask, p_mask))
        else:
            raise ValueError(adder_type)
        self.relu_depth = len(stages) + 2  # (p, g) level + stages + sum XOR
        # ReLU units of one 32-bit addition: XOR2(a,b) on 32 bits, g on 31 bits,
        # one AND per marked position per stage, XOR2(p, carry) on 31 bits.
        self.corners = 64 + 31 + sum(sum(g) + sum(p) for _, g, p in stages) + 62
        self.num_stages = len(stages)
        self.has_p = [any(p_mask) for _, _, p_mask in stages]
        for si, (lo_idx, g_mask, p_mask) in enumerate(stages):
            self.register_buffer(f"lo_{si}", torch.tensor(lo_idx, dtype=torch.long))
            self.register_buffer(f"gm_{si}", torch.tensor(g_mask, dtype=torch.bool))
            self.register_buffer(f"pm_{si}", torch.tensor(p_mask, dtype=torch.bool))

    @staticmethod
    def _xor2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return F.relu(a - b) + F.relu(b - a)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        p = self._xor2(a, b)
        G = F.relu(a[..., :31] + b[..., :31] - 1.0)
        P = p[..., :31]
        for si in range(self.num_stages):
            lo, gm = getattr(self, f"lo_{si}"), getattr(self, f"gm_{si}")
            G_next = torch.where(gm, G + F.relu(P + G.index_select(-1, lo) - 1.0), G)
            if self.has_p[si]:
                pm = getattr(self, f"pm_{si}")
                P = torch.where(pm, F.relu(P + P.index_select(-1, lo) - 1.0), P)
            G = G_next
        return torch.cat([p[..., :1], self._xor2(p[..., 1:], G)], dim=-1)


class PrefixChaCha20(nn.Module):
    def __init__(self, adder_type: str):
        super().__init__()
        self.add32 = PrefixAdder32(adder_type)
        # 20 rounds x (4 additions + 4 XOR levels) + feed-forward addition.
        self.relu_depth = 20 * (4 * self.add32.relu_depth + 4) + self.add32.relu_depth
        # 336 word additions and 320 word XORs (2 ReLU units per XOR bit).
        self.corners = 336 * self.add32.corners + 320 * 64
        self.register_buffer("diag_b", torch.tensor([5, 6, 7, 4], dtype=torch.long))
        self.register_buffer("diag_c", torch.tensor([10, 11, 8, 9], dtype=torch.long))
        self.register_buffer("diag_d", torch.tensor([15, 12, 13, 14], dtype=torch.long))
        self.register_buffer("inv_b", torch.tensor([3, 0, 1, 2], dtype=torch.long))
        self.register_buffer("inv_c", torch.tensor([2, 3, 0, 1], dtype=torch.long))
        self.register_buffer("inv_d", torch.tensor([1, 2, 3, 0], dtype=torch.long))

    @staticmethod
    def _xor2(a, b):
        return F.relu(a - b) + F.relu(b - a)

    def _qr(self, a, b, c, d):
        a = self.add32(a, b); d = torch.roll(self._xor2(d, a), 16, dims=-1)
        c = self.add32(c, d); b = torch.roll(self._xor2(b, c), 12, dims=-1)
        a = self.add32(a, b); d = torch.roll(self._xor2(d, a), 8, dims=-1)
        c = self.add32(c, d); b = torch.roll(self._xor2(b, c), 7, dims=-1)
        return a, b, c, d

    def forward(self, state_bits: torch.Tensor) -> torch.Tensor:
        B = state_bits.shape[0]
        w_init = state_bits.view(B, 16, 4, 8).flip(-1).reshape(B, 16, 32)
        w = w_init
        for _ in range(10):
            a, b, c, d = self._qr(w[:, 0:4], w[:, 4:8], w[:, 8:12], w[:, 12:16])
            w = torch.cat([a, b, c, d], dim=1)
            a, b, c, d = self._qr(w[:, 0:4], w.index_select(1, self.diag_b), w.index_select(1, self.diag_c), w.index_select(1, self.diag_d))
            w = torch.cat([a, b.index_select(1, self.inv_b), c.index_select(1, self.inv_c), d.index_select(1, self.inv_d)], dim=1)
        return self.add32(w, w_init).view(B, 16, 4, 8).flip(-1).reshape(B, 512)


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    rng = np.random.default_rng(42)

    # 1. Verify NativeTensorAES128
    for k_h, pt_h, ct_h, _ in AES_KAT:
        m = NativeTensorAES128(bytes(hex_to_block(k_h))).to(device).eval()
        got = m(torch.tensor(hex_to_block(pt_h)[None, :].astype(np.int64), device=device)).cpu().numpy().astype(np.uint8)[0]
        assert np.array_equal(got, hex_to_block(ct_h))
    aes_key = benchmark_key("aes")
    aes_m = NativeTensorAES128(aes_key).to(device).eval()
    rnd = rng.integers(0, 256, (10_000, 16), dtype=np.uint8)
    with torch.inference_mode():
        got = aes_m(torch.tensor(rnd.astype(np.int64), device=device)).cpu().numpy().astype(np.uint8)
    assert np.array_equal(got, aes128_encrypt_blocks(rnd, aes_key))
    print(f"[PASS] NativeTensorAES128 ({device}): FIPS-197 KAT + N=10,000")

    # 2. Verify Sklansky and Brent-Kung PrefixChaCha20
    st_rnd = rng.integers(0, 256, (10_000, 64), dtype=np.uint8)
    exp_ks = chacha20_block_bytes(st_rnd)
    for adder in ("sklansky", "brent_kung", "ripple"):
        m = PrefixChaCha20(adder).to(device).eval()
        for key_h, counter, nonce_h, ks_h, _ in CHACHA_KAT:
            words = chacha20_state_words(bytes(hex_to_block(key_h)), counter, bytes(hex_to_block(nonce_h)))
            st_bits = torch.tensor(blocks_to_bits(state_words_to_bytes(words)[None, :]), dtype=dtype, device=device)
            with torch.inference_mode():
                ob = m(st_bits).cpu().numpy()
            assert np.isin(ob, (0.0, 1.0)).all()
            assert np.array_equal(bits_to_blocks(ob.astype(np.uint8))[0], hex_to_block(ks_h))
        got_list = []
        with torch.inference_mode():
            for i in range(0, 10_000, 1000):
                ob = m(torch.tensor(blocks_to_bits(st_rnd[i:i + 1000]), dtype=dtype, device=device)).cpu().numpy()
                assert np.isin(ob, (0.0, 1.0)).all()
                got_list.append(bits_to_blocks(ob.astype(np.uint8)))
        assert np.array_equal(np.concatenate(got_list), exp_ks)
        print(f"[PASS] PrefixChaCha20 ({adder}, {device}, {dtype}): RFC-8439 KAT + N=10,000 "
              f"(ReLU depth {m.relu_depth}, corners {m.corners})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
