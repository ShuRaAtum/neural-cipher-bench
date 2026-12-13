# SPDX-License-Identifier: GPL-3.0-or-later
"""Official AES-128 known-answer tests.

Sources:
  * FIPS-197 (NIST, upd1): Appendix B example and Appendix C.1 example vector.
  * NIST AESAVS: VarTxt KAT (key = 0), first 5 vectors — the exact set used by
    the reference `nn_aes.py: test_aes_testvectors`.
  * NIST AESAVS: GFSbox KAT (key = 0), all 7 vectors.

All vectors are ECB single-block, hex strings, and are exercised in BOTH
directions (encrypt: pt -> ct, decrypt: ct -> pt) by the gate runner.
"""

VECTORS_ID = "FIPS-197+AESAVS"

# (key, plaintext, ciphertext, source)
KAT_VECTORS = [
    (
        "2b7e151628aed2a6abf7158809cf4f3c",
        "3243f6a8885a308d313198a2e0370734",
        "3925841d02dc09fbdc118597196a0b32",
        "FIPS-197 Appendix B",
    ),
    (
        "000102030405060708090a0b0c0d0e0f",
        "00112233445566778899aabbccddeeff",
        "69c4e0d86a7b0430d8cdb78070b4c55a",
        "FIPS-197 Appendix C.1",
    ),
    # AESAVS VarTxt KAT, key = 0 (first 5, as in the reference test).
    ("00000000000000000000000000000000", "80000000000000000000000000000000",
     "3ad78e726c1ec02b7ebfe92b23d9ec34", "AESAVS VarTxt #1"),
    ("00000000000000000000000000000000", "c0000000000000000000000000000000",
     "aae5939c8efdf2f04e60b9fe7117b2c2", "AESAVS VarTxt #2"),
    ("00000000000000000000000000000000", "e0000000000000000000000000000000",
     "f031d4d74f5dcbf39daaf8ca3af6e527", "AESAVS VarTxt #3"),
    ("00000000000000000000000000000000", "f0000000000000000000000000000000",
     "96d9fd5cc4f07441727df0f33e401a36", "AESAVS VarTxt #4"),
    ("00000000000000000000000000000000", "f8000000000000000000000000000000",
     "30ccdb044646d7e1f3ccea3dca08b8c0", "AESAVS VarTxt #5"),
    # AESAVS GFSbox KAT, key = 0 (all 7).
    ("00000000000000000000000000000000", "f34481ec3cc627bacd5dc3fb08f273e6",
     "0336763e966d92595a567cc9ce537f5e", "AESAVS GFSbox #1"),
    ("00000000000000000000000000000000", "9798c4640bad75c7c3227db910174e72",
     "a9a1631bf4996954ebc093957b234589", "AESAVS GFSbox #2"),
    ("00000000000000000000000000000000", "96ab5c2ff612d9dfaae8c31f30c42168",
     "ff4f8391a6a40ca5b25d23bedd44a597", "AESAVS GFSbox #3"),
    ("00000000000000000000000000000000", "6a118a874519e64e9963798a503f1d35",
     "dc43be40be0e53712f7e2bf5ca707209", "AESAVS GFSbox #4"),
    ("00000000000000000000000000000000", "cb9fceec81286ca3e989bd979b0cb284",
     "92beedab1895a94faa69b632e5cc47ce", "AESAVS GFSbox #5"),
    ("00000000000000000000000000000000", "b26aeb1874e47ca8358ff22378f09144",
     "459264f4798f6a78bacb89c15ed3d601", "AESAVS GFSbox #6"),
    ("00000000000000000000000000000000", "58c8e00b2631686d54eab84b91f0aca1",
     "08a4e2efec8a8e3312ca7460b9040bbf", "AESAVS GFSbox #7"),
]
