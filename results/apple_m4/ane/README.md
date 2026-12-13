# results/apple_m4/ane — reading notes

## `key_setup_ms` for ChaCha20 (~281–343 s) is a measurement-convention artifact

The ChaCha20 records in this directory report `key_setup_ms` of up to ~343 s.
This does NOT mean rekeying the ANE ChaCha20 path requires a model re-export.

The neural ChaCha20 takes its whole 512-bit initial state (constants, key,
counter, nonce) as the network input `bits_in`; the forward pass never reads
the module's `buff_round_keys` buffer (see `src/neural_ciphers/ciphers/
chacha.py` — ChaCha20 has no baked round keys to lift). The harness, however,
measures key setup uniformly across ciphers:
its `set_key` updates that host-side state-packing buffer, which changes the
exported model's fingerprint and forces a Core ML re-export. The recorded
seconds measure that re-export, i.e. a side effect of the uniform measurement
path, not a cost inherent to rekeying. Rekeying through the state input needs
no re-export and is sub-millisecond, matching the paper's key-agility
discussion (Section VII-C).

## Corrupt-cell recovery labels

Cells affected by the silent-corruption observation of the paper (Section VII-A; AES
encryption at Natural b1024 and TTables b2048/b4096) carry a
`+split-batch:NxS` suffix in `tooling.compile`: the workload was executed as
`N` back-to-back predictions on the largest verification-passing sub-batch
artifact (probe-measured timing overhead within ±0.3%). Every stored cell
passed the KAT and random-equivalence checks.
