# Cortex-M4 S-box lookup variant (diagnostic, not a corner-ReLU implementation)

These records time a variant of the int8 MCU firmware in which the S-box stage
(one-hot expansion plus read-out) is replaced by a classical table lookup,
`out = table[byte]`, while the XOR diffusion stays in corner form. Everything
else matches `results/cortex_m4/int8-dense` (same board, 48 MHz clock, one core,
batch 1, 50 warm-up runs and 100 repetitions).

The variant computes the S-box without corner activations, so it is outside
the definition of a corner-ReLU cipher implementation and is excluded from the
performance map. It is used only to split the MCU shortfall into the part due
to the one-hot expansion and the part due to the XOR corners.
