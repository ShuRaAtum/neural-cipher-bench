# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared core: corner-function framework, layers, linear mappings, abstract cipher base.

Public API:
    config.NeuralConfig, config.default_device
    corners.get_corner_weights_and_biases / build_256_corners / get_linear_mapping /
            get_f_corners / build_xor_weights_and_biases / build_xor4_weights_and_biases /
            build_xor_n_weights_and_biases
    layers.ClippingLayer / SumBumpsLayer / ARK / apply_corner_op
    linear.sbox_to_weights / gf_mul_table / gf_mul_to_weights / table_compose
    base.NeuralCipherBase (hooks: sub_bytes / permute / diffuse / round / encrypt / decrypt)
    complexity.ComplexityReport / linear_cost
    encoding.blocks_to_bits / bits_to_blocks / hex_to_block / block_to_hex / tensor_to_blocks
"""
