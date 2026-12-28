# xq/python/xq/forge/__init__.py
"""XQ-Forge — Shared Extreme Quantization, Calibration, Bit-Allocation, & +0 B Healing Engine."""

from .curvature import compute_input_hessian, compute_ldl_curvature, compute_fused_preconditioner
from .gptaq import gptaq_compensate_blocks, gptaq_layer_solve
from .allocator import LayerCandidate, allocate_mixed_precision_budget
from .healing import (
    heal_block_scales_joint_hessian,
    heal_row_scales_hessian,
    heal_row_scales_kl_logits,
    heal_row_scales_mse,
)
from .e2e_heal import (
    E2EHealConfig,
    build_frozen_xq_linear_class,
    compute_safe_pow2_prescale,
    heal_e2e_forward_kl,
    sparse_topk_forward_kl,
)

__all__ = [
    "compute_input_hessian",
    "compute_ldl_curvature",
    "compute_fused_preconditioner",
    "gptaq_compensate_blocks",
    "gptaq_layer_solve",
    "LayerCandidate",
    "allocate_mixed_precision_budget",
    "heal_row_scales_mse",
    "heal_row_scales_hessian",
    "heal_row_scales_kl_logits",
    "heal_block_scales_joint_hessian",
    "E2EHealConfig",
    "compute_safe_pow2_prescale",
    "build_frozen_xq_linear_class",
    "sparse_topk_forward_kl",
    "heal_e2e_forward_kl",
]
