# xq/python/xq/forge/__init__.py
"""XQ-Forge — Shared Extreme Quantization, Calibration, Bit-Allocation, & +0 B Healing Engine."""

from .curvature import compute_input_hessian, compute_ldl_curvature, compute_fused_preconditioner
from .gptaq import gptaq_compensate_blocks, gptaq_layer_solve, reverse_cholesky_ldlq_factors
from .allocator import (
    LayerCandidate,
    allocate_fused_group_budget,
    allocate_mixed_precision_budget,
    build_144_engine_fused_groups,
    make_fisher_row_weights,
)
from .transforms import (
    apply_swiglu_equivariant_scale,
    compute_swiglu_equivariant_scale,
    compute_zigzag_channel_permutation,
)
from .bcd import (
    bcd_refine_blocks,
    block_quad_error_per_row,
    compute_bcd_block_target,
)
from .pv_xq import (
    TrustRegionConfig,
    compute_natural_newton_target,
    gauss_newton_diag_curvature,
    trust_region_gate_blocks,
)
from .healing import (
    heal_block_scales_joint_hessian,
    heal_row_scales_hessian,
    heal_row_scales_kl_logits,
    heal_row_scales_mse,
)
from .e2e_heal import (
    E2EHealConfig,
    build_frozen_xq_linear_class,
    compute_ear_and_top1,
    compute_safe_pow2_prescale,
    heal_e2e_forward_kl,
    sparse_topk_forward_kl,
)
from .pipeline import (
    DENSE_RECIPES,
    DenseModelMeta,
    DenseRecipe,
    quantize_hf_dense_model,
    quantize_hf_moe_streaming,
    resolve_or_build_libxq,
)

__all__ = [
    "compute_input_hessian",
    "compute_ldl_curvature",
    "compute_fused_preconditioner",
    "gptaq_compensate_blocks",
    "gptaq_layer_solve",
    "reverse_cholesky_ldlq_factors",
    "LayerCandidate",
    "allocate_mixed_precision_budget",
    "allocate_fused_group_budget",
    "build_144_engine_fused_groups",
    "make_fisher_row_weights",
    "compute_swiglu_equivariant_scale",
    "apply_swiglu_equivariant_scale",
    "compute_zigzag_channel_permutation",
    "compute_bcd_block_target",
    "block_quad_error_per_row",
    "bcd_refine_blocks",
    "TrustRegionConfig",
    "gauss_newton_diag_curvature",
    "compute_natural_newton_target",
    "trust_region_gate_blocks",
    "heal_row_scales_mse",
    "heal_row_scales_hessian",
    "heal_row_scales_kl_logits",
    "heal_block_scales_joint_hessian",
    "E2EHealConfig",
    "compute_safe_pow2_prescale",
    "build_frozen_xq_linear_class",
    "sparse_topk_forward_kl",
    "compute_ear_and_top1",
    "heal_e2e_forward_kl",
    "DENSE_RECIPES",
    "DenseRecipe",
    "DenseModelMeta",
    "resolve_or_build_libxq",
    "quantize_hf_dense_model",
    "quantize_hf_moe_streaming",
]
