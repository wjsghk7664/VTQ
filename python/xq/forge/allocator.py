# xq/python/xq/forge/allocator.py
"""
KL-Optimal Mixed-Precision Bit-Budget Allocator (Dense & MoE Routers/Experts/Attention).
Uses greedy convex-hull marginal sensitivity-per-byte optimization to maximize model fidelity
under a strict total VRAM / average-bpw budget!
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclasses.dataclass(frozen=True)
class LayerCandidate:
    tier_name: str
    bpw: float
    byte_size: int
    loss_proxy: float  # Expected KL / H-weighted MSE distortion (lower is better!)


def make_fisher_row_weights(
    row_scale: np.ndarray,
    f_out: Optional[np.ndarray] = None,
    fisher_power: float = 0.5,
    tile_rows: int = 16,
    clip_lo: float = 0.15,
    clip_hi: float = 6.0,
) -> np.ndarray:
    """
    Compute exact per-tile normalized two-sided row importance weights for TXQ Fisher-Viterbi:
        w_m = (row_scale[m]^2) * (f_out[m] / median(f_out))^fisher_power
    normalized to unit mean per `tile_rows`-row tile and clamped to `[clip_lo, clip_hi]`.
    Returns float32 array of shape `[M // tile_rows, tile_rows]`.
    """
    rs = np.asarray(row_scale, dtype=np.float64).reshape(-1)
    M = rs.shape[0]
    if M == 0 or (M % tile_rows) != 0:
        raise ValueError(f"row_scale length {M} must be a positive multiple of tile_rows={tile_rows}")
    w = np.maximum(rs * rs, 1e-20)
    if f_out is not None:
        f = np.asarray(f_out, dtype=np.float64).reshape(-1)
        if f.shape[0] != M:
            raise ValueError(f"f_out length {f.shape[0]} != row_scale length {M}")
        f = np.maximum(f, 1e-20)
        med = max(float(np.median(f)), 1e-20)
        w = w * np.power(f / med, float(fisher_power))
    w_t = w.reshape(M // tile_rows, tile_rows)
    w_t = w_t / np.maximum(w_t.mean(axis=1, keepdims=True), 1e-20)
    return np.clip(w_t, float(clip_lo), float(clip_hi)).astype(np.float32)


def build_144_engine_fused_groups(
    n_layers: int, *, has_attn_gate: bool = False
) -> List[Tuple[str, Tuple[str, ...]]]:
    """
    Build the exact 4-per-layer (`4 * n_layers`, e.g., 144 groups on 36L models, 208 groups on 52L Muse-Glimmer)
    engine-fused mixed-precision group schedule:
      - `L{l}.qkv`:  (`blk.{l}.attn_q`, `blk.{l}.attn_k`, `blk.{l}.attn_v`[, `blk.{l}.attn_gate`]) [fused QKV(G) dispatch]
      - `L{l}.wo`:   (`blk.{l}.attn_output`,)                                                     [independent Wo projection]
      - `L{l}.gu`:   (`blk.{l}.ffn_gate`, `blk.{l}.ffn_up`)                                       [fused Gate+Up dispatch]
      - `L{l}.down`: (`blk.{l}.ffn_down`,)                                                        [independent Down projection]
    Preserves 100% fused QKV(G) & Gate+Up GPU kernel launches at +0 extra launches!
    """
    if n_layers <= 0:
        raise ValueError(f"n_layers must be positive, got {n_layers}")
    groups: List[Tuple[str, Tuple[str, ...]]] = []
    for l in range(int(n_layers)):
        p = f"blk.{l}."
        qkv_members: Tuple[str, ...] = (
            (p + "attn_q", p + "attn_k", p + "attn_v", p + "attn_gate")
            if has_attn_gate
            else (p + "attn_q", p + "attn_k", p + "attn_v")
        )
        groups.append((f"L{l}.qkv", qkv_members))
        groups.append((f"L{l}.wo", (p + "attn_output",)))
        groups.append((f"L{l}.gu", (p + "ffn_gate", p + "ffn_up")))
        groups.append((f"L{l}.down", (p + "ffn_down",)))
    return groups


def allocate_fused_group_budget(
    tensor_candidates: Dict[str, List[LayerCandidate]],
    fused_groups: Sequence[Tuple[str, Sequence[str]]],
    max_total_bytes: int,
) -> Tuple[Dict[str, LayerCandidate], int, float]:
    """
    Engine-Fused Block Fisher-Optimal Mixed-Precision Allocator (XQ-Forge v3.0).

    Ties all tensors within each fused group (e.g., Attention `{attn_q, attn_k, attn_v, attn_output}`
    and FFN `{ffn_gate, ffn_up, ffn_down}`) to a single common `tier_name` so every layer remains
    homogeneous for fused QKV / Gate+Up GPU dispatch (`attn_homog` & `ffn_homog_gated`), then
    solves the exact convex-hull marginal sensitivity-per-byte optimization under `max_total_bytes`.

    Returns `(per_tensor_selected_map, total_bytes, total_loss_proxy)`.
    """
    grouped_cands: Dict[str, List[LayerCandidate]] = {}
    group_member_lookup: Dict[str, Dict[str, Dict[str, LayerCandidate]]] = {}
    grouped_tensors = set()

    for gname, members in fused_groups:
        if gname in grouped_cands:
            raise ValueError(f"Duplicate fused group name {gname!r}")
        if not members:
            raise ValueError(f"Fused group {gname!r} must contain at least one tensor")
        member_maps: Dict[str, Dict[str, LayerCandidate]] = {}
        common_tiers = None
        for m in members:
            if m not in tensor_candidates:
                raise KeyError(f"Tensor {m!r} in fused group {gname!r} not found in tensor_candidates")
            if m in grouped_tensors:
                raise ValueError(f"Tensor {m!r} assigned to multiple fused groups")
            grouped_tensors.add(m)
            tmap = {c.tier_name: c for c in tensor_candidates[m]}
            member_maps[m] = tmap
            common_tiers = set(tmap.keys()) if common_tiers is None else (common_tiers & set(tmap.keys()))
        if not common_tiers:
            raise ValueError(f"Fused group {gname!r} has no common tier_name across members {list(members)}")
        g_list: List[LayerCandidate] = []
        for tname in sorted(common_tiers):
            tot_b = sum(member_maps[m][tname].byte_size for m in members)
            tot_l = sum(member_maps[m][tname].loss_proxy for m in members)
            avg_bpw = float(sum(member_maps[m][tname].bpw for m in members)) / float(len(members))
            g_list.append(LayerCandidate(tier_name=tname, bpw=avg_bpw, byte_size=tot_b, loss_proxy=tot_l))
        grouped_cands[gname] = g_list
        group_member_lookup[gname] = member_maps

    # Include any ungrouped standalone tensors directly:
    standalone: List[str] = []
    for tname, cands in tensor_candidates.items():
        if tname not in grouped_tensors:
            if tname in grouped_cands:
                raise ValueError(f"Standalone tensor name {tname!r} collides with a fused group name")
            grouped_cands[tname] = cands
            standalone.append(tname)

    sel_groups, used_bytes, total_loss = allocate_mixed_precision_budget(grouped_cands, max_total_bytes)

    per_tensor: Dict[str, LayerCandidate] = {}
    for gname, members in fused_groups:
        chosen_tier = sel_groups[gname].tier_name
        for m in members:
            per_tensor[m] = group_member_lookup[gname][m][chosen_tier]
    for tname in standalone:
        per_tensor[tname] = sel_groups[tname]

    return per_tensor, used_bytes, total_loss


def allocate_mixed_precision_budget(
    layer_candidates: Dict[str, List[LayerCandidate]],
    max_total_bytes: int,
) -> Tuple[Dict[str, LayerCandidate], int, float]:
    """
    Given candidate quantization tiers per tensor (sorted or unsorted by byte_size) and a strict
    `max_total_bytes` VRAM budget, selects the highest-quality tier assignment using exact
    marginal distortion-reduction per added byte (`-delta_loss / delta_bytes`).
    Returns (selected_map, total_bytes, total_loss_proxy).
    """
    # Sort each layer's candidates by ascending byte_size and prune strictly dominated points:
    pruned: Dict[str, List[LayerCandidate]] = {}
    selected_idx: Dict[str, int] = {}
    total_bytes = 0
    total_loss = 0.0

    for name, cands in layer_candidates.items():
        s = sorted(cands, key=lambda c: (c.byte_size, c.loss_proxy))
        hull: List[LayerCandidate] = []
        for c in s:
            if hull and c.loss_proxy >= hull[-1].loss_proxy:
                continue  # strictly dominated (more bytes, no quality gain)
            hull.append(c)
        assert hull, f"Layer {name} has no valid candidates"
        pruned[name] = hull
        selected_idx[name] = 0
        total_bytes += hull[0].byte_size
        total_loss += hull[0].loss_proxy

    if total_bytes > max_total_bytes:
        # Budget below minimum possible assignment; return minimum-size assignment honestly.
        return {k: pruned[k][0] for k in pruned}, total_bytes, total_loss

    while True:
        best_layer = None
        best_next_idx = -1
        best_slope = -1.0
        rem_bytes = max_total_bytes - total_bytes

        for name, hull in pruned.items():
            cur_i = selected_idx[name]
            cur = hull[cur_i]
            # Evaluate all reachable upgrades on the convex frontier:
            for nxt_i in range(cur_i + 1, len(hull)):
                nxt = hull[nxt_i]
                db = nxt.byte_size - cur.byte_size
                if db <= 0 or db > rem_bytes:
                    continue
                dl = cur.loss_proxy - nxt.loss_proxy
                slope = dl / float(db)
                if slope > best_slope:
                    best_slope = slope
                    best_layer = name
                    best_next_idx = nxt_i

        if best_layer is None or best_slope <= 0.0:
            break
        cur = pruned[best_layer][selected_idx[best_layer]]
        nxt = pruned[best_layer][best_next_idx]
        total_bytes += nxt.byte_size - cur.byte_size
        total_loss -= cur.loss_proxy - nxt.loss_proxy
        selected_idx[best_layer] = best_next_idx

    return {k: pruned[k][selected_idx[k]] for k in pruned}, total_bytes, total_loss
