# xq/python/xq/forge/allocator.py
"""
KL-Optimal Mixed-Precision Bit-Budget Allocator (Dense & MoE Routers/Experts/Attention).
Uses greedy convex-hull marginal sensitivity-per-byte optimization to maximize model fidelity
under a strict total VRAM / average-bpw budget!
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Tuple


@dataclasses.dataclass(frozen=True)
class LayerCandidate:
    tier_name: str
    bpw: float
    byte_size: int
    loss_proxy: float  # Expected KL / H-weighted MSE distortion (lower is better!)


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
