"""APEX-CERTIFY-R1 step 4 — blind-targeted probe planning (NOT total EIG). For the blind coords the witness
T loads on, find the cheapest admissible probe to shrink each below the gate, its causal DEPTH, and the
shots (n propto eps^{-2 depth}). The next probe maximizes diam-reduction per cost (the question that makes
the unanswerable target answerable), not total information."""
from __future__ import annotations
import numpy as np
from scipy.stats import norm


def plan(world, post: dict, blind_coords, r: float, alpha: float, budget: int):
    z = float(norm.isf(alpha / 2))
    nb = max(1, len(blind_coords))
    probes, gauge_coords, total_n, max_depth = {}, [], 0, 0
    reductions = {}
    for c in blind_coords:
        w = abs(world.target_weights.get(c, 0.0))
        if w == 0:
            continue
        sd_target = r / (nb * w * z)                       # so this coord's diam share <= 2r/nb
        pr = world.min_resolving_probe(c, sd_target, budget)
        if pr is None:
            gauge_coords.append(c); continue
        _, d, n = pr
        probes[c] = (d, n); total_n += n; max_depth = max(max_depth, d)
        cur_sd = post[c][1]
        reductions[c] = (w * 2 * z * (cur_sd - sd_target)) / max(n, 1)   # diam-reduction per shot
    best = max(reductions, key=reductions.get) if reductions else None
    return dict(probes=probes, gauge_coords=gauge_coords, total_shots=total_n,
                depth=max_depth, best_next_probe=best,
                best_probe_depth=(probes[best][0] if best else None),
                best_probe_shots=(probes[best][1] if best else None))
