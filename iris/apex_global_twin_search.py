"""APEX-CERTIFY-R1 step 3 — global twin search: max d_T(T(xi+),T(xi-)) s.t. records match within the
(1-alpha) tolerance. The target-fiber DIAMETER diam_T F(h). For the linear witness T=w.xi and a Gaussian
fiber, the (1-alpha) twin spread is diam_T = sum_c |w_c| * 2 z_{a/2} sd_c (box worst-case over the fiber).
This catches full-rate compensation degeneracy a raw local-Fisher rank misses: a coord pinned by data (tight
sd) contributes ~0, an unpinned coord (prior-wide sd) contributes the whole |w_c|*width. Returns (diam, twin
pair) — the explicit observationally-indistinguishable worlds with the largest target gap."""
from __future__ import annotations
import numpy as np
from scipy.stats import norm


def global_twin_search(world, post: dict, alpha: float):
    z = float(norm.isf(alpha / 2))
    diam = 0.0
    xi_plus, xi_minus = {}, {}
    for c in world.coords:
        m, sd = post[c]
        half = z * sd
        w = world.target_weights.get(c, 0.0)
        diam += abs(w) * 2 * half               # box-corner worst case
        # build the twin pair: push each T-relevant coord to opposite corners
        sgn = 1.0 if w >= 0 else -1.0
        xi_plus[c] = m + sgn * half
        xi_minus[c] = m - sgn * half
    return float(diam), xi_plus, xi_minus
