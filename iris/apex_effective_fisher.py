"""APEX-CERTIFY-R1 step 2 — local blind test via the NUISANCE-REMOVED effective Fisher (not raw rank).
For the operational witness T = sum_c w_c xi[c], the target direction in coord space is w. The posterior
precision is diag(1/var_c). The effective Fisher of T (after marginalizing nuisance) is just 1/Var(T) with
Var(T)=sum_c w_c^2 var_c; the LOCAL blind certificate P_blind = the T-relevant coords that are unpinned."""
from __future__ import annotations
import numpy as np


def effective_fisher_T(world, post: dict):
    """returns (I_eff_T, sd_T, blind_coords). blind_coords = T-weighted coords still at prior width."""
    var_T = 0.0
    blind = []
    for c, w in world.target_weights.items():
        if w == 0:
            continue
        m, sd = post[c]
        var_T += (w ** 2) * (sd ** 2)
        if sd >= 0.5 * world.prior_sd:            # still ~prior-wide => unresolved along this coord
            blind.append(c)
    sd_T = float(np.sqrt(var_T))
    I_eff = float('inf') if sd_T == 0 else 1.0 / (sd_T ** 2)
    return I_eff, sd_T, tuple(blind)
