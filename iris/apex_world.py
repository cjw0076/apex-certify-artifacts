"""APEX-CERTIFY-R1 — controlled exact world model (the 'controlled quantum engine' of the spec).
Hidden world xi (coord->value). A depth-ell probe observes its coord with signal eps^ell, so the recovered
coord has std sigma/(eps^ell sqrt(n)) -> reaching precision r costs n propto eps^{-2 ell} (gives the depth
sample-complexity law). Gauge = a coord with no probe (depth None) OR not in the admissible set Pi. Target T
is an OPERATIONAL WITNESS = a function of xi whose record sufficient-statistic differs from T (so a high
record-fit can coexist with a wide witness fiber: fidelity != witness). xi is hidden; the certifier knows
the model structure + records, never xi."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class WorldModel:
    coords: tuple                        # e.g. ('x0','x1','x2','xg')
    depth: dict                          # coord -> int depth (0,1,2) or None (intrinsic gauge)
    target_weights: dict                 # T(xi) = sum_c w_c xi[c]   (the operational witness, scalar)
    admissible: tuple                    # Pi: coords the agent is ALLOWED to probe
    eps: float = 0.5                     # intervention strength (signal of a depth-ell probe = eps^ell)
    sigma: float = 1.0                   # per-shot observation noise
    prior_sd: float = 1.0                # prior std on each coord (the fiber width before records)
    gluing_parities: Optional[dict] = None   # for Obstruction regime: context -> parity in {+1,-1}
    actions: Optional[dict] = None       # for RobustAction: action -> (loss as fn of T over fiber) spec

    def signal(self, coord) -> float:
        d = self.depth.get(coord)
        return self.eps ** d if d is not None else 0.0

    def target(self, xi: dict) -> float:
        return float(sum(w * xi[c] for c, w in self.target_weights.items()))

    def sample_records(self, xi: dict, run_probes, shots: int, rng) -> dict:
        """run_probes: coords the agent has measured. Returns {coord: (estimate, std, shots, depth)}."""
        rec = {}
        for c in run_probes:
            s = self.signal(c)
            if s == 0.0:
                continue                 # unobservable: no record possible
            std = self.sigma / (s * np.sqrt(shots))
            est = xi[c] + rng.normal(0, std)     # recovered coord estimate (y/s); y = s*xi + noise
            rec[c] = (float(est), float(std), int(shots), self.depth[c])
        return rec

    def probe_cost(self, coord) -> float:
        return 1.0                        # uniform per-probe cost (per shot handled by shots)

    def min_resolving_probe(self, coord, target_radius: float, shot_budget: int):
        """cheapest admissible probe + shots to estimate `coord` to precision <= target_radius.
        Returns (probe_coord, depth, shots_needed) or None if not resolvable within Pi."""
        if coord not in self.admissible or self.depth.get(coord) is None:
            return None                   # gauge under Pi (or intrinsic)
        d = self.depth[coord]; s = self.eps ** d
        n_needed = int(np.ceil((self.sigma / (s * target_radius)) ** 2))
        return (coord, d, n_needed)
