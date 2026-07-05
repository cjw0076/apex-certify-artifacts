"""APEX-CERTIFY-R1.1 — the LITERAL qubit (K3, NSIT) world model, plugged into the same certify engine.
Faithfulness: the witness IS the actual Leggett-Garg K3 = 2cos(theta) - cos(2 theta) (and NSIT) of a qubit
precessing by theta between sigma_z measurements. It is a TEMPORAL witness: a single-shot measurement
(depth 0) only sees the marginal and is BLIND to K3; recovering K3 requires the 3-time SEQUENTIAL protocol
(the resolving probe). So from single-shot records the engine must say Resolvable(sequential) -- or Gauge[Pi]
if the sequential protocol is not admissible (e.g. a non-invasive-only constraint) -- and Known only once the
sequential records are present. fidelity (marginal fit) high while the witness K3 is unknown = the literal
fidelity!=witness. Records carry REAL finite-shot estimator noise (binomial for the marginal, ~sqrt(3/n) for
K3 = sum of three two-time correlations). Engine (apex_certify_engine) is reused unchanged; only the
WorldModel is swapped."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from apex_world import WorldModel


def K3_of(theta):
    return 2 * np.cos(theta) - np.cos(2 * theta)         # Leggett-Garg K3; max 1.5 at theta=pi/3


def NSIT_of(theta):
    # disturbance of the intermediate sigma_z measurement on the final marginal (0 for theta=0, grows w/ rotation)
    return abs(np.sin(theta)) * abs(np.sin(theta))       # ~ sin^2 theta, a clean monotone invasiveness proxy


@dataclass
class QubitWitnessWorld(WorldModel):
    """coords carry the WITNESS values directly: 'marginal' (depth 0, single-shot), 'K3' (depth 1 =
    the sequential protocol). target = K3. Hidden xi supplies xi['marginal'], xi['theta'] (-> K3)."""

    def sample_records(self, xi, run_probes, shots, rng):
        rec = {}
        for c in run_probes:
            if c == 'marginal':
                p = float(np.clip(xi['marginal'], 1e-3, 1 - 1e-3))
                std = np.sqrt(p * (1 - p) / shots)
                rec['marginal'] = (float(p + rng.normal(0, std)), float(std), int(shots), 0)
            elif c == 'K3':
                k3 = K3_of(xi['theta'])
                std = float(np.sqrt(3.0 / shots))         # K3 = C12+C23-C13, each ~1/sqrt(n) -> sqrt(3/n)
                rec['K3'] = (float(k3 + rng.normal(0, std)), std, int(shots), 1)
        return rec

    def target(self, xi):
        # T = K3 (the operational witness). If xi has 'theta', use the real formula; else the coord value.
        if 'theta' in xi and 'K3' not in self.coords:
            return float(K3_of(xi['theta']))
        return float(sum(w * xi[c] for c, w in self.target_weights.items()))

    def min_resolving_probe(self, coord, target_radius, shot_budget):
        if coord not in self.admissible:
            return None                                   # sequential protocol not admissible -> Gauge[Pi]
        d = self.depth.get(coord)
        if d is None:
            return None
        n = int(np.ceil(3.0 / (target_radius ** 2))) if coord == 'K3' else \
            int(np.ceil(0.25 / (target_radius ** 2)))     # K3 estimator vs binomial
        return (coord, d, n)
