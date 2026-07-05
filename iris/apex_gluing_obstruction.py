"""Records-based contextual-gluing obstruction detector — the REAL Abramsky-Brandenburger global-section LP,
made noise-robust so it runs on OBSERVED finite-shot context tables (not a hand-supplied parity lookup).

This is the operational form of Theorem E ([g] != 0 => no global non-abstaining decoder): given the empirical
tables {context -> P_obs(outcomes)}, find the global distribution p over all value-assignments minimizing the
worst-case marginalization residual
    r* = min_{p in simplex} max_{context, outcome} | (A p)_{c,o} - P_obs(c,o) |.
For a gluable (non-contextual) model, r* <= shot noise; for a contextual model (GHZ), r* is bounded away from
0 by the Mermin gap regardless of shots. Decision rule (predeclared, conservative): OBSTRUCTED iff
r* > tau(n) = 1.5/sqrt(n)   (= 3 x the worst-case per-entry std 0.5/sqrt(n); a feasible model's residual is
below this w.h.p., while the noisy-GHZ residual ~ Mermin-gap/8 stays above it for large n).

The detector DISCOVERS the regime from records — nothing tells it which episodes are contextual. This is the
piece that was dead code in every decision benchmark (certify() used world.gluing_parities, a handed lookup);
apex_certify_engine now calls this when records carry '_context_tables'."""
from __future__ import annotations
import itertools
import numpy as np
from scipy.optimize import linprog

VARS = ['X1', 'X2', 'X3', 'Y1', 'Y2', 'Y3']
CONTEXTS = {'XXX': ('X1', 'X2', 'X3'), 'XYY': ('X1', 'Y2', 'Y3'),
            'YXY': ('Y1', 'X2', 'Y3'), 'YYX': ('Y1', 'Y2', 'X3')}
ASSIGNMENTS = list(itertools.product([1, -1], repeat=6))
OUTCOMES = list(itertools.product([1, -1], repeat=3))
_IDX = {v: i for i, v in enumerate(VARS)}


def _marginalization_matrix():
    rows = []
    for c, obs in CONTEXTS.items():
        for o in OUTCOMES:
            row = np.zeros(len(ASSIGNMENTS))
            for k, asg in enumerate(ASSIGNMENTS):
                if all(asg[_IDX[obs[j]]] == o[j] for j in range(3)):
                    row[k] = 1.0
            rows.append(row)
    return np.array(rows)                                     # (32, 64)


_A = _marginalization_matrix()


def min_residual_global_section(tables: dict) -> float:
    """r* = min over the assignment-simplex of the max |marginal - observed| across all 32 table entries.
    tables: {context: {outcome-triple: prob}}. Exact LP (variables = 64 probs + t)."""
    b = np.array([tables[c][o] for c in CONTEXTS for o in OUTCOMES])
    n_p = len(ASSIGNMENTS)
    # variables z = [p (64), t (1)]; minimize t
    c_obj = np.zeros(n_p + 1); c_obj[-1] = 1.0
    ones_t = np.ones((len(b), 1))
    A_ub = np.vstack([np.hstack([_A, -ones_t]),               # A p - t <= b
                      np.hstack([-_A, -ones_t])])             # -A p - t <= -b
    b_ub = np.concatenate([b, -b])
    A_eq = np.zeros((1, n_p + 1)); A_eq[0, :n_p] = 1.0        # sum p = 1
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0],
                  bounds=[(0, None)] * n_p + [(0, None)], method='highs')
    if not res.success:                                       # numerically degenerate: treat as maximal residual
        return 1.0
    return float(res.x[-1])


def tau_of(shots: int) -> float:
    return 1.5 / np.sqrt(shots)                               # 3 x worst-case per-entry std (predeclared)


def obstruction_from_records(tables: dict, shots: int):
    """returns (is_obstructed, residual, tau) — the records-only gluing verdict."""
    r = min_residual_global_section(tables)
    t = tau_of(shots)
    return bool(r > t), r, t
