"""
KEYSTONE Theorem C — contextuality = NO COMMON-REFINEMENT experiment (the deficiency order has no upper
bound dominating incompatible modalities). Completes the keystone's three theorems numerically.

Claim (docs/KEYSTONE_experiment_deficiency_2026-06-15.md, Thm C): incompatible measurements admit no
single classical experiment from which both are post-processings (Blackwell). Operationally: a
non-contextual / local-hidden-variable model = a SINGLE joint assignment of values to ALL observables
(the common refinement; each measurement context is a marginal). For the GHZ_3 / Mermin scenario, the
best such common-refinement model is bounded by the LHV value 2, while the quantum state reaches 4 -> no
common refinement reproduces the quantum statistics -> contextuality. The single-object Mermin gate is the
operational witness of this impossibility.

SEALED PREDECLARATION:
  Mermin_3 functional M = <XXX> - <XYY> - <YXY> - <YYX>. Local observables per qubit in {X,Y}.
  A common-refinement (non-contextual) model = deterministic assignment a: {X1,Y1,X2,Y2,X3,Y3}->{+1,-1}
  (a single joint value for every observable; contexts are marginals). Convexity => the max of the linear
  functional M over the non-contextual polytope is attained at a vertex => enumerate all 2^6=64.
  Quantum value = <GHZ_3| M |GHZ_3> with the phase-adapted operators (= 4).
  CONFIRM Thm C iff: max over common-refinement models = 2 (LHV bound) AND quantum = 4 > 2 (strictly above
  any common refinement) AND a diagonal/classical STATE gives 0. => no common-refinement experiment
  reproduces the quantum stats; the deficiency order has no upper bound over the incompatible X,Y contexts.
"""
from __future__ import annotations
import json, itertools
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)


def kron3(a, b, c):
    return np.kron(np.kron(a, b), c)


def ghz3():
    psi = np.zeros(8, complex); psi[0] = 1 / np.sqrt(2); psi[7] = 1 / np.sqrt(2)
    return psi


def main():
    # quantum Mermin value on GHZ_3
    M = kron3(X, X, X) - kron3(X, Y, Y) - kron3(Y, X, Y) - kron3(Y, Y, X)
    psi = ghz3()
    q_val = float(np.real(psi.conj() @ M @ psi))
    # diagonal/classical state (dephased GHZ): off-diagonals zero -> all X/Y correlators 0
    rho_diag = np.diag(np.abs(psi) ** 2).astype(complex)
    classical_state_val = float(np.real(np.trace(rho_diag @ M)))

    # common-refinement (non-contextual / LHV) polytope: enumerate deterministic assignments
    # a = (X1,Y1,X2,Y2,X3,Y3) in {+1,-1}^6 ; M(a)=a X1 X2 X3 - X1 Y2 Y3 - Y1 X2 Y3 - Y1 Y2 X3
    best = -np.inf; worst = np.inf
    for bits in itertools.product([1, -1], repeat=6):
        X1, Y1, X2, Y2, X3, Y3 = bits
        m = X1 * X2 * X3 - X1 * Y2 * Y3 - Y1 * X2 * Y3 - Y1 * Y2 * X3
        best = max(best, m); worst = min(worst, m)
    lhv_bound = float(best)

    confirm = bool(abs(lhv_bound - 2.0) < 1e-9 and abs(q_val - 4.0) < 1e-6 and abs(classical_state_val) < 1e-9
                   and q_val > lhv_bound + 1e-6)
    out = {"artifact": "APEX_keystone_thmC", "quantum_mermin_GHZ3": q_val,
           "common_refinement_LHV_max": lhv_bound, "common_refinement_LHV_min": float(worst),
           "classical_diagonal_state_value": classical_state_val,
           "CONFIRM_no_common_refinement": confirm,
           "verdict": ("THM_C_CONFIRMED: quantum=4 strictly exceeds the common-refinement (non-contextual) "
                       "bound 2, so NO single joint experiment over the incompatible X/Y contexts reproduces "
                       "the quantum statistics -> contextuality = no upper bound in the deficiency order; "
                       "the single-object Mermin gate is its operational witness."
                       if confirm else "THM_C_FAIL"),
           "note": "Common-refinement model = single joint value-assignment to all observables (contexts = "
                   "marginals); LP max over the polytope is at a vertex, so 2^6=64 deterministic enum suffices."}
    json.dump(out, open(HERE / "apex_keystone_thmC.json", "w"), indent=2)
    print(f"[thmC] quantum Mermin (GHZ_3)            = {q_val:.4f}")
    print(f"[thmC] common-refinement (LHV) max/min   = {lhv_bound:.4f} / {worst:.4f}")
    print(f"[thmC] classical diagonal STATE value    = {classical_state_val:.4f}")
    print(f"[thmC] -> {out['verdict']}")


if __name__ == "__main__":
    main()
