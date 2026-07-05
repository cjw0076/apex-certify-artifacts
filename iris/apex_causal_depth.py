"""
Causal-depth spectrum (IFG, founder docs/20260623_Jaewon2,5) — "dimension = number of independent questions
the world answers", measured as the rank staircase of the depth-L observability Gramian.

Hidden coordinate v is visible at causal depth ell = min word length |w| with D(M . T_w) v != 0.
  G_L = sum_{|w|<=L} J_w^T J_w ,  N_L = ker G_L ,  r_L = dim N_{L-1} - dim N_L = NEW dims revealed at depth L.
Spectrum (r_0, r_1, r_2, ...) refines our experiment-deficiency keystone: ker I_M is the depth-0 fiber;
the staircase splits it into CAUSAL LATENT (opens at depth>=1, doc1's "future visibility") vs true GAUGE
(never opens at any depth). Linear/exact, no neural nets, no epsilon.

SEALED GATE (predeclared):
  (D1) 3D toy: observable C=e1, generators A=E12,B=E23. x2 visible at depth1, x3 ONLY at depth2 (commutator
       [A,B]=E13). spectrum == (1,1,1).
  (D2) qubit Bloch (rx,ry,rz)+decoupled gauge g, Z-only modality (observable = rz): depth0 sees rz only;
       rx,ry OPEN at depth1 via rotations (causal latent = ker I_M but NOT gauge); g NEVER opens (true
       gauge). spectrum r0=1, r1=2, and ker persists (dim>=1) at all depths.
  CONFIRM iff D1 and D2. One run, verdict as-is, no relabel.
"""
from __future__ import annotations
import json, itertools
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def depth_spectrum(C_rows, gens, L):
    """C_rows: (m,d) observable Jacobian at depth0. gens: list of (d,d) generators (linearized T_w action).
    Stack rows C . (ordered product of generators in word w) for all words |w|<=L; return rank staircase."""
    d = C_rows.shape[1]
    K = len(gens)
    rows_by_depth = {0: [C_rows.copy()]}
    for L_ in range(1, L + 1):
        rs = []
        for word in itertools.product(range(K), repeat=L_):
            M = np.eye(d)
            for a in word:                      # T_w linearization = ordered product; M(.T_w) deriv = C . prod
                M = gens[a] @ M
            rs.append(C_rows @ M)
        rows_by_depth[L_] = rs
    # cumulative rank up to each depth
    ranks = []
    stacked = []
    for L_ in range(0, L + 1):
        for r in rows_by_depth[L_]:
            stacked.append(r)
        A = np.vstack(stacked)
        ranks.append(int(np.linalg.matrix_rank(A, tol=1e-9)))
    spectrum = [ranks[0]] + [ranks[i] - ranks[i - 1] for i in range(1, len(ranks))]
    ker_dims = [C_rows.shape[1] - rk for rk in ranks]
    return spectrum, ranks, ker_dims


def rot_gen(axis, d=3):
    """antisymmetric rotation generator on R^3 (Bloch), embedded in d dims (rest fixed)."""
    L = np.zeros((d, d))
    a, b = {'x': (1, 2), 'y': (2, 0), 'z': (0, 1)}[axis]
    L[a, b], L[b, a] = -1.0, 1.0
    return L


def main():
    # (D1) 3D toy
    C = np.array([[1.0, 0, 0]])
    A = np.zeros((3, 3)); A[0, 1] = 1.0           # E12: feeds x2 into x1 channel
    B = np.zeros((3, 3)); B[1, 2] = 1.0           # E23: feeds x3 into x2
    spec3, rk3, ker3 = depth_spectrum(C, [A, B], L=3)

    # (D2) qubit Bloch (rx,ry,rz) + decoupled gauge g (4th coord), Z-only modality
    Cz = np.array([[0.0, 0, 1.0, 0]])             # observable = rz
    Lx = np.zeros((4, 4)); Lx[1, 2], Lx[2, 1] = -1, 1   # rotation about x: mixes ry,rz
    Ly = np.zeros((4, 4)); Ly[2, 0], Ly[0, 2] = -1, 1   # rotation about y: mixes rz,rx
    specq, rkq, kerq = depth_spectrum(Cz, [Lx, Ly], L=3)

    D1 = bool(spec3[:3] == [1, 1, 1])
    D2 = bool(specq[0] == 1 and specq[1] == 2 and kerq[-1] >= 1)
    CONFIRM = bool(D1 and D2)
    out = dict(artifact='causal_depth_spectrum',
               toy3d=dict(spectrum=spec3, ranks=rk3, ker_dims=ker3,
                          reads='x1@depth0, x2@depth1, x3@depth2(commutator [A,B]=E13)'),
               qubit_bloch=dict(spectrum=specq, ranks=rkq, ker_dims=kerq,
                                reads='rz@depth0; rx,ry open@depth1 (causal latent = ker I_M, not gauge); '
                                      'g never opens (true gauge, ker persists)'),
               gate=dict(D1_toy_x3_at_depth2=D1, D2_bloch_staircase_and_gauge=D2), CONFIRM=CONFIRM,
               note=('Causal-depth spectrum (r0,r1,r2,...) = rank staircase of the depth-L observability '
                     'Gramian. Operationalizes "dimension = intervention depth" and refines the keystone: '
                     'the depth-0 blind fiber ker I_M splits into CAUSAL LATENT (opens at depth>=1 via '
                     'intervention/commutator) vs true GAUGE (never opens). The qubit case shows Z-only '
                     'modality blinds rx,ry at depth 0 but a single rotation (depth 1) opens them, while a '
                     'decoupled coordinate stays gauge at all depths.'))
    json.dump(out, open(HERE / 'apex_causal_depth.json', 'w'), indent=2)
    print(f"[depth] 3D toy:   spectrum={spec3}  ranks={rk3}  ker={ker3}  (expect spectrum (1,1,1))")
    print(f"[depth] qubit:    spectrum={specq}  ranks={rkq}  ker={kerq}  (expect r0=1,r1=2, ker->1 gauge)")
    print(f"[depth] gate D1={D1} D2={D2} -> {'CONFIRM' if CONFIRM else 'PARTIAL'}")


if __name__ == '__main__':
    main()
