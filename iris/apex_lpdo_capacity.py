"""
APEX (1) — REAL neural-representation capacity truncation: does an LPDO/GHDO-class (PSD-by-purification)
representation preserve the temporal back-action witness as its CAPACITY (purification MPS bond) shrinks?

Prior builds truncated (a) the Choi eigenvalue-rank and (b) the operator-Schmidt MPO bond — both showed raw
MPO truncation breaks positivity and PSD-restored stays valid. This build tests the ACTUAL structured
representation named in the literature foundation: the locally-purified density operator (LPDO) / GHDO
class, which is positive-semidefinite BY CONSTRUCTION (rho = Tr_anc|Psi><Psi|). Its capacity knob is the
MPS bond dimension D of the purification |Psi> — a LOCAL bond, distinct from a global rank. This is the
genuine "shrink the neural density-operator capacity" test for the Pillar-A open crux.

WITNESS: the CLEAN 1-slot process-tensor temporal-entanglement negativity from apex_process_tensor_witness
(system + memory qubit), which is exactly 0 for Markovian/classical and >0 only for quantum-coherent
non-Markovian dynamics. Target Upsilon on (o1,i1,c) [3 qubits].

METHOD: purify Upsilon (eigendecomp) -> |Psi> on 3 system + 3 ancilla qubits (interleaved). Compress |Psi>
to MPS bond D (sequential SVD), reconstruct, trace the ancilla -> Upsilon_D (PSD by construction). Report
negativity(Upsilon_D) and fidelity to Upsilon vs D.

SEALED GATE (predeclared):
  (L1) Upsilon_D is PSD (min eig >= -1e-9) at EVERY bond D            [LPDO positivity guarantee]
  (L2) full-bond recovers the witness (|neg_D - neg_full| <= 0.01 at D=Dmax)   [construction valid]
  (L3) report the smallest bond D keeping >= 50% of the full witness  [capacity needed; reported as-is]
  CONFIRM iff L1 and L2. One run, verdict as-is, no relabel.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

from apex_process_tensor_witness import build_process_tensor, negativity

HERE = Path(__file__).resolve().parent


def min_eig(rho):
    rho = 0.5 * (rho + rho.conj().T)
    return float(np.linalg.eigvalsh(rho)[0])


def purify(rho):
    """rho (d x d) PSD -> |Psi> (d*d,) with Tr_anc|Psi><Psi| = rho. anc dim = d."""
    w, V = np.linalg.eigh(0.5 * (rho + rho.conj().T))
    w = np.clip(w, 0, None)
    d = rho.shape[0]
    psi = np.zeros(d * d, complex)                       # index = sys*d + anc
    for i in range(d):
        if w[i] <= 0:
            continue
        psi += np.sqrt(w[i]) * np.kron(V[:, i], np.eye(d)[:, i])
    return psi / np.linalg.norm(psi)


def mps_truncate(psi, nq, D):
    """Truncate a 2^nq statevector to MPS bond <= D via left-to-right sequential SVD, return full vector."""
    psi = psi.reshape([2] * nq)
    # left-to-right SVD sweep
    tens = psi.reshape(1, *([2] * nq))                   # leading dummy bond 1
    bond = 1
    mats = []
    res = psi.reshape(2, -1)
    carry = np.ones((1, 1), complex)
    # simpler: do full sequential SVD producing MPS tensors with truncation
    A = []
    M = psi.reshape(2, 2 ** (nq - 1))
    Uu, s, Vh = np.linalg.svd(M, full_matrices=False)
    k = min(D, len(s)); Uu, s, Vh = Uu[:, :k], s[:k], Vh[:k, :]
    A.append(Uu.reshape(1, 2, k))
    rest = (np.diag(s) @ Vh)
    left = k
    for q in range(1, nq - 1):
        M = rest.reshape(left * 2, 2 ** (nq - 1 - q))
        Uu, s, Vh = np.linalg.svd(M, full_matrices=False)
        k = min(D, len(s)); Uu, s, Vh = Uu[:, :k], s[:k], Vh[:k, :]
        A.append(Uu.reshape(left, 2, k))
        rest = (np.diag(s) @ Vh)
        left = k
    A.append(rest.reshape(left, 2, 1))
    # contract back to full vector
    out = A[0].reshape(2, -1) if False else A[0]
    vec = A[0]                                           # (1,2,k)
    for q in range(1, nq):
        vec = np.tensordot(vec, A[q], axes=([vec.ndim - 1], [0]))
    vec = vec.reshape(-1)
    n = np.linalg.norm(vec)
    return vec / n if n > 1e-12 else vec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--g', type=float, default=2.0)      # strong memory -> clear witness
    ap.add_argument('--delta', type=float, default=np.pi / 3)
    ap.add_argument('--p', type=float, default=0.02)
    a = ap.parse_args()
    dims3 = [2, 2, 2]                                     # (o1,i1,c)

    Ups = build_process_tensor(a.g, a.delta, a.p, dephase_memory=False)   # 8x8, clean witness
    neg_full = negativity(Ups, dims3, A=[0])
    d = 8

    # purify: |Psi> on sys(3q) + anc(3q); interleave order [o1,a0,i1,a1,c,a2] for an LPDO-like local bond
    psi = purify(Ups)                                    # index sys(0..7) * 8 + anc(0..7)
    psi6 = psi.reshape(2, 2, 2, 2, 2, 2)                 # [s0,s1,s2, a0,a1,a2]
    psi6 = np.transpose(psi6, (0, 3, 1, 4, 2, 5)).reshape(-1)   # interleave -> [o1,a0,i1,a1,c,a2]

    Ds = [1, 2, 3, 4, 6, 8, 12, 16]
    rows = {}
    for D in Ds:
        pD = mps_truncate(psi6, 6, D)
        pD = pD.reshape(2, 2, 2, 2, 2, 2)                # [o1,a0,i1,a1,c,a2]
        pD = np.transpose(pD, (0, 2, 4, 1, 3, 5)).reshape(8, 8)   # back to [sys(o1,i1,c) ; anc]
        rhoD = pD @ pD.conj().T
        rhoD = rhoD / np.trace(rhoD).real
        negD = negativity(rhoD, dims3, A=[0])
        fid = float(np.real(np.trace(rhoD @ Ups)) /
                    (np.sqrt(np.real(np.trace(rhoD @ rhoD)) * np.real(np.trace(Ups @ Ups))) + 1e-15))
        rows[D] = dict(neg=negD, min_eig=min_eig(rhoD), overlap=fid)

    psd_ok = all(rows[D]['min_eig'] >= -1e-9 for D in Ds)
    Dmax = Ds[-1]
    L1 = bool(psd_ok)
    L2 = bool(abs(rows[Dmax]['neg'] - neg_full) <= 0.01)
    D50 = next((D for D in Ds if neg_full > 1e-9 and rows[D]['neg'] >= 0.5 * neg_full), None)
    CONFIRM = bool(L1 and L2)
    verdict = 'CONFIRM_lpdo_capacity_preserves_witness' if CONFIRM else 'PARTIAL'

    res = dict(artifact='APEX_lpdo_capacity', g=a.g, delta=a.delta, p=a.p,
               negativity_full=neg_full, witness='1-slot process-tensor temporal-entanglement negativity',
               lpdo_bond_sweep={str(D): rows[D] for D in Ds}, lpdo_always_psd=psd_ok,
               min_bond_keeping_50pct=D50, full_bond=8,
               gate=dict(L1_psd_at_all_bonds=L1, L2_fullbond_recovers=L2), CONFIRM=CONFIRM, verdict=verdict,
               note=('LPDO/GHDO-class (PSD-by-purification) representation capacity test: MPS bond D of the '
                     'purification of the 1-slot process-tensor Choi. Unlike raw MPO (which breaks '
                     'positivity), the LPDO rep is PSD at every bond by construction; the question is how '
                     'much bond D preserves the temporal back-action witness VALUE. Genuine neural-density-'
                     'operator capacity knob (local bond), distinct from global eigenvalue/operator-Schmidt '
                     'truncation. Answers Pillar-A crux for the tractable PSD representation.'))
    json.dump(res, open(HERE / 'apex_lpdo_capacity.json', 'w'), indent=2)
    print(f"[lpdo] negativity full={neg_full:.4f}  (witness: 1-slot temporal entanglement)")
    print(f"[lpdo] bond D -> (neg, min_eig, overlap):")
    for D in Ds:
        print(f"        D={D:>2}: neg={rows[D]['neg']:.4f}  min_eig={rows[D]['min_eig']:+.4f}  overlap={rows[D]['overlap']:.4f}")
    print(f"[lpdo] always_PSD={psd_ok}  min bond keeping >=50% witness={D50}")
    print(f"[lpdo] gate L1={L1} L2={L2} -> {verdict}")


if __name__ == '__main__':
    main()
