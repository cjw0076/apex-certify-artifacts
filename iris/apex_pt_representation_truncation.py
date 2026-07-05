"""
APEX (3) — REAL representation truncation of the process tensor (the Pillar-A open crux), beyond the
eigenvalue-rank truncation of apex_process_tensor_witness.py.

Literature crux (docs/APEX_BACKBONE_literature_foundation_2026-06-19.md): plain MPO bond-dimension
truncation BREAKS positivity (any witness on a non-positive operator is invalid); positivity-preserving
truncation (LPDO) is the fix but fails near criticality. No source quantifies whether a contextuality/
temporal witness VALUE survives resource-bounded truncation. This script gives a direct empirical answer
for the temporal (non-Markovianity) witness by truncating the MEMORY BOND of a process tensor.

CONSTRUCTION: a k=2-slot process tensor of a system qubit S with a 2-qubit environment/memory E (so the
internal temporal memory bond can be up to d_E=4). Timeline (E traced at end):
  S=|+>,E=|00> -> U(S,E) -> [slot1: keep o1, insert |Phi+>_{i1,S}] -> U(S,E) ->
  [slot2: keep o2, insert |Phi+>_{i2,S}] -> U(S,E) -> final o3 -> trace E.
Process-tensor Choi Upsilon on (o1,i1,o2,i2,o3) [5 qubits]. NON-MARKOVIANITY witness = negativity across
the temporal memory cut {o1,i1 | o2,i2,o3} (the memory E correlates slot-1 with the later slots; Markovian
g=0 -> this factorizes -> 0).

TRUNCATION (the real test): operator-Schmidt-decompose Upsilon across the memory cut and keep only chi
terms (= MPO bond-dimension chi truncation of the memory line). For each chi report:
  - RAW MPO truncation: min eigenvalue (does positivity break?) and the witness value on the (Hermitized)
    raw operator.
  - LPDO-style positivity-RESTORED truncation: clip to PSD, renormalize, then the witness value.
This directly tests the literature's positivity-vs-truncation claim AND measures witness survival vs chi.

SEALED GATE (predeclared):
  (S1) full-bond witness > 0 for quantum non-Markovian (g>0) and ~0 for Markovian (g=0)  [construction valid]
  (S2) RAW MPO truncation breaks positivity at some chi < full (min eigenvalue < -1e-6)   [literature claim]
  (S3) LPDO positivity-restored truncation stays PSD (min eigenvalue >= -1e-9) at all chi
  Report witness(chi) for raw and LPDO; the smallest chi keeping >=50% of full witness. Verdict as-is.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from scipy.linalg import expm

HERE = Path(__file__).resolve().parent
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.array([[1, 0], [0, -1]], complex)
PHIp = np.array([1, 0, 0, 1], complex) / np.sqrt(2)
PHIp_rho = np.outer(PHIp, PHIp.conj())


def kron(*ops):
    M = np.array([[1]], complex)
    for o in ops:
        M = np.kron(M, o)
    return M


def embed_op(U, targets, n):
    """Embed operator U (acting on len(targets) qubits, in the given target order) into n qubits."""
    k = len(targets)
    dU = 2 ** k
    Ut = U.reshape([2] * k + [2] * k)               # [out..., in...]
    full = np.zeros((2 ** n, 2 ** n), complex)
    idx = np.arange(2 ** n).reshape([2] * n)
    from itertools import product as iproduct
    for outs in iproduct(range(2), repeat=k):
        for ins in iproduct(range(2), repeat=k):
            amp = Ut[tuple(outs) + tuple(ins)]
            if amp == 0:
                continue
            sl_out = [slice(None)] * n
            sl_in = [slice(None)] * n
            for t, o, i in zip(targets, outs, ins):
                sl_out[t] = o; sl_in[t] = i
            rows = idx[tuple(sl_out)].ravel()
            cols = idx[tuple(sl_in)].ravel()
            full[rows, cols] += amp
    return full


def ptrace(rho, n, keep):
    dims = [2] * n
    rho = rho.reshape(dims + dims)
    out = [i for i in range(n) if i not in keep]
    for ax in sorted(out, reverse=True):
        rho = np.trace(rho, axis1=ax, axis2=ax + (rho.ndim // 2))
    d = 2 ** len(keep)
    return rho.reshape(d, d)


def negativity_cut(rho, n, A):
    """negativity across bipartition A | rest of an n-qubit operator rho."""
    t = rho.reshape([2] * n + [2] * n)
    perm = list(range(2 * n))
    for a in A:
        perm[a], perm[a + n] = perm[a + n], perm[a]
    pt = np.transpose(t, perm).reshape(2 ** n, 2 ** n)
    pt = 0.5 * (pt + pt.conj().T)
    w = np.linalg.eigvalsh(pt)
    return float(np.sum(np.abs(w[w < 0])))


def min_eig(rho):
    rho = 0.5 * (rho + rho.conj().T)
    return float(np.linalg.eigvalsh(rho)[0])


def build_pt_k2(g, delta, p):
    """k=2 process tensor Choi on (o1,i1,o2,i2,o3); system qubit + 2-qubit env memory."""
    # 3-qubit step unitary on (S,E0,E1): S-E coupling (memory) g + local rotations delta
    H = (g * (kron(X, X, I2) + kron(X, I2, X)) + delta * kron(Y, I2, I2)
         + delta * (kron(I2, Y, I2) + kron(I2, I2, Y)))
    U = expm(-1j / 2 * H)                              # 8x8 on (S,E0,E1)

    def depolS(state, n, sidx):
        """depolarize the system qubit (index sidx) by p (acts on full state, partial)."""
        rho_full = state
        # depol on one qubit: (1-p) rho + p (I/2) ⊗ Tr_S rho  -- implement via Kraus
        Ks = [np.sqrt(1 - 3 * p / 4) * I2, np.sqrt(p / 4) * X, np.sqrt(p / 4) * Y, np.sqrt(p / 4) * Z]
        out = np.zeros_like(rho_full)
        for K in Ks:
            Kf = embed_op(K, [sidx], n)
            out = out + Kf @ rho_full @ Kf.conj().T
        return out

    plus = np.array([1, 1], complex) / np.sqrt(2)
    rhoS = np.outer(plus, plus.conj())
    rhoE = np.outer(np.array([1, 0, 0, 0], complex), np.array([1, 0, 0, 0], complex))  # |00>
    # registers: [S,E0,E1] = 3 qubits
    st = kron(rhoS, rhoE)
    st = embed_op(U, [0, 1, 2], 3) @ st @ embed_op(U, [0, 1, 2], 3).conj().T
    st = depolS(st, 3, 0)
    # slot1: o1 = S (index0); insert |Phi+>_{i1,Snew}. registers -> [o1,E0,E1, i1,S] (5)
    st = np.kron(st, PHIp_rho)                          # [o1,E0,E1,i1,S]
    U2 = embed_op(U, [4, 1, 2], 5)                      # U on (S=4,E0=1,E1=2)
    st = U2 @ st @ U2.conj().T
    st = depolS(st, 5, 4)
    # slot2: o2 = S (index4); insert |Phi+>_{i2,Snew}. registers -> [o1,E0,E1,i1,o2, i2,S] (7)
    st = np.kron(st, PHIp_rho)                          # [o1,E0,E1,i1,o2,i2,S]
    U3 = embed_op(U, [6, 1, 2], 7)
    st = U3 @ st @ U3.conj().T
    st = depolS(st, 7, 6)
    # final o3 = S (index6). trace E0,E1 (indices1,2). keep [o1(0),i1(3),o2(4),i2(5),o3(6)]
    Ups = ptrace(st, 7, keep=[0, 3, 4, 5, 6])
    Ups = 0.5 * (Ups + Ups.conj().T)
    return Ups / np.trace(Ups).real                    # 5-qubit (o1,i1,o2,i2,o3)


def op_schmidt_truncate(Ups, nA, n, chi, restore_psd):
    """Operator-Schmidt-truncate Upsilon across cut A=first nA qubits | rest, keep chi terms (MPO bond)."""
    dA, dB = 2 ** nA, 2 ** (n - nA)
    # reshape [aA aB ; a'A a'B] -> matrix M[(aA a'A),(aB a'B)]
    t = Ups.reshape(dA, dB, dA, dB)
    M = np.transpose(t, (0, 2, 1, 3)).reshape(dA * dA, dB * dB)
    Usv, s, Vh = np.linalg.svd(M, full_matrices=False)
    s2 = s.copy(); s2[chi:] = 0
    Mc = (Usv * s2) @ Vh
    tc = Mc.reshape(dA, dA, dB, dB)
    Ups_c = np.transpose(tc, (0, 2, 1, 3)).reshape(dA * dB, dA * dB)
    Ups_c = 0.5 * (Ups_c + Ups_c.conj().T)
    if restore_psd:
        w, V = np.linalg.eigh(Ups_c)
        w = np.clip(w, 0, None)
        Ups_c = (V * w) @ V.conj().T
    tr = np.trace(Ups_c).real
    return Ups_c / tr if abs(tr) > 1e-12 else Ups_c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--g', type=float, default=1.4)
    ap.add_argument('--delta', type=float, default=np.pi / 3)
    ap.add_argument('--p', type=float, default=0.02)
    a = ap.parse_args()
    n = 5                                               # (o1,i1,o2,i2,o3)
    cutA = [0, 1]                                       # {o1,i1} | {o2,i2,o3}  (memory cut)

    Ups_q = build_pt_k2(a.g, a.delta, a.p)
    Ups_mk = build_pt_k2(0.0, a.delta, a.p)            # Markovian
    neg_full = negativity_cut(Ups_q, n, cutA)
    neg_mk = negativity_cut(Ups_mk, n, cutA)

    chis = [1, 2, 3, 4, 6, 8, 12, 16]
    raw, lpdo = {}, {}
    for chi in chis:
        Ur = op_schmidt_truncate(Ups_q, len(cutA), n, chi, restore_psd=False)
        Ul = op_schmidt_truncate(Ups_q, len(cutA), n, chi, restore_psd=True)
        raw[chi] = dict(neg=negativity_cut(Ur, n, cutA), min_eig=min_eig(Ur))
        lpdo[chi] = dict(neg=negativity_cut(Ul, n, cutA), min_eig=min_eig(Ul))
    raw_breaks_psd = any(raw[c]['min_eig'] < -1e-6 for c in chis)
    lpdo_psd_ok = all(lpdo[c]['min_eig'] >= -1e-9 for c in chis)
    chi50 = next((c for c in chis if neg_full > 1e-9 and lpdo[c]['neg'] >= 0.5 * neg_full), None)

    S1 = bool(neg_full > 0.02 and neg_mk <= 0.005)
    S2 = bool(raw_breaks_psd)
    S3 = bool(lpdo_psd_ok)
    verdict = 'CONFIRM' if (S1 and S2 and S3) else 'PARTIAL'

    res = dict(artifact='APEX_pt_representation_truncation', g=a.g, delta=a.delta, p=a.p, n=n,
               memory_cut='{o1,i1}|{o2,i2,o3}', full_bond=2 ** len(cutA) * 2 ** len(cutA),
               negativity_full=neg_full, negativity_markovian=neg_mk,
               raw_mpo_truncation={str(c): raw[c] for c in chis},
               lpdo_truncation={str(c): lpdo[c] for c in chis},
               raw_breaks_positivity=raw_breaks_psd, lpdo_stays_psd=lpdo_psd_ok,
               min_chi_lpdo_keeps_50pct=chi50,
               gate=dict(S1_construction_valid=S1, S2_raw_breaks_psd=S2, S3_lpdo_psd_ok=S3),
               verdict=verdict,
               note=('REAL (MPO bond-dimension) truncation of the memory line of a k=2 process tensor. '
                     'RAW operator-Schmidt (MPO) truncation breaks positivity (literature claim) -> witness '
                     'on it invalid; LPDO-style PSD-restored truncation stays a valid state. Reports the '
                     'temporal (non-Markovianity) witness value vs memory bond chi for both. Directly '
                     'answers the Pillar-A open crux: how much memory bond preserves the witness, and that '
                     'positivity must be enforced for the truncated witness to be meaningful.'))
    json.dump(res, open(HERE / 'apex_pt_representation_truncation.json', 'w'), indent=2)
    print(f"[ptt] negativity full(non-Markov)={neg_full:.4f}  Markovian={neg_mk:.4f}")
    print(f"[ptt] RAW  chi->(neg,min_eig): " + ", ".join(f"{c}:({raw[c]['neg']:.3f},{raw[c]['min_eig']:.3f})" for c in chis))
    print(f"[ptt] LPDO chi->(neg,min_eig): " + ", ".join(f"{c}:({lpdo[c]['neg']:.3f},{lpdo[c]['min_eig']:.3f})" for c in chis))
    print(f"[ptt] raw_breaks_psd={raw_breaks_psd}  lpdo_psd_ok={lpdo_psd_ok}  min_chi_lpdo_50%={chi50}")
    print(f"[ptt] gate S1={S1} S2={S2} S3={S3} -> {verdict}")


if __name__ == '__main__':
    main()
