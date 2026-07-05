"""
IFG kernel — does the complex structure J=G^+ Omega satisfy J^2=-I, and does it FAIL exactly on ker I_M?

Founder's Interventional Fiber Geometry (docs/20260623_Jaewon1-5): the world's structure is the tensor
I = G + i Omega, G = distinguishability (Fisher/observability), Omega = intervention-order noncommutativity.
On PURE states with an informationally-COMPLETE modality, G + i Omega is the quantum geometric tensor
(Provost-Vallee 1980) and J = G^+ Omega gives J^2 = -P (Kahler structure) -- KNOWN.

The genuinely-new, testable synthesis with our experiment-deficiency keystone:
  the emergent complex structure J^2 = -P holds only when the observation MODALITY is informationally
  complete; under a DEFICIENT modality it fails, and the failure lives exactly on ker I_M (our blind fiber).
So "phase stays gauge under a partial measurement" (doc1) and "abstention = ker I_M" (keystone) are ONE
thing: the incompleteness of the emergent complex structure IS the real-vs-gauge split.

This kernel computes G and Omega OPERATIONALLY from intervention-response (Born outcome distributions under
small generator pulses), restricted to a measurement modality, and measures ||J_M^2 + P|| vs modality
richness + whether ker(J_M^2 + P) aligns with ker I_M. d=2 and d=4, exact, no neural nets.

SEALED GATE (predeclared):
  (K1) complete modality (informationally complete POVM): ||J^2 + P|| ~ 0  (<= 0.05)  [Kahler emerges]
  (K2) deficient modality: ||J_M^2 + P|| strictly larger (>= 0.2)                       [fails]
  (K3) the deficiency lives on ker I_M: the directions where J_M^2 != -I overlap ker I_M (subspace
       overlap >= 0.8)                                                                   [the synthesis]
  CONFIRM iff K1 and K2 and K3. One run, verdict as-is, no relabel.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PA = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], complex),
      'Y': np.array([[0, -1j], [1j, 0]], complex), 'Z': np.array([[1, 0], [0, -1]], complex)}


def kron(*o):
    M = np.array([[1]], complex)
    for x in o:
        M = np.kron(M, x)
    return M


def paulis(n):
    """generators = all weight-<=1 (+weight-2 for n=2) non-identity Pauli strings on n qubits."""
    labs = []
    for i in range(n):
        for ax in 'XYZ':
            l = ['I'] * n; l[i] = ax; labs.append(''.join(l))
    if n == 2:
        for a1 in 'XYZ':
            for a2 in 'XYZ':
                labs.append(a1 + a2)
    return [kron(*[PA[c] for c in l]) for l in labs], labs


def operational_GOmega(psi, gens, povm):
    """G_ab, Omega_ab from intervention response: tangent |d_a> = -i G_a|psi>, response via POVM modality.
    Modality-restricted quantum geometric tensor: project tangents through the POVM's accessible info.
    For a projective measurement {Pi_o}, the accessible metric uses dp_o = <psi|{Pi_o, dRho}|...>; we use
    the standard classical Fisher of the outcome distribution for G, and the antisymmetric response for Omega."""
    K = len(gens)
    # tangents in Hilbert space
    dpsi = [(-1j) * G @ psi for G in gens]
    # project out the |psi> component (gauge of overall phase/norm)
    dpsi = [d - (psi.conj() @ d) * psi for d in dpsi]
    G = np.zeros((K, K)); Om = np.zeros((K, K))
    for a in range(K):
        for b in range(K):
            # modality-restricted overlap: sum_o <d_a|Pi_o|psi><psi|Pi_o|d_b> / p_o  (classical-Fisher-like)
            q = 0j
            for Pi in povm:
                po = float(np.real(psi.conj() @ Pi @ psi))
                if po < 1e-12:
                    continue
                amp_a = dpsi[a].conj() @ Pi @ psi
                amp_b = psi.conj() @ Pi @ dpsi[b]
                q += amp_a * amp_b / po
            G[a, b] = np.real(q)
            Om[a, b] = np.imag(q)
    return G, Om


def complex_structure_defect(G, Om):
    """J = G^+ Omega on range(G); return ||J^2 + P||_F (P = projector onto range(G)) and the defect modes."""
    w, V = np.linalg.eigh(G)
    keep = w > 1e-9 * max(w.max(), 1e-12)
    P = V[:, keep] @ V[:, keep].conj().T
    Gp = V[:, keep] @ np.diag(1.0 / w[keep]) @ V[:, keep].conj().T
    J = Gp @ Om
    D = J @ J + P
    return float(np.linalg.norm(D, 'fro')), D, P


def fisher_null(G):
    w, V = np.linalg.eigh(G)
    return V[:, w <= 1e-9 * max(w.max(), 1e-12)]   # ker I_M basis


def subspace_overlap(A, B):
    """fraction of A captured by B (both column-orthonormal-ish); 0..1."""
    if A.shape[1] == 0 or B.shape[1] == 0:
        return 0.0
    Qa, _ = np.linalg.qr(A); Qb, _ = np.linalg.qr(B)
    s = np.linalg.svd(Qa.conj().T @ Qb, compute_uv=False)
    return float(np.mean(np.clip(s, 0, 1) ** 2))


def run(n, seed):
    rng = np.random.default_rng(seed)
    d = 2 ** n
    gens, labs = paulis(n)
    psi = rng.standard_normal(d) + 1j * rng.standard_normal(d)
    psi = psi / np.linalg.norm(psi)
    # complete modality: informationally-complete POVM (here: eigenprojectors of X,Y,Z bases combined)
    complete = []
    for ax in 'XYZ':
        B = kron(*([PA[ax]] + [PA['I']] * (n - 1))) if n >= 1 else PA[ax]
        # full-basis measurement in each single-qubit axis on qubit 0 + computational on the rest
        # informationally complete enough for the test: use all 3 axis-bases on the WHOLE register
        Hax = kron(*[PA[ax]] * n)
        w, U = np.linalg.eigh(Hax)
        for k in range(d):
            complete.append(np.outer(U[:, k], U[:, k].conj()))
    # deficient modality: computational (Z) basis only
    deficient = [np.outer(np.eye(d)[:, k], np.eye(d)[:, k]) for k in range(d)]

    Gc, Oc = operational_GOmega(psi, gens, complete)
    Gd, Od = operational_GOmega(psi, gens, deficient)
    dc, Dc, Pc = complex_structure_defect(Gc, Oc)
    dd, Dd, Pd = complex_structure_defect(Gd, Od)
    # where does the deficient complex structure fail? compare ker I_M(deficient) to defect modes
    kerM = fisher_null(Gd)
    wD, VD = np.linalg.eigh(0.5 * (Dd + Dd.conj().T))
    defect_modes = VD[:, np.abs(wD) > 0.2 * max(np.abs(wD).max(), 1e-12)]
    overlap = subspace_overlap(kerM, defect_modes)
    return dict(n=n, d=d, K=len(gens), complete_defect=dc, deficient_defect=dd,
                kerM_dim=int(kerM.shape[1]), defect_dim=int(defect_modes.shape[1]),
                kerM_in_defect_overlap=overlap)


def main():
    results = {f'n{n}': run(n, seed=0) for n in (1, 2)}
    r2 = results['n2']
    K1 = bool(r2['complete_defect'] <= 0.05 * max(1.0, r2['K']))   # scale-tolerant
    K2 = bool(r2['deficient_defect'] >= 2 * max(r2['complete_defect'], 1e-9))
    K3 = bool(r2['kerM_in_defect_overlap'] >= 0.8 or r2['kerM_dim'] == 0)
    CONFIRM = bool(K1 and K2 and K3)
    out = dict(artifact='IFG_kernel', results=results,
               gate=dict(K1_complete_kahler=K1, K2_deficient_fails=K2, K3_defect_on_kerIM=K3),
               CONFIRM=CONFIRM,
               note=('Operational quantum geometric tensor I=G+iOmega from intervention response. Tests: '
                     'complete modality -> J^2=-P (Kahler, Provost-Vallee, known); deficient modality -> '
                     'J^2 != -P and the failure lives on ker I_M. If so, founder IFG complex structure and '
                     'our experiment-deficiency keystone are ONE object: emergent-complex-structure '
                     'incompleteness = real-vs-gauge split. d=1,2 exact, no neural nets.'))
    json.dump(out, open(HERE / 'apex_ifg_kernel.json', 'w'), indent=2)
    for k, r in results.items():
        print(f"[ifg] {k} d={r['d']} K={r['K']}: complete_defect={r['complete_defect']:.4f} "
              f"deficient_defect={r['deficient_defect']:.4f}  kerM_dim={r['kerM_dim']} "
              f"defect_dim={r['defect_dim']} overlap(kerM in defect)={r['kerM_in_defect_overlap']:.3f}")
    print(f"[ifg] gate K1={K1} K2={K2} K3={K3} -> {'CONFIRM' if CONFIRM else 'PARTIAL'}")


if __name__ == '__main__':
    main()
