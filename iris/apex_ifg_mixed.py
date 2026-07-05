"""
IFG kernel v2 (mixed/open) — does the emergent complex structure J^2=-I DEGRADE for mixed/open states?

v1 (apex_ifg_kernel.py) showed pure-state G+iOmega = quantum geometric tensor with J^2=-P (Kahler, known),
and that ker I_M carries no complex structure (complementary, not "broken"). Pure states are the KNOWN case.
IFG (founder docs/20260623_Jaewon4) is genuinely new in the OPEN/MIXED regime, where pure-state Kahler can
break. This kernel measures that, with generator redundancy removed (2 independent generators).

Math (no redundancy): for 2 generators G_1,G_2 the symmetric part is the quantum Fisher metric G (via SLD),
the antisymmetric part is the mean Uhlmann curvature Omega (a 2x2 [[0,w],[-w,0]]). J=G^{-1}Omega satisfies
J^2=-I  iff  w^2 = det(G). So
    kappa = w^2 / det(G)
is a scale-free "Kahler compatibility": kappa=1 (pure, complex structure intact) -> kappa<1 (mixed, the
emergent complex structure degrades). The genuinely-new IFG signal = kappa dropping below 1 with mixedness.

SLD: drho = 1/2 (L rho + rho L); generator turn-on drho_a = -i[G_a, rho].
QFI G_ab = 1/2 Re Tr[rho {L_a,L_b}];  mean Uhlmann curvature Omega_ab = (i/4) Tr[rho [L_a,L_b]] (real, antisym).

SEALED GATE (predeclared):
  (M1) pure state (lambda=0): kappa ~ 1 (>= 0.98)                 [Kahler intact = machine check]
  (M2) kappa decreases monotonically as mixedness increases      [complex structure degrades]
  (M3) kappa < 1 strictly for mixed states (kappa(0.5) <= 0.9)    [genuinely-new open-regime signal]
  CONFIRM iff M1 and M2 and M3. One run, verdict as-is, no relabel.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.array([[1, 0], [0, -1]], complex)


def kron(*o):
    M = np.array([[1]], complex)
    for x in o:
        M = np.kron(M, x)
    return M


def sld(rho, drho, eps=1e-12):
    w, U = np.linalg.eigh(0.5 * (rho + rho.conj().T))
    dr = U.conj().T @ drho @ U
    L = np.zeros_like(dr)
    for i in range(len(w)):
        for j in range(len(w)):
            s = w[i] + w[j]
            if s > eps:
                L[i, j] = 2 * dr[i, j] / s
    return U @ L @ U.conj().T


def G_Omega(rho, gens):
    drho = [(-1j) * (G @ rho - rho @ G) for G in gens]
    L = [sld(rho, d) for d in drho]
    K = len(gens)
    G = np.zeros((K, K)); Om = np.zeros((K, K))
    for a in range(K):
        for b in range(K):
            G[a, b] = 0.5 * np.real(np.trace(rho @ (L[a] @ L[b] + L[b] @ L[a])))
            # (i/2) (not i/4) so the normalization matches the QFI's 1/2 -> pure-state Kahler kappa=1
            Om[a, b] = np.real((1j / 2) * np.trace(rho @ (L[a] @ L[b] - L[b] @ L[a])))
    return G, Om


def kappa(rho, gens):
    G, Om = G_Omega(rho, gens)
    detG = G[0, 0] * G[1, 1] - G[0, 1] * G[1, 0]
    w = Om[0, 1]
    return float(w * w / detG) if abs(detG) > 1e-15 else float('nan'), float(np.real(np.trace(rho @ rho)))


def depolarize(rho, lam, d):
    return (1 - lam) * rho + lam * np.eye(d, dtype=complex) / d


def run(n):
    d = 2 ** n
    # pure base state (random-ish but fixed): equal superposition rotated
    psi = np.ones(d, complex) / np.sqrt(d)
    psi[0] += 0.5; psi = psi / np.linalg.norm(psi)
    rho0 = np.outer(psi, psi.conj())
    # 2 independent non-commuting generators
    if n == 1:
        gens = [X, Y]
    else:
        gens = [kron(X, I2), kron(Y, Z)]   # non-commuting, nontrivial MUC on the chosen 2-qubit state
    lams = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
    rows = {}
    for lam in lams:
        k, pur = kappa(depolarize(rho0, lam, d), gens)
        rows[f'{lam:.1f}'] = dict(kappa=k, purity=pur)
    return rows, lams


def main():
    res = {}
    for n in (1, 2):
        rows, lams = run(n)
        res[f'n{n}'] = rows
    r1 = res['n1']
    ks = [r1[f'{l:.1f}']['kappa'] for l in [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]]
    M1 = bool(ks[0] >= 0.98)
    M2 = bool(all(ks[i] >= ks[i + 1] - 1e-6 for i in range(len(ks) - 1)))
    M3 = bool(r1['0.5']['kappa'] <= 0.9)
    CONFIRM = bool(M1 and M2 and M3)
    out = dict(artifact='IFG_mixed_kernel', results=res,
               gate=dict(M1_pure_kahler=M1, M2_monotone_degrade=M2, M3_mixed_breaks=M3),
               CONFIRM=CONFIRM,
               note=('kappa = w^2/det(G) = Kahler compatibility of the operational quantum geometric tensor '
                     '(QFI metric + mean Uhlmann curvature) for 2 independent generators. kappa=1 means the '
                     'emergent complex structure J^2=-I holds (pure-state Kahler, known); kappa<1 means it '
                     'DEGRADES. Genuinely-new IFG regime: open/mixed states. If kappa drops with mixedness, '
                     'the complex structure (QM phase geometry) is itself a resource that decoheres -- a '
                     'measurable beyond the known pure-state quantum geometric tensor.'))
    json.dump(out, open(HERE / 'apex_ifg_mixed.json', 'w'), indent=2)
    for n in (1, 2):
        print(f"[ifgm] n={n}  lambda -> (kappa, purity):")
        for l in ['0.0', '0.1', '0.2', '0.3', '0.5', '0.7', '0.9']:
            r = res[f'n{n}'][l]
            print(f"        lam={l}: kappa={r['kappa']:.4f}  purity={r['purity']:.4f}")
    print(f"[ifgm] gate M1={M1} M2={M2} M3={M3} -> {'CONFIRM' if CONFIRM else 'PARTIAL'}")


if __name__ == '__main__':
    main()
