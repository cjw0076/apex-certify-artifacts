"""
Twin-world game (IFG, founder docs/20260623_Jaewon3,5) — the CONSTRUCTIVE reality criterion:
    a hidden difference is REAL iff some intervention word splits the two worlds' response distributions;
    GAUGE iff NO allowed intervention ever splits them. The minimal splitting word length = causal depth.
"Theory = the closure of experiments under which no fake twin can be made."

Operational, with actual Born response distributions R_xi(y|w) and Jensen-Shannon divergence between twins.
System qubit S (measured in Z) + a spectator qubit E that no action touches and no measurement reads.
Three twin pairs (rho +- eps*delta):
  - delta = r_z (population):    splits at depth 0 (Z sees it immediately)            -> REAL, ell=0
  - delta = r_x (coherence):     Z-blind at depth 0; an RY rotation (depth 1) reveals -> REAL latent, ell=1
  - delta = spectator E state:   no S-action/measurement ever sees it                 -> GAUGE, never splits
Split-depth = min word length with JS(R_+, R_-) > tau. Equals the causal depth of the difference.

SEALED GATE (predeclared):
  (T1) r_z twins split at depth 0           (JS@depth0 > tau)
  (T2) r_x twins: JS@depth0 ~ 0, split at depth 1   (JS@depth0 <= tau, JS@depth1 > tau)
  (T3) spectator twins: JS = 0 at ALL depths up to L   (gauge: never splits)
  CONFIRM iff T1..T3. One run, verdict as-is, no relabel. Exact, no neural nets.
"""
from __future__ import annotations
import json, itertools
from pathlib import Path
import numpy as np
from scipy.linalg import expm

HERE = Path(__file__).resolve().parent
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.array([[1, 0], [0, -1]], complex)
TAU = 1e-6


def kron(a, b):
    return np.kron(a, b)


def bloch_rho(r):
    return 0.5 * (I2 + r[0] * X + r[1] * Y + r[2] * Z)


def js(p, q):
    p = np.clip(p, 1e-15, None); q = np.clip(q, 1e-15, None)
    m = 0.5 * (p + q)
    kl = lambda a, b: float(np.sum(a * np.log(a / b)))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def response(rho2, word):
    """word = tuple of single-qubit unitaries on S (qubit 0); then measure Z on S. returns [p0,p1]."""
    U = I2
    for u in word:
        U = u @ U
    Uf = kron(U, I2)
    r = Uf @ rho2 @ Uf.conj().T
    # measure S in Z: P(s) = Tr[(|s><s| x I) r]
    p = []
    for s in (0, 1):
        Ps = kron(np.diag([1.0, 0.0] if s == 0 else [0.0, 1.0]).astype(complex), I2)
        p.append(float(np.real(np.trace(Ps @ r))))
    return np.array(p)


def split_depth(rho_p, rho_m, actions, L):
    """min word length with JS(R_+,R_-) > TAU; returns (depth or None, js_by_depth)."""
    js_by_depth = {}
    for k in range(0, L + 1):
        best = 0.0
        for word in itertools.product(actions, repeat=k):
            best = max(best, js(response(rho_p, word), response(rho_m, word)))
        js_by_depth[k] = best
    depth = next((k for k in range(L + 1) if js_by_depth[k] > TAU), None)
    return depth, js_by_depth


def main():
    eps = 0.3
    RY = expm(-1j * (np.pi / 4) * Y)          # RY(pi/2): rotates x <-> z
    actions = [I2, RY]                         # depth = number of RY rotations before measuring
    rS = np.array([0.2, 0.0, 0.3])             # base Bloch of S
    rhoS = bloch_rho(rS)
    rhoE = bloch_rho(np.array([0.0, 0.0, 0.5]))
    base = kron(rhoS, rhoE)

    # twin 1: r_z perturbation
    z_p = kron(bloch_rho(rS + np.array([0, 0, eps])), rhoE)
    z_m = kron(bloch_rho(rS - np.array([0, 0, eps])), rhoE)
    # twin 2: r_x perturbation (coherence)
    x_p = kron(bloch_rho(rS + np.array([eps, 0, 0])), rhoE)
    x_m = kron(bloch_rho(rS - np.array([eps, 0, 0])), rhoE)
    # twin 3: spectator E perturbation (never touched/measured)
    g_p = kron(rhoS, bloch_rho(np.array([0.0, 0.0, 0.5 + eps])))
    g_m = kron(rhoS, bloch_rho(np.array([0.0, 0.0, 0.5 - eps])))

    L = 3
    dz, jz = split_depth(z_p, z_m, actions, L)
    dx, jx = split_depth(x_p, x_m, actions, L)
    dg, jg = split_depth(g_p, g_m, actions, L)

    T1 = bool(dz == 0)
    T2 = bool(jx[0] <= TAU and dx == 1)
    T3 = bool(dg is None and max(jg.values()) <= TAU)
    CONFIRM = bool(T1 and T2 and T3)
    out = dict(artifact='twin_world_game', eps=eps,
               r_z_twin=dict(split_depth=dz, js_by_depth=jz, verdict='REAL ell=0'),
               r_x_twin=dict(split_depth=dx, js_by_depth=jx, verdict='REAL latent ell=1'),
               spectator_twin=dict(split_depth=dg, js_by_depth=jg, verdict='GAUGE never splits'),
               gate=dict(T1_rz_depth0=T1, T2_rx_depth1=T2, T3_spectator_gauge=T3), CONFIRM=CONFIRM,
               note=('Constructive reality criterion: REAL iff some intervention word splits the twins; '
                     'GAUGE iff none ever does; minimal splitting word length = causal depth. r_z splits at '
                     'depth 0, r_x (coherence, Z-blind) splits at depth 1 after a rotation, spectator never '
                     'splits (gauge). Operational Axiom-0 ("real resists reframing") via Born responses + '
                     'JS divergence. Exact, no neural nets.'))
    json.dump(out, open(HERE / 'apex_twin_world.json', 'w'), indent=2)
    print(f"[twin] r_z:  split_depth={dz}  js={[round(jz[k],4) for k in range(L+1)]}  (expect 0)")
    print(f"[twin] r_x:  split_depth={dx}  js={[round(jx[k],4) for k in range(L+1)]}  (expect 1; js@0~0)")
    print(f"[twin] spec: split_depth={dg}  js={[round(jg[k],6) for k in range(L+1)]}  (expect None=gauge)")
    print(f"[twin] gate T1={T1} T2={T2} T3={T3} -> {'CONFIRM' if CONFIRM else 'PARTIAL'}")


if __name__ == '__main__':
    main()
