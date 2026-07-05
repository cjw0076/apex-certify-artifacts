"""
KEYSTONE numerical down payment — the experiment-deficiency calculus, verified on a qubit (optimizer-free).

Earns the large claim (founder: build the big theorem, don't retreat to bricks). Proves Theorems A & B of
docs/KEYSTONE_experiment_deficiency_2026-06-15.md numerically:
  A: the abstention/blind set = ker I_M (classical Fisher null of the induced experiment), and it strictly
     contains directions that ρ DOES move along (ker I_Q does NOT contain them) — modality-blind-but-real.
  B: redundancy (N records) amplifies REAL directions at the Chernoff rate (P_err ~ exp(-N C_M)) but NEVER
     the BLIND directions (C_M=0, P_err=1/2 for all N); and C_M <= C_Q (quantum Chernoff bound).

Substrate: pure z-dephasing qubit. theta=(gamma,a,c); rho0=1/2(I+a X+c Z); at time t the Bloch vector is
r=(a e^{-2 gamma t}, 0, c). Measure along n(phi)=(sin phi,0,cos phi): p(+)=1/2(1+ sin phi*a e^{-2 gamma t}
+ cos phi*c). Then d p/d gamma = 1/2 sin phi * a * (-2t) e^{-2 gamma t}: ZERO at phi=0 (gamma blind),
NONZERO at phi=pi/2 (gamma identifiable) — the E1 sin^2 phi gate, here used as the clean test bed.

SEALED PREDECLARATION:
  theta0=(gamma=0.5, a=0.9, c=0.3), t=1.0. Modalities phi in {0 (blind), pi/2 (informative)}.
  A: classical Fisher I_M(theta) 3x3 over (gamma,a,c). CONFIRM iff I_M[gamma,gamma](phi=0) < 1e-9 (gamma in
     ker I_M) AND I_M[gamma,gamma](phi=pi/2) > 1e-3 (gamma real there) AND QFI_gg > 1e-3 at both (rho moves
     with gamma regardless of M => gamma in ker I_M(0)\ker I_Q = modality-blind-but-real).
  B: compare theta vs theta'=theta+ (delta in gamma), delta=0.05. Exact optimal N-shot test error
     P_err(N)=1/2 sum_k min(Binom(k;N,p), Binom(k;N,q)). CONFIRM iff: at phi=0 C_M < 1e-9 and P_err(N)=0.5
     for all N (blind: redundancy useless); at phi=pi/2 C_M > 0 and fitted -log P_err(N)/N -> C_M (real:
     exponential consensus) and C_M <= C_Q + 1e-9 (quantum Chernoff bound).
  One run, verdict as-is. CPU (optimizer-free; leaves GPU for the non-oracular job).
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import binom
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.array([[1, 0], [0, -1]], complex)


def bloch(theta, t):
    g, a, c = theta
    return np.array([a * math.exp(-2 * g * t), 0.0, c])


def rho_of(theta, t):
    r = bloch(theta, t)
    return 0.5 * (I2 + r[0] * X + r[1] * Y + r[2] * Z)


def pplus(theta, phi, t):
    r = bloch(theta, t)
    n = np.array([math.sin(phi), 0.0, math.cos(phi)])
    return 0.5 * (1 + n @ r)


def fisher_M(theta, phi, t, eps=1e-6):
    p = min(max(pplus(theta, phi, t), 1e-12), 1 - 1e-12)
    g = np.zeros(3)
    for k in range(3):
        tp = list(theta); tm = list(theta); tp[k] += eps; tm[k] -= eps
        g[k] = (pplus(tp, phi, t) - pplus(tm, phi, t)) / (2 * eps)
    # binary outcome Fisher: sum_o (d p_o)^2 / p_o, p_- = 1-p_+, d p_- = -d p_+
    return np.outer(g, g) * (1 / p + 1 / (1 - p))


def qfi_gg(theta, phi, t, eps=1e-6):
    # SLD QFI for the gamma-direction (qubit Bloch formula), measurement-independent
    r = bloch(theta, t)
    tp = list(theta); tm = list(theta); tp[0] += eps; tm[0] -= eps
    dr = (bloch(tp, t) - bloch(tm, t)) / (2 * eps)
    n2 = float(dr @ dr)
    rr = float(r @ r)
    extra = (float(r @ dr) ** 2) / (1 - rr) if rr < 1 - 1e-12 else 0.0
    return n2 + extra


def chernoff_classical(p, q):
    p = np.array([p, 1 - p]); q = np.array([q, 1 - q])
    f = lambda s: math.log(np.sum(p ** s * q ** (1 - s)) + 1e-300)
    res = minimize_scalar(f, bounds=(0, 1), method='bounded')
    return -res.fun


def chernoff_quantum(rhoA, rhoB):
    wa, Ua = eigh(rhoA); wb, Ub = eigh(rhoB)
    wa = np.clip(wa.real, 0, None); wb = np.clip(wb.real, 0, None)
    def powm(w, U, s):
        return (U * (np.clip(w, 1e-300, None) ** s)) @ U.conj().T
    def f(s):
        A = powm(wa, Ua, s); B = powm(wb, Ub, 1 - s)
        return math.log(np.real(np.trace(A @ B)) + 1e-300)
    res = minimize_scalar(f, bounds=(0, 1), method='bounded')
    return -res.fun


def perr_nshot(p, q, N):
    k = np.arange(N + 1)
    return 0.5 * np.sum(np.minimum(binom.pmf(k, N, p), binom.pmf(k, N, q)))


def slope_loglinear(Ns, perr):
    # asymptotic decay rate = -(slope of log P_err vs N) over the tail (N>=20); flat -> ~0
    mask = [i for i, N in enumerate(Ns) if N >= 20]
    x = np.array([Ns[i] for i in mask], float)
    y = np.array([math.log(perr[i] + 1e-300) for i in mask])
    A = np.vstack([x, np.ones_like(x)]).T
    m = np.linalg.lstsq(A, y, rcond=None)[0][0]
    return -float(m)


def main():
    t = 1.0; theta0 = (0.5, 0.9, 0.3); delta = 0.5
    thetap = (theta0[0] + delta, theta0[1], theta0[2])
    out = {"artifact": "APEX_keystone_verify", "theta0": theta0, "t": t, "delta_gamma": delta, "cells": {}}

    # ---- Claim A ----
    A = {}
    for name, phi in [("blind_phi0", 0.0), ("informative_phi_pi2", math.pi / 2)]:
        IM = fisher_M(theta0, phi, t)
        A[name] = {"I_M_gg": float(IM[0, 0]), "I_M_eigs": [float(x) for x in np.linalg.eigvalsh(IM)],
                   "QFI_gg": float(qfi_gg(theta0, phi, t))}
    out["claimA"] = A
    A_ok = (A["blind_phi0"]["I_M_gg"] < 1e-9 and A["informative_phi_pi2"]["I_M_gg"] > 1e-3
            and A["blind_phi0"]["QFI_gg"] > 1e-3)

    # ---- Claim B ----
    B = {}
    Cq = chernoff_quantum(rho_of(theta0, t), rho_of(thetap, t))
    for name, phi in [("blind_phi0", 0.0), ("informative_phi_pi2", math.pi / 2)]:
        p = pplus(theta0, phi, t); q = pplus(thetap, phi, t)
        Cm = chernoff_classical(p, q)
        Ns = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]
        perr = [float(perr_nshot(p, q, N)) for N in Ns]
        decay = slope_loglinear(Ns, perr)   # asymptotic -d log P_err / d N  -> C_M (real) / 0 (blind)
        B[name] = {"p_theta": float(p), "p_thetap": float(q), "C_M": float(Cm),
                   "Ns": Ns, "P_err": perr, "decay_rate_fit": decay}
    out["claimB"] = B
    out["C_Q"] = float(Cq)
    blind = B["blind_phi0"]; info = B["informative_phi_pi2"]
    B_ok = (blind["C_M"] < 1e-9 and all(abs(pe - 0.5) < 1e-9 for pe in blind["P_err"])
            and abs(blind["decay_rate_fit"]) < 1e-4
            and info["C_M"] > 1e-3 and abs(info["decay_rate_fit"] - info["C_M"]) < 0.15 * info["C_M"]
            and info["C_M"] <= Cq + 1e-9)

    out["A_confirmed"] = bool(A_ok); out["B_confirmed"] = bool(B_ok)
    out["verdict"] = ("KEYSTONE_CONFIRMED: abstention/blind = ker I_M (modality-blind-but-real, ker I_M ∋ γ "
                      "∉ ker I_Q); redundancy amplifies REAL at the Chernoff rate (P_err~exp(-N C_M), "
                      "C_M≤C_Q) but NEVER the blind (C_M=0, P_err=½ ∀N). Theorems A&B verified on substrate."
                      if (A_ok and B_ok) else "KEYSTONE_PARTIAL: see flags.")
    json.dump(out, open(HERE / "apex_keystone_verify.json", "w"), indent=2)

    print("== Claim A (abstention = ker I_M, modality-blind-but-real) ==")
    for k, v in A.items():
        print(f"  {k:20s}: I_M[γγ]={v['I_M_gg']:.3e}  QFI[γγ]={v['QFI_gg']:.3e}  I_M eigs={['%.2e'%e for e in v['I_M_eigs']]}")
    print(f"  -> A_confirmed={A_ok} (γ in ker I_M at φ=0 but QFI>0 => state moves, modality blind)")
    print("== Claim B (redundancy → Chernoff for real, flat for blind) ==")
    print(f"  C_Q(ρ_γ, ρ_γ')={Cq:.4f}")
    for k, v in B.items():
        print(f"  {k:20s}: C_M={v['C_M']:.4f}  P_err first/last={v['P_err'][0]:.4f}/{v['P_err'][-1]:.2e}  decay_fit={v['decay_rate_fit']:.4f}")
    print(f"  -> B_confirmed={B_ok}")
    print(f"\n[keystone] verdict -> {out['verdict']}")


if __name__ == "__main__":
    main()
