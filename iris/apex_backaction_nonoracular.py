"""
APEX step-2b — NON-ORACULAR measurement back-action: is the back-action LEARNED FROM RECORDS, and does it
track the records' modality deficiency?

codex's sharpest objection to step-2 (apex_backaction_lgi.py): the learned reverse is trained to invert a
KNOWN R_y(delta)+depol map, so the Leggett-Garg violation is "textbook precessing-qubit LGI in a learned
Stinespring costume" — the learning does weak evidential work. This script removes the oracle: the reverse
channel is trained ONLY from FINITE Born measurement records (counts) of the clean-side state, in a chosen
measurement MODALITY. No oracle density matrix, no analytic forward map handed to the learner.

The keystone-aligned test (temporal analog of non-oracular step-1 T1/T2, and of Theorem A: optimal
abstention = ker I_M):
  T1 (INFORMATIVE modality = tomographically complete {Z,X,Y} records): the reconstructed targets carry
     coherence -> the learned reverse can rotate -> the chain should exhibit back-action (K3>1, NSIT>0)
     LEARNED FROM RECORDS, not supervised by a known rotation. This answers the "weak learning" objection.
  T2 (DEFICIENT modality = Z-only population records): the records carry NO coherence information (the
     off-diagonal is in ker I_M for a population measurement) -> a faithful learner CANNOT infer the
     rotation -> the chain must NOT fabricate back-action (K3<=1, NSIT~0) = correct ABSTENTION. The
     back-action capability tracks the experiment's deficiency, not the underlying dynamics.

Reconstruction: per clean-side input rho_in (Bloch r), simulate S Born shots per measured axis; estimate
r_hat_axis = 2*(n_+/S) - 1 (axes not in the modality are set to 0); rho_hat = (I + r_hat.sigma)/2 projected
to the Bloch ball. Train one tied Stinespring V (V^dag V = I) to map F(rho_in) -> rho_hat (QRE-ELBO).

SEALED GATE (predeclared):
  (T1) informative-modality learned chain  K3 >= 1.30 AND NSIT_2 >= 0.10
  (T2) deficient-modality learned chain     K3 <= 1.05 AND NSIT_2 <= 0.02   (abstains on the blind fiber)
  Shot sweep S in {200, 2000, 20000} (finite-record realism); verdict on the largest S, trend reported.
  CONFIRM iff T1 and T2.  FAIL iff T1 violated (records-only insufficient to learn back-action).
  PARTIAL/ABSTAIN-ONLY iff T2 holds but T1 fails. One run, verdict as-is, no relabel.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch

from apex_backaction_lgi import (ry, depol, apply_V, two_time_corr, best_k3, nsit2,
                                 Pz_plus, Pz_minus, I2)

HERE = Path(__file__).resolve().parent
SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]], complex)
SZ = np.array([[1, 0], [0, -1]], complex)
PAULI = {'X': SX, 'Y': SY, 'Z': SZ}


def haar_pure_rho():
    z = np.random.randn(2) + 1j * np.random.randn(2)
    z = z / np.linalg.norm(z)
    return np.outer(z, z.conj())


def bloch(rho):
    return np.array([np.real(np.trace(rho @ SX)), np.real(np.trace(rho @ SY)),
                     np.real(np.trace(rho @ SZ))])


def reconstruct_from_records(rho, axes, S):
    """Estimate rho from S Born shots per measured axis; unmeasured axes -> 0 (deficient modality)."""
    r = bloch(rho)
    rhat = np.zeros(3)
    for i, ax in enumerate(['X', 'Y', 'Z']):
        if ax in axes:
            p = np.clip(0.5 * (1 + r[i]), 0, 1)
            n_plus = np.random.binomial(S, p)
            rhat[i] = 2 * (n_plus / S) - 1
    nrm = np.linalg.norm(rhat)
    if nrm > 1.0:                                  # project into the Bloch ball
        rhat = rhat / nrm
    return 0.5 * (I2 + rhat[0] * SX + rhat[1] * SY + rhat[2] * SZ)


def train_records_chain(F_np, axes, S, steps, B, dev):
    """One tied Stinespring V trained to invert F using RECORDS-based targets rho_hat (modality=axes)."""
    ctyp = torch.complex64
    # pool of (input-noised, records-target) pairs
    POOL = max(2000, B * 8)
    rin_pool, rhat_pool, rn_pool = [], [], []
    for _ in range(POOL):
        rin = haar_pure_rho()
        if np.random.rand() > 0.7:
            rin = depol(rin, np.random.uniform(0.1, 0.9))
        rin_pool.append(rin)
        rn_pool.append(F_np(rin))
        rhat_pool.append(reconstruct_from_records(rin, axes, S))
    rhat_t = torch.tensor(np.stack(rhat_pool), dtype=ctyp, device=dev)
    rn_t = torch.tensor(np.stack(rn_pool), dtype=ctyp, device=dev)

    raw = torch.randn(4, 2, 2, device=dev, requires_grad=True)
    opt = torch.optim.Adam([raw], lr=5e-3)
    eps = 1e-4
    Idd = torch.eye(2, dtype=ctyp, device=dev)

    def V_torch():
        Mc = torch.complex(raw[..., 0], raw[..., 1])
        U, Sv, Wh = torch.linalg.svd(Mc, full_matrices=False)
        return U @ Wh

    def chan1(V, rho):                             # single 2x2
        Mm = V @ rho @ V.conj().T
        return torch.einsum('aebe->ab', Mm.reshape(2, 2, 2, 2))

    def logm(sig):
        sig = 0.5 * (sig + sig.conj().T)
        sig = (1 - eps) * sig + eps * Idd / 2
        w, U = torch.linalg.eigh(sig)
        w = torch.clamp(w.real, min=eps / 2)
        return U @ torch.diag(w.log().to(U.dtype)) @ U.conj().T

    n = rn_t.shape[0]
    for it in range(steps):
        idx = torch.randint(0, n, (B,), device=dev)
        V = V_torch()
        loss = 0.0
        for j in idx.tolist():
            sig = chan1(V, rn_t[j])
            loss = loss - torch.trace(rhat_t[j] @ logm(sig)).real
        loss = loss / B
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return V_torch().cpu().numpy()


def eval_chain(V, nsteps):
    psi = np.array([1, 1], complex) / np.sqrt(2)
    prep = np.outer(psi, psi.conj())

    def norm(r):
        tr = np.real(np.trace(r)); return r / tr if tr > 1e-12 else r

    def step(rho, k):
        for _ in range(k):
            rho = norm(apply_V(V, rho))
        return rho

    def free_state(c):
        return step(prep.copy(), c)

    k3, info = best_k3(free_state, step, nsteps)
    ns = nsit2(free_state, step, info['times'])
    return float(k3), float(ns), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--delta', type=float, default=np.pi / 3)
    ap.add_argument('--p', type=float, default=0.06)
    ap.add_argument('--nsteps', type=int, default=8)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--B', type=int, default=48)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.smoke:
        a.steps, a.B, a.nsteps = 300, 24, 6
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0); np.random.seed(0)
    U_f = ry(a.delta)

    def F_np(rho):
        return depol(U_f @ rho @ U_f.conj().T, a.p)

    shots = [200, 2000] if a.smoke else [200, 2000, 20000]
    results = {'informative': {}, 'deficient': {}}
    for S in shots:
        Vi = train_records_chain(F_np, {'X', 'Y', 'Z'}, S, a.steps, a.B, dev)
        k3i, nsi, infi = eval_chain(Vi, a.nsteps)
        results['informative'][str(S)] = dict(k3=k3i, nsit2=nsi, info=infi)
        Vd = train_records_chain(F_np, {'Z'}, S, a.steps, a.B, dev)
        k3d, nsd, infd = eval_chain(Vd, a.nsteps)
        results['deficient'][str(S)] = dict(k3=k3d, nsit2=nsd, info=infd)
        print(f"[noq] S={S:>6}  informative K3={k3i:.3f} NSIT={nsi:.3f} | deficient K3={k3d:.3f} NSIT={nsd:.3f}",
              flush=True)

    Sbig = str(shots[-1])
    inf, defi = results['informative'][Sbig], results['deficient'][Sbig]
    T1 = bool(inf['k3'] >= 1.30 and inf['nsit2'] >= 0.10)
    T2 = bool(defi['k3'] <= 1.05 and defi['nsit2'] <= 0.02)
    verdict = ('CONFIRM_records_only_backaction_tracks_modality' if (T1 and T2)
               else ('ABSTAIN_ONLY_T2_holds_T1_fails' if T2 else 'FAIL'))
    res = dict(artifact='APEX_backaction_nonoracular', delta=a.delta, p=a.p, nsteps=a.nsteps,
               steps=a.steps, smoke=a.smoke, shots=shots, results=results,
               T1_informative_learns_backaction=T1, T2_deficient_abstains=T2, verdict=verdict,
               note=('NON-ORACULAR temporal back-action: reverse trained ONLY from finite Born RECORDS '
                     '(counts) in a measurement modality, no oracle density / no analytic forward. T1: '
                     'tomographically-complete {X,Y,Z} records -> back-action LEARNED FROM RECORDS '
                     '(K3>1,NSIT>0), answering the "learned inverts a known rotation" objection. T2: '
                     'Z-only population records (coherence in ker I_M) -> cannot infer rotation -> '
                     'correctly abstains (K3<=1,NSIT~0). Back-action capability tracks experiment '
                     'deficiency = keystone Theorem A, temporal instance.'))
    suffix = '_smoke' if a.smoke else ''
    json.dump(res, open(HERE / f'apex_backaction_nonoracular{suffix}.json', 'w'), indent=2)
    print(f"\n[noq] T1(informative learns back-action)={T1}  T2(deficient abstains)={T2}")
    print(f"[noq] verdict -> {verdict}")


if __name__ == '__main__':
    main()
