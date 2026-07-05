"""Part 2 — out-of-family generalization of the E2-B calibrated-identifiability contract, via a size-invariant
GNN/DeepSets law-generator. Does the amortized contract generalize to a DIFFERENT system SIZE, or did it
memorize the 3-node family? (The spec's "amortized GNN law-generator".)

Setup: random N-node open quantum walks (complete-graph Hamiltonian + jump rates + coherent rho0), modality =
population-only early window. Per-node targets at a late time: population (IDENTIFIABLE from the population
history) and rotated-basis (GAUGE — coherence-dependent, underdetermined by population). A size- and
permutation-invariant DeepSets encoder (per-node MLP + mean aggregation) with a heteroscedastic head emits
(mu, log sigma^2) per node per target. Train on N=3; evaluate the calibration sigma_hat/error on the GAUGE
target both in-family (held-out 3-node) and OUT-OF-FAMILY (4-node, unseen size).

PASS = sigma_hat is calibrated on the gauge target out-of-family (sigma/err in [0.5, 2]); report the in->out
gap. Honest negative = the contract is size-specific (scope it, no-launder). CPU; matrix_exp world-gen.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch

torch.manual_seed(0); torch.set_num_threads(1)
cf = torch.complex128
TIMES = torch.linspace(0.3, 4.5, 8, dtype=torch.float64)
TR, TLATE = slice(0, 5), 7                                       # early window (observed) ; late index (target)
HERE = Path(__file__).resolve().parent


def dft(n):
    j = torch.arange(n)
    return (torch.exp(-2j * np.pi * j[:, None] * j[None, :] / n) / np.sqrt(n)).to(cf)


def lind(rho, H, jumps):
    out = -1j * (H @ rho - rho @ H)
    for J in jumps:
        Jd = J.conj().T
        out = out + J @ rho @ Jd - 0.5 * (Jd @ J @ rho + rho @ Jd @ J)
    return out


def evolve(rho0, H, jumps, times, n):
    cols = []
    for k in range(n):
        for l in range(n):
            E = torch.zeros(n, n, dtype=cf); E[k, l] = 1.0
            cols.append(lind(E, H, jumps).reshape(-1))
    L = torch.stack(cols, 1)
    v0 = rho0.reshape(-1)
    return torch.stack([(torch.matrix_exp(L * t) @ v0).reshape(n, n) for t in times])


def pops(rhos):
    return torch.diagonal(rhos.real, dim1=-2, dim2=-1)


def pops_rot(rhos, U):
    return torch.diagonal((U @ rhos @ U.conj().T).real, dim1=-2, dim2=-1)


def rand_world(rng, n):
    H = torch.zeros(n, n, dtype=cf)
    for i in range(n):
        for j in range(i + 1, n):
            c = float(rng.uniform(0.2, 1.0)); H[i, j] = c; H[j, i] = c
    jumps = []
    for i in range(n):
        for j in range(n):
            if i != j and rng.random() < 0.5:
                r = float(rng.uniform(0.05, 0.5)); op = torch.zeros(n, n, dtype=cf); op[j, i] = r ** 0.5
                jumps.append(op)
    psi = torch.tensor(rng.normal(size=n) + 1j * rng.normal(size=n), dtype=cf); psi = psi / psi.norm()
    rhos = evolve(torch.outer(psi, psi.conj()), H, jumps, TIMES, n)
    U = dft(n)
    return pops(rhos), pops_rot(rhos, U)                         # (T, n) each


class DeepSetsHetero(torch.nn.Module):
    """size-invariant: per-node encoder + mean aggregation (rounds) + per-node heteroscedastic head.
    input per node = its early-window population (T_early); output per node = (mu,logvar) for [pop_late; rot_late]."""
    def __init__(s, t_early, h=96):
        super().__init__()
        s.enc = torch.nn.Sequential(torch.nn.Linear(t_early, h), torch.nn.ReLU(), torch.nn.Linear(h, h))
        s.upd = torch.nn.Sequential(torch.nn.Linear(2 * h, h), torch.nn.ReLU(), torch.nn.Linear(h, h))
        s.mu = torch.nn.Linear(h, 2); s.lv = torch.nn.Linear(h, 2)

    def forward(s, x):                                          # x: (batch, n, t_early)
        hh = s.enc(x)
        for _ in range(2):
            agg = hh.mean(1, keepdim=True).expand_as(hh)        # mean over nodes (permutation+size invariant)
            hh = hh + s.upd(torch.cat([hh, agg], -1))
        return s.mu(hh), s.lv(hh).clamp(-12, 4)                 # (batch, n, 2)


def make_set(rng, n, count):
    xs, yp, yr = [], [], []
    for _ in range(count):
        p, r = rand_world(rng, n)
        xs.append(p[TR].T)                                      # (n, t_early)
        yp.append(p[TLATE]); yr.append(r[TLATE])               # (n,)
    return (torch.stack(xs).double(), torch.stack(yp).double(), torch.stack(yr).double())


def calib(net, X, Yp, Yr):
    with torch.no_grad():
        mu, lv = net(X); sig = (0.5 * lv).exp()
    # block 0 = population (identifiable), block 1 = rotated (gauge)
    sp, sr = sig[..., 0], sig[..., 1]
    ep, er = (mu[..., 0] - Yp).abs(), (mu[..., 1] - Yr).abs()
    cp = (sp.mean() / ep.mean().clamp_min(1e-9)).item()
    crat = (sr.mean() / er.mean().clamp_min(1e-9)).item()
    return dict(sig_pop=sp.mean().item(), err_pop=ep.mean().item(), calib_pop=cp,
                sig_gauge=sr.mean().item(), err_gauge=er.mean().item(), calib_gauge=crat)


def main():
    rng = np.random.default_rng(3)
    t_early = TR.stop - TR.start
    Xtr, Yptr, Yrtr = make_set(rng, 3, 700)                     # train family: N=3
    Xin, Ypin, Yrin = make_set(rng, 3, 120)                     # in-family held-out: N=3
    Xoo, Ypoo, Yroo = make_set(rng, 4, 120)                     # OUT-OF-FAMILY: N=4 (unseen size)

    net = DeepSetsHetero(t_early).double()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(4000):
        opt.zero_grad()
        mu, lv = net(Xtr)
        y = torch.stack([Yptr, Yrtr], -1)
        nll = 0.5 * (lv + (y - mu) ** 2 / lv.exp()).mean()
        nll.backward(); opt.step()

    cin = calib(net, Xin, Ypin, Yrin)
    coo = calib(net, Xoo, Ypoo, Yroo)
    oof_calibrated = bool(0.5 <= coo["calib_gauge"] <= 2.0)
    in_calibrated = bool(0.5 <= cin["calib_gauge"] <= 2.0)
    gap = abs(coo["calib_gauge"] - cin["calib_gauge"])
    # critic #4: PASS is the GAUGE-target signal transferring; report the identifiable-target degradation too.
    oof_identifiable_degraded = bool(coo["calib_pop"] < 0.5)
    PASS = bool(in_calibrated and oof_calibrated)        # gauge-target abstention transfer (predeclared)
    out = dict(artifact="APEX_e2b_oof", train_N=3, oof_N=4, n_oof_sizes_tested=1, in_family=cin,
               out_of_family=coo, in_calibrated_gauge=in_calibrated, oof_calibrated_gauge=oof_calibrated,
               oof_identifiable_target_degraded=oof_identifiable_degraded, in_to_oof_calib_gap=gap, OOF_PASS=PASS,
               verdict=("PARTIAL single-step transfer (critic-corrected, NOT 'generalizes across size'): the "
                        "GAUGE-target abstention signal transfers from N=3 to N=4 (sigma/err %.2f->%.2f, still "
                        "in-band) so the contract isn't merely memorizing 3-node. BUT (a) only ONE OOF size "
                        "(N=4, +1 node) was tested; (b) the IDENTIFIABLE-target calibration DEGRADES badly OOF "
                        "(sigma/err=%.2f, overconfident); (c) gauge drifts toward the 0.5 floor (gap %.2f). "
                        "Multi-size generalization + recalibration untested." %
                        (cin["calib_gauge"], coo["calib_gauge"], coo["calib_pop"], gap) if PASS else
                        "OOF transfer FAILS (honest): in-family gauge sigma/err=%.2f, out-of-family (N=4)=%.2f."
                        % (cin["calib_gauge"], coo["calib_gauge"])))
    json.dump(out, open(HERE / "apex_e2b_oof.json", "w"), indent=2)
    print(f"[oof] train N=3, OOF test N=4 (size-invariant DeepSets law-generator)")
    print(f"[oof] IN-FAMILY  (N=3): gauge sigma/err={cin['calib_gauge']:.2f} (s {cin['sig_gauge']:.3f}/e {cin['err_gauge']:.3f}) | "
          f"identifiable sigma/err={cin['calib_pop']:.2f}")
    print(f"[oof] OUT-OF-FAM (N=4): gauge sigma/err={coo['calib_gauge']:.2f} (s {coo['sig_gauge']:.3f}/e {coo['err_gauge']:.3f}) | "
          f"identifiable sigma/err={coo['calib_pop']:.2f}")
    print(f"[oof] in->oof gauge-calibration gap = {gap:.2f}")
    print(f"[oof] OOF PASS = {PASS}")
    print(f"[oof] {out['verdict']}")


if __name__ == "__main__":
    main()
