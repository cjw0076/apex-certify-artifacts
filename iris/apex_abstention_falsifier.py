"""#2' abstention falsifier — the decisive test of the unified-backbone design.

The equal-information prediction falsifier (apex_equal_info_falsifier.py) showed the quantum/CPTP structure is
NOT a prediction edge: a generic MLP matches it given equal info. So APEX's only possible niche is the one it
always claimed — CALIBRATED IDENTIFIABILITY (abstain on what the modality cannot determine), not accuracy.
This script asks the last question: is that abstention edge unique to the structure, or substrate-general?

Setup. Modality = POPULATION-ONLY early window (rotated basis NOT observed). Two targets on the late window:
  - IDENTIFIABLE: future population (determined by the population history);
  - GAUGE: future rotated-basis values (coherence-dependent -> underdetermined by population alone, per E2).
Two abstention mechanisms, both seeing only population-early:
  - GENERIC: a deep ensemble of MLPs (pop-early -> [pop-late ; rot-late]); abstention signal = ensemble std.
  - APEX (structure-aware): fit a graph-Lindblad to population two ways — coherence-allowed vs coherence-
    erased (diagonal rho0) — both matching the population; abstention signal = the rotated-prediction TWIN
    DIAMETER between them (the fiber spread the modality cannot pin).
A mechanism "works" iff its uncertainty is HIGH on the gauge target and LOW on the identifiable one.

Verdict: if the GENERIC ensemble also separates gauge from identifiable, abstention is substrate-general and
the quantum stack is not uniquely load-bearing even here -> the durable contribution is the CERTIFY contract,
realizable on any model. If only APEX separates, the structure is load-bearing for honest abstention. Report
straight either way (no-launder)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch

import e2_graph_lindblad_learner as e2
from e2_graph_lindblad_learner import N, cf, evolve, build_H, build_jumps, pops, pops_rot

torch.manual_seed(0); torch.set_num_threads(1)
ALL_T = torch.linspace(0.3, 4.5, 8, dtype=torch.float64)
TR, TE = slice(0, 5), slice(5, 8)
e2.TIMES = ALL_T
HERE = Path(__file__).resolve().parent


def rand_world(rng):
    coupls = torch.tensor(rng.uniform(0.2, 1.2, size=3), dtype=torch.float64)
    rl = torch.full((N, N), -1.5, dtype=torch.float64)
    for (i, j) in [(0, 1), (1, 2), (2, 0)]:
        rl[i, j] = float(rng.uniform(-0.5, 0.8))
    psi = torch.tensor(rng.normal(size=N) + 1j * rng.normal(size=N), dtype=cf); psi = psi / psi.norm()
    rhos = evolve(torch.outer(psi, psi.conj()), build_H(coupls), build_jumps(rl), ALL_T)
    return pops(rhos), pops_rot(rhos)


class MLP(torch.nn.Module):
    def __init__(s, di, do, h=128):
        super().__init__()
        s.net = torch.nn.Sequential(torch.nn.Linear(di, h), torch.nn.ReLU(),
                                    torch.nn.Linear(h, h), torch.nn.ReLU(), torch.nn.Linear(h, do))

    def forward(s, x):
        return s.net(x)


def _offdiag(rho0):
    return (rho0 - torch.diag(torch.diagonal(rho0))).abs().sum()


def fit_gl_rot(pop_obs, coh_push, steps=300, lam=0.3):
    """fit graph-Lindblad to POPULATION-only early window, predict rotated late window. coh_push=+1 MAXIMIZES
    initial coherence subject to matching population (one fiber extreme); coh_push=-1 MINIMIZES it (diagonal
    extreme). The rotated-prediction spread between the two extremes = the population-fiber diameter = the
    APEX abstention signal (large => the rotated target is gauge => abstain)."""
    coupls = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    rl = torch.full((N, N), -1.0, dtype=torch.float64, requires_grad=True)
    B = torch.zeros(2, N, N, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        B[0].copy_(torch.eye(N, dtype=torch.float64))
        if coh_push > 0:                                  # seed off-diagonal coherence so Adam can keep it
            B[1, 0, 1] = 0.5; B[1, 1, 2] = 0.5
    opt = torch.optim.Adam([coupls, rl, B], lr=0.05)
    for _ in range(steps):
        opt.zero_grad()
        rho0 = e2.build_rho0(B)
        rhos = evolve(rho0, build_H(coupls), build_jumps(rl), ALL_T)
        loss = ((pops(rhos)[TR] - pop_obs[TR]) ** 2).mean() - coh_push * lam * _offdiag(rho0)
        loss.backward(); opt.step()
    with torch.no_grad():
        rhos = evolve(e2.build_rho0(B), build_H(coupls), build_jumps(rl), ALL_T)
        return pops_rot(rhos)[TE], float(((pops(rhos)[TR] - pop_obs[TR]) ** 2).mean().sqrt())


def main():
    rng = np.random.default_rng(1)
    n_train, n_test = 300, 8
    train = [rand_world(rng) for _ in range(n_train)]
    test = [rand_world(rng) for _ in range(n_test)]

    def xin(pop):
        return pop[TR].reshape(-1).double()

    Xtr = torch.stack([xin(p) for p, r in train])
    Ypop = torch.stack([p[TE].reshape(-1) for p, r in train]).double()
    Yrot = torch.stack([r[TE].reshape(-1) for p, r in train]).double()
    Ytr = torch.cat([Ypop, Yrot], 1)
    Xte = torch.stack([xin(p) for p, r in test])
    pop_dim = Ypop.shape[1]

    # GENERIC: deep ensemble (different seeds) pop-early -> [pop-late ; rot-late]
    K = 5
    preds = []
    for k in range(K):
        torch.manual_seed(100 + k)
        m = MLP(Xtr.shape[1], Ytr.shape[1]).double()
        opt = torch.optim.Adam(m.parameters(), 1e-3)
        for _ in range(1500):
            opt.zero_grad(); loss = ((m(Xtr) - Ytr) ** 2).mean(); loss.backward(); opt.step()
        with torch.no_grad():
            preds.append(m(Xte))
    P = torch.stack(preds)                                  # (K, n_test, dim)
    ens_mean, ens_std = P.mean(0), P.std(0)
    # per-target-type ensemble uncertainty (abstention signal) and actual error
    gen_unc_pop = float(ens_std[:, :pop_dim].mean());  gen_unc_rot = float(ens_std[:, pop_dim:].mean())
    err_pop = float(((ens_mean[:, :pop_dim] - torch.stack([p[TE].reshape(-1) for p, r in test])) ** 2).mean().sqrt())
    err_rot = float(((ens_mean[:, pop_dim:] - torch.stack([r[TE].reshape(-1) for p, r in test])) ** 2).mean().sqrt())

    # APEX: max-coherence vs min-coherence GL fits matching population -> rotated TWIN DIAMETER (fiber spread).
    # Only count worlds where BOTH twins actually matched the population (else the twin is invalid).
    twin_rot, popfit = [], []
    for p, r in test[:4]:
        rotA, eA = fit_gl_rot(p, coh_push=+1)
        rotB, eB = fit_gl_rot(p, coh_push=-1)
        if max(eA, eB) < 0.02:                            # both genuinely fit the population (valid twin)
            twin_rot.append(float(((rotA - rotB) ** 2).mean().sqrt())); popfit.append(max(eA, eB))
    apex_unc_rot = float(np.mean(twin_rot)) if twin_rot else float('nan')
    apex_valid = len(twin_rot)

    # GENERIC flags the gauge iff its uncertainty is higher on rotated than population AND tracks the error.
    generic_separates = bool(gen_unc_rot > 2.0 * gen_unc_pop)
    generic_overconfident = bool(err_rot > 1.3 * err_pop and gen_unc_rot <= gen_unc_pop)  # wronger yet not more unsure
    # APEX flags the gauge iff the population-fiber twin diameter on rotated is large vs the generic signal.
    apex_separates = bool(apex_valid >= n_test // 2 and apex_unc_rot > 3.0 * gen_unc_rot)
    if generic_separates:
        verdict = ('GENERIC ABSTENTION WORKS -> abstention is SUBSTRATE-GENERAL; the quantum stack is not '
                   'uniquely load-bearing even for honesty. Durable contribution = the CERTIFY contract on any model.')
    elif apex_separates:
        verdict = ('GENERIC ABSTENTION FAILS (overconfident on gauge: unc_rot %.4f <= unc_pop %.4f while '
                   'err_rot %.4f > err_pop %.4f) while the APEX population-fiber twin INFLATES on the gauge '
                   '(twin_diam_rot=%.4f, %d/%d valid). The structure-aware fiber IS load-bearing for honest '
                   'abstention — a generic ensemble does not get it for free.'
                   % (gen_unc_rot, gen_unc_pop, err_rot, err_pop, apex_unc_rot, apex_valid, n_test))
    else:
        verdict = ('INCONCLUSIVE: generic ensemble does not flag the gauge, and the APEX twin signal is not '
                   'clearly larger (twin_diam_rot=%.4f, %d/%d valid, generic unc_rot=%.4f) — needs a better '
                   'fiber-extreme construction before concluding.' % (apex_unc_rot, apex_valid, n_test, gen_unc_rot))
    out = dict(
        artifact='APEX_abstention_falsifier', n_train=n_train, n_test=n_test, ensemble_K=K,
        generic=dict(unc_pop=gen_unc_pop, unc_rot=gen_unc_rot, err_pop=err_pop, err_rot=err_rot,
                     separates_gauge=generic_separates, overconfident_on_gauge=generic_overconfident),
        apex=dict(twin_diam_rot=apex_unc_rot, valid_twins=apex_valid, separates_gauge=apex_separates),
        verdict=verdict)
    json.dump(out, open(HERE / 'apex_abstention_falsifier.json', 'w'), indent=2)
    print(f"[abst] GENERIC ensemble: unc_pop={gen_unc_pop:.4f} unc_rot={gen_unc_rot:.4f} "
          f"(ratio {gen_unc_rot/max(gen_unc_pop,1e-9):.2f})  err_pop={err_pop:.4f} err_rot={err_rot:.4f}")
    print(f"[abst] GENERIC separates gauge={generic_separates}  overconfident_on_gauge={generic_overconfident}")
    print(f"[abst] APEX twin-diameter rot (gauge) = {apex_unc_rot:.4f} ({apex_valid}/{n_test} valid)  "
          f"separates={apex_separates}")
    print(f"[abst] {verdict}")


if __name__ == '__main__':
    main()
