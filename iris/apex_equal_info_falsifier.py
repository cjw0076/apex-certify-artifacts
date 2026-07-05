"""Equal-information falsifier (architect-flagged cheapest, most decisive test of the design's load-bearing
bet). E2 beats a CTMC that is STRUCTURALLY denied coherence — a near-tautology. The real question:

  given the SAME rotated-basis records, does APEX's CPTP/coherence inductive bias still beat a generic model,
  or is the coherence machinery dead weight (the E2 win was modality ACCESS, not inductive bias)?

Task: extrapolation on a held-out TIME window (a true train/test split, fixing E2's "test basis in the
training loss" bug). For a family of random 3-node open quantum walks, observe [population ; rotated-basis]
on an early window; predict the ROTATED trajectory on a later window.
  - GL  (structured): per test world, fit a graph-Lindblad (CPTP, PSD) to the early window, roll forward.
  - MLP (equal-info generic): trained across many train worlds, maps the SAME early-window [pop;rot] features
    -> later rotated values. No density matrix, no positivity, no CPTP — just the same observations.

Verdict: if the equal-info MLP matches GL, the coherence/CPTP structure is NOT uniquely load-bearing (a
generic model with equal information access does as well) -> the design's bet is WEAKENED, honestly. If GL
wins at equal information, the structure is load-bearing. Either way it is the decisive number; report straight.

Reuses e2_graph_lindblad_learner primitives. CPU. Honest negative is the deliverable."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch

import e2_graph_lindblad_learner as e2
from e2_graph_lindblad_learner import N, cf, evolve, build_H, build_jumps, pops, pops_rot, edges

torch.manual_seed(0)
ALL_T = torch.linspace(0.3, 4.5, 12, dtype=torch.float64)
TR = slice(0, 7)            # early window (observed, both bases)
TE = slice(7, 12)          # later window (predict rotated) — a TRUE held-out time split
HERE = Path(__file__).resolve().parent
e2.TIMES = ALL_T           # make e2 primitives evolve on our time grid


def rand_world(rng):
    coupls = torch.tensor(rng.uniform(0.2, 1.2, size=3), dtype=torch.float64)
    rl = torch.full((N, N), -1.5, dtype=torch.float64)
    for (i, j) in [(0, 1), (1, 2), (2, 0)]:
        rl[i, j] = float(rng.uniform(-0.5, 0.8))
    psi = torch.tensor(rng.normal(size=N) + 1j * rng.normal(size=N), dtype=cf); psi = psi / psi.norm()
    rho0 = torch.outer(psi, psi.conj())
    rhos = evolve(rho0, build_H(coupls), build_jumps(rl), ALL_T)
    return pops(rhos), pops_rot(rhos)            # (T,N) each


def fit_gl_predict(pop_obs, rot_obs, steps=1200):
    """fit a graph-Lindblad to the EARLY window (both bases); predict ROTATED on the late window."""
    coupls = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    rl = torch.full((N, N), -1.0, dtype=torch.float64, requires_grad=True)
    B = torch.zeros(2, N, N, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        B[0].copy_(torch.eye(N, dtype=torch.float64))
    opt = torch.optim.Adam([coupls, rl, B], lr=0.05)
    for _ in range(steps):
        opt.zero_grad()
        rhos = evolve(e2.build_rho0(B), build_H(coupls), build_jumps(rl), ALL_T)
        loss = ((pops(rhos)[TR] - pop_obs[TR]) ** 2).mean() + ((pops_rot(rhos)[TR] - rot_obs[TR]) ** 2).mean()
        loss.backward(); opt.step()
    with torch.no_grad():
        rhos = evolve(e2.build_rho0(B), build_H(coupls), build_jumps(rl), ALL_T)
        return pops_rot(rhos)[TE]                 # predicted rotated, late window


class MLP(torch.nn.Module):
    def __init__(s, din, dout, h=128):
        super().__init__()
        s.net = torch.nn.Sequential(torch.nn.Linear(din, h), torch.nn.ReLU(),
                                    torch.nn.Linear(h, h), torch.nn.ReLU(), torch.nn.Linear(h, dout))

    def forward(s, x):
        return s.net(x)


def main():
    rng = np.random.default_rng(0)
    n_train, n_test = 400, 24
    train = [rand_world(rng) for _ in range(n_train)]
    test = [rand_world(rng) for _ in range(n_test)]

    def feats(pop, rot):                          # equal-info input: early-window pop + rot, flattened
        return torch.cat([pop[TR].reshape(-1), rot[TR].reshape(-1)]).double()

    def target(pop, rot):
        return rot[TE].reshape(-1).double()

    Xtr = torch.stack([feats(*w) for w in train]); Ytr = torch.stack([target(*w) for w in train])
    Xte = torch.stack([feats(*w) for w in test]); Yte = torch.stack([target(*w) for w in test])
    din, dout = Xtr.shape[1], Ytr.shape[1]

    mlp = MLP(din, dout).double()
    n_params = sum(p.numel() for p in mlp.parameters())
    opt = torch.optim.Adam(mlp.parameters(), 1e-3)
    for _ in range(3000):
        opt.zero_grad(); loss = ((mlp(Xtr) - Ytr) ** 2).mean(); loss.backward(); opt.step()
    with torch.no_grad():
        mlp_err = float(((mlp(Xte) - Yte) ** 2).mean().sqrt())

    gl_errs = []
    for pop, rot in test:
        pred = fit_gl_predict(pop, rot)
        gl_errs.append(float(((pred - rot[TE]) ** 2).mean().sqrt()))
    gl_err = float(np.mean(gl_errs))

    # naive constant-extrapolation reference (predict late rotated = last observed rotated)
    naive = float(np.mean([((rot[TR][-1].repeat(rot[TE].shape[0], 1) - rot[TE]) ** 2).mean().sqrt()
                           for _, rot in test]))

    structure_load_bearing = bool(gl_err < 0.7 * mlp_err)   # GL must clearly beat the equal-info generic
    out = dict(
        artifact='APEX_equal_info_falsifier', n_train=n_train, n_test=n_test, mlp_params=n_params,
        held_out_time_split=True, GL_rot_rmse=gl_err, equal_info_MLP_rot_rmse=mlp_err,
        naive_lasttick_rmse=naive,
        structure_load_bearing=structure_load_bearing,
        verdict=('STRUCTURE LOAD-BEARING: GL (CPTP/coherence) beats the equal-information MLP given the same '
                 'rotated records -> the inductive bias is real, not modality access.' if structure_load_bearing
                 else 'STRUCTURE NOT UNIQUELY LOAD-BEARING (honest): a generic equal-information MLP matches '
                 'GL given the same rotated records -> the E2 win was modality access; the coherence machinery '
                 'is not a performance edge on this task. Design bet WEAKENED — report straight.'),
    )
    json.dump(out, open(HERE / 'apex_equal_info_falsifier.json', 'w'), indent=2)
    print(f"[falsifier] held-out TIME split; equal-info (both models see pop+rot early window)")
    print(f"[falsifier] GL (structured)      rot-RMSE = {gl_err:.4f}")
    print(f"[falsifier] MLP (equal-info,{n_params}p) rot-RMSE = {mlp_err:.4f}")
    print(f"[falsifier] naive last-tick       rot-RMSE = {naive:.4f}")
    print(f"[falsifier] structure_load_bearing = {structure_load_bearing}")
    print(f"[falsifier] {out['verdict']}")


if __name__ == '__main__':
    main()
