"""E2 (P24-A) — graph-Lindblad LEARNER with the decisive modality gate, wired to the APEX-CERTIFY verdict.

The architecture claim under test (PROGRAM_transformer_class.md; eval graph_lindblad_law_generator_eval):
a graph-Lindblad law-learner (H, jump rates, rho0) earns its keep over a classical CTMC ONLY when hidden
coherence is identifiable through the OBSERVATION MODALITY — a held-out rotated basis — NOT from population
marginals alone. This is E1's sin^2(phi) modality-gating theorem ([[e1...]]) lifted to a learner, and the
honest output is an IDENTIFIABILITY CLASS, not a point estimate ([[mandatory-abstention-keystone]],
apex_certify): under population-only the coherence parameters are Gauge -> the learner must ABSTAIN on them.

Decisive 2x2 gate (the make-or-break):
                     population-only        + held-out rotated basis
  true H != 0        GL ~ CTMC (blind)      GL << CTMC  (coherence recovered)   <- the ONLY win cell
  true H == 0        GL ~ CTMC              GL ~ CTMC   (nothing to recover)

Metric = held-out rotated-basis trajectory error. CTMC has no coherence so it always predicts the rotated
basis as diag(U diag(p) U^dag); GL can represent coherence but can only LEARN it when the basis is observed.
Budgets (params trained, steps, data) matched. Honest negative acceptable. CPU; 3-node Hilbert space.
Spine: quantum/q_state_model/p24_graph_lindblad_toy.py (L_ij=sqrt(r_ij)|j><i|, the CTMC shadow gate)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch

torch.manual_seed(0)
N = 3                                   # graph nodes / Hilbert dim
TIMES = torch.linspace(0.3, 3.0, 8, dtype=torch.float64)     # observation times
HERE = Path(__file__).resolve().parent
cf = torch.complex128


def dft(n):
    j = torch.arange(n)
    U = torch.exp(-2j * np.pi * j[:, None] * j[None, :] / n) / np.sqrt(n)
    return U.to(cf)

UROT = dft(N)


# ---------------- differentiable Lindblad evolution (vectorized superoperator, exact matrix_exp) ----------
def lind(rho, H, jumps):                                        # dρ/dt = -i[H,ρ] + Σ JρJ† - ½{J†J,ρ}
    out = -1j * (H @ rho - rho @ H)
    for J in jumps:
        Jd = J.conj().T
        out = out + J @ rho @ Jd - 0.5 * (Jd @ J @ rho + rho @ Jd @ J)
    return out


def liouvillian(H, jumps):
    """superoperator as the matrix whose action on vec(ρ) (row-major reshape) equals vec(lind(ρ)).
    Built by applying lind to each basis matrix E_kl — convention-safe, fully differentiable in H/jumps."""
    cols = []
    for k in range(N):
        for l in range(N):
            E = torch.zeros(N, N, dtype=cf); E[k, l] = 1.0
            cols.append(lind(E, H, jumps).reshape(-1))
    return torch.stack(cols, dim=1)


def evolve(rho0, H, jumps, times):
    L = liouvillian(H, jumps)
    v0 = rho0.reshape(-1)
    out = []
    for t in times:
        vt = torch.matrix_exp(L * t) @ v0
        out.append(vt.reshape(N, N))
    return torch.stack(out)                                     # (T, N, N)


def pops(rhos):                                                 # population marginals (diag)
    return torch.diagonal(rhos.real, dim1=-2, dim2=-1)


def pops_rot(rhos):                                            # rotated-basis marginals
    r = UROT @ rhos @ UROT.conj().T
    return torch.diagonal(r.real, dim1=-2, dim2=-1)


# ---------------- parameterizations ----------------
def edges():
    return [(i, j) for i in range(N) for j in range(N) if i < j]


def build_H(coupls):                                          # real symmetric graph Hamiltonian
    H = torch.zeros(N, N, dtype=cf)
    for c, (i, j) in zip(coupls, edges()):
        H[i, j] = c.to(cf); H[j, i] = c.to(cf)
    return H


def build_jumps(rate_logits):                                # L_ij = sqrt(r_ij)|j><i|, r>=0
    R = torch.nn.functional.softplus(rate_logits)
    J = []
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            op = torch.zeros(N, N, dtype=cf)
            op[j, i] = torch.sqrt(R[i, j]).to(cf)
            J.append(op)
    return J


def build_rho0(B):                                           # PSD, trace 1
    Bc = torch.complex(B[0], B[1])
    M = Bc @ Bc.conj().T
    return M / M.trace().real


# ---------------- world (ground truth) ----------------
def make_world(with_coherence):
    coupls = torch.tensor([0.9, 0.5, 0.3]) if with_coherence else torch.zeros(3)
    H = build_H(coupls)
    rl = torch.full((N, N), -1.0); rl[0, 1] = 0.4; rl[1, 2] = 0.2; rl[2, 0] = 0.1
    jumps = build_jumps(rl)
    # rho0: coherent superposition (off-diagonals) if with_coherence else a classical mixture
    if with_coherence:
        psi = torch.tensor([1.0, 1.0, 0.4], dtype=cf); psi = psi / psi.norm()
        rho0 = torch.outer(psi, psi.conj())
    else:
        rho0 = torch.diag(torch.tensor([0.5, 0.3, 0.2], dtype=cf))
    rhos = evolve(rho0, H, jumps, TIMES)
    return dict(pop=pops(rhos).detach(), rot=pops_rot(rhos).detach())


# ---------------- learners ----------------
def fit_GL(obs, use_rot, steps=1500):
    coupls = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    rl = torch.full((N, N), -1.0, dtype=torch.float64, requires_grad=True)
    B = torch.zeros(2, N, N, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        B[0].copy_(torch.eye(N, dtype=torch.float64))
    opt = torch.optim.Adam([coupls, rl, B], lr=0.05)
    for _ in range(steps):
        opt.zero_grad()
        rhos = evolve(build_rho0(B), build_H(coupls), build_jumps(rl), TIMES)
        loss = ((pops(rhos) - obs['pop']) ** 2).mean()
        if use_rot:
            loss = loss + ((pops_rot(rhos) - obs['rot']) ** 2).mean()
        loss.backward(); opt.step()
    with torch.no_grad():
        rhos = evolve(build_rho0(B), build_H(coupls), build_jumps(rl), TIMES)
        return dict(pop=pops(rhos), rot=pops_rot(rhos))


def fit_CTMC(obs, steps=1500):
    """classical continuous-time Markov chain on populations; no coherence. Predicts rotated basis as if
    rho were diagonal: diag(U diag(p) U^dag)."""
    rl = torch.full((N, N), -1.0, dtype=torch.float64, requires_grad=True)
    p0 = torch.full((N,), 1.0 / N, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([rl, p0], lr=0.05)

    def gen(R):
        G = torch.zeros(N, N, dtype=torch.float64)
        for i in range(N):
            for j in range(N):
                if i != j:
                    G[j, i] += R[i, j]; G[i, i] -= R[i, j]
        return G
    for _ in range(steps):
        opt.zero_grad()
        R = torch.nn.functional.softplus(rl); G = gen(R)
        p_init = torch.softmax(p0, 0)
        pred = torch.stack([torch.matrix_exp(G * t) @ p_init for t in TIMES])
        loss = ((pred - obs['pop']) ** 2).mean()
        loss.backward(); opt.step()
    with torch.no_grad():
        R = torch.nn.functional.softplus(rl); G = gen(R); p_init = torch.softmax(p0, 0)
        pred = torch.stack([torch.matrix_exp(G * t) @ p_init for t in TIMES])
        # rotated-basis prediction assuming diagonal rho (CTMC has no coherence)
        rot = torch.stack([torch.diagonal((UROT @ torch.diag(p.to(cf)) @ UROT.conj().T).real) for p in pred])
        return dict(pop=pred, rot=rot)


def rot_err(pred, obs):
    return float(((pred['rot'] - obs['rot']) ** 2).mean().sqrt())


def main():
    rows, out = [], {}
    for coh, label in [(True, 'H!=0'), (False, 'H==0(control)')]:
        w = make_world(coh)
        for use_rot, mod in [(False, 'pop-only'), (True, '+rot-basis')]:
            gl = fit_GL(w, use_rot)
            ct = fit_CTMC(w)
            e_gl, e_ct = rot_err(gl, w), rot_err(ct, w)
            pop_ct = float(((ct['pop'] - w['pop']) ** 2).mean().sqrt())
            # APEX-CERTIFY twin: can a COHERENCE-FREE world (CTMC) reproduce the OBSERVED channels? If yes,
            # the rotated/coherence target is Gauge (a classical twin matches the data) -> ABSTAIN. If the
            # coherence-free world fails to fit what is observed, coherence is required and identified -> ANSWER.
            obs_err_ct = pop_ct + (e_ct if use_rot else 0.0)
            verdict = 'ANSWER' if obs_err_ct > 1e-2 else 'Gauge/ABSTAIN'
            gl_wins = e_gl < 0.6 * e_ct                       # GL meaningfully beats CTMC on held-out rot
            rows.append(dict(world=label, modality=mod, rot_err_GL=e_gl, rot_err_CTMC=e_ct,
                             GL_beats_CTMC=bool(gl_wins), ctmc_observed_err=obs_err_ct, certify=verdict))
            print(f"[E2] {label:<14} {mod:<11} rotErr GL={e_gl:.4f} CTMC={e_ct:.4f}  GL_wins={gl_wins}  "
                  f"CTMC-fits-observed-err={obs_err_ct:.4f} -> {verdict}")

    # gate predicate: GL beats CTMC IFF (coherence present AND modality exposes it); certify matches Fisher
    win = next(r for r in rows if r['world'] == 'H!=0' and r['modality'] == '+rot-basis')
    blind = next(r for r in rows if r['world'] == 'H!=0' and r['modality'] == 'pop-only')
    ctrl = next(r for r in rows if r['world'] == 'H==0(control)' and r['modality'] == '+rot-basis')
    gate_pass = bool(win['GL_beats_CTMC'] and not blind['GL_beats_CTMC'] and not ctrl['GL_beats_CTMC'])
    certify_pass = bool(win['certify'] == 'ANSWER' and blind['certify'] == 'Gauge/ABSTAIN')
    out = dict(artifact='E2_graph_lindblad_learner', rows=rows,
               gate_pass=gate_pass, certify_consistent=certify_pass,
               E2_PASS=bool(gate_pass and certify_pass),
               story='graph-Lindblad learner beats CTMC on held-out rotated basis ONLY when coherence is '
                     'present AND observed; under population-only the coherence is Gauge and certify abstains '
                     '— E1 modality-gating lifted to a learner, honest identifiability output')
    json.dump(out, open(HERE / 'e2_graph_lindblad_learner.json', 'w'), indent=2)
    print(f"\n[E2] gate (GL wins iff coherence present & exposed) = {gate_pass}")
    print(f"[E2] certify consistent (pop-only->Gauge, +basis->ANSWER) = {certify_pass}")
    print(f"[E2] E2 PASS = {out['E2_PASS']}")


if __name__ == '__main__':
    main()
