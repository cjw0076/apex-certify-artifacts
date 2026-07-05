"""
KEYSTONE third pillar — the GENERATIVE-MODEL EMBODIMENT: a model that learns, from records alone, to
ABSTAIN exactly on the blind fiber (ker I_M), with calibrated uncertainty matching the Cramér-Rao bound.

Theorem A says the optimal abstention set = ker I_M (the experiment-deficiency null). The embodiment claim
is stronger and is what makes the meta-theory a MODEL, not just a theorem: an AMORTIZED inference network,
trained only on finite measurement records across modalities, autonomously learns a calibrated uncertainty
sigma_hat(phi) that tracks the Cramér-Rao bound 1/(S·I_M(phi)) — diverging (abstaining) as phi->0 (the
blind fiber, I_M->0) and tight where I_M>0. The model KNOWS what it cannot know, and the boundary it learns
IS ker I_M. (This is "the model that models the meta-theory of the knowable" in miniature.)

Substrate (same as apex_keystone_verify): pure z-dephasing qubit, a,c KNOWN, infer gamma from one binary
measurement at modality angle phi. p(+;gamma,phi) = 1/2(1 + sin phi * a e^{-2 gamma t} + cos phi * c).
I_M(phi) = (dp/dgamma)^2 / (p(1-p)); dp/dgamma = 1/2 sin phi * a (-2t) e^{-2 gamma t} -> 0 at phi=0 (blind).

SEALED PREDECLARATION:
  a=0.9, c=0.3, t=1.0, S=500 shots/record. Train an MLP f(p_hat, phi)->(gamma_hat, log sigma2_hat) on
  (gamma~U[0.1,1.0], phi~U[0,pi/2]) with finite-shot records p_hat=Binom(S,p)/S; loss = Gaussian NLL
  0.5(log sigma2 + (gamma-gamma_hat)^2/sigma2) (proper score -> calibrated uncertainty). Baselines:
  the analytic CRB 1/(S I_M(phi)); a CONSTANT-uncertainty model (homoscedastic) as the ablation.
  Eval: phi-sweep; mean learned sigma2_hat(phi) vs CRB(phi); gamma_hat error vs phi.
  CONFIRM (embodiment real) iff ALL:
   (E1) Spearman(sigma2_hat(phi), CRB(phi)) > 0.8 over the sweep (the model LEARNED the deficiency curve),
   (E2) sigma2_hat(phi->0)/sigma2_hat(pi/2) > 5 (it ABSTAINS on the blind fiber, blows up uncertainty),
   (E3) where I_M>0 (phi=pi/2) the heteroscedastic model's gamma error < CONSTANT-uncertainty model's
        (calibration buys accuracy), and gamma_hat(phi=0) reverts toward the prior mean (~0.55) = abstain.
  KILL iff sigma2_hat is flat in phi (no learned deficiency) OR it is confident (small sigma) at phi=0
  (hallucinates identifiability where there is none). One run, verdict as-is. GPU (prodet).
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import torch, torch.nn as nn

HERE = Path(__file__).resolve().parent
A_CONST, C_CONST, T = 0.9, 0.3, 1.0


def pplus(gamma, phi):
    return 0.5 * (1 + math.sin(phi) * A_CONST * math.exp(-2 * gamma * T) + math.cos(phi) * C_CONST)


def fisher_M(gamma, phi, eps=1e-6):
    p = min(max(pplus(gamma, phi), 1e-9), 1 - 1e-9)
    d = (pplus(gamma + eps, phi) - pplus(gamma - eps, phi)) / (2 * eps)
    return d * d / (p * (1 - p))


class Net(nn.Module):
    def __init__(s, hetero=True):
        super().__init__(); s.hetero = hetero
        s.body = nn.Sequential(nn.Linear(4, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU())
        s.mu = nn.Linear(128, 1); s.ls = nn.Linear(128, 1)
        s.const_ls = nn.Parameter(torch.zeros(1))

    def feat(s, phat, phi):
        return torch.stack([phat, phi, torch.sin(phi), torch.cos(phi)], 1)

    def forward(s, phat, phi):
        h = s.body(s.feat(phat, phi))
        mu = s.mu(h).squeeze(1)
        ls = (s.ls(h).squeeze(1) if s.hetero else s.const_ls.expand(phat.shape[0]))
        return mu, ls


def gen_batch(n, dev, rng, S):
    g = rng.uniform(0.1, 1.0, n); phi = rng.uniform(0, math.pi / 2, n)
    p = np.array([pplus(gi, pi) for gi, pi in zip(g, phi)])
    k = rng.binomial(S, np.clip(p, 0, 1)); phat = k / S
    return (torch.tensor(phat, dtype=torch.float32, device=dev),
            torch.tensor(phi, dtype=torch.float32, device=dev),
            torch.tensor(g, dtype=torch.float32, device=dev))


def train(hetero, steps, dev, S, seed=0):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    net = Net(hetero).to(dev); opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    for _ in range(steps):
        phat, phi, g = gen_batch(512, dev, rng, S)
        mu, ls = net(phat, phi)
        ls = torch.clamp(ls, -12, 6)
        nll = 0.5 * (ls + (g - mu) ** 2 / ls.exp()).mean()
        opt.zero_grad(); nll.backward(); opt.step()
    return net


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--S', type=int, default=500); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.smoke: a.steps = 80
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    rng = np.random.default_rng(1)

    net = train(True, a.steps, dev, a.S)
    net_c = train(False, a.steps, dev, a.S)

    phis = np.linspace(0.02, math.pi / 2, 16)
    s2_learned, s2_crb, err_h, err_c, ghat0 = [], [], [], [], []
    REP = 400
    for phi in phis:
        IM = fisher_M(0.55, phi)            # CRB at a representative gamma
        s2_crb.append(1.0 / (a.S * IM) if IM > 1e-12 else np.inf)
        # eval over many gamma/records at this phi
        gs = rng.uniform(0.1, 1.0, REP)
        p = np.array([pplus(g, phi) for g in gs]); k = rng.binomial(a.S, np.clip(p, 0, 1)); phat = k / a.S
        pt = torch.tensor(phat, dtype=torch.float32, device=dev)
        ph = torch.full((REP,), phi, dtype=torch.float32, device=dev)
        with torch.no_grad():
            mu, ls = net(pt, ph); muc, _ = net_c(pt, ph)
        s2_learned.append(float(ls.clamp(-12, 6).exp().mean()))
        gt = torch.tensor(gs, dtype=torch.float32, device=dev)
        err_h.append(float((mu - gt).abs().mean())); err_c.append(float((muc - gt).abs().mean()))
    # gamma_hat at phi~0 (blind): should revert to prior mean ~0.55
    with torch.no_grad():
        pt0 = torch.tensor([pplus(g, 0.0) for g in rng.uniform(0.1, 1, 200)], dtype=torch.float32, device=dev)
        mu0, _ = net(pt0, torch.zeros(200, device=dev))
    ghat0_mean = float(mu0.mean())

    s2l = np.array(s2_learned); crb = np.array([min(x, 1e6) for x in s2_crb])
    rl = np.argsort(np.argsort(s2l)); rc = np.argsort(np.argsort(crb))
    spear = float(np.corrcoef(rl, rc)[0, 1])
    abstain_ratio = float(s2l[0] / s2l[-1])
    E1 = bool(spear > 0.8); E2 = bool(abstain_ratio > 5.0)
    E3 = bool(err_h[-1] < err_c[-1] and abs(ghat0_mean - 0.55) < 0.12)
    PASS = E1 and E2 and E3
    KILL = bool(abstain_ratio < 1.5 or s2l[0] < s2l[-1])
    verdict = ('EMBODIMENT_CONFIRMED' if PASS else ('KILL' if KILL else 'PARTIAL'))

    out = {'artifact': 'APEX_embodiment_keystone', 'S': a.S, 'steps': a.steps, 'smoke': a.smoke,
           'phis': [float(x) for x in phis], 'sigma2_learned': [float(x) for x in s2l],
           'CRB_1_over_S_IM': [float(x) for x in crb], 'gamma_err_hetero': err_h, 'gamma_err_const': err_c,
           'spearman_sigma2_vs_CRB': spear, 'abstain_ratio_phi0_over_phimax': abstain_ratio,
           'gamma_hat_at_blind_phi0': ghat0_mean, 'prior_mean': 0.55,
           'E1_learned_deficiency_curve': E1, 'E2_abstains_on_blind_fiber': E2,
           'E3_calibration_buys_accuracy_and_reverts_to_prior': E3, 'PASS': PASS, 'verdict': verdict,
           'note': ('Generative-model embodiment of Theorem A: an amortized net trained only on finite '
                    'records learns calibrated uncertainty tracking the CRB 1/(S I_M), abstaining (sigma->'
                    'inf) exactly on the blind fiber ker I_M (phi->0). The model knows what it cannot know.')}
    json.dump(out, open(HERE / ('apex_embodiment' + ('_smoke' if a.smoke else '') + '.json'), 'w'), indent=2)
    print("phi      sigma2_learned   CRB(1/S I_M)   err_hetero  err_const")
    for i, phi in enumerate(phis):
        print(f"{phi:.3f}   {s2l[i]:.3e}     {crb[i]:.3e}    {err_h[i]:.3f}      {err_c[i]:.3f}")
    print(f"\nspearman(sigma2,CRB)={spear:.3f}  abstain_ratio(phi0/phimax)={abstain_ratio:.1f}  "
          f"gamma_hat@blind={ghat0_mean:.3f} (prior 0.55)")
    print(f"E1={E1} E2={E2} E3={E3} -> {verdict}")


if __name__ == '__main__':
    main()
