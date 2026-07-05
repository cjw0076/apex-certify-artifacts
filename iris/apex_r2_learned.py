"""APEX-CERTIFY-R2 — LEARNED world model + the make-or-break: does a learned posterior survive c1 selective
calibration? Setup: linear witness T = w.xi over N coords; each example has a RANDOM observe-mask, so T is
sometimes fully observed (easy) and sometimes loads on an unobserved coord (blind). We train an amortized
heteroscedastic posterior q_phi(T | record-features) = N(mu_hat, sigma_hat) by Gaussian NLL.

certify-on-learned gates Known iff 2 z sigma_hat <= 2r (R1 gate, learned sigma). The HONEST risk: an
NLL-trained net is overconfident on the rare/blind region -> false Known -> selective miss > alpha
(c1 violated, honesty collapse). FIX (the APEX contribution): SELECTIVE conformal — pick the sigma_hat
threshold tau s.t. among calibration points with sigma_hat<=tau the (1-alpha) quantile of |T*-mu_hat| <= r.
The overconfident blind cases (small sigma_hat, large error) force tau DOWN, excluding themselves ->
mandatory abstention EMERGES from honest coverage. We report selective-miss BEFORE vs AFTER + abstention.

CPU; analytic Bayes posterior available as a calibration reference."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import norm

torch.manual_seed(0)
RNG = np.random.default_rng(0)
N, ALPHA, R = 5, 0.05, 0.50
Z = float(norm.isf(ALPHA / 2))
W = np.array([1.4, 1.0, 0.7, 0.4, 0.2])      # witness weights; coord0 dominates -> blind when coord0 hidden
P_TRAIN = np.array([1.00, 0.6, 0.6, 0.6, 0.6])  # train/iid: dominant coord0 ALWAYS observed (net never sees it hidden)
P_SHIFT = np.array([0.50, 0.6, 0.6, 0.6, 0.6])  # deployment shift: coord0 sometimes HIDDEN -> a config unseen in training
SIG_OBS, PRIOR = 0.1, 1.0                      # observed-coord noise; prior sd


def gen(n, pobs):
    xi = RNG.normal(0, PRIOR, (n, N))
    mask = (RNG.random((n, N)) < pobs).astype(float)
    est = xi + RNG.normal(0, SIG_OBS, (n, N))
    feat = np.concatenate([mask, est * mask], axis=1)            # [obs flags | observed estimates]
    T = xi @ W
    return torch.tensor(feat, dtype=torch.float32), torch.tensor(T, dtype=torch.float32), mask


def bayes_sigma(mask):
    """analytic posterior sd of T given the mask (reference): unobserved coords contribute prior var."""
    post_var = np.where(mask > 0, 1.0 / (1.0 / SIG_OBS ** 2 + 1.0 / PRIOR ** 2), PRIOR ** 2)
    return np.sqrt(post_var @ (W ** 2))


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.b = nn.Sequential(nn.Linear(2 * N, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        s.mu = nn.Linear(64, 1); s.ls = nn.Linear(64, 1)

    def forward(s, x):
        h = s.b(x); return s.mu(h).squeeze(-1), s.ls(h).squeeze(-1)


def train(net, X, T, epochs=300):
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(epochs):
        opt.zero_grad()
        mu, ls = net(X)
        loss = (0.5 * torch.exp(-ls) * (T - mu) ** 2 + 0.5 * ls).mean()   # Gaussian NLL
        loss.backward(); opt.step()
    return net


def selective_miss(mu, sig, T, known):
    """coverage among the Known set: fraction with |T*-mu| > r (should be <= alpha)."""
    k = known.sum()
    if k == 0:
        return 0.0, 0
    miss = ((np.abs(T - mu) > R) & known).sum()
    return miss / k, int(k)


def calibrate_tau(sig_ca, mu_ca, Tca):
    """largest tau s.t. (1-a) quantile of |T*-mu| over {sig<=tau} <= r (selective conformal). If NO
    threshold achieves coverage (the learned posterior is untrustworthy here), return -inf = ABSTAIN ALL —
    the honest mandatory-abstention action, never a leaky fallback that certifies the worst points."""
    tau_star = -np.inf
    for tau in sorted(np.quantile(sig_ca, np.linspace(0.02, 1.0, 80))):
        sel = sig_ca <= tau
        if sel.sum() < 50:
            continue
        if np.quantile(np.abs(Tca[sel] - mu_ca[sel]), 1 - ALPHA) <= R:
            tau_star = tau
    return float(tau_star)


def predict(net, X):
    with torch.no_grad():
        mu, ls = net(X)
    return mu.numpy(), np.exp(0.5 * ls.numpy())


def eval_regime(net, pobs):
    Xca, Tca, _ = gen(6000, pobs); Xte, Tte, Mte = gen(6000, pobs)
    mu_ca, sig_ca = predict(net, Xca); mu_te, sig_te = predict(net, Xte)
    Tca, Tte = Tca.numpy(), Tte.numpy()
    miss_n, _ = selective_miss(mu_te, sig_te, Tte, Z * sig_te <= R)        # naive gate
    tau = calibrate_tau(sig_ca, mu_ca, Tca)
    known_c = sig_te <= tau
    miss_c, k_c = selective_miss(mu_te, sig_te, Tte, known_c)
    return dict(
        naive=dict(selective_miss=float(miss_n), known_frac=float((Z * sig_te <= R).mean()),
                   c1_pass=bool(miss_n <= ALPHA + 0.01)),
        calibrated=dict(tau=tau, selective_miss=float(miss_c), known_frac=float(known_c.mean()),
                        abstain_frac=float(1 - known_c.mean()), c1_pass=bool(miss_c <= ALPHA + 0.01)),
        learned_vs_bayes_sigma_corr=float(np.corrcoef(sig_te, bayes_sigma(Mte))[0, 1]))


def main():
    Xtr, Ttr, _ = gen(20000, P_TRAIN)
    net = train(Net(), Xtr, Ttr); net.eval()
    iid = eval_regime(net, P_TRAIN)
    shift = eval_regime(net, P_SHIFT)

    # make-or-break: under deployment shift the NAIVE learned certify breaks c1 (overconfident false Known);
    # the calibrated certify stays honest -- here that means DETECTING it cannot be trusted and ABSTAINING
    # (Known->0, c1 holds vacuously). iid: the calibrated certify must still ANSWER (Known>0) AND be
    # calibrated. So honesty is preserved end to end: answers when it can, abstains when it can't.
    R2_PASS = bool(iid['calibrated']['c1_pass'] and iid['calibrated']['known_frac'] > 0.02
                   and shift['calibrated']['c1_pass'] and shift['calibrated']['known_frac'] < 0.02)
    demonstrated = bool(not shift['naive']['c1_pass'] and shift['calibrated']['known_frac'] < 0.02)
    out = dict(artifact='APEX_CERTIFY_R2_learned', alpha=ALPHA, R=R,
               iid=iid, shift=shift, R2_PASS=R2_PASS,
               make_or_break_demonstrated=demonstrated,
               story='naive learned certify is overconfident under shift (false Known); selective conformal '
                     'detects untrustworthiness and abstains, preserving c1; iid it still answers')
    json.dump(out, open(Path(__file__).resolve().parent / 'apex_r2_learned.json', 'w'), indent=2)

    for name, d in (('IID  ', iid), ('SHIFT', shift)):
        print(f'[R2] {name}  (learned vs Bayes sigma corr={d["learned_vs_bayes_sigma_corr"]:.3f})')
        n, c = d['naive'], d['calibrated']
        print(f"      NAIVE      miss={n['selective_miss']:.3f} Known={n['known_frac']:.2f} "
              f"c1={'PASS' if n['c1_pass'] else 'FAIL'}")
        print(f"      CALIBRATED miss={c['selective_miss']:.3f} Known={c['known_frac']:.2f} "
              f"abstain={c['abstain_frac']:.2f} tau={c['tau']:.3f} c1={'PASS' if c['c1_pass'] else 'FAIL'}")
    print(f"\n[R2] make-or-break (naive overconfident under shift -> false Known; calibrated abstains) = {demonstrated}")
    print(f"[R2] APEX-CERTIFY-R2 PASS = {R2_PASS}")


if __name__ == '__main__':
    main()
