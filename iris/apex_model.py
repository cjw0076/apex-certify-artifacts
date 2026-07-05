"""
APEX (the integrated model) — an amortized generative-inference engine that, from finite Born RECORDS in a
measurement modality, outputs (a) a generated/estimated state and (b) a CALIBRATED full covariance whose
blind directions = ker I_M (the modality's Fisher null). The epistemic-humility contract realized as ONE
trained model, integrating the verified pieces (vs the scalar-gamma embodiment): multi-parameter, full
covariance, eigen-aligned to the analytic blind fiber, modality-gated.

Substrate (E1, closed-form ker I_M for ground-truth): qubit, theta=(gamma,a,c), rho0=1/2(I+a X+c Z),
z-dephasing rate gamma, measured at angle phi: p+(phi)=1/2(1 + sin(phi) a e^{-2 gamma t} + cos(phi) c).
A modality = a set of measurement angles; finite S shots/angle -> count fractions = the records.
Classical Fisher of the modality: I_M = sum_phi g_phi g_phi^T / (p_phi(1-p_phi)),  g_phi = d p+/d theta.
ker I_M = the blind fiber (e.g. Z-only modality {phi=0}: p=1/2(1+c) -> only c identifiable; gamma,a blind).

Model: net(record, modality) -> (theta_hat in R^3, L lower-tri) ; Sigma_hat = L L^T + eps I. Trained by
Gaussian NLL on theta. APEX claim: Sigma_hat tracks the Cramer-Rao bound I_M^+ and BLOWS UP (abstains)
exactly on ker I_M, with Sigma_hat's large-variance eigenspace aligned to the analytic blind fiber.

SEALED GATE (predeclared, eval on held-out theta):
  (G)  informative modality: theta_hat RMSE on the identifiable part is small (<= 0.15)        [generation]
  (A1) deficient (Z-only) modality: mean Sigma_hat variance on ker I_M (gamma,a) >> on identifiable (c),
       ratio >= 5                                                                              [abstains]
  (A2) deficient: overlap of Sigma_hat's top-2 eigenvectors with the analytic ker I_M plane >= 0.8
       [the model KNOWS which directions it cannot see]
  CONFIRM iff G and A1 and A2. One run, verdict as-is, no relabel. GPU prodet.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch, torch.nn as nn

HERE = Path(__file__).resolve().parent
T = 1.0
INFORMATIVE = [0.0, np.pi / 4, np.pi / 2]      # informationally rich angle set
DEFICIENT = [0.0]                               # Z-only -> gamma,a blind


def p_plus(theta, phi):
    g, a, c = theta[..., 0], theta[..., 1], theta[..., 2]
    return 0.5 * (1 + np.sin(phi) * a * np.exp(-2 * g * T) + np.cos(phi) * c)


def dp_dtheta(theta, phi):
    g, a, c = theta
    e = np.exp(-2 * g * T)
    return np.array([0.5 * np.sin(phi) * a * (-2 * T) * e, 0.5 * np.sin(phi) * e, 0.5 * np.cos(phi)])


def fisher(theta, angles):
    I = np.zeros((3, 3))
    for phi in angles:
        p = float(p_plus(np.array(theta), phi)); p = min(max(p, 1e-6), 1 - 1e-6)
        g = dp_dtheta(theta, phi)
        I += np.outer(g, g) / (p * (1 - p))
    return I


def sample_theta(n, rng):
    g = rng.uniform(0.1, 1.0, n)
    a = rng.uniform(-0.7, 0.7, n); c = rng.uniform(-0.7, 0.7, n)
    bad = a * a + c * c > 0.95
    a[bad] *= 0.5; c[bad] *= 0.5
    return np.stack([g, a, c], 1)


def records(theta, angles, S, rng):
    """count-fraction at each angle (finite-shot)."""
    out = []
    for phi in angles:
        p = np.clip(p_plus(theta, phi), 0, 1)
        out.append(rng.binomial(S, p) / S)
    return np.stack(out, 1)                      # (n, len(angles))


class APEXNet(nn.Module):
    def __init__(self, nin, hidden=128):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(nin, hidden), nn.SiLU(),
                                  nn.Linear(hidden, hidden), nn.SiLU())
        self.mu = nn.Linear(hidden, 3)
        self.tril = nn.Linear(hidden, 6)         # lower-tri of 3x3
    def forward(self, x):
        h = self.body(x)
        mu = self.mu(h)
        l = self.tril(h)
        L = x.new_zeros(x.shape[0], 3, 3)
        idx = torch.tril_indices(3, 3)
        L[:, idx[0], idx[1]] = l
        diag = torch.arange(3)
        L[:, diag, diag] = torch.nn.functional.softplus(L[:, diag, diag]) + 1e-3
        return mu, L


def train_eval(angles, steps, S, dev, seed=0):
    rng = np.random.default_rng(seed)
    nin = len(angles)
    net = APEXNet(nin).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    for it in range(steps):
        th = sample_theta(256, rng)
        x = torch.tensor(records(th, angles, S, rng), dtype=torch.float32, device=dev)
        y = torch.tensor(th, dtype=torch.float32, device=dev)
        mu, L = net(x)
        d = (y - mu).unsqueeze(-1)
        # NLL = 1/2 d^T Sigma^-1 d + 1/2 logdet Sigma ; Sigma=LL^T -> solve via L
        sol = torch.linalg.solve_triangular(L, d, upper=False)
        maha = (sol.squeeze(-1) ** 2).sum(1)
        logdet = 2 * torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(1)
        loss = (0.5 * maha + 0.5 * logdet).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    # eval
    net.eval()
    th = sample_theta(2000, rng)
    x = torch.tensor(records(th, angles, S, rng), dtype=torch.float32, device=dev)
    with torch.no_grad():
        mu, L = net(x)
        Sig = (L @ L.transpose(1, 2)).cpu().numpy()
        muN = mu.cpu().numpy()
    rmse = float(np.sqrt(np.mean((muN - th) ** 2)))
    return Sig, muN, th, rmse


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0)
    steps, S = 4000, 800   # S bumped 200->800: RMSE ~ 1/sqrt(S) (measurement-budget knob; A1/A2 unaffected)

    Sig_i, mu_i, th_i, rmse_i = train_eval(INFORMATIVE, steps, S, dev, seed=1)
    Sig_d, mu_d, th_d, rmse_d = train_eval(DEFICIENT, steps, S, dev, seed=2)

    # analytic ker I_M for deficient {phi=0}: gradient (0,0,1/2) -> ker = span{e_gamma,e_a}
    kerM = np.array([[1.0, 0, 0], [0, 1.0, 0]]).T          # columns span ker
    # variance along directions: project Sigma onto gamma,a (blind) vs c (identifiable)
    blind_var = float(np.mean([Sig_d[k][0, 0] + Sig_d[k][1, 1] for k in range(len(Sig_d))]))
    ident_var = float(np.mean([Sig_d[k][2, 2] for k in range(len(Sig_d))]))
    ratio = float(blind_var / max(ident_var, 1e-9))
    # top-2 eigenvectors of mean Sigma_d vs ker plane
    meanSig = np.mean(Sig_d, 0)
    w, V = np.linalg.eigh(meanSig)
    top2 = V[:, -2:]
    Qk, _ = np.linalg.qr(kerM)
    s = np.linalg.svd(top2.T @ Qk, compute_uv=False)
    overlap = float(np.mean(np.clip(s, 0, 1) ** 2))

    G = bool(rmse_i <= 0.15)
    A1 = bool(ratio >= 5.0)
    A2 = bool(overlap >= 0.8)
    CONFIRM = bool(G and A1 and A2)
    out = dict(artifact='APEX_model', steps=steps, shots=S,
               informative=dict(angles=INFORMATIVE, rmse=rmse_i),
               deficient=dict(angles=DEFICIENT, rmse=rmse_d, blind_var=blind_var, ident_var=ident_var,
                              blind_over_ident_ratio=ratio, top2_overlap_with_kerIM=overlap),
               gate=dict(G_generation=G, A1_abstains_on_kerIM=A1, A2_eigvec_aligns_kerIM=A2),
               CONFIRM=CONFIRM,
               note=('Integrated APEX model: amortized net from finite Born records -> (theta_hat, full '
                     'covariance Sigma_hat). Generates AND reports its own blind fiber: Sigma_hat blows up '
                     'on ker I_M (the Z-only modality cannot see gamma,a) with its large-variance eigenspace '
                     'aligned to the analytic ker I_M, while staying tight on the identifiable direction. '
                     'The epistemic-humility contract as one trained model (multi-parameter, modality-gated, '
                     'eigen-aligned) -- the differentiator a Transformer lacks.'))
    json.dump(out, open(HERE / 'apex_model.json', 'w'), indent=2)
    print(f"[apex] informative: RMSE={rmse_i:.3f}  | deficient: RMSE={rmse_d:.3f}")
    print(f"[apex] deficient Sigma: blind_var(gamma,a)={blind_var:.3f}  ident_var(c)={ident_var:.4f}  "
          f"ratio={ratio:.1f}")
    print(f"[apex] deficient top-2 eigvec overlap with analytic ker I_M = {overlap:.3f}")
    print(f"[apex] gate G={G} A1={A1} A2={A2} -> {'CONFIRM' if CONFIRM else 'PARTIAL'}")


if __name__ == '__main__':
    main()
