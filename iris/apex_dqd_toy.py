"""
APEX step-1 — discrete quantum diffusion (DQD) minimal toy, with a LEARNED CPTP reverse.

The premise-check (apex_premise_check.py, no training) showed off-diagonal coherence is structurally
load-bearing on a complementary basis. This script asks the next question: does an actually-LEARNED
quantum generative process (density operator + depolarizing forward + learned CPTP reverse + Born
readout) realize that separation — and does it survive the SKEPTIC-PROOF gate (a single learned object
violating a classical-realism bound across mutually incompatible bases, no per-basis refit)?

Genesis-adviser convergence (a16d2909, 2026-06-15): the static Z/X gate is a one-step shadow; the
load-bearing claim is a single-object Mermin violation (LHV bound 2, QM max 4, diagonal-rho gives 0).
Measurement back-action is NO-GO for step-1 (separated to step-2). anti-vacuity wall: ONE learned
object, many incompatible questions, NO per-basis refit.

SEALED PREDECLARATION (anti-Sprint1):
  Family (non-degenerate conditional generation): GHZ_n(phi) = (|0..0> + e^{i phi}|1..1>)/sqrt(2),
    phi ~ U[0,2pi). n=3 primary (Mermin/GHZ paradox). Held-out phi for all eval.
  Forward (noising) = depolarizing CPTP, schedule lambda_t = cos^2(0.5 pi t/T), T steps:
    rho_t(phi) = lambda_t |GHZ(phi)><GHZ(phi)| + (1-lambda_t) I/d.  (lambda_T=0 -> rho_T = I/d.)
  Reverse (denoising) = AMORTIZED learned Stinespring isometry V(t,phi) (env dim E=d), CPTP channel
    R_t(rho) = Tr_E[V rho V^dag]; V from a network output via SVD-polar (V^dag V = I exactly).
  Training = QRE-ELBO surrogate: minimize sum_t  -Re Tr[ rho_{t-1}(phi) log R_t(rho_t(phi)) ]
    (= Umegaki QRE up to a theta-independent target-entropy constant; eps-regularized log). One
    amortized net over (t,phi). Sampling = roll out reverse chain from I/d.
  Baseline = BEST-CASE classical (diagonal) upper bound: net phi->softmax_d, directly trained to
    maximize joint (Z+X) match. Strictly STRONGER than any D3PM (whose reachable set is the diagonal
    states); if best-case diagonal fails, every D3PM fails. Its Mermin is 0 analytically (M's terms
    are off-diagonal Paulis).
  Metrics (held-out phi): classical fidelity F(p,q)=(sum sqrt(p_i q_i))^2 for Z-basis and X-basis
    (X = H^{otimes n} rotated). Mermin <M_phi> on the SINGLE generated rho_hat(phi), where
    M_phi = S_phi M_3 S_phi^dag (S_phi = diag(1,e^{i phi}) on qubit 1; keeps LHV bound 2, GHZ -> 4).
    Coherence-ablation: zero off-diagonals of rho_hat -> recompute (must collapse Mermin and X).

  SEALED GATE (n=3). PASS iff ALL:
    (Q1) quantum Mermin >= 3.0           (decisive LHV-bound-2 violation; QM ceiling 4)
    (Q2) classical-best Mermin == 0 AND ablated-quantum Mermin <= 2.0   (coherence load-bearing:
         ablation drops the violation below the classical bound)
    (Q3) quantum X-fid >= 0.90 AND quantum Z-fid >= 0.95
    (Q4) classical-best Z-fid >= 0.95 AND classical-best X-fid <= 0.80  (the gap is complementary-
         basis, not overall capacity: classical CAN do Z, CANNOT do X)
  KILL iff quantum Mermin <= 2 (no quantum win) OR ablated Mermin > 2 (ablation doesn't kill it ->
    violation not sourced in coherence -> suspect) OR quantum X-fid < classical-best X-fid.
  PARTIAL otherwise. One run, verdict reported as-is. GPU (prodet).
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import torch, torch.nn as nn

HERE = Path(__file__).resolve().parent
I2 = np.eye(2, dtype=complex)
Xp = np.array([[0, 1], [1, 0]], complex)
Yp = np.array([[0, -1j], [1j, 0]], complex)
H1 = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)


def kron_list(ops):
    M = np.array([[1]], complex)
    for o in ops:
        M = np.kron(M, o)
    return M


def ghz_psi(n, phi):
    d = 2 ** n
    psi = np.zeros(d, complex)
    psi[0] = 1 / np.sqrt(2)
    psi[-1] = np.exp(1j * phi) / np.sqrt(2)
    return psi


def ghz_rho(n, phi):
    psi = ghz_psi(n, phi)
    return np.outer(psi, psi.conj())


def Hn(n):
    return kron_list([H1] * n)


def mermin3():
    # M_3 = XXX - XYY - YXY - YYX ; LHV bound 2, GHZ_3 -> 4, diagonal rho -> 0
    return (kron_list([Xp, Xp, Xp]) - kron_list([Xp, Yp, Yp])
            - kron_list([Yp, Xp, Yp]) - kron_list([Yp, Yp, Xp]))


def Sphi_q1(n, phi):
    S = np.array([[1, 0], [0, np.exp(1j * phi)]], complex)
    return kron_list([S] + [I2] * (n - 1))


# ---------- numpy eval helpers ----------
def zdist(rho):
    return np.clip(np.real(np.diag(rho)), 0, None)


def xdist(rho, U):
    return np.clip(np.real(np.diag(U @ rho @ U.conj().T)), 0, None)


def cfid(p, q):
    p = p / (p.sum() + 1e-12); q = q / (q.sum() + 1e-12)
    return float(np.sum(np.sqrt(p * q)) ** 2)


def mermin_val(rho, Mphi):
    return float(np.real(np.trace(rho @ Mphi)))


# ---------- model ----------
class IsoNet(nn.Module):
    """Amortized: (t,phi) -> Stinespring isometry V (dE x d) via SVD-polar of a learned complex matrix."""
    def __init__(self, d, E, hidden=256, nt=8):
        super().__init__()
        self.d, self.E, self.nt = d, E, nt
        fdim = 2 * 6 + 1  # phi fourier (6 sin/cos) + t scalar embed expanded below
        self.embT = nn.Embedding(nt + 1, 16)
        din = 12 + 16
        self.net = nn.Sequential(
            nn.Linear(din, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2 * d * E * d))

    def feat(self, phi):
        ks = torch.tensor([1., 2., 3.], device=phi.device)
        ang = phi[:, None] * ks[None, :]
        return torch.cat([torch.sin(ang), torch.cos(ang),
                          torch.sin(2 * ang), torch.cos(2 * ang)], dim=1)  # B x 12

    def forward(self, t_idx, phi):
        B = phi.shape[0]
        f = torch.cat([self.feat(phi), self.embT(t_idx)], dim=1)
        out = self.net(f).view(B, self.d * self.E, self.d, 2)
        M = torch.complex(out[..., 0], out[..., 1])          # B x dE x d
        # SVD-polar: M = U S Wh ; V = U @ Wh  (thin) -> V^dag V = I_d
        U, S, Wh = torch.linalg.svd(M, full_matrices=False)
        V = U @ Wh
        return V  # B x dE x d


def channel(V, rho, d, E):
    # R(rho) = Tr_E[ V rho V^dag ];  V: B x dE x d, rho: B x d x d
    VR = torch.einsum('bad,bde->bae', V, rho)          # B x dE x d
    A = torch.einsum('bae,bce->bac', VR, V.conj())     # B x dE x dE
    A = A.view(-1, d, E, d, E)
    return torch.einsum('biaja->bij', A)               # partial trace over env -> B x d x d


def logm_herm(sig, eps, d, dev):
    sig = 0.5 * (sig + sig.conj().transpose(-1, -2))
    Idd = torch.eye(d, dtype=sig.dtype, device=dev)[None]
    sig = (1 - eps) * sig + eps * Idd / d
    w, U = torch.linalg.eigh(sig)
    w = torch.clamp(w.real, min=eps / d)
    return U @ torch.diag_embed(w.log().to(U.dtype)) @ U.conj().transpose(-1, -2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=3)
    ap.add_argument('--T', type=int, default=8)
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--B', type=int, default=64)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.smoke:
        a.steps, a.B, a.T = 60, 16, 6
    n, T = a.n, a.T
    d, E = 2 ** n, 2 ** n
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ctyp = torch.complex64
    torch.manual_seed(0); np.random.seed(0)

    lam = np.cos(0.5 * np.pi * np.arange(T + 1) / T) ** 2     # lam[0]=1 .. lam[T]=0
    Idd_np = np.eye(d, dtype=complex) / d
    U_H = Hn(n)
    M3 = mermin3() if n == 3 else None

    # ---- quantum DQD trainer ----
    net = IsoNet(d, E, nt=T).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    Idd = torch.tensor(Idd_np, dtype=ctyp, device=dev)
    eps = 1e-4

    def rho_t_batch(phis, t):
        r0 = np.stack([ghz_rho(n, p) for p in phis])
        return torch.tensor(lam[t] * r0 + (1 - lam[t]) * Idd_np[None], dtype=ctyp, device=dev)

    for it in range(a.steps):
        phis = np.random.uniform(0, 2 * np.pi, a.B)
        phi_t = torch.tensor(phis, dtype=torch.float32, device=dev)
        loss = 0.0
        for t in range(1, T + 1):
            rt = rho_t_batch(phis, t)
            tgt = rho_t_batch(phis, t - 1)
            V = net(torch.full((a.B,), t, device=dev), phi_t)
            sig = channel(V, rt, d, E)
            logsig = logm_herm(sig, eps, d, dev)
            # -Re Tr[ tgt @ logsig ]  (QRE up to target-entropy const)
            ce = -torch.einsum('bij,bji->b', tgt, logsig).real.mean()
            loss = loss + ce
        opt.zero_grad(); loss.backward(); opt.step()
        if (it % max(1, a.steps // 8) == 0) or it == a.steps - 1:
            print(f"[dqd] step {it} loss/T={float(loss)/T:.4f}", flush=True)

    # ---- sample (rollout from I/d) on held-out phi ----
    net.eval()
    phis_te = np.linspace(0, 2 * np.pi, 24, endpoint=False) + 0.13  # held-out grid, offset
    with torch.no_grad():
        rho = torch.tensor(np.repeat(Idd_np[None], len(phis_te), 0), dtype=ctyp, device=dev)
        phi_t = torch.tensor(phis_te, dtype=torch.float32, device=dev)
        for t in range(T, 0, -1):
            V = net(torch.full((len(phis_te),), t, device=dev), phi_t)
            rho = channel(V, rho, d, E)
            tr = torch.einsum('bii->b', rho).real[:, None, None]
            rho = rho / tr.to(rho.dtype)                       # renormalize (numerical)
    rho_hat = rho.cpu().numpy()

    # ---- quantum metrics ----
    qz, qx, qm, qm_abl, qx_abl = [], [], [], [], []
    for k, phi in enumerate(phis_te):
        rh = rho_hat[k]; rh = 0.5 * (rh + rh.conj().T)
        tgt = ghz_rho(n, phi)
        qz.append(cfid(zdist(rh), zdist(tgt)))
        qx.append(cfid(xdist(rh, U_H), xdist(tgt, U_H)))
        if M3 is not None:
            S = Sphi_q1(n, phi); Mphi = S @ M3 @ S.conj().T
            qm.append(mermin_val(rh, Mphi))
            rabl = np.diag(np.diag(rh))                        # coherence ablation
            qm_abl.append(mermin_val(rabl, Mphi))
            qx_abl.append(cfid(xdist(rabl, U_H), xdist(tgt, U_H)))
    Q = dict(z=float(np.mean(qz)), x=float(np.mean(qx)),
             mermin=(float(np.mean(qm)) if qm else None),
             mermin_abl=(float(np.mean(qm_abl)) if qm_abl else None),
             x_abl=(float(np.mean(qx_abl)) if qx_abl else None))

    # ---- best-case classical (diagonal) baseline ----
    class CNet(nn.Module):
        def __init__(s):
            super().__init__()
            s.net = nn.Sequential(nn.Linear(12, 128), nn.SiLU(), nn.Linear(128, 128),
                                  nn.SiLU(), nn.Linear(128, d))
        def feat(s, phi):
            ks = torch.tensor([1., 2., 3.], device=phi.device); ang = phi[:, None] * ks[None, :]
            return torch.cat([torch.sin(ang), torch.cos(ang), torch.sin(2*ang), torch.cos(2*ang)], 1)
        def forward(s, phi):
            return torch.softmax(s.net(s.feat(phi)), dim=1)

    cnet = CNet().to(dev); copt = torch.optim.Adam(cnet.parameters(), lr=3e-3)
    UHt = torch.tensor(np.abs(U_H) ** 2, dtype=torch.float32, device=dev)  # X-dist of diagonal p = (|U|^2) p
    csteps = 30 if a.smoke else 3000
    for it in range(csteps):
        phis = np.random.uniform(0, 2 * np.pi, a.B); phi_t = torch.tensor(phis, dtype=torch.float32, device=dev)
        p = cnet(phi_t)                                        # B x d  (diagonal populations)
        tz = torch.tensor(np.stack([zdist(ghz_rho(n, ph)) for ph in phis]), dtype=torch.float32, device=dev)
        tx = torch.tensor(np.stack([xdist(ghz_rho(n, ph), U_H) for ph in phis]), dtype=torch.float32, device=dev)
        px = p @ UHt.T                                         # model X-dist (linear in p)
        klz = (tz * (tz.clamp_min(1e-9).log() - p.clamp_min(1e-9).log())).sum(1).mean()
        klx = (tx * (tx.clamp_min(1e-9).log() - px.clamp_min(1e-9).log())).sum(1).mean()
        loss = klz + klx
        copt.zero_grad(); loss.backward(); copt.step()
    with torch.no_grad():
        p_te = cnet(torch.tensor(phis_te, dtype=torch.float32, device=dev)).cpu().numpy()
    cz, cx = [], []
    for k, phi in enumerate(phis_te):
        tgt = ghz_rho(n, phi)
        cz.append(cfid(p_te[k], zdist(tgt)))
        cx.append(cfid((np.abs(U_H) ** 2) @ p_te[k], xdist(tgt, U_H)))
    C = dict(z=float(np.mean(cz)), x=float(np.mean(cx)), mermin=0.0)  # diagonal -> Mermin 0 exactly

    # ---- sealed gate ----
    g = {}
    g['Q1_quantum_mermin_ge_3'] = bool(Q['mermin'] is not None and Q['mermin'] >= 3.0)
    g['Q2_ablation_kills'] = bool(C['mermin'] == 0.0 and Q['mermin_abl'] is not None and Q['mermin_abl'] <= 2.0)
    g['Q3_quantum_bases_ok'] = bool(Q['x'] >= 0.90 and Q['z'] >= 0.95)
    g['Q4_classical_gap_is_complementary'] = bool(C['z'] >= 0.95 and C['x'] <= 0.80)
    PASS = all(g.values())
    KILL = bool((Q['mermin'] is not None and Q['mermin'] <= 2.0)
                or (Q['mermin_abl'] is not None and Q['mermin_abl'] > 2.0)
                or (Q['x'] < C['x']))
    verdict = 'PASS_dqd_learned_quantum_advantage' if PASS else ('KILL' if KILL else 'PARTIAL')

    res = dict(artifact='APEX_dqd_toy', n=n, T=T, steps=a.steps, smoke=a.smoke,
               quantum=Q, classical_bestcase_diagonal=C, gate=g, PASS=PASS, KILL=KILL, verdict=verdict,
               note=('step-1 discrete quantum diffusion: LEARNED CPTP reverse. Skeptic-proof gate = '
                     'single-object Mermin violation (LHV bound 2) that best-case diagonal/D3PM cannot '
                     'reach (=0), killed by coherence-ablation. NO measurement back-action (step-2). '
                     'NO per-basis refit (single learned object across incompatible bases).'))
    suffix = '_smoke' if a.smoke else ''
    json.dump(res, open(HERE / f'apex_dqd_toy{suffix}.json', 'w'), indent=2)
    print(f"\n[dqd] QUANTUM  Z={Q['z']:.3f} X={Q['x']:.3f} Mermin={Q['mermin']} "
          f"| ablated Mermin={Q['mermin_abl']} X={Q['x_abl']}")
    print(f"[dqd] CLASSIC  Z={C['z']:.3f} X={C['x']:.3f} Mermin={C['mermin']} (best-case diagonal)")
    print(f"[dqd] gate={g}\n[dqd] verdict -> {verdict}")


if __name__ == '__main__':
    main()
