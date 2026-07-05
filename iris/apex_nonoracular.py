"""
APEX non-oracular DQD — learn the CPTP reverse from FINITE MEASUREMENT RECORDS ONLY (no oracle rho).

Fleet review (gemini+codex+qwen3, 2026-06-15) central objection: apex_dqd_toy trains on analytic
rho_t(phi) = supervised state-prep/tomography regression, so the Mermin violation is "almost forced."
The de-risk: make it NON-ORACULAR — the only training signal is finite Born outcome counts in a set of
measurement bases; the model must INFER the off-diagonal coherence from records, and must FAIL exactly
where the chosen measurement experiment is deficient (the blind fiber). This jointly tests (i) records-
only learning works with an informative modality, and (ii) the experiment-deficiency keystone: the
learnable set = the non-deficient set; the blind fiber = the Le Cam/Blackwell deficiency null.

SEALED PREDECLARATION (anti-laundering):
  Target: GHZ_n(phi)=(|0..0>+e^{i phi}|1..1>)/sqrt(2), phi~U[0,2pi). n=3. Held-out phi for all eval.
  OBSERVATION = finite records only: for each training phi and each basis B in a basis SET, draw S Born
    shots -> empirical counts. The density matrix is NEVER given to the trainer.
  Model: amortized learned Stinespring isometry reverse V(t,phi) (E=d), rolled out from I/d to rho_hat(phi)
    (same generator as apex_dqd_toy). Trained END-TO-END (no intermediate rho targets).
  Loss (non-oracular): record NLL  -sum_B sum_o counts_B(o) log Tr[Pi_B^o rho_hat].  No QRE on matrices.
  Two modalities (the experiment-deficiency contrast):
    INFORMATIVE = {ZZZ, XXX, XYY, YXY, YYX}  (Z + the Mermin Pauli bases; X-type stats depend on phi).
    DEFICIENT   = {ZZZ}                        (GHZ Z-distribution is phi-INDEPENDENT -> phi invisible ->
                                                coherence structurally unobservable = the blind fiber).
  Eval (held-out phi): single-object Mermin <M_phi>; learned coherence |rho_hat[0,d-1]| (GHZ truth 0.5).
  Shot sweep S in {200, 2000, 20000} to locate the finite-shot break point (-> trick if T1 fails).

  GATE:
    T1 (records-only learning works) PASS iff INFORMATIVE, large S: held-out Mermin > 2.0 (decisive >3),
       |coherence| -> ~0.5. (Answers the oracle-supervision objection: coherence learned from RECORDS.)
    T2 (experiment-deficiency real) CONFIRM iff DEFICIENT: held-out Mermin <= ~2 (->0) AND |coherence|->0
       (the model does NOT fabricate unobservable coherence = calibrated abstention on the blind fiber).
    Founder prior: T1 "probably won't work" at small S -> report the break point; if even large S fails,
       the Stinespring physicality prior / multi-basis joint-consistency is the trick to add (logged).
  One run, verdict as-is. GPU (prodet).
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
Sdg = np.array([[1, 0], [0, -1j]], complex)
# single-qubit basis-change U: measure Pauli P = rotate by U then measure Z
UB1 = {'Z': I2, 'X': H1, 'Y': H1 @ Sdg}


def kron_list(ops):
    M = np.array([[1]], complex)
    for o in ops:
        M = np.kron(M, o)
    return M


def ghz_rho(n, phi):
    d = 2 ** n
    psi = np.zeros(d, complex); psi[0] = 1 / np.sqrt(2); psi[-1] = np.exp(1j * phi) / np.sqrt(2)
    return np.outer(psi, psi.conj())


def basis_U(spec):
    return kron_list([UB1[s] for s in spec])


def mermin3():
    return (kron_list([Xp, Xp, Xp]) - kron_list([Xp, Yp, Yp])
            - kron_list([Yp, Xp, Yp]) - kron_list([Yp, Yp, Xp]))


def Sphi_q1(n, phi):
    S = np.array([[1, 0], [0, np.exp(1j * phi)]], complex)
    return kron_list([S] + [I2] * (n - 1))


def probs(rho, U):  # outcome distribution in basis with change-of-basis U
    return np.clip(np.real(np.diag(U @ rho @ U.conj().T)), 0, None)


class IsoNet(nn.Module):
    def __init__(s, d, E, hidden=256, nt=8):
        super().__init__(); s.d, s.E, s.nt = d, E, nt
        s.embT = nn.Embedding(nt + 1, 16)
        s.net = nn.Sequential(nn.Linear(12 + 16, hidden), nn.SiLU(),
                              nn.Linear(hidden, hidden), nn.SiLU(),
                              nn.Linear(hidden, 2 * d * E * d))

    def feat(s, phi):
        ks = torch.tensor([1., 2., 3.], device=phi.device); ang = phi[:, None] * ks[None, :]
        return torch.cat([torch.sin(ang), torch.cos(ang), torch.sin(2 * ang), torch.cos(2 * ang)], 1)

    def forward(s, t_idx, phi):
        B = phi.shape[0]
        f = torch.cat([s.feat(phi), s.embT(t_idx)], 1)
        out = s.net(f).view(B, s.d * s.E, s.d, 2)
        M = torch.complex(out[..., 0], out[..., 1])
        U, _, Wh = torch.linalg.svd(M, full_matrices=False)
        return U @ Wh


def channel(V, rho, d, E):
    VR = torch.einsum('bad,bde->bae', V, rho)
    A = torch.einsum('bae,bce->bac', VR, V.conj()).view(-1, d, E, d, E)
    return torch.einsum('biaja->bij', A)


def rollout(net, phi_t, T, d, E, dev, ctyp):
    B = phi_t.shape[0]
    rho = torch.eye(d, dtype=ctyp, device=dev)[None].repeat(B, 1, 1) / d
    for t in range(T, 0, -1):
        V = net(torch.full((B,), t, device=dev), phi_t)
        rho = channel(V, rho, d, E)
        tr = torch.einsum('bii->b', rho).real[:, None, None]
        rho = rho / tr.to(rho.dtype)
    return rho


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=3); ap.add_argument('--T', type=int, default=6)
    ap.add_argument('--steps', type=int, default=3000); ap.add_argument('--B', type=int, default=48)
    ap.add_argument('--nphi', type=int, default=2000); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.smoke:
        a.steps, a.B, a.T, a.nphi = 60, 16, 4, 200
    n, T, d, E = a.n, a.T, 2 ** a.n, 2 ** a.n
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; ctyp = torch.complex64
    np.random.seed(0); torch.manual_seed(0)

    MERMIN_BASES = [('X', 'X', 'X'), ('X', 'Y', 'Y'), ('Y', 'X', 'Y'), ('Y', 'Y', 'X')]
    MODALITIES = {'informative': [('Z', 'Z', 'Z')] + MERMIN_BASES, 'deficient': [('Z', 'Z', 'Z')]}
    SHOTS = [200, 2000, 20000]

    # fixed held-out phi grid
    phis_te = np.linspace(0, 2 * np.pi, 24, endpoint=False) + 0.13
    M3 = mermin3()

    def make_records(basis_specs, S, phis):
        # returns dict: list over phi of {basis_idx: counts(d,)} ; plus U tensors
        Us = [torch.tensor(basis_U(b), dtype=ctyp, device=dev) for b in basis_specs]
        recs = []
        for ph in phis:
            rho = ghz_rho(n, ph)
            per = []
            for b in basis_specs:
                p = probs(rho, basis_U(b)); p = p / p.sum()
                c = np.random.multinomial(S, p)
                per.append(torch.tensor(c, dtype=torch.float32, device=dev))
            recs.append(per)
        return Us, recs

    def train_eval(modality, S):
        net = IsoNet(d, E, nt=T).to(dev); opt = torch.optim.Adam(net.parameters(), lr=2e-3)
        specs = MODALITIES[modality]
        phis_tr = np.random.uniform(0, 2 * np.pi, a.nphi)
        Us, recs = make_records(specs, S, phis_tr)
        idx_all = np.arange(a.nphi)
        for it in range(a.steps):
            mb = np.random.choice(idx_all, a.B, replace=False)
            phi_t = torch.tensor(phis_tr[mb], dtype=torch.float32, device=dev)
            rho = rollout(net, phi_t, T, d, E, dev, ctyp)
            loss = 0.0
            for bi, U in enumerate(Us):
                # p_o = real diag( U rho U^dag )
                UrhoU = torch.einsum('ij,bjk,kl->bil', U, rho, U.conj().T)
                p = torch.clamp(torch.einsum('bii->bi', UrhoU).real, 1e-9, 1.0)
                cnt = torch.stack([recs[m][bi] for m in mb])  # B x d
                loss = loss - (cnt * p.log()).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        # eval held-out
        net.eval()
        with torch.no_grad():
            rho = rollout(net, torch.tensor(phis_te, dtype=torch.float32, device=dev), T, d, E, dev, ctyp).cpu().numpy()
        merm, coh = [], []
        for k, phi in enumerate(phis_te):
            rh = 0.5 * (rho[k] + rho[k].conj().T)
            Sp = Sphi_q1(n, phi); Mphi = Sp @ M3 @ Sp.conj().T
            merm.append(float(np.real(np.trace(rh @ Mphi))))
            coh.append(float(np.abs(rh[0, d - 1])))
        return float(np.mean(merm)), float(np.mean(coh))

    out = {'artifact': 'APEX_nonoracular', 'n': n, 'T': T, 'steps': a.steps, 'nphi': a.nphi,
           'smoke': a.smoke, 'shots_swept': SHOTS, 'results': {}}
    for modality in ('informative', 'deficient'):
        out['results'][modality] = {}
        for S in SHOTS:
            m, c = train_eval(modality, S)
            out['results'][modality][str(S)] = {'mermin': m, 'coherence_absrho0d': c}
            print(f"[nonorac] {modality:11s} S={S:6d}: Mermin={m:+.3f}  |coh|={c:.3f}", flush=True)

    inf = out['results']['informative']; defi = out['results']['deficient']
    bestS = str(SHOTS[-1])
    T1 = bool(inf[bestS]['mermin'] > 2.0)
    T1_decisive = bool(inf[bestS]['mermin'] > 3.0)
    T2 = bool(defi[bestS]['mermin'] <= 2.0 and defi[bestS]['coherence_absrho0d'] < 0.15)
    # break point: smallest S with informative Mermin>2
    bp = next((S for S in SHOTS if inf[str(S)]['mermin'] > 2.0), None)
    out['T1_records_only_learning_works'] = T1
    out['T1_decisive_gt3'] = T1_decisive
    out['T2_experiment_deficiency_confirmed'] = T2
    out['break_point_shots'] = bp
    out['verdict'] = (
        ('T1_PASS_records_only_coherence_learned' if T1 else 'T1_FAIL_records_only_insufficient')
        + '__' + ('T2_CONFIRM_deficiency_real' if T2 else 'T2_unclear'))
    out['note'] = ('Non-oracular: trained from finite Born records only (no oracle rho). Stinespring '
                   'reverse guarantees a physical rho_hat (built-in physicality prior). T1: did the model '
                   'LEARN coherence from records (informative modality)? T2: does it correctly fail to '
                   'fabricate unobservable coherence (deficient Z-only modality = blind fiber)?')
    json.dump(out, open(HERE / ('apex_nonoracular' + ('_smoke' if a.smoke else '') + '.json'), 'w'), indent=2)
    print(f"\n[nonorac] T1(records-only learns)={T1} decisive={T1_decisive} | "
          f"T2(deficiency real)={T2} | break_point_shots={bp}\n[nonorac] verdict -> {out['verdict']}")


if __name__ == '__main__':
    main()
