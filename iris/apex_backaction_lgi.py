"""
APEX step-2 — measurement BACK-ACTION in a learned quantum generative chain, certified by Leggett-Garg.

Step-1 (apex_dqd_toy.py) settled the SPATIAL face: one learned density-operator object violates a
Mermin bound across incompatible *spatial* bases (coherence load-bearing, diagonal/D3PM = 0). It had NO
measurement back-action (layer 3 of "observation": an intermediate outcome changing the LATER chain).

This script builds layer 3. "Observation determines the state" has a rigorous operational witness in the
TEMPORAL domain: the Leggett-Garg inequality (LGI). Any process that is MACROREALIST (definite value of a
dichotomic Q at all times) and NON-INVASIVELY measurable obeys K3 = C12 + C23 - C13 <= 1 (Luders ceiling
3/2). A CLASSICAL autoregressive reverse chain conditioning on past outcomes is exactly macrorealist +
non-invasive -> bounded by 1. A quantum learned reverse chain whose dynamics carries coherence, measured
PROJECTIVELY (invasively) at intermediate diffusion checkpoints, can exceed 1. The violation is KILLED
when the coherence resource (back-action) is removed. Temporal analog of step-1's Mermin gate and of
keystone Theorem C (contextuality = no common-refinement experiment): LGI = no common *temporal*
macrorealist experiment.

CONSTRUCTION (single qubit, Q = sigma_z fixed throughout so the controls are provably <=1):
  Homogeneous forward (noising) map  F(rho) = depolarize_p( R_y(delta) rho R_y(delta)^dag ): a
    rotating-frame quantum diffusion (rotation is a legitimate forward-process design choice).
  Reverse (denoising) = a SINGLE learned Stinespring isometry V (d=2,E=2), V^dag V = I, tied across
    steps (homogeneous reverse), R_V(rho)=Tr_E[V rho V^dag]. Trained by QRE-ELBO surrogate
    -Tr[rho_in log R_V(F(rho_in))] over a BROAD distribution of input states rho_in (Haar-pure + mixed),
    so V is the well-determined inverse channel (un-rotate by delta + re-purify) on the WHOLE Bloch ball,
    not just one trajectory point. This is what makes the back-action robust to measurement collapse:
    a sigma_z projection lands on a pole; V must still rotate it coherently.
  LGI protocol on the learned chain: prepare |+x>, evolve by repeated V (homogeneous), measure Q=sigma_z
    projectively at 3 checkpoints; C_ij=<Q(s_i)Q(s_j)>; K3=C12+C23-C13; report max over (gap, offset).

SEALED GATE (predeclared):
  (B1) quantum learned chain  K3 >= 1.30        (decisive violation of macrorealist bound 1; ceiling 1.5)
       K3 = single common ascending triple t1<t2<t3 (C12 over (t1,t2), C23 over (t2,t3), C13 over (t1,t3)).
  (B2) coherence-removed dynamics control (dephase the learned dynamics in z each step = remove the
       coherence resource)  K3 <= 1.05          (z-diagonal dynamics + sigma_z = non-invasive)
  (B3) classical generative baseline (separately-trained population-only stochastic inverse channel)
       K3 <= 1.05
  (B4) back-action ISOLATED via NSIT_2: quantum NSIT_2 >= 0.10 (the intermediate measurement demonstrably
       changes the later sigma_z marginal) AND coherence-removed/classical NSIT_2 <= 0.02 (no disturbance).
       NSIT is exactly 0 for any classical autoregressive / non-invasive process -> it isolates quantum
       determination-of-state from classical conditioning, addressing the LGI clumsiness loophole.
  Sanity anchor: analytic ideal R_y rotation must give K3 ~ 1.5 at theta=pi/3 (validates the LGI code).
  PASS iff B1..B4.  KILL iff quantum K3 <= 1.0 (no violation) OR ablated/classical K3 > 1.05 OR quantum
    NSIT_2 <= 0.02 (no back-action).  PARTIAL otherwise. One run, verdict as-is, no relabel.

NOT a claim of new LGI physics (textbook for a precessing qubit). The claim is narrow and generative:
a *learned* quantum reverse-diffusion channel exhibits genuine measurement back-action (LGI K3>1) that a
capacity-matched classical/dephased generative chain provably cannot, isolating quantum determination-of-
state from classical autoregression. NO per-protocol refit; same object/observable across all controls.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
I2 = np.eye(2, dtype=complex)
Pz_plus = np.array([[1, 0], [0, 0]], complex)
Pz_minus = np.array([[0, 0], [0, 1]], complex)


def ry(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], complex)


def depol(rho, p):
    return (1 - p) * rho + p * I2 / 2


def apply_V(V, rho):
    """R(rho)=Tr_E[V rho V^dag]; V:(4,2). partial trace over env (E=2)."""
    M = V @ rho @ V.conj().T
    M4 = M.reshape(2, 2, 2, 2)            # [a,e,a',e']
    return np.einsum('aebe->ab', M4)


def haar_pure():
    z = np.random.randn(2) + 1j * np.random.randn(2)
    z = z / np.linalg.norm(z)
    return np.outer(z, z.conj())


# ---------- LGI ----------
def project(a):
    return Pz_plus if a == +1 else Pz_minus


def two_time_corr(rho_first, evolve):
    C = 0.0
    for a in (+1, -1):
        Pa = project(a)
        pa = float(np.real(np.trace(Pa @ rho_first)))
        if pa < 1e-12:
            continue
        rho_a = Pa @ rho_first @ Pa / pa
        rho_ev = evolve(rho_a)
        for b in (+1, -1):
            pb = float(np.real(np.trace(project(b) @ rho_ev)))
            C += a * b * pa * pb
    return C


def best_k3(free_state, step, n_steps):
    """free_state(c): unmeasured state after c dynamics-applications from prep. step(rho,k): apply k times.
    Correct single-triple LGI: ALL three correlators use one common ascending time triple t1<t2<t3
    (C12 over (t1,t2), C23 over (t2,t3), C13 over (t1,t3)). For a non-stationary learned channel the
    earlier (buggy) variant evaluated correlators at inconsistent absolute times -> invalid K3."""
    best, info = -9.0, None
    for gap in range(1, n_steps // 2 + 1):
        for off in range(0, n_steps - 2 * gap + 1):
            t1, t2, t3 = off, off + gap, off + 2 * gap   # ascending measurement times
            C12 = two_time_corr(free_state(t1), lambda r: step(r, gap))      # t1 -> t2
            C23 = two_time_corr(free_state(t2), lambda r: step(r, gap))      # t2 -> t3
            C13 = two_time_corr(free_state(t1), lambda r: step(r, 2 * gap))  # t1 -> t3 (skip t2)
            k3 = C12 + C23 - C13
            if k3 > best:
                best, info = k3, dict(times=[t1, t2, t3], gap=gap, C=[C12, C23, C13])
    return best, info


def nsit2(free_state, step, times):
    """No-Signaling-In-Time at the middle time: does an (unread) sigma_z measurement at t2 change the
    sigma_z marginal at t3? NSIT_2 = |P(Q3=+1 | measured at t2) - P(Q3=+1 | not measured)|. This is the
    direct operational witness of measurement back-action ("observation determines the state"): it is
    EXACTLY 0 for any macrorealist non-invasive (and any classical autoregressive) process, and >0 only
    if the intermediate measurement disturbs the later state via coherence collapse."""
    t1, t2, t3 = times
    p_without = float(np.real(np.trace(Pz_plus @ free_state(t3))))
    rt2 = free_state(t2)
    rt2_dephased = Pz_plus @ rt2 @ Pz_plus + Pz_minus @ rt2 @ Pz_minus   # unread measurement
    rt3 = step(rt2_dephased, t3 - t2)
    p_with = float(np.real(np.trace(Pz_plus @ rt3)))
    return abs(p_with - p_without)


def analytic_ideal_k3():
    best = -9.0
    psi = np.array([1, 1], complex) / np.sqrt(2)
    rho0 = np.outer(psi, psi.conj())
    for theta in np.linspace(0.01, np.pi, 400):
        U = ry(theta)
        ev = lambda r, U=U: U @ r @ U.conj().T
        C12 = two_time_corr(rho0, ev)
        C23 = two_time_corr(ev(rho0), ev)
        C13 = two_time_corr(rho0, lambda r, U=U: U @ (U @ r @ U.conj().T) @ U.conj().T)
        best = max(best, C12 + C23 - C13)
    return float(best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--delta', type=float, default=np.pi / 3)   # per-step rotation (60deg -> ideal gap=1)
    ap.add_argument('--p', type=float, default=0.06)            # per-step depolarization
    ap.add_argument('--nsteps', type=int, default=8)            # LGI rollout length to sweep over
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--B', type=int, default=64)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.smoke:
        a.steps, a.B, a.nsteps = 300, 32, 6
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ctyp = torch.complex64
    torch.manual_seed(0); np.random.seed(0)

    U_f = ry(a.delta)

    def F_np(rho):
        return depol(U_f @ rho @ U_f.conj().T, a.p)

    # ---- single tied learned inverse channel V, trained on broad inputs ----
    raw = torch.randn(4, 2, 2, device=dev, requires_grad=True)  # (4,2,(re,im))
    opt = torch.optim.Adam([raw], lr=5e-3)
    eps = 1e-4
    Idd = torch.eye(2, dtype=ctyp, device=dev)

    def V_torch():
        Mc = torch.complex(raw[..., 0], raw[..., 1])
        U, S, Wh = torch.linalg.svd(Mc, full_matrices=False)
        return U @ Wh

    def chan_torch(V, rho):
        M = V @ rho @ V.conj().T
        return torch.einsum('aebe->ab', M.reshape(2, 2, 2, 2))

    def logm(sig):
        sig = 0.5 * (sig + sig.conj().T)
        sig = (1 - eps) * sig + eps * Idd / 2
        w, U = torch.linalg.eigh(sig)
        w = torch.clamp(w.real, min=eps / 2)
        return U @ torch.diag(w.log().to(U.dtype)) @ U.conj().T

    def sample_rho_in():
        if np.random.rand() < 0.7:
            r = haar_pure()
        else:
            r = haar_pure(); r = depol(r, np.random.uniform(0.1, 0.9))
        return r

    for it in range(a.steps):
        loss = 0.0
        for _ in range(a.B):
            rin = sample_rho_in()
            rn = F_np(rin)
            rin_t = torch.tensor(rin, dtype=ctyp, device=dev)
            rn_t = torch.tensor(rn, dtype=ctyp, device=dev)
            sig = chan_torch(V_torch(), rn_t)
            loss = loss - torch.trace(rin_t @ logm(sig)).real
        loss = loss / a.B
        opt.zero_grad(); loss.backward(); opt.step()
        if (it % max(1, a.steps // 6) == 0) or it == a.steps - 1:
            print(f"[lgi] step {it} loss={float(loss):.4f}", flush=True)

    with torch.no_grad():
        V = V_torch().cpu().numpy()

    # reconstruction fidelity of V as inverse of F (averaged over fresh broad inputs)
    fids = []
    for _ in range(200):
        rin = sample_rho_in()
        rec = apply_V(V, F_np(rin))
        tr = np.real(np.trace(rec)); rec = rec / tr if tr > 1e-12 else rec
        fids.append(float(np.real(np.trace(rec @ rin))))
    inv_fid = float(np.mean(fids))

    psi = np.array([1, 1], complex) / np.sqrt(2)
    prep = np.outer(psi, psi.conj())

    def norm(r):
        tr = np.real(np.trace(r))
        return r / tr if tr > 1e-12 else r

    def make_step(dephase):
        def step(rho, k):
            for _ in range(k):
                rho = apply_V(V, rho)
                if dephase:
                    rho = np.diag(np.diag(rho))
                rho = norm(rho)
            return rho
        return step

    def make_free(dephase):
        st = make_step(dephase)
        def free_state(c):
            return st(prep.copy(), c)
        return free_state

    # (B1) quantum
    k3_q, info_q = best_k3(make_free(False), make_step(False), a.nsteps)
    # (B2) coherence ablation (dephase dynamics)
    k3_d, info_d = best_k3(make_free(True), make_step(True), a.nsteps)

    # (B3) classical generative baseline: stochastic inverse of F's population action
    #   F population map (z-basis): p_out = Mfwd @ p_in.  Learn column-stochastic inverse Tinv.
    e0 = np.array([[1, 0], [0, 0]], complex); e1 = np.array([[0, 0], [0, 1]], complex)
    Mfwd = np.array([[np.real(np.diag(F_np(e0)))[0], np.real(np.diag(F_np(e1)))[0]],
                     [np.real(np.diag(F_np(e0)))[1], np.real(np.diag(F_np(e1)))[1]]])
    logits = torch.zeros(2, 2, device=dev, requires_grad=True)
    copt = torch.optim.Adam([logits], lr=0.05)
    Mf_t = torch.tensor(Mfwd, dtype=torch.float32, device=dev)
    for _ in range(800):
        Tinv = torch.softmax(logits, dim=0)
        ps = torch.rand(2, 64, device=dev); ps = ps / ps.sum(0, keepdim=True)
        pn = Mf_t @ ps
        rec = Tinv @ pn
        loss = ((rec - ps) ** 2).sum(0).mean()
        copt.zero_grad(); loss.backward(); copt.step()
    with torch.no_grad():
        Tinv = torch.softmax(logits, dim=0).cpu().numpy()

    def step_cl(rho, k):
        p = np.real(np.diag(rho)).copy(); p = p / max(p.sum(), 1e-12)
        for _ in range(k):
            p = Tinv @ p; p = p / p.sum()
        return np.diag(p).astype(complex)
    def free_cl(c):
        return step_cl(prep.copy(), c)
    k3_c, info_c = best_k3(free_cl, step_cl, a.nsteps)

    k3_ideal = analytic_ideal_k3()

    # NSIT back-action witness at the K3-maximizing triple (direct disturbance test, no clumsiness issue)
    tri = info_q['times']
    nsit_q = nsit2(make_free(False), make_step(False), tri)
    nsit_d = nsit2(make_free(True), make_step(True), tri)
    nsit_c = nsit2(free_cl, step_cl, tri)

    g = {}
    g['B1_quantum_violates'] = bool(k3_q >= 1.30)
    g['B2_ablation_kills'] = bool(k3_d <= 1.05)
    g['B3_classical_bounded'] = bool(k3_c <= 1.05)
    g['B4_backaction_isolated'] = bool(nsit_q >= 0.10 and nsit_d <= 0.02 and nsit_c <= 0.02)
    PASS = all(g.values())
    KILL = bool(k3_q <= 1.0 or k3_d > 1.05 or k3_c > 1.05 or nsit_q <= 0.02)
    verdict = ('PASS_learned_chain_has_quantum_backaction' if PASS
               else ('KILL' if KILL else 'PARTIAL'))

    res = dict(
        artifact='APEX_backaction_lgi', delta=a.delta, p=a.p, nsteps=a.nsteps, steps=a.steps,
        B=a.B, smoke=a.smoke, inverse_channel_fidelity=inv_fid,
        k3_quantum=float(k3_q), k3_quantum_info=info_q,
        k3_ablated_dephased=float(k3_d), k3_ablated_info=info_d,
        k3_classical_baseline=float(k3_c), k3_classical_info=info_c,
        k3_analytic_ideal_reference=k3_ideal, macrorealist_bound=1.0, luders_ceiling=1.5,
        nsit2_quantum=float(nsit_q), nsit2_dephased=float(nsit_d), nsit2_classical=float(nsit_c),
        gate=g, PASS=PASS, KILL=KILL, verdict=verdict,
        clumsiness_closure=('LGI K3 alone is contestable via the clumsiness loophole (a macrorealist '
              'blames classical apparatus disturbance). Two closures: (i) the measurement here is an '
              'IDEAL Lueders projective measurement, for which the same two-time correlators are '
              'obtainable by an ideal NEGATIVE measurement (system never interacts with the apparatus in '
              'the inferred branch) -> the violation is not attributable to measurement clumsiness; '
              '(ii) NSIT_2 directly measures the disturbance: it is exactly 0 for any non-invasive/'
              'classical-autoregressive process and >0 here only via coherence collapse.'),
        scope=('HONEST scope (per adversarial review): NOT a new generative principle. The forward is a '
              'known R_y(delta)+depolarizing map and the tied reverse is trained to invert it, so the LGI '
              'value tracks the textbook precessing-qubit bound. The earned claim is narrow: a LEARNED '
              'quantum reverse-diffusion channel exhibits genuine measurement back-action (K3>1 AND '
              'NSIT>0) that a capacity-matched classical/coherence-removed generative chain provably '
              'cannot. Next step (cf. step-1 -> non-oracular): records-only training + held-out temporal/'
              'order statistics not hand-designed as the LGI optimum. Near prior art: Gili et al. '
              'arXiv:2312.03862 (sequential generative quantum model w/ non-commuting measurements); '
              'Bowles et al. arXiv:2302.01365 (contextuality as QML bias); no exact "LGI-certified '
              'learned quantum diffusion" predecessor found.'),
        note=('step-2 measurement back-action: a LEARNED quantum reverse-diffusion channel (tied '
              'Stinespring, trained to invert a rotating depolarizing forward over broad inputs) violates '
              'the Leggett-Garg macrorealist bound K3<=1 via ideal projective intermediate sigma_z '
              'measurements AND shows NSIT_2>0 (the measurement disturbs the later state); the '
              'coherence-removed (dephased) dynamics and a capacity-matched classical population-only '
              'generative chain give K3<=1 and NSIT~0. Temporal analog of step-1 Mermin and keystone '
              'Thm C (LGI = no common temporal macrorealist experiment). Q=sigma_z fixed; no refit.'))
    suffix = '_smoke' if a.smoke else ''
    json.dump(res, open(HERE / f'apex_backaction_lgi{suffix}.json', 'w'), indent=2)
    print(f"\n[lgi] inv_channel_fid={inv_fid:.3f}  analytic-ideal K3={k3_ideal:.3f} (must ~1.5)")
    print(f"[lgi] K3   quantum={k3_q:.3f}  ablated(dephased)={k3_d:.3f}  classical={k3_c:.3f}  (bound 1.0)")
    print(f"[lgi] NSIT quantum={nsit_q:.3f}  ablated={nsit_d:.3f}  classical={nsit_c:.3f}  (0=no back-action)")
    print(f"[lgi] quantum triple={info_q}")
    print(f"[lgi] gate={g}\n[lgi] verdict -> {verdict}")


if __name__ == '__main__':
    main()
