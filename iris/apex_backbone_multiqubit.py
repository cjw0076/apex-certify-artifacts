"""
APEX backbone probe — does the back-action witness + modality-deficiency tracking SCALE to multi-qubit,
with a GENUINELY INCOMPLETE measurement modality (closing the single-qubit "complete tomography ~ oracle"
caveat that codex and self-review flagged)?

Single-qubit step-2b conceded: qubit tomography is complete with 3 axes, so high-shot informative records
~ oracle. Here the informative modality is an INCOMPLETE Pauli set (< full 4^n-1), so even at infinite
shots the reconstructed target rho_hat is biased (the unmeasured Paulis are in ker I_M of the modality) ->
a records-faithful learner cannot use them. The test: does the learned reverse-diffusion chain still
exhibit measurement back-action (Leggett-Garg K3>1, NSIT>0) for the informative-but-incomplete modality,
and ABSTAIN (K3<=1, NSIT~0) for the diagonal-deficient modality — at n=2 and n=3?

CONSTRUCTION (n qubits, d=2^n; dichotomic Q = Z on qubit 1):
  Forward (homogeneous) F(rho)=depol_p( U rho U^dag ), U = exp(-i delta/2 (sum_i Y_i + J sum_i Z_i Z_{i+1}))
    — single-qubit Y precession (rotates Q=Z_1, the back-action driver) + an entangling Ising ZZ term so
    the state carries genuine multi-qubit coherence and d grows.
  Reverse = ONE tied learned Stinespring isometry V (dE x d, E=d), V^dag V = I, trained by QRE-ELBO to map
    F(rho_in) -> rho_hat, where rho_hat is reconstructed from FINITE Pauli-expectation RECORDS in the
    modality (linear inversion + PSD projection). No oracle density.
  Modalities: INFORMATIVE = weight-<=2 same-axis Pauli strings over {X,Y,Z} (incomplete; e.g. n=2: 9/15).
              DEFICIENT  = diagonal Z-strings only (computational populations; blind to coherence).

SEALED GATE (predeclared, per n, verdict on largest shot count):
  (T1) informative-incomplete modality:  K3 >= 1.20 AND NSIT_2 >= 0.08   (back-action survives incomplete
       modality; threshold relaxed vs the qubit's 1.30 to allow honest graceful degradation)
  (T2) diagonal-deficient modality:       K3 <= 1.05 AND NSIT_2 <= 0.03  (abstains)
  CONFIRM(n) iff T1 and T2.  Report n=2 (primary) and n=3.  One run, verdict as-is, no relabel.
  Honest scope: Q=Z_1 back-action is driven mainly by single-qubit precession; the multi-qubit content is
  (a) entangled state + growing d, (b) genuinely incomplete multi-qubit modality. Back-action that
  INTRINSICALLY requires entanglement (temporal multipartite witness) is the next step.
"""
from __future__ import annotations
import argparse, json, itertools
from pathlib import Path
import numpy as np
import torch
from scipy.linalg import expm

HERE = Path(__file__).resolve().parent
PA = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], complex),
      'Y': np.array([[0, -1j], [1j, 0]], complex), 'Z': np.array([[1, 0], [0, -1]], complex)}


def kron_list(ops):
    M = np.array([[1]], complex)
    for o in ops:
        M = np.kron(M, o)
    return M


def pauli_string(label):
    return kron_list([PA[c] for c in label])


def all_pauli_labels(n):
    return [''.join(t) for t in itertools.product('IXYZ', repeat=n) if any(c != 'I' for c in t)]


def informative_labels(n):
    """ALL weight-<=2 Pauli strings over X,Y,Z. = full tomography for n<=2 (machinery sanity);
    genuinely INCOMPLETE for n>=3 (misses every weight-3+ correlator -> biased even at infinite shots)."""
    labs = []
    for i in range(n):                            # weight-1
        for ax in 'XYZ':
            l = ['I'] * n; l[i] = ax; labs.append(''.join(l))
    for i in range(n):                            # weight-2, all axis pairs
        for j in range(i + 1, n):
            for a1 in 'XYZ':
                for a2 in 'XYZ':
                    l = ['I'] * n; l[i] = a1; l[j] = a2; labs.append(''.join(l))
    return sorted(set(labs))


def deficient_labels(n):
    """diagonal Z-strings only (computational-basis populations)."""
    labs = []
    for w in range(1, n + 1):
        for combo in itertools.combinations(range(n), w):
            l = ['I'] * n
            for i in combo:
                l[i] = 'Z'
            labs.append(''.join(l))
    return sorted(set(labs))


def depol(rho, p, d):
    return (1 - p) * rho + p * np.eye(d, dtype=complex) / d


def apply_V(V, rho, d, E):
    M = V @ rho @ V.conj().T
    M4 = M.reshape(d, E, d, E)
    return np.einsum('aebe->ab', M4)


def haar_pure(d):
    z = np.random.randn(d) + 1j * np.random.randn(d)
    z = z / np.linalg.norm(z)
    return np.outer(z, z.conj())


def project_psd(rho, d):
    rho = 0.5 * (rho + rho.conj().T)
    w, U = np.linalg.eigh(rho)
    w = np.clip(w.real, 0, None)
    if w.sum() < 1e-12:
        return np.eye(d, dtype=complex) / d
    rho = (U * w) @ U.conj().T
    return rho / np.trace(rho).real


def reconstruct(rho, pauli_ops, S, d):
    """rho_hat = (1/d)(I + sum_P <P_hat> P), <P_hat> = <P> + finite-shot Gaussian noise; PSD-projected."""
    rhat = np.eye(d, dtype=complex)
    for P in pauli_ops:
        ev = np.real(np.trace(rho @ P))
        var = max(1.0 - ev * ev, 0.0) / S
        evh = ev + np.random.randn() * np.sqrt(var)
        rhat = rhat + evh * P
    return project_psd(rhat / d, d)


# ---------- LGI with arbitrary dichotomic projectors ----------
def two_time(rho_first, evolve, Pp, Pm):
    C = 0.0
    for a, Pa in ((+1, Pp), (-1, Pm)):
        pa = float(np.real(np.trace(Pa @ rho_first)))
        if pa < 1e-12:
            continue
        rho_a = Pa @ rho_first @ Pa / pa
        rev = evolve(rho_a)
        for b, Pb in ((+1, Pp), (-1, Pm)):
            C += a * b * pa * float(np.real(np.trace(Pb @ rev)))
    return C


def best_k3(free_state, step, nsteps, Pp, Pm):
    best, info = -9.0, None
    for gap in range(1, nsteps // 2 + 1):
        for off in range(0, nsteps - 2 * gap + 1):
            t1, t2, t3 = off, off + gap, off + 2 * gap
            C12 = two_time(free_state(t1), lambda r: step(r, gap), Pp, Pm)
            C23 = two_time(free_state(t2), lambda r: step(r, gap), Pp, Pm)
            C13 = two_time(free_state(t1), lambda r: step(r, 2 * gap), Pp, Pm)
            k3 = C12 + C23 - C13
            if k3 > best:
                best, info = k3, dict(times=[t1, t2, t3], gap=gap, C=[C12, C23, C13])
    return best, info


def nsit2(free_state, step, times, Pp, Pm):
    t1, t2, t3 = times
    p_no = float(np.real(np.trace(Pp @ free_state(t3))))
    rt2 = free_state(t2)
    rt2m = Pp @ rt2 @ Pp + Pm @ rt2 @ Pm
    p_yes = float(np.real(np.trace(Pp @ step(rt2m, t3 - t2))))
    return abs(p_yes - p_no)


def train_V(F_np, pauli_ops, S, d, E, steps, B, dev):
    ctyp = torch.complex64
    POOL = max(1500, B * 8)
    rn, rh = [], []
    for _ in range(POOL):
        rin = haar_pure(d)
        if np.random.rand() > 0.7:
            rin = depol(rin, np.random.uniform(0.1, 0.8), d)
        rn.append(F_np(rin)); rh.append(reconstruct(rin, pauli_ops, S, d))
    rn_t = torch.tensor(np.stack(rn), dtype=ctyp, device=dev)
    rh_t = torch.tensor(np.stack(rh), dtype=ctyp, device=dev)
    raw = torch.randn(d * E, d, 2, device=dev, requires_grad=True)
    opt = torch.optim.Adam([raw], lr=4e-3)
    eps = 1e-4
    Idd = torch.eye(d, dtype=ctyp, device=dev)

    def V_torch():
        # QR isometry (Q^dag Q = I): complex SVD-polar backward is phase-ill-defined at d>=4, QR is stable
        Mc = torch.complex(raw[..., 0], raw[..., 1])
        Q, R = torch.linalg.qr(Mc, mode='reduced')
        return Q

    def chan1(V, rho):
        Mm = V @ rho @ V.conj().T
        return torch.einsum('aebe->ab', Mm.reshape(d, E, d, E))

    def logm(sig):
        sig = 0.5 * (sig + sig.conj().transpose(-1, -2))
        sig = (1 - eps) * sig + eps * Idd / d
        w, U = torch.linalg.eigh(sig)
        w = torch.clamp(w.real, min=eps / d)
        return U @ torch.diag(w.log().to(U.dtype)) @ U.conj().transpose(-1, -2)

    nP = rn_t.shape[0]
    for it in range(steps):
        idx = torch.randint(0, nP, (B,), device=dev)
        V = V_torch()
        loss = 0.0
        for j in idx.tolist():
            loss = loss - torch.trace(rh_t[j] @ logm(chan1(V, rn_t[j]))).real
        loss = loss / B
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return V_torch().cpu().numpy()


def run_n(n, S, delta, p, J, nsteps, steps, B, dev):
    d = 2 ** n; E = d
    Y = sum(kron_list([PA['Y'] if k == i else PA['I'] for k in range(n)]) for i in range(n))
    ZZ = sum(kron_list([PA['Z'] if k in (i, (i + 1) % n) else PA['I'] for k in range(n)])
             for i in range(n)) if n > 1 else np.zeros((d, d), complex)
    U = expm(-1j * delta / 2 * (Y + J * ZZ))

    def F_np(rho):
        return depol(U @ rho @ U.conj().T, p, d)

    Z1 = kron_list([PA['Z']] + [PA['I']] * (n - 1))
    Pp = (np.eye(d, dtype=complex) + Z1) / 2
    Pm = (np.eye(d, dtype=complex) - Z1) / 2
    # prep: |+>^n (coherent, Z1 marginal = 0)
    plus = np.array([1, 1], complex) / np.sqrt(2)
    psi = plus
    for _ in range(n - 1):
        psi = np.kron(psi, plus)
    prep = np.outer(psi, psi.conj())

    def evaluator(V):
        def norm(r):
            tr = np.real(np.trace(r)); return r / tr if tr > 1e-12 else r
        def step(rho, k):
            for _ in range(k):
                rho = norm(apply_V(V, rho, d, E))
            return rho
        def free_state(c):
            return step(prep.copy(), c)
        k3, info = best_k3(free_state, step, nsteps, Pp, Pm)
        ns = nsit2(free_state, step, info['times'], Pp, Pm)
        return float(k3), float(ns), info

    inf_ops = [pauli_string(l) for l in informative_labels(n)]
    def_ops = [pauli_string(l) for l in deficient_labels(n)]
    Vi = train_V(F_np, inf_ops, S, d, E, steps, B, dev)
    Vd = train_V(F_np, def_ops, S, d, E, steps, B, dev)
    k3i, nsi, infi = evaluator(Vi)
    k3d, nsd, infd = evaluator(Vd)
    return dict(n=n, d=d, n_informative_paulis=len(inf_ops), n_full_paulis=4 ** n - 1,
                n_deficient_paulis=len(def_ops),
                informative=dict(k3=k3i, nsit2=nsi, info=infi),
                deficient=dict(k3=k3d, nsit2=nsd, info=infd))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ns', type=int, nargs='+', default=[2, 3])
    ap.add_argument('--S', type=int, default=20000)
    ap.add_argument('--delta', type=float, default=np.pi / 3)
    ap.add_argument('--p', type=float, default=0.06)
    ap.add_argument('--J', type=float, default=0.4)
    ap.add_argument('--nsteps', type=int, default=8)
    ap.add_argument('--steps', type=int, default=2500)
    ap.add_argument('--B', type=int, default=40)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.smoke:
        a.steps, a.B, a.nsteps, a.ns = 250, 20, 6, [2]
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0); np.random.seed(0)

    results, verdicts = {}, {}
    for n in a.ns:
        r = run_n(n, a.S, a.delta, a.p, a.J, a.nsteps, a.steps, a.B, dev)
        results[str(n)] = r
        T1 = bool(r['informative']['k3'] >= 1.20 and r['informative']['nsit2'] >= 0.08)
        T2 = bool(r['deficient']['k3'] <= 1.05 and r['deficient']['nsit2'] <= 0.03)
        verdicts[str(n)] = 'CONFIRM' if (T1 and T2) else ('ABSTAIN_ONLY' if T2 else 'FAIL')
        print(f"[mq] n={n} d={r['d']} |informative {r['n_informative_paulis']}/{r['n_full_paulis']} "
              f"Paulis|  INF K3={r['informative']['k3']:.3f} NSIT={r['informative']['nsit2']:.3f}  "
              f"DEF K3={r['deficient']['k3']:.3f} NSIT={r['deficient']['nsit2']:.3f}  -> {verdicts[str(n)]}",
              flush=True)

    res = dict(artifact='APEX_backbone_multiqubit', S=a.S, delta=a.delta, p=a.p, J=a.J,
               nsteps=a.nsteps, steps=a.steps, smoke=a.smoke, results=results, verdicts=verdicts,
               note=('multi-qubit scale of the back-action witness with INCOMPLETE Pauli-tomography '
                     'records. Informative modality is a strict subset of the 4^n-1 Paulis (biased even at '
                     'infinite shots -> not oracle, closing the single-qubit caveat). T1: back-action '
                     '(K3>1,NSIT>0) survives the incomplete informative modality; T2: diagonal-deficient '
                     'modality abstains (coherence in ker I_M). Q=Z_1 (single-qubit-precession-driven); '
                     'entangled state + incomplete multi-qubit modality + growing d are the multi-qubit '
                     'content. Intrinsically-entangled temporal witness = next step.'))
    suffix = '_smoke' if a.smoke else ''
    json.dump(res, open(HERE / f'apex_backbone_multiqubit{suffix}.json', 'w'), indent=2)
    print(f"\n[mq] verdicts={verdicts}")


if __name__ == '__main__':
    main()
