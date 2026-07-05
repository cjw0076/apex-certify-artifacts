"""E2-C — the amortized FULL-TUPLE law-generator (residual 3 of the 2026-07 prior-art grounding: the
"closing window"). One heteroscedastic net, trained across MANY random graph-Lindblad worlds, emits the
complete inverse tuple (H couplings, jump rates, rho0 amplitudes) for HELD-OUT systems in-context — no
per-system optimization — with a per-parameter calibrated-uncertainty certificate attached. The 2025-26
foundation-model wave is forward-directed (states/dynamics/properties); the nearest inverse work recovers
rates only (Chen & Kuo 2505.06928). This is the full-tuple inverse, WITH the identifiability contract.

Substrate: N=3 open quantum walks. H = complete graph, couplings c_ij = sign * U(0.2,1.0) with RANDOM SIGN
(this is load-bearing: it puts the conjugation twin inside the prior). Jumps L_ij = sqrt(r_ij)|j><i| with
r_ij ~ U(0.05,0.5) present w.p. 0.5 (absent = rate 0). rho0 = |psi><psi| random pure, gauge-fixed
(psi_0 real >= 0). Records: population trajectories at 8 times (obs noise sigma=0.01); the ROTATED modality
appends DFT-basis populations. Targets (13): [c_01,c_02,c_12, r(6 directed pairs), Re psi_1, Im psi_1,
Re psi_2, Im psi_2], standardized per-coordinate.

EXACT DISCRETE GAUGE (provable, verified numerically here): complex conjugation maps the Lindblad flow with
real jump ops to the flow with H -> -H; populations are conjugation-invariant. Hence
(H, r, psi) and (-H, r, psi*) — i.e., the JOINT flip s(H, Im psi) = (-H, -Im psi) — produce IDENTICAL
population records for all t: the {c, Im psi} block is gauge under the population-only modality (each
coordinate marginally bimodal +-), while rates and Re psi are identifiable. The DFT-basis populations break
the twin (diag(U rho* U+) = original's populations in the CONJUGATE basis, a different observable). So the
per-parameter sigma_hat certificate must inflate on {c, Im psi} under population-only and deflate under
+rotated — modality-gated abstention on a full law tuple.

Metrics: raw error (against the sampled target) and ORBIT error (min over the joint flip s in {+1,-1},
chosen per world on the {c, Im psi} block) — the orbit is the identifiable content under population-only.

DIAGNOSTIC HISTORY (seed 1, two configurations — this is why the gates below look the way they do):
  diag-1 (8 times [0.3,4.5], gamma_deph=3) and diag-2 (16 times [0.05,6.0], gamma_deph=10) AGREE:
  (i) recovery is INFORMATION-LIMITED at this record budget — rot orbit-nRMSE H~0.73, rates~0.84,
  psi~0.67, and the equal-information point-MLP lands at the same numbers (0.69/0.84/0.68), so no
  capacity/objective gap: the record budget, not the model, is the binding constraint (consistent with the
  E2-B equal-info falsifier: accuracy is not the edge; the certificate is). My initial G1 guesses
  (0.45/0.60/0.55) were unattainable at this budget — re-specified to "informative on every block AND at
  the information limit". (ii) The flip statistic is the sharpest certificate signature: flip=0.49 (exact
  chance) under population-only vs 0.08-0.09 under +rotated, stable across configs. (iii) TWO ablation designs
  failed before the correct one — each failure a mechanism measurement: (iii-a) evolution dephasing
  gamma=3..10 with full records leaves flip at 0.06-0.07, because the EARLY rotated snapshots observe
  rho0's coherences directly (e^{-gamma t} -> 1 as t -> 0); (iii-b) gamma=10 with rotated records
  restricted to t >= 1.0 STILL leaves flip=0.23 (diag-3), because H continuously REGENERATES coherence
  from population gradients — quasi-steady off-diagonals ~ c*dp/gamma ~ 0.03 sit above the 0.01 obs noise
  and carry the sign of c at ALL times. The correct kill is the ZENO regime gamma_deph=100 with full
  records: the initial-snapshot residue (e^{-100*0.05}=0.007) and the regenerated coherence (~0.003) both
  fall below obs noise, so NO modality can observe the gauge sign and the certificate must honestly
  report blindness in BOTH — flip returns to chance and the sigma ratio collapses.

SEALED GATE (thresholds pinned from the seed-1 diagnostics above, sealed run = seed 2, one run, as-is):
  G0 (twin exactness, analytic leg): max |pop(w) - pop(twin(w))| <= 1e-8 while rotated trajectories differ
      by > 1e-3 (the gauge is real and the rotated modality really breaks it).
  G1 (recovery informative AND at the information limit, held-out, +rotated): per-block orbit-nRMSE
      <= 0.90 (every block strictly informative vs prior = 1.0) AND hetero orbit-nRMSE <= 1.10 x the
      equal-information MLP per block (no capacity gap — the limit is the records').
  G2 (calibration of the certificate, held-out): per-block mean sigma_hat / mean |raw err| in [0.5, 2.0]
      for BOTH modalities and BOTH world sets (gauge blocks calibrated against their bimodal raw error).
  G3 (modality-gated gauge handling, flip statistic + sigma localization): flip fraction in [0.40, 0.60]
      under population-only (honest chance — the net cannot know the sign) and <= 0.15 under +rotated
      (resolved); gauge-block sigma ratio pop/rot >= 1.4 while rates-block ratio <= 1.1 (localized).
  G4 (causal coherence-kill, Zeno regime): on gamma_deph=100 worlds with FULL records, the rotated
      modality's flip fraction returns to chance [0.40, 0.60] and the gauge-block sigma ratio collapses
      to <= 1.15 — gauge resolution is causally the OBSERVABILITY of coherence, and when dephasing
      suppresses it below the noise floor the certificate honestly reports blindness in both modalities.
  E2C_PASS = G0 & G1 & G2 & G3 & G4. Honest negative acceptable (scope: this record budget / N=3).
GPU prodet. Diagnostic mode: `python apex_e2c_amortized_lawgen.py --diag` (seed 1, prints, no receipt).
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from apex_e2b_oof import dft, evolve, lind, pops, pops_rot  # noqa: F401  (lind used via evolve)

torch.set_num_threads(8)
cf = torch.complex128
N = 3
TIMES_E2C = torch.linspace(0.05, 6.0, 16, dtype=torch.float64)   # dense grid: early coherent transients
                                                                  # carry (H, psi), late decay carries rates
OBS_NOISE = 0.01
GAMMA_DEPH = 100.0                                                # ZENO-regime kill (see diagnostic history):
                                                                  # initial coherences e^{-100*0.05}=0.007 AND
                                                                  # H-regenerated quasi-steady coherences
                                                                  # ~ c*dp/gamma ~ 0.003 both < obs noise 0.01
                                                                  # -> NO modality can observe the gauge sign
N_TRAIN, N_TEST = 6000, 1200
STEPS = 6000
IDX_H = slice(0, 3); IDX_R = slice(3, 9); IDX_RE = (9, 11); IDX_IM = (10, 12)
GAUGE_IDX = [0, 1, 2, 10, 12]                      # {c_ij} + {Im psi} — the joint-flip orbit block
GATES = dict(g0_pop=1e-8, g0_rot=1e-3, g1_nrmse=0.90, g1_mlp_gap=1.10,
             g2_lo=0.5, g2_hi=2.0, g3_flip_pop=(0.40, 0.60), g3_flip_rot=0.15,
             g3_gauge=1.4, g3_rates=1.1, g4_flip=(0.40, 0.60), g4_ratio=1.15)


def rand_world_full(rng, dephase=0.0):
    H = torch.zeros(N, N, dtype=cf)
    cvals = []
    for i in range(N):
        for j in range(i + 1, N):
            c = float(rng.uniform(0.2, 1.0)) * (1.0 if rng.random() < 0.5 else -1.0)
            H[i, j] = c; H[j, i] = c; cvals.append(c)
    rates, jumps = [], []
    for i in range(N):
        for j in range(N):
            if i != j:
                r = float(rng.uniform(0.05, 0.5)) if rng.random() < 0.5 else 0.0
                rates.append(r)
                if r > 0:
                    op = torch.zeros(N, N, dtype=cf); op[j, i] = r ** 0.5; jumps.append(op)
    if dephase > 0:
        for k in range(N):
            op = torch.zeros(N, N, dtype=cf); op[k, k] = dephase ** 0.5; jumps.append(op)
    psi = rng.normal(size=N) + 1j * rng.normal(size=N)
    psi = psi / np.linalg.norm(psi)
    ph = psi[0] / abs(psi[0]) if abs(psi[0]) > 1e-9 else 1.0
    psi = psi / ph                                                    # gauge: psi_0 real >= 0
    rho0 = torch.tensor(np.outer(psi, psi.conj()), dtype=cf)
    rhos = evolve(rho0, H, jumps, TIMES_E2C, N)
    y = np.array(cvals + rates + [psi[1].real, psi[1].imag, psi[2].real, psi[2].imag])
    return y, pops(rhos).numpy(), pops_rot(rhos, dft(N)).numpy(), (H, jumps, psi)


def twin_check(rng):
    """G0: build a world and its conjugation twin (H -> -H, Im psi -> -Im psi); populations must match
    exactly, rotated-basis populations must differ."""
    y, pop, rot, (H, jumps, psi) = rand_world_full(rng)
    psi_t = psi.conj()
    rho0 = torch.tensor(np.outer(psi_t, psi_t.conj()), dtype=cf)
    rhos_t = evolve(rho0, -H, jumps, TIMES_E2C, N)
    pop_t, rot_t = pops(rhos_t).numpy(), pops_rot(rhos_t, dft(N)).numpy()
    return float(np.abs(pop - pop_t).max()), float(np.abs(rot - rot_t).max())


def make_dataset(n, rng, dephase=0.0):
    Y, P, R = [], [], []
    for _ in range(n):
        y, pop, rot, _ = rand_world_full(rng, dephase)
        Y.append(y); P.append(pop.reshape(-1)); R.append(rot.reshape(-1))
    Y, P, R = map(np.stack, (Y, P, R))
    P = P + rng.normal(0, OBS_NOISE, P.shape)
    R = R + rng.normal(0, OBS_NOISE, R.shape)
    return Y, P, np.concatenate([P, R], 1)                            # targets, pop-input, pop+rot-input


class HeteroDiag(torch.nn.Module):
    def __init__(s, nin, nout, h=256):
        super().__init__()
        s.body = torch.nn.Sequential(torch.nn.Linear(nin, h), torch.nn.SiLU(),
                                     torch.nn.Linear(h, h), torch.nn.SiLU(),
                                     torch.nn.Linear(h, h), torch.nn.SiLU())
        s.mu = torch.nn.Linear(h, nout); s.lv = torch.nn.Linear(h, nout)
    def forward(s, x):
        z = s.body(x); return s.mu(z), s.lv(z).clamp(-12, 6)


def train_hetero(X, Y, dev, seed):
    torch.manual_seed(seed)
    net = HeteroDiag(X.shape[1], Y.shape[1]).double().to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    Xt = torch.tensor(X, device=dev); Yt = torch.tensor(Y, device=dev)
    for _ in range(STEPS):
        opt.zero_grad()
        mu, lv = net(Xt)
        nll = 0.5 * (lv + (Yt - mu) ** 2 / lv.exp()).mean()
        nll.backward(); opt.step()
    net.eval()
    return net


def orbit_align(mu, y):
    """per-world joint flip s* on the gauge block minimizing squared error; returns aligned targets."""
    ya = y.copy()
    g = np.array(GAUGE_IDX)
    d_plus = ((mu[:, g] - y[:, g]) ** 2).sum(1)
    d_minus = ((mu[:, g] + y[:, g]) ** 2).sum(1)
    flip = d_minus < d_plus
    ya[np.ix_(flip, g)] = -ya[np.ix_(flip, g)]
    return ya, flip


def block_metrics(mu, sig, y_raw, y_orbit):
    out = {}
    for name, idx in (('H', list(range(3))), ('rates', list(range(3, 9))),
                      ('psi', [9, 10, 11, 12]), ('gauge', GAUGE_IDX)):
        m, s = mu[:, idx], sig[:, idx]
        err_raw = np.abs(m - y_raw[:, idx])
        err_orb = np.abs(m - y_orbit[:, idx])
        out[name] = dict(nrmse_raw=float(np.sqrt((err_raw ** 2).mean())),
                         nrmse_orbit=float(np.sqrt((err_orb ** 2).mean())),
                         sigma=float(s.mean()), err_raw=float(err_raw.mean()),
                         calib=float(s.mean() / max(err_raw.mean(), 1e-12)))
    return out


def eval_net(net, X, Ystd, dev):
    with torch.no_grad():
        mu, lv = net(torch.tensor(X, device=dev))
    mu = mu.cpu().numpy(); sig = np.exp(0.5 * lv.cpu().numpy())
    y_orbit, flip = orbit_align(mu, Ystd)
    return block_metrics(mu, sig, Ystd, y_orbit), float(flip.mean())


def run(seed, diag, dev):
    rng = np.random.default_rng(seed)
    pop_gap, rot_gap = twin_check(rng)

    res = {}
    mstats = None
    for tag, deph in (('normal', 0.0), ('ablated', GAMMA_DEPH)):
        Ytr, Ptr, Rtr = make_dataset(N_TRAIN, rng, deph)
        Yte, Pte, Rte = make_dataset(N_TEST, rng, deph)
        mu_y, sd_y = Ytr.mean(0), Ytr.std(0) + 1e-9
        Ytr_s, Yte_s = (Ytr - mu_y) / sd_y, (Yte - mu_y) / sd_y
        res[tag] = {}
        for mod, Xtr, Xte in (('pop', Ptr, Pte), ('rot', Rtr, Rte)):
            net = train_hetero(Xtr, Ytr_s, dev, seed=seed * 10 + (1 if mod == 'pop' else 2)
                                                    + (100 if tag == 'ablated' else 0))
            res[tag][mod], flip_frac = eval_net(net, Xte, Yte_s, dev)
            res[tag][mod]['flip_fraction'] = flip_frac
        if tag == 'normal':                                           # equal-info point MLP (G1 limit ref)
            torch.manual_seed(seed * 10 + 7)
            mlp = torch.nn.Sequential(torch.nn.Linear(Rtr.shape[1], 256), torch.nn.SiLU(),
                                      torch.nn.Linear(256, 256), torch.nn.SiLU(),
                                      torch.nn.Linear(256, 13)).double().to(dev)
            o = torch.optim.Adam(mlp.parameters(), 1e-3)
            Xt = torch.tensor(Rtr, device=dev); Yt = torch.tensor(Ytr_s, device=dev)
            for _ in range(STEPS):
                o.zero_grad(); ((mlp(Xt) - Yt) ** 2).mean().backward(); o.step()
            with torch.no_grad():
                mu_m = mlp(torch.tensor(Rte, device=dev)).cpu().numpy()
            yo, _ = orbit_align(mu_m, Yte_s)
            mstats = {b: float(np.sqrt(((mu_m[:, i] - yo[:, i]) ** 2).mean()))
                      for b, i in (('H', list(range(3))), ('rates', list(range(3, 9))),
                                   ('psi', [9, 10, 11, 12]))}

    nrm, abl = res['normal'], res['ablated']
    gauge_ratio = nrm['pop']['gauge']['sigma'] / max(nrm['rot']['gauge']['sigma'], 1e-12)
    rate_ratio = nrm['pop']['rates']['sigma'] / max(nrm['rot']['rates']['sigma'], 1e-12)
    abl_ratio = abl['pop']['gauge']['sigma'] / max(abl['rot']['gauge']['sigma'], 1e-12)
    G0 = bool(pop_gap <= GATES['g0_pop'] and rot_gap >= GATES['g0_rot'])
    G1 = bool(all(nrm['rot'][b]['nrmse_orbit'] <= GATES['g1_nrmse'] for b in ('H', 'rates', 'psi'))
              and all(nrm['rot'][b]['nrmse_orbit'] <= GATES['g1_mlp_gap'] * mstats[b]
                      for b in ('H', 'rates', 'psi')))
    G2 = bool(all(GATES['g2_lo'] <= res[tag][mod][b]['calib'] <= GATES['g2_hi']
                  for tag in res for mod in res[tag] for b in ('H', 'rates', 'psi')))
    f_pop, f_rot, f_abl = (nrm['pop']['flip_fraction'], nrm['rot']['flip_fraction'],
                           abl['rot']['flip_fraction'])
    G3 = bool(GATES['g3_flip_pop'][0] <= f_pop <= GATES['g3_flip_pop'][1]
              and f_rot <= GATES['g3_flip_rot']
              and gauge_ratio >= GATES['g3_gauge'] and rate_ratio <= GATES['g3_rates'])
    G4 = bool(GATES['g4_flip'][0] <= f_abl <= GATES['g4_flip'][1] and abl_ratio <= GATES['g4_ratio'])
    PASS = bool(G0 and G1 and G2 and G3 and G4)

    print(f"[e2c] G0 twin: pop gap={pop_gap:.2e} (<= {GATES['g0_pop']:.0e})  "
          f"rot gap={rot_gap:.3f} (>= {GATES['g0_rot']}) -> {G0}")
    for tag in res:
        for mod in res[tag]:
            r = res[tag][mod]
            print(f"[e2c] {tag}/{mod}: " + '  '.join(
                f"{b}: orbit={r[b]['nrmse_orbit']:.3f} raw={r[b]['nrmse_raw']:.3f} "
                f"sig={r[b]['sigma']:.3f} calib={r[b]['calib']:.2f}" for b in ('H', 'rates', 'psi'))
                + f"  | gauge sig={r['gauge']['sigma']:.3f} flip={r['flip_fraction']:.2f}")
    print(f"[e2c] equal-info MLP (rot, orbit-nRMSE): {mstats}")
    print(f"[e2c] G1 recovery informative (<= {GATES['g1_nrmse']}) AND at info limit "
          f"(<= {GATES['g1_mlp_gap']}x MLP) -> {G1}")
    print(f"[e2c] G2 calibration all blocks x modalities x world-sets -> {G2}")
    print(f"[e2c] G3 flips: pop={f_pop:.2f} (chance band {GATES['g3_flip_pop']}), rot={f_rot:.2f} "
          f"(<= {GATES['g3_flip_rot']}); gauge ratio={gauge_ratio:.2f} (>= {GATES['g3_gauge']}), "
          f"rates ratio={rate_ratio:.2f} (<= {GATES['g3_rates']}) -> {G3}")
    print(f"[e2c] G4 causal kill (Zeno gamma={GAMMA_DEPH:.0f}): flip={f_abl:.2f} (chance band "
          f"{GATES['g4_flip']}), gauge ratio={abl_ratio:.2f} (<= {GATES['g4_ratio']}) -> {G4}")
    print(f"[e2c] E2C_PASS = {PASS}" + ("  [DIAGNOSTIC seed %d — no receipt]" % seed if diag else ""))

    if not diag:
        out = dict(artifact='APEX_E2C_amortized_lawgen', seed=seed, n_train=N_TRAIN, n_test=N_TEST,
                   obs_noise=OBS_NOISE, gamma_dephase_ablation=GAMMA_DEPH, gates=GATES,
                   twin=dict(pop_gap=pop_gap, rot_gap=rot_gap),
                   results=res, equal_info_mlp_orbit_nrmse=mstats,
                   ratios=dict(gauge_pop_over_rot=gauge_ratio, rates_pop_over_rot=rate_ratio,
                               ablated_gauge_ratio=abl_ratio),
                   gate=dict(G0_twin=G0, G1_recovery=G1, G2_calibration=G2,
                             G3_modality_gated_abstention=G3, G4_coherence_kill=G4),
                   E2C_PASS=PASS,
                   note=('Amortized FULL-TUPLE law-generator: one net emits (H couplings, jump rates, '
                         'rho0 amplitudes) for held-out graph-Lindblad systems in-context, with a '
                         'per-parameter calibrated certificate that inflates exactly on the provable '
                         'conjugation-gauge block {c, Im psi} under population-only records, deflates '
                         'when the DFT modality breaks the twin, and collapses back under the '
                         'coherence-kill ablation. Thresholds pinned from a seed-1 diagnostic; sealed '
                         'run seed 2; verdict as-is.'))
        json.dump(out, open(HERE / 'apex_e2c_amortized_lawgen.json', 'w'), indent=2)


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    diag = '--diag' in sys.argv
    run(seed=1 if diag else 2, diag=diag, dev=dev)


if __name__ == '__main__':
    main()
