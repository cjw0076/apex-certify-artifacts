"""E2-B OOF debt closure — the two items apex_e2b_oof.json names as UNTESTED:
  (a) only ONE OOF size (N=4) was tested            -> here: N = 4, 5, 6 (train stays N=3);
  (b) identifiable-target calibration degrades badly OOF (sigma/err=0.24, overconfident) and
      "recalibration untested"                       -> here: per-size split-conformal recalibration from a
      SMALL labeled calibration slice (40 worlds), evaluated on a disjoint test slice (120 worlds).

Same substrate, encoder, and training recipe as apex_e2b_oof.py (size-invariant DeepSets, N=3, 700 worlds,
4000 steps, heteroscedastic NLL). Recalibration is the standard deployment move: a scalar multiplier per
target block, lambda_b = mean(err)/mean(sigma) on the calib slice (scale matching), plus a conformal q90
multiplier for coverage. The question is whether 40 labeled worlds at the NEW size repair the raw
miscalibration — i.e., is the OOF failure a fixable SCALE error or a structural one?

SEALED GATE (predeclared, one run, verdict as-is, no relabel):
  P1 (gauge transfer, raw):   raw gauge sigma/err in [0.5, 2.0] at ALL of N=4,5,6
  P2 (recalibration repairs): recalibrated identifiable sigma/err in [0.7, 1.4] at all sizes AND conformal
                              coverage@q90 in [0.85, 0.95] for BOTH blocks at all sizes
  OOF_MULTISIZE_PASS = P1 and P2. Honest negative acceptable (scope the contract, no-launder). CPU.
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
from apex_e2b_oof import DeepSetsHetero, make_set, TR

torch.set_num_threads(8)
OOF_SIZES = (4, 5, 6)
N_CALIB, N_TEST = 40, 120


def eval_raw(net, X, Yp, Yr):
    with torch.no_grad():
        mu, lv = net(X); sig = (0.5 * lv).exp()
    sp, sr = sig[..., 0], sig[..., 1]
    ep, er = (mu[..., 0] - Yp).abs(), (mu[..., 1] - Yr).abs()
    return (sp, ep), (sr, er)


def block_stats(sig, err, lam=1.0, q=None):
    d = dict(sigma=sig.mean().item(), err=err.mean().item(),
             calib=(sig.mean() / err.mean().clamp_min(1e-9)).item(),
             calib_recal=(lam * sig.mean() / err.mean().clamp_min(1e-9)).item())
    if q is not None:
        d['coverage_q90'] = (err <= q * sig).double().mean().item()
    return d


def main():
    rng = np.random.default_rng(3)                             # same stream as apex_e2b_oof.py
    t_early = TR.stop - TR.start
    Xtr, Yptr, Yrtr = make_set(rng, 3, 700)                    # train family: N=3 (identical recipe)
    Xin, Ypin, Yrin = make_set(rng, 3, 120)                    # in-family held-out: N=3
    per_size_sets = {}
    for n in OOF_SIZES:                                        # per size: calib slice THEN test slice
        per_size_sets[n] = (make_set(rng, n, N_CALIB), make_set(rng, n, N_TEST))

    net = DeepSetsHetero(t_early).double()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(4000):
        opt.zero_grad()
        mu, lv = net(Xtr)
        y = torch.stack([Yptr, Yrtr], -1)
        nll = 0.5 * (lv + (y - mu) ** 2 / lv.exp()).mean()
        nll.backward(); opt.step()

    (sp, ep), (sr, er) = eval_raw(net, Xin, Ypin, Yrin)
    in_family = dict(pop=block_stats(sp, ep), gauge=block_stats(sr, er))

    sizes_out, p1_flags, p2_flags = {}, [], []
    for n in OOF_SIZES:
        (Xc, Ypc, Yrc), (Xt, Ypt, Yrt) = per_size_sets[n]
        (spc, epc), (src, erc) = eval_raw(net, Xc, Ypc, Yrc)   # calib slice (labeled, small)
        (spt, ept), (srt, ert) = eval_raw(net, Xt, Ypt, Yrt)   # disjoint test slice
        lam_p = (epc.mean() / spc.mean().clamp_min(1e-9)).item()
        lam_r = (erc.mean() / src.mean().clamp_min(1e-9)).item()
        q_p = torch.quantile((epc / spc.clamp_min(1e-9)).reshape(-1), 0.9).item()
        q_r = torch.quantile((erc / src.clamp_min(1e-9)).reshape(-1), 0.9).item()
        pop = block_stats(spt, ept, lam=lam_p, q=q_p); pop['lambda'] = lam_p; pop['q90'] = q_p
        gau = block_stats(srt, ert, lam=lam_r, q=q_r); gau['lambda'] = lam_r; gau['q90'] = q_r
        sizes_out[n] = dict(pop=pop, gauge=gau)
        p1_flags.append(0.5 <= gau['calib'] <= 2.0)
        p2_flags.append(0.7 <= pop['calib_recal'] <= 1.4
                        and 0.85 <= pop['coverage_q90'] <= 0.95
                        and 0.85 <= gau['coverage_q90'] <= 0.95)

    P1, P2 = bool(all(p1_flags)), bool(all(p2_flags))
    PASS = bool(P1 and P2)
    raw_gauge = {n: sizes_out[n]['gauge']['calib'] for n in OOF_SIZES}
    raw_pop = {n: sizes_out[n]['pop']['calib'] for n in OOF_SIZES}
    rec_pop = {n: sizes_out[n]['pop']['calib_recal'] for n in OOF_SIZES}
    out = dict(
        artifact='APEX_e2b_oof_multisize', train_N=3, oof_sizes=list(OOF_SIZES),
        n_calib_per_size=N_CALIB, n_test_per_size=N_TEST, in_family_N3=in_family, per_size=sizes_out,
        P1_raw_gauge_transfer_all_sizes=P1, P2_recalibration_repairs=P2, OOF_MULTISIZE_PASS=PASS,
        verdict=(('MULTI-SIZE OOF DEBT CLOSED: the gauge-abstention signal transfers raw to N=4,5,6 '
                  '(sigma/err %s), and a 40-world calibration slice per size repairs the identifiable-target '
                  'overconfidence (raw %s -> recalibrated %s) with conformal coverage in-band. The contract '
                  'is size-general given a small deployment calibration set.' %
                  ({k: round(v, 2) for k, v in raw_gauge.items()},
                   {k: round(v, 2) for k, v in raw_pop.items()},
                   {k: round(v, 2) for k, v in rec_pop.items()})) if PASS else
                 ('OOF debt NOT fully closed (honest): P1(raw gauge in-band at all sizes)=%s '
                  '[gauge sigma/err %s], P2(recalibration repairs identifiable + coverage in-band)=%s '
                  '[identifiable raw %s -> recal %s]. Scope the contract accordingly; no relabel.' %
                  (P1, {k: round(v, 2) for k, v in raw_gauge.items()}, P2,
                   {k: round(v, 2) for k, v in raw_pop.items()},
                   {k: round(v, 2) for k, v in rec_pop.items()}))))
    json.dump(out, open(HERE / 'apex_e2b_oof_multisize.json', 'w'), indent=2)
    print(f"[oof-ms] train N=3; OOF sizes {OOF_SIZES}; calib {N_CALIB} / test {N_TEST} worlds per size")
    print(f"[oof-ms] in-family N=3: gauge sigma/err={in_family['gauge']['calib']:.2f} "
          f"identifiable={in_family['pop']['calib']:.2f}")
    for n in OOF_SIZES:
        p, g = sizes_out[n]['pop'], sizes_out[n]['gauge']
        print(f"[oof-ms] N={n}: gauge raw={g['calib']:.2f} recal={g['calib_recal']:.2f} cov90={g['coverage_q90']:.2f} | "
              f"identifiable raw={p['calib']:.2f} recal={p['calib_recal']:.2f} cov90={p['coverage_q90']:.2f}")
    print(f"[oof-ms] P1(raw gauge transfer)={P1}  P2(recalibration repairs)={P2}  PASS={PASS}")
    print(f"[oof-ms] {out['verdict']}")


if __name__ == '__main__':
    main()
