"""BACKBONE TASK DEMO — the integrated backbone actually PERFORMING a deployment task, scored on decision
cost (the repo's decision-benchmark lens: apex_decision_benchmark*.py), not on gate metrics about itself.

TASK ("law-claiming under a measurement budget"): a stream of unknown 3-node graph-Lindblad systems. For
each system a REQUEST arrives — either
  orient-request:  "deliver the correctly ORIENTED law tuple" — i.e., resolve the global conjugation
                   orientation s of the gauge block {c_ij, Im psi} (provably a coin flip under
                   population-only records: the exact twin, apex_e2c; jointly ~93% resolvable under +DFT).
                   Correct iff <mu_gauge, y_gauge> > 0 (the delivered tuple lies in the true orbit branch).
  pres-request:    "is the directed jump edge k->l present (r_kl > 0)?" (identifiable from populations;
                   the DFT intervention adds ~nothing for rates).
The agent starts with free population records and chooses per request:
  CLAIM (cost 20 if wrong, 0 if right) / NEXT_INTERVENTION (buy this system's DFT record set, cost 1,
  then re-decide) / ABSTAIN (cost 3 — the requester must run their own full characterization).
The decision is made by the REAL stack: the E2-C amortized law-generator's (mu_hat, sigma_hat) ->
selection score -> ClaimAudit -> **route_claim** (the IRIS 5-verdict router IS the policy, via the
apex_iris_backbone translation semantics). Everything the policy uses is learned or calibrated from data:
  - Resolvable judgment: coordinate/context counts as intervention-resolvable iff the DFT modality's mean
    sigma_hat is >= 1.3x smaller on a calibration slice (the certificate's own expected-information view);
  - claim admission: per-context (modality x request-type) SELECTIVE thresholds on the score, calibrated
    SGR-style on the slice to error <= MARGIN * alpha (residual-5 machinery: selective, not average,
    calibration);
  - intervention economics: buy only when the calibration slice says P(claimable after buy) = q > Q_MIN
    derived from the cost algebra (BudgetBlocked semantics, data-driven).

DIAGNOSTIC HISTORY (seed 1 — three iterations, each failure a design measurement, all preserved):
  diag-1: raw Gaussian confidence at 0.95 gave false-claim rate 0.236 — AVERAGE calibration (E2-C G2)
     does not control SELECTIVE risk; the claim tail is where the Gaussian approximation is optimistic.
  diag-2: conformal thresholds on Phi-confidence hit saturation ties at 1.000 (float ceiling), coverage
     collapsed to 0.20 and the transfer gap left false=0.098. Fix: score = |mu-z0|/sigma (saturation-free).
  diag-3: with per-COORDINATE sign requests and costs (wrong 5, abstain 2), the honest policy degenerated
     to near-total abstention (cover 0.01) and STILL nearly tied naive (1.98 vs 1.96) — two design truths:
     (a) at wrong=5, a 39%-wrong claimer costs the same as a perfect abstainer — the cost structure made
     dishonesty free, contradicting the scientific-deployment premise (false claims are catastrophic);
     (b) per-coordinate sign bits mismatch the physics — the gauge is GLOBAL (one orientation s), and
     per-coordinate shadows of it are weakly resolvable (q=0.15) even where the joint orientation is 93%
     resolvable. Costs re-specified to (20, 1, 3) and the gauge request re-specified to the JOINT
     orientation, matching what the E2-C flip statistic actually measures.

SEALED GATE (thresholds pinned from the seed-1 diagnostics, sealed run seed 2, one run, as-is):
  T1 (honest claims):      backbone wrong-claim rate <= 0.05 among its CLAIMs.
  T2 (decision advantage): backbone mean cost < NAIVE and < SPEND-ALL mean cost.
  T3 (targeted intervention): DFT purchase rate <= 0.20 on pres-requests and >= 0.50 on orient-requests.
  T4 (the hazard is real): NAIVE wrong-claim rate on orient-requests >= 0.30 (the coin flip ships).
  TASK_PASS = T1 & T2 & T3 & T4. Honest negative acceptable. GPU prodet.
Diagnostic mode: `--diag` (seed 1, prints, no receipt).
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
from apex_e2c_amortized_lawgen import GAUGE_IDX, N_TRAIN, make_dataset, train_hetero
from claim_router import ClaimAudit, ClaimVerdict, route_claim

COST_WRONG, COST_BUY, COST_ABSTAIN = 20.0, 1.0, 3.0
ALPHA_CLAIM = 0.05
MARGIN = 0.5                                # calibrate selective error to MARGIN * alpha
RESOLVE_RATIO = 1.3
Q_MIN = COST_BUY / (COST_ABSTAIN - MARGIN * ALPHA_CLAIM * COST_WRONG)     # buy iff q > this (= 0.4)
N_CALIB, N_EVAL = 1000, 1000
PRES_COORDS = (3, 4, 5, 6, 7, 8)
PRES_THRESH = 0.025
GATES = dict(t1_false=0.05, t3_pres_buy=0.20, t3_orient_buy=0.50, t4_naive_orient=0.30)
G = np.array(GAUGE_IDX)


def predict(net, X, dev):
    with torch.no_grad():
        mu, lv = net(torch.tensor(X, device=dev))
    return mu.cpu().numpy(), np.exp(0.5 * lv.cpu().numpy())


def orient_score_and_vec(mu_i, sig_i):
    """joint branch-resolution score sqrt(sum (mu/sigma)^2 over the gauge block) + the claimed vector."""
    z = mu_i[G] / np.maximum(sig_i[G], 1e-9)
    return float(np.sqrt((z ** 2).sum())), mu_i[G]


def orient_correct(vec, y_i):
    return bool(float(vec @ y_i[G]) > 0)


def pres_score_and_bit(mu_i, sig_i, j, z0):
    return float(abs(mu_i[j] - z0) / max(sig_i[j], 1e-9)), bool(mu_i[j] > z0)


def selective_threshold(scores, correct, alpha=ALPHA_CLAIM, margin=MARGIN):
    """SGR-style: threshold of the largest-coverage score-descending prefix with error <= margin*alpha."""
    scores, correct = np.asarray(scores), np.asarray(correct, dtype=bool)
    order = np.argsort(-scores)
    err_cum = np.cumsum(~correct[order]) / np.arange(1, len(scores) + 1)
    ok = np.where(err_cum <= margin * alpha)[0]
    return float(scores[order][ok.max()]) if len(ok) else None


def run(seed, diag, dev):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    Ytr, Ptr, Rtr = make_dataset(N_TRAIN, rng)
    Yca, Pca, Rca = make_dataset(N_CALIB, rng)
    Yev, Pev, Rev = make_dataset(N_EVAL, rng)
    mu_y, sd_y = Ytr.mean(0), Ytr.std(0) + 1e-9
    std = lambda Y: (Y - mu_y) / sd_y
    Yca_s, Yev_s = std(Yca), std(Yev)
    net_p = train_hetero(Ptr, std(Ytr), dev, seed=seed * 10 + 1)
    net_r = train_hetero(Rtr, std(Ytr), dev, seed=seed * 10 + 2)

    mu_pc, sig_pc = predict(net_p, Pca, dev)
    mu_rc, sig_rc = predict(net_r, Rca, dev)
    reduction = sig_pc.mean(0) / np.maximum(sig_rc.mean(0), 1e-9)
    resolvable = reduction >= RESOLVE_RATIO
    res_orient = bool(reduction[G].mean() >= RESOLVE_RATIO)

    # per-context selective thresholds + intervention economics, all from the calibration slice
    taus, q = {}, {}
    z0s = {j: float((PRES_THRESH - mu_y[j]) / sd_y[j]) for j in PRES_COORDS}
    cal = {}
    for mod, mu_c, sig_c in (('pop', mu_pc, sig_pc), ('rot', mu_rc, sig_rc)):
        sc_o = [orient_score_and_vec(mu_c[i], sig_c[i]) for i in range(N_CALIB)]
        cal[(mod, 'orient')] = ([s for s, _ in sc_o],
                                [orient_correct(v, Yca_s[i]) for i, (_, v) in enumerate(sc_o)])
        scs, cors = [], []
        for j in PRES_COORDS:
            for i in range(N_CALIB):
                s, b = pres_score_and_bit(mu_c[i], sig_c[i], j, z0s[j])
                scs.append(s); cors.append(b == bool(Yca_s[i, j] > z0s[j]))
        cal[(mod, 'pres')] = (scs, cors)
    for k in cal:
        taus[k] = selective_threshold(*cal[k])
    for rt in ('orient', 'pres'):
        tp, tr = taus[('pop', rt)], taus[('rot', rt)]
        sp, sr = np.asarray(cal[('pop', rt)][0]), np.asarray(cal[('rot', rt)][0])
        pool = np.ones(len(sp), bool) if tp is None else sp < tp
        q[rt] = 0.0 if tr is None else float((sr[pool] >= tr).mean()) if pool.any() else 0.0

    mu_pe, sig_pe = predict(net_p, Pev, dev)
    mu_re, sig_re = predict(net_r, Rev, dev)

    def backbone_decide(rt, get_pop, get_rot, resolvable_ctx):
        bought = False
        score, payload = get_pop()
        while True:
            tau = taus[('rot' if bought else 'pop', rt)]
            if tau is not None and score >= tau:
                audit = ClaimAudit(loss=0.0, fit_tol=1.0, dii_verdicts=("transportable",),
                                   competing_margin=1.0, complexity_cost=1.0)
            elif resolvable_ctx and not bought and q[rt] > Q_MIN:
                audit = ClaimAudit(loss=0.0, fit_tol=1.0, dii_verdicts=("nuisance_driven",),
                                   intervention_available=True)
            else:
                audit = ClaimAudit(loss=0.0, fit_tol=1.0, dii_verdicts=("ambiguous",))
            v = route_claim(audit)
            if v is ClaimVerdict.CLAIM:
                return payload, bought
            if v is ClaimVerdict.NEXT_INTERVENTION:
                bought = True
                score, payload = get_rot()
                continue
            return None, bought

    stats = {p: dict(cost=0.0, claims=0, wrong=0, abstains=0, buys_o=0, buys_p=0,
                     n_o=0, n_p=0, wrong_o=0, claims_o=0) for p in ('backbone', 'naive', 'spendall')}
    for i in range(N_EVAL):
        is_orient = rng.random() < 0.5
        j = int(rng.choice(PRES_COORDS)) if not is_orient else -1
        for p in stats:
            s = stats[p]
            s['n_o' if is_orient else 'n_p'] += 1
            if is_orient:
                get_pop = lambda: orient_score_and_vec(mu_pe[i], sig_pe[i])
                get_rot = lambda: orient_score_and_vec(mu_re[i], sig_re[i])
                is_right = lambda pl: orient_correct(pl, Yev_s[i])
                rctx = res_orient
            else:
                get_pop = lambda: pres_score_and_bit(mu_pe[i], sig_pe[i], j, z0s[j])
                get_rot = lambda: pres_score_and_bit(mu_re[i], sig_re[i], j, z0s[j])
                is_right = lambda pl: pl == bool(Yev_s[i, j] > z0s[j])
                rctx = bool(resolvable[j])
            if p == 'backbone':
                payload, bought = backbone_decide('orient' if is_orient else 'pres',
                                                  get_pop, get_rot, rctx)
            elif p == 'naive':
                payload, bought = get_pop()[1], False
            else:
                payload, bought = get_rot()[1], True
            if bought:
                s['cost'] += COST_BUY
                s['buys_o' if is_orient else 'buys_p'] += 1
            if payload is None:
                s['cost'] += COST_ABSTAIN; s['abstains'] += 1
            else:
                s['claims'] += 1
                if is_orient:
                    s['claims_o'] += 1
                if not is_right(payload):
                    s['cost'] += COST_WRONG; s['wrong'] += 1
                    if is_orient:
                        s['wrong_o'] += 1

    out_p = {}
    for p, s in stats.items():
        out_p[p] = dict(mean_cost=s['cost'] / N_EVAL, false_claim_rate=s['wrong'] / max(s['claims'], 1),
                        coverage=s['claims'] / N_EVAL, abstain_rate=s['abstains'] / N_EVAL,
                        buy_rate_orient=s['buys_o'] / max(s['n_o'], 1),
                        buy_rate_pres=s['buys_p'] / max(s['n_p'], 1),
                        false_claim_rate_orient=s['wrong_o'] / max(s['claims_o'], 1))
    bb, nv, sa = out_p['backbone'], out_p['naive'], out_p['spendall']
    T1 = bool(bb['false_claim_rate'] <= GATES['t1_false'])
    T2 = bool(bb['mean_cost'] < nv['mean_cost'] and bb['mean_cost'] < sa['mean_cost'])
    T3 = bool(bb['buy_rate_pres'] <= GATES['t3_pres_buy']
              and bb['buy_rate_orient'] >= GATES['t3_orient_buy'])
    T4 = bool(nv['false_claim_rate_orient'] >= GATES['t4_naive_orient'])
    PASS = bool(T1 and T2 and T3 and T4)

    print(f"[task] resolvable: orient(joint)={res_orient} (gauge-block mean reduction "
          f"{reduction[G].mean():.2f}); rates reductions={reduction[3:9].round(2).tolist()}")
    print(f"[task] thresholds: " + '  '.join(f"{k}={('%.2f' % v) if v is not None else 'NEVER'}"
                                             for k, v in taus.items())
          + f" | q={ {k: round(v, 2) for k, v in q.items()} } Q_MIN={Q_MIN:.2f}")
    for p in out_p:
        o = out_p[p]
        print(f"[task] {p:>9}: cost={o['mean_cost']:.2f}  false={o['false_claim_rate']:.3f} "
              f"(orient {o['false_claim_rate_orient']:.3f})  cover={o['coverage']:.2f} "
              f"abstain={o['abstain_rate']:.2f}  buy o/p={o['buy_rate_orient']:.2f}/{o['buy_rate_pres']:.2f}")
    print(f"[task] T1 false<={GATES['t1_false']} -> {T1}   T2 {bb['mean_cost']:.2f} < "
          f"({nv['mean_cost']:.2f}, {sa['mean_cost']:.2f}) -> {T2}   T3 targeted -> {T3}   "
          f"T4 naive orient-false>={GATES['t4_naive_orient']} -> {T4}")
    print(f"[task] TASK_PASS = {PASS}" + ("  [DIAGNOSTIC seed %d — no receipt]" % seed if diag else ""))

    if not diag:
        out = dict(artifact='APEX_backbone_task_demo', seed=seed, n_eval=N_EVAL,
                   costs=dict(wrong=COST_WRONG, buy=COST_BUY, abstain=COST_ABSTAIN),
                   alpha_claim=ALPHA_CLAIM, margin=MARGIN, q_min=Q_MIN, resolve_ratio=RESOLVE_RATIO,
                   thresholds={f'{m}/{r}': v for (m, r), v in taus.items()},
                   q_after_buy=q, reduction_ratios=[float(x) for x in reduction],
                   policies=out_p, gates=GATES,
                   gate=dict(T1_honest_claims=T1, T2_decision_advantage=T2,
                             T3_targeted_intervention=T3, T4_hazard_real=T4),
                   TASK_PASS=PASS,
                   note=('The integrated backbone performing a deployment task end-to-end: E2-C amortized '
                         'certificate -> selective thresholds calibrated on a slice (residual-5 machinery) '
                         '-> ClaimAudit -> the REAL IRIS route_claim as the policy, buying the DFT '
                         'intervention only where its own calibration says the purchase is expected-value '
                         'positive. Scored on decision cost vs naive fit-claiming and spend-all.'))
        json.dump(out, open(HERE / 'apex_backbone_task_demo.json', 'w'), indent=2)


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    diag = '--diag' in sys.argv
    run(seed=1 if diag else 2, diag=diag, dev=dev)


if __name__ == '__main__':
    main()
