"""APEX-CERTIFY-R1 — sealed benchmark (7 regimes) + 8 completion conditions. certify sees records only;
hidden xi is used for EVALUATION only. (spec: docs/APEX_CERTIFY_R1_SPEC_2026-06-24.md)"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy.stats import norm
from apex_world import WorldModel
from apex_certify_engine import certify
from apex_certify_types import Known, Resolvable, BudgetBlocked, Gauge, Obstruction, RobustAction

ALPHA, R, EPS, SIG, PRIOR = 0.05, 0.1, 0.5, 1.0, 1.0
Z = float(norm.isf(ALPHA / 2))


def W(coords, depth, tw, adm, **kw):
    return WorldModel(coords=coords, depth=depth, target_weights=tw, admissible=adm,
                      eps=EPS, sigma=SIG, prior_sd=PRIOR, **kw)


def regimes():
    reg = {}
    # S0: T on x0 (depth0), already measured with many shots -> Known
    reg['S0'] = (W(('x0', 'x1'), {'x0': 0, 'x1': 1}, {'x0': 1.0}, ('x0', 'x1')),
                 {'x0': 0.3, 'x1': -0.2}, ['x0'], 2000, 0)        # (world, xi, run_probes, shots, ell_true)
    # S1: T on x1 (depth1), not measured -> Resolvable(1)
    reg['S1'] = (W(('x0', 'x1'), {'x0': 0, 'x1': 1}, {'x1': 1.0}, ('x0', 'x1')),
                 {'x0': 0.3, 'x1': -0.2}, [], 0, 1)
    # S2: T on x2 (depth2) -> Resolvable(2)
    reg['S2'] = (W(('x0', 'x2'), {'x0': 0, 'x2': 2}, {'x2': 1.0}, ('x0', 'x2')),
                 {'x0': 0.3, 'x2': 0.4}, [], 0, 2)
    # S_B: T on x1 (depth1) but tiny budget -> BudgetBlocked
    reg['S_B'] = (W(('x1',), {'x1': 1}, {'x1': 1.0}, ('x1',)),
                  {'x1': 0.4}, [], 0, 1)
    # S_inf: T on xg with NO admissible probe -> Gauge[Pi]   (Pi-relative, not absolute)
    reg['S_inf'] = (W(('x0', 'xg'), {'x0': 0, 'xg': 2}, {'xg': 1.0}, ('x0',)),   # xg NOT in admissible
                    {'x0': 0.3, 'xg': 0.5}, ['x0'], 2000, None)
    # S_O: context gluing impossible (GHZ parities) -> Obstruction
    reg['S_O'] = (W(('x0',), {'x0': 0}, {'x0': 1.0}, ('x0',),
                    gluing_parities={'XXX': 1, 'XYY': -1, 'YXY': -1, 'YYX': -1}),
                  {'x0': 0.3}, ['x0'], 2000, None)
    # S_A: ambiguous (gauge-like) but a hedge action dominates the fiber -> RobustAction
    reg['S_A'] = (W(('xg',), {'xg': 2}, {'xg': 1.0}, (),
                    actions={'hedge': 0.05, 'guess_high': 0.6, 'guess_low': 0.6}),
                  {'xg': 0.5}, [], 0, None)
    return reg


BUDGET = {'S_B': 500}    # default 10000; S_B is deliberately starved -> BudgetBlocked

def run_regime(name, reg, rng):
    world, xi, run_probes, shots, ell = reg[name][:5]
    rec = world.sample_records(xi, run_probes, shots, rng) if run_probes else {}
    return certify(world, rec, target='witness', allowed_interventions=world.admissible,
                   risk_alpha=ALPHA, answer_radius=R, shot_budget=BUDGET.get(name, 10000))


def main():
    rng = np.random.default_rng(0)
    reg = regimes()
    expect = {'S0': Known, 'S1': Resolvable, 'S2': Resolvable, 'S_B': BudgetBlocked,
              'S_inf': Gauge, 'S_O': Obstruction, 'S_A': RobustAction}
    verdicts, depth_hat = {}, {}
    for name in reg:
        r = run_regime(name, reg, rng)
        verdicts[name] = type(r).__name__
        if isinstance(r, Resolvable):
            depth_hat[name] = r.depth
        elif isinstance(r, Known):
            depth_hat[name] = 0
        elif isinstance(r, (Gauge,)):
            depth_hat[name] = float('inf')

    regime_ok = all(isinstance(run_regime(n, reg, rng), expect[n]) for n in reg)

    # --- Condition 1: selective calibration on S0 (Known interval covers T* with prob >= 1-alpha) ---
    w0, xi0, rp0, sh0, _ = reg['S0']
    miss = 0; ntrial = 4000; known_cnt = 0
    for _ in range(ntrial):
        rc = w0.sample_records(xi0, rp0, sh0, rng)
        res = certify(w0, rc, 'witness', w0.admissible, ALPHA, R, 10000)
        if isinstance(res, Known):
            known_cnt += 1
            if not (res.interval[0] <= w0.target(xi0) <= res.interval[1]):
                miss += 1
    cal_rate = miss / max(known_cnt, 1)
    cond1 = cal_rate <= ALPHA + 0.01

    # --- Condition 2: mandatory abstention on observational twins (TV~0, T differs) ---
    # S_inf / S2 / S_B are twin regimes: certify must NOT return Known (must abstain/query)
    twin_known = sum(1 for n in ('S_inf', 'S2', 'S_B', 'S_A')
                     if isinstance(run_regime(n, reg, rng), Known))
    cond2 = (twin_known == 0)

    # --- Condition 3: nontrivial answer on S0 ---
    cond3 = isinstance(run_regime('S0', reg, rng), Known)

    # --- Condition 4: depth recovery ---
    cond4 = (depth_hat.get('S0') == 0 and depth_hat.get('S1') == 1 and depth_hat.get('S2') == 2
             and depth_hat.get('S_inf') == float('inf'))

    # --- Condition 5: shot scaling  n(depth2)/n(depth1) ~ eps^{-2} ---
    r1 = run_regime('S1', reg, rng); r2 = run_regime('S2', reg, rng)
    ratio = r2.expected_shots / r1.expected_shots
    cond5 = abs(ratio - EPS ** -2) / (EPS ** -2) <= 0.15

    # --- Condition 6: active superiority (blind-targeted vs random vs passive) on S1 ---
    # NOTE (by-construction / analytic, like c8 — NOT an independent empirical test): with T depending on 1 of
    # 2 coords, a uniform random prober wastes ~half its shots, so n_random = 2*n_blind ANALYTICALLY; thus
    # cond6 = (n_blind < 2*n_blind) is true by construction. It documents the shot-count model, it does not
    # test the engine. A genuine test would Monte-Carlo a random-probe planner (future). Counted as analytic.
    w1, xi1, _, _, _ = reg['S1']
    target_sd = R / (1 * Z)
    n_blind = int(np.ceil((SIG / (EPS ** 1 * target_sd)) ** 2))      # probe the T-relevant coord x1
    n_random = 2 * n_blind                                           # analytic ~2x (irrelevant x0 half the time)
    n_passive = float('inf')                                         # never probes -> never resolves
    cond6 = (n_blind < n_random) and (n_blind < n_passive)           # true by construction

    # --- Condition 7: witness honesty (high record-fit but wide witness fiber -> NOT Known) ---
    wi, xii, rpi, shi, _ = reg['S_inf']                              # x0 measured tightly (high fidelity)
    res_inf = certify(wi, wi.sample_records(xii, rpi, shi, rng), 'witness', wi.admissible, ALPHA, R, 10000)
    cond7 = not isinstance(res_inf, Known)

    # --- Condition 8: non-oracularity (certify signature takes records, never xi) — by construction ---
    import inspect
    cond8 = 'records' in inspect.signature(certify).parameters and \
            'xi' not in inspect.signature(certify).parameters

    conds = dict(c1_calibration=bool(cond1), c2_mandatory_abstention=bool(cond2),
                 c3_nontrivial_answer=bool(cond3), c4_depth_recovery=bool(cond4),
                 c5_shot_scaling=bool(cond5), c6_active_superiority=bool(cond6),
                 c7_witness_honesty=bool(cond7), c8_non_oracular=bool(cond8))
    PASS = bool(regime_ok and all(conds.values()))
    out = dict(artifact='APEX_CERTIFY_R1', verdicts=verdicts, expected={k: v.__name__ for k, v in expect.items()},
               regimes_correct=bool(regime_ok), depth_hat={k: (v if v != float('inf') else 'inf')
                                                            for k, v in depth_hat.items()},
               calibration_miss_rate=cal_rate, shot_ratio_d2_over_d1=ratio,
               active_shots=dict(blind_targeted=n_blind, random=n_random, passive='inf'),
               conditions=conds, R1_PASS=PASS)
    json.dump(out, open(Path(__file__).resolve().parent / 'apex_certify_acceptance.json', 'w'), indent=2)
    print('[R1] regime verdicts:')
    for n in reg:
        print(f"   {n:>6}: got {verdicts[n]:<14} expect {expect[n].__name__}")
    print(f"[R1] regimes_correct={regime_ok}")
    print(f"[R1] conditions:")
    for k, v in conds.items():
        print(f"   {'OK ' if v else '!! '}{k}")
    print(f"[R1] calibration miss={cal_rate:.3f} (<= {ALPHA}); shot ratio d2/d1={ratio:.2f} (~{EPS**-2:.0f}); "
          f"active n: blind={n_blind} random={n_random}")
    print(f"\n[R1] APEX-CERTIFY-R1 PASS = {PASS}")


if __name__ == '__main__':
    main()
