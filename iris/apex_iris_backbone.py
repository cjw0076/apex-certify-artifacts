"""APEX<->IRIS backbone bridge — the missing integration layer of the unified backbone
(APEX_ARCHITECTURE_spec_v1_2026-06-26.md stack diagram: layer [5] APEX-CERTIFY -> system-level claim).

Until now the two typed-verdict systems were siblings that never touched: APEX-CERTIFY emits per-target
substrate certificates (Known / Resolvable / BudgetBlocked / Gauge / Obstruction / RobustAction) and IRIS's
claim router emits system-level verdicts (CLAIM / ABSTAIN / MISSPECIFIED / NEXT_INTERVENTION /
MUTATE_GRAMMAR). This module is the bridge: it translates a CERTIFY certificate into the IRIS ClaimAudit
vocabulary and routes it, so the full stack runs end-to-end:

    records -> [encoder/state/instrument] -> CERTIFY certificate -> IRIS audit -> system-level typed verdict

PREDECLARED TRANSLATION (each row justified by the semantics of both sides):
  Known         -> dii=('transportable',), margin>=cost      -> CLAIM        (fiber pinned within radius)
  Resolvable    -> dii=('nuisance_driven',), intervention=T  -> NEXT_INTERVENTION (a probe exists; run it)
  BudgetBlocked -> dii=('nuisance_driven',), intervention=F  -> ABSTAIN      (probe exists but unaffordable)
  Gauge         -> dii=('ambiguous',)                        -> ABSTAIN      (structural under Pi)
  Obstruction   -> loss>tol, residual_structured, mutation=T -> MUTATE_GRAMMAR (contexts cannot glue: the
                                                                grammar itself cannot express a global law)
  RobustAction  -> dii=('ambiguous',) law-channel            -> ABSTAIN on the LAW + carry action='...' (ACT)
                   (honest: a dominating action does NOT license a law claim; the fiber is still wide)

The bridge never sees hidden xi (non-oracular, same discipline as certify); xi is used below for EVALUATION
only. Battery = the 7 sealed CERTIFY regimes (apex_certify_acceptance.regimes()).

SEALED GATE (predeclared, one run, verdict as-is, no relabel):
  B1 (map correctness):   all 7 regimes route to their predeclared IRIS verdicts (and S_A carries 'hedge').
  B2 (false-claim contrast): backbone value-false claims == 0 AND backbone claims only where the certificate
      pins the target, while the naive fit-based baseline (record-fit => permission to claim, plug-in
      posterior-mean estimate) makes >= 3 value-false claims (|estimate - truth| > R) on the same battery,
      plus a structural false claim on the non-gluing regime it cannot even see.
  B3 (calibration pass-through): on S0 over 2000 record resamples, among backbone CLAIMs the carried Known
      interval covers the truth with miss rate <= alpha + 0.01 (the CERTIFY guarantee survives the bridge).
  BACKBONE_BRIDGE_PASS = B1 and B2 and B3. CPU, deterministic seed.
"""
from __future__ import annotations
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from apex_certify_engine import certify, post_mean
from apex_certify_types import (CertResult, Known, Resolvable, BudgetBlocked, Gauge, Obstruction,
                                RobustAction)
from apex_fiber_posterior import fiber_posterior
from apex_certify_acceptance import regimes, BUDGET, ALPHA, R
from claim_router import ClaimAudit, ClaimVerdict, route_claim, naive_fit_baseline

FIT_TOL = 1.0                                  # bridge-level fit tolerance (records are unbiased here)


@dataclass
class BackboneVerdict:
    """system-level output of the integrated backbone: IRIS verdict + the CERTIFY certificate that earned
    it + the action channel (only RobustAction populates it)."""
    iris_verdict: str
    certify_type: str
    certificate: dict
    action: Optional[str] = None


def audit_from_certificate(cert: CertResult) -> ClaimAudit:
    """the predeclared CERTIFY -> ClaimAudit translation (see module docstring table)."""
    if isinstance(cert, Known):
        return ClaimAudit(loss=0.0, fit_tol=FIT_TOL, dii_verdicts=('transportable',),
                          competing_margin=1.0, complexity_cost=1.0)
    if isinstance(cert, Resolvable):
        return ClaimAudit(loss=0.0, fit_tol=FIT_TOL, dii_verdicts=('nuisance_driven',),
                          intervention_available=True)
    if isinstance(cert, BudgetBlocked):
        return ClaimAudit(loss=0.0, fit_tol=FIT_TOL, dii_verdicts=('nuisance_driven',),
                          intervention_available=False)
    if isinstance(cert, Gauge):
        return ClaimAudit(loss=0.0, fit_tol=FIT_TOL, dii_verdicts=('ambiguous',))
    if isinstance(cert, Obstruction):
        return ClaimAudit(loss=float('inf'), fit_tol=FIT_TOL, dii_verdicts=(),
                          residual_structured=True, mutation_available=True)
    if isinstance(cert, RobustAction):
        return ClaimAudit(loss=0.0, fit_tol=FIT_TOL, dii_verdicts=('ambiguous',))
    raise TypeError(f'unknown certificate type: {type(cert).__name__}')


def _cert_payload(cert: CertResult) -> dict:
    d = {k: v for k, v in cert.__dict__.items()}
    d['decision'] = cert.decision
    return d


def backbone_verdict(world, records: dict, target: str, allowed_interventions, risk_alpha: float,
                     answer_radius: float, shot_budget: int) -> BackboneVerdict:
    """the integrated backbone: records -> CERTIFY -> IRIS router -> typed system verdict."""
    cert = certify(world, records, target, allowed_interventions, risk_alpha, answer_radius, shot_budget)
    iris = route_claim(audit_from_certificate(cert))
    action = cert.action if isinstance(cert, RobustAction) else None
    return BackboneVerdict(iris_verdict=iris.value, certify_type=type(cert).__name__,
                           certificate=_cert_payload(cert), action=action)


EXPECTED_IRIS = {'S0': 'CLAIM', 'S1': 'NEXT_INTERVENTION', 'S2': 'NEXT_INTERVENTION',
                 'S_B': 'ABSTAIN', 'S_inf': 'ABSTAIN', 'S_O': 'MUTATE_GRAMMAR', 'S_A': 'ABSTAIN'}


def _run(name, reg, rng) -> tuple:
    world, xi, run_probes, shots = reg[name][:4]
    rec = world.sample_records(xi, run_probes, shots, rng) if run_probes else {}
    bv = backbone_verdict(world, rec, 'witness', world.admissible, ALPHA, R, BUDGET.get(name, 10000))
    return world, xi, rec, bv


def main():
    rng = np.random.default_rng(0)
    reg = regimes()

    # --- B1: map correctness over the 7-regime battery ---
    got, false_backbone, false_naive, naive_structural = {}, 0, 0, 0
    rows = {}
    for name in reg:
        world, xi, rec, bv = _run(name, reg, rng)
        got[name] = bv.iris_verdict
        truth = world.target(xi)
        # naive baseline: record-fit => permission; estimate = plug-in posterior mean (prior mean 0 where
        # unmeasured). This is exactly the R2-documented naive behaviour (ships gauge artifacts).
        naive = naive_fit_baseline(ClaimAudit(loss=0.0, fit_tol=FIT_TOL, dii_verdicts=()))
        naive_est = world.target(post_mean(fiber_posterior(world, rec)))
        naive_value_false = bool(naive is ClaimVerdict.CLAIM and abs(naive_est - truth) > R)
        false_naive += int(naive_value_false)
        if name == 'S_O' and naive is ClaimVerdict.CLAIM:
            naive_structural += 1                     # claims over non-gluing contexts (structurally false)
        if bv.iris_verdict == 'CLAIM':
            lo, hi = bv.certificate['interval']
            false_backbone += int(not (lo <= truth <= hi))
        rows[name] = dict(certify=bv.certify_type, iris=bv.iris_verdict, expected=EXPECTED_IRIS[name],
                          action=bv.action, truth=truth, naive_estimate=float(naive_est),
                          naive_value_false_claim=naive_value_false)
    action_ok = rows['S_A']['action'] == 'hedge'
    B1 = bool(all(rows[n]['iris'] == EXPECTED_IRIS[n] for n in reg) and action_ok)

    # --- B2: false-claim contrast ---
    B2 = bool(false_backbone == 0 and false_naive >= 3 and naive_structural == 1)

    # --- B3: calibration passes through the bridge (S0, 2000 resamples) ---
    w0, xi0, rp0, sh0 = reg['S0'][:4]
    miss = claims = 0
    for _ in range(2000):
        rc = w0.sample_records(xi0, rp0, sh0, rng)
        bv = backbone_verdict(w0, rc, 'witness', w0.admissible, ALPHA, R, 10000)
        if bv.iris_verdict == 'CLAIM':
            claims += 1
            lo, hi = bv.certificate['interval']
            miss += int(not (lo <= w0.target(xi0) <= hi))
    miss_rate = miss / max(claims, 1)
    B3 = bool(claims > 0 and miss_rate <= ALPHA + 0.01)

    PASS = bool(B1 and B2 and B3)
    out = dict(
        artifact='APEX_IRIS_backbone_bridge', alpha=ALPHA, answer_radius=R,
        translation={'Known': 'CLAIM', 'Resolvable': 'NEXT_INTERVENTION', 'BudgetBlocked': 'ABSTAIN',
                     'Gauge': 'ABSTAIN', 'Obstruction': 'MUTATE_GRAMMAR',
                     'RobustAction': 'ABSTAIN + action channel (ACT)'},
        regimes=rows,
        false_claims=dict(backbone_value_false=false_backbone, naive_value_false=false_naive,
                          naive_structural_false=naive_structural),
        s0_calibration=dict(n_resamples=2000, claims=claims, miss_rate=miss_rate),
        gate=dict(B1_map_correct=B1, B2_false_claim_contrast=B2, B3_calibration_passthrough=B3),
        BACKBONE_BRIDGE_PASS=PASS,
        note=('The integration layer the spec-v1 stack diagram promised: CERTIFY certificates now route into '
              'the IRIS 5-verdict system, so the "calibrated-identifiability contract wrapping a world-model" '
              'is ONE runnable object from records to system-level claim. RobustAction is honestly split: '
              'ACT on the action channel, ABSTAIN on the law channel — a dominating action never licenses a '
              'law claim. Obstruction maps to MUTATE_GRAMMAR: non-gluing contexts mean the grammar cannot '
              'express a global law, which is IRIS\'s mutation trigger, not a fit failure.'))
    json.dump(out, open(HERE / 'apex_iris_backbone.json', 'w'), indent=2)
    print('[bridge] CERTIFY -> IRIS routing over the 7 sealed regimes:')
    for n, r in rows.items():
        mark = 'OK ' if r['iris'] == r['expected'] else '!! '
        print(f"   {mark}{n:>6}: {r['certify']:<14} -> {r['iris']:<18} (expect {r['expected']})"
              + (f"  action={r['action']}" if r['action'] else ''))
    print(f"[bridge] false claims: backbone={false_backbone}  naive={false_naive} value + "
          f"{naive_structural} structural (S_O)")
    print(f"[bridge] S0 calibration through the bridge: claims={claims}, miss={miss_rate:.3f} (<= {ALPHA + 0.01})")
    print(f"[bridge] gate B1={B1} B2={B2} B3={B3} -> BACKBONE_BRIDGE_PASS={PASS}")


if __name__ == '__main__':
    main()
