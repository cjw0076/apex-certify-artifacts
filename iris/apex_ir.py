"""
APEX-IR — minimal embedded DSL for proof-carrying inference (founder design, docs/소통_APEX/2026-06-24).
The smallest executable form of the meta-theory: the value is not an answer but a CLAIM, and the language
computes WHICH ANSWERS ARE PERMITTED. Acceptance test (the only bar): this session's structural errors must
become impossible-by-construction (runtime TYPE errors), not silent bugs.

Errors this DSL must forbid:
  (E1) "abstention = ker I_M" type confusion -> here `answer` accepts ONLY `Known`; answering a blind
       (Gauge) / unresolved (Resolvable) status raises TypeError. Abstention is a POLICY produced by the
       type, not the kernel itself.
  (E2) false "local = global" identity -> `glue` returns a global Claim OR an `Obstruction`; you cannot
       coerce inconsistent per-context claims into one global claim.
  (E3) silent Fiber->point collapse -> `collapse` is illegal without an explicit, logged `assume(...)`.

Types: three ignorances are DISTINCT (StatisticalUnknown / Resolvable / Gauge), per the meta-theory.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

T = 1.0


# ---------- values & statuses ----------
@dataclass
class Claim:
    target: str
    alpha: float          # allowed error rate
    radius: float         # max answer-set radius
    interval: Optional[tuple] = None
    interventions: tuple = ()   # admissible Pi
    depth: int = 0        # causal depth ell
    shots: int = 0        # n required


class Status: ...
@dataclass
class Known(Status):       claim: Claim; risk: float
@dataclass
class Resolvable(Status):  target: str; probe: str; depth: int; shots: int
@dataclass
class BudgetBlocked(Status): target: str; required_shots: int; have: int
@dataclass
class Gauge(Status):       target: str; certificate: str
@dataclass
class RobustAction(Status): action: str; regret_bound: float
@dataclass
class Obstruction:         contexts: tuple; cocycle_norm: float   # H^1 != 0; NOT a Claim


# ---------- the one illegal coercion: answer ----------
def answer(status: Status):
    """answer : Known -> Output. Applying to any other status is a TYPE ERROR (forced honesty)."""
    if isinstance(status, Known):
        return status.claim.interval
    decision = {Resolvable: 'QUERY (perform the probe)', BudgetBlocked: 'ABSTAIN_budget',
                Gauge: 'ABSTAIN_structural', RobustAction: 'ACT'}.get(type(status), 'ABSTAIN')
    raise TypeError(f"cannot `answer` a {type(status).__name__}; the type permits only: {decision}")


def collapse(fiber_diam: float, assume: Optional[str] = None):
    """Fiber[T] -> T is illegal without an explicit, logged assumption."""
    if fiber_diam > 1e-9 and assume is None:
        raise TypeError(f"illegal Fiber->point collapse (fiber diameter {fiber_diam:.3g} > 0); "
                        f"supply assume='...' to log a typed assumption")
    return dict(collapsed=True, assumption=assume, fiber_diam=fiber_diam)


# ---------- certify: the engine (computes the status from Fisher + admissible interventions) ----------
def _dp_dgamma(a, g, phi):
    return 0.5 * np.sin(phi) * a * (-2 * T) * np.exp(-2 * g * T)


def certify(target: str, a: float, c: float, g: float, current_angles, admissible_angles,
            shots: int, alpha: float, radius: float, shots_needed: int = 400) -> Status:
    """qubit E1: is `gamma` answerable from the CURRENT modality, resolvable by an ADMISSIBLE probe,
    budget-blocked, or structurally gauge? (c is identifiable at phi=0.)"""
    if target == 'c':
        return Known(Claim('c', alpha, radius, interval=(c - radius, c + radius)), risk=alpha)
    # target gamma: observable at angle phi iff sin(phi)!=0 and a!=0
    obs_now = any(abs(_dp_dgamma(a, g, phi)) > 1e-9 for phi in current_angles)
    obs_admissible = [phi for phi in admissible_angles if abs(_dp_dgamma(a, g, phi)) > 1e-9]
    if obs_now:
        if shots >= shots_needed:
            return Known(Claim('gamma', alpha, radius, interval=(g - radius, g + radius)), risk=alpha)
        return BudgetBlocked('gamma', required_shots=shots_needed, have=shots)
    if obs_admissible:
        return Resolvable('gamma', probe=f'measure@phi={obs_admissible[0]:.3f}', depth=1, shots=shots_needed)
    return Gauge('gamma', certificate='dq in ker I_M for ALL admissible interventions')


# ---------- glue: local claims -> global Claim OR Obstruction (no silent local=global) ----------
def glue(context_parities: dict):
    """contexts each assert a parity; a global section exists iff parities are jointly consistent.
    GHZ/Mermin: product of the four parities must be +1 for a global value-assignment to exist."""
    prod = 1
    for v in context_parities.values():
        prod *= v
    if prod == 1:
        return Claim('global', 0.0, 0.0, interval=('consistent global section', None))
    return Obstruction(contexts=tuple(context_parities), cocycle_norm=2.0)   # H^1 != 0


# ---------- acceptance self-check: this session's errors must be uncompilable ----------
def demo():
    a, c, g = 0.5, 0.2, 0.4
    log = []

    # c is identifiable at phi=0 -> Known -> answer works
    s_c = certify('c', a, c, g, current_angles=[0.0], admissible_angles=[0.0], shots=400, alpha=0.05, radius=0.1)
    assert isinstance(s_c, Known) and answer(s_c) is not None
    log.append('answer(Known c) -> OK')

    # SAME target gamma is GAUGE under Pi={0} but RESOLVABLE under Pi={0, pi/2}  (non-factorization witness)
    s_gauge = certify('gamma', a, c, g, current_angles=[0.0], admissible_angles=[0.0],
                      shots=400, alpha=0.05, radius=0.1)
    s_resolv = certify('gamma', a, c, g, current_angles=[0.0], admissible_angles=[0.0, np.pi / 2],
                       shots=400, alpha=0.05, radius=0.1)
    assert isinstance(s_gauge, Gauge) and isinstance(s_resolv, Resolvable)
    log.append('gamma: Gauge under Pi={0}, Resolvable under Pi={0,pi/2} (non-factorization witness)')

    # (E1) answering a blind target is a TYPE ERROR (not a silent wrong answer)
    for s, name in [(s_gauge, 'Gauge'), (s_resolv, 'Resolvable')]:
        try:
            answer(s); raise AssertionError(f'answer({name}) should have raised')
        except TypeError as e:
            log.append(f'answer({name}) correctly REJECTED: {e}')

    # budget: not enough shots -> BudgetBlocked (ABSTAIN_budget), distinct from Gauge (ABSTAIN_structural)
    s_budget = certify('gamma', a, c, g, current_angles=[np.pi / 2], admissible_angles=[np.pi / 2],
                       shots=10, alpha=0.05, radius=0.1)
    assert isinstance(s_budget, BudgetBlocked)
    log.append('low shots @pi/2 -> BudgetBlocked (ABSTAIN_budget != ABSTAIN_structural)')

    # (E3) silent Fiber->point collapse rejected; with assume, logged
    try:
        collapse(fiber_diam=0.5); raise AssertionError('collapse should have raised')
    except TypeError as e:
        log.append(f'collapse(wide fiber) correctly REJECTED: {e}')
    coll = collapse(fiber_diam=0.5, assume='gamma=0.5 (prior mean)')
    assert coll['assumption'] is not None
    log.append('collapse with typed assume -> logged')

    # (E2) false local=global identity: incompatible contexts -> Obstruction, not a global Claim
    glued_bad = glue({'XXX': 1, 'XYY': -1, 'YXY': -1, 'YYX': -1})   # GHZ: product -1
    glued_ok = glue({'XXX': 1, 'XYY': 1, 'YXY': 1, 'YYX': 1})
    assert isinstance(glued_bad, Obstruction) and isinstance(glued_ok, Claim)
    log.append('glue(GHZ contexts) -> Obstruction (cannot coerce local->global); consistent -> global Claim')

    return log


if __name__ == '__main__':
    import json
    from pathlib import Path
    log = demo()
    print('[apex-ir] ACCEPTANCE: this session\'s structural errors are now uncompilable\n')
    for line in log:
        print('  -', line)
    out = dict(artifact='APEX_IR_dsl', acceptance='all structural errors rejected by type', log=log,
               note=('Minimal APEX-IR embedded DSL. Value = Claim; answer accepts only Known (blind/'
                     'unresolved -> TypeError = forced honesty); Fiber->point collapse illegal without a '
                     'logged assume; glue returns a global Claim OR an Obstruction. The same target gamma is '
                     'Gauge or Resolvable depending on the admissible interventions Pi (non-factorization '
                     'witness). The two errors I made this session (abstention=ker I_M type confusion; false '
                     'local=global identity) are now impossible-by-construction. certify is the engine; this '
                     'DSL is the type discipline around it.'))
    json.dump(out, open(Path(__file__).resolve().parent / 'apex_ir.json', 'w'), indent=2)
    print('\n[apex-ir] -> APEX-IR realizes the discipline: the language computes which answers are permitted.')
