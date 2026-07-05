"""APEX-CERTIFY-R1 — the engine. From RECORDS ALONE (+ the world model structure + admissible interventions
+ risk/radius/budget), decide ANSWER/QUERY/ABSTAIN/ACT with a certificate. Pipeline: fiber posterior ->
effective Fisher (local blind) -> global twin search (diam_T) -> blind-targeted probe plan -> keystone gate.
Never sees the hidden xi. (spec: docs/APEX_CERTIFY_R1_SPEC_2026-06-24.md)"""
from __future__ import annotations
import numpy as np
from apex_certify_types import Known, Resolvable, BudgetBlocked, Gauge, Obstruction, RobustAction
from apex_fiber_posterior import fiber_posterior
from apex_effective_fisher import effective_fisher_T
from apex_global_twin_search import global_twin_search
from apex_depth_planner import plan


def _robust_action(world, diam):
    """RobustAction iff an action's worst-case loss over the (wide) fiber is bounded and dominates."""
    if not world.actions:
        return None
    # world.actions: {name: worst_case_loss}; dominant if the best beats the 'answer' loss with bounded regret
    best = min(world.actions, key=world.actions.get)
    worst = world.actions[best]
    others = [v for k, v in world.actions.items() if k != best]
    if others and worst <= min(others) - 1e-9 and worst < diam:   # dominates AND beats just-guessing
        return RobustAction(action=best, regret_bound=float(worst), fiber_diameter=float(diam))
    return None


def certify(world, records: dict, target: str, allowed_interventions, risk_alpha: float,
            answer_radius: float, shot_budget: int):
    # Obstruction, records-based (the REAL detector): if the records carry per-context outcome tables, run the
    # Abramsky-Brandenburger global-section LP on the OBSERVED tables — the regime is discovered from data,
    # not handed to the gate. (apex_gluing_obstruction; the hand-supplied parity path below remains only for
    # the legacy S_O acceptance regime.)
    if '_context_tables' in records:
        from apex_gluing_obstruction import obstruction_from_records
        obst, resid, tau = obstruction_from_records(records['_context_tables'], records['_context_shots'])
        if obst:
            return Obstruction(target=target, contexts=tuple(records['_context_tables']),
                               gluing_proof=f'global-section LP residual {resid:.4f} > tau {tau:.4f} '
                                            f'(no global section within shot noise; contexts cannot glue)')
    # (legacy: Obstruction via hand-supplied context parities)
    if world.gluing_parities is not None:
        prod = 1
        for v in world.gluing_parities.values():
            prod *= v
        if prod != 1:
            return Obstruction(target=target, contexts=tuple(world.gluing_parities),
                               gluing_proof=f'product of context parities = {prod} != +1 (no global section)')

    post = fiber_posterior(world, records)
    I_eff, sd_T, blind = effective_fisher_T(world, post)
    diam, xi_p, xi_m = global_twin_search(world, post, risk_alpha)

    if diam <= 2 * answer_radius:                       # Thm A/B: target const on fiber within radius
        mu = world.target(post_mean(post))
        return Known(target=target, interval=(mu - answer_radius, mu + answer_radius),
                     coverage=1 - risk_alpha, fiber_diameter=float(diam), twin_bound=float(diam))

    pl = plan(world, post, blind, answer_radius, risk_alpha, shot_budget)
    if not pl['gauge_coords']:                          # all blind T-coords are admissibly resolvable
        if pl['total_shots'] <= shot_budget:
            return Resolvable(target=target, next_probe=str(pl['best_next_probe']),
                              depth=int(pl['depth']), expected_shots=int(pl['total_shots']))
        return BudgetBlocked(target=target, required_shots=int(pl['total_shots']),
                             deficit=int(pl['total_shots'] - shot_budget))
    # some T-relevant blind coord is NOT separable under Pi -> structural; unless an action dominates
    ra = _robust_action(world, diam)
    if ra is not None:
        return ra
    return Gauge(target=target, admissible=tuple(allowed_interventions),
                 proof=f'target loads on {pl["gauge_coords"]} which no admissible intervention in Pi reveals')


def post_mean(post: dict) -> dict:
    return {c: m for c, (m, _) in post.items()}
