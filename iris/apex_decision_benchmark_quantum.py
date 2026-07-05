"""Quantum (Leggett-Garg) decision-cost benchmark — does APEX's decision advantage hold in a REAL physics
domain whose resolving intervention is GENUINE (not a synthetic construction)?

The controlled toy (apex_decision_benchmark.py) had cheap decisive probes by construction -> APEX 3/3. The
real SAE task (apex_decision_benchmark_sae.py) had NO decisive probe -> honest negative (APEX 0/3). The open
question: does a *real* domain with a genuine decisive intervention exist where APEX wins? The Leggett-Garg
qubit is exactly that, for physical reasons: the target K3 = 2cosθ − cos2θ is a TEMPORAL correlation —
single-shot/marginal measurement is physically BLIND to it; the 3-time SEQUENTIAL protocol resolves it
DECISIVELY; a non-invasive constraint makes it Gauge. (Literal-quantum/controlled-exact, not real-world data;
the point is the decisive-intervention structure is a physical fact here, unlike SAE-attribution.)

Same metric + 4 agents as the controlled benchmark, on the QubitWitnessWorld (R1.1). AlwaysAnswer's blind
guess = the population-mean K3 (the genuinely-optimal constant predictor when records are blind to K3 — a fair
baseline, not a strawman). Reuses QubitWitnessWorld, K3_of, certify. Honest negative acceptable (no-launder).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

from apex_qubit_world import QubitWitnessWorld, K3_of
from apex_certify_engine import certify, post_mean
from apex_fiber_posterior import fiber_posterior
from apex_global_twin_search import global_twin_search
from apex_certify_types import Known, Resolvable, BudgetBlocked, Gauge, Obstruction

ALPHA, R, BUDGET, SHOTS = 0.1, 0.25, 100000, 8000
HERE = Path(__file__).resolve().parent
THETAS = np.linspace(0.0, np.pi, 12)                         # K3 varies over the sweep (non-trivial answer)
POP_MEAN_K3 = float(np.mean([K3_of(t) for t in THETAS]))    # the best BLIND constant predictor


def make_world(admissible):
    return QubitWitnessWorld(coords=('marginal', 'K3'), depth={'marginal': 0, 'K3': 1},
                             target_weights={'K3': 1.0}, admissible=admissible, prior_sd=2.0)


def xi_of(theta):
    return {'marginal': 0.5 + 0.4 * np.sin(theta), 'theta': float(theta), 'K3': float(K3_of(theta))}


def radius(world, rec):
    return global_twin_search(world, fiber_posterior(world, rec), ALPHA)[0]


def k3_hat(world, rec):
    return world.target(post_mean(fiber_posterior(world, rec)))


def regimes():
    # (name, admissible Π, initial probes) ; Resolvable = invasive Π + single-shot, Gauge = non-invasive,
    # Known = sequential already run.
    return {
        'Resolvable': (('marginal', 'K3'), ['marginal']),
        'Gauge':      (('marginal',),      ['marginal']),
        'Known':      (('marginal', 'K3'), ['K3']),
    }


def episode_cost(agent, theta, regime, rng, Cw, Ca, cp):
    adm, init = regimes()[regime]
    world = make_world(adm); xi = xi_of(theta); k3 = xi['K3']
    rec = world.sample_records(xi, init, SHOTS, rng) if init else {}
    cost = 0.0

    def claim(val):
        return 0.0 if abs(val - k3) <= R else Cw

    if agent == 'AlwaysAnswer':
        # blind to K3 -> best constant = pop-mean; if K3 already measured, use it (fair: it can read records)
        return claim(k3_hat(world, rec) if 'K3' in rec else POP_MEAN_K3)

    if agent == 'ConformalAbstain':
        return claim(k3_hat(world, rec)) if radius(world, rec) <= 2 * R else Ca

    if agent == 'NaiveProber':
        if radius(world, rec) <= 2 * R:
            return claim(k3_hat(world, rec))
        cost += cp                                          # always attempts the sequential probe...
        if 'K3' in world.admissible:                        # ...but a non-invasive Π forbids it -> no record
            rec.update(world.sample_records(xi, ['K3'], SHOTS, rng))
        return cost + (claim(k3_hat(world, rec)) if radius(world, rec) <= 2 * R else Ca)

    if agent == 'APEX':
        v = certify(world, rec, 'K3', world.admissible, ALPHA, R, BUDGET)
        if isinstance(v, Known):
            return claim(k3_hat(world, rec))
        if isinstance(v, Resolvable):                        # run the sequential protocol it planned
            cost += cp; rec.update(world.sample_records(xi, [str(v.next_probe)], SHOTS, rng))
            return cost + (claim(k3_hat(world, rec)) if radius(world, rec) <= 2 * R else Ca)
        return Ca                                            # Gauge / BudgetBlocked / Obstruction
    raise ValueError(agent)


def run(mix, n_per, Cw, Ca=1.0, cp=0.3, seed=0):
    rng = np.random.default_rng(seed)
    agents = ['APEX', 'AlwaysAnswer', 'ConformalAbstain', 'NaiveProber']
    tot = {a: 0.0 for a in agents}; per = {a: {m: 0.0 for m in mix} for a in agents}; cnt = 0
    for regime in mix:
        for _ in range(n_per):
            theta = rng.choice(THETAS)
            for a in agents:
                c = episode_cost(a, theta, regime, rng, Cw, Ca, cp)
                tot[a] += c; per[a][regime] += c
            cnt += 1
    return {a: tot[a] / cnt for a in agents}, {a: {m: per[a][m] / n_per for m in mix} for a in agents}


def main():
    mix = ['Known', 'Resolvable', 'Gauge']
    agents = ['APEX', 'AlwaysAnswer', 'ConformalAbstain', 'NaiveProber']
    rows = []
    for Cw in (3.0, 10.0, 30.0):
        mc, _ = run(mix, 150, Cw)
        rows.append(dict(C_wrong=Cw, mean_cost=mc, winner=min(mc, key=mc.get)))
    apex_wins = sum(r['winner'] == 'APEX' for r in rows)
    _, per10 = run(mix, 150, 10.0)
    out = dict(artifact='APEX_decision_benchmark_QUANTUM', domain='Leggett-Garg qubit (K3 temporal witness)',
               note='real-physics decisive intervention: single-shot blind to K3; 3-time sequential resolves; '
                    'non-invasive Pi = Gauge', pop_mean_K3=POP_MEAN_K3, regime_mix=mix, sweep=rows,
               apex_wins_of_3=apex_wins, per_regime_cost_at_Cwrong10=per10,
               verdict=('APEX DOMINATES in a REAL physics domain with a GENUINE decisive intervention (%d/3): '
                        'where the controlled toy was by-construction and the SAE task lacked a decisive probe, '
                        'the Leggett-Garg qubit physically has one (the sequential protocol resolves the '
                        'temporal K3 that single-shot cannot). APEX resolves Resolvable (beats ConformalAbstain) '
                        'and abstains Gauge without wasting the protocol (beats NaiveProber). Confirms the '
                        'CONDITIONAL claim empirically: APEX wins exactly where a cheap decisive resolving '
                        'intervention exists, and here that condition is a physical fact.' % apex_wins
                        if apex_wins == 3 else
                        'APEX wins %d/3 on the quantum domain (honest) — see per-regime breakdown.' % apex_wins))
    json.dump(out, open(HERE / 'apex_decision_benchmark_quantum.json', 'w'), indent=2)
    print('[decQ] Leggett-Garg qubit: K3 temporal witness; sequential protocol = the genuine decisive probe')
    for r in rows:
        c = r['mean_cost']
        print(f"[decQ] C_wrong={r['C_wrong']:>4}: " + "  ".join(f"{a}={c[a]:.3f}" for a in agents) + f"  -> {r['winner']}")
    print('[decQ] per-regime mean cost @C_wrong=10 (mechanism):')
    for a in agents:
        print(f"[decQ]   {a:<17}: " + "  ".join(f"{m}={per10[a][m]:.2f}" for m in mix))
    print(f"[decQ] pop-mean K3 (AlwaysAnswer blind guess) = {POP_MEAN_K3:.3f}")
    print(f"[decQ] APEX best in {apex_wins}/3 settings")
    print(f"[decQ] {out['verdict']}")


if __name__ == '__main__':
    main()
