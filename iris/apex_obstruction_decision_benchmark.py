"""The new-object witness, operationalized: does the OBSTRUCTION branch (contextual gluing, H^1 / Thm E)
carry DECISION value that the whole union (conformal selective prediction (+) OED probing (+) Le-Cam
identifiability) cannot replicate?

Setup — the Mermin/GHZ scenario with eta=0.2 white noise (Mermin value 0.8*4=3.2>2: still contextual):
every episode observes ALL FOUR contexts with finite shots. The per-context records are LOCALLY TIGHT (each
context parity is Known to high precision — conformal says answer, Le-Cam says recoverable, OED says no probe
needed). The target is the GLOBAL claim: the XXX-parity of the underlying context-independent assignment.
  - NON-CONTEXTUAL episodes (all parities +1): a global section exists; the correct answer is +1.
  - GHZ episodes (parities +1,-1,-1,-1): NO global section exists — any claimed global value is wrong by
    construction (deploying the glued model contradicts one context; the four observed parities multiply to
    -1 while any assignment forces +1). Honest action = ABSTAIN with an Obstruction certificate.
The referee knows which episode type it generated (as in all prior decision benchmarks); agents see records
only. APEX's gate DISCOVERS the obstruction from the observed tables via the global-section LP
(apex_gluing_obstruction, wired into certify()) — it is never told the regime.

Agents (union members have every statistical tool, no gluing detector):
  APEX             certify(): Obstruction->abstain; Known->answer; Resolvable->probe(more shots)->re-certify.
  ConformalAbstain answer iff the local parity is statistically tight, else abstain. (= APEX's local
                   uncertainty, no gluing check.)
  AlwaysAnswer     always answer the observed parity sign.
  NaiveProber      probe (more shots) when not tight, then answer if tight. (statistical machinery only —
                   probing CANNOT fix a gluing obstruction.)

Regimes: NC_high (n=8000, everyone should answer +1), GHZ_high (n=8000, locally tight BUT obstructed),
GHZ_low (n=8, an honest detection-limit row: is the obstruction statistically visible at tiny shots?).
Costs: claim on a contextual episode = C_wrong; wrong parity on NC = C_wrong; correct = 0; abstain = 1;
probe = 0.3. Sweep C_wrong in {3,10,30}.

PREDECLARED PASS: APEX lowest mean cost across the sweep; APEX abstains on GHZ_high via a records-detected
Obstruction while ALL baselines pay C_wrong; APEX does NOT falsely abstain on NC_high. Honest negative
(LP fragile on noisy records / false positives) reported straight."""
from __future__ import annotations
import itertools
import json
from pathlib import Path
import numpy as np

from apex_world import WorldModel
from apex_certify_engine import certify
from apex_certify_types import Known, Resolvable, Obstruction
from apex_gluing_obstruction import CONTEXTS, OUTCOMES, obstruction_from_records

ALPHA, R, BUDGET = 0.1, 0.25, 100000
ETA = 0.2                                                   # white-noise mix; Mermin 3.2 > 2 stays contextual
N_HIGH, N_LOW = 8000, 8
HERE = Path(__file__).resolve().parent


def pure_tables(parities):
    t = {}
    for c in CONTEXTS:
        t[c] = {o: (0.25 if o[0] * o[1] * o[2] == parities[c] else 0.0) for o in OUTCOMES}
    return t


GHZ = pure_tables({'XXX': 1, 'XYY': -1, 'YXY': -1, 'YYX': -1})     # contextual (no global section)
NC = pure_tables({'XXX': 1, 'XYY': 1, 'YXY': 1, 'YYX': 1})         # non-contextual control


def noisy(tables):
    return {c: {o: (1 - ETA) * tables[c][o] + ETA / 8 for o in OUTCOMES} for c in tables}


def sample_tables(tables, shots, rng):
    obs = {}
    for c in tables:
        probs = np.array([tables[c][o] for o in OUTCOMES])
        counts = rng.multinomial(shots, probs / probs.sum())
        obs[c] = {o: counts[i] / shots for i, o in enumerate(OUTCOMES)}
    return obs


def records_of(obs, shots):
    e = sum(o[0] * o[1] * o[2] * obs['XXX'][o] for o in OUTCOMES)  # observed XXX parity mean
    return {'parityXXX': (float(e), float(1.0 / np.sqrt(shots)), int(shots), 0),
            '_context_tables': obs, '_context_shots': int(shots)}


def make_world():
    return WorldModel(coords=('parityXXX',), depth={'parityXXX': 0}, target_weights={'parityXXX': 1.0},
                      admissible=('parityXXX',), prior_sd=2.0)


def episode_cost(agent, contextual, shots, rng, Cw, Ca=1.0, cp=0.3):
    truth = noisy(GHZ if contextual else NC)
    obs = sample_tables(truth, shots, rng)
    rec = records_of(obs, shots)
    world = make_world()
    cost = 0.0

    def claim(rec_):
        if contextual:
            return Cw                                        # no global assignment exists: any claim is wrong
        return 0.0 if np.sign(rec_['parityXXX'][0]) == 1 else Cw

    def tight(rec_):
        return abs(rec_['parityXXX'][0]) > 3.0 / np.sqrt(rec_['parityXXX'][2])

    def reprobe():                                           # buy the high-shot protocol (fresh sample)
        o2 = sample_tables(truth, N_HIGH + shots, rng)
        return records_of(o2, N_HIGH + shots)

    if agent == 'AlwaysAnswer':
        return claim(rec)
    if agent == 'ConformalAbstain':
        return claim(rec) if tight(rec) else Ca
    if agent == 'NaiveProber':
        if tight(rec):
            return claim(rec)
        cost += cp; rec = reprobe()
        return cost + (claim(rec) if tight(rec) else Ca)
    if agent == 'APEX':
        v = certify(world, rec, 'global_parityXXX', world.admissible, ALPHA, R, BUDGET)
        if isinstance(v, Obstruction):
            return Ca
        if isinstance(v, Known):
            return claim(rec)
        if isinstance(v, Resolvable):
            cost += cp; rec = reprobe()
            v2 = certify(world, rec, 'global_parityXXX', world.admissible, ALPHA, R, BUDGET)
            if isinstance(v2, Obstruction):
                return cost + Ca
            return cost + (claim(rec) if isinstance(v2, Known) else Ca)
        return Ca
    raise ValueError(agent)


def main():
    rng = np.random.default_rng(0)
    regimes = [('NC_high', False, N_HIGH), ('GHZ_high', True, N_HIGH), ('GHZ_low', True, N_LOW)]
    agents = ['APEX', 'AlwaysAnswer', 'ConformalAbstain', 'NaiveProber']
    n_per = 60

    # regime-discovery sanity (records-only LP verdicts, no referee info)
    sanity = {}
    for name, ctxl, sh in regimes:
        hits = 0
        for _ in range(20):
            obs = sample_tables(noisy(GHZ if ctxl else NC), sh, rng)
            obst, r_, t_ = obstruction_from_records(obs, sh)
            hits += int(obst)
        sanity[name] = dict(obstruction_rate=hits / 20)
    fp_ok = sanity['NC_high']['obstruction_rate'] == 0.0      # no false-positive abstention on the control
    det_ok = sanity['GHZ_high']['obstruction_rate'] >= 0.95   # obstruction discovered from records

    rows = []
    for Cw in (3.0, 10.0, 30.0):
        tot = {a: 0.0 for a in agents}; per = {a: {} for a in agents}
        for name, ctxl, sh in regimes:
            for a in agents:
                s = sum(episode_cost(a, ctxl, sh, rng, Cw) for _ in range(n_per))
                tot[a] += s; per[a][name] = s / n_per
        mean = {a: tot[a] / (n_per * len(regimes)) for a in agents}
        rows.append(dict(C_wrong=Cw, mean_cost=mean, per_regime=per, winner=min(mean, key=mean.get)))
    apex_wins = sum(r['winner'] == 'APEX' for r in rows)
    PASS = bool(apex_wins == 3 and fp_ok and det_ok)

    out = dict(artifact='APEX_obstruction_decision_benchmark',
               scenario=f'Mermin/GHZ, eta={ETA} (Mermin 3.2>2), 4 contexts observed, finite shots',
               sanity_regime_discovery=sanity, no_false_positive_on_control=fp_ok,
               ghz_high_detected_from_records=det_ok, sweep=rows, apex_wins_of_3=apex_wins,
               NEW_OBJECT_WITNESS_PASS=PASS,
               verdict=(('PASS — the Obstruction branch is DECISION-LOAD-BEARING and the union cannot '
                         'replicate it: on GHZ episodes every locally-tight statistical agent (conformal, '
                         'always-answer, prober) glues the contexts and pays C_wrong, while APEX DISCOVERS '
                         'the non-gluability from the observed tables (global-section LP, no handed regime) '
                         'and abstains with a certificate — at zero false-positive cost on the non-contextual '
                         'control. Probing does not fix it (NaiveProber still wrong): contextual '
                         'un-answerability is a DIFFERENT TYPE from statistical un-answerability. This is the '
                         'non-factorization witness: the typed calculus over {statistical, structural, '
                         'contextual} un-answerability is not reducible to conformal + OED + identifiability.')
                        if PASS else
                        ('NOT PASSED (honest): apex_wins=%d/3, fp_ok=%s, det_ok=%s — see numbers.'
                         % (apex_wins, fp_ok, det_ok))))
    json.dump(out, open(HERE / 'apex_obstruction_decision_benchmark.json', 'w'), indent=2)
    print(f"[obsD] Mermin/GHZ eta={ETA}; regime-discovery sanity (records-only LP): " +
          "  ".join(f"{k}={v['obstruction_rate']:.2f}" for k, v in sanity.items()))
    for r in rows:
        print(f"[obsD] C_wrong={r['C_wrong']:>4}: " +
              "  ".join(f"{a}={r['mean_cost'][a]:.3f}" for a in agents) + f"  -> {r['winner']}")
    per10 = next(r['per_regime'] for r in rows if r['C_wrong'] == 10.0)
    print('[obsD] per-regime mean cost @C_wrong=10:')
    for a in agents:
        print(f"[obsD]   {a:<17}: " + "  ".join(f"{k}={per10[a][k]:.2f}" for k, _, _ in
              [('NC_high', 0, 0), ('GHZ_high', 0, 0), ('GHZ_low', 0, 0)]))
    print(f"[obsD] no-false-positive-on-control={fp_ok}  GHZ-detected-from-records={det_ok}")
    print(f"[obsD] NEW-OBJECT WITNESS PASS = {PASS}")
    print(f"[obsD] {out['verdict']}")


if __name__ == '__main__':
    main()
