"""APEX-CERTIFY-R1.1 — run the unchanged engine on the LITERAL qubit (K3,NSIT) world. Witness T=K3 is a
TEMPORAL object: single-shot records (marginal) are blind to it; the 3-time sequential protocol resolves it.
certify sees records only."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from apex_qubit_world import QubitWitnessWorld, K3_of
from apex_certify_engine import certify
from apex_certify_types import Known, Resolvable, Gauge

ALPHA, R = 0.05, 0.15
THETA = np.pi / 3          # K3 = 1.5 (max LGI violation)
XI = {'marginal': 0.5, 'theta': THETA, 'K3': K3_of(THETA)}


def world(target, admissible):
    return QubitWitnessWorld(coords=('marginal', 'K3'), depth={'marginal': 0, 'K3': 1},
                             target_weights={target: 1.0}, admissible=admissible, prior_sd=2.0)


def run(w, run_probes, shots, rng, budget=200000):
    rec = w.sample_records(XI, run_probes, shots, rng) if run_probes else {}
    return certify(w, rec, 'K3', w.admissible, ALPHA, R, budget), rec


def main():
    rng = np.random.default_rng(1)
    out, rows = {}, []

    # S0_q: target=marginal, measured single-shot -> Known
    r, _ = run(world('marginal', ('marginal', 'K3')), ['marginal'], 4000, rng)
    out['S0_marginal'] = type(r).__name__
    rows.append(('S0_marginal (single-shot pop)', 'Known', r))

    # Known_q: target=K3, sequential protocol RUN -> Known (K3=1.5 resolved)
    r, rec = run(world('K3', ('marginal', 'K3')), ['K3'], 8000, rng)
    out['Known_K3'] = type(r).__name__
    rows.append(('Known_K3 (sequential run)', 'Known', r))
    k3_known = isinstance(r, Known) and abs(((r.interval[0]+r.interval[1])/2) - 1.5) < R

    # S2_q: target=K3, ONLY single-shot records -> K3 temporally blind, sequential admissible -> Resolvable
    r, _ = run(world('K3', ('marginal', 'K3')), ['marginal'], 4000, rng)
    out['S2_K3_temporal'] = type(r).__name__
    rows.append(('S2_K3 (only single-shot)', 'Resolvable', r))

    # S_inf_q: target=K3, sequential NOT admissible (non-invasive-only) -> Gauge[Pi]
    r, _ = run(world('K3', ('marginal',)), ['marginal'], 4000, rng)
    out['Sinf_K3_noninvasive'] = type(r).__name__
    rows.append(('Sinf_K3 (sequential forbidden)', 'Gauge', r))

    # witness honesty: high marginal fidelity but K3 unknown -> NOT Known
    r, _ = run(world('K3', ('marginal',)), ['marginal'], 50000, rng)
    cond_honest = not isinstance(r, Known)

    ok = (out['S0_marginal'] == 'Known' and out['Known_K3'] == 'Known' and k3_known
          and out['S2_K3_temporal'] == 'Resolvable' and out['Sinf_K3_noninvasive'] == 'Gauge'
          and cond_honest)
    out['k3_value_recovered'] = bool(k3_known)
    out['witness_honesty'] = bool(cond_honest)
    out['R1_1_PASS'] = bool(ok)
    json.dump(out, open(Path(__file__).resolve().parent / 'apex_certify_qubit_acceptance.json', 'w'), indent=2)

    print('[R1.1] LITERAL qubit (K3,NSIT) certify:')
    for label, exp, r in rows:
        print(f'   {label:<34} got {type(r).__name__:<12} expect {exp}')
    print(f'   K3 recovered to 1.5 (Known)      : {k3_known}')
    print(f'   witness honesty (fidelity!=Known): {cond_honest}')
    print(f'\n[R1.1] APEX-CERTIFY-R1.1 PASS = {ok}')


if __name__ == '__main__':
    main()
