"""
Causal-depth SCALING law (IFG, founder docs/20260623_Jaewon3,4) — the sharp quantitative prediction that
makes "causal depth" a real exponent, not a rank artifact:
    a hidden difference of causal depth ell first shows up as  Delta Y ~ eps^ell  (and D_KL ~ eps^{2 ell})
under interventions of strength eps. Plus the order-sensitivity R(AB) != R(BA) and the causal-break control
(an intermediate projection/dephasing kills the depth->=2 effect).

3D toy (doc2/3): observable C=e1, generators A=E12 (x2->x1), B=E23 (x3->x2).
  - x2 has depth 1: single intervention e^{eps A} on delta=e2 gives Delta Y ~ eps^1.
  - x3 has depth 2: only the WORD A-after-B (e^{eps A} e^{eps B}) on delta=e3 gives Delta Y ~ eps^2;
    the reversed order B-after-A gives 0 (order sensitivity); a break (project out the e2 intermediate)
    kills the eps^2 effect (causal chain required).

SEALED GATE (predeclared):
  (S1) depth-1 probe slope d log|DY| / d log eps  ~ 1   (in [0.9, 1.1])
  (S2) depth-2 probe slope ~ 2                          (in [1.9, 2.1])
  (S3) reversed-order depth-2 response ~ 0              (<= 1e-6 of the forward at the same eps)
  (S4) causal-break kills depth-2: broken response / intact response -> 0   (<= 1e-3)
  CONFIRM iff S1..S4. One run, verdict as-is, no relabel. Exact, no neural nets.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy.linalg import expm

HERE = Path(__file__).resolve().parent


def slope_loglog(eps, dy):
    m = dy > 0
    if m.sum() < 2:
        return float('nan')
    return float(np.polyfit(np.log(eps[m]), np.log(dy[m]), 1)[0])


def main():
    C = np.array([1.0, 0, 0])
    A = np.zeros((3, 3)); A[0, 1] = 1.0
    B = np.zeros((3, 3)); B[1, 2] = 1.0
    e2 = np.array([0, 1.0, 0]); e3 = np.array([0, 0, 1.0])
    eps = np.logspace(-3, -1, 9)

    # depth-1: single intervention e^{eps A} on e2
    dy1 = np.array([abs(C @ (expm(ep * A) - np.eye(3)) @ e2) for ep in eps])
    # depth-2 forward: word A-after-B = e^{eps A} e^{eps B} on e3
    dy2 = np.array([abs(C @ (expm(ep * A) @ expm(ep * B) - np.eye(3)) @ e3) for ep in eps])
    # reversed order: B-after-A
    dy2r = np.array([abs(C @ (expm(ep * B) @ expm(ep * A) - np.eye(3)) @ e3) for ep in eps])
    # causal break: project out e2 between B and A (kills the intermediate the chain needs)
    P_no2 = np.diag([1.0, 0.0, 1.0])
    dy2b = np.array([abs(C @ (expm(ep * A) @ P_no2 @ expm(ep * B) - P_no2) @ e3) for ep in eps])

    s1 = slope_loglog(eps, dy1)
    s2 = slope_loglog(eps, dy2)
    ref = dy2[-1]
    ratio_rev = float(dy2r[-1] / ref) if ref > 0 else float('nan')
    ratio_break = float(dy2b[-1] / ref) if ref > 0 else float('nan')

    S1 = bool(0.9 <= s1 <= 1.1)
    S2 = bool(1.9 <= s2 <= 2.1)
    S3 = bool(ratio_rev <= 1e-6)
    S4 = bool(ratio_break <= 1e-3)
    CONFIRM = bool(S1 and S2 and S3 and S4)
    out = dict(artifact='causal_depth_scaling',
               eps=list(eps), depth1_dy=list(dy1), depth2_dy=list(dy2),
               depth2_reversed_dy=list(dy2r), depth2_broken_dy=list(dy2b),
               slope_depth1=s1, slope_depth2=s2, reversed_over_forward=ratio_rev,
               broken_over_forward=ratio_break,
               gate=dict(S1_depth1_slope1=S1, S2_depth2_slope2=S2, S3_order_sensitive=S3,
                         S4_causal_break_kills=S4), CONFIRM=CONFIRM,
               note=('Sharp quantitative IFG law: a hidden difference of causal depth ell first appears as '
                     'Delta Y ~ eps^ell under interventions. depth-1 -> slope 1, depth-2 (commutator/word) '
                     '-> slope 2; reversed order gives 0 (R(AB)!=R(BA)); a causal break (intermediate '
                     'projection) kills the depth-2 effect. Makes "causal depth" a measurable exponent, not '
                     'a rank artifact. Exact 3D toy, no neural nets.'))
    json.dump(out, open(HERE / 'apex_depth_scaling.json', 'w'), indent=2)
    print(f"[scale] depth-1 slope={s1:.3f} (expect 1)   depth-2 slope={s2:.3f} (expect 2)")
    print(f"[scale] reversed/forward={ratio_rev:.2e} (expect ~0)   broken/forward={ratio_break:.2e} (expect ~0)")
    print(f"[scale] gate S1={S1} S2={S2} S3={S3} S4={S4} -> {'CONFIRM' if CONFIRM else 'PARTIAL'}")


if __name__ == '__main__':
    main()
