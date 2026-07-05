"""
Corrected keystone (founder, docs/소통/2026-06-24 lines 647-1218) — local-to-global, on U(1) synchronization.

The over-claim "abstention = ker I_M" is type-wrong (policy vs tangent subspace) and counts harmless gauge.
The correct keystone is a local-to-global exact sequence with TWO kinds of ignorance:
  - LOCAL (rank/Fisher): gauge-removed blind space  B_M = ker I_M / T(G.theta).  Task-relative local
    obstruction O_loc = dq(B_M): the query moves along a physically-unobservable direction.
  - GLOBAL (holonomy/descent): even if locally answerable per context, local factorizations may not glue;
    the cocycle [omega_q] in H^1 is the obstruction (corrupted loop closure / contextuality).
  q is globally answerable  <=>  O_loc = 0  AND  [omega_q] = 0.
  => global sufficiency = task-relative local kernel annihilation + vanishing holonomy.
APEX QFI kernel = the local face; DescentNet obstruction = the global/gluing face; they are NOT identical.

U(1)/SO(2) synchronization realization: nodes have phases theta_i; edge (i,j) measures y_ij = theta_i-theta_j
(+ corruption). Gauge = global shift (all theta + c). Information matrix = graph Laplacian L = B^T B
(B = incidence). ker L = one constant per connected component; gauge = the global constant.
  B_M = ker L / span(1)  -> dim = (#components - 1)  (inter-component relative phases are unobservable).
  Query q = theta_a - theta_b: dq(B_M) != 0  iff  a,b in different components.
  Holonomy [omega]: y not a gradient (y notin im B) -> least-squares residual r = y - B theta_LS != 0 iff a
  cycle has corrupted loop closure (no global theta matches all edges).

SEALED GATE (predeclared) — the four regimes + separability + next-measurement:
  Q1 connected+consistent:  Bdim=0, |omega|~0, cross-query answerable
  Q2 connected+corrupted:   Bdim=0, |omega|>0           (global obstruction WITHOUT local blindness)
  Q3 disconnected:          Bdim>=1, |omega|~0, cross-component query abstains (local blindness, no holonomy)
  Q4 both:                  Bdim>=1, |omega|>0
  SEP: O_loc and [omega] are independent (Q2 vs Q3 dissociate them).
  NEXT: e_rank (bridge components) reduces Bdim; e_obst (remeasure corrupted cycle) reduces |omega|.
  CONFIRM iff all. Exact linear algebra, no neural nets.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
TOL = 1e-8


def incidence(n, edges):
    B = np.zeros((len(edges), n))
    for e, (i, j) in enumerate(edges):
        B[e, i] = 1.0; B[e, j] = -1.0
    return B


def blind_dim(B, n):
    """dim(ker L / gauge): rank-deficiency of the Laplacian beyond the single global gauge mode."""
    L = B.T @ B
    w = np.linalg.eigvalsh(L)
    nzero = int(np.sum(w < TOL * max(w.max(), 1.0)))   # = #connected components
    return nzero - 1                                    # minus the global gauge


def cross_component_query_blind(B, n, a, b):
    """dq(B_M)!=0 iff a,b are in different components (relative phase unobservable up to gauge)."""
    L = B.T @ B
    # solve L x = e_a - e_b in least squares; if a,b same component a consistent relative phase exists
    rhs = np.zeros(n); rhs[a] = 1; rhs[b] = -1
    x, *_ = np.linalg.lstsq(L, rhs, rcond=None)
    resid = np.linalg.norm(L @ x - rhs)
    return resid > 1e-6                                 # rhs not in im(L) -> cross-component -> blind


def holonomy(B, y):
    """|omega| = norm of the cycle-space (non-gradient) part of the edge measurements y."""
    theta_ls, *_ = np.linalg.lstsq(B, y, rcond=None)
    return float(np.linalg.norm(y - B @ theta_ls))


def grad_measure(theta, edges):
    return np.array([theta[i] - theta[j] for (i, j) in edges])


def main():
    rng = np.random.default_rng(0)
    n = 6
    theta = rng.uniform(0, 2 * np.pi, n)

    # connected graph with a cycle (ring + chord)
    conn_edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (1, 4)]
    # disconnected: two triangles {0,1,2},{3,4,5}
    disc_edges = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]

    def regime(edges, corrupt):
        B = incidence(n, edges)
        y = grad_measure(theta, edges)
        if corrupt:
            y = y.copy(); y[0] += 1.3                    # corrupt one loop-closure edge
        return blind_dim(B, n), holonomy(B, y), B, y

    Q1 = regime(conn_edges, False)   # connected + consistent
    Q2 = regime(conn_edges, True)    # connected + corrupted
    Q3 = regime(disc_edges, False)   # disconnected + consistent
    Q4 = regime(disc_edges, True)    # disconnected + corrupted

    Bd1, om1, *_ = Q1; Bd2, om2, *_ = Q2; Bd3, om3, Bd3B, _ = Q3; Bd4, om4, *_ = Q4
    # cross-component query (a=0 in comp1, b=3 in comp2) on disconnected graph
    cross_blind = cross_component_query_blind(incidence(n, disc_edges), n, 0, 3)
    same_comp_ok = not cross_component_query_blind(incidence(n, disc_edges), n, 0, 1)

    # NEXT-measurement: e_rank bridges components (reduces Bdim); e_obst remeasures corrupted cycle (reduces |omega|)
    bridged = blind_dim(incidence(n, disc_edges + [(2, 3)]), n)          # add inter-component edge
    Bc = incidence(n, conn_edges); yc = grad_measure(theta, conn_edges).copy(); yc[0] += 1.3
    # e_obst: replace the corrupted measurement with a fresh consistent one -> holonomy drops
    yc_fixed = yc.copy(); yc_fixed[0] = theta[conn_edges[0][0]] - theta[conn_edges[0][1]]
    om_after_obst = holonomy(Bc, yc_fixed)

    gates = dict(
        Q1=bool(Bd1 == 0 and om1 < 1e-6),
        Q2=bool(Bd2 == 0 and om2 > 0.5),
        Q3=bool(Bd3 >= 1 and om3 < 1e-6 and cross_blind and same_comp_ok),
        Q4=bool(Bd4 >= 1 and om4 > 0.5),
        SEP=bool((Bd2 == 0 and om2 > 0.5) and (Bd3 >= 1 and om3 < 1e-6)),   # dissociated
        NEXT_rank=bool(bridged == Bd3 - 1),
        NEXT_obst=bool(om_after_obst < 1e-6 < om2),
    )
    CONFIRM = bool(all(gates.values()))
    out = dict(artifact='keystone_sync_local_to_global',
               Q1=dict(blind_dim=Bd1, holonomy=om1), Q2=dict(blind_dim=Bd2, holonomy=om2),
               Q3=dict(blind_dim=Bd3, holonomy=om3, cross_component_blind=bool(cross_blind),
                       same_component_answerable=bool(same_comp_ok)),
               Q4=dict(blind_dim=Bd4, holonomy=om4),
               next_measurement=dict(blind_dim_after_bridge=bridged, blind_dim_before=Bd3,
                                     holonomy_after_remeasure=om_after_obst, holonomy_before=om2),
               gate=gates, CONFIRM=CONFIRM,
               note=('Corrected keystone on U(1) synchronization: two independent ignorances -- LOCAL '
                     'gauge-removed blind space B_M=ker L/span(1) (rank/disconnection) and GLOBAL holonomy '
                     '[omega] (corrupted loop closure). Global answerability = O_loc=0 AND [omega]=0. The '
                     'four regimes dissociate them; e_rank reduces B_M, e_obst reduces [omega]. This is the '
                     'local-to-global exact-sequence form of "abstention", replacing the type-wrong '
                     '"abstention=ker I_M": abstain_q iff dq|(ker I_M/gauge)!=0 OR [omega_q]!=0. APEX QFI '
                     'kernel = local face; DescentNet obstruction = global face; NOT identical.'))
    json.dump(out, open(HERE / 'apex_keystone_sync.json', 'w'), indent=2)
    print(f"[sync] Q1 conn+consistent: Bdim={Bd1} |omega|={om1:.3f}")
    print(f"[sync] Q2 conn+corrupted:  Bdim={Bd2} |omega|={om2:.3f}  (global obstruction, no local blindness)")
    print(f"[sync] Q3 disconnected:    Bdim={Bd3} |omega|={om3:.3f}  cross-query blind={cross_blind} same-comp ok={same_comp_ok}")
    print(f"[sync] Q4 both:            Bdim={Bd4} |omega|={om4:.3f}")
    print(f"[sync] next: bridge Bdim {Bd3}->{bridged} ; remeasure |omega| {om2:.3f}->{om_after_obst:.3f}")
    print(f"[sync] gate={gates} -> {'CONFIRM' if CONFIRM else 'PARTIAL'}")


if __name__ == '__main__':
    main()
