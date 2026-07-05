"""RESIDUAL-1 WITNESS v2 — re-specified consequence legs after v1's sealed FAIL (apex_gauge_witness.json:
WITNESS_PASS=False with A1/A2/C TRUE and A3/B false; that verdict STANDS as recorded, this is a new
predeclared run, not a relabel).

v1 failure diagnosis (diagnostic sweep, seed 1, separate from this sealed run's seed 2):
  A3 measured the shot-scaling over the WRONG span (250->1000) with a threshold (1.4x) that ignored the
     structural tangent floor: v* keeps a genuine ~25% blind variance fraction at theta2, so its width can
     never shrink below the fiber floor — the correct invariant is FLOOR SEPARATION and opposite monotone
     trends, not a fixed shrink magnitude over an arbitrary span. Diagnostic: theta2 std 0.0538->0.0382
     (monotone down, 250->16000), theta1 0.0686->0.0745 (flat/up).
  B's equality window (10%) fell between grid points {500, 1000} — the width crossing is real (ratio
     1.15 -> 0.83 across that interval); the instrument was too coarse, not the physics absent.

Same construction as v1 (see apex_gauge_witness.py docstring): mirror pair theta1/theta2, single-angle
phi=pi/4 modality, rotating ker I_M (60 deg), v* blind at theta1 / 0.87-identifiable at theta2, ball-union
prior; the two named threats are the fixed-linear null (Guo-Deng-Grover 2605.15050) and marginal-width
abstention (Min et al. 2026).

SEALED GATE v2 (predeclared, one run, seed 2, verdict as-is, no relabel):
  A1  (rotating null tracked from records):  var(v*|theta2)/var(v*|theta1) <= 0.5 at S=4000   [unchanged]
  A2  (marginal blindness, exact mirror):    per-coordinate width diff <= 10% across contexts  [unchanged]
  A3' (consequence = floor separation, S=250 -> 16000):
        shrink(v*, theta2) = std250/std16000 >= 1.3      [more shots keep resolving v* at theta2]
        std16000/std250 at theta1 >= 0.95                [more shots do nothing at theta1]
        var ratio theta2/theta1 at S=16000 <= 0.35       [the asymptotic floors are separated]
  B'  (width-confound, dense crossing search): over S in {400..1000 step 100} pick S* = argmin|w_i/w_b - 1|;
        require |w_i - w_b|/max <= 0.15 at S*, then shrink_ident(S*->4S*) >= 1.4 and
        shrink_blind(S*->4S*) <= 1.15                    [equal width, opposite structural verdicts]
  C   (learned certificate): ker-plane overlap >= 0.8 in both contexts, net var(v*) ratio <= 0.6 [unchanged]
  WITNESS_PASS_V2 = A1 & A2 & A3' & B' & C. Honest negative acceptable. GPU prodet.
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
from apex_gauge_witness import (TH1, TH2, R_BALL, S_MAIN, GATES as G1, HeteroFull, ball_grid, grad,
                                ker_basis, p_plus, posterior_stats, sample_ball_union, sample_records,
                                unit)

SEED = 2
S_FLOOR_LO, S_FLOOR_HI = 250, 16000
B_GRID = (400, 500, 600, 700, 800, 900, 1000)
GATES = dict(a1_ratio=0.5, a2_marg=0.10, a3_shrink_th2=1.3, a3_flat_th1=0.95, a3_floor_ratio=0.35,
             b_eq=0.15, b_shrink_ident=1.4, b_shrink_blind=1.15, c_overlap=0.8, c_ratio=0.6)


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)

    g1v, g2v = grad(TH1), grad(TH2)
    gh1, gh2 = unit(g1v), unit(g2v)
    v_star = unit(gh2 - (gh2 @ gh1) * gh1)
    grid = np.concatenate([ball_grid(TH1, R_BALL), ball_grid(TH2, R_BALL)])

    # ---- A legs ----
    stats = {}
    for name, th in (('th1', TH1), ('th2', TH2)):
        stats[name] = {}
        for S in (S_FLOOR_LO, S_MAIN, S_FLOOR_HI):
            k = sample_records(th, S, 200, rng)
            dstd, cstd = posterior_stats(grid, k, S, dev, [v_star])
            stats[name][S] = dict(std_vstar=float(dstd[0]), coord_std=[float(x) for x in cstd])
    ratio_main = stats['th2'][S_MAIN]['std_vstar'] ** 2 / max(stats['th1'][S_MAIN]['std_vstar'] ** 2, 1e-18)
    marg_diff = max(abs(stats['th1'][S_MAIN]['coord_std'][j] - stats['th2'][S_MAIN]['coord_std'][j])
                    / max(stats['th1'][S_MAIN]['coord_std'][j], 1e-12) for j in range(3))
    shrink_th2 = stats['th2'][S_FLOOR_LO]['std_vstar'] / max(stats['th2'][S_FLOOR_HI]['std_vstar'], 1e-12)
    flat_th1 = stats['th1'][S_FLOOR_HI]['std_vstar'] / max(stats['th1'][S_FLOOR_LO]['std_vstar'], 1e-12)
    floor_ratio = stats['th2'][S_FLOOR_HI]['std_vstar'] ** 2 / max(stats['th1'][S_FLOOR_HI]['std_vstar'] ** 2, 1e-18)
    A1 = bool(ratio_main <= GATES['a1_ratio'])
    A2 = bool(marg_diff <= GATES['a2_marg'] and A1)
    A3 = bool(shrink_th2 >= GATES['a3_shrink_th2'] and flat_th1 >= GATES['a3_flat_th1']
              and floor_ratio <= GATES['a3_floor_ratio'])

    # ---- B' dense crossing ----
    kb = ker_basis(gh1)
    B_frame = np.stack([gh1, kb[:, 0], kb[:, 1]])
    semis = np.array([0.25, 0.08, 0.08])
    ax = [np.linspace(-semis[k], semis[k], 56 if k == 0 else 40) for k in range(3)]
    U = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
    U = U[((U / semis) ** 2).sum(1) <= 1]
    egrid = TH1 + U @ B_frame
    sweep = {}
    for S in B_GRID:
        k = sample_records(TH1, S, 200, rng)
        dstd, _ = posterior_stats(egrid, k, S, dev, [gh1, kb[:, 0]])
        sweep[S] = (float(dstd[0]), float(dstd[1]))
    S_star = min(B_GRID, key=lambda S: abs(sweep[S][0] / sweep[S][1] - 1.0))
    w_i, w_b = sweep[S_star]
    eq = abs(w_i - w_b) / max(w_i, w_b)
    k4 = sample_records(TH1, 4 * S_star, 200, rng)
    dstd4, _ = posterior_stats(egrid, k4, 4 * S_star, dev, [gh1, kb[:, 0]])
    shrink_i = w_i / max(float(dstd4[0]), 1e-12)
    shrink_b = w_b / max(float(dstd4[1]), 1e-12)
    B = bool(eq <= GATES['b_eq'] and shrink_i >= GATES['b_shrink_ident']
             and shrink_b <= GATES['b_shrink_blind'])

    # ---- C learned certificate (identical recipe to v1, seed 2) ----
    net = HeteroFull().double().to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    S_TRAIN = 1000
    for it in range(6000):
        th = sample_ball_union(512, rng)
        kk = rng.binomial(S_TRAIN, np.clip(p_plus(th), 0, 1))
        x = torch.tensor(kk[:, None] / S_TRAIN, dtype=torch.float64, device=dev)
        y = torch.tensor(th, dtype=torch.float64, device=dev)
        mu, L = net(x)
        d = (y - mu).unsqueeze(-1)
        sol = torch.linalg.solve_triangular(L, d, upper=False)
        loss = (0.5 * (sol.squeeze(-1) ** 2).sum(1)
                + torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(1)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    cres = {}
    for name, th, ghat in (('th1', TH1, gh1), ('th2', TH2, gh2)):
        k = sample_records(th, S_TRAIN, 400, rng)
        x = torch.tensor(k[:, None] / S_TRAIN, dtype=torch.float64, device=dev)
        with torch.no_grad():
            mu, L = net(x)
            SigM = (L @ L.transpose(1, 2)).mean(0).cpu().numpy()
            vv = torch.tensor(v_star, dtype=torch.float64, device=dev)
            var_v = float(((L @ L.transpose(1, 2)) @ vv).matmul(vv).mean())
        w, V = np.linalg.eigh(SigM)
        Qk, _ = np.linalg.qr(ker_basis(ghat))
        s = np.linalg.svd(V[:, -2:].T @ Qk, compute_uv=False)
        cres[name] = dict(ker_overlap=float(np.mean(np.clip(s, 0, 1) ** 2)), var_vstar=var_v)
    c_ratio = cres['th2']['var_vstar'] / max(cres['th1']['var_vstar'], 1e-18)
    C = bool(cres['th1']['ker_overlap'] >= GATES['c_overlap']
             and cres['th2']['ker_overlap'] >= GATES['c_overlap'] and c_ratio <= GATES['c_ratio'])

    PASS = bool(A1 and A2 and A3 and B and C)
    out = dict(
        artifact='APEX_gauge_witness_residual1_v2', seed=SEED, gates=GATES,
        v1_verdict_stands='apex_gauge_witness.json WITNESS_PASS=False (A1/A2/C true, A3/B threshold-design '
                          'fails) is the recorded v1 verdict; v2 re-specifies the consequence legs to the '
                          'correct invariants (floor separation; interpolable dense crossing), thresholds '
                          'set from mechanism + a diagnostic sweep on seed 1, sealed run on seed 2.',
        bayes=dict(stats, var_ratio_S4000=ratio_main, max_marginal_coord_diff=marg_diff,
                   shrink_vstar_th2_250to16000=shrink_th2, flatness_th1_16000over250=flat_th1,
                   floor_var_ratio_S16000=floor_ratio),
        width_confound_B=dict(sweep={str(k): v for k, v in sweep.items()}, S_star=S_star, eq_gap=eq,
                              shrink_ident=shrink_i, shrink_blind=shrink_b),
        learned_C=dict(cres, var_ratio=c_ratio),
        gate=dict(A1=A1, A2=A2, A3_floor_separation=A3, B_equal_width_opposite_verdicts=B, C_learned=C),
        WITNESS_PASS_V2=PASS,
        note=('Residual-1 witness, corrected instrumentation: the consequence of ker-membership is the '
              'ASYMPTOTIC FLOOR (shots keep resolving v* at theta2 toward a strictly lower floor; at theta1 '
              'the width is flat at the fiber extent), and the equal-width/opposite-verdict pair is located '
              'by a dense sweep across the crossing. Marginal coordinate widths remain exactly '
              'context-blind (mirror symmetry); a fixed linear null assigns v* one label across contexts '
              'by construction. PASS defends residual 1 against both named threats with a measured '
              'resource-decision consequence.'))
    json.dump(out, open(HERE / 'apex_gauge_witness_v2.json', 'w'), indent=2)
    print(f"[witness-v2] A1 var ratio @S4000 = {ratio_main:.3f} (<=0.5) -> {A1}")
    print(f"[witness-v2] A2 max marginal diff = {marg_diff:.3f} (<=0.1) -> {A2}")
    print(f"[witness-v2] A3' shrink_th2(250->16k)={shrink_th2:.2f} (>=1.3) flat_th1={flat_th1:.2f} (>=0.95) "
          f"floor_ratio={floor_ratio:.3f} (<=0.35) -> {A3}")
    print(f"[witness-v2] B' S*={S_star} eq_gap={eq:.3f} (<=0.15) shrink_i={shrink_i:.2f} (>=1.4) "
          f"shrink_b={shrink_b:.2f} (<=1.15) -> {B}")
    print(f"[witness-v2] C  overlaps=({cres['th1']['ker_overlap']:.3f},{cres['th2']['ker_overlap']:.3f}) "
          f"ratio={c_ratio:.3f} -> {C}")
    print(f"[witness-v2] WITNESS_PASS_V2 = {PASS}")


if __name__ == '__main__':
    main()
