# APEX — directory index & retrospective

> **What APEX is (converged conclusion, 2026-06-27).** APEX's durable, adversarially-validated contribution is
> a **substrate-general calibrated-identifiability contract**: a world-model with *aleatoric* uncertainty +
> selective abstention that **answers only what the records/fiber pin and abstains (with a certificate) on the
> gauge**. The quantum CPTP/coherence machinery (E1/E2, DQD) is a *motivating instance*, not the edge — it was
> matched on prediction by an equal-information MLP. The contract is the keystone, and it holds on four
> substrates: controlled → Leggett-Garg quantum → learned posterior → **real LLM/SAE**.
> Primary spec: [`docs/APEX_ARCHITECTURE_spec_v1_2026-06-26.md`](../../docs/APEX_ARCHITECTURE_spec_v1_2026-06-26.md).

## The evidence ladder (what is actually established)
| Result | File(s) | Verdict |
|---|---|---|
| **CERTIFY engine** — 6 typed verdicts, selective calibration, 7 regimes × 8 conditions | `apex_certify_*`, `apex_fiber_posterior`, `apex_effective_fisher`, `apex_global_twin_search`, `apex_depth_planner` | PASS |
| **R1.1** literal Leggett-Garg K3 world | `apex_qubit_world`, `apex_certify_qubit_acceptance` | PASS |
| **R2** learned posterior — make-or-break (naive overconfident under shift; calibration saves) | `apex_r2_learned` | PASS |
| **R3 / R3-scaled** identifiability-aware SAE on real GPT-2 (gauge vs real, null control) | `apex_r3_sae`, `apex_r3_sae_scaled` | PASS |
| **E1** modality-gated identifiability (sin²φ; purity bypass) | `e1_qubit_dephasing_kernel`, `e1c_*`, `e1_*` | PASS (paper-grade) |
| **E2** graph-Lindblad learner — beats CTMC iff coherence present AND modality-exposed | `e2_graph_lindblad_learner` | PASS |
| **E2-B** amortized contract — heteroscedastic σ̂ = fiber diameter, calibrated on gauge | `apex_e2b_amortized_contract` | PASS |
| **Falsifier 1** prediction is NOT a structure edge (equal-info MLP matches) | `apex_equal_info_falsifier` | honest negative |
| **Falsifier 2** naive ensemble overconfident on gauge; fiber/twin needed | `apex_abstention_falsifier` | honest negative |
| **Part 1** SAE-survival prevalence on PUBLIC Gemma Scope — identifiability beats frequency (AUC 0.74 vs 0.63) | `apex_r3_prevalence` | PASS |
| **Part 2** cross-size OOF (3-node→4-node) — gauge calibration transfers, degrades | `apex_e2b_oof` | PASS w/ degradation — **corrected by Part 2b** |
| **Part 2b** multi-size OOF (N=4,5,6) + per-size 40-world conformal recalibration | `apex_e2b_oof_multisize` | **honest negative**: raw gauge calib DECAYS with size (0.82/0.46/0.28) — the N=4-only "raw transfer" was NOT size-general; recalibration repairs both blocks to ~1.0 (coverage in-band 5/6 cells, N=4 gauge 0.83 just under 0.85). Contract is size-general only WITH a small deployment calib slice |
| **Bridge** CERTIFY→IRIS claim-router integration — 7 regimes route to predeclared IRIS verdicts; backbone 0 false claims vs naive 5 value + 1 structural; S0 calibration survives the bridge | `apex_iris_backbone` | PASS (B1·B2·B3) |
| **Integrated model v2** — amortized (θ̂, Σ̂) net gated by efficiency vs an EXACT grid-Bayes reference: net RMSE 0.1497 vs Bayes 0.1494 (eff 1.003 ≤ 1.15); blind/ident ratio 224, ker-overlap 1.000. Diagnosis: v1's absolute gate (≤0.15) WAS attainable but with ~0.4% margin over the Bayes floor — v1 (0.1998, CONFIRM=False, stands as recorded) was training-limited, not structural | `apex_model_v2` | CONFIRM_V2 |
| **Residual-1 gauge witness** — the non-factorization witness defending "gauge-aligned calibrated abstention" against Min et al. 2026 (marginal-width) and Guo–Deng–Grover 2605.15050 (fixed linear null): ker I_M rotates 60° between mirror contexts; coordinate marginals exactly context-blind (0.1%) while directional ratio 0.29; equal-width pair (gap 1.6%) splits 1.95× vs 0.98× under 4× shots; learned Σ̂ tracks the rotating null from records (0.992/0.988). v1 composite FAIL (two threshold-design errors, A1/A2/C true) stands recorded; v2 re-specified the consequence invariants (floor separation, dense crossing), sealed seed 2 | `apex_gauge_witness`, `apex_gauge_witness_v2` | v1 FAIL (as-is) → **v2 WITNESS_PASS** |
| **Backbone task demo** — the integrated stack PERFORMING a deployment task (law-claiming under a measurement budget, decision-cost lens): E2-C certificate → slice-calibrated selective thresholds (residual-5 machinery) → real IRIS `route_claim` as the policy, expected-value intervention purchases. Sealed seed 2: **cost 2.53 vs naive 8.36 vs spend-all 5.60** (3.3×/2.2×), false claims 0.024, buys perfectly targeted (orient 1.00 / presence 0.00); the calibrated system itself concluded "orientation is unclaimable from population records" (matching the proven gauge) and "DFT resolves orientation (q=0.78) but not rates (q=0.01)". Diagnostic history (4 iterations, preserved): average calibration ≠ selective risk; Φ-saturation; cost structures that make dishonesty free; per-coordinate vs joint-orbit granularity | `apex_backbone_task_demo` | **TASK_PASS** (T1–T4) |
| **E2-C amortized FULL-TUPLE law-generator** (residual 3, the "closing window") — one net emits (H couplings, jump rates, ρ0 amplitudes) for held-out graph-Lindblad systems in-context, with a per-parameter certificate. Exact conjugation gauge (H,Imψ)→(−H,−Imψ) under population-only records (twin gap 0.00e+00): flip statistic 0.51 (chance) pop / 0.07 (resolved) rot; recovery informative on every block AND at the equal-info limit (H 0.73/rates 0.84/ψ 0.66 vs MLP 0.69/0.84/0.68 — the record budget, not the model, binds); calibration 12/12 cells; Zeno-regime kill (γ=100) returns flip to 0.50, ratio 1.00. Mechanism finds en route: early rotated snapshots observe ρ0 coherence at any dephasing rate; H regenerates coherence ~c·Δp/γ. Scope: N=3, this record budget; accuracy is information-limited — the certificate is the deliverable | `apex_e2c_amortized_lawgen` | **E2C_PASS** (sealed seed 2; gates pinned from seed-1 diagnostics) |
| **Attention reduction** softmax = branch-free limit of a coherent-state instrument | `apex_attention_coherent_state_reduction` | exact |

## Pillars (file → one-line → status)
**A. CERTIFY engine** — records-only decision pipeline (fiber → blind Fisher → twin diameter → probe → gate).
`apex_certify_engine` (core), `apex_certify_types` (6 verdicts), `apex_fiber_posterior` (step1),
`apex_effective_fisher` (step2), `apex_global_twin_search` (step3), `apex_depth_planner` (step4),
`apex_certify_acceptance` (7-regime seal), `apex_certify_qubit_acceptance` (literal qubit),
`apex_mandatory_abstention` (ker I_M ⇒ abstain), `apex_premise_check`. **Load-bearing core.**

**B. World substrates** — `apex_world` (linear-Gaussian), `apex_qubit_world` (K3/NSIT), `apex_twin_world`,
`apex_r2_learned`, `apex_r3_sae`, `apex_r3_sae_scaled`. **Load-bearing (the substrate ladder).**

**C. Quantum back-action / DQD** — `apex_dqd_toy` (Mermin), `apex_backaction_lgi` (K3), `apex_backaction_nonoracular`,
`apex_process_tensor_witness`, `apex_pt_representation_truncation`, `apex_lpdo_capacity`, `apex_nonoracular`,
`apex_backbone_multiqubit`. **Motivating instance — NOT the performance edge (see Falsifier 1).**

**D. E1 modality-identifiability** — `e1_qubit_dephasing_kernel`, `e1_commutant_angle_kernel`, `e1_spectrum_learn`,
`e1_nqubit_neural_vehicle`, `e1_nqubit_manifold_collapse`, `e1_zerotime_commutant_probe`, `e1_germ_theorem_verify`,
`e1c_basis_alignment_fim`, `e1c_instantaneous_gate`. **Load-bearing (why coherence is identifiability-relevant).**

**E. E2 / E2-B graph-Lindblad** — `e2_graph_lindblad_learner`, `apex_equal_info_falsifier`,
`apex_abstention_falsifier`, `apex_e2b_amortized_contract`, `apex_e2b_oof`. **Load-bearing (the contract, amortized).**

**F. Keystone / theory** (largest; classify per converged conclusion) — see the critic-audit tags appended below.
`apex_keystone_sync/_thmC/_verify`, `apex_theorems_AEF`, `apex_sheaf_obstruction`, `apex_ifg_kernel/_mixed`,
`ifg_calculus` (FROZEN), `apex_ir`, `apex_attention_coherent_state_reduction`, `apex_causal_depth`,
`apex_depth_scaling`, `ifg_control_depth`, `ifg_d1_value`, `ifg_d1r_posegraph`, `ifg_active_agent`.

**G. Integration** — `apex_model` (integrated scalar-qubit model; **v1 sealed gate CONFIRM=False** — G_generation
RMSE 0.1998 > 0.15 while A1/A2 abstention passed; verdict stands as recorded), `apex_model_v2` (gate repair with
an EXACT grid-Bayes reference: efficiency gate G′ = net ≤ 1.15× Bayes, settles whether v1's absolute gate was
structurally attainable), `apex_iris_backbone` (**the spec-v1 stack's missing layer-5→system integration**:
CERTIFY certificates route into the IRIS 5-verdict claim router; RobustAction honestly split ACT/law-ABSTAIN,
Obstruction → MUTATE_GRAMMAR — see DL-018), `apex_embodiment` (records-only learner).

**Experimental / utility (separate IRIS-NEXT phase trials, data builders):** `iris_next_0003_p23_*`,
`iris_next_0003_a3_*`, `iris_sprint1_amortized_modality`, `itf_dataset_build`, `p23_event_forward`(+test),
`tetration_backaction_lyapunov` (separate track).

## Reference docs
- `docs/APEX_ARCHITECTURE_spec_v1_2026-06-26.md` — **primary** (design conclusion, make-or-break, falsifiers).
- `docs/APEX_PRIOR_ART_grounding_2026-07-02.md` — **2026-07 literature grounding**: what is subsumed
  (calibrated SBI, slice recalibration, Lindblad-from-records, gauge certificates, non-gluing theory shift),
  the 5 surviving residuals + required witnesses, and correction directives for paper language.
- `docs/APEX_ARCHITECTURE_spec_2026-06-20.md` — v0 (per-component math detail).
- `docs/APEX_CERTIFY_R1_SPEC_2026-06-24.md` — engine contract (7 regimes, 8 conditions, certificate types).
- `docs/IFG_CALCULUS_2026-06-24.md` — formal type system (FROZEN).
- `docs/소통_APEX/2026-06-25_APEX_CERTIFY_result_R1-R2.md` — R1→R3 bundle + `..._PAPER_draft_apex_certify.md`.

## Running
Each `*.py` with a `__main__` is a self-contained sealed self-test printing a verdict + writing a JSON receipt.
Env: `/home/user/miniconda3/envs/prodet/bin/python` (cu128). Most are CPU; R3/prevalence use HF downloads.
```
python apex_certify_acceptance.py      # CERTIFY engine, 7 regimes
python apex_e2b_amortized_contract.py  # the contract (amortized, held-out systems)
python apex_r3_prevalence.py           # public Gemma Scope SAE prevalence co-pass
python apex_e2b_oof.py                 # cross-size generalization (single-step; see multisize)
python apex_e2b_oof_multisize.py       # multi-size OOF + per-size recalibration (Part 2b)
python apex_iris_backbone.py           # CERTIFY -> IRIS router bridge (the integration layer)
python apex_model_v2.py                # integrated model, efficiency-gated vs exact grid-Bayes (GPU)
```

## Critic audit (review-lane, 2026-06-27) — verdict REVISE → all findings ADDRESSED
An adversarial honesty/dead-code audit (separate lane, read-only) found the honesty *culture* good (negatives
shipped intact, no fabricated PASS) but flagged 4 MAJOR over-strong verdict strings + 1 MINOR tautology. All
fixed (no-launder):
1. **`apex_r3_prevalence` used an information-denied baseline** (the program's own equal-information trap) —
   FIXED: added the equal-information control MCS(A→random)=0.509 (chance); identifiability 0.743 beats it by
   0.235, so survival is genuine cross-SAE identifiability, not direction-commonness. (commit db879c0)
2. **`apex_e2b_amortized_contract` claimed "aleatoric uniquely beats epistemic"** — FIXED: the ensemble ALSO
   ranks the gauge ~4× (= the σ̂ ratio); its deficit is *uniform* under-dispersion (conformal-rescalable), not
   gauge-specific blindness. Verdict softened to "calibrated abstention out-of-the-box; conformal-rescaled
   ensemble is the open falsifier."
3. **Spec leaned on the n=1 abstention-falsifier twin** as positive evidence — FIXED: that file is INCONCLUSIVE
   (1/8 clean twins); spec leg 3 now rests on E2 alone, twin labeled inconclusive.
4. **`apex_e2b_oof` over-claimed "generalizes across size"** from a single +1-node step + hid the identifiable-
   target degradation — FIXED: verdict downgraded to "partial single-step (3→4) gauge-only transfer;
   identifiable σ/err=0.24 degrades; multi-size untested." (commit ed34fa7 + critic follow-up)
5. **`apex_certify_acceptance` cond6 was tautological** (n_random≡2·n_blind) — FIXED: relabeled by-construction
   /analytic (like c8), documented as a shot-count model, not an engine test.

**Pillar F — load-bearing (contract) vs exploratory/related-track:**
- *Load-bearing:* `apex_mandatory_abstention` (centerpiece theorem), `apex_certify_engine`, `apex_global_twin_search`,
  `apex_keystone_sync/_thmC/_verify`, `apex_theorems_AEF`, `apex_sheaf_obstruction`, `apex_ifg_kernel`,
  `apex_causal_depth`, `ifg_d1r_posegraph` (real pose-graph validation).
- *Exploratory / related-track:* `apex_ifg_mixed`, `ifg_calculus` + `apex_ir` (APEX-language track),
  `apex_attention_coherent_state_reduction` (supports the demoted quantum-stack narrative), `ifg_control_depth`,
  `ifg_d1_value`, `ifg_active_agent`, `apex_depth_scaling`, `apex_premise_check`.

**Dead / superseded (NON-destructive — founder confirms before any `archive/` move):**
- `iris_next_0003_p23_tide_fit.py` → superseded by `_v2` (v1 refuted); no importers. **Archive candidate.**
- `apex_r3_sae.py` → historical (honest-negative v1); live artifact is `apex_r3_sae_scaled.py`. Keep as record.
- `apex_backbone_multiqubit.py` → name implies scaling success but result is a *refuted* T1-scaling negative
   (honestly reported ABSTAIN_ONLY); index it as such, do not archive.
- `eff_fisher_coupling` → already removed (verified absent); no action.
- Duplicated `lind`/`evolve`/`rand_world` across E2 files → acceptable research copy-paste, not dead.

**Aleatoric vs ensemble — RESOLVED, DISTRIBUTION-DEPENDENT (`apex_e2b_conformal_ensemble.py` →
`apex_e2b_edge_vs_gauge.py` + control, 2026-06-27):** does the aleatoric σ̂ rank errors better than a deep
ensemble (a conformal-invariant question)? On one world family yes (~1.1×, 4-seed robust); on a second
(complete-graph) the sign FLIPS to ~0.85× — and a budget control rules out under-training. So the difference
is distribution-dependent (|effect| ≤ 15%, sign flips): **there is NO robust aleatoric-over-ensemble law; the
specific uncertainty mechanism is NOT load-bearing.** What IS durable is the CONTRACT (some calibrated
uncertainty + selective abstention), mechanism-agnostic. Critic scorecard: #1/#3/#4/#5 valid and rigor-adding;
**#2 substantially vindicated** (my brief re-strengthening was the over-claim, walked back).
