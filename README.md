# APEX — Computing Answerability, Not Answers: code + sealed receipts

Companion artifacts for the paper **"Computing Answerability, Not Answers: A Runtime-Sound Type
Calculus for What Records Can and Cannot Determine"** (Jaewon Choi, 2026 — `paper.pdf`).

Every experimental claim in the paper is backed by a committed JSON receipt produced by a
predeclared, sealed self-test. This repository contains the engine, every benchmark script cited in
the paper's Reproducibility appendix, and the receipts exactly as produced (including the honest
negatives and the diagnostic histories documented in each script's docstring).

## Layout

- `paper.pdf` — the paper.
- `iris/` — engine + benchmarks + receipts:
  - Engine: `apex_certify_engine.py`, `apex_certify_types.py`, `apex_fiber_posterior.py`,
    `apex_effective_fisher.py`, `apex_global_twin_search.py`, `apex_depth_planner.py`;
    system-level routing: `claim_router.py`, `apex_iris_backbone.py`.
  - Sealed benchmarks (each `*.py` writes its `*.json` receipt; run e.g.
    `python apex_certify_acceptance.py`): R1/R1.1/R2/R3 acceptance, decision-cost benchmarks,
    gluing-obstruction witness, gauge witness (`apex_gauge_witness*.py`), amortized law-generator
    (`apex_e2c_amortized_lawgen.py`), deployment episode (`apex_backbone_task_demo.py`), and the
    falsifiers (`apex_equal_info_falsifier.py`, `apex_abstention_falsifier.py`).
  - `APEX_README.md` — the full evidence ladder and per-file index, including the critic audits.

## Discipline

Sealed gates are predeclared (thresholds pinned on a disjoint diagnostic seed where applicable),
run once, and reported as-is — failed gates and walked-back claims remain in the record
(see `APEX_README.md` and the receipts' `verdict` strings). Environment: Python ≥ 3.9 with
PyTorch ≥ 2.6 (CPU sufficient unless a receipt notes GPU); R3/prevalence scripts download public
Gemma Scope artifacts from Hugging Face.

## License

Code: MIT. Paper text and receipts: CC BY 4.0.
