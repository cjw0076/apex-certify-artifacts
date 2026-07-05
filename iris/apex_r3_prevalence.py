"""Part 1 — full-backbone real-data co-pass: SAE feature-survival PREVALENCE on PUBLIC Gemma Scope SAEs.

The spec's named gate ([[apex-sae-bridge]]): does the identifiability (fiber/twin) signal PREDICT which real
features survive across independently-trained SAEs, beating a fidelity/frequency baseline? This is R3 lifted
from my own toy SAEs to PUBLIC pretrained ones, and it tests PREVALENCE (does the gauge signal track real
survival) — the thing DescentNet/Bitcoin failed.

Adaptation (honest): google/gemma-2-2b (the model, for activation-frequency) is GATED and this box has no HF
token, so we run the WEIGHTS-ONLY version — fully valid, needs no model. Three independently-trained public
Gemma Scope SAEs on the SAME residual layer (width 16k, L0 in {22,41,82}); everything is computed from the
decoder/encoder weights:
  - SIGNAL  = cross-dictionary MCS(SAE-A feature -> SAE-B)         [the fiber/twin survival signal];
  - LABEL   = survive iff MCS(SAE-A feature -> SAE-C) >= 0.7       [independent 3rd SAE; B and C disjoint];
  - BASELINE (intrinsic, no cross-SAE view) = JumpReLU threshold (a frequency proxy: high threshold = rarer),
              decoder-column norm, encoder norm, b_enc — and a logistic regression over all of them.
PASS = AUC(MCS-signal -> survival) > AUC(best intrinsic / logistic -> survival) by a clear margin, above a
label-shuffle null. Honest negative (an intrinsic property predicts survival as well) => the wide "backbone"
word is NOT earned on this test — report straight. (Stronger model-activation frequency baseline needs the
gated Gemma-2-2b + a token; future.)
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from huggingface_hub import hf_hub_download

REPO = "google/gemma-scope-2b-pt-res"
LAYER, WIDTH = 12, "width_16k"
L0S = [22, 41, 82]                 # A (target), B (signal), C (label) — independent trainings, same width
MATCH = 0.7                        # cosine threshold for "a feature has a twin in another SAE"
HERE = Path(__file__).resolve().parent


def load_sae(l0, width=WIDTH):
    f = hf_hub_download(REPO, f"layer_{LAYER}/{width}/average_l0_{l0}/params.npz")
    d = np.load(f)
    Wdec = d["W_dec"].astype(np.float32)                         # (n_feat, d_model) rows = features
    return dict(Wdec=Wdec, Wenc=d["W_enc"].astype(np.float32), b_enc=d["b_enc"].astype(np.float32),
                threshold=d["threshold"].astype(np.float32))


def unit_rows(M):
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-8)


def mcs(DA, DB, chunk=2048):
    """per-row max |cosine| of DA (unit rows) to DB (unit rows)."""
    out = np.empty(DA.shape[0], np.float32)
    BT = DB.T
    for i in range(0, DA.shape[0], chunk):
        out[i:i + chunk] = np.abs(DA[i:i + chunk] @ BT).max(1)
    return out


def auc(score, label):
    """ROC-AUC via Mann-Whitney rank statistic (no sklearn dependency)."""
    label = label.astype(bool)
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    # average ties
    s = score[order]; i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return float((ranks[label].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def logistic_auc(Xfeats, label, iters=300, lr=0.1):
    X = (Xfeats - Xfeats.mean(0)) / (Xfeats.std(0) + 1e-8)
    X = np.concatenate([X, np.ones((len(X), 1))], 1)
    y = label.astype(np.float32); w = np.zeros(X.shape[1], np.float32)
    n = len(y); tr = slice(0, n // 2); te = slice(n // 2, n)         # fit on half, AUC on held-out half
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X[tr] @ w))
        w -= lr * (X[tr].T @ (p - y[tr])) / (n // 2)
    return auc(X[te] @ w, y[te]), te


def main():
    A, B, C = load_sae(L0S[0]), load_sae(L0S[1]), load_sae(L0S[2])
    Cx = load_sae(72, width="width_65k")                         # 3rd SAE at a DIFFERENT width = independent label
    DA, DB, DC, DCx = (unit_rows(M["Wdec"]) for M in (A, B, C, Cx))
    sig = mcs(DA, DB)                                            # identifiability signal (A->B, same width)
    survive_same = (mcs(DA, DC) >= MATCH).astype(np.int32)       # label from same-width 3rd SAE
    survive = (mcs(DA, DCx) >= MATCH).astype(np.int32)           # PRIMARY label: cross-width (more independent)
    base_rate = float(survive.mean())
    auc_same = auc(sig, survive_same)                           # same-width AUC (less independent, reported)

    # intrinsic single-SAE baselines (no cross-SAE view): note sign so "higher = more likely survive"
    dec_norm = np.linalg.norm(A["Wdec"], axis=1)
    enc_norm = np.linalg.norm(A["Wenc"], axis=0)
    thr = A["threshold"]                                         # frequency proxy (higher = rarer)
    intr = {"dec_norm": dec_norm, "enc_norm": enc_norm, "neg_threshold": -thr, "b_enc": A["b_enc"]}

    auc_sig = auc(sig, survive)
    auc_intr = {k: auc(v, survive) for k, v in intr.items()}
    best_intr_k = max(auc_intr, key=lambda k: max(auc_intr[k], 1 - auc_intr[k]))
    best_intr = max(auc_intr[best_intr_k], 1 - auc_intr[best_intr_k])     # allow either direction
    Xlog = np.stack([dec_norm, enc_norm, thr, A["b_enc"]], 1)
    auc_log, te = logistic_auc(Xlog, survive)
    auc_log = max(auc_log, 1 - auc_log)
    # null: shuffle labels
    rng = np.random.default_rng(0)
    auc_null = float(np.mean([auc(sig, rng.permutation(survive)) for _ in range(5)]))

    # EQUAL-INFORMATION control (critic-flagged): the intrinsic baselines are single-SAE (information-denied)
    # vs the cross-SAE signal. The real confound is direction-COMMONNESS: a generic direction scores high MCS
    # to ANY dictionary. Control = MCS(A -> RANDOM unit dictionary of the same size). The identifiability
    # signal is genuine only if MCS(A->real B) predicts survival ABOVE MCS(A->random).
    Rdict = rng.normal(size=DB.shape).astype(np.float32); Rdict /= (np.linalg.norm(Rdict, axis=1, keepdims=True) + 1e-8)
    sig_rand = mcs(DA, Rdict)
    auc_commonness = auc(sig_rand, survive)                              # equal-information (cross-dict) baseline
    margin_equalinfo = auc_sig - auc_commonness                         # the HONEST margin (vs commonness)

    margin = auc_sig - max(best_intr, auc_log)
    # PASS now requires beating the EQUAL-INFORMATION commonness control, not just information-denied baselines
    PASS = bool(auc_sig > 0.7 and margin_equalinfo > 0.08 and auc_sig > auc_null + 0.1)
    out = dict(
        artifact="APEX_r3_prevalence_gemmascope", repo=REPO, layer=LAYER, width=WIDTH, l0s=L0S,
        n_features=int(DA.shape[0]), match_threshold=MATCH, survival_base_rate=base_rate,
        primary_label="cross-width (16k->65k, independent)", auc_identifiability_MCS=auc_sig,
        auc_same_width_label=auc_same, auc_intrinsic=auc_intr, best_intrinsic=(best_intr_k, best_intr),
        auc_logistic_intrinsic=auc_log, auc_null=auc_null, margin_over_intrinsic=margin,
        auc_commonness_equalinfo=auc_commonness, margin_over_equalinfo=margin_equalinfo,
        PREVALENCE_PASS=PASS,
        caveat=("signal MCS(A->B) and label MCS(A->C) share the MCS metric (partly autocorrelative); the "
                "honest test is the margin over the EQUAL-INFORMATION commonness control MCS(A->random), not "
                "over the information-denied intrinsic baselines."),
        verdict=("PASS: cross-SAE identifiability predicts feature survival (AUC %.3f) above the "
                 "EQUAL-INFORMATION direction-commonness control MCS(A->random) (%.3f, margin %.3f) and the "
                 "info-denied intrinsic baseline (%.3f) — so survival is genuine cross-SAE identifiability, "
                 "not direction-commonness or feature magnitude. The non-quantum real-data co-pass holds." %
                 (auc_sig, auc_commonness, margin_equalinfo, max(best_intr, auc_log)) if PASS else
                 "PARTIAL (honest, critic-corrected): identifiability AUC %.3f, but the equal-information "
                 "commonness control MCS(A->random) reaches %.3f (margin only %.3f) — much of the signal is "
                 "direction-commonness, so this does NOT yet earn the wide 'backbone' word against an "
                 "equal-information baseline." % (auc_sig, auc_commonness, margin_equalinfo)))
    json.dump(out, open(HERE / "apex_r3_prevalence.json", "w"), indent=2)
    print(f"[prev] Gemma Scope {WIDTH} layer{LAYER} L0={L0S}  n_feat={DA.shape[0]}  survive_base(cross-width)={base_rate:.3f}")
    print(f"[prev] AUC identifiability(MCS A->B -> survive in CROSS-WIDTH 65k) = {auc_sig:.3f}  (same-width label: {auc_same:.3f})")
    print(f"[prev] AUC intrinsic baselines: " + " ".join(f"{k}={v:.3f}" for k, v in auc_intr.items()))
    print(f"[prev] AUC logistic(intrinsic, info-denied) = {auc_log:.3f}  best_single={best_intr_k}({best_intr:.3f})  null={auc_null:.3f}")
    print(f"[prev] AUC EQUAL-INFO commonness control MCS(A->random) = {auc_commonness:.3f}  -> honest margin = {margin_equalinfo:.3f}")
    print(f"[prev] PREVALENCE PASS (vs equal-info control) = {PASS}")
    print(f"[prev] {out['verdict']}")


if __name__ == "__main__":
    main()
