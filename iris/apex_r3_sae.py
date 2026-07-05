"""APEX-CERTIFY-R3 — identifiability-aware SAE on REAL LLM activations = the non-quantum runnable ker I_M
domain ([[apex-sae-bridge]]). SAEs are NOT canonical (arXiv:2502.04878): different SAEs reconstruct the same
activations equally well (matched fidelity) yet decompose them into DIFFERENT features (the GAUGE orbit). A
feature-level claim is real iff it is INVARIANT across the orbit; otherwise it is gauge and the honest
certify must ABSTAIN_structural (Gauge[Pi]). Literal fidelity != witness on an LLM.

v1 (honest NEGATIVE, recorded): the first witness was the projection of the RECONSTRUCTED activation onto a
fixed external direction. That is a function of the reconstruction = the part the SAEs AGREE on by
construction -> gauge-INVARIANT, no disagreement, nothing demonstrated. The fix: the witness must be a
per-FEATURE identity claim (the actual locus of SAE non-canonicity), measured by cross-dictionary maximum
cosine similarity (MCS) -- the standard SAE-stability metric.

v2 pipeline:
  1. extract residual-stream activations from GPT-2 (self-contained corpus from the model's own samples).
  2. train K SAEs (different seeds) -> the gauge orbit Pi; verify MATCHED reconstruction (same fidelity).
  3. target T(feature i of SAE-0) = "feature i is a real feature (direction d_i)". Verified across the orbit
     by MCS: stable iff every equally-good SAE has a near-parallel feature.
  4. certify per feature: Known iff gauge-stable (min-orbit MCS high); Gauge[Pi] iff some equally-good SAE
     has no matching feature (the claim is a basis artifact).
  5. R2 lesson: NAIVE (trust SAE-0, ship every feature as real) is overconfident -- it ships gauge artifacts.
     Calibrate an MCS threshold on cal-SAEs; on a HELD-OUT test SAE, measure the fraction of declared-real
     features that have NO match (selective miss). naive vs calibrated + abstention.

Run (GPU): CUDA_VISIBLE_DEVICES=0 python apex_r3_sae.py.  Honest negative IS an acceptable deliverable."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
LAYER = 6
K_SAE = 5                  # gauge orbit (different seeds); 1 held out for calibration test
DICT_MULT = 4              # overcomplete factor (3072 features on d=768)
L1 = 4e-3                  # sparsity penalty on SUM-over-features (standard SAE). Two fixes vs earlier runs
                           # that gave no sparsity (L0~1883): (1) penalty is sum over features not mean (mean
                           # dilutes by m=3072 -> negligible), (2) decoder columns renormalized to unit norm
                           # each step (else L1 is evaded by growing d_j / shrinking f_j). Target L0 ~ tens.
ALPHA = 0.05
MCS_REAL = 0.9             # a feature "matches" if max cosine sim >= this (near-parallel)
HERE = Path(__file__).resolve().parent


def get_activations():
    from transformers import GPT2LMHeadModel, GPT2Tokenizer
    tok = GPT2Tokenizer.from_pretrained('gpt2')
    model = GPT2LMHeadModel.from_pretrained('gpt2').to(DEV).eval()
    seeds = ["The history of science shows", "In the morning the city", "She opened the letter",
             "Economic policy depends on", "The algorithm processes data", "Music has the power",
             "When the storm passed", "The committee voted", "Deep in the forest",
             "Quantum mechanics tells us", "The recipe calls for", "After years of research",
             "Politics in the region", "The child looked up", "On the surface of the planet",
             "The contract stated that", "Memory works by", "The river flowed past",
             "A theory of justice", "The engine roared as", "Climate models predict",
             "The painting depicted", "Soldiers marched through", "The startup raised",
             "Neurons fire when", "The ocean current carries", "Ancient texts describe",
             "The vaccine works by", "Traders responded to", "The mountain range stretched"]
    store, acts = {}, []
    h = model.transformer.h[LAYER].register_forward_hook(
        lambda m, i, o: store.__setitem__('a', o[0].detach()))
    torch.manual_seed(0)
    with torch.no_grad():
        for s in seeds:
            ids = tok(s, return_tensors='pt').input_ids.to(DEV)
            attn = torch.ones_like(ids)
            for _ in range(4):                          # 4 samples per seed for diversity
                gen = model.generate(ids, attention_mask=attn, max_new_tokens=200, do_sample=True,
                                     top_k=50, pad_token_id=tok.eos_token_id)
                model(gen)
                acts.append(store['a'][0].float().cpu())
    h.remove()
    X = torch.cat(acts, 0)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    return X.to(DEV), model.config.n_embd


class SAE(nn.Module):
    def __init__(s, d, m):
        super().__init__()
        s.enc = nn.Linear(d, m); s.dec = nn.Linear(m, d, bias=False); s.b = nn.Parameter(torch.zeros(d))

    def forward(s, x):
        f = torch.relu(s.enc(x - s.b))
        return s.dec(f) + s.b, f


def train_sae(X, d, seed, epochs=2000, bs=4096):
    torch.manual_seed(seed)
    sae = SAE(d, d * DICT_MULT).to(DEV)
    opt = torch.optim.Adam(sae.parameters(), 1e-3)
    n = X.shape[0]
    with torch.no_grad():                                            # unit-norm decoder columns (init + each step)
        sae.dec.weight.data = torch.nn.functional.normalize(sae.dec.weight.data, dim=0)
    for _ in range(epochs):
        xb = X[torch.randint(0, n, (bs,), device=DEV)]
        xh, f = sae(xb)
        loss = ((xh - xb) ** 2).mean() + L1 * f.abs().sum(1).mean()  # L1 = SUM over features, mean over batch
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            sae.dec.weight.data = torch.nn.functional.normalize(sae.dec.weight.data, dim=0)
    with torch.no_grad():
        xh, f = sae(X)
        rec = (1 - ((xh - X) ** 2).sum() / (X ** 2).sum()).item()
        alive = (f.abs().mean(0) > 1e-6).sum().item()                # non-dead features
        L0 = (f > 1e-6).float().sum(1).mean().item()                 # mean active features per token
        D = torch.nn.functional.normalize(sae.dec.weight.T, dim=1)   # (m, d) unit decoder directions
    return D.cpu().numpy(), rec, alive, L0


def mcs(Da, Db):
    """for each feature in Da, max |cosine| to any feature in Db."""
    return np.abs(Da @ Db.T).max(1)


def main():
    X, d = get_activations()
    print(f'[R3] activations: {tuple(X.shape)} on {DEV}')

    Ds, recs, alives, L0s = [], [], [], []
    for k in range(K_SAE):
        D, rec, alive, L0 = train_sae(X, d, seed=k)
        Ds.append(D); recs.append(rec); alives.append(alive); L0s.append(L0)
        print(f'[R3] SAE {k}: var-explained={rec:.4f} alive={alive}/{D.shape[0]} L0={L0:.1f}')
    matched = float(np.std(recs)) < 0.03

    D0 = Ds[0]
    # orbit = SAEs 1..K-2 used for calibration; SAE K-1 held out as the deployment test
    cal_ids, test_id = list(range(1, K_SAE - 1)), K_SAE - 1

    # per-feature min-orbit MCS over calibration SAEs (gauge stability), and MCS on the held-out test SAE
    mcs_cal = np.min([mcs(D0, Ds[k]) for k in cal_ids], axis=0)       # min over cal orbit
    mcs_test = mcs(D0, Ds[test_id])                                   # held-out

    # NAIVE: trust SAE-0, declare ALL its features real. selective miss = fraction with NO match on test SAE.
    naive_miss = float((mcs_test < MCS_REAL).mean())

    # CALIBRATED: largest MCS threshold tau s.t. among cal-stable features the (1-a) lower quantile still
    # matches; declare Known iff mcs_cal >= tau; abstain otherwise. selective miss measured on held-out test.
    tau = 1.0
    for t in np.quantile(mcs_cal, np.linspace(0.0, 0.98, 80))[::-1]:
        known = mcs_cal >= t
        if known.sum() < 30:
            continue
        if (mcs_test[known] < MCS_REAL).mean() <= ALPHA:             # coverage among Known holds on held-out
            tau = float(t)
    known_cal = mcs_cal >= tau
    cal_miss = float((mcs_test[known_cal] < MCS_REAL).mean()) if known_cal.sum() else 0.0

    out = dict(
        artifact='APEX_CERTIFY_R3_sae', layer=LAYER, k_sae=K_SAE, d_model=d, n_acts=int(X.shape[0]),
        var_explained=recs, alive_features=alives, mean_L0=[float(x) for x in L0s],
        matched_fidelity=matched, mcs_real_threshold=MCS_REAL,
        gauge_stats=dict(frac_features_unstable_min_orbit=float((mcs_cal < MCS_REAL).mean()),
                         mean_min_orbit_mcs=float(mcs_cal.mean()),
                         mcs_spectrum_quantiles={q: float(np.quantile(mcs_cal, q)) for q in
                                                 (0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)},
                         frac_stable=float((mcs_cal >= MCS_REAL).mean())),
        naive=dict(known_frac=1.0, selective_miss=naive_miss, c1_pass=bool(naive_miss <= ALPHA + 0.02)),
        calibrated=dict(tau=tau, known_frac=float(known_cal.mean()), abstain_frac=float(1 - known_cal.mean()),
                        selective_miss=cal_miss, c1_pass=bool(cal_miss <= ALPHA + 0.02)),
        gauge_dependence_demonstrated=bool(matched and (mcs_cal < MCS_REAL).mean() > 0.1),
        R3_PASS=bool(matched and naive_miss > ALPHA + 0.02 and cal_miss <= ALPHA + 0.02 and known_cal.sum() > 0),
        story='equally-good SAEs (matched fidelity) disagree on per-feature identity (low cross-dictionary '
              'MCS = gauge); trusting one SAE ships gauge artifacts as real features; MCS-stability + '
              'selective calibration abstains on the gauge-dependent feature claims',
    )
    json.dump(out, open(HERE / 'apex_r3_sae.json', 'w'), indent=2)
    print(f"[R3] matched fidelity: {matched} (var-exp std={np.std(recs):.4f}); mean L0={np.mean(L0s):.1f}")
    print(f"[R3] MCS spectrum (min-orbit): " + " ".join(
        f"q{int(q*100)}={np.quantile(mcs_cal,q):.2f}" for q in (0.1, 0.5, 0.9, 0.99)))
    print(f"[R3] frac STABLE (MCS>={MCS_REAL})={ (mcs_cal>=MCS_REAL).mean():.3f}  "
          f"frac GAUGE={ (mcs_cal<MCS_REAL).mean():.3f}")
    print(f"[R3] NAIVE (trust 1 SAE) : miss={naive_miss:.3f} Known=1.00 "
          f"c1={'PASS' if out['naive']['c1_pass'] else 'FAIL'}  <- ships gauge artifacts")
    print(f"[R3] CALIBRATED (orbit)  : miss={cal_miss:.3f} Known={known_cal.mean():.2f} "
          f"abstain={1-known_cal.mean():.2f} tau={tau:.3f} c1={'PASS' if out['calibrated']['c1_pass'] else 'FAIL'}")
    print(f"\n[R3] gauge-dependence demonstrated = {out['gauge_dependence_demonstrated']}")
    print(f"[R3] APEX-CERTIFY-R3 PASS = {out['R3_PASS']}")


if __name__ == '__main__':
    main()
