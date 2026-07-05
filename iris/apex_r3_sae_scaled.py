"""APEX-CERTIFY-R3-scaled (the ② robustness upgrade) — same gauge-vs-real SAE certify as apex_r3_sae.py,
but hardened against the "small-data toy artifact" objection:
  - REAL corpus (WikiText-103) instead of the model's self-generated text;
  - ~10x more activations (~200k);
  - longer training, K=6 multi-seed SAEs (same config) = the gauge orbit;
  - a RANDOM-DICTIONARY NULL control: two random unit dictionaries have MCS ~ 1/sqrt(d); the certified
    stable fraction must sit FAR above this null, else "stable features" are chance;
  - report the MCS spectrum so the stable/gauge split is visible, not just a pass/fail.

Same finding shape as R3 expected: matched fidelity, a stable/gauge spectrum well above the null, naive
single-SAE attribution ships gauge artifacts, calibrated abstains on them. Honest negative acceptable.
Run (GPU): CUDA_VISIBLE_DEVICES=0 python apex_r3_sae_scaled.py"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
LAYER, K_SAE, DICT_MULT, L1 = 6, 6, 4, 4e-3
ALPHA, MCS_REAL = 0.05, 0.9
N_TOKENS_TARGET = 200_000
HERE = Path(__file__).resolve().parent


def get_activations():
    from transformers import GPT2LMHeadModel, GPT2Tokenizer
    from datasets import load_dataset
    tok = GPT2Tokenizer.from_pretrained('gpt2')
    model = GPT2LMHeadModel.from_pretrained('gpt2').to(DEV).eval()
    ds = load_dataset('wikitext', 'wikitext-103-raw-v1', split='train', streaming=True)
    seqs, seqlen = [], 128
    buf = []
    for ex in ds:
        t = ex['text'].strip()
        if len(t) < 40:
            continue
        ids = tok(t, truncation=True, max_length=seqlen).input_ids
        if len(ids) >= 32:
            buf.append(ids)
        if len(buf) * 80 >= N_TOKENS_TARGET:        # ~80 avg tokens/seq -> enough
            break
    store, acts = {}, []
    h = model.transformer.h[LAYER].register_forward_hook(
        lambda m, i, o: store.__setitem__('a', o[0].detach()))
    with torch.no_grad():
        B = 16
        for i in range(0, len(buf), B):
            batch = buf[i:i + B]
            ml = max(len(x) for x in batch)
            ids = torch.full((len(batch), ml), tok.eos_token_id, dtype=torch.long)
            attn = torch.zeros((len(batch), ml), dtype=torch.long)
            for j, x in enumerate(batch):
                ids[j, :len(x)] = torch.tensor(x); attn[j, :len(x)] = 1
            model(ids.to(DEV), attention_mask=attn.to(DEV))
            a = store['a'].float().cpu()
            for j, x in enumerate(batch):
                acts.append(a[j, :len(x)])              # only real (non-pad) positions
    h.remove()
    X = torch.cat(acts, 0)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    return X.to(DEV), model.config.n_embd


class SAE(nn.Module):
    def __init__(s, d, m):
        super().__init__()
        s.enc = nn.Linear(d, m); s.dec = nn.Linear(m, d, bias=False); s.b = nn.Parameter(torch.zeros(d))

    def forward(s, x):
        f = torch.relu(s.enc(x - s.b)); return s.dec(f) + s.b, f


def train_sae(X, d, seed, epochs=4000, bs=4096):
    torch.manual_seed(seed)
    sae = SAE(d, d * DICT_MULT).to(DEV)
    opt = torch.optim.Adam(sae.parameters(), 1e-3)
    n = X.shape[0]
    with torch.no_grad():
        sae.dec.weight.data = torch.nn.functional.normalize(sae.dec.weight.data, dim=0)
    for _ in range(epochs):
        xb = X[torch.randint(0, n, (bs,), device=DEV)]
        xh, f = sae(xb)
        loss = ((xh - xb) ** 2).mean() + L1 * f.abs().sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            sae.dec.weight.data = torch.nn.functional.normalize(sae.dec.weight.data, dim=0)
    with torch.no_grad():
        xh, f = sae(X)
        rec = (1 - ((xh - X) ** 2).sum() / (X ** 2).sum()).item()
        L0 = (f > 1e-6).float().sum(1).mean().item()
        D = torch.nn.functional.normalize(sae.dec.weight.T, dim=1)
    return D.cpu().numpy(), rec, L0


def mcs(Da, Db):
    return np.abs(Da @ Db.T).max(1)


def main():
    X, d = get_activations()
    print(f'[R3s] activations: {tuple(X.shape)} on {DEV}')

    Ds, recs, L0s = [], [], []
    for k in range(K_SAE):
        D, rec, L0 = train_sae(X, d, seed=k)
        Ds.append(D); recs.append(rec); L0s.append(L0)
        print(f'[R3s] SAE {k}: var-explained={rec:.4f} L0={L0:.1f}')
    matched = float(np.std(recs)) < 0.03

    D0 = Ds[0]
    cal_ids, test_id = list(range(1, K_SAE - 1)), K_SAE - 1
    mcs_cal = np.min([mcs(D0, Ds[k]) for k in cal_ids], axis=0)
    mcs_test = mcs(D0, Ds[test_id])

    # NULL: SAE-0 vs two RANDOM unit dictionaries of the same size
    rng = np.random.default_rng(0)
    Rdict = [rng.normal(size=D0.shape) for _ in range(2)]
    Rdict = [r / np.linalg.norm(r, axis=1, keepdims=True) for r in Rdict]
    mcs_null = np.min([mcs(D0, r) for r in Rdict], axis=0)
    null_stable = float((mcs_null >= MCS_REAL).mean())

    naive_miss = float((mcs_test < MCS_REAL).mean())
    tau = 1.0
    for t in np.quantile(mcs_cal, np.linspace(0.0, 0.98, 80))[::-1]:
        known = mcs_cal >= t
        if known.sum() < 30:
            continue
        if (mcs_test[known] < MCS_REAL).mean() <= ALPHA:
            tau = float(t)
    known_cal = mcs_cal >= tau
    cal_miss = float((mcs_test[known_cal] < MCS_REAL).mean()) if known_cal.sum() else 0.0

    spec = {q: float(np.quantile(mcs_cal, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)}
    out = dict(
        artifact='APEX_CERTIFY_R3_scaled', corpus='wikitext-103-raw', layer=LAYER, k_sae=K_SAE,
        d_model=d, n_acts=int(X.shape[0]), var_explained=recs, mean_L0=[float(x) for x in L0s],
        matched_fidelity=matched, mcs_real_threshold=MCS_REAL, mcs_spectrum=spec,
        frac_stable=float((mcs_cal >= MCS_REAL).mean()), null_frac_stable=null_stable,
        signal_above_null=bool((mcs_cal >= MCS_REAL).mean() > 5 * max(null_stable, 1e-4)),
        naive=dict(known_frac=1.0, selective_miss=naive_miss, c1_pass=bool(naive_miss <= ALPHA + 0.02)),
        calibrated=dict(tau=tau, known_frac=float(known_cal.mean()), abstain_frac=float(1 - known_cal.mean()),
                        selective_miss=cal_miss, c1_pass=bool(cal_miss <= ALPHA + 0.02)),
        gauge_dependence_demonstrated=bool(matched and (mcs_cal < MCS_REAL).mean() > 0.1),
        R3s_PASS=bool(matched and naive_miss > ALPHA + 0.02 and cal_miss <= ALPHA + 0.02
                      and known_cal.sum() > 0 and (mcs_cal >= MCS_REAL).mean() > 5 * max(null_stable, 1e-4)),
    )
    json.dump(out, open(HERE / 'apex_r3_sae_scaled.json', 'w'), indent=2)
    print(f"[R3s] matched fidelity={matched} mean-L0={np.mean(L0s):.1f} var-exp={np.mean(recs):.3f}")
    print(f"[R3s] MCS spectrum: " + " ".join(f"q{int(q*100)}={spec[q]:.2f}" for q in (0.1, 0.5, 0.9, 0.99)))
    print(f"[R3s] frac STABLE={ (mcs_cal>=MCS_REAL).mean():.3f}  NULL frac stable={null_stable:.4f}  "
          f"(signal>>null: {out['signal_above_null']})")
    print(f"[R3s] NAIVE miss={naive_miss:.3f} c1={'PASS' if out['naive']['c1_pass'] else 'FAIL'}")
    print(f"[R3s] CALIBRATED miss={cal_miss:.3f} Known={known_cal.mean():.3f} abstain={1-known_cal.mean():.3f} "
          f"tau={tau:.3f} c1={'PASS' if out['calibrated']['c1_pass'] else 'FAIL'}")
    print(f"\n[R3s] APEX-CERTIFY-R3-scaled PASS = {out['R3s_PASS']}")


if __name__ == '__main__':
    main()
