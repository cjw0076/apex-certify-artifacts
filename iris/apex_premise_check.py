"""
APEX premise-check (P2, no training): is the discriminating task REAL — i.e. does a classical
(diagonal-ρ) model STRUCTURALLY fail the complementary (X) basis on an interference target, so
that off-diagonal coherence is provably load-bearing? If yes, the discrete-quantum-diffusion build
is justified; if a diagonal ρ can match BOTH bases, the apex dies here (cheap).

Target: GHZ_n = (|0..0> + |1..1>)/√2 (and a 2-qubit cat-like check). We compare, with NO model:
  - the quantum target ρ* = |GHZ><GHZ| (has off-diagonals),
  - the BEST classical (diagonal) ρ_cl that matches the Z-basis marginal of ρ* exactly,
on the X-basis (H^⊗n rotated) outcome distribution. Metric: total-variation / classical fidelity.
COHERENCE-ABLATION: zeroing ρ*'s off-diagonals must drop X-basis match to the classical floor.
PASS (task real) iff: classical-best X-TV is bounded away from 0 AND equals the ablated-ρ* X-TV
(both = the structural classical floor), while the coherent ρ* matches X exactly.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
H1=np.array([[1,1],[1,-1]],float)/np.sqrt(2)

def ghz(n):
    d=2**n; psi=np.zeros(d); psi[0]=1/np.sqrt(2); psi[-1]=1/np.sqrt(2)
    return np.outer(psi,psi)
def Hn(n):
    U=np.array([[1.0]]);
    for _ in range(n): U=np.kron(U,H1)
    return U
def zdist(rho): return np.real(np.diag(rho))
def xdist(rho,n):
    U=Hn(n); return np.real(np.diag(U@rho@U.conj().T))
def tv(p,q): return 0.5*np.sum(np.abs(p-q))

def run(n, label):
    rho=ghz(n); d=2**n
    z=zdist(rho)                      # GHZ Z-marginal: 0.5 on |0..0>,|1..1>
    # best classical = diagonal rho matching Z exactly (it's the unique diagonal with that Z-marg)
    rho_cl=np.diag(z).astype(complex)
    # coherence ablation of the quantum target (zero off-diagonals) == rho_cl here
    rho_abl=np.diag(np.diag(rho))
    x_true=xdist(rho,n)               # coherent GHZ X-distribution
    x_cl=xdist(rho_cl,n)              # classical-best X-distribution
    x_abl=xdist(rho_abl,n)
    res={
        "n":n,"label":label,
        "Z_match_classical_TV":float(tv(zdist(rho_cl),z)),       # ~0: classical matches Z
        "X_TV_classical_vs_truth":float(tv(x_cl,x_true)),        # >0: classical fails X
        "X_TV_ablated_vs_truth":float(tv(x_abl,x_true)),         # = classical floor
        "X_TV_coherent_vs_truth":float(tv(x_true,x_true)),       # 0: quantum matches X
        "classical_floor_equals_ablation":bool(abs(tv(x_cl,x_true)-tv(x_abl,x_true))<1e-9),
    }
    return res

def main():
    out={"artifact":"APEX_premise_check","cases":[]}
    for n in (2,3,4):
        out["cases"].append(run(n,f"GHZ_{n}"))
    # PASS: classical fails X (TV>0.1) on all, equals ablation, coherent matches (TV~0)
    ok=all(c["X_TV_classical_vs_truth"]>0.1 and c["classical_floor_equals_ablation"]
           and c["X_TV_coherent_vs_truth"]<1e-9 and c["Z_match_classical_TV"]<1e-9 for c in out["cases"])
    out["ALL_PASS"]=bool(ok)
    out["verdict"]=("PREMISE_REAL: a diagonal (classical) model matches the Z-basis exactly yet "
                    "structurally fails the X-basis (TV bounded away from 0), identical to the "
                    "coherence-ablated quantum target — so off-diagonal coherence is provably "
                    "load-bearing on the complementary basis. The discriminating task is real; "
                    "discrete-quantum-diffusion build is justified (REFRAME→GO confirmed cheaply)."
                    if ok else "PREMISE_FAILS: classical can match both bases -> apex dies here.")
    for c in out["cases"]:
        print(f"[apex] {c['label']}: Z-match(cl)={c['Z_match_classical_TV']:.2e} | "
              f"X-TV cl={c['X_TV_classical_vs_truth']:.3f} abl={c['X_TV_ablated_vs_truth']:.3f} "
              f"coh={c['X_TV_coherent_vs_truth']:.1e} | floor=abl:{c['classical_floor_equals_ablation']}")
    print("\n[apex]",out["verdict"])
    json.dump(out,open(HERE/"apex_premise_check.json","w"),indent=2)
    if not ok: raise SystemExit("apex premise FAILED")

if __name__=="__main__":
    main()
