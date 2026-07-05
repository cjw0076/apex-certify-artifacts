"""Restriction map for the single-primitive table, row 3 (attention): is softmax attention a genuine
special case of the APEX measurement-back-action router, or only an analogy? (architect-flagged weakest link)

Result (exact, machine precision): the Born outcome distribution of a coherent-state (Husimi) POVM
{|alpha_j><alpha_j|} measured on a coherent-state query |beta> EQUALS softmax over the keys:
    p(j) = |<alpha_j|beta>|^2 / Z = softmax_j( 2 Re<beta, alpha_j> - |alpha_j|^2 ),
and the value aggregation sum_j p(j) v_j is the branch-free (no-outcome-selection) posterior mean. So
attention = the BRANCH-FREE LIMIT of the instrument step: drop the Born outcome branching (the Lüders
back-action) and the router's expected readout IS softmax attention with a key-norm bias. The witness that
the router is strictly more than attention is exactly the branching it drops — certified non-classical by
LGI K3=1.5 / NSIT (apex_backaction_lgi.py), which the branch-free limit provably cannot produce.

=> row 3 is a genuine reduction to the branch-free limit (not mere analogy), with an explicit map + witness.
Row 4 (full Transformer block) stays an analogy: FFN/residual/LayerNorm have no image in the instrument algebra."""
import numpy as np


def born_vs_softmax(seed):
    rng = np.random.default_rng(seed)
    beta = rng.normal(size=2) @ [1, 1j]                 # query as a phase-space point
    alpha = rng.normal(size=(6, 2)) @ [1, 1j]           # keys = coherent-state POVM elements
    born = np.exp(-np.abs(alpha - beta) ** 2); born /= born.sum()      # |<alpha_j|beta>|^2 (Husimi/Born)
    s = 2 * np.real(np.conj(beta) * alpha) - np.abs(alpha) ** 2        # = 2Re<q,k> - |k|^2
    sm = np.exp(s - s.max()); sm /= sm.sum()
    return float(np.max(np.abs(born - sm)))


if __name__ == "__main__":
    errs = [born_vs_softmax(s) for s in range(20)]
    print(f"max |Born - softmax| over 20 seeds = {max(errs):.2e}")
    assert max(errs) < 1e-12, "coherent-state Born weights must equal softmax(2Re<q,k>-|k|^2)"
    print("CONFIRMED: attention = branch-free limit of the coherent-state instrument (row-3 reduction holds)")
