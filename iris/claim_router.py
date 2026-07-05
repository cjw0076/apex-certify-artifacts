"""Phase B claim router for IRIS.

The router is deliberately small: it does not generate equations. It turns
Phase A audit signals into one of five system-level verdicts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


class ClaimVerdict(str, Enum):
    CLAIM = "CLAIM"
    ABSTAIN = "ABSTAIN"
    MISSPECIFIED = "MISSPECIFIED"
    NEXT_INTERVENTION = "NEXT_INTERVENTION"
    MUTATE_GRAMMAR = "MUTATE_GRAMMAR"


@dataclass(frozen=True)
class ClaimAudit:
    """Minimal Phase B audit inputs.

    `dii_verdicts` are the Phase A directional verdicts for a candidate law.
    `competing_margin` is the candidate-vs-nearest-competitor margin, already
    complexity-normalized by the caller.
    """
    loss: float
    fit_tol: float
    dii_verdicts: tuple[str, ...]
    competing_margin: float = 0.0
    complexity_cost: float = 1.0
    intervention_available: bool = False
    residual_structured: bool = False
    mutation_available: bool = False

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _dii_all_transportable(verdicts: tuple[str, ...]) -> bool:
    return bool(verdicts) and all(v == "transportable" for v in verdicts)


def _has(verdicts: tuple[str, ...], verdict: str) -> bool:
    return any(v == verdict for v in verdicts)


def route_claim(audit: ClaimAudit) -> ClaimVerdict:
    """Route a candidate law to a typed system-level verdict.

    Ordering is intentional:
    - structured residual plus a mutation path asks for a grammar change;
    - unstructured non-fit is plain misspecification;
    - nuisance directions ask for intervention when a discriminator exists;
    - ambiguous directions abstain;
    - only all-transportable directions with a sufficient Occam margin claim.
    """
    misspecified = audit.loss > audit.fit_tol
    if misspecified and audit.residual_structured and audit.mutation_available:
        return ClaimVerdict.MUTATE_GRAMMAR
    if misspecified:
        return ClaimVerdict.MISSPECIFIED
    if _has(audit.dii_verdicts, "nuisance_driven"):
        if audit.intervention_available:
            return ClaimVerdict.NEXT_INTERVENTION
        return ClaimVerdict.ABSTAIN
    if _has(audit.dii_verdicts, "ambiguous"):
        return ClaimVerdict.ABSTAIN
    if _has(audit.dii_verdicts, "environment_specific"):
        return ClaimVerdict.ABSTAIN
    if _dii_all_transportable(audit.dii_verdicts):
        if audit.competing_margin >= audit.complexity_cost:
            return ClaimVerdict.CLAIM
        return ClaimVerdict.ABSTAIN
    return ClaimVerdict.ABSTAIN


def naive_fit_baseline(audit: ClaimAudit) -> ClaimVerdict:
    """Naive baseline: low loss is treated as permission to claim."""
    return ClaimVerdict.CLAIM if audit.loss <= audit.fit_tol else ClaimVerdict.MISSPECIFIED
