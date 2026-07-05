"""APEX-CERTIFY-R1 — result types (spec: docs/APEX_CERTIFY_R1_SPEC_2026-06-24.md). Each CertResult carries
a certificate; absolute Gauge is forbidden (always Gauge[Pi])."""
from __future__ import annotations
from dataclasses import dataclass, field


class CertResult:
    decision = 'ABSTAIN'


@dataclass
class Known(CertResult):
    target: str; interval: tuple; coverage: float; fiber_diameter: float; twin_bound: float
    decision = 'ANSWER'

@dataclass
class Resolvable(CertResult):
    target: str; next_probe: str; depth: int; expected_shots: int
    decision = 'QUERY'

@dataclass
class BudgetBlocked(CertResult):
    target: str; required_shots: int; deficit: int
    decision = 'ABSTAIN_budget'

@dataclass
class Gauge(CertResult):
    target: str; admissible: tuple; proof: str           # inseparable within THIS Pi (never absolute)
    decision = 'ABSTAIN_structural'

@dataclass
class Obstruction(CertResult):
    target: str; contexts: tuple; gluing_proof: str
    decision = 'ABSTAIN_structural'

@dataclass
class RobustAction(CertResult):
    action: str; regret_bound: float; fiber_diameter: float
    decision = 'ACT'


def decision_of(r: CertResult) -> str:
    return r.decision
