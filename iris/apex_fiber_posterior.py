"""APEX-CERTIFY-R1 step 1 — fiber posterior q(xi|h), replacing the point estimate. Observed coords are
pinned (record std); UNOBSERVED coords keep the wide prior std (the blind fiber). Never collapsed to a mean.
Gaussian posterior (mean, sd per coord) for the controlled linear-Gaussian world."""
from __future__ import annotations
import numpy as np


def fiber_posterior(world, records: dict) -> dict:
    """records: {coord: (estimate, std, shots, depth)}. Returns {coord: (mean, sd)}; unobserved -> wide prior."""
    post = {}
    for c in world.coords:
        if c in records:
            est, std, _, _ = records[c]
            post[c] = (est, std)                 # pinned by data
        else:
            post[c] = (0.0, world.prior_sd)      # blind direction: prior-wide, NOT collapsed
    return post


def sample_fiber(post: dict, n: int, rng) -> list:
    """draw n worlds from the fiber posterior; samples agree on pinned coords, differ on blind ones."""
    return [{c: rng.normal(m, sd) for c, (m, sd) in post.items()} for _ in range(n)]
