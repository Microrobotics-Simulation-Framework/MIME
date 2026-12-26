"""A declared memory estimate for a probe whose arms run no JAX program (plain numpy/scipy instruments).

mem_estimate.py estimates a MIME experiment (--case) or a raw JAX program (--raw). An arm of plain numpy and scipy has
neither, so its seat DECLARES the arm's peak in GiB, and this factory turns the declaration into a program whose compiled
memory analysis is that size: one argument of `gib` GiB (an abstract shape, never allocated) and a 1 MiB output. The
estimate is then the declaration plus the estimator's own resident set, times the raw-program factor, and the route
follows from it. It is a declaration, not a fit: what checks it is the step after the run, which compares the arm's
measured peak with the bound and fails the arm if the peak is over it. Rows from these runs are not calibration evidence
for the raw-program family and are never added to mem_calibration.json.
"""

import jax
import jax.numpy as jnp


def declared(gib: float = 1.0):
    rows = max(1, int(round(float(gib) * 1024)))
    return (lambda x: x[:1]), (jax.ShapeDtypeStruct((rows, 2**20), jnp.uint8),)
