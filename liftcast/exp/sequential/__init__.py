"""Sequential tests: valid inference when an experiment is inspected more than once.

Every method takes arrays over looks (last axis) of the effect estimate and its variance and
returns a :class:`SequentialResult`, so one harness can drive all of them:

* :func:`critical_value_test` with :func:`naive_boundaries` (uncorrected peeking),
  :func:`fixed_horizon_boundaries`, :func:`classic_boundaries` or :func:`spending_boundaries`
  (group-sequential designs);
* :func:`msprt_test` (mixture sequential probability ratio test, always-valid p-values);
* :func:`cs_test` (asymptotic confidence sequences).
"""

from liftcast.exp.sequential.cs import cs_critical_value, cs_test, rho_for
from liftcast.exp.sequential.gst import (
    SequentialResult,
    classic_boundaries,
    critical_value_test,
    exit_probabilities,
    first_crossing,
    fixed_horizon_boundaries,
    gst_test,
    naive_boundaries,
    obf_spending,
    pocock_spending,
    spending_boundaries,
)
from liftcast.exp.sequential.msprt import (
    always_valid_p,
    log_likelihood_ratio,
    mixture_critical_value,
    msprt_test,
    tau2_from_design,
)

__all__ = [
    "SequentialResult",
    "always_valid_p",
    "classic_boundaries",
    "critical_value_test",
    "cs_critical_value",
    "cs_test",
    "exit_probabilities",
    "first_crossing",
    "fixed_horizon_boundaries",
    "gst_test",
    "log_likelihood_ratio",
    "mixture_critical_value",
    "msprt_test",
    "naive_boundaries",
    "obf_spending",
    "pocock_spending",
    "rho_for",
    "spending_boundaries",
    "tau2_from_design",
]
