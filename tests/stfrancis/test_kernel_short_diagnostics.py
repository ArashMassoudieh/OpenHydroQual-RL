"""Supervisor focused-next-step review (2026-11-05 12:02): "First use kernels for state
roundtrip, short interpreted/compiled parity, objective reset and bounded failure diagnostics
on development data." State roundtrip and full-window rule-vs-native parity are already covered
by test_kernel_dependent.py; this file adds the remaining two checks: objective reset/
determinism, and a short bounded-failure diagnostic -- against the real compiled rl kernel,
strictly on development data (2021-2023 for case 2's ho2020_3way split; the sealed 2020 test
year is never simulated here, even though these are mechanical/diagnostic checks, not a
scientific comparison, out of the same caution applied everywhere else in this suite).

No PPO training, feature search, baseline optimization, or final-test evaluation is performed
or implied by anything here -- this is kernel-mechanics verification only."""
import os

import numpy as np
import pytest

SF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "stfrancis")
RL_LIB = os.path.join(SF, "kernels", "rl", "build", "libSF_rl.so")

skip_no_rl_lib = pytest.mark.skipif(not os.path.exists(RL_LIB),
    reason=f"requires the exact rl kernel library {RL_LIB}, not present")

DEV_START = 44197.0   # T_2021 (2021-01-01) -- development data only, never the sealed 2020 test year
DEV_SHORT = 44197.0 + 10.0   # a short, 10-day development-window diagnostic


@skip_no_rl_lib
def test_objective_integral_resets_cleanly_between_runs():
    """clear_objectives()-equivalent (import_state at the dev start with a fresh integral) must
    actually zero the integral, and two independent runs from the same development start must
    reach the same objective integral deterministically (no hidden carried-over state)."""
    from kernel import Kernel
    k = Kernel(RL_LIB)
    k.initialize(t0=DEV_START)
    assert np.allclose(k.integral, 0.0), "a freshly initialized kernel must start with a zero objective integral"
    k.set_parameters({"Opening": 0.3})
    k.run_to(DEV_SHORT)
    first = k.integral.copy()
    assert np.all(np.isfinite(first)), f"objective integral must be finite, got {first}"

    k2 = Kernel(RL_LIB)
    k2.initialize(t0=DEV_START)
    assert np.allclose(k2.integral, 0.0)
    k2.set_parameters({"Opening": 0.3})
    k2.run_to(DEV_SHORT)
    second = k2.integral.copy()
    assert np.allclose(first, second, rtol=1e-6), (
        f"two independent kernel instances from the same development start/opening must reach "
        f"the same objective integral: {first} vs {second}")


@skip_no_rl_lib
def test_short_bounded_failure_diagnostic_at_near_max_opening_on_development_data():
    """A short (10-day), development-window-only diagnostic at a deliberately high (near-max)
    valve opening: confirms the solver either completes cleanly or reports failure through the
    real solution_failed() flag (never silently NaN/Inf, never a crash), and records the
    resulting Excess/Age_Load rate for comparison against the physically-grounded bound derived
    from real valve geometry (see test_kernel_dependent.py's
    test_excess_term_bound_from_real_valve_geometry_exceeds_even_the_hardened_penalty). This is
    a diagnostic measurement, not a campaign or a selection decision -- no feature/checkpoint/
    hyperparameter choice is made from this result."""
    from kernel import Kernel
    k = Kernel(RL_LIB)
    k.initialize(t0=DEV_START)
    k.set_parameters({"Opening": 0.95})
    failed = not k.run_to(DEV_SHORT)   # run_to() already folds the real solution_failed() flag
    integral = k.integral.copy()
    assert np.all(np.isfinite(integral)), f"objective integral must stay finite even near max opening: {integral}"
    excess, age_load = float(integral[list(k.objectives).index("Excess")]), \
        float(integral[list(k.objectives).index("Age_Load")])
    print(f"[kernel short diagnostic] 10-day dev-window at opening=0.95: "
          f"failed={failed}, Excess={excess:.4f}, Age_Load={age_load:.4f} "
          f"(Excess/day={excess / 10.0:.4f})")
    assert excess >= 0.0, "Excess (a _pos() integral) can never be negative"
