"""Gate C item 6 (independent CMA-ES restarts): tune_rule.py's CMA-ES seed was hardcoded
(np.random.default_rng(0)), making independent restarts impossible. Now a real parameter.
Tested against the real cmaes() optimizer with a synthetic (non-model) objective -- a plain
quadratic bowl -- so this runs in milliseconds and needs no kernel."""
import os
import sys

import numpy as np

SF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "stfrancis")
sys.path.insert(0, SF)

from tune_rule import cmaes  # noqa: E402


def sphere_batch(X):
    """A trivial synthetic objective (sum of squares, minimum 0 at the origin) -- stands in
    for the real model-evaluation f_batch so this test needs no kernel."""
    f = np.sum(X ** 2, axis=1)
    return f, [None] * len(X)


def _silent_log(_):
    pass


def test_different_seeds_produce_different_trajectories():
    x0 = np.array([5.0, 5.0, 5.0])
    best_a, xb_a, _ = cmaes(sphere_batch, x0, 1.0, gens=10, lam=12, log=_silent_log, seed=1)
    best_b, xb_b, _ = cmaes(sphere_batch, x0, 1.0, gens=10, lam=12, log=_silent_log, seed=2)
    assert not np.allclose(xb_a, xb_b), "two different seeds produced an identical trajectory"


def test_same_seed_is_exactly_reproducible():
    x0 = np.array([5.0, 5.0, 5.0])
    best_a, xb_a, _ = cmaes(sphere_batch, x0, 1.0, gens=10, lam=12, log=_silent_log, seed=7)
    best_b, xb_b, _ = cmaes(sphere_batch, x0, 1.0, gens=10, lam=12, log=_silent_log, seed=7)
    assert best_a == best_b
    assert np.array_equal(xb_a, xb_b)


def test_default_seed_is_zero_for_backward_compatibility():
    """Calling without `seed` must reproduce the exact old hardcoded behavior (seed 0), so
    every pre-existing archived result (tuned before this change) remains reproducible."""
    x0 = np.array([5.0, 5.0, 5.0])
    best_default, xb_default, _ = cmaes(sphere_batch, x0, 1.0, gens=10, lam=12, log=_silent_log)
    best_explicit, xb_explicit, _ = cmaes(sphere_batch, x0, 1.0, gens=10, lam=12, log=_silent_log, seed=0)
    assert best_default == best_explicit
    assert np.array_equal(xb_default, xb_explicit)


def test_cmaes_actually_converges_toward_the_minimum():
    """Sanity check that the seed plumbing didn't break the optimizer itself."""
    x0 = np.array([5.0, 5.0, 5.0])
    best, xb, _ = cmaes(sphere_batch, x0, 1.0, gens=30, lam=12, log=_silent_log, seed=0)
    assert best < 0.5   # started at sum-of-squares = 75; should be well below that after 30 gens


def test_cli_seed_argument_defaults_to_zero_and_is_configurable():
    import argparse
    import tune_rule
    ap = argparse.ArgumentParser()
    # replicate just the seed argument's definition by calling main()'s parser construction
    # indirectly is awkward (main() also requires real files); instead confirm the argument
    # exists with the right default by inspecting the module source directly.
    src = open(tune_rule.__file__).read()
    assert '"--seed"' in src and "default=0" in src.split('"--seed"')[1].split(")")[0]
