"""Gate B item 8: feature ordering/dimension stability and explicit rejection of unknown or
empty feature lists."""
import numpy as np
import pytest


def test_unknown_feature_name_is_rejected(fake_kernel_env):
    with pytest.raises(ValueError):
        fake_kernel_env(features=["not_a_real_feature"])


def test_empty_feature_list_is_rejected(fake_kernel_env):
    with pytest.raises(ValueError):
        fake_kernel_env(features=[])


def test_observation_dimension_matches_requested_features(fake_kernel_env):
    env = fake_kernel_env(features=["pond", "ihat"])
    assert env.observation_space.shape == (2,)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (2,)


def test_season_feature_contributes_two_values(fake_kernel_env):
    env = fake_kernel_env(features=["season"])
    assert env.observation_space.shape == (1 + 1,) or env.observation_space.shape == (2,)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (2,)  # sin, cos


def test_observation_order_matches_requested_feature_order(fake_kernel_env):
    """The observation vector must list features in exactly the order requested, so a trained
    policy's input layer stays meaningful if the feature list is ever reordered."""
    env = fake_kernel_env(features=["ihat", "pond"])
    obs, _ = env.reset(seed=0)
    x = env.all_features()
    assert obs[0] == pytest.approx(x["ihat"])
    assert obs[1] == pytest.approx(x["pond"])
    # same two features, reversed order -> values swap position
    env2 = fake_kernel_env(features=["pond", "ihat"])
    obs2, _ = env2.reset(seed=0)
    x2 = env2.all_features()
    assert obs2[0] == pytest.approx(x2["pond"])
    assert obs2[1] == pytest.approx(x2["ihat"])


def test_default_features_use_all_sixteen_values():
    import os
    import sys
    SF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "stfrancis")
    sys.path.insert(0, SF)
    from sf_env import FEATURES
    assert sum(FEATURES.values()) == 16
    assert len(FEATURES) == 15  # "season" alone contributes 2 of the 16 values
