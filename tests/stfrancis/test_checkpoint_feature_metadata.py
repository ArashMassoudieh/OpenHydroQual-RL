"""Codex's 18 November 2026 01:50 checkpoint: "dimension checking alone cannot detect a
permutation" -- the exact ordered feature configuration must be tied to checkpoint metadata
directly, as pre-training correctness work, not deferred until a pilot is authorized. No
training is launched anywhere in this file: every checkpoint is a randomly-initialized
ActorCritic saved directly (train_ppo.save_checkpoint()), exercised only against FakeKernel.

train_ppo.save_checkpoint() now writes a "<ckpt>.meta.json" sidecar recording the exact
env_kwargs (features included, in order) the checkpoint was saved under.
evaluate_sf.check_feature_order()/rollout() read it back and distinguish three outcomes:
  - order matches exactly                       -> True  (verified)
  - same feature SET, different order            -> raises (the real bug this guards against:
                                                     same observation width, silently wrong
                                                     meaning per input slot)
  - a genuinely different feature set             -> raises (a different kind of mismatch)
  - no sidecar at all (a checkpoint saved before this guard existed) -> False, explicitly
    "unverified" -- never silently treated as confirmed-correct.
"""
import json
import os
import sys

import numpy as np
import pytest

SF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "stfrancis")
sys.path.insert(0, SF)

from common import T_START, T_SPLIT  # noqa: E402


def _save(tmp_path, name, obs_dim, env_kwargs=None, hidden=8):
    """env_kwargs=None: legacy save, no sidecar at all (plain torch.save, pre-dates the guard).
    hidden=64 for the end-to-end rollout tests: evaluate_sf.rollout() hardcodes hidden=64 when
    it reconstructs ActorCritic to load a checkpoint, so the saved net must match."""
    import torch
    from train_ppo import ActorCritic, save_checkpoint
    path = tmp_path / name
    net = ActorCritic(obs_dim, 1, hidden)
    if env_kwargs is None:
        torch.save(net.state_dict(), str(path))
    else:
        save_checkpoint(net, str(path), "stfrancis", env_kwargs)
    return str(path)


# --- check_feature_order(): pure metadata logic, no kernel/env needed at all ---

def test_matching_order_confirms_true(tmp_path):
    from evaluate_sf import check_feature_order
    path = _save(tmp_path, "match.pt", 3, {"R": 1.0, "split": "ho2020", "features": ["pond", "agg", "ihat"]})
    assert check_feature_order(path, ["pond", "agg", "ihat"]) is True


def test_same_set_scrambled_order_raises(tmp_path):
    from evaluate_sf import check_feature_order
    path = _save(tmp_path, "scrambled.pt", 3, {"R": 1.0, "split": "ho2020", "features": ["pond", "agg", "ihat"]})
    with pytest.raises(ValueError, match="different order"):
        check_feature_order(path, ["agg", "pond", "ihat"])


def test_different_feature_set_raises_a_distinct_error(tmp_path):
    from evaluate_sf import check_feature_order
    path = _save(tmp_path, "diffset.pt", 3, {"R": 1.0, "split": "ho2020", "features": ["pond", "agg", "ihat"]})
    with pytest.raises(ValueError, match="different feature set"):
        check_feature_order(path, ["pond", "agg", "outflow"])


def test_no_sidecar_returns_false_not_a_guess_in_either_direction(tmp_path):
    from evaluate_sf import check_feature_order
    path = _save(tmp_path, "legacy.pt", 3, env_kwargs=None)
    assert check_feature_order(path, ["pond", "agg", "ihat"]) is False
    assert check_feature_order(path, ["agg", "pond", "ihat"]) is False   # still not a guess


def test_save_checkpoint_sidecar_is_additive_weights_still_load_fine(tmp_path):
    """Unit test of train_ppo.save_checkpoint() itself: the sidecar is a new file alongside
    the checkpoint, not a change to the checkpoint's own format."""
    import torch
    from train_ppo import ActorCritic, save_checkpoint
    path = tmp_path / "p.pt"
    net = ActorCritic(4, 1, 8)
    save_checkpoint(net, str(path), "stfrancis", {"R": 1.0, "split": "ho2020", "features": ["a", "b"]})
    meta = json.load(open(str(path) + ".meta.json"))
    assert meta == {"env": "stfrancis", "env_kwargs": {"R": 1.0, "split": "ho2020", "features": ["a", "b"]}}
    net2 = ActorCritic(4, 1, 8)
    net2.load_state_dict(torch.load(str(path), map_location="cpu"))   # does not raise


# --- End-to-end through evaluate_sf.rollout(), against FakeKernel (no real kernel, no training) ---

@pytest.fixture
def ho2020_fixture(tmp_path, monkeypatch):
    res = tmp_path / "results"
    res.mkdir()
    (res / "rule_R1_ho2020.json").write_text(json.dumps({"params": {"S": 500.0, "I0": 0.005, "tau_k": 2.0}}))
    (res / "orifice_R1_ho2020.json").write_text(json.dumps({"opening": 0.3}))
    (res / "passive_ho2020.json").write_text(json.dumps({"Excess": 100.0, "Age_Load": 200.0}))
    np.savez(res / "snapshots_R1_ho2020.npz",
             t=np.array([T_START, T_SPLIT]), storage=np.zeros((2, 1)), mass=np.zeros((2, 1)),
             limited=np.zeros((2, 1), dtype=np.int32), limit_factor=np.ones((2, 1)))
    import sf_env
    import evaluate_sf
    import conftest as conftest_mod
    monkeypatch.setattr(sf_env, "RES", str(res))
    monkeypatch.setattr(evaluate_sf, "RES", str(res))
    monkeypatch.setattr(sf_env, "Kernel", conftest_mod.FakeKernel)
    import common
    monkeypatch.setattr(common, "Kernel", conftest_mod.FakeKernel)


def _obs_dim(feats):
    import sf_env
    return sf_env.StFrancisEnv(R=1.0, split="ho2020", features=feats).observation_space.shape[0]


def test_rollout_reports_feature_order_verified_true_on_a_real_match(ho2020_fixture, tmp_path):
    import evaluate_sf
    feats = ["pond", "agg", "ihat"]
    path = _save(tmp_path, "match.pt", _obs_dim(feats), {"R": 1.0, "split": "ho2020", "features": feats}, hidden=64)
    out = evaluate_sf.rollout(1.0, path, split="ho2020", features=feats, dev_only=True)
    assert out["feature_order_verified"] is True


def test_rollout_raises_before_simulating_on_a_scrambled_order(ho2020_fixture, tmp_path):
    """The real risk: same feature SET, different order, same observation width -- must be
    caught before the checkpoint is ever run, not silently misaligned."""
    import evaluate_sf
    feats = ["pond", "agg", "ihat"]
    path = _save(tmp_path, "scrambled.pt", _obs_dim(feats), {"R": 1.0, "split": "ho2020", "features": feats}, hidden=64)
    with pytest.raises(ValueError, match="different order"):
        evaluate_sf.rollout(1.0, path, split="ho2020", features=["agg", "pond", "ihat"], dev_only=True)


def test_rollout_marks_a_legacy_checkpoint_unverified_rather_than_assuming_its_order(ho2020_fixture, tmp_path):
    import evaluate_sf
    feats = ["pond", "agg", "ihat"]
    path = _save(tmp_path, "legacy.pt", _obs_dim(feats), env_kwargs=None, hidden=64)
    out = evaluate_sf.rollout(1.0, path, split="ho2020", features=feats, dev_only=True)
    assert out["feature_order_verified"] is False


# --- Codex's 18 November 13:50 review: default/implicit feature resolution, and metadata
# propagation through aggregate (run_eval) evaluation -- two concrete gaps in the guard above,
# fixed in evaluate_sf._resolve_features()/check_feature_order()/_checkpoint_features(). ---

def test_check_feature_order_requested_none_resolves_to_the_real_default(tmp_path):
    """A checkpoint saved with an explicit full-default feature list must match a caller
    requesting features=None -- the REQUESTED side's None is safely resolved to the current
    default (that's the caller's own present-tense intent)."""
    from evaluate_sf import check_feature_order
    from sf_env import FEATURES
    path = _save(tmp_path, "default.pt", 15, {"R": 1.0, "split": "ho2020", "features": list(FEATURES)})
    assert check_feature_order(path, None) is True


def test_check_feature_order_requested_none_against_a_real_reduced_set_raises(tmp_path):
    """A checkpoint saved with an explicit reduced feature set must NOT silently match a caller
    requesting the (much larger) default via features=None -- that is a real, different
    configuration, not a resolvable default."""
    from evaluate_sf import check_feature_order
    path = _save(tmp_path, "reduced.pt", 3, {"R": 1.0, "split": "ho2020", "features": ["pond", "agg", "ihat"]})
    with pytest.raises(ValueError, match="different feature set"):
        check_feature_order(path, None)


def test_check_feature_order_a_saved_literal_none_is_unverified_not_resolved(tmp_path):
    """Codex's 19 November 01:47 review: a sidecar that records features=None LITERALLY predates
    train_ppo.save_checkpoint() resolving None to a concrete list at save time (see
    resolve_env_kwargs() in train_ppo.py) -- there is no way to know, from the sidecar alone,
    whether the default in effect when it was written matches the default in effect now. It
    must be treated as unverified (False), the same as no sidecar at all, NOT resolved and
    matched against the current default -- even when the caller's request is also None."""
    from evaluate_sf import check_feature_order
    path = _save(tmp_path, "legacy_none.pt", 3, {"R": 1.0, "split": "ho2020", "features": None})
    assert check_feature_order(path, None) is False


def test_check_feature_order_rejects_a_sidecar_for_the_wrong_env(tmp_path):
    """Schema/env validation (Codex's 19 November 01:47 review): a sidecar that exists but was
    clearly written for a different env must not be silently trusted for a stfrancis checkpoint
    -- that's a path collision or wrong-checkpoint bug, worse than "no metadata," and must raise
    rather than returning False as if it were merely unverified."""
    import json as _json
    from evaluate_sf import check_feature_order
    path = tmp_path / "wrong_env.pt"
    path.write_text("not a real checkpoint, just needs to exist")
    _json.dump({"env": "cascade", "env_kwargs": {"something": 1}}, open(str(path) + ".meta.json", "w"))
    with pytest.raises(ValueError, match="not 'stfrancis'"):
        check_feature_order(str(path), ["pond", "agg", "ihat"])


def test_checkpoint_features_auto_mode_prefers_its_own_sidecar(tmp_path):
    """fallback=None ("auto mode"): resolve from the checkpoint's own sidecar."""
    from evaluate_sf import _checkpoint_features
    path = _save(tmp_path, "a.pt", 3, {"R": 1.0, "split": "ho2020", "features": ["pond", "agg", "ihat"]})
    assert _checkpoint_features(path, None) == ["pond", "agg", "ihat"]


def test_checkpoint_features_explicit_mismatch_raises_instead_of_silently_overriding(tmp_path):
    """Codex's 19 November 01:47 review: an explicit caller fallback that disagrees with the
    checkpoint's own recorded features must raise, not be silently replaced by the sidecar's
    value -- that would hide a real mismatch the caller might have wanted to know about."""
    from evaluate_sf import _checkpoint_features
    path = _save(tmp_path, "a.pt", 3, {"R": 1.0, "split": "ho2020", "features": ["pond", "agg", "ihat"]})
    with pytest.raises(ValueError, match="refusing to silently prefer"):
        _checkpoint_features(path, ["something", "else"])


def test_checkpoint_features_explicit_match_is_fine(tmp_path):
    """An explicit fallback that happens to agree with the sidecar is not a conflict."""
    from evaluate_sf import _checkpoint_features
    path = _save(tmp_path, "a.pt", 3, {"R": 1.0, "split": "ho2020", "features": ["pond", "agg", "ihat"]})
    assert _checkpoint_features(path, ["pond", "agg", "ihat"]) == ["pond", "agg", "ihat"]


def test_checkpoint_features_falls_back_for_a_legacy_sidecar_less_checkpoint(tmp_path):
    from evaluate_sf import _checkpoint_features
    path = _save(tmp_path, "legacy.pt", 3, env_kwargs=None)
    assert _checkpoint_features(path, ["fallback", "value"]) == ["fallback", "value"]


def test_checkpoint_features_falls_back_for_a_literal_none_sidecar_too(tmp_path):
    """A sidecar recording features=None literally is just as ambiguous as no sidecar at all
    for this purpose (same reasoning as check_feature_order's False case above)."""
    from evaluate_sf import _checkpoint_features
    path = _save(tmp_path, "legacy_none.pt", 3, {"R": 1.0, "split": "ho2020", "features": None})
    assert _checkpoint_features(path, ["fallback", "value"]) == ["fallback", "value"]


def test_run_eval_propagates_each_checkpoints_own_features_not_one_uniform_value(ho2020_fixture, tmp_path):
    """The actual aggregate-evaluation gap Codex named: a glob matching TWO checkpoints trained
    with genuinely different feature sets, evaluated in one run_eval() call. Before this fix,
    run_eval() applied the single caller-supplied `features` to every row, which cannot be
    correct for both checkpoints at once; now each resolves its own recorded set. Uses
    features=None (documented "auto mode") -- an explicit mismatched value would now correctly
    raise instead (covered above), so auto mode is the right call for this scenario."""
    import evaluate_sf
    feats_a, feats_b = ["pond", "agg", "ihat"], ["pond", "agg"]
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    _save(ckpt_dir, "a.pt", _obs_dim(feats_a), {"R": 1.0, "split": "ho2020", "features": feats_a}, hidden=64)
    _save(ckpt_dir, "b.pt", _obs_dim(feats_b), {"R": 1.0, "split": "ho2020", "features": feats_b}, hidden=64)
    table = evaluate_sf.run_eval(1.0, str(ckpt_dir / "*.pt"), "ho2020", "dev", workers=1,
                                  features=None)
    names = {row["policy"] for row in table}
    assert "ppo:a.pt" in names and "ppo:b.pt" in names
    for row in table:
        assert not row["failed"], row
        if row["policy"].startswith("ppo:"):
            assert row["feature_order_verified"] is True, row


def test_run_eval_still_falls_back_for_a_legacy_checkpoint_mixed_into_the_same_glob(ho2020_fixture, tmp_path):
    """A sidecar-less (legacy) checkpoint alongside a metadata-carrying one in the same glob:
    the legacy one must still use the caller-supplied fallback features, unchanged behavior."""
    import evaluate_sf
    feats = ["pond", "agg", "ihat"]
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    _save(ckpt_dir, "new.pt", _obs_dim(feats), {"R": 1.0, "split": "ho2020", "features": feats}, hidden=64)
    _save(ckpt_dir, "old.pt", _obs_dim(feats), env_kwargs=None, hidden=64)   # legacy, no sidecar
    table = evaluate_sf.run_eval(1.0, str(ckpt_dir / "*.pt"), "ho2020", "dev", workers=1, features=feats)
    by_name = {row["policy"]: row for row in table}
    for row in table:
        assert not row["failed"], row
    # feature_order_verified now reaches the final table row (Codex's 19 November 01:47 review,
    # item 4): True for the metadata-carrying checkpoint, False (unverified) for the legacy one.
    assert by_name["ppo:new.pt"]["feature_order_verified"] is True
    assert by_name["ppo:old.pt"]["feature_order_verified"] is False


# --- Codex's 19 November 01:47 review, item 1: resolve the ordered feature list AT SAVE TIME,
# not as a bare None resolved against whatever defaults exist at a later evaluation. ---

def test_resolve_env_kwargs_persists_the_concrete_list_not_a_bare_none(ho2020_fixture):
    """train_ppo.resolve_env_kwargs() (extracted from train()) must write back the real,
    concrete, ordered feature list a freshly-constructed env actually resolved features=None
    to -- so save_checkpoint() never persists a bare None that a later evaluation would have to
    guess the historical meaning of."""
    import sys
    sys.path.insert(0, os.path.dirname(SF))
    from train_ppo import resolve_env_kwargs
    from sf_env import StFrancisEnv, FEATURES
    env_kwargs = {"R": 1.0, "split": "ho2020", "features": None}
    resolved, obs_dim, act_dim = resolve_env_kwargs(StFrancisEnv, env_kwargs)
    assert resolved["features"] == list(FEATURES)
    assert resolved is not env_kwargs   # the caller's own dict is not mutated in place
    assert env_kwargs["features"] is None
    assert obs_dim == StFrancisEnv(**resolved).observation_space.shape[0]


def test_resolve_env_kwargs_passes_through_unchanged_for_envs_without_features(ho2020_fixture):
    """Generic over any env (per resolve_env_kwargs()'s own docstring): an env with no
    `.features` attribute at all must have its env_kwargs returned completely unchanged."""
    import sys
    sys.path.insert(0, os.path.dirname(SF))
    from train_ppo import resolve_env_kwargs
    from sf_env import StFrancisEnv

    class _NoFeaturesWrapper:
        """Minimal stand-in: same constructor surface, deliberately no .features attribute."""
        def __init__(self, **kw):
            self._inner = StFrancisEnv(**kw)
            self.observation_space = self._inner.observation_space
            self.action_space = self._inner.action_space

        def close(self):
            self._inner.close()

    env_kwargs = {"R": 1.0, "split": "ho2020", "features": None}
    resolved, _, _ = resolve_env_kwargs(_NoFeaturesWrapper, env_kwargs)
    assert resolved == env_kwargs   # untouched: no .features to resolve from


# --- Codex's 23 November direct-supervision review: schema validation previously only checked
# env_kwargs presence and the env name, not the shape of the features field itself. Added
# _validate_features_field() for mapping/list/string-member/duplicate/unknown-feature checks. ---

def _save_raw_sidecar(tmp_path, name, obs_dim, meta, hidden=8):
    """Like _save(), but writes the sidecar JSON exactly as given -- including malformed shapes
    _save()'s own env_kwargs=dict-or-None interface can't express (e.g. env_kwargs itself not a
    dict, or features as a string instead of a list)."""
    import torch
    from train_ppo import ActorCritic
    path = tmp_path / name
    torch.save(ActorCritic(obs_dim, 1, hidden).state_dict(), str(path))
    json.dump(meta, open(str(path) + ".meta.json", "w"))
    return str(path)


def test_rejects_env_kwargs_that_is_not_a_mapping(tmp_path):
    from evaluate_sf import check_feature_order
    path = _save_raw_sidecar(tmp_path, "a.pt", 3, {"env": "stfrancis", "env_kwargs": ["not", "a", "dict"]})
    with pytest.raises(ValueError, match="not a mapping"):
        check_feature_order(path, ["pond", "agg", "ihat"])


def test_rejects_features_that_is_a_string_not_a_list(tmp_path):
    """A bare string would otherwise iterate character-by-character in naive code -- must be
    rejected explicitly, not silently misinterpreted as a sequence of one-letter features."""
    from evaluate_sf import check_feature_order
    path = _save_raw_sidecar(tmp_path, "a.pt", 3,
                              {"env": "stfrancis", "env_kwargs": {"features": "pond"}})
    with pytest.raises(ValueError, match="not a list"):
        check_feature_order(path, ["pond"])


def test_rejects_features_with_a_non_string_member(tmp_path):
    from evaluate_sf import check_feature_order
    path = _save_raw_sidecar(tmp_path, "a.pt", 3,
                              {"env": "stfrancis", "env_kwargs": {"features": ["pond", 7, "ihat"]}})
    with pytest.raises(ValueError, match="non-string member"):
        check_feature_order(path, ["pond", "agg", "ihat"])


def test_rejects_features_with_a_duplicate_entry(tmp_path):
    from evaluate_sf import check_feature_order
    path = _save_raw_sidecar(tmp_path, "a.pt", 3,
                              {"env": "stfrancis", "env_kwargs": {"features": ["pond", "agg", "pond"]}})
    with pytest.raises(ValueError, match="duplicate entry"):
        check_feature_order(path, ["pond", "agg"])


def test_rejects_an_unknown_feature_name(tmp_path):
    """A typo or a stale name from a since-renamed/removed FEATURES pool entry must be caught
    explicitly, not silently treated as a real (but wrong) feature."""
    from evaluate_sf import check_feature_order
    path = _save_raw_sidecar(tmp_path, "a.pt", 3,
                              {"env": "stfrancis", "env_kwargs": {"features": ["pond", "agg", "not_a_real_feature"]}})
    with pytest.raises(ValueError, match="not in sf_env.FEATURES"):
        check_feature_order(path, ["pond", "agg", "not_a_real_feature"])


def test_a_well_formed_sidecar_still_passes_all_the_new_checks(tmp_path):
    """The new validation must not reject anything that was always valid -- a normal,
    well-formed sidecar still verifies cleanly."""
    from evaluate_sf import check_feature_order
    path = _save(tmp_path, "fine.pt", 3, {"R": 1.0, "split": "ho2020", "features": ["pond", "agg", "ihat"]})
    assert check_feature_order(path, ["pond", "agg", "ihat"]) is True


def test_checkpoint_features_also_enforces_the_new_schema_checks(tmp_path):
    """_checkpoint_features() routes through the same _load_checked_sidecar(), so a malformed
    sidecar must raise there too, not just in check_feature_order()."""
    from evaluate_sf import _checkpoint_features
    path = _save_raw_sidecar(tmp_path, "a.pt", 3,
                              {"env": "stfrancis", "env_kwargs": {"features": ["pond", "pond"]}})
    with pytest.raises(ValueError, match="duplicate entry"):
        _checkpoint_features(path, None)
