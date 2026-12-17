"""Shared paths, constants and helpers for the St. Francis RL study."""
import os
import numpy as np

from kernel import Kernel
from forecast import Indicator

HERE = os.path.dirname(os.path.abspath(__file__))
KERNELS = {m: os.path.join(HERE, "kernels", m, "build", f"libSF_{m}.so") for m in ("rule", "rl", "passive")}
# quarter-footprint variant (build_models.py --variant quarter): separate compiled kernels,
# same kind names, suffixed _q by build_models.py's own naming convention.
KERNELS_QUARTER = {m: os.path.join(HERE, "kernels_quarter", m, "build", f"libSF_{m}_q.so")
                   for m in ("rule", "rl", "passive")}
SERIES = os.path.join(HERE, "forecast_series.npz")
T_START, T_2021, T_SPLIT, T_END = 43831.0, 44197.0, 44927.0, 45291.0   # 2020-01-01, 2021-01-01, 2023-01-01, 2023-12-31
# T_END is 2023-12-31 at 00:00 (midnight at the *start* of that day), not the end of it -- combined
# with run_full()'s loop condition (t < t1 - 1e-9), the simulated record actually covers
# [T_START, T_END), i.e. up to but excluding the very last day. Every window below uses this same
# half-open [lo, hi) convention uniformly, with no closed boundary anywhere, to avoid the
# ambiguity a "closed at the record's end" exception previously introduced.
T_2022 = T_2021 + 365.0   # 2022-01-01; 2021 is not a leap year, so +365 exactly


def rel(num, den):
    """num/den normalized by a passive reference, with an explicit (never silently NaN)
    definition at den==0: 0.0 if num is also ~0 (nothing happened in either run, nothing to
    normalize), otherwise +inf (a genuinely unbounded result, not a numerical accident).
    Build-preparation checkpoint (2026-11-05 18:02): a zero passive reference must not be
    allowed to silently produce NaN/Inf that then poisons a reported J."""
    if den == 0.0:
        return 0.0 if num == 0.0 else float("inf")
    return num / den


def combine_J(excess_rel, age_rel, R):
    """Excess_rel + R*Age_rel, with R==0 structurally excluding Age_rel's own contribution --
    even if Age_rel is inf/nan from a degenerate zero reference, 0*inf and 0*nan are NaN under
    IEEE 754, so a plain `R*age_rel` would silently poison J even when R==0 is supposed to make
    the Age_Load term inactive. Build-preparation checkpoint (2026-11-05 18:02): 'explicit
    zero-passive-reference behavior (including R=0 inactive terms); do not accept NaN/Inf as a
    valid checkpoint score.' Raises rather than returning a non-finite J."""
    J = excess_rel + (R * age_rel if R != 0.0 else 0.0)
    if not np.isfinite(J):
        raise ValueError(f"non-finite J (Excess_rel={excess_rel}, Age_rel={age_rel}, R={R}) -- "
                          f"a checkpoint score must never be NaN/Inf")
    return J

# Data splits: file suffix, tuning/training window, the time that separates training from
# test, whether the test year comes after or before that time, and (for the three-way splits
# only) a validation window carved out of the training/tuning window above -- held out from
# tuning/training but still sealed away from the test window. Production entries, not test-only
# copies: tune_rule.py/sf_env.py/evaluate_sf.py all read SPLIT_DEFS/SPLITS from here directly, so
# a split proposed in documentation is exercised against the actual code once it's added here.
SPLIT_DEFS = {
    "full":    {"sfx": "", "window": (T_START, T_END), "mark": T_SPLIT, "test": None, "validation": None},
    "train":   {"sfx": "_train", "window": (T_START, T_SPLIT), "mark": T_SPLIT, "test": "after", "validation": None},
    "ho2020":  {"sfx": "_ho2020", "window": (T_2021, T_END), "mark": T_2021, "test": "before", "validation": None},
    # Three-way splits (EXPERIMENT_PROTOCOL_FROZEN.md item 2): "window" below is the
    # training-only sub-window (validation is excluded from it, so tune_rule.py's CMA-ES and
    # sf_env.py's episode-start sampling never touch validation data); "validation" is a
    # separate, non-overlapping half-open window for checkpoint/feature selection only.
    "ho2020_3way": {"sfx": "_ho2020_3way", "window": (T_2021, T_SPLIT), "mark": T_2021, "test": "before",
                     "validation": (T_SPLIT, T_END)},            # test=2020, train=2021-2022, val=2023
    "train_3way":  {"sfx": "_train_3way", "window": (T_START, T_2022), "mark": T_SPLIT, "test": "after",
                     "validation": (T_2022, T_SPLIT)},            # test=2023, train=2020-2021, val=2022
}
SPLITS = {d["sfx"]: d["window"] for d in SPLIT_DEFS.values()}   # suffix -> tuning/training window
VALIDATION_WINDOWS = {d["sfx"]: d["validation"] for d in SPLIT_DEFS.values()}   # suffix -> validation window or None


def three_way_marks(split):
    """The two interior chronological boundaries (train/validation and validation/test, in
    time order) for a three-way split. Bug fixed here (revision-4 review): using
    SPLIT_DEFS[split]["window"] directly as the marks is WRONG for train_3way, whose window is
    (T_START, T_2022) -- T_START is the record's own global start, which run_full()/rollout()
    can never record as a reached mark (the loop only checks marks at points it steps TO, never
    at the starting instant). The correct marks are derived by taking every boundary across
    both window and validation, then dropping the two that coincide with the record's own
    global T_START/T_END (which are never interior crossings for any split)."""
    d = SPLIT_DEFS[split]
    val = d["validation"]
    if val is None:
        raise ValueError(f"split {split!r} has no validation window -- not a three-way split")
    candidates = sorted({d["window"][0], d["window"][1], val[0], val[1]})
    marks = [m for m in candidates if m not in (T_START, T_END)]
    if len(marks) != 2:
        raise ValueError(f"split {split!r}: expected exactly 2 interior marks, got {marks}")
    return tuple(marks)


def dev_window_and_internal_mark(split):
    """(dev_start, dev_end, internal_mark): the span covering train+validation only (excluding
    the sealed test window), and the one mark within that span separating train from
    validation. Used so a single run can cover both development roles without ever touching
    the test calendar range, while still letting train and validation be told apart."""
    d = SPLIT_DEFS[split]
    m_lo, m_hi = three_way_marks(split)
    if d["test"] == "before":      # test precedes train: dev = [m_lo, T_END), internal = m_hi
        return m_lo, T_END, m_hi
    else:                           # test == "after": dev = [T_START, m_hi), internal = m_lo
        return T_START, m_hi, m_lo
OUT_NAMES = {"pond": "Pond (1):Storage", "eng": "Upper_ENg_soil:Storage", "native": "Lowersoil_native:Storage",
             "cb": "Catch basin (2):Storage", "agg": "Aggregate_storage_layer (1):Storage",
             "outflow": "Catch basin (2) - fixed_head (3):flow", "weir": "Pond (1) - Catch basin (2):flow",
             "valve": "Aggregate_storage_layer (1) - Catch basin (2):flow"}


def indicator():
    d = np.load(SERIES)
    return Indicator(d["t"], d["c"])


def rule_opening(ihat, S, I0):
    """The forecast valve as a controlled-orifice opening: sqrt(Ihat/S) when
    Ihat > I0, else closed (valve_K = S/(Ihat + 1e-7) in the valve type)."""
    return float(np.sqrt((ihat + 1e-7) / S)) if ihat > I0 else 0.0


def out_index(k):
    return {key: k.output_names.index(n) for key, n in OUT_NAMES.items()}


def run_full(kind, params=None, policy=None, dt=1 / 24, record=False, t0=None, t1=None, t_mark=None,
             t_marks=None, variant="half"):
    """Run the whole record (or [t0, t1]) on a kernel. kind 'rule'/'passive': params
    are kernel parameters; kind 'rl': policy(t, outputs) -> opening is called
    every dt. Returns objective integrals (and the hourly record).

    variant: "half" (default, unchanged) or "quarter" -- selects KERNELS vs KERNELS_QUARTER,
    everything else (splits, objective, policy convention) is identical between the two.
    Any other value raises ValueError rather than silently falling through to quarter
    (quarter provenance review, 2026-12-17 14:25 EST: "current non-half silently chooses
    quarter" was a real latent dispatch bug, not just an untested path).

    t_mark: single mark point (unchanged, backward compatible) -> res["mark"].
    t_marks: list of mark points (three-way splits need two, not one) -> res["marks"],
    a {mark_time: integrals} dict, one entry per listed mark actually reached."""
    if variant not in ("half", "quarter"):
        raise ValueError(f"variant must be 'half' or 'quarter', got {variant!r}")
    k = Kernel((KERNELS if variant == "half" else KERNELS_QUARTER)[kind])
    k.initialize()
    if params:
        k.set_parameters(params)
    t0 = k.t_start if t0 is None else t0
    t1 = k.t_end if t1 is None else t1
    all_marks = list(t_marks or []) + ([t_mark] if t_mark is not None else [])
    marks_hit = {}
    # spin-up from the start of the record under the same policy; integrals count from t0
    t, rec, ok, counting = k.t_start, [], True, t0 <= k.t_start
    stops = [x for x in ([t0] + all_marks) if x is not None and x > k.t_start]   # landed on exactly
    while ok and t < t1 - 1e-9:
        if not counting and t >= t0 - 1e-9:
            k.integral[:] = 0.0
            counting = True
        if policy is not None:
            k.set_parameters({"Opening": policy(t, k.outputs())})
        t_next = min(t + dt, t1)
        for x in stops:
            if t < x < t_next:
                t_next = x
        t = t_next
        ok = k.run_to(t)
        if record and counting:
            rec.append(np.concatenate([[t], k.outputs()]))
        for x in all_marks:
            if t == x:
                marks_hit[x] = k.objective_integrals()
    res = k.objective_integrals()
    if t_mark is not None:
        res["mark"] = marks_hit.get(t_mark)
    if t_marks is not None:
        res["marks"] = marks_hit
    res["ok"] = ok
    return (res, np.array(rec)) if record else res
