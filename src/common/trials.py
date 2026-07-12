"""
Trial-level feature construction: epoch firing rates, baseline z-scoring, and
the pooled pseudo-population matrix.

Scientific rationale
--------------------
**Epochs.** Cortical taste responses are not stationary — they unfold through a
sequence of coding epochs (Katz et al. 2001; Jones et al. 2007): an early
somatosensory/detection response, a middle chemosensory-identity response, and a
late palatability-related response. We therefore summarise each neuron's firing
in four windows rather than one:

    early   0.00 - 0.25 s
    middle  0.25 - 0.80 s
    late    0.80 - 1.50 s
    full    0.00 - 2.00 s

**Baseline z-scoring.** Each neuron's epoch firing rate is z-scored against its
own pre-stimulus baseline (-0.5 - 0.0 s), pooled over all trials. This puts
neurons with very different absolute rates on a common scale, so that a decoder
is not dominated by the few highest-firing cells.

**Pseudo-population.** Only ~10-30 responsive neurons are recorded per session —
too few to decode from. Because the 6 conditions are identical across sessions,
we build a *pseudo-population*: trial *i* of condition *c* is assembled by
concatenating the feature vectors of trial *i* of condition *c* from every
session. This is standard practice, and its cost is explicit — it destroys
genuine noise correlations between neurons recorded in different sessions, so
decoding accuracy here reflects *available* information rather than what a
downstream neuron reading a single simultaneous population could extract.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .io import (find_analysis_tables_dir, find_kilosort_dir, load_onsets_by_condition,
                 load_spikes)
from .units import load_cluster_depths, select_units, split_units_by_region

log = logging.getLogger("bitter")


# Coding epochs, in seconds relative to stimulus onset.
EPOCH_WINDOWS: dict[str, tuple[float, float]] = {
    "early":  (0.00, 0.25),
    "middle": (0.25, 0.80),
    "late":   (0.80, 1.50),
    "full":   (0.00, 2.00),
}

# The three sequential epochs used when --multi_epoch_features is set.
# 'full' is excluded: it overlaps the other three and would duplicate signal.
MULTI_EPOCH_WINDOWS: list[tuple[str, tuple[float, float]]] = [
    ("early",  EPOCH_WINDOWS["early"]),
    ("middle", EPOCH_WINDOWS["middle"]),
    ("late",   EPOCH_WINDOWS["late"]),
]

BASELINE_WIN: tuple[float, float] = (-0.5, 0.0)


# ---------------------------------------------------------------------------
# Session loading (with on-disk cache)
# ---------------------------------------------------------------------------
def load_session(session_dir: Path, condition_ids: list[int],
                 id_to_condition: dict[int, str],
                 gc_range: tuple[float, float],
                 s1_range: tuple[float, float]) -> dict | None:
    """
    Load one session into a plain dict: spikes, selected units, region split,
    and per-condition trial onsets.

    Returns ``None`` if the session has no ``good ∩ responsive`` units, so
    callers can simply skip it.
    """
    session_name = session_dir.name
    rat_dir = session_dir.parent

    ks_dir = find_kilosort_dir(session_dir)
    cluster_info = ks_dir / "cluster_info.tsv"
    cluster_group = ks_dir / "cluster_group.tsv"

    spike_seconds, spike_clusters = load_spikes(ks_dir)

    tables_dir = find_analysis_tables_dir(rat_dir, session_name)
    selected = sorted(select_units(cluster_info, cluster_group,
                                   tables_dir / "responsivity.csv"))

    log.info(f"  {session_name}: {len(selected)} good ∩ responsive units")
    if not selected:
        log.info(f"  {session_name}: no selected units — skipping.")
        return None

    depth_by_unit = load_cluster_depths(cluster_info)
    split = split_units_by_region(selected, depth_by_unit, gc_range, s1_range)
    onsets_by_cond = load_onsets_by_condition(session_dir, condition_ids, id_to_condition)

    # Pre-sort each unit's spike train once; every downstream searchsorted reuses it.
    spikes_by_unit = {
        u: np.sort(spike_seconds[spike_clusters == u]) for u in split["combined"]
    }

    return {
        "session_name": session_name,
        "split": split,
        "depth_by_unit": depth_by_unit,
        "onsets_by_cond": onsets_by_cond,
        "spikes_by_unit": spikes_by_unit,
        "n_selected": len(selected),
    }


def load_or_cache_session(session_dir: Path, condition_ids: list[int],
                          id_to_condition: dict[int, str],
                          gc_range: tuple[float, float],
                          s1_range: tuple[float, float],
                          cache_dir: Path | None = None,
                          rebuild: bool = False) -> dict | None:
    """
    ``load_session`` with a pickle cache.

    Re-reading and re-sorting the raw spike arrays dominates runtime, so the
    parsed session dict is cached. The cache holds derived spike data — it is
    listed in ``.gitignore`` and must never be committed.
    """
    if cache_dir is None:
        return load_session(session_dir, condition_ids, id_to_condition, gc_range, s1_range)

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{session_dir.name}.pkl"

    if cache_file.exists() and not rebuild:
        log.info(f"  {session_dir.name}: loading from cache")
        with open(cache_file, "rb") as fh:
            return pickle.load(fh)

    sd = load_session(session_dir, condition_ids, id_to_condition, gc_range, s1_range)
    if sd is not None:
        with open(cache_file, "wb") as fh:
            pickle.dump(sd, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return sd


# ---------------------------------------------------------------------------
# Epoch features
# ---------------------------------------------------------------------------
def clamp_baseline_win(baseline_win: tuple[float, float], all_onsets: np.ndarray,
                       session_name: str = "") -> tuple[float, float]:
    """
    Shorten the baseline window if the first stimulus onset is too close to the
    start of the recording.

    A long baseline (e.g. -4.0 s) can reach back before t=0 for the earliest
    trial, which would count spikes from an interval that was never recorded and
    silently deflate that neuron's baseline rate. Here the window start is moved
    forward to just after the recording start (50 ms safety margin) instead.

    Used by the ANOVA decoder path, which historically ran with a -4.0 s
    baseline; the default -0.5 s baseline never triggers the clamp.
    """
    b0, b1 = baseline_win
    min_onset = float(np.min(all_onsets))
    eff_b0 = max(b0, -min_onset + 0.05)
    if eff_b0 > b0 + 1e-6:
        log.warning(f"  {session_name}: baseline start clamped {b0:.2f}s -> {eff_b0:.2f}s "
                    f"(first onset at {min_onset:.2f}s)")
    return eff_b0, b1


def _baseline_stats(spikes_by_unit: dict[int, np.ndarray], unit_ids: list[int],
                    all_onsets: np.ndarray,
                    baseline_win: tuple[float, float] = BASELINE_WIN
                    ) -> tuple[np.ndarray, np.ndarray]:
    """
    Per-neuron mean and SD of the pre-stimulus baseline firing rate, computed
    across *all* trials of *all* conditions.

    Using a condition-independent baseline is deliberate: a per-condition
    baseline would absorb part of the between-condition difference we are trying
    to decode.
    """
    b0, b1 = baseline_win
    base_dur = b1 - b0
    if base_dur <= 0:
        raise ValueError(f"Bad baseline window: {baseline_win}")

    mean = np.empty(len(unit_ids))
    std = np.empty(len(unit_ids))
    for ui, u in enumerate(unit_ids):
        st = spikes_by_unit[u]
        a = np.searchsorted(st, all_onsets + b0, side="left")
        b = np.searchsorted(st, all_onsets + b1, side="left")
        rates = (b - a) / base_dur
        mean[ui] = rates.mean()
        std[ui] = rates.std(ddof=0)
    return mean, std


def build_condition_matrices(sd: dict, unit_ids: list[int],
                             epoch_s: tuple[float, float],
                             baseline_win: tuple[float, float] = BASELINE_WIN,
                             multi_epoch: bool = False,
                             clamp_baseline: bool = False) -> dict[str, np.ndarray]:
    """
    Baseline-z-scored epoch firing rates for one session.

    Returns ``{condition: (n_trials, n_features)}`` where ``n_features`` is
    ``n_units`` for a single epoch, or ``n_units * 3`` when ``multi_epoch`` is
    set (early/middle/late interleaved per neuron).

    ``clamp_baseline`` shortens the baseline window when the first onset is closer
    to the recording start than the window is long (see ``clamp_baseline_win``).
    """
    onsets_by_cond = sd["onsets_by_cond"]
    spikes_by_unit = sd["spikes_by_unit"]

    all_onsets = np.concatenate(list(onsets_by_cond.values()))
    if clamp_baseline:
        baseline_win = clamp_baseline_win(baseline_win, all_onsets,
                                          sd.get("session_name", ""))
    base_mean, base_std = _baseline_stats(spikes_by_unit, unit_ids, all_onsets, baseline_win)

    windows = ([w for _, w in MULTI_EPOCH_WINDOWS] if multi_epoch else [epoch_s])
    n_ep = len(windows)
    n_units = len(unit_ids)

    cond_matrices: dict[str, np.ndarray] = {}
    for cond, onsets in onsets_by_cond.items():
        mat = np.empty((len(onsets), n_units * n_ep))
        for ui, u in enumerate(unit_ids):
            st = spikes_by_unit[u]
            bm, bs = base_mean[ui], base_std[ui]
            for ei, (t0, t1) in enumerate(windows):
                dur = t1 - t0
                if dur <= 0:
                    raise ValueError(f"Bad epoch window: {(t0, t1)}")
                a = np.searchsorted(st, onsets + t0, side="left")
                b = np.searchsorted(st, onsets + t1, side="left")
                rates = (b - a) / dur
                # A silent neuron in baseline has bs == 0; fall back to mean-centring
                # rather than dividing by zero.
                mat[:, ui * n_ep + ei] = (rates - bm) / bs if bs > 0 else rates - bm
        cond_matrices[cond] = mat

    return cond_matrices


def build_pooled_matrix(sessions_data: list[dict], region: str,
                        epoch_s: tuple[float, float],
                        baseline_win: tuple[float, float] = BASELINE_WIN,
                        multi_epoch: bool = False,
                        clamp_baseline: bool = False):
    """
    Assemble the pseudo-population design matrix across sessions.

    Pseudo-trial *i* of condition *c* concatenates trial *i* of condition *c*
    from every session that has units in ``region``. Sessions contribute equally:
    we take ``min(n_trials)`` over sessions for each condition, so no session is
    over-represented.

    Returns
    -------
    ``(X, y_taste, y_conc, y_both, trial_df)``, or a 5-tuple of ``None`` if no
    session has units in this region.

    X : (n_pseudo_trials, n_neurons_total * n_epochs)
    """
    valid: list[tuple[dict, list[int]]] = []
    for sd in sessions_data:
        units = sd["split"].get(region, [])
        if not units:
            log.info(f"    {sd['session_name']}: 0 units in {region}, excluded from pool.")
            continue
        valid.append((sd, units))

    if not valid:
        return None, None, None, None, None

    log.info(f"  Pooled {region}: {len(valid)} sessions, "
             f"{sum(len(u) for _, u in valid)} neurons total")

    # Only conditions present in every pooled session can form a pseudo-trial.
    conditions = sorted(set.intersection(
        *(set(sd["onsets_by_cond"]) for sd, _ in valid)
    ))

    session_mats = [
        build_condition_matrices(sd, units, epoch_s, baseline_win, multi_epoch,
                                 clamp_baseline=clamp_baseline)
        for sd, units in valid
    ]

    min_trials = {
        cond: min(m[cond].shape[0] for m in session_mats) for cond in conditions
    }

    X_rows, y_taste, y_conc, y_both, meta = [], [], [], [], []
    for cond in conditions:
        taste, conc = cond.rsplit("_", 1)
        for ti in range(min_trials[cond]):
            X_rows.append(np.concatenate([m[cond][ti] for m in session_mats]))
            y_taste.append(taste)
            y_conc.append(conc)
            y_both.append(cond)
            meta.append({
                "condition": cond, "taste": taste, "concentration": conc,
                "trial_index": ti, "n_sessions_pooled": len(valid),
            })

    if not X_rows:
        return None, None, None, None, None

    return (np.asarray(X_rows, float),
            np.asarray(y_taste), np.asarray(y_conc), np.asarray(y_both),
            pd.DataFrame(meta))


def build_trial_counts(sd: dict, unit_ids: list[int],
                       win_start: float, win_end: float,
                       bin_ms: int) -> tuple[list[np.ndarray], list[str]]:
    """
    Binned spike counts per trial — the input representation for the HMM.

    Unlike the decoder features, these are *not* z-scored and *not* collapsed
    over time: the HMM models the full binned count sequence with Poisson
    emissions, so it needs raw counts at fine (default 10 ms) resolution.

    Returns
    -------
    datas : list of (n_bins, n_units) integer count arrays, one per trial
    labels : condition label of each trial, aligned with ``datas``
    """
    edges = np.arange(win_start, win_end + 1e-9, bin_ms / 1000.0)
    n_bins = len(edges) - 1

    datas: list[np.ndarray] = []
    labels: list[str] = []

    for cond in sorted(sd["onsets_by_cond"]):
        for onset in sd["onsets_by_cond"][cond]:
            counts = np.empty((n_bins, len(unit_ids)), dtype=np.int64)
            for ui, u in enumerate(unit_ids):
                st = sd["spikes_by_unit"][u]
                counts[:, ui] = np.histogram(st, bins=onset + edges)[0]
            datas.append(counts)
            labels.append(cond)

    return datas, labels
