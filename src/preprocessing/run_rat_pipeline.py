"""
Per-rat preprocessing pipeline: raw Neuropixels + NIDQ recordings -> the unit
tables every downstream analysis in this repository consumes.

This is the ONLY script that touches raw data. Everything else (decoding, HMM,
spike-train distances, PSTHs) reads the ``responsivity.csv`` and ``units.csv``
tables produced here, which is what guarantees that all analyses see the same
neurons and the same trial onsets.

What it does, per session
-------------------------
1. **Event extraction.** Taste deliveries are signalled on NIDQ digital lines —
   one line per condition (3 tastants x 2 concentrations). The digital word is
   the last saved channel; rising edges on line ``k`` are that condition's
   delivery times. This gives onsets on the same clock as the spikes.

2. **Sorting load.** Kilosort4 / Phy output: spike times (samples), cluster
   assignments, and the curated cluster table (quality label + depth).

3. **Baseline stability gate.** Concentration is delivered in blocks (all low,
   then all high), so a unit whose *pre-stimulus* firing rate differs between the
   low and high blocks is drifting — losing isolation, or the probe is moving.
   Such a unit would produce a spurious "concentration effect" that has nothing
   to do with taste. We therefore compare each good unit's baseline rate between
   low- and high-block trials with BOTH a Welch t-test and a Mann-Whitney U, and
   keep the unit only if BOTH are non-significant. Requiring both tests to agree
   makes the gate conservative in the right direction: it errs towards *dropping*
   a questionable unit rather than admitting a drifting one.

4. **Responsivity gate.** Two interchangeable methods:

   - ``zetapy`` (default) — the ZETA test (Montijn et al. 2021). Parameter-free:
     it needs no response window and no bin size, so it cannot be biased by
     picking the window where the response happens to look strongest. This is why
     it is the default.
   - ``maxstat`` — a permutation alternative retained for comparison. It tests
     four fixed response windows and takes the max |t| across them, calibrating
     that maximum against a sign-flip permutation null. Because the null is built
     on the *maximum* statistic, it corrects for testing four windows.

   Both are additionally gated on effect size (a minimum firing-rate change in
   Hz), so a unit that is statistically reliable but physiologically trivial does
   not enter the population.

5. **2-way ANOVA (taste x concentration)** per coding epoch, on responsive units
   only. Guarded: a unit is skipped, not silently mis-fitted, if the session is
   missing a tastant, missing a concentration level, has an empty taste x conc
   cell, or has no rate variability.

Everything is driven from a YAML config — see ``configs/example_rat.yaml``.

Usage
-----
    python -m src.preprocessing.run_rat_pipeline --config configs/example_rat.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu, t as t_dist, ttest_ind


# ---------------------------------------------------------------------------
# Config / logging
# ---------------------------------------------------------------------------
def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def setup_logging(log_path: Path) -> None:
    """Log to both the console and a per-rat run log."""
    ensure_dir(log_path.parent)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(log_path, mode="w", encoding="utf-8"),
                  logging.StreamHandler()],
    )


def load_config(path: Path) -> dict:
    """Load a YAML (or JSON) run configuration."""
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as e:
            raise RuntimeError("Install PyYAML: pip install pyyaml") from e
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    if path.suffix.lower() == ".json":
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    raise ValueError("Config must be .yaml/.yml or .json")


def save_used_config(cfg: dict, out_path: Path) -> None:
    """Snapshot the exact config used, next to the results — for reproducibility."""
    out_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Session discovery
# ---------------------------------------------------------------------------
DAY_REGEX = re.compile(r"_d(\d+)_", re.IGNORECASE)


def get_day_key(folder_name: str) -> int | None:
    """Recording-day number from a session folder name, or None if it has none."""
    m = DAY_REGEX.search(folder_name + "_")
    return int(m.group(1)) if m else None


def choose_best_sessions(session_folders: List[Path],
                         prefer_new: bool = True) -> List[Path]:
    """
    One folder per (day, gate).

    A re-sorted session is saved alongside the original with ``new`` in its name;
    ``prefer_new`` selects it. Both gates (g0/g1) of a day are kept — they are
    separate probe insertions, not duplicates.
    """
    by_key: Dict[tuple, List[Path]] = {}
    for p in session_folders:
        day = get_day_key(p.name)
        if day is None:
            continue
        m = re.search(r"_g([01])\b", p.name.lower())
        if m is None:
            continue
        by_key.setdefault((day, int(m.group(1))), []).append(p)

    chosen: List[Path] = []
    for key in sorted(by_key.keys()):
        candidates = sorted(by_key[key], key=lambda x: x.name.lower())
        if prefer_new:
            new_candidates = [c for c in candidates if "new" in c.name.lower()]
            if new_candidates:
                chosen.append(new_candidates[0])
                continue
        chosen.append(candidates[0])

    return chosen


# ---------------------------------------------------------------------------
# NIDQ digital events
# ---------------------------------------------------------------------------
def read_meta(meta_path: Path) -> dict:
    """Parse a SpikeGLX ``.meta`` sidecar into a dict."""
    meta = {}
    with open(meta_path, "r", encoding="utf-8") as f:
        for line in f:
            if "=" in line:
                k, v = line.strip().split("=", 1)
                meta[k] = v
    return meta


def extract_events_from_nidq(nidq_bin: Path, nidq_meta: Path,
                             line_to_condition: Dict[int, str]) -> Dict[str, np.ndarray]:
    """
    Taste-delivery times (seconds) per condition, from the NIDQ digital lines.

    The digital word is the LAST saved channel of the int16 interleaved binary.
    Bit ``k`` of that word is digital line ``k``; a rising edge on it is one
    delivery of the condition mapped to that line.
    """
    meta = read_meta(nidq_meta)
    sample_rate = float(meta["niSampRate"])
    n_channels = int(meta["nSavedChans"])

    n_samples = nidq_bin.stat().st_size // (2 * n_channels)  # int16 = 2 bytes
    raw = np.memmap(str(nidq_bin), dtype="int16", mode="r",
                    shape=(n_samples, n_channels))
    digital_word = np.array(raw[:, -1])
    del raw

    events: Dict[str, np.ndarray] = {}
    for line, cond in line_to_condition.items():
        digital_line = (digital_word & (1 << int(line))) > 0
        rising_edges = np.where(np.diff(digital_line.astype(np.int8)) == 1)[0] + 1
        events[cond] = rising_edges.astype(np.float64) / sample_rate

    return events


# ---------------------------------------------------------------------------
# Phy / Kilosort load
# ---------------------------------------------------------------------------
def load_phy_sorting(kilosort_folder: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load ``(spike_times_samples, spike_clusters)`` from a Phy/Kilosort folder."""
    st = kilosort_folder / "spike_times.npy"
    sc = kilosort_folder / "spike_clusters.npy"
    if not st.exists() or not sc.exists():
        raise FileNotFoundError(
            f"Missing spike_times.npy or spike_clusters.npy in: {kilosort_folder}")

    spike_times = np.load(str(st)).squeeze().astype(np.int64)
    spike_clusters = np.load(str(sc)).squeeze().astype(np.int64)
    if spike_times.shape[0] != spike_clusters.shape[0]:
        raise ValueError("spike_times and spike_clusters length mismatch")
    return spike_times, spike_clusters


def load_cluster_info(kilosort_folder: Path) -> pd.DataFrame:
    """Load ``cluster_info.tsv``, normalising Phy's varying column names."""
    ci = kilosort_folder / "cluster_info.tsv"
    if not ci.exists():
        raise FileNotFoundError(f"Missing cluster_info.tsv in: {kilosort_folder}")

    df = pd.read_csv(ci, sep="\t")
    if "cluster_id" not in df.columns:
        if "id" not in df.columns:
            raise ValueError("cluster_info.tsv must contain cluster_id (or id)")
        df = df.rename(columns={"id": "cluster_id"})

    if "group" not in df.columns:
        if "KSLabel" in df.columns:
            df = df.rename(columns={"KSLabel": "group"})
        else:
            df["group"] = "unspecified"
    return df


# ---------------------------------------------------------------------------
# Core spike computations
# ---------------------------------------------------------------------------
def spikes_for_unit_sec(spike_times_samp: np.ndarray, spike_clusters: np.ndarray,
                        unit_id: int, fs: float) -> np.ndarray:
    """One unit's spike times, converted from samples to seconds."""
    return spike_times_samp[spike_clusters == unit_id].astype(np.float64) / fs


def count_spikes_in_window(spike_times_sec_sorted: np.ndarray,
                           t0: float, t1: float) -> int:
    """Spike count in ``[t0, t1)``. Input must be sorted."""
    left = np.searchsorted(spike_times_sec_sorted, t0, side="left")
    right = np.searchsorted(spike_times_sec_sorted, t1, side="left")
    return int(right - left)


def per_trial_rates(spike_times_sec_sorted: np.ndarray, event_times_sec: np.ndarray,
                    window: Tuple[float, float]) -> np.ndarray:
    """Firing rate (Hz) in ``window`` relative to each event."""
    w0, w1 = window
    dur = w1 - w0
    if dur <= 0:
        raise ValueError("window duration must be > 0")

    return np.array(
        [count_spikes_in_window(spike_times_sec_sorted, ev + w0, ev + w1) / dur
         for ev in event_times_sec],
        dtype=np.float64,
    )


def build_units_table(cluster_info: pd.DataFrame,
                      depth_ranges: dict | None) -> pd.DataFrame:
    """
    Annotate each cluster with its cortical region from its depth on the shank.

    Depth ranges are per-rat (they follow the actual insertion geometry) and come
    from the config. A cluster falling in both ranges is flagged
    ``border_overlap`` rather than silently assigned — that means the boundaries
    need re-checking against histology.
    """
    df = cluster_info.copy()
    df["cluster_id"] = df["cluster_id"].astype(int)
    df["group"] = df["group"].astype(str)
    df["region"] = "unknown"

    depth_col = next((c for c in ("depth", "depth_um", "Depth") if c in df.columns), None)
    if depth_col is None or depth_ranges is None:
        return df

    d = df[depth_col].astype(float).values
    df["depth_um_used"] = d

    gc_lo, gc_hi = depth_ranges["GC"]
    s1_lo, s1_hi = depth_ranges["S1"]
    in_gc = (d >= gc_lo) & (d <= gc_hi)
    in_s1 = (d >= s1_lo) & (d <= s1_hi)

    df.loc[in_gc, "region"] = "GC"
    df.loc[in_s1, "region"] = "S1"
    df.loc[in_gc & in_s1, "region"] = "border_overlap"

    return df


# ---------------------------------------------------------------------------
# Responsivity: MaxStat 4-window permutation test
# ---------------------------------------------------------------------------
def _t_stat_1d(x: np.ndarray) -> float:
    """One-sample t statistic against 0. Returns 0 if undegenerate/too few trials."""
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 3:
        return 0.0
    s = float(np.std(x, ddof=1))
    if s == 0:
        return 0.0
    return float(np.mean(x)) / (s / np.sqrt(n))


def responsivity_gate_four_windows_maxstat(
    units: pd.DataFrame,
    spike_times_samp: np.ndarray,
    spike_clusters: np.ndarray,
    fs: float,
    events: Dict[str, np.ndarray],
    baseline_win: Tuple[float, float],
    response_windows: List[Tuple[float, float]],
    alpha: float,
    n_perm: int,
    two_sided: bool,
    rng_seed: int,
    min_peak_delta_hz: float,
    only_group: str = "good",
) -> pd.DataFrame:
    """
    Permutation responsivity test over four fixed response windows.

    For each unit x condition, the per-trial baseline-subtracted rate change is
    computed in each of the 4 windows, and a one-sample t statistic taken per
    window. The test statistic is the MAXIMUM |t| over the four. Its null is built
    by randomly flipping the sign of each trial's delta (valid under the null of
    no time-locked change) and recomputing the same maximum — so the p-value is
    already corrected for having looked at four windows.

    A unit is significant if the permutation p is below ``alpha`` AND the peak mean
    rate change reaches ``min_peak_delta_hz``.
    """
    df = units[units["group"].astype(str).str.lower() == only_group.lower()].copy()

    if len(response_windows) != 4:
        raise ValueError("response_windows must contain exactly 4 windows")

    rng = np.random.default_rng(int(rng_seed))
    conds = list(events.keys())
    rows: List[dict] = []

    base0, base1 = float(baseline_win[0]), float(baseline_win[1])
    base_dur = base1 - base0
    if base_dur <= 0:
        raise ValueError("baseline_window must have end > start")

    resp_wins = [(float(a), float(b)) for a, b in response_windows]
    resp_durs = [b - a for a, b in resp_wins]
    if any(d <= 0 for d in resp_durs):
        raise ValueError("all response windows must have end > start")

    for unit_id in df["cluster_id"].astype(int).tolist():
        spk = np.sort(spikes_for_unit_sec(spike_times_samp, spike_clusters, unit_id, fs))

        per_cond: List[dict] = []
        for cond in conds:
            ev = events[cond]
            n_trials = int(len(ev))
            if n_trials < 3:
                per_cond.append({
                    "unit_id": int(unit_id), "condition": str(cond),
                    "n_trials": n_trials, "p_maxstat": 1.0, "sig": False,
                    "best_window": -1, "peak_abs_delta_hz": np.nan,
                    "note": "too_few_trials",
                })
                continue

            base_rates = np.array(
                [count_spikes_in_window(spk, t + base0, t + base1) / base_dur for t in ev])

            deltas = np.zeros((n_trials, 4), dtype=float)
            for w, (w0, w1) in enumerate(resp_wins):
                for i, t_ev in enumerate(ev):
                    resp = count_spikes_in_window(spk, t_ev + w0, t_ev + w1) / resp_durs[w]
                    deltas[i, w] = resp - base_rates[i]

            t_obs = np.array([_t_stat_1d(deltas[:, w]) for w in range(4)])
            Tmax_obs = float(np.max(np.abs(t_obs)) if two_sided else np.max(t_obs))

            df_t = n_trials - 1
            p_unc = (2.0 * t_dist.sf(np.abs(t_obs), df=df_t) if two_sided
                     else t_dist.sf(t_obs, df=df_t))

            Tmax_null = np.zeros(int(n_perm), dtype=float)
            for k in range(int(n_perm)):
                # Sign-flipping each trial's delta is the exact null for "no
                # time-locked change": under H0 the sign of a delta is arbitrary.
                signs = rng.choice([-1.0, 1.0], size=(n_trials, 1), replace=True)
                t_perm = np.array([_t_stat_1d((deltas * signs)[:, w]) for w in range(4)])
                Tmax_null[k] = float(np.max(np.abs(t_perm)) if two_sided else np.max(t_perm))

            p_maxstat = (1.0 + float(np.sum(Tmax_null >= Tmax_obs))) / (1.0 + float(n_perm))

            mean_deltas = deltas.mean(axis=0)
            peak_abs_delta = float(np.max(np.abs(mean_deltas)))
            sig = (p_maxstat < float(alpha)) and (peak_abs_delta >= float(min_peak_delta_hz))

            row = {
                "unit_id": int(unit_id), "condition": str(cond), "n_trials": n_trials,
                "p_maxstat": float(p_maxstat), "sig": bool(sig),
                "peak_abs_delta_hz": peak_abs_delta,
                "best_window": int(np.argmax(np.abs(mean_deltas))),
                "alpha": float(alpha), "n_perm": int(n_perm), "two_sided": bool(two_sided),
                "rng_seed": int(rng_seed), "min_peak_delta_hz": float(min_peak_delta_hz),
                "baseline_win_s": f"[{base0},{base1}]",
                "response_windows_s": str(resp_wins),
                "note": "",
            }
            for w in range(4):
                row[f"t_w{w}"] = float(t_obs[w])
                row[f"p_w{w}_unc"] = float(p_unc[w])
                row[f"delta_w{w}_hz"] = float(mean_deltas[w])
            per_cond.append(row)

        # A unit enters the population if it responds to ANY condition.
        responsive_any = any(r.get("sig", False) for r in per_cond)
        for r in per_cond:
            r["responsive_any"] = bool(responsive_any)
            rows.append(r)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Responsivity: ZETA test
# ---------------------------------------------------------------------------
def _import_zetapy(resp_cfg: dict):
    """
    Import ``zetatest``, either from the installed package or from a local checkout
    (``zetapy_import: local`` + ``zetapy_local_path`` pointing at the folder that
    CONTAINS the ``zetapy`` package).
    """
    import sys

    if str(resp_cfg.get("zetapy_import", "pip")).strip().lower() == "local":
        local_path = str(resp_cfg.get("zetapy_local_path", "")).strip()
        if not local_path:
            raise RuntimeError("zetapy_import=local but zetapy_local_path is empty.")
        p = Path(local_path).expanduser()
        if not p.exists():
            raise RuntimeError(f"zetapy_local_path does not exist: {p}")
        sys.path.insert(0, str(p.resolve()))

    try:
        from zetapy.main import zetatest
    except Exception as e:
        raise RuntimeError(
            "Failed to import zetapy. Either `pip install zetapy`, or set "
            "responsivity.zetapy_import=local and responsivity.zetapy_local_path."
        ) from e

    return zetatest


def responsivity_gate_zetapy(
    units: pd.DataFrame,
    spike_times_samp: np.ndarray,
    spike_clusters: np.ndarray,
    fs: float,
    events: Dict[str, np.ndarray],
    baseline_win: Tuple[float, float],
    alpha: float,
    use_max_dur_s: float,
    resamp_num: int,
    jitter_size: float,
    stitch: bool,
    direct_quantile: bool,
    restrict_range_s: Tuple[float, float],
    min_delta_hz: float,
    min_trials: int,
    only_group: str,
    resp_cfg: dict,
) -> pd.DataFrame:
    """
    ZETA-test responsivity, per unit x condition.

    ZETA (Montijn et al. 2021) compares the cumulative spike density around the
    stimulus against a jittered null, with no response window and no bin size to
    choose — so, unlike a windowed test, it cannot be tuned (even unconsciously)
    to the window where the response looks best.

    Significance requires ``p_zeta < alpha`` AND a mean rate change of at least
    ``min_delta_hz`` between baseline and the ``[0, use_max_dur_s]`` response
    window: statistical reliability alone does not make a response meaningful.
    """
    zetatest = _import_zetapy(resp_cfg)

    df = units[units["group"].astype(str).str.lower() == only_group.lower()].copy()
    conds = list(events.keys())
    rows: List[dict] = []

    base0, base1 = float(baseline_win[0]), float(baseline_win[1])
    base_dur = base1 - base0
    if base_dur <= 0:
        raise ValueError("baseline_window must have end > start")

    dur = float(use_max_dur_s)
    if dur <= 0:
        raise ValueError("use_max_dur_s must be > 0")

    rr0, rr1 = float(restrict_range_s[0]), float(restrict_range_s[1])

    for unit_id in df["cluster_id"].astype(int).tolist():
        spk = np.sort(spikes_for_unit_sec(spike_times_samp, spike_clusters, unit_id, fs))

        per_cond: List[dict] = []
        for cond in conds:
            ev = events[cond]
            n_trials = int(len(ev))

            if n_trials < int(min_trials):
                per_cond.append({
                    "unit_id": int(unit_id), "condition": str(cond),
                    "n_trials": n_trials, "p_zeta": 1.0, "dblZETA": np.nan,
                    "latency_zeta_s": np.nan, "sig": False,
                    "baseline_mean_hz": np.nan, "response_mean_hz": np.nan,
                    "delta_hz": np.nan, "note": "too_few_trials",
                })
                continue

            # Baseline and response means, for the effect-size gate.
            base_rates = np.array(
                [count_spikes_in_window(spk, t + base0, t + base1) / base_dur for t in ev])
            resp_rates = np.array(
                [count_spikes_in_window(spk, t, t + dur) / dur for t in ev])

            base_mean = float(np.mean(base_rates))
            resp_mean = float(np.mean(resp_rates))
            delta_hz = resp_mean - base_mean

            try:
                p_zeta, dZETA, _ = zetatest(
                    vecSpikeTimes=spk.astype(float),
                    arrEventTimes=np.asarray(ev, dtype=float),
                    dblUseMaxDur=float(dur),
                    intResampNum=int(resamp_num),
                    boolPlot=False,
                    dblJitterSize=float(jitter_size),
                    tplRestrictRange=(rr0, rr1),
                    boolStitch=bool(stitch),
                    boolDirectQuantile=bool(direct_quantile),
                    boolReturnRate=False,
                )
                p_zeta = float(p_zeta) if np.isfinite(p_zeta) else 1.0
                dblZETA = float(dZETA.get("dblZETA", np.nan)) if isinstance(dZETA, dict) else np.nan
                lat = dZETA.get("dblLatencyZETA", np.nan) if isinstance(dZETA, dict) else np.nan
                latency = float(lat) if (lat is not None and np.isfinite(lat)) else np.nan
            except Exception as e:
                # A single failed unit must not abort the session; it is recorded
                # as non-responsive and logged.
                logging.exception(f"ZETA failed for unit {unit_id} cond {cond}: {e}")
                p_zeta, dblZETA, latency = 1.0, np.nan, np.nan

            sig = (p_zeta < float(alpha)) and (abs(delta_hz) >= float(min_delta_hz))

            per_cond.append({
                "unit_id": int(unit_id), "condition": str(cond), "n_trials": n_trials,
                "p_zeta": float(p_zeta), "dblZETA": float(dblZETA),
                "latency_zeta_s": float(latency),
                "baseline_mean_hz": base_mean, "response_mean_hz": resp_mean,
                "delta_hz": float(delta_hz), "sig": bool(sig),
                "alpha": float(alpha), "use_max_dur_s": dur,
                "resamp_num": int(resamp_num), "jitter_size": float(jitter_size),
                "stitch": bool(stitch), "direct_quantile": bool(direct_quantile),
                "restrict_range_s": f"[{rr0},{rr1}]",
                "min_delta_hz": float(min_delta_hz),
                "baseline_win_s": f"[{base0},{base1}]",
                "note": "",
            })

        responsive_any = any(r.get("sig", False) for r in per_cond)
        for r in per_cond:
            r["responsive_any"] = bool(responsive_any)
            rows.append(r)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Baseline stability
# ---------------------------------------------------------------------------
def check_baseline_stability(
    units_df: pd.DataFrame,
    spike_times_samp: np.ndarray,
    spike_clusters: np.ndarray,
    fs: float,
    events_by_condition: Dict[str, np.ndarray],
    baseline_win: Tuple[float, float],
    alpha: float = 0.05,
    min_trials: int = 3,
    only_group: str = "good",
) -> Tuple[List[int], pd.DataFrame]:
    """
    Drop units whose PRE-STIMULUS firing rate differs between the low- and
    high-concentration blocks.

    Concentration is blocked in time, so such a difference cannot be a taste
    response — it is drift or lost isolation, and would masquerade as a
    concentration effect downstream. A unit is kept only if BOTH a Welch t-test
    (sensitive to a mean shift) and a Mann-Whitney U (sensitive to a distribution
    shift, robust to the skew typical of firing rates) return p >= alpha. Units
    with too few trials in either block cannot be tested and are kept.

    Returns ``(stable_unit_ids, per_unit_stats_df)``.
    """
    good_units = units_df[
        units_df["group"].str.lower() == only_group.lower()]["cluster_id"].tolist()

    base_dur = baseline_win[1] - baseline_win[0]
    if base_dur <= 0:
        raise ValueError(f"baseline_win must be (negative, 0), got {baseline_win}")

    low_conds = [c for c in events_by_condition if c.endswith("_low")]
    high_conds = [c for c in events_by_condition if c.endswith("_high")]
    low_onsets = (np.concatenate([events_by_condition[c] for c in low_conds])
                  if low_conds else np.array([]))
    high_onsets = (np.concatenate([events_by_condition[c] for c in high_conds])
                   if high_conds else np.array([]))

    stable_ids: List[int] = []
    stat_rows: List[dict] = []

    for unit_id in good_units:
        unit_spikes = spike_times_samp[spike_clusters == unit_id] / fs

        def _rates(onsets: np.ndarray) -> np.ndarray:
            return np.array([
                np.sum((unit_spikes >= o + baseline_win[0])
                       & (unit_spikes < o + baseline_win[1])) / base_dur
                for o in onsets
            ])

        low_rates = _rates(low_onsets)
        high_rates = _rates(high_onsets)

        if len(low_rates) < min_trials or len(high_rates) < min_trials:
            stable_ids.append(unit_id)
            stat_rows.append({
                "unit_id": int(unit_id), "stable": True,
                "p_ttest": np.nan, "p_mannwhitney": np.nan,
                "mean_baseline_low_hz": float(np.mean(low_rates)) if len(low_rates) else np.nan,
                "mean_baseline_high_hz": float(np.mean(high_rates)) if len(high_rates) else np.nan,
            })
            continue

        p_t = np.nan
        p_mw = np.nan
        try:
            _, p_t = ttest_ind(low_rates, high_rates, equal_var=False,
                               alternative="two-sided", nan_policy="omit")
        except Exception:
            pass
        try:
            _, p_mw = mannwhitneyu(low_rates, high_rates, alternative="two-sided")
        except Exception:
            pass

        # A test that could not be computed does not vouch for stability, so a NaN
        # p-value fails the gate rather than passing it by default.
        is_stable = ((not np.isnan(p_t)) and p_t >= alpha
                     and (not np.isnan(p_mw)) and p_mw >= alpha)
        if is_stable:
            stable_ids.append(unit_id)

        stat_rows.append({
            "unit_id": int(unit_id), "stable": bool(is_stable),
            "p_ttest": float(p_t) if not np.isnan(p_t) else np.nan,
            "p_mannwhitney": float(p_mw) if not np.isnan(p_mw) else np.nan,
            "mean_baseline_low_hz": float(np.mean(low_rates)),
            "mean_baseline_high_hz": float(np.mean(high_rates)),
        })

    return stable_ids, pd.DataFrame(stat_rows)


# ---------------------------------------------------------------------------
# 2-way ANOVA per epoch
# ---------------------------------------------------------------------------
def anova_per_epoch(
    responsive_units: List[int],
    spike_times_samp: np.ndarray,
    spike_clusters: np.ndarray,
    fs: float,
    events: Dict[str, np.ndarray],
    condition_factors: Dict[str, dict],
    epoch_win: Tuple[float, float],
) -> pd.DataFrame:
    """
    Per-unit 2-way ANOVA, ``rate ~ taste * concentration``, on one epoch's trials.

    The design is only estimable if the session actually contains every tastant,
    both concentrations, and at least one trial in each taste x conc cell. Rather
    than fit a rank-deficient model and report a meaningless p-value, a unit
    failing any of those checks is emitted with NaN p-values and a ``note``
    recording exactly why — so an incomplete session is visible, not silent.
    """
    expected_tastes = {fac["taste"] for fac in condition_factors.values()}
    expected_concs = {fac["concentration"] for fac in condition_factors.values()}

    rows: List[dict] = []
    for unit_id in responsive_units:
        spk = np.sort(spikes_for_unit_sec(spike_times_samp, spike_clusters, unit_id, fs))

        def _skip(note: str) -> dict:
            return {"unit_id": unit_id, "p_taste": np.nan, "p_conc": np.nan,
                    "p_interaction": np.nan, "note": note}

        all_rates, tastes, concs = [], [], []
        for cond, ev in events.items():
            if cond not in condition_factors:
                continue
            rates = per_trial_rates(spk, ev, epoch_win)
            fac = condition_factors[cond]
            all_rates.append(rates)
            tastes.extend([fac["taste"]] * len(rates))
            concs.extend([fac["concentration"]] * len(rates))

        if not all_rates:
            rows.append(_skip("no_events"))
            continue

        df = pd.DataFrame({"rate": np.concatenate(all_rates),
                           "taste": tastes, "conc": concs})

        missing_tastes = sorted(expected_tastes - set(df["taste"].unique()))
        if missing_tastes:
            rows.append(_skip(f"skip_missing_tastes:{','.join(missing_tastes)}"))
            continue

        missing_concs = sorted(expected_concs - set(df["conc"].unique()))
        if missing_concs:
            rows.append(_skip(f"skip_missing_concs:{','.join(missing_concs)}"))
            continue

        if (pd.crosstab(df["taste"], df["conc"]) == 0).any().any():
            rows.append(_skip("skip_incomplete_cells"))
            continue

        if df["rate"].nunique() < 2:
            rows.append(_skip("no_variability"))
            continue

        try:
            model = smf.ols("rate ~ C(taste) * C(conc)", data=df).fit()
            aov = sm.stats.anova_lm(model, typ=2)

            def get_p(term: str) -> float:
                return float(aov.loc[term, "PR(>F)"]) if term in aov.index else np.nan

            rows.append({
                "unit_id": unit_id,
                "p_taste": get_p("C(taste)"),
                "p_conc": get_p("C(conc)"),
                "p_interaction": get_p("C(taste):C(conc)"),
                "note": "",
            })
        except Exception as e:
            rows.append(_skip(f"anova_failed:{type(e).__name__}"))

    return pd.DataFrame(rows)


def barplot(x_labels: List[str], counts: List[int], title: str, out_path: Path) -> None:
    """Simple count-per-epoch bar figure."""
    plt.figure()
    plt.bar(x_labels, counts)
    plt.xticks(rotation=45, ha="right")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# ---------------------------------------------------------------------------
# Per-session runner
# ---------------------------------------------------------------------------
@dataclass
class SessionPaths:
    session_folder: Path
    kilosort4: Path
    nidq_bin: Path
    nidq_meta: Path


def find_session_paths(session_folder: Path) -> SessionPaths:
    """Locate the Kilosort folder and the single NIDQ bin/meta pair of a session."""
    ks = session_folder / "kilosort4"
    if not ks.exists():
        raise FileNotFoundError(f"Missing kilosort4 folder: {ks}")

    nidq_bins = sorted(session_folder.glob("*_t0.nidq.bin"))
    nidq_metas = sorted(session_folder.glob("*_t0.nidq.meta"))
    if len(nidq_bins) != 1 or len(nidq_metas) != 1:
        raise FileNotFoundError(
            f"Expected exactly one *_t0.nidq.bin and one *_t0.nidq.meta in {session_folder}")

    return SessionPaths(session_folder, ks, nidq_bins[0], nidq_metas[0])


def run_one_session(cfg: dict, session_folder: Path, out_session: Path) -> dict:
    """Run the full pipeline on one session and write its tables and figures."""
    ensure_dir(out_session / "tables")
    ensure_dir(out_session / "figures")

    spk_times_samp, spk_clusters = load_phy_sorting(session_folder / "kilosort4")
    cluster_info = load_cluster_info(session_folder / "kilosort4")

    fs = float(cfg.get("sampling_rate_hz", 30000))
    units = build_units_table(cluster_info, cfg.get("depth_ranges_um", None))
    units.to_csv(out_session / "tables" / "units.csv", index=False)

    line_to_condition = {int(k): v for k, v in cfg["digital_line_to_condition"].items()}
    paths = find_session_paths(session_folder)
    events = extract_events_from_nidq(paths.nidq_bin, paths.nidq_meta, line_to_condition)

    events_dir = out_session / "events"
    ensure_dir(events_dir)
    for cond, arr in events.items():
        np.savetxt(events_dir / f"{cond}.txt", arr, fmt="%.6f")

    resp_cfg = cfg["responsivity"]
    method = str(resp_cfg.get("method", "zetapy")).strip().lower()
    only_group = str(resp_cfg.get("only_group", "good"))
    baseline_win = (float(resp_cfg["baseline_window_s"][0]),
                    float(resp_cfg["baseline_window_s"][1]))

    # --- Baseline stability gate (runs BEFORE responsivity, to keep drifting
    # --- units out of the test entirely).
    bs_cfg = cfg.get("baseline_stability", {})
    n_good = int((units["group"].astype(str).str.lower() == only_group.lower()).sum())

    if bs_cfg.get("enabled", True):
        bs_win_raw = bs_cfg.get("baseline_window_s", [-1.0, 0.0])
        stable_ids, bs_stats_df = check_baseline_stability(
            units_df=units,
            spike_times_samp=spk_times_samp,
            spike_clusters=spk_clusters,
            fs=fs,
            events_by_condition=events,
            baseline_win=(float(bs_win_raw[0]), float(bs_win_raw[1])),
            alpha=float(bs_cfg.get("alpha", 0.05)),
            min_trials=int(bs_cfg.get("min_trials", 3)),
            only_group=only_group,
        )
        bs_stats_df.to_csv(out_session / "tables" / "baseline_stability.csv", index=False)

        good_mask = units["group"].astype(str).str.lower() == only_group.lower()
        keep_mask = (~good_mask) | (units["cluster_id"].astype(int).isin(set(stable_ids)))
        units = units[keep_mask].copy()

        logging.info(f"Baseline stability: {n_good} good -> {len(stable_ids)} stable; "
                     f"testing responsivity on {len(stable_ids)} units")
    else:
        logging.info(f"Baseline stability disabled; testing responsivity on {n_good} good units")

    # --- Responsivity gate
    if method == "zetapy":
        rr = resp_cfg.get("restrict_range_s", [-np.inf, np.inf])
        resp_df = responsivity_gate_zetapy(
            units=units,
            spike_times_samp=spk_times_samp,
            spike_clusters=spk_clusters,
            fs=fs,
            events=events,
            baseline_win=baseline_win,
            alpha=float(resp_cfg.get("alpha", 0.01)),
            use_max_dur_s=float(resp_cfg.get("use_max_dur_s", 2.0)),
            resamp_num=int(resp_cfg.get("resamp_num", 200)),
            jitter_size=float(resp_cfg.get("jitter_size", 2.0)),
            stitch=bool(resp_cfg.get("stitch", True)),
            direct_quantile=bool(resp_cfg.get("direct_quantile", False)),
            restrict_range_s=(float(rr[0]), float(rr[1])),
            min_delta_hz=float(resp_cfg.get("min_delta_hz", 1.0)),
            min_trials=int(resp_cfg.get("min_trials", 3)),
            only_group=only_group,
            resp_cfg=resp_cfg,
        )
    elif method == "maxstat":
        resp_df = responsivity_gate_four_windows_maxstat(
            units=units,
            spike_times_samp=spk_times_samp,
            spike_clusters=spk_clusters,
            fs=fs,
            events=events,
            baseline_win=baseline_win,
            response_windows=[(float(a), float(b))
                              for a, b in resp_cfg["response_windows_s"]],
            alpha=float(resp_cfg.get("alpha", 0.01)),
            n_perm=int(resp_cfg.get("n_perm", 1000)),
            two_sided=bool(resp_cfg.get("two_sided", True)),
            rng_seed=int(resp_cfg.get("rng_seed", 0)),
            min_peak_delta_hz=float(resp_cfg.get("min_peak_delta_hz", 1.0)),
            only_group=only_group,
        )
    else:
        raise ValueError(f"Unknown responsivity.method: {method}. Use 'zetapy' or 'maxstat'.")

    resp_df.to_csv(out_session / "tables" / "responsivity.csv", index=False)

    responsive_units = (
        resp_df.groupby("unit_id")["responsive_any"].max().reset_index()
        .query("responsive_any == True")["unit_id"].astype(int).tolist()
    )

    # --- 2-way ANOVA per epoch
    condition_factors = cfg["condition_factors"]
    epochs_cfg = cfg.get("epochs_windows_s")
    if epochs_cfg is None:
        logging.warning("Config missing 'epochs_windows_s'; using default epoch windows.")
        epochs_cfg = {"early": [0.0, 0.2], "middle": [0.2, 0.8],
                      "late": [0.8, 1.5], "full": [0.0, 1.5]}

    alpha_anova = float(cfg.get("anova_alpha", 0.05))

    summary_rows = []
    for epoch_name, win in epochs_cfg.items():
        aov = anova_per_epoch(
            responsive_units=responsive_units,
            spike_times_samp=spk_times_samp,
            spike_clusters=spk_clusters,
            fs=fs,
            events=events,
            condition_factors=condition_factors,
            epoch_win=(float(win[0]), float(win[1])),
        )
        aov.to_csv(out_session / "tables" / f"anova_{epoch_name}.csv", index=False)

        summary_rows.append({
            "epoch": epoch_name,
            "n_units": int(aov.shape[0]),
            "taste_sig": int(np.sum(aov["p_taste"] < alpha_anova)),
            "conc_sig": int(np.sum(aov["p_conc"] < alpha_anova)),
            "interaction_sig": int(np.sum(aov["p_interaction"] < alpha_anova)),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_session / "tables" / "anova_summary_counts.csv", index=False)

    barplot(
        x_labels=summary_df["epoch"].astype(str).tolist(),
        counts=summary_df["taste_sig"].astype(int).tolist(),
        title="Taste-selective units by epoch",
        out_path=out_session / "figures" / "taste_sig_by_epoch.png",
    )

    return {
        "session": session_folder.name,
        "n_good_units": int((units["group"].astype(str).str.lower() == only_group.lower()).sum()),
        "n_responsive_units": len(responsive_units),
        "responsivity_method": method,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Per-rat Neuropixels taste preprocessing pipeline.")
    ap.add_argument("--config", required=True,
                    help="YAML config; see configs/example_rat.yaml")
    args = ap.parse_args()

    cfg_path = Path(args.config).expanduser().resolve()
    cfg = load_config(cfg_path)

    rat_name = cfg["rat_name"]
    rat_root = Path(cfg["rat_root"]).expanduser()
    out_rat = Path(cfg["output_root"]).expanduser() / rat_name

    ensure_dir(out_rat)
    setup_logging(out_rat / "logs" / "run.log")
    logging.info(f"Rat: {rat_name} | root: {rat_root} | config: {cfg_path}")

    save_used_config(cfg, out_rat / "config_used.json")

    session_globs = cfg.get("session_globs",
                            [f"{rat_name}_D*_g[01]", f"{rat_name}_d*_g[01]"])
    all_sessions = sorted(
        {p for g in session_globs for p in rat_root.glob(g) if p.is_dir()},
        key=lambda x: x.name.lower(),
    )
    if not all_sessions:
        raise FileNotFoundError(f"No sessions found in {rat_root} with globs: {session_globs}")

    prefer_new = bool(cfg.get("prefer_new_sessions", True))
    chosen_sessions = choose_best_sessions(all_sessions, prefer_new=prefer_new)
    logging.info(f"Found {len(all_sessions)} session folders, "
                 f"chose {len(chosen_sessions)} (prefer_new={prefer_new})")
    for s in chosen_sessions:
        logging.info(f"  using session: {s.name}")

    out_sessions = out_rat / "sessions"
    ensure_dir(out_sessions)

    rat_summary_rows = []
    for session_folder in chosen_sessions:
        out_session = out_sessions / session_folder.name
        ensure_dir(out_session)

        logging.info(f"=== Running session: {session_folder.name} ===")
        try:
            rat_summary_rows.append(run_one_session(cfg, session_folder, out_session))
        except Exception as e:
            # One bad session must not lose the whole rat's run.
            logging.exception(f"Session failed: {session_folder.name} | {e}")
            continue

    ensure_dir(out_rat / "rat_summary")
    pd.DataFrame(rat_summary_rows).to_csv(
        out_rat / "rat_summary" / "rat_sessions_summary.csv", index=False)

    logging.info("DONE")


if __name__ == "__main__":
    main()
