"""
Per-unit raster + PSTH figures for good ∩ responsive neurons.

Scientific rationale
--------------------
Before any population-level analysis (decoding, HMM, spike-train distances) is
worth trusting, the single-neuron responses it rests on should be inspected by
eye. This module produces two figures per unit, and the pair is the point — each
sorts the SAME trials differently, and the difference between them is diagnostic.

**A. by_condition/** — trials grouped by taste condition, PSTH overlaid per
condition. This is the standard view: it shows whether a neuron distinguishes
tastants or concentrations at all, and in which epoch (early/detection,
middle/identity, late/palatability).

**B. by_delivery/** — the same trials in CHRONOLOGICAL delivery order, with a
second y-axis showing elapsed session time. Grouping by condition averages over
time and therefore *hides* anything that drifts within a session — adaptation,
satiety, habituation, or electrode drift. Plotted chronologically, such effects
appear as a vertical gradient in the raster. Because the low-concentration block
is delivered before the high-concentration block, a marker is drawn at the first
high-concentration trial: a rate change exactly at that line is a concentration
effect, whereas a gradual ramp through the session is adaptation. The two are
confounded in the by-condition view and separable only here.

The PSTH is smoothed with a Gaussian kernel (sigma = 1 bin) purely for legibility;
no analysis reads these figures.

Usage
-----
    python -m src.visualization.plot_psth_raster \
        --rat_dir /path/to/data/<RAT_ID> \
        --session <RAT_ID>_d1_g0,<RAT_ID>_d2_g0 \
        --out_dir /path/to/output/<RAT_ID>/psth
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..common.io import (find_analysis_tables_dir, find_kilosort_dir,
                         load_onsets_by_condition, load_spikes, setup_logging)
from ..common.units import select_units

CONDITION_IDS = [1, 2, 3, 4, 5, 7]
ID_TO_CONDITION = {
    1: "quinine_low",  2: "quinine_high",
    3: "dena_low",     4: "dena_high",
    5: "prop_low",     7: "prop_high",
}

# Low/high pairs share a hue family so a concentration effect reads at a glance.
COND_ORDER = ["quinine_low", "quinine_high", "dena_low", "dena_high",
              "prop_low", "prop_high"]
COND_COLORS = {
    "quinine_low":  "#d62728",
    "quinine_high": "#8b0000",
    "dena_low":     "#ff7f0e",
    "dena_high":    "#9467bd",
    "prop_low":     "#2ca02c",
    "prop_high":    "#1f77b4",
}

log = setup_logging()


def build_spikes_by_unit(spike_seconds: np.ndarray, spike_clusters: np.ndarray,
                         selected_units: list[int]) -> dict[int, np.ndarray]:
    """
    Split spikes by unit in a single sort pass.

    Sorting once by cluster id and slicing with searchsorted is O(n log n) total,
    versus one full boolean scan of every spike per unit.
    """
    order = np.argsort(spike_clusters, kind="stable")
    sc_sorted = spike_clusters[order]
    ss_sorted = spike_seconds[order]

    spikes_by_unit = {}
    for uid in selected_units:
        lo = np.searchsorted(sc_sorted, uid, "left")
        hi = np.searchsorted(sc_sorted, uid, "right")
        spikes_by_unit[uid] = np.sort(ss_sorted[lo:hi])
    return spikes_by_unit


def compute_psth(spikes: np.ndarray, onsets, window: tuple[float, float],
                 bin_ms: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Trial-averaged firing rate (Hz) in ``window``, Gaussian-smoothed.

    Returns ``(bin_centers_s, rates_hz)``.
    """
    t0, t1 = window
    bin_s = bin_ms / 1000.0
    bins = np.arange(t0, t1 + bin_s * 0.5, bin_s)
    centers = 0.5 * (bins[:-1] + bins[1:])

    n = len(onsets)
    if n == 0:
        return centers, np.zeros(len(centers))

    rel_parts = []
    for onset in onsets:
        lo = np.searchsorted(spikes, onset + t0, "left")
        hi = np.searchsorted(spikes, onset + t1, "right")
        if hi > lo:
            rel_parts.append(spikes[lo:hi] - onset)

    counts = (np.histogram(np.concatenate(rel_parts), bins=bins)[0].astype(float)
              if rel_parts else np.zeros(len(bins) - 1))

    rates = counts / (n * bin_s)
    return centers, gaussian_filter1d(rates, sigma=1.0)


def _spikes_in_trial(spikes: np.ndarray, onset: float,
                     window: tuple[float, float]) -> np.ndarray:
    """Spike times of one trial, relative to its onset."""
    t0, t1 = window
    lo = np.searchsorted(spikes, onset + t0, "left")
    hi = np.searchsorted(spikes, onset + t1, "right")
    return spikes[lo:hi] - onset


def _raster_yticks(n_trials: int) -> tuple[list[float], list[str]]:
    """Tick positions/labels at trial 1, 10, 20, ... (trial t occupies row t-1)."""
    labels = [1] + list(range(10, n_trials + 1, 10))
    return [t - 0.5 for t in labels], [str(t) for t in labels]


def _draw_psth(ax, spikes: np.ndarray, trials_by_cond: dict[str, list[float]],
               window: tuple[float, float], bin_ms: int) -> None:
    """PSTH panel: one smoothed rate curve per condition. Shared by both figures."""
    handles = []
    for cond in COND_ORDER:
        onsets = trials_by_cond.get(cond, [])
        if not onsets:
            continue
        centers, rates = compute_psth(spikes, onsets, window, bin_ms)
        ax.plot(centers, rates, color=COND_COLORS[cond], linewidth=1.4)
        handles.append(mpatches.Patch(color=COND_COLORS[cond], label=cond))

    ax.axvline(0, color="k", linewidth=1.2, linestyle="--")
    ax.set_xlabel("time from delivery (s)", fontsize=9)
    ax.set_ylabel("Firing rate (Hz)", fontsize=9)
    ax.set_xlim(*window)
    leg = ax.legend(handles=handles, fontsize=7, ncol=2, loc="upper right")
    leg.get_frame().set_visible(False)


def _new_figure():
    """Raster panel above, PSTH panel below, sharing the time axis."""
    fig = plt.figure(figsize=(10, 8))
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.06)
    ax_r = fig.add_subplot(gs[0])
    ax_p = fig.add_subplot(gs[1], sharex=ax_r)
    return fig, ax_r, ax_p


def _save(fig, ax_r, out_path: Path) -> None:
    plt.setp(ax_r.get_xticklabels(), visible=False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_by_condition(spikes: np.ndarray, trials_by_cond: dict[str, list[float]],
                      unit_id: int, electrode: int, window: tuple[float, float],
                      bin_ms: int, out_path: Path) -> None:
    """Raster with trials blocked by condition, plus the per-condition PSTH."""
    fig, ax_r, ax_p = _new_figure()

    positions, offsets, colors = [], [], []
    row = 0
    for cond in COND_ORDER:
        for onset in trials_by_cond.get(cond, []):
            positions.append(_spikes_in_trial(spikes, onset, window))
            offsets.append(row + 0.5)
            colors.append(COND_COLORS[cond])
            row += 1

    if positions:
        ax_r.eventplot(positions, lineoffsets=offsets, linelengths=0.8,
                       linewidths=0.6, colors=colors)

    tick_pos, tick_labels = _raster_yticks(row)
    ax_r.set_yticks(tick_pos)
    ax_r.set_yticklabels(tick_labels, fontsize=8)
    ax_r.set_ylim(0, row)
    ax_r.invert_yaxis()
    ax_r.axvline(0, color="k", linewidth=1.2, linestyle="--")
    ax_r.set_ylabel("trial (grouped by condition)", fontsize=9)
    ax_r.set_facecolor("white")
    ax_r.set_title(f"Electrode: {electrode}, Cluster: {unit_id}", fontsize=9)

    _draw_psth(ax_p, spikes, trials_by_cond, window, bin_ms)
    _save(fig, ax_r, out_path)


def plot_by_delivery(spikes: np.ndarray, trials_sorted: list[tuple[float, str]],
                     trials_by_cond: dict[str, list[float]], unit_id: int,
                     electrode: int, window: tuple[float, float], bin_ms: int,
                     out_path: Path) -> None:
    """
    Raster with trials in chronological delivery order — reveals within-session
    adaptation that the by-condition view averages away.

    ``trials_sorted`` is ``[(onset_s, condition), ...]`` sorted by onset.
    """
    fig, ax_r, ax_p = _new_figure()

    n_trials = len(trials_sorted)
    t_start = trials_sorted[0][0]

    positions, offsets, colors = [], [], []
    for ti, (onset, cond) in enumerate(trials_sorted):
        positions.append(_spikes_in_trial(spikes, onset, window))
        offsets.append(ti + 0.5)
        colors.append(COND_COLORS[cond])

    if positions:
        ax_r.eventplot(positions, lineoffsets=offsets, linelengths=0.8,
                       linewidths=0.6, colors=colors)

    # Concentration is blocked, not interleaved: mark where the high block starts,
    # so a step at the line (concentration) can be told from a ramp (adaptation).
    high_rows = [ti for ti, (_, c) in enumerate(trials_sorted) if c.endswith("_high")]
    if high_rows:
        split = high_rows[0]
        ax_r.axhline(split, color="k", linewidth=1.5, linestyle="--")
        ax_r.text(window[1] - 0.05, split - 0.8, "high conc. start",
                  fontsize=7, ha="right", va="bottom")

    tick_pos, tick_labels = _raster_yticks(n_trials)
    ax_r.set_yticks(tick_pos)
    ax_r.set_yticklabels(tick_labels, fontsize=8)
    ax_r.set_ylim(0, n_trials)
    ax_r.invert_yaxis()

    # Right-hand axis: elapsed session time, so a drift can be read in seconds.
    ax_r2 = ax_r.twinx()
    ax_r2.set_ylim(n_trials, 0)          # match ax_r's inverted orientation
    step = max(1, n_trials // 9)
    right_rows = list(range(0, n_trials, step))
    ax_r2.set_yticks([r + 0.5 for r in right_rows])
    ax_r2.set_yticklabels([f"+{trials_sorted[r][0] - t_start:.0f}s" for r in right_rows],
                          fontsize=7)
    ax_r2.set_ylabel("elapsed", fontsize=8)

    ax_r.axvline(0, color="k", linewidth=1.2, linestyle="--")
    ax_r.set_ylabel("trial (delivery order)", fontsize=9)
    ax_r.set_facecolor("white")
    ax_r.set_xlim(*window)
    ax_r.set_title(f"Electrode: {electrode}, Cluster: {unit_id}  [delivery order]",
                   fontsize=9)

    _draw_psth(ax_p, spikes, trials_by_cond, window, bin_ms)
    _save(fig, ax_r, out_path)


def process_session(rat_dir: Path, session_name: str, window: tuple[float, float],
                    bin_ms: int, out_dir: Path, electrode: int) -> None:
    """Plot both figures for every good ∩ responsive unit of one session."""
    sess_dir = rat_dir / session_name
    ks_dir = find_kilosort_dir(sess_dir)

    spike_seconds, spike_clusters = load_spikes(ks_dir)
    log.info(f"[{session_name}] Loaded {len(spike_seconds):,} spikes")

    tables_dir = find_analysis_tables_dir(rat_dir, session_name)
    selected_units = sorted(select_units(ks_dir / "cluster_info.tsv",
                                         ks_dir / "cluster_group.tsv",
                                         tables_dir / "responsivity.csv"))
    log.info(f"[{session_name}] {len(selected_units)} good ∩ responsive units")
    if not selected_units:
        log.warning(f"[{session_name}] No selected units — skipping.")
        return

    onsets = load_onsets_by_condition(sess_dir, CONDITION_IDS, ID_TO_CONDITION)
    trials_by_cond = {c: arr.tolist() for c, arr in onsets.items()}

    all_trials = sorted(
        ((t, cond) for cond, ts in trials_by_cond.items() for t in ts),
        key=lambda x: x[0],
    )
    n_low = sum(1 for _, c in all_trials if c.endswith("_low"))
    n_high = len(all_trials) - n_low
    log.info(f"[{session_name}] {len(all_trials)} trials (low={n_low}, high={n_high}), "
             f"span={all_trials[-1][0] - all_trials[0][0]:.0f}s")

    spikes_by_unit = build_spikes_by_unit(spike_seconds, spike_clusters, selected_units)

    sess_out = out_dir / session_name
    t_plot = time.time()
    for i, unit_id in enumerate(selected_units, start=1):
        spikes = spikes_by_unit[unit_id]
        plot_by_condition(spikes, trials_by_cond, unit_id, electrode, window, bin_ms,
                          sess_out / "by_condition" / f"unit_{unit_id:04d}.png")
        plot_by_delivery(spikes, all_trials, trials_by_cond, unit_id, electrode,
                         window, bin_ms,
                         sess_out / "by_delivery" / f"unit_{unit_id:04d}.png")
        log.info(f"[{session_name}] unit {unit_id} ({i}/{len(selected_units)}) saved")

    log.info(f"[{session_name}] Done — {len(selected_units)} x 2 plots in "
             f"{time.time() - t_plot:.0f}s -> {sess_out}")


def _parse_args():
    ap = argparse.ArgumentParser(
        description="Raster + PSTH plots for good ∩ responsive neurons.")
    ap.add_argument("--rat_dir", required=True, help="Folder holding this rat's sessions.")
    ap.add_argument("--session", required=True,
                    help="Session folder name(s), comma-separated.")
    ap.add_argument("--out_dir", default=None,
                    help="Default: <rat_dir>/<session>/psth_plots")
    ap.add_argument("--imec", type=int, default=0, help="Probe index, for figure titles.")
    ap.add_argument("--window", nargs=2, type=float, default=[-0.5, 2.0],
                    metavar=("T0", "T1"), help="Plot window around delivery, in seconds.")
    ap.add_argument("--bin_ms", type=int, default=50, help="PSTH bin width in ms.")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    rat_dir = Path(args.rat_dir)
    sessions = [s.strip() for s in args.session.split(",") if s.strip()]
    window = (float(args.window[0]), float(args.window[1]))

    log.info(f"Sessions to process: {sessions}")
    t_total = time.time()

    for si, session_name in enumerate(sessions, start=1):
        out_dir = (Path(args.out_dir) if args.out_dir
                   else rat_dir / session_name / "psth_plots")
        log.info(f"--- Session {si}/{len(sessions)}: {session_name} ---")
        process_session(rat_dir, session_name, window, args.bin_ms, out_dir, args.imec)

    log.info(f"All {len(sessions)} sessions done in {time.time() - t_total:.0f}s")


if __name__ == "__main__":
    main()
