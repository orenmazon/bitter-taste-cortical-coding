"""
Spike-train-distance / TDA analysis of taste coding, per session and per region.

Scientific rationale
--------------------
The question: do the 6 taste conditions (3 tastants x 2 concentrations) drive
*geometrically distinct* population responses, and is that distinction carried by
firing rate or by precise spike timing?

For each session x region x q x epoch we:

1. Build one binary raster per condition (neurons x concatenated trials, 1 ms bins).
2. Reduce each raster to an H0 persistence barcode under the Victor-Purpura
   metric (see ``vp_tda``), and fill a 6x6 matrix of bottleneck distances
   between conditions.
3. Split the 15 off-diagonal pairs into three families:
       taste pairs   different tastant, SAME concentration
       conc  pairs   same tastant, DIFFERENT concentration
       mixed pairs   both differ (uninterpretable, reported but not tested)
4. A raw between-condition distance is not interpretable on its own: two rasters
   built from *the same* condition are already some distance apart, purely from
   trial-to-trial noise. We therefore measure that noise floor directly with a
   **within-condition split-half bootstrap** — repeatedly split one condition's
   trials in half and compute the bottleneck distance between the two halves —
   and report the

       separation index  SI = (D_between - D_within) / D_within

   which is 0 when a condition contrast is no more separated than noise.
5. Significance comes from a **shuffle null**: trial onsets are permuted across
   condition labels (preserving the number of trials per condition), destroying
   any true taste tuning while keeping the firing statistics intact. The p-value
   is the fraction of shuffles reaching the observed mean distance.

Usage
-----
    python -m src.spike_distance.run_vp_distances \
        --rat_dir /path/to/data/<RAT_ID> --rat_name <RAT_ID> \
        --out_dir /path/to/output/<RAT_ID>/vp_distances \
        --gc_range 900,2200 --s1_range 2200,3840 \
        --q_values 0.0,1.0,3.0 --epochs early,middle,late,full
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..common.io import (find_analysis_tables_dir, find_kilosort_dir, find_session_dirs,
                         load_onsets_by_condition, load_spikes, setup_logging)
from ..common.trials import EPOCH_WINDOWS
from ..common.units import load_cluster_depths, select_units, split_units_by_region
from .vp_tda import bottleneck_zero, compute_barcode_from_raster

# The 6 conditions, keyed by the NIDQ digital line that signals each delivery.
CONDITION_IDS = [1, 2, 3, 4, 5, 7]
ID_TO_CONDITION = {
    1: "quinine_low",  2: "quinine_high",
    3: "dena_low",     4: "dena_high",
    5: "prop_low",     7: "prop_high",
}
CONDITIONS = [ID_TO_CONDITION[i] for i in CONDITION_IDS]

EPOCH_ORDER = ["early", "middle", "late", "full"]

log = setup_logging()


# ---------------------------------------------------------------------------
# Raster construction
# ---------------------------------------------------------------------------
def make_condition_raster(spikes_by_unit: dict[int, np.ndarray], unit_ids: list[int],
                          onsets_s: np.ndarray, epoch_s: tuple[float, float],
                          bin_ms: int = 1,
                          trial_indices: np.ndarray | None = None) -> np.ndarray:
    """
    Binary raster ``(n_units, n_trials * bins_per_trial)`` for one condition.

    Trials are concatenated along the time axis, so the population's spike trains
    across all repeats of a condition become a single long train per neuron. This
    is what gives the VP distance enough spikes to be stable.

    ``trial_indices`` selects a subset of trials (used by the split-half baseline).
    """
    t0, t1 = epoch_s
    if t1 <= t0:
        raise ValueError(f"Bad epoch: {epoch_s}")

    onsets_use = onsets_s if trial_indices is None else onsets_s[trial_indices]

    bins_per_trial = int(round((t1 - t0) * 1000)) // bin_ms
    raster = np.zeros((len(unit_ids), len(onsets_use) * bins_per_trial), dtype=np.int8)

    for ui, unit in enumerate(unit_ids):
        st_unit = spikes_by_unit[unit]
        for k, onset in enumerate(onsets_use):
            w_start, w_end = onset + t0, onset + t1
            st = st_unit[(st_unit >= w_start) & (st_unit < w_end)] - w_start
            st_bins = np.floor(st * 1000.0 / bin_ms).astype(int)
            st_bins = st_bins[(st_bins >= 0) & (st_bins < bins_per_trial)]
            raster[ui, k * bins_per_trial + st_bins] = 1

    return raster


# ---------------------------------------------------------------------------
# Distances between conditions
# ---------------------------------------------------------------------------
def compute_6x6_bottleneck(conditions: list[str], rasters: dict[str, np.ndarray],
                           q: float) -> np.ndarray:
    """Bottleneck distance between the H0 barcodes of every pair of conditions."""
    barcodes = {c: compute_barcode_from_raster(rasters[c], dim=0, q=q) for c in conditions}
    n = len(conditions)
    D = np.zeros((n, n), float)
    for i in range(n):
        for j in range(n):
            D[i, j] = bottleneck_zero(barcodes[conditions[i]], barcodes[conditions[j]])
    return D


def summarize_from_D6(conditions: list[str], D6: np.ndarray):
    """
    Split the 15 off-diagonal condition pairs into taste / concentration / mixed
    contrasts and average each.

    A *taste* pair differs in tastant but not concentration; a *conc* pair differs
    in concentration but not tastant. Only these two are interpretable — a mixed
    pair confounds the factors.

    Returns ``(taste_mean, conc_mean, mixed_mean, taste_vals, conc_vals, mixed_vals)``.
    """
    def split(c: str) -> tuple[str, str]:
        return tuple(c.rsplit("_", 1))

    taste_vals, conc_vals, mixed_vals = [], [], []
    for i in range(len(conditions)):
        ti, ci = split(conditions[i])
        for j in range(i + 1, len(conditions)):
            tj, cj = split(conditions[j])
            d = D6[i, j]
            if ti == tj and ci != cj:
                conc_vals.append(d)
            elif ti != tj and ci == cj:
                taste_vals.append(d)
            else:
                mixed_vals.append(d)

    return (
        float(np.mean(taste_vals)) if taste_vals else np.nan,
        float(np.mean(conc_vals)) if conc_vals else np.nan,
        float(np.mean(mixed_vals)) if mixed_vals else np.nan,
        np.array(taste_vals, float),
        np.array(conc_vals, float),
        np.array(mixed_vals, float),
    )


# ---------------------------------------------------------------------------
# Noise floor and null distribution
# ---------------------------------------------------------------------------
def within_condition_baseline(spikes_by_unit: dict[int, np.ndarray], unit_ids: list[int],
                              onsets_by_cond: dict[str, np.ndarray],
                              epoch_s: tuple[float, float], bin_ms: int, q: float,
                              n_boot: int = 100, seed: int = 0):
    """
    Split-half bootstrap noise floor: the bottleneck distance between two halves
    of the SAME condition's trials.

    This is the distance attributable to trial-to-trial variability alone, and is
    the denominator of the separation index. Conditions with fewer than 4 trials
    cannot be split and are skipped.

    Returns ``(all_values_pooled, {condition: values})``.
    """
    rng = np.random.default_rng(seed)
    baseline_by_cond: dict[str, np.ndarray] = {}
    baseline_all: list[np.ndarray] = []

    for cond, onsets in onsets_by_cond.items():
        n = len(onsets)
        if n < 4:
            continue

        dvals = []
        for _ in range(n_boot):
            idx = rng.permutation(n)
            half = n // 2
            rA = make_condition_raster(spikes_by_unit, unit_ids, onsets, epoch_s,
                                       bin_ms, idx[:half])
            rB = make_condition_raster(spikes_by_unit, unit_ids, onsets, epoch_s,
                                       bin_ms, idx[half:2 * half])
            dvals.append(bottleneck_zero(
                compute_barcode_from_raster(rA, dim=0, q=q),
                compute_barcode_from_raster(rB, dim=0, q=q),
            ))

        dvals = np.array(dvals, float)
        baseline_by_cond[cond] = dvals
        baseline_all.append(dvals)

    if not baseline_all:
        return np.array([]), baseline_by_cond

    return np.concatenate(baseline_all), baseline_by_cond


def shuffle_null(spikes_by_unit: dict[int, np.ndarray], unit_ids: list[int],
                 onsets_by_cond: dict[str, np.ndarray], epoch_s: tuple[float, float],
                 bin_ms: int, conditions: list[str], q: float,
                 n_shuffles: int = 200, seed: int = 0):
    """
    Null distribution of the mean taste / conc / mixed distances.

    Trial onsets are pooled and re-dealt to the conditions at random, keeping each
    condition's trial count. Any structure that survives is not taste tuning.

    Returns ``(taste_means, conc_means, mixed_means)``, one entry per shuffle.
    """
    rng = np.random.default_rng(seed)

    sizes = [len(onsets_by_cond[c]) for c in conditions]
    all_onsets = np.concatenate([onsets_by_cond[c] for c in conditions])
    if sum(sizes) != len(all_onsets):
        raise ValueError("Mismatch in pooled onset sizes.")

    taste_means, conc_means, mixed_means = [], [], []

    for _ in range(n_shuffles):
        shuffled = all_onsets[rng.permutation(len(all_onsets))]

        start = 0
        rasters = {}
        for c, sz in zip(conditions, sizes):
            rasters[c] = make_condition_raster(spikes_by_unit, unit_ids,
                                               shuffled[start:start + sz],
                                               epoch_s, bin_ms)
            start += sz

        D6 = compute_6x6_bottleneck(conditions, rasters, q)
        tmean, cmean, mmean, *_ = summarize_from_D6(conditions, D6)

        taste_means.append(tmean)
        conc_means.append(cmean)
        mixed_means.append(mmean)

    return np.array(taste_means), np.array(conc_means), np.array(mixed_means)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_heatmap(D6: np.ndarray, conditions: list[str], out_png: Path, title: str) -> None:
    """6x6 condition-by-condition bottleneck distance matrix."""
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(D6)
    ax.set_xticks(range(len(conditions)))
    ax.set_yticks(range(len(conditions)))
    ax.set_xticklabels(conditions, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(conditions, fontsize=8)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def plot_bar_distances(real_means: tuple[float, float, float], baseline_mean: float,
                       out_png: Path, title: str) -> None:
    """Mean taste / conc / mixed distance against the within-condition noise floor."""
    labels = ["taste(same conc)", "conc(same taste)", "mixed", "within baseline"]
    vals = [*real_means, baseline_mean]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(vals)), vals)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("distance")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def plot_separation_index(si_taste: float, si_conc: float,
                          out_png: Path, title: str) -> None:
    """Separation index for the taste and concentration contrasts."""
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(range(2), [si_taste, si_conc])
    ax.set_xticks(range(2))
    ax.set_xticklabels(["taste", "concentration"])
    ax.set_ylabel("Separation Index = (D_between - D_within)/D_within")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def plot_hist(real_val: float, null_vals: np.ndarray, out_png: Path,
              title: str, xlabel: str) -> None:
    """Observed value against a null / bootstrap distribution."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(null_vals, bins=30)
    ax.axvline(real_val, linewidth=2)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def sem(x: np.ndarray) -> float:
    """Standard error of the mean, ignoring NaNs."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) <= 1:
        return np.nan
    return float(np.std(x, ddof=1) / np.sqrt(len(x)))


def plot_si_vs_q(df_avg: pd.DataFrame, mean_col: str, sem_col: str,
                 out_png: Path, title: str, ylabel: str) -> None:
    """
    Separation index as a function of the VP cost parameter ``q``, one line per epoch.

    This is the key figure of the analysis: a rising curve means taste information
    is carried by spike TIMING (only visible once shifts are penalised), a flat one
    means it is carried by RATE alone. ``df_avg`` must already be filtered to one region.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    for epoch in EPOCH_ORDER:
        sub = df_avg[df_avg["epoch"] == epoch].sort_values("q")
        if sub.empty:
            continue
        ax.errorbar(sub["q"].to_numpy(float), sub[mean_col].to_numpy(float),
                    yerr=sub[sem_col].to_numpy(float), marker="o", capsize=3, label=epoch)

    ax.set_xticks(sorted(df_avg["q"].unique()))
    ax.set_xlabel("q  (VP cost parameter, 1/ms)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def plot_avg_metric(df_avg: pd.DataFrame, mean_col: str, sem_col: str,
                    out_png: Path, title: str, ylabel: str) -> None:
    """Grouped bars: mean SI +/- SEM per epoch, one bar group per region."""
    regions = list(df_avg["region"].unique())
    epochs = [e for e in EPOCH_ORDER if e in set(df_avg["epoch"].unique())]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(epochs))
    width = 0.8 / max(1, len(regions))

    for ri, region in enumerate(regions):
        sub = df_avg[df_avg["region"] == region].set_index("epoch")
        means = [sub.loc[e, mean_col] if e in sub.index else np.nan for e in epochs]
        sems = [sub.loc[e, sem_col] if e in sub.index else np.nan for e in epochs]
        ax.bar(x + (ri - (len(regions) - 1) / 2) * width, means,
               width=width, yerr=sems, capsize=3, label=region)

    ax.set_xticks(x)
    ax.set_xticklabels(epochs)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def _parse_range(s: str) -> tuple[float, float]:
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Bad range '{s}'. Expected 'min,max'.")
    return float(parts[0]), float(parts[1])


def _parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("Usage")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rat_dir", required=True, help="Folder holding this rat's sessions.")
    ap.add_argument("--rat_name", required=True, help="e.g. <RAT_ID>")
    ap.add_argument("--out_dir", required=True, help="Where results are written.")

    ap.add_argument("--bin_ms", type=int, default=1,
                    help="Raster bin width in ms (VP assumes 1 ms).")
    ap.add_argument("--q_values", default="3.0",
                    help="Comma-separated VP cost parameters to sweep.")
    ap.add_argument("--epochs", default="early,middle,late,full")
    ap.add_argument("--skip_if_exists", action="store_true")

    ap.add_argument("--within_boot", type=int, default=100,
                    help="Split-half repeats for the within-condition noise floor.")
    ap.add_argument("--n_shuffles", type=int, default=200,
                    help="Permutations for the label-shuffle null.")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--gc_range", required=True,
                    help="GC depth range in um, as 'min,max'. Per-rat; from histology.")
    ap.add_argument("--s1_range", required=True,
                    help="S1 depth range in um, as 'min,max'. Per-rat; from histology.")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()

    rat_dir = Path(args.rat_dir)
    out_base = Path(args.out_dir)
    out_base.mkdir(parents=True, exist_ok=True)

    gc_range = _parse_range(args.gc_range)
    s1_range = _parse_range(args.s1_range)
    q_values = [float(q.strip()) for q in args.q_values.split(",") if q.strip()]

    epochs_to_run = [e.strip() for e in args.epochs.split(",") if e.strip()]
    for e in epochs_to_run:
        if e not in EPOCH_WINDOWS:
            raise ValueError(f"Unknown epoch '{e}'. Known: {list(EPOCH_WINDOWS)}")

    sessions = find_session_dirs(rat_dir, args.rat_name)
    if not sessions:
        raise RuntimeError(f"No session folders found in {rat_dir}")

    summary_rows: list[dict] = []
    count_rows: list[dict] = []

    for sess_dir in sessions:
        session_name = sess_dir.name
        log.info(f"=== Session: {session_name} ===")

        ks_dir = find_kilosort_dir(sess_dir)
        cluster_info = ks_dir / "cluster_info.tsv"
        tables_dir = find_analysis_tables_dir(rat_dir, session_name)

        spike_seconds, spike_clusters = load_spikes(ks_dir)
        selected_units = sorted(select_units(cluster_info, ks_dir / "cluster_group.tsv",
                                             tables_dir / "responsivity.csv"))
        if not selected_units:
            log.warning(f"  {session_name}: no good ∩ responsive units — skipping.")
            continue

        split = split_units_by_region(selected_units, load_cluster_depths(cluster_info),
                                      gc_range, s1_range)
        log.info(f"  selected={len(selected_units)} | GC={len(split['gc'])} "
                 f"S1={len(split['s1'])} combined={len(split['combined'])} "
                 f"outside={len(split['outside'])}")

        count_rows.append({
            "session": session_name,
            "n_selected_units": len(selected_units),
            "n_gc": len(split["gc"]), "n_s1": len(split["s1"]),
            "n_combined": len(split["combined"]), "n_outside": len(split["outside"]),
            "gc_range_min": gc_range[0], "gc_range_max": gc_range[1],
            "s1_range_min": s1_range[0], "s1_range_max": s1_range[1],
        })

        onsets_by_cond = load_onsets_by_condition(sess_dir, CONDITION_IDS, ID_TO_CONDITION)

        # Pre-sort each unit's spike train once — every raster reuses it.
        spikes_by_unit = {u: np.sort(spike_seconds[spike_clusters == u])
                          for u in split["combined"]}

        sess_out = out_base / session_name

        for region in ("gc", "s1", "combined"):
            units = split[region]
            if not units:
                log.info(f"  - region={region}: n=0, skipping.")
                continue

            for q in q_values:
                q_str = str(q).replace("-", "neg").replace(".", "p")

                for epoch in epochs_to_run:
                    epoch_out = sess_out / region / f"q_{q_str}" / epoch
                    out_csv = epoch_out / "bottleneck_6x6.csv"
                    out_summary_csv = epoch_out / "summary.csv"

                    if args.skip_if_exists and out_csv.exists() and out_summary_csv.exists():
                        log.info(f"  - {region}/q={q}/{epoch}: exists, skipping.")
                        continue

                    epoch_out.mkdir(parents=True, exist_ok=True)
                    epoch_s = EPOCH_WINDOWS[epoch]

                    rasters = {
                        c: make_condition_raster(spikes_by_unit, units, onsets_by_cond[c],
                                                 epoch_s, args.bin_ms)
                        for c in CONDITIONS
                    }

                    D6 = compute_6x6_bottleneck(CONDITIONS, rasters, q)
                    pd.DataFrame(D6, index=CONDITIONS, columns=CONDITIONS).to_csv(out_csv)

                    taste_mean, conc_mean, mixed_mean, *_ = summarize_from_D6(CONDITIONS, D6)

                    base_all, _ = within_condition_baseline(
                        spikes_by_unit, units, onsets_by_cond, epoch_s, args.bin_ms, q,
                        n_boot=args.within_boot, seed=args.seed,
                    )
                    base_mean = float(np.mean(base_all)) if len(base_all) else np.nan

                    usable_base = (not np.isnan(base_mean)) and base_mean != 0
                    si_taste = float((taste_mean - base_mean) / base_mean) if usable_base else np.nan
                    si_conc = float((conc_mean - base_mean) / base_mean) if usable_base else np.nan

                    sh_t, sh_c, sh_m = shuffle_null(
                        spikes_by_unit, units, onsets_by_cond, epoch_s, args.bin_ms,
                        CONDITIONS, q, n_shuffles=args.n_shuffles, seed=args.seed,
                    )

                    # +1 in numerator and denominator: the observed value is itself a
                    # valid permutation, so p can never be 0.
                    def _p(null: np.ndarray, obs: float) -> float:
                        return (float((np.sum(null >= obs) + 1) / (len(null) + 1))
                                if len(null) else np.nan)

                    np.savez(epoch_out / "within_baseline.npz", base_all=base_all)
                    np.savez(epoch_out / "shuffle_null.npz", taste=sh_t, conc=sh_c, mixed=sh_m)

                    n_units = len(units)
                    tag = (f"{session_name} | {region.upper()} | q={q} | "
                           f"{epoch} ({epoch_s[0]:.3f}-{epoch_s[1]:.3f}s) | n={n_units}")

                    plot_heatmap(D6, CONDITIONS, epoch_out / "heatmap.png",
                                 f"{tag} | H0 bottleneck")
                    plot_bar_distances((taste_mean, conc_mean, mixed_mean), base_mean,
                                       epoch_out / "distance_barplot.png", f"{tag} | distances")
                    plot_separation_index(si_taste, si_conc,
                                          epoch_out / "separation_index.png", f"{tag} | SI")

                    if len(sh_t):
                        plot_hist(taste_mean, sh_t, epoch_out / "shuffle_null_hist_taste.png",
                                  f"{tag} | shuffle null (taste)", "mean taste distance")
                        plot_hist(conc_mean, sh_c, epoch_out / "shuffle_null_hist_conc.png",
                                  f"{tag} | shuffle null (conc)", "mean conc distance")
                    if len(base_all):
                        plot_hist(base_mean, base_all, epoch_out / "within_baseline_hist.png",
                                  f"{tag} | within-condition baseline",
                                  "split-half within distance")

                    row = {
                        "session": session_name, "region": region, "epoch": epoch,
                        "epoch_t0_s": epoch_s[0], "epoch_t1_s": epoch_s[1],
                        "n_units": n_units, "bin_ms": args.bin_ms, "q": q,
                        "mean_taste_same_conc": taste_mean,
                        "mean_conc_same_taste": conc_mean,
                        "mean_mixed": mixed_mean,
                        "within_baseline_mean": base_mean,
                        "sep_index_taste": si_taste, "sep_index_conc": si_conc,
                        "p_shuffle_taste": _p(sh_t, taste_mean),
                        "p_shuffle_conc": _p(sh_c, conc_mean),
                        "p_shuffle_mixed": _p(sh_m, mixed_mean),
                        "within_boot": args.within_boot, "n_shuffles": args.n_shuffles,
                    }
                    pd.DataFrame([row]).to_csv(out_summary_csv, index=False)
                    summary_rows.append(row)

                    log.info(f"  - {region}/q={q}/{epoch}: done (n={n_units})")

    if count_rows:
        out_counts = out_base / f"{args.rat_name}_region_counts_per_session.csv"
        pd.DataFrame(count_rows).to_csv(out_counts, index=False)
        log.info(f"Saved counts: {out_counts}")

    if not summary_rows:
        log.warning("No results produced.")
        return

    df_all = pd.DataFrame(summary_rows)
    out_sum = out_base / f"{args.rat_name}_vp_summary_all_sessions_regions.csv"
    df_all.to_csv(out_sum, index=False)
    log.info(f"Saved master summary: {out_sum}")

    # Average the separation index over sessions, per (q, region, epoch).
    agg_rows = []
    for (q, region, epoch), sub in df_all.groupby(["q", "region", "epoch"]):
        si_t = sub["sep_index_taste"].to_numpy(float)
        si_c = sub["sep_index_conc"].to_numpy(float)
        si_t = si_t[~np.isnan(si_t)]
        si_c = si_c[~np.isnan(si_c)]
        agg_rows.append({
            "q": q, "region": region, "epoch": epoch,
            "n_sessions": int(sub["session"].nunique()),
            "mean_si_taste": float(np.mean(si_t)) if len(si_t) else np.nan,
            "sem_si_taste": sem(si_t),
            "mean_si_conc": float(np.mean(si_c)) if len(si_c) else np.nan,
            "sem_si_conc": sem(si_c),
            "mean_n_units": float(np.mean(sub["n_units"])) if len(sub) else np.nan,
        })

    df_avg = pd.DataFrame(agg_rows)
    order = {e: i for i, e in enumerate(EPOCH_ORDER)}
    df_avg["_o"] = df_avg["epoch"].map(order).fillna(99).astype(int)
    df_avg = df_avg.sort_values(["q", "region", "_o"]).drop(columns=["_o"])

    out_avg = out_base / f"{args.rat_name}_avg_si_across_sessions.csv"
    df_avg.to_csv(out_avg, index=False)
    log.info(f"Saved averaged SI: {out_avg}")

    for q in sorted(df_avg["q"].unique()):
        q_sub = df_avg[df_avg["q"] == q]
        q_str = str(q).replace("-", "neg").replace(".", "p")
        for factor, label in (("taste", "taste"), ("conc", "concentration")):
            plot_avg_metric(
                q_sub, f"mean_si_{factor}", f"sem_si_{factor}",
                out_base / f"{args.rat_name}_avg_SI_{factor}_q_{q_str}.png",
                f"{args.rat_name} | Mean SI ({label}) across sessions | q={q}",
                f"Mean SI {label} ± SEM",
            )

    for region in sorted(df_avg["region"].unique()):
        region_sub = df_avg[df_avg["region"] == region]
        for factor, label in (("taste", "taste"), ("conc", "concentration")):
            plot_si_vs_q(
                region_sub, f"mean_si_{factor}", f"sem_si_{factor}",
                out_base / f"{args.rat_name}_SI_vs_q_{factor}_{region}.png",
                f"{args.rat_name} | SI vs q ({label}) | region={region}",
                f"Mean SI {label} ± SEM",
            )

    log.info("Saved averaged SI plots and SI-vs-q plots.")


if __name__ == "__main__":
    main()
