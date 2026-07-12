"""
CLI entry point: pseudo-population decoding with **within-fold ANOVA neuron
selection** + logistic regression.

Scientific rationale
--------------------
This is the feature-selection variant of ``decode_population.py``. Only a
minority of recorded neurons are taste-modulated; the rest add noise dimensions
that a decoder with more features than trials will happily fit. Restricting the
decoder to neurons with a significant taste effect (2-way ANOVA: taste x
concentration) should therefore raise accuracy — *if it is done legitimately*.

Doing it legitimately is the entire point of this script. The ANOVA runs INSIDE
each cross-validation fold, on that fold's TRAINING trials only, and the
permutation null re-runs the ANOVA inside every permutation. Selecting neurons
once on the full dataset and then cross-validating would be circular analysis
(Kriegeskorte et al. 2009, *Nat Neurosci*) — the test trials would have helped
choose the features they are meant to test, and accuracy would be inflated. See
``anova_select.py`` for the details and the leak barriers.

Outputs: ``summary.csv`` (accuracy, permutation p, neurons selected per fold),
confusion matrices, permutation-null histograms, and a histogram of how many
neurons survived selection in each fold.

Usage
-----
::

    python -m src.decoding.decode_anova_lr \\
        --rat_dirs /path/to/data/rat1 /path/to/data/rat2 /path/to/data/rat3 \\
        --rat_names rat1 rat2 rat3 \\
        --gc_ranges 900,2200 580,1600 870,1280 \\
        --s1_ranges 2200,3840 1600,3840 1280,3840 \\
        --region gc --epoch late \\
        --anova_alpha 0.05 --anova_term taste_or_interaction \\
        --out_folder /path/to/results/decode_anova_lr_gc_late
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from ..common.io import setup_logging
from ..common.trials import EPOCH_WINDOWS, build_pooled_matrix
from .anova_select import ANOVA_TERMS, cv_anova_lr, permutation_null_anova
from .cv import permutation_p_value
from .decode_population import (CHANCE, build_rat_configs, load_all_sessions,
                                plot_confusion, plot_null_hist)

log = logging.getLogger("bitter")


def plot_n_selected(n_selected: np.ndarray, n_total: int, out_png: Path,
                    title: str) -> None:
    """
    Distribution of how many neurons survived ANOVA selection across folds.

    Fold-to-fold spread is expected — selection depends on which trials landed in
    the training set — and a very wide spread is a warning that the selection is
    unstable and driven by noise.
    """
    n_sel = np.asarray(n_selected)
    bins = max(5, min(len(np.unique(n_sel)), 30))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(n_sel, bins=bins, edgecolor="white")
    ax.axvline(float(n_sel.mean()), color="red", linestyle="--", linewidth=1.5,
               label=f"mean = {n_sel.mean():.1f} / {n_total}")
    ax.set_xlabel("Neurons selected per fold")
    ax.set_ylabel("Folds")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Bitter-taste decoder with nested within-fold ANOVA neuron "
                    "selection + logistic regression."
    )

    # ── Data ────────────────────────────────────────────────────────────────
    ap.add_argument("--rat_dirs", nargs="+", required=True,
                    help="One data folder per rat, e.g. /path/to/data/rat1 "
                         "/path/to/data/rat2")
    ap.add_argument("--rat_names", nargs="+", required=True,
                    help="Rat names in the same order as --rat_dirs, e.g. rat1 rat2")
    ap.add_argument("--gc_ranges", nargs="+", required=True,
                    help="GC depth range per rat as 'min,max' microns, e.g. 900,2200")
    ap.add_argument("--s1_ranges", nargs="+", required=True,
                    help="S1 depth range per rat as 'min,max' microns, e.g. 2200,3840")
    ap.add_argument("--include_sessions", default=None,
                    help="Comma-separated whitelist of session folder names.")

    # ── Features ────────────────────────────────────────────────────────────
    ap.add_argument("--region", choices=["gc", "s1", "combined"], default="gc")
    ap.add_argument("--epoch", choices=list(EPOCH_WINDOWS), default="late")
    ap.add_argument("--multi_epoch_features", action="store_true",
                    help="Use early+middle+late as 3 features per neuron.")
    # NOTE ON THE BASELINE WINDOW — this is a real, unresolved discrepancy in the
    # original code, not a typo. The main decoder script defaulted to -0.5 0.0,
    # while the original ANOVA script defaulted to -4.0 0.0 (with per-session
    # clamping when a session's first onset was less than 4 s into the recording).
    # The thesis ANOVA number (GC taste 37.6%) may therefore have been produced
    # with a -4.0 s baseline. The default here is kept at -0.5 0.0 for consistency
    # with decode_population.py; pass `--baseline_win -4.0 0.0` to reproduce the
    # original ANOVA configuration. The clamping is applied either way
    # (clamp_baseline=True below), so -4.0 behaves exactly as it originally did.
    ap.add_argument("--baseline_win", nargs=2, type=float, default=[-0.5, 0.0],
                    help="Baseline window [start end] in seconds for z-scoring "
                         "(default: -0.5 0.0). The original ANOVA script used "
                         "-4.0 0.0; pass that to reproduce it. The window start is "
                         "clamped per session if the first onset is closer to the "
                         "recording start than |start|.")

    # ── ANOVA selection ─────────────────────────────────────────────────────
    ap.add_argument("--anova_alpha", type=float, default=0.05,
                    help="p-value threshold for neuron selection (default 0.05).")
    ap.add_argument("--anova_term", choices=list(ANOVA_TERMS),
                    default="taste_or_interaction",
                    help="Which ANOVA effect qualifies a neuron "
                         "(default: taste_or_interaction).")

    # ── Decoder / CV ────────────────────────────────────────────────────────
    ap.add_argument("--lr_C", type=float, default=1.0,
                    help="Inverse regularisation strength for LR (smaller = stronger).")
    ap.add_argument("--n_splits", type=int, default=5)
    ap.add_argument("--n_repeats", type=int, default=20,
                    help="CV repeats (default 20; 5x20 = 100 folds).")
    ap.add_argument("--n_perm", type=int, default=100,
                    help="Permutations for the null distribution (default 100; 0 = skip).")
    ap.add_argument("--n_repeats_perm", type=int, default=5,
                    help="CV repeats inside each permutation (default 5, for runtime).")
    ap.add_argument("--seed", type=int, default=0)

    # ── Output / cache ──────────────────────────────────────────────────────
    ap.add_argument("--out_folder", required=True, help="Output directory.")
    ap.add_argument("--cache_dir", default=None,
                    help="Session cache directory (default: <out_folder>/session_cache).")
    ap.add_argument("--no_cache", action="store_true")
    ap.add_argument("--rebuild_cache", action="store_true")

    return ap.parse_args()


def main() -> None:
    args = parse_args()

    rat_configs = build_rat_configs(args)
    include_sessions = (
        [s.strip() for s in args.include_sessions.split(",") if s.strip()]
        if args.include_sessions else None
    )

    out_dir = Path(args.out_folder)
    out_dir.mkdir(parents=True, exist_ok=True)

    setup_logging(out_dir / "decode_anova_lr.log")
    log.info(f"Args: {vars(args)}")

    cache_dir = None
    if not args.no_cache:
        cache_dir = Path(args.cache_dir) if args.cache_dir else out_dir / "session_cache"

    # ── Sessions ────────────────────────────────────────────────────────────
    log.info("Loading sessions ...")
    sessions_data = load_all_sessions(rat_configs, include_sessions,
                                      cache_dir, args.rebuild_cache)
    if not sessions_data:
        raise RuntimeError("No usable sessions found across all rats.")

    # ── Pseudo-population features ──────────────────────────────────────────
    epoch_s = EPOCH_WINDOWS[args.epoch]
    # clamp_baseline=True reproduces the original ANOVA script: a long baseline
    # (its default was -4.0 s) is shortened for any session whose first onset is
    # closer to the recording start than that, rather than reading spikes from an
    # interval that was never recorded.
    X, y_taste, y_conc, y_both, trial_df = build_pooled_matrix(
        sessions_data, args.region, epoch_s,
        baseline_win=tuple(args.baseline_win),
        multi_epoch=args.multi_epoch_features,
        clamp_baseline=True,
    )
    if X is None:
        raise RuntimeError(f"No sessions have units in region {args.region!r}.")

    # A neuron silent in both baseline and epoch can yield NaN after z-scoring;
    # such columns carry no information and would break the ANOVA least squares.
    nan_cols = np.isnan(X).any(axis=0)
    if nan_cols.any():
        log.warning(f"Dropping {int(nan_cols.sum())} feature column(s) containing NaN.")
        X = X[:, ~nan_cols]

    n_total = X.shape[1]
    log.info(f"Feature matrix: {X.shape[0]} pseudo-trials x {n_total} features"
             f"  (region={args.region}, epoch={args.epoch} {epoch_s})")
    trial_df.to_csv(out_dir / "trial_metadata.csv", index=False)

    # ── Nested CV: ANOVA selection inside every training fold ───────────────
    log.info(f"[CV] {args.n_splits}-fold x {args.n_repeats} repeats = "
             f"{args.n_splits * args.n_repeats} folds | alpha={args.anova_alpha}"
             f" | term={args.anova_term} | lr_C={args.lr_C}")

    res = cv_anova_lr(X, y_taste, y_conc, y_both,
                      alpha=args.anova_alpha, term=args.anova_term, lr_C=args.lr_C,
                      n_splits=args.n_splits, n_repeats=args.n_repeats, seed=args.seed)

    n_sel = res["n_selected"]
    log.info(f"[CV] neurons selected per fold: {n_sel.mean():.1f} ± {n_sel.std():.1f}"
             f" (of {n_total})")
    for task in ("taste", "conc", "joint"):
        log.info(f"[CV] {task:5s} accuracy: {res[f'{task}_acc_mean']:.3f}"
                 f" ± {res[f'{task}_acc_std']:.3f}")

    # ── Permutation null (ANOVA re-run inside every permutation) ────────────
    if args.n_perm > 0:
        log.info(f"Running {args.n_perm} permutations (selection included) ...")
        null_taste, null_conc, null_joint = permutation_null_anova(
            X, y_taste, y_conc, y_both,
            alpha=args.anova_alpha, term=args.anova_term, lr_C=args.lr_C,
            n_splits=args.n_splits, n_repeats=args.n_repeats_perm,
            seed=args.seed, n_perm=args.n_perm,
        )
    else:
        null_taste = null_conc = null_joint = np.array([])

    # ── Plots ───────────────────────────────────────────────────────────────
    label = f"ANOVA+LR | {args.region.upper()} | {args.epoch} | n={n_total}"

    cm_taste = confusion_matrix(res["y_taste_true"], res["y_taste_pred"],
                                labels=res["taste_classes"], normalize="true")
    plot_confusion(cm_taste, res["taste_classes"],
                   out_dir / "confusion_taste.png", f"{label} | taste")

    cm_conc = confusion_matrix(res["y_conc_true"], res["y_conc_pred"],
                               labels=res["conc_classes"], normalize="true")
    plot_confusion(cm_conc, res["conc_classes"],
                   out_dir / "confusion_conc.png", f"{label} | conc")

    plot_n_selected(n_sel, n_total, out_dir / "n_selected_per_fold.png",
                    f"ANOVA selection per fold (alpha={args.anova_alpha}, "
                    f"term={args.anova_term})")

    for task, null in (("taste", null_taste), ("conc", null_conc), ("joint", null_joint)):
        if len(null) == 0:
            continue
        np.save(out_dir / f"perm_null_{task}.npy", null)
        plot_null_hist(res[f"{task}_acc_mean"], null, CHANCE[task],
                       out_dir / f"perm_null_{task}.png", f"{label} | {task} null")

    # ── Summary ─────────────────────────────────────────────────────────────
    rows = []
    for task, null in (("taste", null_taste), ("conc", null_conc), ("joint", null_joint)):
        acc = res[f"{task}_acc_mean"]
        rows.append({
            "decoder": "anova_lr",
            "region": args.region,
            "epoch": args.epoch,
            "task": task,
            "accuracy_mean": acc,
            "accuracy_std": res[f"{task}_acc_std"],
            "chance_level": CHANCE[task],
            "p_permutation": permutation_p_value(null, acc),
            "n_neurons_total": n_total,
            "n_selected_mean": float(n_sel.mean()),
            "n_selected_std": float(n_sel.std()),
            "anova_alpha": args.anova_alpha,
            "anova_term": args.anova_term,
            "lr_C": args.lr_C,
            "n_splits": args.n_splits,
            "n_repeats": args.n_repeats,
            "n_perm": args.n_perm,
            "n_sessions": len(sessions_data),
            "multi_epoch_features": args.multi_epoch_features,
            "baseline_win_start": args.baseline_win[0],
            "baseline_win_end": args.baseline_win[1],
            "seed": args.seed,
        })

    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)
    log.info(f"[done] Saved results to {out_dir}")


if __name__ == "__main__":
    main()
