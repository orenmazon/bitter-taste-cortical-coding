"""
CLI entry point: population decoding of taste identity and concentration from
gustatory (GC) and somatosensory (S1) cortex.

Scientific rationale
--------------------
The question is what a downstream reader of cortex could know about a bitter
tastant from a single delivery: *which* tastant (quinine / denatonium /
propylthiouracil — 3-way) and at *which* concentration (low / high — 2-way).
Decoding accuracy above an empirical null is evidence that the information is
present in the population; comparing regions (GC vs S1), coding epochs
(early / middle / late), and decoders of increasing power localises it in space,
in time, and in representational format.

What this script does
---------------------
1. Loads every requested session (good ∩ ZETA-responsive units only) and splits
   its units into GC / S1 by depth (per-rat depth ranges, given on the CLI).
2. Builds the decoding features for the chosen region and pooling mode.
3. Runs repeated stratified CV (5 x 20 = 100 folds; scaler fit inside each fold
   on train trials only) and an empirical permutation null.
4. Writes accuracies + permutation p-values to ``summary.csv``, plus confusion
   matrices, null histograms, loss curves, and — for the neural decoders — the
   per-epoch TRAIN and validation loss in ``epoch_losses.csv``.

Pooling modes (``--pooling``)
-----------------------------
* ``pseudopop`` (default) — neurons from all sessions are combined into one
  cross-session **pseudo-population**. This maximises neuron count, and measures
  the information *available* in the dataset. Its cost is that noise correlations
  between neurons recorded in different sessions are destroyed.
* ``per_session`` — one independent decoder per session, using only that
  session's simultaneously recorded neurons. Fewer neurons, but a real
  population: this is what a downstream area reading one recording could
  actually extract. Available for all three decoders.

Decoder modes (``--decoder``, plus ``--tfm_encode_lr``)
-------------------------------------------------------
* ``lr`` / ``mlp`` — baseline-z-scored epoch firing rates (see ``common.trials``).
* ``transformer`` — per-trial, per-neuron smoothed firing-rate traces; each
  neuron is a token.
* ``transformer --tfm_encode_lr`` — the **capacity control**: one transformer is
  trained on all real trials from all sessions (so it is not data-starved), its
  logits are extracted per trial, and a meta logistic regression combines them
  across sessions. Its per-epoch *training* loss is the point: it never falls
  below ``ln(3)``, the chance cross-entropy for 3 tastes, meaning the model
  cannot fit taste identity even on its own training data. See
  ``transformer_encode_lr.py``.

Chance levels: taste 1/3, concentration 1/2, joint 1/6.

Usage
-----
Pooled pseudo-population, logistic regression, GC, late epoch::

    python -m src.decoding.decode_population \\
        --rat_dirs /path/to/data/rat1 /path/to/data/rat2 /path/to/data/rat3 \\
        --rat_names rat1 rat2 rat3 \\
        --gc_ranges 900,2200 580,1600 870,1280 \\
        --s1_ranges 2200,3840 1600,3840 1280,3840 \\
        --region gc --epoch late --decoder lr \\
        --out_folder /path/to/results/decode_lr_gc_late

Transformer, one decoder per session (no pseudo-pooling)::

    python -m src.decoding.decode_population \\
        --rat_dirs /path/to/data/rat1 --rat_names rat1 \\
        --gc_ranges 900,2200 --s1_ranges 2200,3840 \\
        --region gc --decoder transformer --pooling per_session --two_heads \\
        --out_folder /path/to/results/decode_tfm_per_session_gc

Transformer-encoder -> meta-LR capacity control (reports the ln(3) result)::

    python -m src.decoding.decode_population \\
        --rat_dirs /path/to/data/rat1 --rat_names rat1 \\
        --gc_ranges 900,2200 --s1_ranges 2200,3840 \\
        --region gc --decoder transformer --tfm_encode_lr --two_heads \\
        --out_folder /path/to/results/decode_tfm_encode_lr_gc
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

from ..common.io import find_session_dirs, setup_logging
from ..common.trials import EPOCH_WINDOWS, build_pooled_matrix, load_or_cache_session
from .cv import (DEVICE, TFM_COARSE_MS, TFM_WIN_END, TFM_WIN_START,
                 build_transformer_trials, permutation_null,
                 permutation_null_transformer, permutation_p_value,
                 run_cv_decode, run_cv_decode_transformer)
from .transformer_encode_lr import (LN3, build_per_session_firing_rates,
                                    cv_decode_transformer_encode_lr,
                                    permutation_null_transformer_encode_lr)

log = logging.getLogger("bitter")


# The 6 taste conditions, one per NIDQ digital line.
CONDITION_IDS: list[int] = [1, 2, 3, 4, 5, 7]
ID_TO_CONDITION: dict[int, str] = {
    1: "quinine_low", 2: "quinine_high",
    3: "dena_low",    4: "dena_high",
    5: "prop_low",    7: "prop_high",
}

# Chance level per task: 3 tastants, 2 concentrations, 6 joint conditions.
CHANCE = {"taste": 1 / 3, "conc": 1 / 2, "joint": 1 / 6}


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_confusion(cm: np.ndarray, classes: np.ndarray, out_png: Path,
                   title: str) -> None:
    """Row-normalised confusion matrix — shows *which* conditions get confused."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def plot_null_hist(real_val: float, null_vals: np.ndarray, chance_val: float,
                   out_png: Path, title: str) -> None:
    """Observed accuracy against the permutation null and the theoretical chance."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(null_vals, bins=30)
    ax.axvline(real_val, linewidth=2, label="observed")
    ax.axvline(chance_val, linestyle="--", linewidth=2, label="chance")
    ax.set_xlabel("Accuracy")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def plot_loss_curves(epoch_histories: list[list[tuple[int, float, float]]],
                     out_png: Path, title: str) -> None:
    """
    Train/validation loss across CV folds, with the generalisation gap.

    Folds stop at different epochs (early stopping), so epoch *e* is averaged
    only over the folds that ran that long; the count of contributing folds is
    plotted on the right axis. A persistently positive val-train gap means the
    network is memorising the (very few) training trials.
    """
    if not epoch_histories:
        return

    max_ep = max(len(h) for h in epoch_histories)
    train_arr = np.full((len(epoch_histories), max_ep), np.nan)
    val_arr = np.full((len(epoch_histories), max_ep), np.nan)
    stop_epochs = []

    for fi, hist in enumerate(epoch_histories):
        for ei, (_, tr, vl) in enumerate(hist):
            train_arr[fi, ei] = tr
            val_arr[fi, ei] = vl
        stop_epochs.append(len(hist))

    with np.errstate(all="ignore"):
        train_mean = np.nanmean(train_arr, axis=0)
        train_std = np.nanstd(train_arr, axis=0)
        val_mean = np.nanmean(val_arr, axis=0)
        val_std = np.nanstd(val_arr, axis=0)
        n_folds_at_epoch = np.sum(~np.isnan(train_arr), axis=0)

    epochs = np.arange(1, max_ep + 1)
    median_stop = int(np.median(stop_epochs))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    ax.plot(epochs, train_mean, label="Train loss", linewidth=2)
    ax.fill_between(epochs, train_mean - train_std, train_mean + train_std, alpha=0.25)
    ax.plot(epochs, val_mean, label="Val loss", linewidth=2)
    ax.fill_between(epochs, val_mean - val_std, val_mean + val_std, alpha=0.25)
    ax.axvline(median_stop, linestyle="--", linewidth=1.5,
               label=f"Median stop (ep {median_stop})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title(f"{title}\nLoss curves (mean ± SD, {len(epoch_histories)} folds)")
    ax.legend(fontsize=8)
    ax.set_xlim(1, max_ep)

    ax2 = axes[1]
    ax2.plot(epochs, val_mean - train_mean, linewidth=2, label="Val − Train loss")
    ax2.axhline(0, linestyle=":", linewidth=1)
    ax2.axvline(median_stop, linestyle="--", linewidth=1.5,
                label=f"Median stop (ep {median_stop})")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss gap (val − train)")
    ax2.set_title("Generalisation gap")
    ax2.legend(fontsize=8)
    ax2.set_xlim(1, max_ep)

    ax3 = ax2.twinx()
    ax3.plot(epochs, n_folds_at_epoch, linestyle=":", color="grey", alpha=0.5)
    ax3.set_ylabel("# folds still training", color="grey", fontsize=8)
    ax3.tick_params(axis="y", labelcolor="grey")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    log.info(f"  Saved loss curves -> {out_png}")


# ---------------------------------------------------------------------------
# Session loading
# ---------------------------------------------------------------------------
def parse_range(s: str) -> tuple[float, float]:
    """Parse a ``"min,max"`` depth range (micrometres) from the CLI."""
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Bad depth range {s!r}; expected 'min,max'")
    return float(parts[0]), float(parts[1])


def build_rat_configs(args: argparse.Namespace) -> list[tuple[Path, str, tuple, tuple]]:
    """Zip the per-rat CLI arguments into ``(rat_dir, rat_name, gc_range, s1_range)``."""
    n = len(args.rat_dirs)
    for name, values in (("--rat_names", args.rat_names),
                         ("--gc_ranges", args.gc_ranges),
                         ("--s1_ranges", args.s1_ranges)):
        if len(values) != n:
            raise ValueError(f"{name} must have one entry per --rat_dirs (expected {n}).")

    return [
        (Path(d), name, parse_range(gc), parse_range(s1))
        for d, name, gc, s1 in zip(args.rat_dirs, args.rat_names,
                                   args.gc_ranges, args.s1_ranges)
    ]


def load_all_sessions(rat_configs: list[tuple[Path, str, tuple, tuple]],
                      include_sessions: list[str] | None,
                      cache_dir: Path | None, rebuild_cache: bool) -> list[dict]:
    """Load every session of every rat into the common session-dict format."""
    sessions_data: list[dict] = []

    for rat_dir, rat_name, gc_range, s1_range in rat_configs:
        session_dirs = find_session_dirs(rat_dir, rat_name, include_sessions)
        if not session_dirs:
            log.info(f"  {rat_name}: no sessions found.")
            continue
        log.info(f"  Rat {rat_name}: {len(session_dirs)} session(s)")

        for session_dir in session_dirs:
            try:
                sd = load_or_cache_session(session_dir, CONDITION_IDS, ID_TO_CONDITION,
                                           gc_range, s1_range,
                                           cache_dir=cache_dir, rebuild=rebuild_cache)
            except Exception as exc:                      # noqa: BLE001
                log.warning(f"  {session_dir.name}: FAILED to load — {exc}")
                continue
            if sd is None:
                continue
            sd["rat_name"] = rat_name
            sessions_data.append(sd)

    return sessions_data


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Population decoding of bitter taste identity and concentration "
                    "from GC / S1 (logistic regression, MLP, or transformer)."
    )

    # ── Data ────────────────────────────────────────────────────────────────
    ap.add_argument("--rat_dirs", nargs="+", required=True,
                    help="One data folder per rat, e.g. /path/to/data/rat1 "
                         "/path/to/data/rat2")
    ap.add_argument("--rat_names", nargs="+", required=True,
                    help="Rat names, in the same order as --rat_dirs (used for "
                         "session-folder discovery), e.g. rat1 rat2")
    ap.add_argument("--gc_ranges", nargs="+", required=True,
                    help="GC depth range per rat as 'min,max' in microns, one per "
                         "--rat_dirs, e.g. 900,2200 580,1600")
    ap.add_argument("--s1_ranges", nargs="+", required=True,
                    help="S1 depth range per rat as 'min,max' in microns, one per "
                         "--rat_dirs, e.g. 2200,3840 1600,3840")
    ap.add_argument("--include_sessions", default=None,
                    help="Comma-separated whitelist of session folder names "
                         "(default: all discovered sessions).")

    # ── Analysis ────────────────────────────────────────────────────────────
    ap.add_argument("--decoder", choices=["lr", "mlp", "transformer"], default="lr",
                    help="lr = linear baseline, mlp = TasteNet, "
                         "transformer = TasteTransformer (neurons as tokens).")
    ap.add_argument("--pooling", choices=["pseudopop", "per_session"], default="pseudopop",
                    help="pseudopop = one decoder on a cross-session pseudo-population "
                         "(default). per_session = one independent decoder per session, "
                         "on that session's simultaneously recorded neurons only "
                         "(no pseudo-pooling); works for all three decoders.")
    ap.add_argument("--region", choices=["gc", "s1", "combined"], default="gc",
                    help="Which units to decode from (default: gc).")
    ap.add_argument("--epoch", choices=list(EPOCH_WINDOWS), default="late",
                    help="Coding epoch for the lr/mlp rate features (default: late). "
                         "Ignored by the transformer, which sees the full time course.")
    ap.add_argument("--multi_epoch_features", action="store_true",
                    help="Use early+middle+late as 3 features per neuron instead of a "
                         "single epoch (lr/mlp only).")
    ap.add_argument("--baseline_win", nargs=2, type=float, default=[-0.5, 0.0],
                    help="Pre-stimulus baseline window [start end] in seconds, used to "
                         "z-score each neuron (default: -0.5 0.0).")

    # ── Cross-validation and permutation test ───────────────────────────────
    ap.add_argument("--n_splits", type=int, default=5, help="CV folds (default 5).")
    ap.add_argument("--n_repeats", type=int, default=20,
                    help="CV repeats (default 20; 5x20 = 100 folds).")
    ap.add_argument("--n_perm", type=int, default=100,
                    help="Permutations for the null distribution (default 100; 0 = skip).")
    ap.add_argument("--n_repeats_perm", type=int, default=5,
                    help="CV repeats inside each permutation (default 5, for runtime).")
    ap.add_argument("--seed", type=int, default=0)

    # ── Shared model options ────────────────────────────────────────────────
    ap.add_argument("--two_heads", action="store_true",
                    help="Separate taste (3-class) and concentration (2-class) heads "
                         "on a shared trunk (mlp and transformer only).")
    ap.add_argument("--taste_weight", type=float, default=0.5,
                    help="Weight on the taste loss in two-heads mode: "
                         "loss = w*taste + (1-w)*conc. Range [0, 1] (default 0.5).")

    # ── Logistic regression ─────────────────────────────────────────────────
    ap.add_argument("--lr_C", type=float, default=1.0,
                    help="Inverse regularisation strength for LR (smaller = stronger).")

    # ── MLP (TasteNet) ──────────────────────────────────────────────────────
    ap.add_argument("--h1", type=int, default=None,
                    help="Hidden layer 1 width (default: auto, n_features//2 in [16, 32]).")
    ap.add_argument("--h2", type=int, default=None,
                    help="Hidden layer 2 width (default: auto, h1//2 in [8, 16]).")
    ap.add_argument("--dropout", type=float, default=0.6)
    ap.add_argument("--weight_decay", type=float, default=0.0,
                    help="L2 weight decay for Adam (default 0.0).")
    ap.add_argument("--mlp_lr", type=float, default=1e-3, help="Adam learning rate.")
    ap.add_argument("--patience", type=int, default=10,
                    help="Early-stopping patience in epochs.")
    ap.add_argument("--max_epochs", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=32)

    # ── Transformer (TasteTransformer) ──────────────────────────────────────
    ap.add_argument("--tfm_d_model", type=int, default=64)
    ap.add_argument("--tfm_layers", type=int, default=2)
    ap.add_argument("--tfm_heads", type=int, default=4)
    ap.add_argument("--tfm_dropout", type=float, default=0.2)
    ap.add_argument("--tfm_d_neuron", type=int, default=32,
                    help="CNN embedding size per neuron token (default 32).")
    ap.add_argument("--tfm_pool_bins", type=int, default=4,
                    help="Temporal pooling bins in the CNN tokenizer (default 4; "
                         "1 = mean-rate token).")
    ap.add_argument("--tfm_max_neurons", type=int, default=60,
                    help="Token padding length — max neurons per trial (default 60).")
    ap.add_argument("--tfm_lr", type=float, default=1e-3, help="AdamW learning rate.")
    ap.add_argument("--tfm_weight_decay", type=float, default=1e-4)
    ap.add_argument("--tfm_batch_size", type=int, default=32)
    ap.add_argument("--tfm_max_epochs", type=int, default=100)
    ap.add_argument("--tfm_patience", type=int, default=15)
    ap.add_argument("--tfm_win_start", type=float, default=TFM_WIN_START,
                    help="Start of the transformer firing-rate window, s from onset "
                         f"(default {TFM_WIN_START}).")
    ap.add_argument("--tfm_win_end", type=float, default=TFM_WIN_END,
                    help="End of the transformer firing-rate window, s from onset "
                         f"(default {TFM_WIN_END}).")

    # ── Two-stage transformer-encoder -> meta-LR (the capacity control) ─────
    ap.add_argument("--tfm_encode_lr", action="store_true",
                    help="Two-stage decoder (requires --decoder transformer): train ONE "
                         "transformer on all real per-session trials, extract its logits "
                         "for every trial, then fit a meta LogisticRegression on "
                         "pseudo-population logit features. This is the capacity control "
                         "— it removes the data-starvation excuse, and its per-epoch "
                         "TRAINING loss (written to epoch_losses.csv) is the ln(3) result.")
    ap.add_argument("--tfm_n_per_class", type=int, default=50,
                    help="Pseudo-trials per condition per fold for the meta-LR in "
                         "--tfm_encode_lr mode (default 50).")
    ap.add_argument("--tfm_encode_lr_C", type=float, default=1.0,
                    help="Inverse regularisation strength of the meta-LR in "
                         "--tfm_encode_lr mode (default 1.0).")

    # ── Output / cache ──────────────────────────────────────────────────────
    ap.add_argument("--out_folder", required=True,
                    help="Output directory (created if absent).")
    ap.add_argument("--cache_dir", default=None,
                    help="Directory for cached per-session pickles "
                         "(default: <out_folder>/session_cache).")
    ap.add_argument("--no_cache", action="store_true",
                    help="Never read or write the session cache.")
    ap.add_argument("--rebuild_cache", action="store_true",
                    help="Ignore existing cache files and rebuild them.")

    args = ap.parse_args()
    if not 0.0 <= args.taste_weight <= 1.0:
        ap.error(f"--taste_weight must be in [0, 1], got {args.taste_weight}")
    if args.tfm_encode_lr and args.decoder != "transformer":
        ap.error("--tfm_encode_lr requires --decoder transformer")
    return args


# ---------------------------------------------------------------------------
# One decoding run (one group of sessions)
# ---------------------------------------------------------------------------
def save_epoch_losses(res: dict, out_dir: Path) -> None:
    """
    Write per-fold, per-epoch TRAIN and validation loss to ``epoch_losses.csv``.

    This is not merely a diagnostic. The central negative result of the thesis is
    that the transformer's *training* cross-entropy never falls below ``ln(3)``
    (= 1.0986, the cross-entropy of guessing among 3 tastes): a high-capacity
    model that cannot fit taste identity even on the data it was trained on shows
    that the label carries no learnable structure. That claim is only checkable if
    the training loss is recorded, so it is persisted here as well as logged.
    """
    hists = res.get("epoch_histories") or []
    if not hists:
        return

    # Per-head losses are recorded by the two-stage encoder when --two_heads is
    # set. They matter: the optimised two-head loss mixes taste and concentration,
    # so only the TASTE head's cross-entropy is comparable with ln(3).
    head_hists = res.get("head_histories") or []

    rows = []
    for fi, hist in enumerate(hists):
        heads = head_hists[fi] if fi < len(head_hists) else []
        by_epoch = {h["epoch"]: h for h in heads}
        for ep, tr, vl in hist:
            row = {"fold": fi + 1, "epoch": ep, "train_loss": tr, "val_loss": vl}
            row.update({k: v for k, v in by_epoch.get(ep, {}).items() if k != "epoch"})
            rows.append(row)

    pd.DataFrame(rows).to_csv(out_dir / "epoch_losses.csv", index=False)

    if "train_taste_loss" in rows[0]:
        min_train = min(r["train_taste_loss"] for r in rows)
        what, reference = "TASTE-head training loss", res.get("chance_cross_entropy", LN3)
    else:
        min_train = min(r["train_loss"] for r in rows)
        what = "training loss"
        reference = res.get("chance_cross_entropy", LN3)

    verdict = "NEVER fell below chance" if min_train >= reference else "fell below chance"
    log.info(f"  Minimum {what} over all folds/epochs = {min_train:.4f}"
             f"  (chance cross-entropy = {reference:.4f}; ln(3) = {LN3:.4f}) -> {verdict}")
    log.info(f"  Saved per-epoch losses -> {out_dir / 'epoch_losses.csv'}")


def decode_group(sessions_data: list[dict], args: argparse.Namespace,
                 out_dir: Path, label: str) -> list[dict]:
    """
    Run one decoder on one group of sessions, write its outputs, return summary rows.

    The group is either every session (``--pooling pseudopop`` — a cross-session
    pseudo-population) or a single session (``--pooling per_session`` — a genuinely
    simultaneously recorded population, no pseudo-pooling). The two answer different
    questions: the pseudo-population measures information *available* across the
    dataset, while per-session decoding measures what one real population carries,
    noise correlations and all.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    n_perm = args.n_perm
    empty = (np.array([]), np.array([]), np.array([]))

    if args.decoder == "transformer" and args.tfm_encode_lr:
        # ── Two-stage: one encoder trained on all real trials -> meta-LR ─────
        per_session_fr, conditions, total_units = build_per_session_firing_rates(
            sessions_data, args.region,
            win_start=args.tfm_win_start, win_end=args.tfm_win_end,
        )
        if per_session_fr is None:
            raise RuntimeError(f"No sessions have units in region {args.region!r}.")

        el_kwargs = dict(
            max_neurons=args.tfm_max_neurons, n_splits=args.n_splits,
            n_per_class=args.tfm_n_per_class,
            d_model=args.tfm_d_model, n_layers=args.tfm_layers,
            n_heads=args.tfm_heads, dropout=args.tfm_dropout,
            d_neuron=args.tfm_d_neuron, n_pool_bins=args.tfm_pool_bins,
            lr=args.tfm_lr, weight_decay=args.tfm_weight_decay,
            max_epochs=args.tfm_max_epochs, patience=args.tfm_patience,
            batch_size=args.tfm_batch_size, two_heads=args.two_heads,
            taste_weight=args.taste_weight, lr_C=args.tfm_encode_lr_C,
            win_start=args.tfm_win_start, win_end=args.tfm_win_end,
        )
        res = cv_decode_transformer_encode_lr(
            per_session_fr, conditions, total_units,
            seed=args.seed, n_repeats=args.n_repeats, **el_kwargs)

        nulls = empty
        if n_perm > 0:
            log.info(f"Running {n_perm} permutations ...")
            nulls = permutation_null_transformer_encode_lr(
                per_session_fr, conditions, total_units, n_perm=n_perm,
                seed=args.seed, n_repeats=args.n_repeats_perm, **el_kwargs)

        n_units_total = total_units
        n_trials = len(conditions) * args.tfm_n_per_class   # pseudo-trials per fold

    elif args.decoder == "transformer":
        trials = build_transformer_trials(
            sessions_data, args.region,
            win_start=args.tfm_win_start, win_end=args.tfm_win_end,
        )
        if not trials:
            raise RuntimeError(f"No sessions have units in region {args.region!r}.")

        n_bins = int((args.tfm_win_end - args.tfm_win_start) * 1000 / TFM_COARSE_MS)
        n_units_total = sum(len(sd["split"][args.region]) for sd in sessions_data)
        n_trials = len(trials)
        log.info(f"  Transformer dataset: {n_trials} real trials, {n_units_total} units,"
                 f" {len(sessions_data)} session(s)")

        tfm_kwargs = dict(
            n_splits=args.n_splits,
            d_model=args.tfm_d_model, n_layers=args.tfm_layers,
            n_heads=args.tfm_heads, dropout=args.tfm_dropout,
            d_neuron=args.tfm_d_neuron, max_neurons=args.tfm_max_neurons,
            n_pool_bins=args.tfm_pool_bins, lr=args.tfm_lr,
            weight_decay=args.tfm_weight_decay, max_epochs=args.tfm_max_epochs,
            patience=args.tfm_patience, batch_size=args.tfm_batch_size,
            two_heads=args.two_heads, taste_weight=args.taste_weight,
            n_bins=n_bins,
        )
        res = run_cv_decode_transformer(trials, seed=args.seed,
                                        n_repeats=args.n_repeats, **tfm_kwargs)

        nulls = empty
        if n_perm > 0:
            log.info(f"Running {n_perm} permutations ...")
            nulls = permutation_null_transformer(trials, n_perm=n_perm, seed=args.seed,
                                                 n_repeats=args.n_repeats_perm,
                                                 **tfm_kwargs)

    else:
        # ── LR / MLP on epoch firing rates ───────────────────────────────────
        # With one session in `sessions_data` this is that session's own trial
        # matrix; with all sessions it is the cross-session pseudo-population.
        epoch_s = EPOCH_WINDOWS[args.epoch]
        X, y_taste, y_conc, y_both, trial_df = build_pooled_matrix(
            sessions_data, args.region, epoch_s,
            baseline_win=tuple(args.baseline_win),
            multi_epoch=args.multi_epoch_features,
        )
        if X is None:
            raise RuntimeError(f"No sessions have units in region {args.region!r}.")

        log.info(f"  Feature matrix: {X.shape[0]} trials x {X.shape[1]} features"
                 f"  (epoch={args.epoch} {epoch_s},"
                 f" multi_epoch={args.multi_epoch_features})")
        trial_df.to_csv(out_dir / "trial_metadata.csv", index=False)
        np.save(out_dir / "X.npy", X)
        np.save(out_dir / "y_both.npy", y_both)

        n_trials, n_units_total = X.shape[0], X.shape[1]

        decode_kwargs = dict(
            n_splits=args.n_splits, decoder=args.decoder,
            h1=args.h1, h2=args.h2, dropout=args.dropout, lr=args.mlp_lr,
            max_epochs=args.max_epochs, patience=args.patience,
            batch_size=args.batch_size, weight_decay=args.weight_decay,
            lr_C=args.lr_C, two_heads=args.two_heads, taste_weight=args.taste_weight,
        )
        res = run_cv_decode(X, y_taste, y_conc, y_both, seed=args.seed,
                            n_repeats=args.n_repeats, **decode_kwargs)

        nulls = empty
        if n_perm > 0:
            log.info(f"Running {n_perm} permutations ...")
            nulls = permutation_null(X, y_taste, y_conc, y_both, n_perm=n_perm,
                                     seed=args.seed, n_repeats=args.n_repeats_perm,
                                     **decode_kwargs)

    null_taste, null_conc, null_joint = nulls

    # ── Outputs ─────────────────────────────────────────────────────────────
    save_epoch_losses(res, out_dir)

    if res["epoch_histories"]:
        plot_loss_curves(res["epoch_histories"], out_dir / "loss_curves.png", label)

    if len(res["y_taste_true"]) > 0:
        cm_taste = confusion_matrix(res["y_taste_true"], res["y_taste_pred"],
                                    labels=res["taste_classes"], normalize="true")
        plot_confusion(cm_taste, res["taste_classes"],
                       out_dir / "confusion_taste.png", f"{label} | taste")

        cm_conc = confusion_matrix(res["y_conc_true"], res["y_conc_pred"],
                                   labels=res["conc_classes"], normalize="true")
        plot_confusion(cm_conc, res["conc_classes"],
                       out_dir / "confusion_conc.png", f"{label} | conc")

    for task, null in (("taste", null_taste), ("conc", null_conc), ("joint", null_joint)):
        if len(null) == 0:
            continue
        np.save(out_dir / f"perm_null_{task}.npy", null)
        plot_null_hist(res[f"{task}_acc_mean"], null, CHANCE[task],
                       out_dir / f"perm_null_{task}.png", f"{label} | {task} null")

    rows = []
    for task, null in (("taste", null_taste), ("conc", null_conc), ("joint", null_joint)):
        acc = res[f"{task}_acc_mean"]
        rows.append({
            "decoder": res["decoder"],
            "pooling": args.pooling,
            "session": (sessions_data[0]["session_name"]
                        if args.pooling == "per_session" else "pooled"),
            "region": args.region,
            "epoch": args.epoch,
            "task": task,
            "accuracy_mean": acc,
            "accuracy_std": res[f"{task}_acc_std"],
            "chance_level": CHANCE[task],
            "p_permutation": permutation_p_value(null, acc),
            "n_sessions": len(sessions_data),
            "n_features_or_units": n_units_total,
            "n_trials": n_trials,
            "n_splits": args.n_splits,
            "n_repeats": args.n_repeats,
            "n_perm": n_perm,
            "train_loss": res["train_loss_mean"],
            "val_loss": res["val_loss_mean"],
            "min_train_loss": res.get("min_train_loss", np.nan),
            "min_train_taste_loss": res.get("min_train_taste_loss", np.nan),
            "chance_cross_entropy": res.get("chance_cross_entropy", np.nan),
            "ln3": LN3,
            "gap": res["gap_mean"],
            "two_heads": res["two_heads"],
            "taste_weight": res["taste_weight"],
            "lr_C": res["lr_C"],
            "multi_epoch_features": args.multi_epoch_features,
            "baseline_win_start": args.baseline_win[0],
            "baseline_win_end": args.baseline_win[1],
            "seed": args.seed,
        })

    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)
    log.info(f"=== {label} ==="
             f"  taste={res['taste_acc_mean']:.3f}±{res['taste_acc_std']:.3f}"
             f"  conc={res['conc_acc_mean']:.3f}±{res['conc_acc_std']:.3f}"
             f"  joint={res['joint_acc_mean']:.3f}±{res['joint_acc_std']:.3f}")
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()

    rat_configs = build_rat_configs(args)
    include_sessions = (
        [s.strip() for s in args.include_sessions.split(",") if s.strip()]
        if args.include_sessions else None
    )

    out_dir = Path(args.out_folder)
    out_dir.mkdir(parents=True, exist_ok=True)

    setup_logging(out_dir / "decode_population.log")
    log.info(f"Device: {DEVICE}")
    log.info(f"Args: {vars(args)}")

    cache_dir = None
    if not args.no_cache:
        cache_dir = Path(args.cache_dir) if args.cache_dir else out_dir / "session_cache"

    # ── Load sessions ───────────────────────────────────────────────────────
    log.info("Loading sessions ...")
    sessions_data = load_all_sessions(rat_configs, include_sessions,
                                      cache_dir, args.rebuild_cache)
    if not sessions_data:
        raise RuntimeError("No usable sessions found across all rats.")

    pd.DataFrame([{
        "rat": sd["rat_name"], "session": sd["session_name"],
        "n_selected": sd["n_selected"],
        "n_gc": len(sd["split"]["gc"]), "n_s1": len(sd["split"]["s1"]),
        "n_combined": len(sd["split"]["combined"]),
        "n_outside": len(sd["split"]["outside"]),
    } for sd in sessions_data]).to_csv(out_dir / "session_unit_counts.csv", index=False)

    mode = args.decoder + ("_encode_lr" if args.tfm_encode_lr else "")
    base_label = f"{mode.upper()} | {args.region.upper()} | {args.epoch}"

    # ── Run: one pooled decoder, or one decoder per session ──────────────────
    all_rows: list[dict] = []

    if args.pooling == "per_session":
        log.info(f"=== PER-SESSION MODE: {len(sessions_data)} session(s) ===")
        for sd in sessions_data:
            name = sd["session_name"]
            if not sd["split"].get(args.region):
                log.info(f"  {name}: 0 units in {args.region}, skipping.")
                continue
            log.info(f"--- Session {name} "
                     f"({len(sd['split'][args.region])} units in {args.region}) ---")
            all_rows.extend(
                decode_group([sd], args, out_dir / name, f"{base_label} | {name}")
            )
        if not all_rows:
            raise RuntimeError(f"No session has units in region {args.region!r}.")
    else:
        log.info(f"=== PSEUDO-POPULATION MODE: {len(sessions_data)} session(s) pooled ===")
        all_rows = decode_group(sessions_data, args, out_dir, base_label)

    pd.DataFrame(all_rows).to_csv(out_dir / "summary.csv", index=False)
    log.info(f"Saved results to {out_dir}")


if __name__ == "__main__":
    main()
