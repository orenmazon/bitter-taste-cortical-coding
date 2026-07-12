"""
CLI entry point: structured feed-forward Poisson HMM of cortical taste dynamics.

What this does
--------------
Fits hidden Markov models to GC / S1 population spike trains around taste
delivery, modelling each trial as a sequence of discrete, quasi-stable firing
states rather than a smooth rate ramp, and then measures (i) WHEN each coding
epoch begins on each trial and (ii) WHETHER the tastant can be read out of the
state sequence of a trial the model has never seen.

Scientific rationale
--------------------
Cortical taste responses evolve through an ordered sequence of coding epochs —
early somatosensory/detection, middle chemosensory identity, late palatability —
whose *order* is fixed but whose *timing* jumps at a variable latency from trial
to trial (Katz et al. 2001; Jones et al. 2007, PNAS 104:18772; Sadacca et al.
2016, J Neurosci 36:655). Trial-averaged PSTHs blur those jumps into a smooth
ramp and cannot see them. Following Moran & Katz (2014, J Neurosci 34:1248) we
therefore constrain the HMM's transition matrix to exactly that architecture:
fully-interconnected baseline states feeding forward into one per-condition chain
(early -> [middle ->] late, late absorbing), with all cross-condition transitions
masked to zero, and we keep the mask alive through every Baum-Welch M-step
(``models.py``). The state count is then set by the architecture, not by fitting
noise. (An unstructured free-K model with AIC/BIC/CV selection is retained for
comparison: ``--hmm_mode free``.)

Everything is cross-validated
-----------------------------
The default mode runs ``--cv_folds``-fold condition-stratified CV: the HMM's
parameters are fit on 80% of trials, and BOTH the state timing AND the condition
prediction are evaluated ONLY on the held-out 20%. Prediction is generative and
leak-free — a held-out trial is scored against all 6 restricted single-condition
models and assigned by argmax likelihood; it is never routed to its own chain,
which would be circular. See ``decoding.py``, which documents this at length.

Outputs (per session, under ``--out_folder``)
---------------------------------------------
transition_matrix.csv, state_emissions.csv (Hz), trial_state_paths.npy,
state_raster.png, <condition>/epoch_timing.csv, cv_predictions.csv and confusion
matrices; plus a cross-session ``summary/`` with epoch-onset distributions,
transition-timing variability, and pooled leak-free prediction accuracy.

Example
-------
python -m src.hmm.hmm_taste_states \\
  --rat_dirs /path/to/data/rat1 /path/to/data/rat2 /path/to/data/rat3 \\
  --rat_names rat1 rat2 rat3 \\
  --gc_ranges 898,2220 583,1592 870,1279 \\
  --s1_ranges 2220,3840 1592,3840 1279,3840 \\
  --region gc --n_baseline_states 5 --n_epochs 3 --cv_folds 5 \\
  --emission poisson --bin_ms 10 --win_start 0.0 --win_end 2.5 \\
  --selection aic \\
  --cache_dir /path/to/session_cache \\
  --out_folder /path/to/results/hmm_gc
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from scipy.stats import kruskal  # noqa: E402

from ..common.io import find_session_dirs, setup_logging  # noqa: E402
from ..common.trials import load_or_cache_session  # noqa: E402
from .decoding import (LATE_WINDOW, analyze_states, confusion,  # noqa: E402
                       cv_structured_session, epoch_occupancy_row, transmat_leak)
from .fitting import (build_trial_arrays, build_trial_symbols,  # noqa: E402
                      categorical_n_params, compute_chain_init_rates,
                      compute_init_rates, condition_to_tastant, fit_chain_hmm,
                      fit_structured_hmm, poisson_n_params, select_k)
from .models import make_categorical_hmm, make_hmm  # noqa: E402
from .structure import (chain_epoch_names, chain_role_array,  # noqa: E402
                        chain_state_layout, chain_transition_mask,
                        role_of_state_array, structured_state_layout,
                        structured_transition_mask)

# Taste conditions: 3 tastants x 2 concentrations, one NIDQ digital line each
# (there is no line 6). Shared with the decoder so both analyses see the same
# trials.
ID_TO_TASTE = {
    1: "quinine_low",
    2: "quinine_high",
    3: "dena_low",
    4: "dena_high",
    5: "prop_low",
    7: "prop_high",
}
CONDITION_IDS = [1, 2, 3, 4, 5, 7]
BASE_TASTANTS = ["quinine", "dena", "prop"]
CONCENTRATIONS = ["low", "high"]

log = None      # set in main() by common.io.setup_logging


# ============================================================================
# Plotting
# ============================================================================
def _condition_bands(trial_meta, n_trials):
    """Row boundaries / labels / centres of each condition block in a raster."""
    conds = trial_meta["condition"].tolist()
    boundaries, labels, centers = [], [], []
    start = 0
    for i in range(1, n_trials + 1):
        if i == n_trials or conds[i] != conds[start]:
            boundaries.append(i)
            labels.append(conds[start])
            centers.append((start + i) / 2.0)
            start = i
    return boundaries, labels, centers


def plot_structured_raster(role_paths, trial_meta, info, out_png):
    """Epoch-coded raster: each bin coloured by its Viterbi state's ROLE."""
    n_trials, _ = role_paths.shape
    win_start = info["bin_centers"][0] - info["bin_s"] / 2
    win_end = info["bin_centers"][-1] + info["bin_s"] / 2
    cmap = ListedColormap(["#bbbbbb", "#1f77b4", "#ff7f0e", "#2ca02c"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)

    fig, ax = plt.subplots(figsize=(8, max(4, n_trials * 0.05 + 2)))
    im = ax.imshow(role_paths, aspect="auto", interpolation="nearest",
                   cmap=cmap, norm=norm, extent=[win_start, win_end, n_trials, 0])
    ax.axvline(0.0, color="k", lw=1.0, ls="--")

    boundaries, labels, centers = _condition_bands(trial_meta, n_trials)
    for b in boundaries[:-1]:
        ax.axhline(b, color="w", lw=0.6)
    ax.set_yticks(centers)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("time from stimulus onset (s)")
    ax.set_title("Structured HMM: baseline → early → middle → late")
    cbar = fig.colorbar(im, ax=ax, ticks=[0, 1, 2, 3], fraction=0.04)
    cbar.ax.set_yticklabels(["baseline", "early", "middle", "late"])
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def plot_state_raster(paths, trial_meta, info, K, late_state, out_png):
    """Free-K mode: raster of raw Viterbi state ids, trials grouped by condition."""
    n_trials, _ = paths.shape
    win_start = info["bin_centers"][0] - info["bin_s"] / 2
    win_end = info["bin_centers"][-1] + info["bin_s"] / 2

    cmap = ListedColormap(plt.get_cmap("tab10").colors[:K])
    norm = BoundaryNorm(np.arange(-0.5, K + 0.5), cmap.N)

    fig, ax = plt.subplots(figsize=(8, max(4, n_trials * 0.06 + 2)))
    im = ax.imshow(paths, aspect="auto", interpolation="nearest",
                   cmap=cmap, norm=norm, extent=[win_start, win_end, n_trials, 0])
    ax.axvline(0.0, color="k", lw=1.2, ls="--")

    boundaries, labels, centers = _condition_bands(trial_meta, n_trials)
    for b in boundaries[:-1]:
        ax.axhline(b, color="w", lw=0.8)
    ax.set_yticks(centers)
    ax.set_yticklabels(labels, fontsize=7)

    ax.set_xlabel("time from stimulus onset (s)")
    ax.set_title(f"Viterbi state per trial  (K={K}, late state = {late_state})")
    cbar = fig.colorbar(im, ax=ax, ticks=np.arange(K), fraction=0.04)
    cbar.set_label("state")
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def plot_model_selection(rows, best_K, selection, out_png):
    """Free-K mode: AIC and BIC against K on twin axes, chosen K marked."""
    Ks = [r["K"] for r in rows]
    fig, ax1 = plt.subplots(figsize=(6, 4))
    l1, = ax1.plot(Ks, [r["AIC"] for r in rows], "o-", color="#cc6677", label="AIC")
    ax1.set_xlabel("number of states (K)")
    ax1.set_ylabel("AIC", color="#cc6677")
    ax1.tick_params(axis="y", labelcolor="#cc6677")

    ax2 = ax1.twinx()
    l2, = ax2.plot(Ks, [r["BIC"] for r in rows], "s--", color="#4477aa", label="BIC")
    ax2.set_ylabel("BIC", color="#4477aa")
    ax2.tick_params(axis="y", labelcolor="#4477aa")

    ax1.axvline(best_K, color="k", ls=":", lw=1.2)
    ax1.set_xticks(Ks)
    ax1.set_title(f"Model selection — chosen K={best_K} (by {selection.upper()})")
    ax1.legend(handles=[l1, l2], loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def _boxplot(data, labels, ylabel, title, out_png, figsize=(6, 4)):
    """Small boxplot helper used by the summaries."""
    if not data:
        return
    fig, ax = plt.subplots(figsize=figsize)
    ax.boxplot(data, labels=labels, showmeans=True)
    ax.tick_params(axis="x", labelsize=6)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def _bar_transition_variability(trv_df, out_png):
    """Trial-to-trial onset SD per (condition, transition)."""
    if trv_df.empty:
        return
    fig, ax = plt.subplots(figsize=(max(6, 0.5 * len(trv_df) + 2), 4))
    x = np.arange(len(trv_df))
    ax.bar(x, trv_df["std_onset_s"], color="#cc6677")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n{t}" for c, t in zip(trv_df["condition"],
                                                    trv_df["transition"])],
                       rotation=90, fontsize=5)
    ax.set_ylabel("trial-to-trial onset std (s)")
    ax.set_title("Transition-timing variability")
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


# ============================================================================
# Shared summary pieces
# ============================================================================
def _epoch_order(epochs):
    """Sort epoch labels into temporal order."""
    return sorted(epochs, key=lambda e: {"early": 0, "middle": 1, "late": 2}.get(e, 9))


def _transition_variability(occ, trans_map, with_tastant=False):
    """Median / SD / IQR of each consecutive-epoch transition's onset, per condition."""
    trv = []
    for c, sub in occ.groupby("condition"):
        for trans, epoch in trans_map:
            v = sub[sub["epoch"] == epoch]["onset_s"].dropna().values
            if not len(v):
                continue
            row = {"condition": c, "transition": trans, "n": int(len(v)),
                   "median_onset_s": float(np.median(v)),
                   "std_onset_s": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                   "iqr_onset_s": float(np.percentile(v, 75) - np.percentile(v, 25))}
            if with_tastant:
                row["tastant"] = condition_to_tastant(c)
            trv.append(row)
    return pd.DataFrame(trv)


def _late_onset_by_tastant_test(late_onsets_df, summary_dir, value_col="onset_s"):
    """
    Kruskal-Wallis on late-state onset across the three tastants + a boxplot.

    Palatability is the late epoch's business (Sadacca et al. 2016); if the
    tastants differ in palatability, their late-state onsets may differ too.
    """
    empty = late_onsets_df.empty or value_col not in late_onsets_df.columns
    by_tast = {
        t: (np.array([]) if empty else
            late_onsets_df[late_onsets_df["tastant"] == t][value_col].dropna().values)
        for t in BASE_TASTANTS}
    present = {t: v for t, v in by_tast.items() if len(v) > 0}

    kw_stat, kw_p = np.nan, np.nan
    if len(present) >= 2 and sum(len(v) for v in present.values()) >= 3:
        try:
            kw_stat, kw_p = kruskal(*present.values())
        except ValueError:
            pass

    pd.DataFrame([{
        "test": "kruskal_wallis_late_onset_by_tastant",
        "statistic": kw_stat, "p_value": kw_p,
        "n_quinine": len(by_tast["quinine"]), "n_dena": len(by_tast["dena"]),
        "n_prop": len(by_tast["prop"]),
    }]).to_csv(summary_dir / "palatability_onset_test.csv", index=False)

    if present:
        ptxt = (f"Kruskal-Wallis p={kw_p:.3f}" if np.isfinite(kw_p)
                else "Kruskal-Wallis p=n/a")
        _boxplot([present[t] for t in present], list(present),
                 "late-state onset (s)", f"Late-state onset by tastant\n{ptxt}",
                 summary_dir / "late_state_occupancy_by_taste.png", figsize=(5, 4))

    return kw_stat, kw_p


def _write_confusions(pdf, conditions, out_dir):
    """Condition / tastant / concentration confusion matrices + accuracies."""
    confusion(pdf, "true_condition", "predicted_condition", conditions
              ).to_csv(out_dir / "confusion_matrix_condition.csv")
    confusion(pdf, "true_taste", "predicted_taste", BASE_TASTANTS
              ).to_csv(out_dir / "confusion_matrix_taste.csv")
    confusion(pdf, "true_conc", "predicted_conc", CONCENTRATIONS
              ).to_csv(out_dir / "confusion_matrix_conc.csv")
    return {
        "condition": float((pdf["true_condition"] == pdf["predicted_condition"]).mean()),
        "taste": float((pdf["true_taste"] == pdf["predicted_taste"]).mean()),
        "conc": float((pdf["true_conc"] == pdf["predicted_conc"]).mean()),
        "n": int(len(pdf)),
    }


# ============================================================================
# Structured mode (default): one pooled feed-forward HMM per session
# ============================================================================
def process_session_structured(sd, region, args, out_root):
    """
    Fit ONE structured feed-forward Poisson HMM per session (all conditions
    together, shared baseline), then cross-validate timing + leak-free condition
    prediction. Returns a one-element list of result dicts.
    """
    name = sd["session_name"]
    units = sd["split"].get(region, [])
    N = len(units)
    if N < args.min_neurons:
        log.info(f"  SKIP {name}: only {N} {region} neurons "
                 f"(< min_neurons={args.min_neurons}).")
        return [{"status": "skipped", "session": name, "region": region,
                 "n_neurons": N, "reason": f"<{args.min_neurons} neurons"}]

    datas, trial_meta, info = build_trial_arrays(
        sd, units, args.win_start, args.win_end, args.bin_ms)
    bc = info["bin_centers"]
    bin_s = info["bin_s"]
    conditions = sorted(sd["onsets_by_cond"])
    C = len(conditions)
    B, E = args.n_baseline_states, args.n_epochs
    epoch_names = chain_epoch_names(E)
    layout = structured_state_layout(B, C, E)
    n_states, base_idx, chains = layout
    mask = structured_transition_mask(B, C, E)

    log.info(f"  {name}: STRUCTURED HMM — {N} neurons, {len(datas)} trials, "
             f"{info['n_bins']} bins ({args.bin_ms} ms), fit window "
             f"[{args.win_start},{args.win_end}]s.")
    log.info(f"  {name}: states = {B} baseline + {E}x{C} conditions = {n_states} "
             f"({'->'.join(epoch_names)} per condition; {epoch_names[-1]} = sink).")

    base_rate, cond_rates = compute_init_rates(datas, trial_meta, info, conditions, E)

    log.info(f"  {name}: fitting {args.n_restarts} restarts (Baum-Welch, masked "
             f"M-step) ...")
    try:
        model, best_ll, lls = fit_structured_hmm(
            datas, layout, base_rate, cond_rates, mask,
            n_restarts=args.n_restarts, seed=args.seed,
            init_noise=args.init_noise, em_max_iter=args.em_max_iter)
    except Exception as exc:
        log.warning(f"  {name}: structured fit FAILED ({exc}) — skipping session.")
        return [{"status": "failed", "session": name, "region": region,
                 "n_neurons": N, "reason": str(exc)}]

    if not model.monitor_.converged:
        log.warning(f"  {name}: structured HMM did NOT converge in "
                    f"{args.em_max_iter} iters — skipping session "
                    f"(Moran & Katz drop rule).")
        return [{"status": "failed", "session": name, "region": region,
                 "n_neurons": N, "reason": "did not converge"}]

    lls_arr = np.array(lls)
    leak = transmat_leak(model, mask)      # forbidden-transition mass; must be ~0
    late_states = [chain[-1] for chain in chains]
    sinks_ok = all(np.isclose(model.transmat_[l, l], 1.0) for l in late_states)
    log.info(f"  {name}: best LL={best_ll:.1f}; LL spread "
             f"[{lls_arr.min():.1f}, {lls_arr.max():.1f}] over {len(lls)} "
             f"restarts; transmat off-structure leak={leak:.2e}; "
             f"late sinks OK={sinks_ok}.")

    # ── Full-fit outputs (parameters + Viterbi rasters) ──
    sdir = out_root / name
    sdir.mkdir(parents=True, exist_ok=True)

    state_names = [f"baseline_{i}" for i in base_idx]
    for c in conditions:
        state_names += [f"{c}_{nm}" for nm in epoch_names]
    pd.DataFrame(model.transmat_, index=state_names, columns=state_names
                 ).to_csv(sdir / "transition_matrix.csv")
    pd.DataFrame(model.lambdas_ / bin_s, index=state_names,
                 columns=[f"unit_{u}" for u in units]
                 ).to_csv(sdir / "state_emissions.csv")     # Hz

    X_list = [np.asarray(d).astype(np.int64) for d in datas]
    paths = np.vstack([model.predict(x) for x in X_list])
    np.save(sdir / "trial_state_paths.npy", paths)

    role_paths = role_of_state_array(B, C, E)[paths]
    plot_structured_raster(role_paths, trial_meta, info, sdir / "state_raster.png")
    trial_meta.to_csv(sdir / "trial_metadata.csv", index=False)

    cond_index = {c: i for i, c in enumerate(conditions)}
    pred_rows = None

    if args.do_cv:
        # ── The headline analysis: held-out timing + leak-free prediction ──
        log.info(f"  {name}: {args.cv_folds}-fold condition-stratified CV "
                 f"(out-of-sample timing + leak-free condition prediction) ...")
        epoch_rows, pred_rows = cv_structured_session(
            X_list, trial_meta, info, layout, mask, conditions, name, N,
            n_epochs=E, cv_folds=args.cv_folds,
            occupancy_thresh=args.occupancy_thresh, n_restarts=args.n_restarts,
            seed=args.seed, init_noise=args.init_noise,
            em_max_iter=args.em_max_iter)
        out_of_sample = True
    else:
        # ── In-sample timing from the full-data fit (diagnostic only) ──
        epoch_rows = []
        for ti in range(len(X_list)):
            cond = trial_meta.iloc[ti]["condition"]
            P = model.predict_proba(X_list[ti])               # (T, n_states)
            for epoch, st in zip(epoch_names, chains[cond_index[cond]]):
                onset, offset, span, occupied = epoch_occupancy_row(
                    P, st, bc, bin_s, args.occupancy_thresh)
                epoch_rows.append({
                    "session": name, "condition": cond,
                    "tastant": condition_to_tastant(cond), "trial": int(ti),
                    "fold": -1, "epoch": epoch, "state": int(st),
                    "onset_s": onset, "offset_s": offset, "span_s": span,
                    "occupied": occupied, "out_of_sample": False,
                })
        out_of_sample = False

    epoch_df = pd.DataFrame(epoch_rows)
    for c in conditions:
        cdir = sdir / c
        cdir.mkdir(parents=True, exist_ok=True)
        epoch_df[epoch_df["condition"] == c].to_csv(cdir / "epoch_timing.csv",
                                                    index=False)

    pred_acc = {}
    if pred_rows:
        pred_df = pd.DataFrame(pred_rows)
        pred_df.to_csv(sdir / "cv_predictions.csv", index=False)
        pred_acc = _write_confusions(pred_df, conditions, sdir)
        log.info(f"  {name}: CV prediction accuracy — "
                 f"condition={pred_acc['condition']:.3f} (chance 0.167), "
                 f"taste={pred_acc['taste']:.3f} (0.333), "
                 f"conc={pred_acc['conc']:.3f} (0.500); n={pred_acc['n']} trials.")

    return [{
        "status": "ok", "session": name, "region": region, "n_neurons": N,
        "n_states": n_states, "n_baseline": B, "n_conditions": C,
        "n_epochs": E, "conditions": conditions, "bin_s": bin_s,
        "best_ll": best_ll, "ll_min": float(lls_arr.min()),
        "ll_max": float(lls_arr.max()), "transmat_leak": leak, "converged": True,
        "epoch_rows": epoch_rows, "out_of_sample": out_of_sample,
        "pred_rows": pred_rows, "pred_acc": pred_acc, "paths": paths,
        "role_paths": role_paths, "trial_meta": trial_meta, "bin_centers": bc,
    }]


def write_summary_structured(results, out_root):
    """
    Cross-session summary of the pooled structured fits (Moran & Katz 2014 Fig. 7):
    per-epoch onset/span distributions, transition-timing variability, the
    late-onset-by-tastant test, and pooled leak-free prediction accuracy.
    """
    ok = [r for r in results if r["status"] == "ok"]
    summary_dir = out_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    if not ok:
        log.info("No structured sessions processed — summary skipped.")
        return

    df = pd.DataFrame([row for r in ok for row in r["epoch_rows"]])
    df.to_csv(summary_dir / "structured_epoch_timing.csv", index=False)

    occ = df[df["occupied"]].copy()
    order = _epoch_order(df["epoch"].unique())

    if not occ.empty:
        (occ.groupby(["condition", "epoch"])
            .agg(n=("onset_s", "size"),
                 onset_median=("onset_s", "median"), onset_std=("onset_s", "std"),
                 offset_median=("offset_s", "median"), offset_std=("offset_s", "std"),
                 span_median=("span_s", "median"), span_std=("span_s", "std"))
            .reset_index()
            .to_csv(summary_dir / "structured_epoch_summary.csv", index=False))

    # Consecutive-epoch transitions: 3 epochs -> early->middle, middle->late;
    # 2 epochs -> early->late. Each transition time IS the later epoch's onset.
    trans_map = [(f"{a}->{b}", b) for a, b in zip(order[:-1], order[1:])]
    trv_df = _transition_variability(occ, trans_map)
    trv_df.to_csv(summary_dir / "structured_transition_variability.csv", index=False)

    for col, title, fname in (
            ("onset_s", "Epoch onset times (all sessions × conditions)",
             "structured_epoch_onsets.png"),
            ("span_s", f"Epoch span (Moran & Katz Fig. 7, {len(order)}-epoch)",
             "structured_epoch_spans.png")):
        keep = [(e, occ[occ["epoch"] == e][col].dropna().values) for e in order]
        keep = [(e, d) for e, d in keep if len(d)]
        _boxplot([d for _, d in keep], [e for e, _ in keep],
                 f"{col.replace('_s', '')} (s)", title, summary_dir / fname)

    _bar_transition_variability(trv_df, summary_dir / "structured_transition_variability.png")

    kw_stat, kw_p = _late_onset_by_tastant_test(
        occ[occ["epoch"] == "late"], summary_dir)

    # ── Pooled leak-free prediction accuracy + confusion matrices ──
    pred_all = [row for r in ok for row in (r.get("pred_rows") or [])]
    acc = None
    if pred_all:
        pdf = pd.DataFrame(pred_all)
        pdf.to_csv(summary_dir / "cv_predictions_all.csv", index=False)
        conds = ok[0]["conditions"]
        acc = _write_confusions(pdf, conds, summary_dir)
        pd.DataFrame([
            {"target": "condition", "accuracy": acc["condition"], "chance": 1 / 6,
             "n": acc["n"]},
            {"target": "taste", "accuracy": acc["taste"], "chance": 1 / 3,
             "n": acc["n"]},
            {"target": "concentration", "accuracy": acc["conc"], "chance": 1 / 2,
             "n": acc["n"]},
        ]).to_csv(summary_dir / "prediction_accuracy.csv", index=False)

        cm = confusion(pdf, "true_condition", "predicted_condition", conds)
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm.values, cmap="Blues")
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels(conds, rotation=90, fontsize=7)
        ax.set_yticks(range(len(conds)))
        ax.set_yticklabels(conds, fontsize=7)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"Leak-free condition prediction\nacc={acc['condition']:.3f} "
                     f"(chance {1/6:.3f}), n={acc['n']}")
        for i in range(len(conds)):
            for j in range(len(conds)):
                ax.text(j, i, int(cm.values[i, j]), ha="center", va="center",
                        fontsize=6, color="black")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(summary_dir / "confusion_matrix_condition.png", dpi=130)
        plt.close(fig)

    oos = ok[0].get("out_of_sample", False)
    log.info(f"Structured summary: {len(ok)} sessions, {ok[0]['n_states']} states "
             f"each, {len(df)} epoch rows "
             f"({'out-of-sample' if oos else 'in-sample'}).")
    for e in order:
        v = occ[occ["epoch"] == e]["onset_s"].dropna().values
        if len(v):
            log.info(f"  {e}: median onset {np.median(v):.3f}s, "
                     f"trial-to-trial std {np.std(v):.3f}s (n={len(v)}).")
    if acc:
        log.info(f"Leak-free prediction (pooled, n={acc['n']}): "
                 f"condition={acc['condition']:.3f} (chance {1/6:.3f}), "
                 f"taste={acc['taste']:.3f} (chance {1/3:.3f}), "
                 f"conc={acc['conc']:.3f} (chance {1/2:.3f}).")
    if np.isfinite(kw_p):
        log.info(f"Late-state onset by tastant: Kruskal-Wallis H={kw_stat:.2f}, "
                 f"p={kw_p:.4f}.")
    log.info(f"Summary written to {summary_dir}")


# ============================================================================
# Per-condition mode: one independent chain HMM per condition
# ============================================================================
def process_session_per_condition(sd, region, args, out_root):
    """
    Fit a SEPARATE structured chain HMM for EACH condition on that condition's
    trials only (the Sadacca et al. 2016 per-tastant design; no shared baseline,
    no cross-condition parameters). Returns one result dict per condition.
    """
    name = sd["session_name"]
    units = sd["split"].get(region, [])
    N = len(units)
    if N < args.min_neurons:
        log.info(f"  SKIP {name}: only {N} {region} neurons "
                 f"(< min_neurons={args.min_neurons}).")
        return [{"status": "skipped", "session": name, "region": region,
                 "n_neurons": N, "reason": f"<{args.min_neurons} neurons"}]

    datas_all, trial_meta, info = build_trial_arrays(
        sd, units, args.win_start, args.win_end, args.bin_ms)
    bc = info["bin_centers"]
    bin_s = info["bin_s"]
    conditions = sorted(sd["onsets_by_cond"])
    B, E = args.n_baseline_states, args.n_epochs
    epoch_names = chain_epoch_names(E)
    layout = chain_state_layout(B, E)
    n_states, base_idx, chain_idx = layout
    mask = chain_transition_mask(B, E)
    roles = chain_role_array(B, E)

    log.info(f"  {name}: PER-CONDITION structured HMM — {N} neurons, "
             f"{len(conditions)} conditions x ({B} baseline + {E} epochs) = "
             f"{n_states} states each (fit window "
             f"[{args.win_start},{args.win_end}]s, {args.bin_ms} ms).")

    results = []
    for cond in conditions:
        idx = trial_meta.index[trial_meta["condition"] == cond].tolist()
        if not idx:
            continue
        datas = [datas_all[i] for i in idx]
        sub_meta = trial_meta.iloc[idx].reset_index(drop=True)
        tastant = condition_to_tastant(cond)
        tag = f"{name}/{cond}"

        base_rate, chain_rates = compute_chain_init_rates(datas, info, E)
        log.info(f"  {tag}: fitting on {len(datas)} trials (this condition only), "
                 f"{args.n_restarts} restarts ...")
        try:
            model, best_ll, lls = fit_chain_hmm(
                datas, layout, base_rate, chain_rates, mask,
                n_restarts=args.n_restarts, seed=args.seed,
                init_noise=args.init_noise, em_max_iter=args.em_max_iter)
        except Exception as exc:
            log.warning(f"  {tag}: fit FAILED ({exc}) — skipping this condition.")
            results.append({"status": "failed", "session": name, "region": region,
                            "condition": cond, "tastant": tastant,
                            "n_neurons": N, "reason": str(exc)})
            continue

        if not model.monitor_.converged:
            log.warning(f"  {tag}: did NOT converge in {args.em_max_iter} iters — "
                        f"skipping this condition (Moran & Katz / Sadacca drop rule).")
            results.append({"status": "failed", "session": name, "region": region,
                            "condition": cond, "tastant": tastant,
                            "n_neurons": N, "reason": "did not converge"})
            continue

        lls_arr = np.array(lls)
        leak = transmat_leak(model, mask)
        sink = chain_idx[-1]
        sink_ok = bool(np.isclose(model.transmat_[sink, sink], 1.0))
        log.info(f"  {tag}: best LL={best_ll:.1f}; spread "
                 f"[{lls_arr.min():.1f}, {lls_arr.max():.1f}] over {len(lls)} "
                 f"restarts; off-structure leak={leak:.2e}; late sink OK={sink_ok}.")

        cdir = out_root / name / cond
        cdir.mkdir(parents=True, exist_ok=True)
        state_names = ([f"baseline_{i}" for i in base_idx]
                       + [f"{cond}_{nm}" for nm in epoch_names])
        pd.DataFrame(model.transmat_, index=state_names, columns=state_names
                     ).to_csv(cdir / "transition_matrix.csv")
        pd.DataFrame(model.lambdas_ / bin_s, index=state_names,
                     columns=[f"unit_{u}" for u in units]
                     ).to_csv(cdir / "state_emissions.csv")     # Hz

        X_list = [np.asarray(d).astype(np.int64) for d in datas]
        paths = np.vstack([model.predict(x) for x in X_list])
        np.save(cdir / "trial_state_paths.npy", paths)
        plot_structured_raster(roles[paths], sub_meta, info, cdir / "state_raster.png")
        sub_meta.to_csv(cdir / "trial_metadata.csv", index=False)

        # Per-trial epoch occupancy (posterior > occupancy_thresh). NOTE: these
        # fits are in-sample — this mode measures state structure, not decoding.
        epoch_rows = []
        for ti in range(len(X_list)):
            P = model.predict_proba(X_list[ti])               # (T, n_states)
            for nm, st in zip(epoch_names, chain_idx):
                onset, offset, span, occupied = epoch_occupancy_row(
                    P, st, bc, bin_s, args.occupancy_thresh)
                epoch_rows.append({
                    "session": name, "condition": cond, "tastant": tastant,
                    "trial": int(ti), "epoch": nm, "state": int(st),
                    "onset_s": onset, "offset_s": offset, "span_s": span,
                    "occupied": occupied,
                })
        pd.DataFrame(epoch_rows).to_csv(cdir / "epoch_timing.csv", index=False)

        results.append({
            "status": "ok", "session": name, "region": region,
            "condition": cond, "tastant": tastant, "n_neurons": N,
            "n_states": n_states, "n_baseline": B, "n_epochs": E,
            "n_trials": len(datas), "bin_s": bin_s, "best_ll": best_ll,
            "ll_min": float(lls_arr.min()), "ll_max": float(lls_arr.max()),
            "transmat_leak": leak, "converged": True, "epoch_rows": epoch_rows,
            "paths": paths, "trial_meta": sub_meta, "bin_centers": bc,
        })

    if not results:
        results.append({"status": "failed", "session": name, "region": region,
                        "reason": "no trials in any condition"})
    return results


def write_summary_per_condition(results, out_root):
    """Cross session×condition summary of the per-condition chain fits."""
    ok = [r for r in results if r["status"] == "ok"]
    summary_dir = out_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    if not ok:
        log.info("No per-condition models processed — summary skipped.")
        return

    df = pd.DataFrame([row for r in ok for row in r["epoch_rows"]])
    df.to_csv(summary_dir / "structured_epoch_timing.csv", index=False)

    occ = df[df["occupied"]].copy()
    epochs = _epoch_order(df["epoch"].unique())

    # Occupancy rate per (condition, epoch): fraction of trials in which the
    # epoch's posterior ever crosses the threshold at all.
    occ_rate = (df.groupby(["condition", "tastant", "epoch"])["occupied"]
                .agg(n_trials="size", n_occupied="sum")
                .reset_index())
    occ_rate["occupancy_rate"] = occ_rate["n_occupied"] / occ_rate["n_trials"]
    occ_rate.to_csv(summary_dir / "occupancy_rates.csv", index=False)

    def _agg(group_cols):
        if occ.empty:
            return pd.DataFrame()
        return (occ.groupby(group_cols)
                .agg(n=("onset_s", "size"),
                     onset_median=("onset_s", "median"), onset_std=("onset_s", "std"),
                     offset_median=("offset_s", "median"),
                     span_median=("span_s", "median"), span_std=("span_s", "std"))
                .reset_index())

    _agg(["condition", "epoch"]).to_csv(
        summary_dir / "structured_epoch_summary_by_condition.csv", index=False)
    _agg(["tastant", "epoch"]).to_csv(
        summary_dir / "structured_epoch_summary_by_tastant.csv", index=False)

    trans_map = ([("early->middle", "middle"), ("middle->late", "late")]
                 if "middle" in epochs else [("early->late", "late")])
    trv_df = _transition_variability(occ, trans_map, with_tastant=True)
    trv_df.to_csv(summary_dir / "structured_transition_variability.csv", index=False)

    if not occ.empty:
        for col, fname in (("onset_s", "structured_epoch_onsets.png"),
                           ("span_s", "structured_epoch_spans.png")):
            keep = [(e, occ[occ["epoch"] == e][col].dropna().values) for e in epochs]
            keep = [(e, d) for e, d in keep if len(d)]
            _boxplot([d for _, d in keep], [e for e, _ in keep],
                     f"{col.replace('_s', '')} (s)",
                     f"Epoch {col.replace('_s', '')} (pooled)", summary_dir / fname)

        data, labels = [], []
        for g in sorted(occ["tastant"].unique()):
            for e in epochs:
                d = occ[(occ["tastant"] == g) & (occ["epoch"] == e)]["onset_s"].dropna().values
                if len(d):
                    data.append(d)
                    labels.append(f"{g}\n{e}")
        _boxplot(data, labels, "onset (s)", "Epoch onset by tastant",
                 summary_dir / "structured_epoch_onsets_by_tastant.png",
                 figsize=(max(6, 1.1 * len(labels) + 2), 4))

    _bar_transition_variability(trv_df,
                                summary_dir / "structured_transition_variability.png")
    kw_stat, kw_p = _late_onset_by_tastant_test(
        occ[occ["epoch"] == "late"], summary_dir)

    n_fail = sum(1 for r in results if r["status"] == "failed")
    log.info(f"Per-condition summary: {len(ok)} condition-models "
             f"({df['session'].nunique()} sessions), {n_fail} failed/skipped, "
             f"{len(df)} epoch rows.")
    for e in epochs:
        v = occ[occ["epoch"] == e]["onset_s"].dropna().values
        rate = df[df["epoch"] == e]["occupied"].mean() if len(df) else float("nan")
        if len(v):
            log.info(f"  {e}: median onset {np.median(v):.3f}s, "
                     f"trial-to-trial std {np.std(v):.3f}s; "
                     f"occupancy rate {rate:.2f} (n_occ={len(v)}).")
    if np.isfinite(kw_p):
        log.info(f"Late-state onset by tastant: Kruskal-Wallis H={kw_stat:.2f}, "
                 f"p={kw_p:.4f}.")
    log.info(f"Summary written to {summary_dir}")


# ============================================================================
# Free-K mode: unstructured HMM, K chosen by AIC / BIC / CV-LL
# ============================================================================
def process_session_free(sd, region, args, out_root):
    """
    Unstructured comparison model: fit one free-K HMM per condition (or one pooled
    model with --no-per_tastant), choosing K by AIC/BIC/CV-LL. No architecture is
    imposed, so the late/palatability state must be identified post hoc.
    """
    name = sd["session_name"]
    units = sd["split"].get(region, [])
    n_neurons = len(units)

    if n_neurons < args.min_neurons:
        log.info(f"  SKIP {name}: only {n_neurons} {region} neurons "
                 f"(< min_neurons={args.min_neurons}).")
        return [{"status": "skipped", "session": name, "region": region,
                 "n_neurons": n_neurons, "reason": f"<{args.min_neurons} neurons"}]

    if args.emission == "categorical":
        datas_all, trial_meta, info = build_trial_symbols(
            sd, units, args.win_start, args.win_end, args.bin_ms, args.seed)
        S = info["alphabet_size"]

        def make_model(K, seed):
            return make_categorical_hmm(K, S, seed=seed, n_restarts=args.n_restarts,
                                        max_iter=args.em_max_iter)

        def param_count(K):
            return categorical_n_params(K, S)
    else:
        datas_all, trial_meta, info = build_trial_arrays(
            sd, units, args.win_start, args.win_end, args.bin_ms)
        S = None

        def make_model(K, seed):
            return make_hmm(K, n_neurons, seed=seed, n_restarts=args.n_restarts,
                            max_iter=args.em_max_iter)

        def param_count(K):
            return poisson_n_params(K, n_neurons)

    n_bins, bin_s = info["n_bins"], info["bin_s"]
    log.info(f"  {name}: {n_neurons} {region} neurons, {len(datas_all)} trials, "
             f"{n_bins} bins/trial ({args.bin_ms} ms), emission={args.emission}"
             + (f", alphabet S={S}" if S is not None else ""))

    if args.per_tastant:
        groups = [(c, trial_meta.index[trial_meta["condition"] == c].tolist())
                  for c in sorted(sd["onsets_by_cond"])]
    else:
        groups = [("ALL", list(range(len(datas_all))))]

    results = []
    for group_label, idx in groups:
        if not idx:
            continue
        datas = [datas_all[i] for i in idx]
        sub_meta = trial_meta.iloc[idx].reset_index(drop=True)
        tastant = (condition_to_tastant(group_label)
                   if group_label != "ALL" else "ALL")
        tag = f"{name}/{group_label}"

        log.info(f"  {tag}: {len(datas)} trials — selecting K in "
                 f"{args.k_values} by {args.selection.upper()} ...")
        try:
            best_K, sel_rows, models = select_k(
                datas, args.k_values, make_model, param_count,
                selection=args.selection, compute_cv_ll=args.compute_cv_ll,
                n_cv_folds=args.n_cv_folds, seed=args.seed)
        except Exception as exc:
            log.warning(f"  {tag}: fit FAILED ({exc}) — skipping this "
                        f"(session, tastant).")
            results.append({"status": "failed", "session": name, "region": region,
                            "condition": group_label, "tastant": tastant,
                            "n_neurons": n_neurons, "reason": str(exc)})
            continue

        model = models[best_K]
        if getattr(model, "converged", True) is False:
            log.warning(f"  {tag}: chosen K={best_K} fit did NOT converge "
                        f"(hit em_max_iter={args.em_max_iter}); results reported "
                        f"but interpret with caution.")

        ana = analyze_states(model, datas, info, best_K, args.emission)
        paths, late_state = ana["paths"], ana["late_state"]
        emissions = model.get_emissions()

        gdir = out_root / name / group_label
        gdir.mkdir(parents=True, exist_ok=True)

        if args.emission == "categorical":
            emis_df = pd.DataFrame(
                emissions, index=[f"state_{k}" for k in range(best_K)],
                columns=["no_spike"] + [f"unit_{u}" for u in units])  # K x S probs
        else:
            emis_df = pd.DataFrame(
                emissions / bin_s, index=[f"state_{k}" for k in range(best_K)],
                columns=[f"unit_{u}" for u in units])                 # Hz
        emis_df.to_csv(gdir / "state_emissions.csv")

        pd.DataFrame(model.get_transitions(),
                     index=[f"from_state_{k}" for k in range(best_K)],
                     columns=[f"to_state_{k}" for k in range(best_K)]
                     ).to_csv(gdir / "transition_matrix.csv")

        np.save(gdir / "trial_state_paths.npy", paths)
        pd.DataFrame(sel_rows).to_csv(gdir / "model_selection_by_K.csv", index=False)
        sub_meta.to_csv(gdir / "trial_metadata.csv", index=False)

        plot_state_raster(paths, sub_meta, info, best_K, late_state,
                          gdir / "state_raster.png")
        plot_model_selection(sel_rows, best_K, args.selection,
                             gdir / "model_selection_by_K.png")

        results.append({
            "status": "ok", "session": name, "region": region,
            "condition": group_label, "tastant": tastant,
            "emission": args.emission, "n_neurons": n_neurons, "alphabet_size": S,
            "n_trials": len(datas), "n_bins": n_bins, "bin_s": bin_s,
            "chosen_K": best_K, "selection": args.selection,
            "converged": getattr(model, "converged", True),
            "late_state": late_state, "paths": paths, "trial_meta": sub_meta,
            "bin_centers": info["bin_centers"], "onsets": ana["onsets"],
            "late_onsets": ana["late_onsets"], "durations": ana["durations"],
            "sel_rows": sel_rows,
        })

    if not results:
        results.append({"status": "failed", "session": name, "region": region,
                        "reason": "no trials in any group"})
    return results


def write_summary_free(results, out_root):
    """Cross-session summary of the free-K fits: chosen K, late-state onset
    variability, dwell durations, and late-onset by tastant."""
    ok = [r for r in results if r["status"] == "ok"]
    summary_dir = out_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    if not ok:
        log.info("No successfully processed sessions — summary skipped.")
        return

    criterion = ok[0].get("selection", "").upper()

    # ── 1. chosen number of states (one row per fitted model: session × tastant) ──
    nstate_df = pd.DataFrame([{
        "session": r["session"], "condition": r.get("condition", ""),
        "tastant": r.get("tastant", ""), "region": r["region"],
        "emission": r.get("emission", ""), "n_neurons": r["n_neurons"],
        "alphabet_size": r.get("alphabet_size"), "n_trials": r["n_trials"],
        "chosen_K": r["chosen_K"], "selection_criterion": r.get("selection", ""),
        "converged": r.get("converged", True), "late_state": r["late_state"],
    } for r in ok])
    nstate_df.to_csv(summary_dir / "number_of_states.csv", index=False)

    ks = nstate_df["chosen_K"].values
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(ks, bins=np.arange(ks.min() - 0.5, ks.max() + 1.5),
            color="#4477aa", edgecolor="k")
    ax.set_xlabel("chosen number of states (K)")
    ax.set_ylabel("# models (session × tastant)")
    ax.set_xticks(np.arange(ks.min(), ks.max() + 1))
    ax.set_title(f"Selected HMM state count (selected by {criterion})")
    fig.tight_layout()
    fig.savefig(summary_dir / "number_of_states_hist.png", dpi=130)
    plt.close(fig)

    # ── 2. transition times (focus: the transition INTO the late state) ──
    trans_rows = []
    for r in ok:
        for k, times in r["onsets"].items():
            # The late state uses the exclusion-filtered onsets; other states use
            # their raw first-occurrence times.
            arr = np.asarray(r["late_onsets"] if k == r["late_state"] else times,
                             dtype=float)
            if arr.size:
                med = float(np.median(arr))
                std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
                iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
            else:
                med = std = iqr = np.nan
            trans_rows.append({
                "session": r["session"], "condition": r.get("condition", ""),
                "tastant": r.get("tastant", ""), "state": k,
                "is_late_state": (k == r["late_state"]),
                "median_onset_s": med, "std_onset_s": std, "iqr_onset_s": iqr,
                "n_trials_present": int(arr.size),
            })
    trans_df = pd.DataFrame(trans_rows)
    trans_df.to_csv(summary_dir / "transition_times.csv", index=False)

    late = trans_df[trans_df["is_late_state"]
                    & trans_df["median_onset_s"].notna()].reset_index(drop=True)
    if not late.empty:
        fig, ax = plt.subplots(figsize=(max(6, 0.32 * len(late) + 2), 4.2))
        x = np.arange(len(late))
        ax.errorbar(x, late["median_onset_s"], yerr=late["std_onset_s"],
                    fmt="o", capsize=3, ms=4, color="#cc6677")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s}/{c}" for s, c in zip(late["session"],
                                                       late["condition"])],
                           rotation=90, fontsize=5)
        ax.axhspan(LATE_WINDOW[0], LATE_WINDOW[1], color="grey", alpha=0.1)
        ax.set_ylabel("median late-state onset (s)")
        ax.set_title("Transition time into late/palatability state "
                     "(± trial-to-trial std)")
        fig.tight_layout()
        fig.savefig(summary_dir / "transition_time_variability.png", dpi=130)
        plt.close(fig)

    # ── 3. state dwell durations ──
    dur_df = pd.DataFrame([{
        "session": r["session"], "condition": r.get("condition", ""),
        "tastant": r.get("tastant", ""), "state": k,
        "is_late_state": (k == r["late_state"]),
        "mean_dwell_s": mean_dwell, "frac_occupancy": frac_occ, "n_runs": n_runs,
    } for r in ok for k, (mean_dwell, frac_occ, n_runs) in r["durations"].items()])
    dur_df.to_csv(summary_dir / "state_durations.csv", index=False)

    other_d = dur_df[~dur_df["is_late_state"]]["mean_dwell_s"].dropna().values
    late_d = dur_df[dur_df["is_late_state"]]["mean_dwell_s"].dropna().values
    _boxplot([d for d in (other_d, late_d) if len(d)],
             [lab for lab, d in zip(("other states", "late state"),
                                    (other_d, late_d)) if len(d)],
             "mean dwell duration (s)", "State dwell durations (all fitted models)",
             summary_dir / "state_durations.png", figsize=(5, 4))

    # ── 4. palatability: late-state onset by tastant ──
    # With one model per condition the state identities are not comparable across
    # tastants, so we compare the late-state ONSET (Sadacca's palatability read-out).
    pal_df = pd.DataFrame([{
        "session": r["session"], "condition": r.get("condition", ""),
        "tastant": r.get("tastant", ""), "late_onset_s": float(t),
    } for r in ok for t in r["late_onsets"]])
    pal_df.to_csv(summary_dir / "palatability_state_by_taste.csv", index=False)

    kw_stat, kw_p = _late_onset_by_tastant_test(pal_df, summary_dir,
                                                value_col="late_onset_s")

    kcol = nstate_df["chosen_K"]
    log.info(f"Chosen K (by {criterion}): median={kcol.median():.1f}, "
             f"range {int(kcol.min())}-{int(kcol.max())} over {len(kcol)} models.")
    if np.isfinite(kw_p):
        log.info(f"Late-state onset by tastant: Kruskal-Wallis H={kw_stat:.2f}, "
                 f"p={kw_p:.4f}.")
    log.info(f"Summary written to {summary_dir}")


# ============================================================================
# CLI
# ============================================================================
def parse_range(s):
    """Parse a ``"min,max"`` depth range into a float tuple."""
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Bad range '{s}', expected min,max")
    return float(parts[0]), float(parts[1])


def build_parser():
    """Command-line interface."""
    ap = argparse.ArgumentParser(
        description="Structured feed-forward Poisson HMM of GC/S1 taste dynamics "
                    "(Moran & Katz 2014; Sadacca et al. 2016). Default: one pooled "
                    "model per session with cross-validated out-of-sample state "
                    "timing and leak-free generative condition decoding.")

    # Rat / session selection
    ap.add_argument("--rat_dirs", nargs="+", required=True,
                    help="One or more rat data folders, e.g. /path/to/data/rat1.")
    ap.add_argument("--rat_names", nargs="+", required=True,
                    help="Rat names paired 1-to-1 with --rat_dirs, e.g. rat1 rat2 rat3.")
    ap.add_argument("--gc_ranges", nargs="+", default=None,
                    help="GC depth range per rat: min,max (e.g. 898,2220).")
    ap.add_argument("--s1_ranges", nargs="+", default=None,
                    help="S1 depth range per rat: min,max.")
    ap.add_argument("--include_sessions", default=None,
                    help="Comma-separated session names to include.")
    ap.add_argument("--region", choices=["gc", "s1"], default="gc")

    # Model architecture
    ap.add_argument("--hmm_mode", choices=["structured", "per_condition", "free"],
                    default="structured",
                    help="'structured' (default) = ONE pooled feed-forward model per "
                         "session (shared baseline + one chain per condition; "
                         "Moran & Katz 2014). 'per_condition' = a SEPARATE chain HMM "
                         "per condition (Sadacca per-tastant design). 'free' = the "
                         "unstructured free-K AIC/BIC/CV comparison model.")
    ap.add_argument("--n_baseline_states", type=int, default=5,
                    help="Number of fully-interconnected baseline states (default 5).")
    ap.add_argument("--n_epochs", type=int, default=3, choices=[2, 3],
                    help="Driven epochs per condition chain: 3 (early->middle->late, "
                         "default) or 2 (early->late, the exact Sadacca / "
                         "Moran & Katz split).")
    ap.add_argument("--init_noise", type=float, default=0.1,
                    help="Fractional +/- jitter on the initialised firing rates per "
                         "restart; also breaks baseline-state symmetry (default 0.1).")
    ap.add_argument("--occupancy_thresh", type=float, default=0.80,
                    help="Posterior threshold for a state to count as 'occupied' in "
                         "a bin (default 0.80).")

    # Cross-validation
    ap.add_argument("--cv_folds", type=int, default=5,
                    help="Condition-stratified CV folds: parameters are fit on the "
                         "training folds and BOTH state timing AND condition "
                         "prediction are evaluated only on held-out trials (default 5).")
    ap.add_argument("--do_cv", action=argparse.BooleanOptionalAction, default=True,
                    help="Run the cross-validated out-of-sample timing + leak-free "
                         "condition prediction (default on; --no-do_cv reverts to a "
                         "single in-sample fit, which is diagnostic only).")

    # Observation model / windowing
    ap.add_argument("--emission", choices=["categorical", "poisson"],
                    default="categorical",
                    help="Observation model for --hmm_mode free: 'categorical' "
                         "(default) = the Sadacca et al. 2016 single-spike symbol "
                         "HMM; 'poisson' = the per-bin rate-vector HMM. The "
                         "structured modes are always Poisson.")
    ap.add_argument("--per_tastant", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="Free mode: fit a separate HMM per condition (default). "
                         "--no-per_tastant pools all trials into one model.")
    ap.add_argument("--bin_ms", type=int, default=10,
                    help="Bin size in ms (default 10).")
    ap.add_argument("--win_start", type=float, default=None,
                    help="Fit-window start (s) rel. to stimulus onset. Default: -0.2 "
                         "for the structured modes (includes pre-stimulus baseline), "
                         "0.0 for free.")
    ap.add_argument("--win_end", type=float, default=None,
                    help="Fit-window end (s) rel. to stimulus onset (default 2.5).")

    # Free-K model selection
    ap.add_argument("--k_values", default="2,3,4,5,6",
                    help="Free mode: candidate state counts (default 2,3,4,5,6).")
    ap.add_argument("--selection", choices=["aic", "bic", "cv_ll"], default="aic",
                    help="Free mode: criterion for the number of states K. 'aic' "
                         "(default, Sadacca et al. 2016) and 'bic' minimise the "
                         "information criterion; 'cv_ll' maximises the 5-fold "
                         "held-out log-likelihood. AIC/BIC are always logged.")
    ap.add_argument("--compute_cv_ll", action="store_true", default=False,
                    help="Free mode: also compute the K-fold CV held-out LL per K "
                         "(expensive). Implied by --selection cv_ll.")
    ap.add_argument("--n_cv_folds", type=int, default=5,
                    help="Free mode: folds for the held-out-LL computation.")

    # Fitting
    ap.add_argument("--min_neurons", type=int, default=5,
                    help="Skip a session with fewer than this many units in --region.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_restarts", type=int, default=25,
                    help="Baum-Welch restarts per fit; best training-LL kept "
                         "(default 25, per Sadacca et al. 2016).")
    ap.add_argument("--em_max_iter", type=int, default=100,
                    help="Max EM iterations per fit (default 100).")

    # I/O
    ap.add_argument("--cache_dir", default=None,
                    help="Session pickle cache (default <out_folder>/_session_cache).")
    ap.add_argument("--no_cache", action="store_true", default=False)
    ap.add_argument("--rebuild_cache", action="store_true", default=False)
    ap.add_argument("--out_folder", required=True)
    return ap


def main():
    global log

    ap = build_parser()
    args = ap.parse_args()

    if len(args.rat_dirs) != len(args.rat_names):
        ap.error("--rat_dirs and --rat_names must have the same length.")
    n_rats = len(args.rat_dirs)
    if args.gc_ranges and len(args.gc_ranges) != n_rats:
        ap.error(f"--gc_ranges must have {n_rats} entries.")
    if args.s1_ranges and len(args.s1_ranges) != n_rats:
        ap.error(f"--s1_ranges must have {n_rats} entries.")

    gc_ranges = [parse_range(r) for r in (args.gc_ranges or ["0,0"] * n_rats)]
    s1_ranges = [parse_range(r) for r in (args.s1_ranges or ["0,0"] * n_rats)]
    rat_configs = list(zip([Path(d) for d in args.rat_dirs], args.rat_names,
                           gc_ranges, s1_ranges))

    include_sessions = ([s.strip() for s in args.include_sessions.split(",") if s.strip()]
                        if args.include_sessions else None)
    args.k_values = [int(k) for k in args.k_values.split(",") if k.strip()]

    structured_modes = ("structured", "per_condition")
    # The structured models are Poisson by construction — the categorical
    # single-spike representation has no role there.
    if args.hmm_mode in structured_modes:
        args.emission = "poisson"

    # Window defaults: the structured modes include 200 ms of pre-stimulus
    # baseline so the baseline states have undriven data to latch onto.
    if args.win_start is None:
        args.win_start = -0.2 if args.hmm_mode in structured_modes else 0.0
    if args.win_end is None:
        args.win_end = 2.5

    out_root = Path(args.out_folder)
    out_root.mkdir(parents=True, exist_ok=True)
    log = setup_logging(out_root / "hmm_taste_states.log")

    if args.hmm_mode in structured_modes or args.emission == "categorical":
        try:
            import hmmlearn  # noqa: F401
        except ImportError:
            ap.error(f"--hmm_mode {args.hmm_mode} / --emission {args.emission} "
                     f"requires hmmlearn (pip install hmmlearn).")
        log.info(f"HMM backend: hmmlearn {hmmlearn.__version__}.")
    if args.hmm_mode == "structured":
        cvmsg = (f"{args.cv_folds}-fold CV (out-of-sample timing + leak-free "
                 f"condition prediction)" if args.do_cv else "single in-sample fit")
        log.info(f"STRUCTURED feed-forward Poisson HMM (subclassed PoissonHMM with "
                 f"masked M-step; Moran & Katz 2014, {args.n_epochs} driven epochs "
                 f"[{'->'.join(chain_epoch_names(args.n_epochs))}] per condition, "
                 f"late = absorbing sink); {cvmsg}.")
    elif args.hmm_mode == "per_condition":
        log.info(f"PER-CONDITION structured Poisson HMM ({args.n_baseline_states} "
                 f"baseline + {args.n_epochs}-epoch chain per condition; masked "
                 f"M-step; Sadacca et al. 2016 per-tastant design).")
    else:
        log.info(f"FREE-K HMM (emission={args.emission}, K in {args.k_values}, "
                 f"selection={args.selection}).")

    log.info(f"Args: {vars(args)}")
    log.info(f"Region={args.region}  window=[{args.win_start},{args.win_end}]s  "
             f"bin={args.bin_ms}ms")

    cache_dir = (Path(args.cache_dir) if args.cache_dir
                 else (out_root / "_session_cache"))
    if args.no_cache:
        cache_dir = None
    log.info(f"Session cache: {cache_dir} (rebuild={args.rebuild_cache})")

    results = []
    for rat_dir, rat_name, gc_range, s1_range in rat_configs:
        sessions = find_session_dirs(rat_dir, rat_name, include_sessions)
        if not sessions:
            log.info(f"  {rat_name}: no sessions found.")
            continue
        log.info(f"\nRat {rat_name}: {len(sessions)} session(s)")

        for sess_dir in sessions:
            name = sess_dir.name
            try:
                sd = load_or_cache_session(
                    sess_dir, CONDITION_IDS, ID_TO_TASTE, gc_range, s1_range,
                    cache_dir=cache_dir, rebuild=args.rebuild_cache)
            except Exception as exc:
                log.info(f"  {name}: FAILED to load — {exc}")
                results.append({"status": "failed", "session": name,
                                "region": args.region, "reason": str(exc)})
                continue
            if sd is None:
                log.info(f"  {name}: no selected units — skipping.")
                results.append({"status": "skipped", "session": name,
                                "region": args.region,
                                "reason": "no selected units"})
                continue
            try:
                if args.hmm_mode == "structured":
                    results.extend(process_session_structured(
                        sd, args.region, args, out_root))
                elif args.hmm_mode == "per_condition":
                    results.extend(process_session_per_condition(
                        sd, args.region, args, out_root))
                else:
                    results.extend(process_session_free(
                        sd, args.region, args, out_root))
            except Exception as exc:
                log.exception(f"  {name}: processing FAILED — {exc}")
                results.append({"status": "failed", "session": name,
                                "region": args.region, "reason": str(exc)})

    status_rows = [{k: v for k, v in r.items()
                    if k in ("session", "condition", "tastant", "region", "status",
                             "n_neurons", "chosen_K", "converged", "reason")}
                   for r in results]
    if status_rows:
        (out_root / "summary").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(status_rows).to_csv(
            out_root / "summary" / "session_status.csv", index=False)

    n_ok = sum(1 for r in results if r["status"] == "ok")
    n_skip = sum(1 for r in results if r["status"] == "skipped")
    n_fail = sum(1 for r in results if r["status"] == "failed")
    log.info(f"\nProcessed: {n_ok} ok, {n_skip} skipped, {n_fail} failed.")

    if args.hmm_mode == "structured":
        write_summary_structured(results, out_root)
    elif args.hmm_mode == "per_condition":
        write_summary_per_condition(results, out_root)
    else:
        write_summary_free(results, out_root)
    log.info("Done.")


if __name__ == "__main__":
    main()
