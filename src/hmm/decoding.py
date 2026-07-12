"""
Reading the fitted HMM: state timing, the leak check, and LEAK-FREE generative
decoding of the tastant from held-out trials.

Scientific rationale
--------------------
A fitted structured HMM answers two questions, and this module is careful to keep
them honest.

1. **When did each coding epoch start?**  For each trial we take the per-bin
   state posterior and call an epoch state "occupied" in the bins where its
   posterior exceeds ``occupancy_thresh`` (default 0.80). Its onset is the first
   such bin. Because the late state is an absorbing sink (``structure.py``), that
   onset is a single, well-defined, per-trial number — the quantity Moran & Katz
   (2014, J Neurosci 34:1248) and Sadacca et al. (2016, J Neurosci 36:655) show
   jumps at a *variable* latency from trial to trial, which is precisely what a
   trial-averaged PSTH cannot see.

2. **Can the tastant be read out of the state sequence?**  This is where it is
   easy to fool oneself, so read the next section carefully.

LEAK-FREE GENERATIVE DECODING
-----------------------------
The pooled model contains one feed-forward chain per condition. It is tempting to
"decode" a trial by looking at which chain it visited — but if that trial was in
the training set, the chain was *built from it*. Its own spikes shaped the very
rates it is then scored against. Any accuracy so obtained is circular.

Two guards, both essential:

* **The trial is held out.** ``cv_structured_session`` runs condition-stratified
  K-fold CV: the pooled HMM is fit on the training folds ONLY. Every trial is
  held out exactly once, and both the timing (1) and the prediction (2) for a
  trial are computed from a model that never saw it.

* **The trial is NEVER routed to its own chain.** For prediction we do not ask
  which chain the full model happened to put the trial in. We build, from the
  FROZEN pooled parameters, one *restricted single-condition model* per condition
  (``build_restricted_condition_model``): the baseline block plus that one
  condition's chain, with the sub-transition-matrix rows renormalised over the
  retained states. The held-out trial is then scored under all six restricted
  models and assigned to the ``argmax`` log-likelihood. Every condition competes
  on equal terms; the trial's true identity enters nowhere. Chance is 1/6 for
  condition, 1/3 for tastant, 1/2 for concentration.

  This is a *generative* classifier — it asks "under which taste's dynamics is
  this spike train most probable?" — so a correct answer means the state sequence
  itself carries taste information, not merely that some discriminative boundary
  exists.

  Scoring the restricted models is only legitimate because the architecture masks
  every cross-condition transition to zero: no probability mass can flow from one
  taste's chain into another's, so a single chain plus baseline is a complete,
  self-contained generative model rather than a fragment of a bigger one.

* **The leak check.** ``transmat_leak(model, mask) = (transmat_ * (1 - mask)).max()``
  is the largest probability the fitted model assigns to any *forbidden*
  transition. If the masked M-step (``models.py``) is doing its job this is ~0
  (float noise), and it is logged for every fit. A non-zero leak would mean the
  chains are not disjoint, the sink is not absorbing, and the decoding above is
  no longer leak-free — so it is verified, not assumed.

The free-K (unstructured) comparison model has no chains and no roles; for it the
late/palatability state is identified post hoc as the most-occupied state within
0.8-2.0 s, following Sadacca et al. 2016, and trials whose late state is already
"on" before 0.1 s are dropped (their exclusion rule).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .fitting import compute_init_rates, condition_to_tastant, fit_structured_hmm
from .structure import chain_epoch_names

log = logging.getLogger("bitter")

# Free-K mode: late/palatability window, posterior threshold for the onset, and
# the Sadacca et al. (2016) exclusion of trials whose late state starts too early.
LATE_WINDOW = (0.8, 2.0)
LATE_ONSET_THRESHOLD = 0.5
LATE_EXCLUDE_BEFORE_S = 0.1


# ---------------------------------------------------------------------------
# Structural integrity check
# ---------------------------------------------------------------------------
def transmat_leak(model, mask) -> float:
    """
    Largest probability the fitted model puts on a FORBIDDEN transition.

    ``(transmat_ * (1 - mask)).max()`` — must be ~0 for the masked M-step to have
    held. A non-zero value means probability mass escaped the architecture (e.g.
    across condition chains, or out of the absorbing late state) and that the
    leak-free decoding below is invalid. Logged for every fit.
    """
    return float((np.asarray(model.transmat_) * (1.0 - np.asarray(mask))).max())


# ---------------------------------------------------------------------------
# Restricted single-condition scoring models
# ---------------------------------------------------------------------------
def build_restricted_condition_model(full_model, base_idx, chain, n_neurons):
    """
    Carve one condition's generative model out of the FROZEN pooled parameters.

    Keeps the baseline block plus that condition's chain (early..late), slices the
    transition matrix to those states and renormalises each row over the retained
    entries, and renormalises the initial distribution the same way. Nothing is
    re-fit: the returned plain ``hmmlearn.PoissonHMM`` is used for SCORING ONLY.

    Because all cross-condition transitions are masked to zero, this sub-model is
    a complete generative model of "a trial of this condition" — which is what
    makes the argmax-likelihood assignment in ``cv_structured_session`` a fair,
    leak-free 6-way decision.
    """
    from hmmlearn import hmm

    sel = list(base_idx) + list(chain)

    startprob = np.asarray(full_model.startprob_)[sel].astype(float)
    s = startprob.sum()
    startprob = startprob / s if s > 0 else np.full(len(sel), 1.0 / len(sel))

    A = np.asarray(full_model.transmat_)[np.ix_(sel, sel)].astype(float).copy()
    rs = A.sum(axis=1, keepdims=True)
    A = np.divide(A, rs, out=np.zeros_like(A), where=rs > 0)

    lam = np.asarray(full_model.lambdas_)[sel].astype(float)

    m = hmm.PoissonHMM(n_components=len(sel))
    m.n_features = n_neurons
    m.startprob_ = startprob
    m.transmat_ = A
    m.lambdas_ = lam
    return m


# ---------------------------------------------------------------------------
# Epoch timing from state posteriors
# ---------------------------------------------------------------------------
def epoch_occupancy_row(P, state, bin_centers, bin_s, thresh):
    """
    Onset / offset / span of one epoch state in one trial.

    The state counts as occupied in the bins where its posterior exceeds
    ``thresh``; onset is the first such bin centre, offset the last, span their
    difference plus one bin. Returns NaNs and ``occupied=False`` if the state is
    never confidently entered on that trial.
    """
    occ = np.where(P[:, state] > thresh)[0]
    if occ.size:
        onset = float(bin_centers[occ[0]])
        offset = float(bin_centers[occ[-1]])
        return onset, offset, offset - onset + bin_s, True
    return np.nan, np.nan, np.nan, False


def stratified_condition_folds(trial_meta, n_folds, seed):
    """
    Condition-stratified CV folds, so every condition appears in the train AND
    test set of every fold (a fold missing a condition could not score it).
    """
    y = trial_meta["condition"].to_numpy()
    idx = np.arange(len(y))
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(skf.split(idx, y))


# ---------------------------------------------------------------------------
# The cross-validated, leak-free core
# ---------------------------------------------------------------------------
def cv_structured_session(X_list, trial_meta, info, layout, mask, conditions,
                          name, n_neurons, n_epochs=3, cv_folds=5,
                          occupancy_thresh=0.80, n_restarts=25, seed=0,
                          init_noise=0.1, em_max_iter=100):
    """
    K-fold, condition-stratified CV over one session's trials — the analysis the
    thesis result rests on.

    Per fold:
      * fit the pooled structured HMM on the TRAIN folds only (masked M-step);
      * log the leak check, so a broken mask cannot pass unnoticed;
      * build the 6 restricted single-condition scoring models from the frozen fit;
      * for each HELD-OUT trial:
          (a) TIMING — out-of-sample onset/offset/span of each epoch, read from the
              posterior of the trial's TRUE condition chain (the trial's identity is
              used only to know *which* chain to time, never to fit anything);
          (b) PREDICTION — score the trial under ALL 6 restricted models and assign
              it by argmax log-likelihood. The trial is never routed to its own
              chain; it competes across all conditions from scratch.

    Every trial is held out exactly once. Returns ``(oos_epoch_rows, pred_rows)``.
    """
    _, base_idx, chains = layout
    bc = info["bin_centers"]
    bin_s = info["bin_s"]
    cond_index = {c: i for i, c in enumerate(conditions)}
    C = len(conditions)
    epoch_names = chain_epoch_names(n_epochs)

    folds = stratified_condition_folds(trial_meta, cv_folds, seed)
    oos_epoch_rows, pred_rows = [], []

    for fi, (train_idx, test_idx) in enumerate(folds):
        tr_counts = trial_meta.iloc[train_idx]["condition"].value_counts().to_dict()
        te_counts = trial_meta.iloc[test_idx]["condition"].value_counts().to_dict()
        log.info(f"  {name}: CV fold {fi + 1}/{len(folds)} — "
                 f"train {len(train_idx)} trials, test {len(test_idx)} trials; "
                 f"test/condition={[te_counts.get(c, 0) for c in conditions]}.")
        if any(tr_counts.get(c, 0) == 0 or te_counts.get(c, 0) == 0
               for c in conditions):
            log.warning(f"  {name}: fold {fi + 1} missing a condition in "
                        f"train/test — stratification degraded.")

        # ── Fit on the TRAINING trials only ──
        train_datas = [X_list[i] for i in train_idx]
        train_meta = trial_meta.iloc[train_idx].reset_index(drop=True)
        base_rate, cond_rates = compute_init_rates(
            train_datas, train_meta, info, conditions, n_epochs)
        model_f, best_ll_f, _ = fit_structured_hmm(
            train_datas, layout, base_rate, cond_rates, mask,
            n_restarts=n_restarts, seed=seed, init_noise=init_noise,
            em_max_iter=em_max_iter)

        leak_f = transmat_leak(model_f, mask)      # must be ~0; see module docstring
        log.info(f"  {name}: fold {fi + 1} fit on {len(train_datas)} trials, "
                 f"best LL={best_ll_f:.1f}, off-structure leak={leak_f:.2e}, "
                 f"converged={model_f.monitor_.converged}.")

        # ── The 6 restricted single-condition scoring models (frozen parameters) ──
        restricted = [build_restricted_condition_model(
            model_f, base_idx, chains[c], n_neurons) for c in range(C)]

        for ti in test_idx:
            X = X_list[ti]
            true_cond = trial_meta.iloc[ti]["condition"]
            ci = cond_index[true_cond]

            # (a) out-of-sample epoch timing along the trial's TRUE chain
            P = model_f.predict_proba(X)
            for epoch, st in zip(epoch_names, chains[ci]):
                onset, offset, span, occupied = epoch_occupancy_row(
                    P, st, bc, bin_s, occupancy_thresh)
                oos_epoch_rows.append({
                    "session": name, "condition": true_cond,
                    "tastant": condition_to_tastant(true_cond), "trial": int(ti),
                    "fold": int(fi), "epoch": epoch, "state": int(st),
                    "onset_s": onset, "offset_s": offset, "span_s": span,
                    "occupied": occupied, "out_of_sample": True,
                })

            # (b) leak-free condition prediction: argmax likelihood over all 6 chains
            lls6 = [float(restricted[c].score(X)) for c in range(C)]
            pred_cond = conditions[int(np.argmax(lls6))]
            t_taste, t_conc = true_cond.rsplit("_", 1)
            p_taste, p_conc = pred_cond.rsplit("_", 1)
            row = {
                "session": name, "trial": int(ti), "fold": int(fi),
                "true_condition": true_cond, "predicted_condition": pred_cond,
                "true_taste": t_taste, "predicted_taste": p_taste,
                "true_conc": t_conc, "predicted_conc": p_conc,
                "correct_condition": bool(pred_cond == true_cond),
            }
            for c in range(C):
                row[f"ll_{conditions[c]}"] = lls6[c]
            pred_rows.append(row)

    return oos_epoch_rows, pred_rows


def confusion(df, true_col, pred_col, labels):
    """Confusion matrix as a DataFrame (rows = true, columns = predicted)."""
    M = pd.DataFrame(0, index=labels, columns=labels, dtype=int)
    for t, p in zip(df[true_col], df[pred_col]):
        if t in M.index and p in M.columns:
            M.loc[t, p] += 1
    return M


# ---------------------------------------------------------------------------
# Free-K (unstructured) state analysis
# ---------------------------------------------------------------------------
def viterbi_paths(model, datas):
    """(n_trials, n_bins) matrix of Viterbi state ids."""
    return np.vstack([model.most_likely_states(X) for X in datas])


def identify_late_state(paths, bin_centers, late_window):
    """The most-occupied state within the late window (Sadacca et al. 2016)."""
    mask = (bin_centers >= late_window[0]) & (bin_centers <= late_window[1])
    if not mask.any():
        return None
    return int(np.bincount(paths[:, mask].ravel()).argmax())


def state_onset_times(paths, bin_centers, K):
    """Per state, its first-occurrence time on each trial where it occurs at all."""
    n_trials, _ = paths.shape
    onsets = {k: [] for k in range(K)}
    for tr in range(n_trials):
        for k in range(K):
            idx = np.where(paths[tr] == k)[0]
            if idx.size:
                onsets[k].append(bin_centers[idx[0]])
    return onsets


def state_durations(paths, bin_s, K):
    """Per state: ``(mean_dwell_s, frac_occupancy, n_runs)`` over all trials."""
    n_trials, n_bins = paths.shape
    runs = {k: [] for k in range(K)}
    occ = np.zeros(K)
    for tr in range(n_trials):
        p = paths[tr]
        occ += np.bincount(p, minlength=K)
        change = np.where(np.diff(p) != 0)[0] + 1        # contiguous runs
        starts = np.concatenate([[0], change])
        ends = np.concatenate([change, [n_bins]])
        for s, e in zip(starts, ends):
            runs[p[s]].append((e - s) * bin_s)
    total_bins = n_trials * n_bins
    return {k: (float(np.mean(runs[k])) if runs[k] else 0.0,
                float(occ[k] / total_bins),
                len(runs[k])) for k in range(K)}


def analyze_states(model, datas, info, K, emission):
    """
    Late-state identification, per-state onsets and dwell statistics for a free-K fit.

    For the categorical model the late state is the most probable state (by mean
    posterior) inside ``LATE_WINDOW`` and onsets are the first bin whose posterior
    exceeds ``LATE_ONSET_THRESHOLD``; for the Poisson model the Viterbi-occupancy
    definition is used. Late-state onsets earlier than ``LATE_EXCLUDE_BEFORE_S``
    are dropped (Sadacca et al. 2016 exclusion).

    Returns dict: paths, late_state, onsets, late_onsets, durations.
    """
    bc = info["bin_centers"]
    bin_s = info["bin_s"]
    paths = viterbi_paths(model, datas)
    durations = state_durations(paths, bin_s, K)
    mask = (bc >= LATE_WINDOW[0]) & (bc <= LATE_WINDOW[1])

    if emission == "categorical" and hasattr(model, "posterior"):
        P = np.stack([model.posterior(X) for X in datas])     # (n_trials, T, K)
        mean_occ = P[:, mask, :].mean(axis=(0, 1)) if mask.any() else P.mean(axis=(0, 1))
        late_state = int(np.argmax(mean_occ))
        onsets = {k: [] for k in range(K)}
        for tr in range(P.shape[0]):
            for k in range(K):
                idx = np.where(P[tr, :, k] > LATE_ONSET_THRESHOLD)[0]
                if idx.size:
                    onsets[k].append(float(bc[idx[0]]))
    else:
        late_state = identify_late_state(paths, bc, LATE_WINDOW)
        onsets = state_onset_times(paths, bc, K)

    late_onsets = ([t for t in onsets[late_state] if t >= LATE_EXCLUDE_BEFORE_S]
                   if late_state is not None else [])

    return {"paths": paths, "late_state": late_state, "onsets": onsets,
            "late_onsets": late_onsets, "durations": durations}
