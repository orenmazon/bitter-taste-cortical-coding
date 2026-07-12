"""
Fitting the taste-state HMMs: input representation, initialisation, multi-restart
Baum-Welch, and free-K model selection.

Scientific rationale
--------------------
**Input representation.** Spikes are binned at 10 ms (``common.trials.build_trial_counts``)
in a window around stimulus onset. Nothing is smoothed, z-scored or averaged: the
HMM's whole point is to model the *sequence* of quasi-stable population firing
patterns within single trials (Jones et al. 2007, PNAS 104:18772), which trial
averaging destroys.

**Initialisation matters, and is data-driven.** EM on a 20+ state model is
riddled with local optima. Following Moran & Katz (2014, J Neurosci 34:1248) each
structured state is *seeded from the data*: baseline states from the pre-stimulus
mean firing rate, and each driven state from the mean rate inside its canonical
epoch window (``structure.chain_init_windows``). Per restart the seed rates are
jittered by +/-``init_noise`` — this both breaks the symmetry between the
otherwise identical baseline states (without it they would never differentiate)
and diversifies restarts. Self-transition probabilities are seeded high
(0.94-0.999) because the states are meant to be quasi-stable, i.e. to dwell for
tens to hundreds of milliseconds.

The initialisation windows are only a *starting point*: EM is free to move the
transitions anywhere in the window. Where a state actually lands in time is the
measurement (see ``decoding.py``), not an assumption.

**Multi-restart Baum-Welch.** Every fit runs ``n_restarts`` (default 25, per
Sadacca et al. 2016, J Neurosci 36:655) independent EM runs and keeps the one
with the highest training log-likelihood. The spread of restart LLs is logged so
that a fit sitting in a poor local optimum is visible rather than silent.
Structured fits use the masked M-step (``models.masked_poisson_hmm_cls``) and fit
only the transition matrix and the emission rates (``params="tl"``), holding the
baseline-only initial-state distribution fixed.

**Free-K mode.** For the unstructured comparison model the number of states is
not fixed by architecture but selected per session/tastant by AIC (default; BIC
reported alongside), computed from the all-trials maximum-likelihood fit exactly
as in Sadacca et al. 2016. A 5-fold cross-validated held-out log-likelihood is
available as an alternative criterion.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from ..common.trials import build_trial_counts
from .models import masked_poisson_hmm_cls
from .structure import INIT_EARLY_WIN, chain_init_windows

log = logging.getLogger("bitter")


# ---------------------------------------------------------------------------
# Per-trial input representation
# ---------------------------------------------------------------------------
def build_trial_arrays(sd, unit_ids, win_start, win_end, bin_ms):
    """
    Binned spike counts + trial metadata + binning info for one session.

    Thin adapter over ``common.trials.build_trial_counts`` (the shared input
    representation) that also returns the per-trial table and the bin geometry
    the HMM code needs.

    Returns
    -------
    datas      : list of (n_bins, n_units) int count arrays, one per trial
    trial_meta : DataFrame [trial, condition, tastant, trial_in_cond]
    info       : dict with n_bins, bin_s, bin_centers, unit_ids
    """
    datas, labels = build_trial_counts(sd, unit_ids, win_start, win_end, bin_ms)

    bin_s = bin_ms / 1000.0
    n_bins = int(datas[0].shape[0]) if datas else 0
    bin_centers = win_start + (np.arange(n_bins) + 0.5) * bin_s

    rows, seen = [], {}
    for ti, cond in enumerate(labels):
        seen[cond] = seen.get(cond, 0)
        rows.append({"trial": ti, "condition": cond,
                     "tastant": condition_to_tastant(cond),
                     "trial_in_cond": seen[cond]})
        seen[cond] += 1

    info = {"n_bins": n_bins, "bin_s": bin_s, "bin_centers": bin_centers,
            "unit_ids": list(unit_ids)}
    return datas, pd.DataFrame(rows), info


def condition_to_tastant(cond: str) -> str:
    """``"quinine_high"`` -> ``"quinine"`` (drop the concentration suffix)."""
    return cond.rsplit("_", 1)[0]


def counts_to_symbols(counts, rng):
    """
    Collapse a (T, M) count matrix to a length-T categorical symbol sequence.

    Sadacca et al. (2016): 0 = no neuron spiked, i = neuron i (1-based) spiked;
    if several neurons spike in the same 10 ms bin one is drawn uniformly at
    random. Valid because at 10 ms coincident spikes are rare.
    """
    T, M = counts.shape
    symbols = np.zeros(T, dtype=np.int64)
    for t in range(T):
        spiking = np.nonzero(counts[t] > 0)[0]
        if spiking.size == 1:
            symbols[t] = spiking[0] + 1
        elif spiking.size > 1:
            symbols[t] = int(rng.choice(spiking)) + 1
        # else: leave as 0 (the no-spike symbol)
    return symbols


def build_trial_symbols(sd, unit_ids, win_start, win_end, bin_ms, seed):
    """Categorical single-spike representation; ``info`` gains ``alphabet_size`` = M + 1."""
    counts, trial_meta, info = build_trial_arrays(
        sd, unit_ids, win_start, win_end, bin_ms)
    rng = np.random.default_rng(seed)
    datas = [counts_to_symbols(c, rng) for c in counts]
    info = dict(info)
    info["alphabet_size"] = len(unit_ids) + 1
    return datas, trial_meta, info


# ---------------------------------------------------------------------------
# Data-driven initial rates
# ---------------------------------------------------------------------------
def compute_init_rates(datas, trial_meta, info, conditions, n_epochs):
    """
    Seed rates for the POOLED structured model, from the training trials only.

    Baseline states are seeded from the pre-stimulus bins (or, if the fitting
    window contains none, from the first epoch window). Each condition's chain
    states are seeded from that condition's trials inside the corresponding
    initialisation window.

    Returns ``(base_rate (N,), cond_rates)`` with ``cond_rates[c]`` a list of
    per-epoch rate vectors in order early..late.
    """
    bc = info["bin_centers"]
    windows = chain_init_windows(n_epochs)
    base_mask = bc < 0.0
    if not base_mask.any():            # fitting window has no pre-stimulus bins
        base_mask = (bc >= 0.0) & (bc < windows[0][1])

    arr = np.stack([np.asarray(d) for d in datas])    # (n_trials, n_bins, N)

    def win_rate(sub, mask):
        return sub[:, mask, :].mean(axis=(0, 1)) if mask.any() else sub.mean(axis=(0, 1))

    base_rate = win_rate(arr, base_mask)
    cond_rates = []
    for c in conditions:
        idx = trial_meta.index[trial_meta["condition"] == c].to_numpy()
        sub = arr[idx]
        cond_rates.append([win_rate(sub, (bc >= w0) & (bc < w1))
                           for (w0, w1) in windows])
    return base_rate, cond_rates


def compute_chain_init_rates(datas_cond, info, n_epochs):
    """Seed rates for ONE condition's chain model, from that condition's trials only."""
    bc = info["bin_centers"]
    arr = np.stack([np.asarray(d) for d in datas_cond])   # (n_trials, n_bins, N)

    def win_rate(mask):
        return arr[:, mask, :].mean(axis=(0, 1)) if mask.any() else arr.mean(axis=(0, 1))

    base_mask = bc < 0.0
    if not base_mask.any():
        base_mask = (bc >= 0.0) & (bc < INIT_EARLY_WIN[1])
    base_rate = win_rate(base_mask)

    chain_rates = [win_rate((bc >= w0) & (bc < w1))
                   for (w0, w1) in chain_init_windows(n_epochs)]
    return base_rate, chain_rates


# ---------------------------------------------------------------------------
# Per-restart initial parameters
# ---------------------------------------------------------------------------
def _noisy(v, rng, init_noise):
    """Multiplicative +/- ``init_noise`` jitter, clipped away from zero."""
    return np.clip(v * (1.0 + rng.uniform(-init_noise, init_noise, size=v.shape)),
                   1e-6, None)


def build_structured_init(layout, base_rate, cond_rates, rng, init_noise):
    """
    Initial ``(lambdas, startprob, transmat)`` for one restart of the pooled model.

    ``startprob`` puts all mass on the baseline block (every trial starts
    undriven); ``transmat`` is non-zero only on allowed transitions, with high
    self-loop probabilities and the late state as an absorbing sink.
    """
    n_states, base, chains = layout
    N = base_rate.shape[0]
    B = len(base)

    lambdas = np.zeros((n_states, N))
    for i in base:
        lambdas[i] = _noisy(base_rate, rng, init_noise)   # jitter breaks baseline symmetry
    for chain, rates in zip(chains, cond_rates):
        for s, cr in zip(chain, rates):
            lambdas[s] = _noisy(cr, rng, init_noise)

    startprob = np.zeros(n_states)
    for i in base:
        startprob[i] = 1.0 / B                            # trials start in baseline

    A = np.zeros((n_states, n_states))
    targets = list(base) + [chain[0] for chain in chains]  # baseline -> baseline + earlies
    for i in base:
        for j in targets:
            A[i, j] = 1.0 / len(targets)
    for chain in chains:
        for k, s in enumerate(chain):
            if k < len(chain) - 1:
                u = rng.uniform(0.94, 0.999)              # quasi-stable dwell
                A[s, s] = u
                A[s, chain[k + 1]] = 1.0 - u
            else:
                A[s, s] = 1.0                             # absorbing sink
    return lambdas, startprob, A


def build_chain_init(layout, base_rate, chain_rates, rng, init_noise):
    """Initial ``(lambdas, startprob, transmat)`` for one restart of a single-condition model."""
    n_states, base, chain = layout
    N = base_rate.shape[0]
    B = len(base)

    lambdas = np.zeros((n_states, N))
    for i in base:
        lambdas[i] = _noisy(base_rate, rng, init_noise)   # jitter breaks baseline symmetry
    for s, cr in zip(chain, chain_rates):
        lambdas[s] = _noisy(cr, rng, init_noise)

    startprob = np.zeros(n_states)
    for i in base:
        startprob[i] = 1.0 / B                            # trials start in baseline

    A = np.zeros((n_states, n_states))
    targets = list(base) + [chain[0]]                     # baseline -> baseline + early
    for i in base:
        for j in targets:
            A[i, j] = 1.0 / len(targets)
    for k, s in enumerate(chain):
        if k < len(chain) - 1:
            u = rng.uniform(0.94, 0.999)                  # quasi-stable dwell
            A[s, s] = u
            A[s, chain[k + 1]] = 1.0 - u
        else:
            A[s, s] = 1.0                                 # absorbing sink
    return lambdas, startprob, A


# ---------------------------------------------------------------------------
# Multi-restart Baum-Welch (structured models)
# ---------------------------------------------------------------------------
def _fit_masked(datas, layout, mask, init_fn, init_args, label,
                n_restarts, seed, init_noise, em_max_iter):
    """
    Shared multi-restart driver for the masked models.

    Each restart initialises from data-derived rates (jittered), fits with
    ``params="tl"`` — transitions and emission rates only, so the baseline-only
    ``startprob`` stays fixed — and the highest-LL fit is returned.

    Returns ``(best_model, best_ll, all_lls)``.
    """
    cls = masked_poisson_hmm_cls()
    n_states = layout[0]
    X = np.vstack([np.asarray(d) for d in datas]).astype(np.int64)
    lengths = [int(np.asarray(d).shape[0]) for d in datas]

    best, best_ll, lls = None, -np.inf, []
    for r in range(n_restarts):
        rng = np.random.default_rng(seed + r)
        lambdas, startprob, A = init_fn(layout, *init_args, rng, init_noise)
        m = cls(n_components=n_states, n_iter=em_max_iter, tol=1e-2,
                params="tl", init_params="", random_state=seed + r,
                verbose=False)
        m._transmask = mask          # consumed by the re-masking M-step
        m.startprob_ = startprob
        m.transmat_ = A
        m.lambdas_ = lambdas
        try:
            m.fit(X, lengths)
            ll = m.score(X, lengths)
        except Exception as exc:
            log.debug(f"      {label} restart {r}: fit failed ({exc})")
            continue
        lls.append(ll)
        log.debug(f"      {label} restart {r}: LL={ll:.1f} "
                  f"(converged={m.monitor_.converged})")
        if np.isfinite(ll) and ll > best_ll:
            best_ll, best = ll, m
    if best is None:
        raise RuntimeError(f"All {label} restarts failed.")
    return best, best_ll, lls


def fit_structured_hmm(datas, layout, base_rate, cond_rates, mask,
                       n_restarts=25, seed=0, init_noise=0.1, em_max_iter=100):
    """Fit the POOLED structured HMM (all conditions, shared baseline). -> (model, ll, lls)."""
    return _fit_masked(datas, layout, mask, build_structured_init,
                       (base_rate, cond_rates), "structured",
                       n_restarts, seed, init_noise, em_max_iter)


def fit_chain_hmm(datas, layout, base_rate, chain_rates, mask,
                  n_restarts=25, seed=0, init_noise=0.1, em_max_iter=100):
    """Fit ONE condition's chain HMM on that condition's trials only. -> (model, ll, lls)."""
    return _fit_masked(datas, layout, mask, build_chain_init,
                       (base_rate, chain_rates), "chain",
                       n_restarts, seed, init_noise, em_max_iter)


# ---------------------------------------------------------------------------
# Free-K model selection (AIC / BIC / cross-validated held-out LL)
# ---------------------------------------------------------------------------
def poisson_n_params(K, N):
    """Free parameters of a Poisson HMM: emissions K*N + transitions K*(K-1) + initial (K-1)."""
    return K * (K - 1) + (K - 1) + K * N


def categorical_n_params(K, S):
    """
    Free parameters of a categorical HMM, exactly as Sadacca et al. (2016):
    K*(S-1) emissions + K*(K-1) transitions + (K-1) initial.
    """
    return K * (S - 1) + K * (K - 1) + (K - 1)


def cv_select_k(datas, k_values, n_folds, seed, make_model):
    """
    Trial-wise K-fold CV over K. ``make_model(K, seed)`` returns a fresh HMM.

    Returns ``(best_K, rows)``; ``best_K`` maximises the mean held-out LL.
    """
    n_trials = len(datas)
    n_folds_eff = min(n_folds, n_trials)
    kf = KFold(n_splits=n_folds_eff, shuffle=True, random_state=seed)
    splits = list(kf.split(np.arange(n_trials)))

    rows = []
    for K in k_values:
        fold_total_ll, fold_per_trial_ll = [], []
        for fi, (tr_idx, te_idx) in enumerate(splits):
            train = [datas[i] for i in tr_idx]
            test = [datas[i] for i in te_idx]
            model = make_model(K, seed + fi)
            model.fit(train)
            ll = model.log_likelihood(test)
            fold_total_ll.append(ll)
            fold_per_trial_ll.append(ll / max(len(test), 1))
            log.debug(f"    K={K} fold {fi + 1}/{n_folds_eff}: heldout LL={ll:.1f} "
                      f"({len(test)} trials)")
        mean_ll = float(np.mean(fold_total_ll))
        rows.append({
            "K": K,
            "mean_heldout_LL": mean_ll,
            "mean_heldout_LL_per_trial": float(np.mean(fold_per_trial_ll)),
            "std_heldout_LL": (float(np.std(fold_total_ll, ddof=1))
                               if len(fold_total_ll) > 1 else 0.0),
        })
        log.info(f"    K={K}: mean held-out LL = {mean_ll:.1f} "
                 f"(per-trial {np.mean(fold_per_trial_ll):.2f})")

    best_K = int(max(rows, key=lambda r: r["mean_heldout_LL"])["K"])
    return best_K, rows


def select_k(datas, k_values, make_model, param_count, selection="aic",
             compute_cv_ll=False, n_cv_folds=5, seed=0):
    """
    Choose the number of states K by AIC (default), BIC, or held-out LL.

    For every K the model is fit on ALL trials with multi-restart Baum-Welch
    (best training-LL restart kept) and AIC/BIC are computed from that maximum-
    likelihood fit (Sadacca et al. 2016). The cross-validated held-out LL is only
    computed when it is the criterion or when explicitly requested, since it costs
    another ``n_cv_folds`` fits per K.

    Returns ``(best_K, rows, models)`` — ``models[K]`` is the all-trials fit, so
    the chosen K need not be refit.
    """
    n_obs = int(sum(np.asarray(d).shape[0] for d in datas))   # total time bins

    do_cv = (selection == "cv_ll") or compute_cv_ll
    cv_by_K = {}
    if do_cv:
        _, cv_rows = cv_select_k(datas, k_values, n_cv_folds, seed, make_model)
        cv_by_K = {r["K"]: r["mean_heldout_LL"] for r in cv_rows}
    else:
        log.info(f"    CV-LL skipped (selection={selection}; pass --compute_cv_ll "
                 f"to compute it). n_obs={n_obs} bins.")

    rows, models = [], {}
    for K in k_values:
        model = make_model(K, seed)
        model.fit(datas)
        ll = model.log_likelihood(datas)
        p = param_count(K)
        aic = 2 * p - 2 * ll
        bic = p * np.log(n_obs) - 2 * ll
        models[K] = model
        cv_ll = float(cv_by_K.get(K, np.nan))
        rows.append({"K": K, "total_LL": ll, "n_params": p,
                     "AIC": aic, "BIC": bic, "cv_heldout_LL": cv_ll})
        msg = f"    K={K}: LL={ll:.1f}  params={p}  AIC={aic:.1f}  BIC={bic:.1f}"
        if do_cv:
            msg += f"  CV-LL={cv_ll:.1f}"
        log.info(msg)

    if selection == "aic":
        best_K = int(min(rows, key=lambda r: r["AIC"])["K"])
    elif selection == "bic":
        best_K = int(min(rows, key=lambda r: r["BIC"])["K"])
    else:  # cv_ll
        best_K = int(max(rows, key=lambda r: r["cv_heldout_LL"])["K"])

    log.info(f"  chosen K = {best_K} (by {selection})")
    return best_K, rows, models
