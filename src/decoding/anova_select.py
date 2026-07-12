"""
Within-fold two-way ANOVA feature (neuron) selection, plus the nested
cross-validation that uses it.

Scientific rationale
--------------------
Most recorded neurons carry no taste information. Feeding all of them to a
decoder adds noise dimensions and, with ~90 trials and hundreds of neurons,
invites overfitting. A natural fix is to keep only the neurons whose firing
depends on the stimulus — a 2-way ANOVA with factors *taste* (3 levels) and
*concentration* (2 levels), plus their interaction, run per neuron.

*** THE SELECTION MUST HAPPEN INSIDE EACH TRAINING FOLD. ***

If neurons were selected by running the ANOVA on the FULL dataset and the
decoder were then cross-validated on those neurons, the test trials would have
already been used — to decide which neurons the decoder is allowed to see. That
is the circular-analysis / "double-dipping" error of Kriegeskorte, Simmons,
Bellgowan & Baker (2009, *Nature Neuroscience* 12:535-540): a selection step that
peeks at the test data biases the subsequent test, and can produce large,
convincing, entirely spurious accuracies — even on pure noise.

Therefore, in ``cv_anova_lr`` below:

* the ANOVA is computed on the TRAIN trials of the fold only;
* the surviving neuron indices are applied to both train and test;
* ``StandardScaler`` is likewise fit on TRAIN only;
* and the permutation null in ``permutation_null_anova`` reruns the ANOVA inside
  every permutation, so the null distribution accounts for the selection step.
  A null that skipped selection would be anti-conservative — selection alone can
  lift accuracy above 1/n_classes.

The number of neurons that survive therefore varies from fold to fold; that
variability is reported, and is itself informative about how many cells are
reliably taste-modulated.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.stats import f as f_dist
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

log = logging.getLogger("bitter")

ANOVA_TERMS = ("taste", "interaction", "taste_or_interaction", "any")


# ---------------------------------------------------------------------------
# Vectorised 2-way ANOVA
# ---------------------------------------------------------------------------
def _anova_2way_vectorized(X_train: np.ndarray, y_taste: np.ndarray,
                           y_conc: np.ndarray
                           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Type II two-way ANOVA (taste x concentration) for every neuron at once.

    Neurons are the columns of ``X_train``; all of them are fit simultaneously by
    least squares against the same design matrices, which is what makes running
    the ANOVA inside all 100 folds (and inside every permutation) affordable.

    Sums of squares are obtained by model comparison on residual SS, which is
    correct for unbalanced designs as well as balanced ones::

        SS_taste = RSS(conc only)     - RSS(taste + conc)
        SS_conc  = RSS(taste only)    - RSS(taste + conc)
        SS_int   = RSS(taste + conc)  - RSS(full model with interaction)
        MS_err   = RSS(full) / df_err

    Returns ``(p_taste, p_conc, p_interaction)``, each of shape ``(n_neurons,)``.
    """
    n_obs = X_train.shape[0]
    taste_levels = np.unique(y_taste)
    conc_levels = np.unique(y_conc)
    a, b = len(taste_levels), len(conc_levels)

    # Dummy coding, first level dropped as reference.
    taste_dum = np.stack(
        [(y_taste == t).astype(np.float64) for t in taste_levels[1:]], axis=1)
    conc_dum = np.stack(
        [(y_conc == c).astype(np.float64) for c in conc_levels[1:]], axis=1)
    int_dum = np.hstack([
        taste_dum[:, ti:ti + 1] * conc_dum[:, ci:ci + 1]
        for ti in range(a - 1) for ci in range(b - 1)
    ])

    one = np.ones((n_obs, 1))
    X_full = np.hstack([one, taste_dum, conc_dum, int_dum])
    X_main = np.hstack([one, taste_dum, conc_dum])
    X_taste = np.hstack([one, taste_dum])
    X_conc = np.hstack([one, conc_dum])

    def _rss(design: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Residual sum-of-squares of every column of Y under ``design``."""
        beta = np.linalg.lstsq(design, Y, rcond=None)[0]
        residual = Y - design @ beta
        return (residual ** 2).sum(axis=0)

    rss_full = _rss(X_full, X_train)
    rss_main = _rss(X_main, X_train)
    rss_taste = _rss(X_taste, X_train)
    rss_conc = _rss(X_conc, X_train)

    df_taste = a - 1
    df_conc = b - 1
    df_int = (a - 1) * (b - 1)
    df_err = n_obs - X_full.shape[1]

    SS_taste = np.maximum(rss_conc - rss_main, 0.0)
    SS_conc = np.maximum(rss_taste - rss_main, 0.0)
    SS_int = np.maximum(rss_main - rss_full, 0.0)
    MS_err = rss_full / df_err

    eps = np.finfo(np.float64).tiny
    denom = np.where(MS_err > eps, MS_err, eps)

    F_taste = (SS_taste / df_taste) / denom
    F_conc = (SS_conc / df_conc) / denom
    F_int = (SS_int / df_int) / denom

    return (f_dist.sf(F_taste, df_taste, df_err),
            f_dist.sf(F_conc, df_conc, df_err),
            f_dist.sf(F_int, df_int, df_err))


def anova_select_neurons(X_train: np.ndarray, y_taste_train: np.ndarray,
                         y_conc_train: np.ndarray, alpha: float = 0.05,
                         term: str = "taste_or_interaction") -> np.ndarray:
    """
    Select taste-modulated neurons from the TRAIN trials of one fold.

    ``X_train`` must contain training trials ONLY — passing the full matrix here
    reintroduces the double-dipping bias this module exists to avoid.

    ``term`` chooses which ANOVA effect qualifies a neuron:
    ``taste`` (main effect only), ``interaction``, ``taste_or_interaction``
    (default — a neuron counts if its firing depends on taste identity either on
    its own or in a concentration-dependent way), or ``any``.

    If no neuron passes, all neurons are kept for that fold (with a warning)
    rather than leaving the decoder with an empty design matrix.
    """
    p_taste, p_conc, p_int = _anova_2way_vectorized(X_train, y_taste_train, y_conc_train)

    if term == "taste":
        passed = p_taste < alpha
    elif term == "interaction":
        passed = p_int < alpha
    elif term == "taste_or_interaction":
        passed = (p_taste < alpha) | (p_int < alpha)
    elif term == "any":
        passed = (p_taste < alpha) | (p_conc < alpha) | (p_int < alpha)
    else:
        raise ValueError(f"Unknown anova term: {term!r} (expected one of {ANOVA_TERMS})")

    sel = np.where(passed)[0]
    if len(sel) == 0:
        log.warning("  ANOVA: 0 neurons passed — using all (no filtering this fold).")
        sel = np.arange(X_train.shape[1])
    return sel


# ---------------------------------------------------------------------------
# Nested CV: selection inside the fold
# ---------------------------------------------------------------------------
def cv_anova_lr(X: np.ndarray, y_taste: np.ndarray, y_conc: np.ndarray,
                y_both: np.ndarray, alpha: float = 0.05,
                term: str = "taste_or_interaction", lr_C: float = 1.0,
                n_splits: int = 5, n_repeats: int = 20, seed: int = 0) -> dict:
    """
    Nested CV: ANOVA neuron selection + logistic regression, both fit inside the
    fold on train trials only.

    Per fold, in this order:

    1. ANOVA selection on TRAIN trials -> neuron subset (never sees test).
    2. ``StandardScaler`` fit on TRAIN subset, applied to test.
    3. Two independent logistic regressions — taste (3-class) and concentration
       (2-class) — trained on the same selected neurons. Fitting them separately
       (rather than one 6-way softmax) lets each task use the full trial count
       per class.
    4. Joint accuracy = taste AND concentration both correct.

    Returns accuracies, pooled true/predicted labels, and the number of neurons
    selected in each fold.
    """
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                   random_state=seed)
    total_folds = n_splits * n_repeats

    taste_accs, conc_accs, joint_accs = [], [], []
    y_taste_true_all, y_taste_pred_all = [], []
    y_conc_true_all, y_conc_pred_all = [], []
    n_selected_list: list[int] = []

    for fold_i, (train_idx, test_idx) in enumerate(rskf.split(X, y_both)):
        X_tr, X_te = X[train_idx], X[test_idx]
        yt_tr, yt_te = y_taste[train_idx], y_taste[test_idx]
        yc_tr, yc_te = y_conc[train_idx], y_conc[test_idx]

        # ── Feature selection: TRAIN TRIALS ONLY (no double-dipping) ──────────
        sel = anova_select_neurons(X_tr, yt_tr, yc_tr, alpha, term)
        n_selected_list.append(len(sel))
        log.debug(f"    fold {fold_i + 1}/{total_folds}: "
                  f"{len(sel)}/{X.shape[1]} neurons selected")

        X_tr_sel, X_te_sel = X_tr[:, sel], X_te[:, sel]

        # ── LEAK BARRIER: scaler fit on TRAIN only, applied to test ───────────
        scaler = StandardScaler()
        X_tr_sel = scaler.fit_transform(X_tr_sel)
        X_te_sel = scaler.transform(X_te_sel)

        lr_taste = LogisticRegression(C=lr_C, solver="lbfgs", max_iter=1000,
                                      random_state=seed)
        lr_taste.fit(X_tr_sel, yt_tr)
        pred_taste = lr_taste.predict(X_te_sel)

        lr_conc = LogisticRegression(C=lr_C, solver="lbfgs", max_iter=1000,
                                     random_state=seed)
        lr_conc.fit(X_tr_sel, yc_tr)
        pred_conc = lr_conc.predict(X_te_sel)

        taste_accs.append(float(np.mean(pred_taste == yt_te)))
        conc_accs.append(float(np.mean(pred_conc == yc_te)))
        joint_accs.append(float(np.mean((pred_taste == yt_te) & (pred_conc == yc_te))))

        y_taste_true_all.extend(yt_te.tolist())
        y_taste_pred_all.extend(pred_taste.tolist())
        y_conc_true_all.extend(yc_te.tolist())
        y_conc_pred_all.extend(pred_conc.tolist())

    return {
        "taste_acc_mean": float(np.mean(taste_accs)),
        "taste_acc_std": float(np.std(taste_accs, ddof=1)),
        "conc_acc_mean": float(np.mean(conc_accs)),
        "conc_acc_std": float(np.std(conc_accs, ddof=1)),
        "joint_acc_mean": float(np.mean(joint_accs)),
        "joint_acc_std": float(np.std(joint_accs, ddof=1)),
        "y_taste_true": np.array(y_taste_true_all),
        "y_taste_pred": np.array(y_taste_pred_all),
        "y_conc_true": np.array(y_conc_true_all),
        "y_conc_pred": np.array(y_conc_pred_all),
        "taste_classes": np.unique(y_taste),
        "conc_classes": np.unique(y_conc),
        "n_selected": np.array(n_selected_list, dtype=int),
    }


def permutation_null_anova(X: np.ndarray, y_taste: np.ndarray, y_conc: np.ndarray,
                           y_both: np.ndarray, alpha: float = 0.05,
                           term: str = "taste_or_interaction", lr_C: float = 1.0,
                           n_splits: int = 5, n_repeats: int = 20, seed: int = 0,
                           n_perm: int = 100
                           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Permutation null for the ANOVA + LR pipeline.

    The label permutation wraps the WHOLE nested CV, so the ANOVA is re-run on
    shuffled labels inside every permutation. This is essential: selecting
    neurons on real labels and only permuting afterwards would compare a
    selected decoder against an unselected null, inflating significance.

    Returns ``(null_taste, null_conc, null_joint)``, each of length ``n_perm``.
    """
    rng = np.random.default_rng(seed + 999_999)
    taste_nulls, conc_nulls, joint_nulls = [], [], []

    for perm_i in range(n_perm):
        idx = rng.permutation(len(y_both))
        res = cv_anova_lr(
            X, y_taste[idx], y_conc[idx], y_both[idx],
            alpha=alpha, term=term, lr_C=lr_C,
            n_splits=n_splits, n_repeats=n_repeats,
            seed=seed + perm_i + 1,
        )
        taste_nulls.append(res["taste_acc_mean"])
        conc_nulls.append(res["conc_acc_mean"])
        joint_nulls.append(res["joint_acc_mean"])
        if (perm_i + 1) % 10 == 0:
            log.info(f"  [perm] {perm_i + 1}/{n_perm} done")

    return (np.array(taste_nulls, dtype=float),
            np.array(conc_nulls, dtype=float),
            np.array(joint_nulls, dtype=float))
