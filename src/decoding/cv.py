"""
Cross-validation, fold training, and permutation testing for the population
decoders.

Scientific rationale
--------------------
**Why 5 x 20 repeated stratified K-fold.** With ~90 pseudo-trials, a single
5-fold split gives 5 accuracy estimates whose variance is dominated by *which*
trials happened to land in the test set. Repeating the whole 5-fold procedure 20
times with different shuffles (100 folds total) averages that partition noise
away, so the reported mean is a stable estimate of decoding accuracy rather than
an artefact of one lucky split. Stratification is on the 6 joint conditions, so
every fold sees every taste x concentration combination.

**LEAK PREVENTION — read this before changing anything here.**
``StandardScaler`` is fit on the TRAINING trials of each fold ONLY, and the
fitted transform is then *applied* to the held-out test trials
(``fit_transform`` on train, ``transform`` on test). It is never fit on the full
dataset. Fitting the scaler on all trials would let the mean and SD of the test
trials influence the features the model is trained on — a subtle form of
train/test leakage that inflates accuracy and is not caught by cross-validation
itself. The same rule governs every other data-dependent step: anything
estimated from the data (scaling here, ANOVA feature selection in
``anova_select.py``) is estimated INSIDE the fold, on train trials only.

For the MLP and transformer, early stopping needs a validation set. It is carved
out of the *training* portion of the fold (20%), never from the test portion, so
the stopping epoch is likewise chosen without seeing test data.

**Permutation null.** Chance level is not simply 1/n_classes: with few trials and
many neurons, a decoder can score above 1/n_classes by exploiting noise. The
empirical null is obtained by shuffling the condition labels and rerunning the
*entire* CV pipeline (scaling, training, evaluation) 100 times. The reported
p-value is ``(#null >= observed + 1) / (n_perm + 1)``.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.ndimage import gaussian_filter1d
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, TensorDataset

from .models import (DEVICE, TasteNet, TasteNetTwoHeads, TasteTransformer,
                     hidden_sizes, make_logistic_regression)

log = logging.getLogger("bitter")


# Firing-rate representation fed to the transformer (per trial, per neuron).
TFM_WIN_START = -2.0     # s relative to stimulus onset
TFM_WIN_END = 2.0        # s
TFM_FINE_BIN_MS = 10     # fine grid the spike train is histogrammed on
TFM_COARSE_MS = 50       # output bin size after downsampling
TFM_SIGMA_MS = 50        # Gaussian smoothing sigma
TFM_N_BINS = int((TFM_WIN_END - TFM_WIN_START) * 1000 / TFM_COARSE_MS)   # 80


# ---------------------------------------------------------------------------
# Cross-validation splitter
# ---------------------------------------------------------------------------
def get_cv(y_strat: np.ndarray, n_splits: int = 5, n_repeats: int = 20,
           seed: int = 0) -> RepeatedStratifiedKFold | None:
    """
    Repeated stratified K-fold: 5 splits x 20 repeats = 100 folds by default.

    ``n_splits`` is clipped to the size of the rarest class (a class cannot be
    stratified across more folds than it has trials). Returns ``None`` if fewer
    than 2 folds are possible, so callers can bail out rather than crash.
    """
    min_count = int(pd.Series(y_strat).value_counts().min())
    n_splits = min(n_splits, min_count)
    if n_splits < 2:
        return None
    return RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                   random_state=seed)


def _empty_result(taste_classes: np.ndarray, conc_classes: np.ndarray,
                  decoder: str, lr_C: float, two_heads: bool,
                  taste_weight: float) -> dict:
    """Result dict with NaN accuracies, for when CV is not possible."""
    empty = np.array([])
    return {
        "taste_acc_mean": np.nan, "taste_acc_std": np.nan,
        "conc_acc_mean": np.nan, "conc_acc_std": np.nan,
        "joint_acc_mean": np.nan, "joint_acc_std": np.nan,
        "y_taste_true": empty, "y_taste_pred": empty,
        "y_conc_true": empty, "y_conc_pred": empty,
        "taste_classes": taste_classes, "conc_classes": conc_classes,
        "epoch_histories": [],
        "train_loss_mean": np.nan, "val_loss_mean": np.nan, "gap_mean": np.nan,
        "decoder": decoder,
        "lr_C": lr_C if decoder == "lr" else np.nan,
        "two_heads": two_heads,
        "taste_weight": taste_weight if two_heads else np.nan,
    }


def _summarise(taste_accs: list[float], conc_accs: list[float],
               joint_accs: list[float]) -> dict:
    """Mean/SD of per-fold accuracies (SD with ddof=1: folds are the samples)."""
    def _std(a: list[float]) -> float:
        return float(np.std(a, ddof=1)) if len(a) > 1 else 0.0

    return {
        "taste_acc_mean": float(np.mean(taste_accs)), "taste_acc_std": _std(taste_accs),
        "conc_acc_mean": float(np.mean(conc_accs)), "conc_acc_std": _std(conc_accs),
        "joint_acc_mean": float(np.mean(joint_accs)), "joint_acc_std": _std(joint_accs),
    }


def _split_labels(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split ``"quinine_high"`` style condition labels into (taste, concentration)."""
    taste = np.array([lab.rsplit("_", 1)[0] for lab in labels])
    conc = np.array([lab.rsplit("_", 1)[1] for lab in labels])
    return taste, conc


# ---------------------------------------------------------------------------
# MLP: single fold
# ---------------------------------------------------------------------------
def train_fold(X_tr: np.ndarray, y_tr: np.ndarray,
               X_val: np.ndarray, y_val: np.ndarray,
               n_features: int, n_classes: int, h1: int, h2: int,
               dropout: float = 0.5, lr: float = 1e-3, max_epochs: int = 200,
               patience: int = 10, batch_size: int = 32, seed: int = 0,
               two_heads: bool = False, n_taste_classes: int = 3,
               n_conc_classes: int = 2, taste_weight: float = 0.5,
               weight_decay: float = 0.0):
    """
    Train one TasteNet on a fold's training trials, early-stopping on a
    validation split *carved out of the training trials*.

    The best (lowest validation loss) weights are restored before returning, so
    the model evaluated on the test set is the one that generalised best on data
    it was not fit on — and still never saw the test trials.

    Returns ``(model, epoch_stopped, n_params, train_loss, val_loss, history)``
    where ``history`` is ``[(epoch, train_loss, val_loss), ...]``.
    """
    torch.manual_seed(seed)
    if two_heads:
        model = TasteNetTwoHeads(n_features, n_taste_classes, n_conc_classes,
                                 h1, h2, dropout).to(DEVICE)
    else:
        model = TasteNet(n_features, n_classes, h1, h2, dropout).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters())
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    Xtr_t = torch.FloatTensor(X_tr).to(DEVICE)
    ytr_t = torch.LongTensor(y_tr).to(DEVICE)      # (n,) or (n, 2) when two_heads
    Xval_t = torch.FloatTensor(X_val).to(DEVICE)
    yval_t = torch.LongTensor(y_val).to(DEVICE)

    loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=batch_size, shuffle=True)

    best_val_loss = float("inf")
    best_state = None
    no_improve = 0
    epoch_stopped = max_epochs
    history: list[tuple[int, float, float]] = []

    for epoch in range(max_epochs):
        model.train()
        batch_losses = []
        for xb, yb in loader:
            optimizer.zero_grad()
            if two_heads:
                t_logits, c_logits = model(xb)
                loss = (taste_weight * criterion(t_logits, yb[:, 0])
                        + (1.0 - taste_weight) * criterion(c_logits, yb[:, 1]))
            else:
                loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())
        train_loss = float(np.mean(batch_losses))

        model.eval()
        with torch.no_grad():
            if two_heads:
                t_logits, c_logits = model(Xval_t)
                val_loss = (taste_weight * criterion(t_logits, yval_t[:, 0])
                            + (1.0 - taste_weight) * criterion(c_logits, yval_t[:, 1])).item()
            else:
                val_loss = criterion(model(Xval_t), yval_t).item()

        history.append((epoch + 1, train_loss, val_loss))

        if val_loss < best_val_loss - 1e-3:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                epoch_stopped = epoch + 1
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    final = history[-1]
    return model, epoch_stopped, n_params, final[1], final[2], history


# ---------------------------------------------------------------------------
# Main CV loop: LR and MLP on the pooled pseudo-population matrix
# ---------------------------------------------------------------------------
def run_cv_decode(X: np.ndarray, y_taste: np.ndarray, y_conc: np.ndarray,
                  y_both: np.ndarray, seed: int = 0, n_splits: int = 5,
                  n_repeats: int = 20, decoder: str = "mlp",
                  h1: int | None = None, h2: int | None = None,
                  dropout: float = 0.6, lr: float = 1e-3, max_epochs: int = 200,
                  patience: int = 10, batch_size: int = 32,
                  weight_decay: float = 0.0, lr_C: float = 1.0,
                  two_heads: bool = False, taste_weight: float = 0.5) -> dict:
    """
    Repeated stratified CV of an LR or MLP decoder on the pseudo-population.

    Folds are stratified on the 6 joint conditions. Within each fold:

    1. ``StandardScaler`` is **fit on the training trials only** and applied to
       the test trials (see the module docstring — this is the leak barrier).
    2. LR is fit on the whole scaled training fold; the MLP additionally carves
       20% of the training fold off as an early-stopping validation set.
    3. Predictions on the held-out test trials are decomposed into a taste and a
       concentration call. Joint accuracy requires BOTH to be correct.

    Returns a dict of accuracies, pooled true/predicted labels (for confusion
    matrices), and the per-fold loss histories.
    """
    classes = np.asarray(sorted(pd.Series(y_both).unique()))
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_to_idx[c] for c in y_both])
    n_classes = len(classes)
    n_features = X.shape[1]

    taste_classes = np.asarray(sorted(pd.Series(y_taste).unique()))
    conc_classes = np.asarray(sorted(pd.Series(y_conc).unique()))

    use_two_heads = two_heads and decoder == "mlp"
    if use_two_heads:
        taste_to_idx = {c: i for i, c in enumerate(taste_classes)}
        conc_to_idx = {c: i for i, c in enumerate(conc_classes)}
        y_taste_idx = np.array([taste_to_idx[c] for c in y_taste])
        y_conc_idx = np.array([conc_to_idx[c] for c in y_conc])
        y_both_2h = np.column_stack([y_taste_idx, y_conc_idx])
    else:
        y_taste_idx = y_conc_idx = y_both_2h = None

    cv = get_cv(y_both, n_splits=n_splits, n_repeats=n_repeats, seed=seed)
    if cv is None:
        return _empty_result(taste_classes, conc_classes, decoder, lr_C,
                             two_heads, taste_weight)

    h1_, h2_ = hidden_sizes(n_features, h1, h2)
    if decoder == "mlp":
        log.info(f"  [MLP] features={n_features} | h1={h1_} h2={h2_} | dropout={dropout}"
                 f" | lr={lr} | batch={batch_size} | patience={patience}"
                 f" | max_epochs={max_epochs} | cv={n_splits}x{n_repeats}"
                 + (" | two_heads" if use_two_heads else ""))
    else:
        log.info(f"  [LR] features={n_features} | C={lr_C} | cv={n_splits}x{n_repeats}")

    scaler = StandardScaler()
    rng = np.random.default_rng(seed)

    taste_accs, conc_accs, joint_accs = [], [], []
    y_taste_true_all, y_taste_pred_all = [], []
    y_conc_true_all, y_conc_pred_all = [], []
    epochs_per_fold, train_losses_fold, val_losses_fold = [], [], []
    all_epoch_histories = []
    n_params = None

    total_folds = n_splits * n_repeats
    for fold_i, (train_idx, test_idx) in enumerate(cv.split(X, y_both)):
        # ── LEAK BARRIER: scaler is fit on TRAIN ONLY, then applied to test ──
        X_tr = scaler.fit_transform(X[train_idx])
        X_te = scaler.transform(X[test_idx])
        y_tr = y_idx[train_idx]

        if decoder == "mlp":
            # Early-stopping validation split taken from the TRAIN fold only.
            perm = rng.permutation(len(X_tr))
            val_n = max(1, int(0.2 * len(perm)))
            val_loc, tr_loc = perm[:val_n], perm[val_n:]
            y_fold = y_both_2h[train_idx] if use_two_heads else y_tr

            model, ep, n_params, tr_loss, vl_loss, fold_hist = train_fold(
                X_tr[tr_loc], y_fold[tr_loc],
                X_tr[val_loc], y_fold[val_loc],
                n_features, n_classes, h1_, h2_,
                dropout=dropout, lr=lr, max_epochs=max_epochs,
                patience=patience, batch_size=batch_size, seed=seed,
                two_heads=use_two_heads,
                n_taste_classes=len(taste_classes),
                n_conc_classes=len(conc_classes),
                taste_weight=taste_weight, weight_decay=weight_decay,
            )
            epochs_per_fold.append(ep)
            train_losses_fold.append(tr_loss)
            val_losses_fold.append(vl_loss)
            all_epoch_histories.append(fold_hist)

            model.eval()
            with torch.no_grad():
                X_te_t = torch.FloatTensor(X_te).to(DEVICE)
                if use_two_heads:
                    t_logits, c_logits = model(X_te_t)
                    pred_taste = taste_classes[t_logits.argmax(dim=1).cpu().numpy()]
                    pred_conc = conc_classes[c_logits.argmax(dim=1).cpu().numpy()]
                    true_taste = taste_classes[y_taste_idx[test_idx]]
                    true_conc = conc_classes[y_conc_idx[test_idx]]
                else:
                    preds_idx = model(X_te_t).argmax(dim=1).cpu().numpy()
                    pred_taste, pred_conc = _split_labels(classes[preds_idx])
                    true_taste, true_conc = _split_labels(classes[y_idx[test_idx]])
        else:
            clf = make_logistic_regression(lr_C)
            clf.fit(X_tr, y_tr)
            preds_idx = clf.predict(X_te)
            pred_taste, pred_conc = _split_labels(classes[preds_idx])
            true_taste, true_conc = _split_labels(classes[y_idx[test_idx]])

        fold_taste = float(np.mean(pred_taste == true_taste))
        fold_conc = float(np.mean(pred_conc == true_conc))
        fold_joint = float(np.mean((pred_taste == true_taste) & (pred_conc == true_conc)))
        taste_accs.append(fold_taste)
        conc_accs.append(fold_conc)
        joint_accs.append(fold_joint)

        log.debug(f"    fold {fold_i + 1}/{total_folds}: taste={fold_taste:.3f}"
                  f"  conc={fold_conc:.3f}  joint={fold_joint:.3f}")

        y_taste_true_all.extend(true_taste.tolist())
        y_taste_pred_all.extend(pred_taste.tolist())
        y_conc_true_all.extend(true_conc.tolist())
        y_conc_pred_all.extend(pred_conc.tolist())

    if decoder == "mlp":
        gap_mean = float(np.mean(val_losses_fold)) - float(np.mean(train_losses_fold))
        log.info(f"  [MLP] params={n_params}"
                 f" | epochs avg={np.mean(epochs_per_fold):.0f}"
                 f" (min={min(epochs_per_fold)} max={max(epochs_per_fold)})"
                 f" | train_loss={np.mean(train_losses_fold):.4f}"
                 f"  val_loss={np.mean(val_losses_fold):.4f}  gap={gap_mean:+.4f}")
        if gap_mean > 0.3:
            log.info(f"  [hint] large val/train loss gap ({gap_mean:+.3f}) -> overfitting."
                     f" Try --dropout {min(dropout + 0.1, 0.9):.1f} or smaller --h1/--h2")
    else:
        gap_mean = np.nan

    log.info(f"  [CV] taste={np.mean(taste_accs):.3f}±{np.std(taste_accs):.3f}"
             f"  conc={np.mean(conc_accs):.3f}±{np.std(conc_accs):.3f}"
             f"  joint={np.mean(joint_accs):.3f}±{np.std(joint_accs):.3f}")

    return {
        **_summarise(taste_accs, conc_accs, joint_accs),
        "y_taste_true": np.asarray(y_taste_true_all),
        "y_taste_pred": np.asarray(y_taste_pred_all),
        "y_conc_true": np.asarray(y_conc_true_all),
        "y_conc_pred": np.asarray(y_conc_pred_all),
        "taste_classes": taste_classes,
        "conc_classes": conc_classes,
        "epoch_histories": all_epoch_histories,
        "train_loss_mean": float(np.mean(train_losses_fold)) if train_losses_fold else np.nan,
        "val_loss_mean": float(np.mean(val_losses_fold)) if val_losses_fold else np.nan,
        "gap_mean": gap_mean,
        "decoder": decoder,
        "lr_C": lr_C if decoder == "lr" else np.nan,
        "two_heads": two_heads,
        "taste_weight": taste_weight if use_two_heads else np.nan,
    }


# ---------------------------------------------------------------------------
# Transformer: trial dataset (one token sequence per real trial)
# ---------------------------------------------------------------------------
def build_transformer_trials(sessions_data: list[dict], region: str,
                             win_start: float = TFM_WIN_START,
                             win_end: float = TFM_WIN_END) -> list[dict]:
    """
    Build the transformer's input: one dict per *real* trial, holding the
    smoothed firing-rate trace of every neuron in ``region``.

    Unlike the LR/MLP features, no pseudo-population is formed here — the
    transformer decodes each genuinely simultaneous recording, so its accuracy
    reflects what a single population actually carries, correlations included.

    Rates are histogrammed at 10 ms, Gaussian-smoothed (sigma = 50 ms), converted
    to spikes/s, then averaged down to 50 ms bins: fine enough to preserve the
    early/middle/late response structure, coarse enough not to feed the CNN pure
    Poisson noise.

    Each trial dict: ``firing_rates`` (n_neurons, n_bins), ``depths``
    (normalised to a 4 mm probe), ``regions`` (0=GC, 1=S1, 2=outside),
    ``condition``, ``taste``, ``conc``, ``session``.
    """
    fine_bins = int((win_end - win_start) * 1000 / TFM_FINE_BIN_MS)
    n_bins = int((win_end - win_start) * 1000 / TFM_COARSE_MS)
    downsample = TFM_COARSE_MS // TFM_FINE_BIN_MS
    sigma_bins = TFM_SIGMA_MS / TFM_FINE_BIN_MS
    bin_width_s = TFM_FINE_BIN_MS / 1000.0

    trials: list[dict] = []
    for sd in sessions_data:
        unit_ids = sd["split"].get(region, [])
        if not unit_ids:
            log.info(f"    {sd['session_name']}: 0 units in {region}, excluded.")
            continue

        gc_set, s1_set = set(sd["split"]["gc"]), set(sd["split"]["s1"])
        depth_by_unit = sd["depth_by_unit"]
        spikes_by_unit = sd["spikes_by_unit"]

        unit_depths = np.array(
            [min(depth_by_unit.get(u, 0.0), 4000.0) / 4000.0 for u in unit_ids],
            dtype=np.float32)
        unit_regions = np.array(
            [0 if u in gc_set else (1 if u in s1_set else 2) for u in unit_ids],
            dtype=np.int64)
        n_units = len(unit_ids)

        for cond, onsets in sd["onsets_by_cond"].items():
            taste, conc = cond.rsplit("_", 1)
            for onset in onsets:
                edges = np.linspace(onset + win_start, onset + win_end, fine_bins + 1)
                rates = np.empty((n_units, n_bins), dtype=np.float32)
                for ui, u in enumerate(unit_ids):
                    counts = np.histogram(spikes_by_unit[u], bins=edges)[0]
                    smoothed = gaussian_filter1d(counts.astype(np.float64), sigma=sigma_bins)
                    smoothed /= bin_width_s                      # -> spikes/s
                    rates[ui] = smoothed.reshape(n_bins, downsample).mean(axis=1)

                trials.append({
                    "firing_rates": rates,
                    "depths": unit_depths.copy(),
                    "regions": unit_regions.copy(),
                    "n_neurons": n_units,
                    "condition": cond, "taste": taste, "conc": conc,
                    "session": sd["session_name"],
                })

        log.info(f"    {sd['session_name']}: {n_units} units in {region}")

    return trials


class TrialDataset(Dataset):
    """
    Torch dataset over transformer trials, zero-padded to ``max_neurons``.

    Sessions differ in unit count, so every trial is padded to a fixed token
    count and a boolean ``mask`` marks the padded slots (True = padding). The
    mask is passed to the encoder as ``src_key_padding_mask`` so attention never
    attends to phantom neurons.
    """

    def __init__(self, trials: list[dict], max_neurons: int, n_bins: int,
                 taste_to_idx: dict, conc_to_idx: dict, cond_to_idx: dict):
        self.trials = trials
        self.max_neurons = max_neurons
        self.n_bins = n_bins
        self.taste_to_idx = taste_to_idx
        self.conc_to_idx = conc_to_idx
        self.cond_to_idx = cond_to_idx

    def __len__(self) -> int:
        return len(self.trials)

    def __getitem__(self, idx: int) -> dict:
        t = self.trials[idx]
        n = min(t["n_neurons"], self.max_neurons)
        mn = self.max_neurons

        rates = np.zeros((mn, self.n_bins), dtype=np.float32)
        depths = np.zeros(mn, dtype=np.float32)
        regions = np.zeros(mn, dtype=np.int64)
        mask = np.ones(mn, dtype=bool)          # True = padded

        rates[:n] = t["firing_rates"][:n]
        depths[:n] = t["depths"][:n]
        regions[:n] = t["regions"][:n]
        mask[:n] = False

        return {
            "rates": torch.from_numpy(rates),
            "depths": torch.from_numpy(depths),
            "regions": torch.from_numpy(regions),
            "mask": torch.from_numpy(mask),
            "taste_idx": self.taste_to_idx[t["taste"]],
            "conc_idx": self.conc_to_idx[t["conc"]],
            "cond_idx": self.cond_to_idx[t["condition"]],
        }


def _train_transformer_fold(train_trials: list[dict], val_trials: list[dict],
                            model: TasteTransformer, optimizer, max_epochs: int,
                            patience: int, batch_size: int, max_neurons: int,
                            n_bins: int, taste_to_idx: dict, conc_to_idx: dict,
                            cond_to_idx: dict):
    """
    Train the transformer for one fold with early stopping on a validation set
    drawn from the fold's training trials only. Best-validation weights are
    restored before returning.
    """
    criterion = nn.CrossEntropyLoss()
    taste_wt = model.taste_weight

    def _loader(trials, shuffle):
        ds = TrialDataset(trials, max_neurons, n_bins,
                          taste_to_idx, conc_to_idx, cond_to_idx)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          num_workers=0, pin_memory=False)

    tr_loader = _loader(train_trials, shuffle=True)
    val_loader = _loader(val_trials, shuffle=False)

    def _loss(batch):
        rates = batch["rates"].to(DEVICE)
        depths = batch["depths"].to(DEVICE)
        regions = batch["regions"].to(DEVICE)
        mask = batch["mask"].to(DEVICE)
        if model.two_heads:
            t_logits, c_logits = model(rates, depths, regions, mask)
            return (taste_wt * criterion(t_logits, batch["taste_idx"].to(DEVICE))
                    + (1 - taste_wt) * criterion(c_logits, batch["conc_idx"].to(DEVICE)))
        return criterion(model(rates, depths, regions, mask),
                         batch["cond_idx"].to(DEVICE))

    best_val = float("inf")
    best_state = None
    no_improve = 0
    epoch_stopped = max_epochs
    history: list[tuple[int, float, float]] = []

    for epoch in range(max_epochs):
        model.train()
        tr_losses = []
        for batch in tr_loader:
            optimizer.zero_grad()
            loss = _loss(batch)
            loss.backward()
            optimizer.step()
            tr_losses.append(loss.item())
        train_loss = float(np.mean(tr_losses))

        model.eval()
        with torch.no_grad():
            val_loss = float(np.mean([_loss(b).item() for b in val_loader]))

        history.append((epoch + 1, train_loss, val_loss))

        if val_loss < best_val - 1e-3:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                epoch_stopped = epoch + 1
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    final = history[-1]
    return model, epoch_stopped, final[1], final[2], history


def run_cv_decode_transformer(trials: list[dict], seed: int = 0, n_splits: int = 5,
                              n_repeats: int = 1, d_model: int = 64,
                              n_layers: int = 2, n_heads: int = 4,
                              dropout: float = 0.2, d_neuron: int = 32,
                              max_neurons: int = 60, n_pool_bins: int = 4,
                              lr: float = 1e-3, weight_decay: float = 1e-4,
                              max_epochs: int = 100, patience: int = 15,
                              batch_size: int = 32, two_heads: bool = False,
                              taste_weight: float = 0.5,
                              n_bins: int = TFM_N_BINS) -> dict:
    """
    Repeated stratified CV of the TasteTransformer over real trials.

    Folds are stratified on the 6 joint conditions. Each fold: 20% of the
    training trials are held out for early stopping, a *fresh* model is trained
    (no weights carry over between folds), and accuracy is measured on the
    untouched test trials. No scaling is applied — the CNN tokenizer consumes
    raw firing rates in spikes/s.
    """
    conditions = sorted({t["condition"] for t in trials})
    taste_classes = np.asarray(sorted({t["taste"] for t in trials}))
    conc_classes = np.asarray(sorted({t["conc"] for t in trials}))
    taste_to_idx = {c: i for i, c in enumerate(taste_classes)}
    conc_to_idx = {c: i for i, c in enumerate(conc_classes)}
    cond_to_idx = {c: i for i, c in enumerate(conditions)}

    y_cond = np.array([t["condition"] for t in trials])

    log.info(f"  [Transformer] trials={len(trials)} | conditions={len(conditions)}"
             f" | d_model={d_model} | layers={n_layers} | heads={n_heads}"
             f" | d_neuron={d_neuron} | pool_bins={n_pool_bins} | dropout={dropout}"
             f" | lr={lr} | wd={weight_decay} | cv={n_splits}x{n_repeats}"
             f" | patience={patience} | max_epochs={max_epochs}"
             + (" | two_heads" if two_heads else ""))

    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                 random_state=seed)

    taste_accs, conc_accs, joint_accs = [], [], []
    y_taste_true_all, y_taste_pred_all = [], []
    y_conc_true_all, y_conc_pred_all = [], []
    all_epoch_histories = []
    train_losses_fold, val_losses_fold, epochs_per_fold = [], [], []
    n_params = None
    total_folds = n_splits * n_repeats

    for fold_i, (train_val_idx, test_idx) in enumerate(
            cv.split(np.arange(len(trials)), y_cond)):
        # Early-stopping split, taken from the TRAIN portion only.
        rng = np.random.default_rng([seed, fold_i])
        perm = rng.permutation(len(train_val_idx))
        val_n = max(1, int(0.2 * len(perm)))
        train_idx = train_val_idx[perm[val_n:]]
        val_idx = train_val_idx[perm[:val_n]]

        train_trials = [trials[i] for i in train_idx]
        val_trials = [trials[i] for i in val_idx]
        test_trials = [trials[i] for i in test_idx]

        torch.manual_seed(seed + fold_i)
        model = TasteTransformer(
            d_model=d_model, n_layers=n_layers, n_heads=n_heads,
            d_ff=max(d_model * 2, 64), dropout=dropout, d_neuron=d_neuron,
            n_taste_classes=len(taste_classes), n_conc_classes=len(conc_classes),
            n_joint_classes=len(conditions),
            two_heads=two_heads, taste_weight=taste_weight,
            n_pool_bins=n_pool_bins,
        ).to(DEVICE)
        n_params = sum(p.numel() for p in model.parameters())

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                      weight_decay=weight_decay)

        model, ep, tr_loss, vl_loss, fold_hist = _train_transformer_fold(
            train_trials, val_trials, model, optimizer,
            max_epochs=max_epochs, patience=patience, batch_size=batch_size,
            max_neurons=max_neurons, n_bins=n_bins,
            taste_to_idx=taste_to_idx, conc_to_idx=conc_to_idx,
            cond_to_idx=cond_to_idx,
        )
        epochs_per_fold.append(ep)
        train_losses_fold.append(tr_loss)
        val_losses_fold.append(vl_loss)
        all_epoch_histories.append(fold_hist)

        test_ds = TrialDataset(test_trials, max_neurons, n_bins,
                               taste_to_idx, conc_to_idx, cond_to_idx)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

        pred_taste_list, pred_conc_list = [], []
        model.eval()
        with torch.no_grad():
            for batch in test_loader:
                rates = batch["rates"].to(DEVICE)
                depths = batch["depths"].to(DEVICE)
                regions = batch["regions"].to(DEVICE)
                mask = batch["mask"].to(DEVICE)
                if model.two_heads:
                    t_logits, c_logits = model(rates, depths, regions, mask)
                    pred_taste_list.extend(
                        taste_classes[t_logits.argmax(1).cpu().numpy()].tolist())
                    pred_conc_list.extend(
                        conc_classes[c_logits.argmax(1).cpu().numpy()].tolist())
                else:
                    preds = model(rates, depths, regions, mask).argmax(1).cpu().numpy()
                    pred_conds = np.array(conditions)[preds]
                    pred_taste_list.extend([c.rsplit("_", 1)[0] for c in pred_conds])
                    pred_conc_list.extend([c.rsplit("_", 1)[1] for c in pred_conds])

        true_taste = np.array([t["taste"] for t in test_trials])
        true_conc = np.array([t["conc"] for t in test_trials])
        pred_taste = np.array(pred_taste_list)
        pred_conc = np.array(pred_conc_list)

        fold_taste = float(np.mean(pred_taste == true_taste))
        fold_conc = float(np.mean(pred_conc == true_conc))
        fold_joint = float(np.mean((pred_taste == true_taste) & (pred_conc == true_conc)))
        taste_accs.append(fold_taste)
        conc_accs.append(fold_conc)
        joint_accs.append(fold_joint)

        log.debug(f"    fold {fold_i + 1}/{total_folds}: ep={ep}"
                  f"  train={tr_loss:.4f}  val={vl_loss:.4f}"
                  f"  taste={fold_taste:.3f}  conc={fold_conc:.3f}")

        y_taste_true_all.extend(true_taste.tolist())
        y_taste_pred_all.extend(pred_taste.tolist())
        y_conc_true_all.extend(true_conc.tolist())
        y_conc_pred_all.extend(pred_conc.tolist())

    gap_mean = float(np.mean(val_losses_fold)) - float(np.mean(train_losses_fold))
    log.info(f"  [Transformer] params={n_params}"
             f" | epochs avg={np.mean(epochs_per_fold):.0f}"
             f" | train_loss={np.mean(train_losses_fold):.4f}"
             f"  val_loss={np.mean(val_losses_fold):.4f}  gap={gap_mean:+.4f}"
             f" | taste={np.mean(taste_accs):.3f}±{np.std(taste_accs):.3f}"
             f"  conc={np.mean(conc_accs):.3f}±{np.std(conc_accs):.3f}"
             f"  joint={np.mean(joint_accs):.3f}±{np.std(joint_accs):.3f}")

    return {
        **_summarise(taste_accs, conc_accs, joint_accs),
        "y_taste_true": np.asarray(y_taste_true_all),
        "y_taste_pred": np.asarray(y_taste_pred_all),
        "y_conc_true": np.asarray(y_conc_true_all),
        "y_conc_pred": np.asarray(y_conc_pred_all),
        "taste_classes": taste_classes,
        "conc_classes": conc_classes,
        "epoch_histories": all_epoch_histories,
        "train_loss_mean": float(np.mean(train_losses_fold)),
        "val_loss_mean": float(np.mean(val_losses_fold)),
        "gap_mean": gap_mean,
        "decoder": "transformer",
        "lr_C": np.nan,
        "two_heads": two_heads,
        "taste_weight": taste_weight if two_heads else np.nan,
    }


# ---------------------------------------------------------------------------
# Permutation nulls
# ---------------------------------------------------------------------------
def permutation_null(X: np.ndarray, y_taste: np.ndarray, y_conc: np.ndarray,
                     y_both: np.ndarray, n_perm: int = 100, seed: int = 0,
                     n_splits: int = 5, n_repeats: int = 5,
                     **decode_kwargs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Empirical null distribution for the LR/MLP decoders.

    The trial labels are permuted and the *entire* CV pipeline is rerun — scaling
    and model fitting included — so the null absorbs every source of optimism in
    the procedure, not just the class priors. ``y_taste``/``y_conc``/``y_both``
    are permuted with the SAME index vector, which preserves the pairing between
    a trial's taste and its concentration and destroys only the mapping from
    neural data to condition.

    Returns ``(null_taste, null_conc, null_joint)``, each of length ``n_perm``.
    """
    rng = np.random.default_rng(seed)
    taste_vals, conc_vals, joint_vals = [], [], []

    prev_level = log.level
    log.setLevel(logging.CRITICAL)          # silence per-fold chatter
    try:
        for _ in range(n_perm):
            perm = rng.permutation(len(y_both))
            res = run_cv_decode(X, y_taste[perm], y_conc[perm], y_both[perm],
                                seed=seed, n_splits=n_splits, n_repeats=n_repeats,
                                **decode_kwargs)
            taste_vals.append(res["taste_acc_mean"])
            conc_vals.append(res["conc_acc_mean"])
            joint_vals.append(res["joint_acc_mean"])
    finally:
        log.setLevel(prev_level)

    null_taste = np.asarray(taste_vals, float)
    null_conc = np.asarray(conc_vals, float)
    null_joint = np.asarray(joint_vals, float)

    log.info(f"  [perm] n={n_perm}"
             f" | taste_null={null_taste.mean():.3f}±{null_taste.std():.3f}"
             f" | conc_null={null_conc.mean():.3f}±{null_conc.std():.3f}"
             f" | joint_null={null_joint.mean():.3f}±{null_joint.std():.3f}")

    return null_taste, null_conc, null_joint


def permutation_null_transformer(trials: list[dict], n_perm: int = 100,
                                 seed: int = 0, **decode_kwargs
                                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Empirical null for the transformer: shuffle the condition label across trials
    (keeping each trial's neural data intact) and rerun the full CV.
    """
    rng = np.random.default_rng(seed + 777_777)
    conds = np.array([t["condition"] for t in trials])
    taste_vals, conc_vals, joint_vals = [], [], []

    prev_level = log.level
    log.setLevel(logging.CRITICAL)
    try:
        for _ in range(n_perm):
            perm_conds = rng.permutation(conds)
            shuffled = []
            for i, t in enumerate(trials):
                c = perm_conds[i]
                taste, conc = c.rsplit("_", 1)
                shuffled.append({**t, "condition": c, "taste": taste, "conc": conc})
            res = run_cv_decode_transformer(shuffled, seed=seed, **decode_kwargs)
            taste_vals.append(res["taste_acc_mean"])
            conc_vals.append(res["conc_acc_mean"])
            joint_vals.append(res["joint_acc_mean"])
    finally:
        log.setLevel(prev_level)

    null_taste = np.asarray(taste_vals, float)
    null_conc = np.asarray(conc_vals, float)
    null_joint = np.asarray(joint_vals, float)

    log.info(f"  [perm transformer] n={n_perm}"
             f" | taste_null={null_taste.mean():.3f}±{null_taste.std():.3f}"
             f" | conc_null={null_conc.mean():.3f}±{null_conc.std():.3f}"
             f" | joint_null={null_joint.mean():.3f}±{null_joint.std():.3f}")

    return null_taste, null_conc, null_joint


def permutation_p_value(null: np.ndarray, observed: float) -> float:
    """One-sided permutation p-value: ``(#null >= observed + 1) / (n + 1)``."""
    if len(null) == 0:
        return float("nan")
    return float((np.sum(null >= observed) + 1) / (len(null) + 1))
