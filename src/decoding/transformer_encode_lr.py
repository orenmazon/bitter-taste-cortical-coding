"""
Two-stage decoder: TasteTransformer encoder -> per-session logits -> meta
logistic regression across sessions.

Scientific rationale
--------------------
This is the thesis's **capacity control**, and its most informative negative
result. The other decoders could always be accused of failing for a mundane
reason: LR is linear; the MLP and the per-session transformer each see only ~15
trials per condition from one recording, so they might simply be data-starved.

This mode removes the data-starvation excuse:

1. **Stage 1 — train on everything.** One shared transformer is trained on ALL
   real per-session trials at once (each training example is one session's
   neurons, padded and masked). It therefore sees the full trial count of the
   entire dataset, not one session's worth.
2. **Stage 2 — read out.** The trained encoder emits logits for every real
   trial. Pseudo-population feature vectors are assembled by concatenating the
   logits of one sampled trial per session, and a meta ``LogisticRegression``
   is trained on those to combine cross-session evidence.

**The decisive observation.** Even with the whole dataset and millions of
parameters, the transformer's *training* cross-entropy for taste never falls
below ``ln(3) = 1.0986`` — the cross-entropy of guessing uniformly among 3
classes. A model of this capacity that cannot fit the training set has not been
under-trained or under-parameterised: the label has no learnable structure in
the data. Concentration, by contrast, is fit easily and decodes ~90%. The
per-epoch training loss is therefore not a diagnostic here — it *is* the result.
It is returned in ``epoch_histories``, logged, and written to ``epoch_losses.csv``
by the CLI.

**No-leakage structure.** Exactly as elsewhere: for each (session, condition) the
real trial indices are split by KFold BEFORE anything is sampled. Stage-1
training (and its early-stopping split) uses train-fold trials only; the meta-LR
is fit on pseudo-trials drawn from the train pool and evaluated on pseudo-trials
drawn from the held-out pool.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, TensorDataset

from .cv import (TFM_COARSE_MS, TFM_FINE_BIN_MS, TFM_SIGMA_MS, TFM_WIN_END,
                 TFM_WIN_START, _summarise)
from .models import DEVICE, TasteTransformer

log = logging.getLogger("bitter")

LN3 = math.log(3.0)          # chance cross-entropy for a 3-way taste decision


# ---------------------------------------------------------------------------
# Per-session firing-rate tensors
# ---------------------------------------------------------------------------
def build_per_session_firing_rates(sessions_data: list[dict], region: str,
                                   win_start: float = TFM_WIN_START,
                                   win_end: float = TFM_WIN_END
                                   ) -> tuple[list[dict] | None, list[str], int]:
    """
    Smoothed firing-rate tensors per session: ``{condition: (n_trials, n_units,
    n_bins)}``, plus each unit's normalised depth and region id.

    Each session is assigned a contiguous block of token slots
    (``unit_offset``), so a pseudo-trial that concatenates sessions places every
    neuron in a stable position across folds. Same rate representation as the
    per-trial transformer: 10 ms bins, Gaussian smoothed (sigma 50 ms), in
    spikes/s, averaged down to 50 ms bins.

    Returns ``(per_session_fr, conditions, total_units)``; ``(None, [], 0)`` if
    no session has units in ``region``.
    """
    valid = [(sd, list(sd["split"].get(region, []))) for sd in sessions_data
             if sd["split"].get(region)]
    if not valid:
        return None, [], 0

    conditions = sorted(set.intersection(
        *(set(sd["onsets_by_cond"]) for sd, _ in valid)
    ))

    n_bins = int((win_end - win_start) * 1000 / TFM_COARSE_MS)
    fine_bins = int((win_end - win_start) * 1000 / TFM_FINE_BIN_MS)
    downsample = TFM_COARSE_MS // TFM_FINE_BIN_MS
    sigma_bins = TFM_SIGMA_MS / TFM_FINE_BIN_MS
    bin_width_s = TFM_FINE_BIN_MS / 1000.0

    per_session_fr: list[dict] = []
    unit_offset = 0

    for sd, unit_ids in valid:
        spikes_by_unit = sd["spikes_by_unit"]
        depth_by_unit = sd["depth_by_unit"]
        gc_set, s1_set = set(sd["split"]["gc"]), set(sd["split"]["s1"])
        n_u = len(unit_ids)

        unit_depths = np.array(
            [min(depth_by_unit.get(u, 0.0), 4000.0) / 4000.0 for u in unit_ids],
            dtype=np.float32)
        unit_regions = np.array(
            [0 if u in gc_set else (1 if u in s1_set else 2) for u in unit_ids],
            dtype=np.int64)

        cond_to_fr: dict[str, np.ndarray] = {}
        n_real: dict[str, int] = {}
        for cond in conditions:
            onsets = sd["onsets_by_cond"][cond]
            fr = np.empty((len(onsets), n_u, n_bins), dtype=np.float32)
            for ti, onset in enumerate(onsets):
                edges = np.linspace(onset + win_start, onset + win_end, fine_bins + 1)
                for ui, u in enumerate(unit_ids):
                    counts = np.histogram(spikes_by_unit[u], bins=edges)[0]
                    smoothed = gaussian_filter1d(counts.astype(np.float64), sigma=sigma_bins)
                    smoothed /= bin_width_s
                    fr[ti, ui] = smoothed.reshape(n_bins, downsample).mean(axis=1)
            cond_to_fr[cond] = fr
            n_real[cond] = len(onsets)

        per_session_fr.append({
            "session_name": sd["session_name"],
            "cond_to_fr": cond_to_fr,
            "unit_depths": unit_depths,
            "unit_regions": unit_regions,
            "n_units": n_u,
            "n_real_trials_per_condition": n_real,
            "unit_offset": unit_offset,
            "n_bins": n_bins,
        })
        unit_offset += n_u
        log.info(f"    {sd['session_name']}: {n_u} units in {region}, "
                 f"{n_real[conditions[0]]} trials/cond, n_bins={n_bins}")

    return per_session_fr, conditions, unit_offset


# ---------------------------------------------------------------------------
# Stage 1: train the shared encoder on real trials
# ---------------------------------------------------------------------------
def _loader_from_tensors(data: dict, batch_size: int, shuffle: bool) -> DataLoader:
    """DataLoader over a padded tensor dict of real (or pseudo) trials."""
    ds = TensorDataset(
        torch.from_numpy(data["rates"]),
        torch.from_numpy(data["depths"]),
        torch.from_numpy(data["regions"]),
        torch.from_numpy(data["mask"]),
        torch.from_numpy(data["taste_idx"]),
        torch.from_numpy(data["conc_idx"]),
        torch.from_numpy(data["cond_idx"]),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, pin_memory=False)


def _train_encoder(tr_data: dict, val_data: dict, model: TasteTransformer,
                   optimizer, max_epochs: int, patience: int, batch_size: int):
    """
    Train the shared encoder, early-stopping on a validation split drawn from the
    fold's TRAIN trials only. Best-validation weights are restored.

    Two histories are returned. ``history`` is the usual
    ``(epoch, train_loss, val_loss)`` of the optimised objective. ``head_history``
    additionally breaks the loss down **per head** (taste and concentration
    cross-entropy separately) whenever ``two_heads`` is set.

    The per-head split is essential, not cosmetic. With two heads the optimised
    loss is ``w*L_taste + (1-w)*L_conc``; because concentration is easy, that
    combined number can fall below ``ln(3)`` even while ``L_taste`` sits exactly
    at ``ln(3)``. Comparing the combined loss to ``ln(3)`` would therefore
    misstate the headline result. It is ``L_taste`` on the TRAINING set that must
    be checked against ``ln(3)``, and that is what is recorded here.
    """
    criterion = nn.CrossEntropyLoss()
    taste_wt = model.taste_weight

    tr_loader = _loader_from_tensors(tr_data, batch_size, shuffle=True)
    val_loader = _loader_from_tensors(val_data, batch_size, shuffle=False)

    def _batch_loss(batch) -> tuple[torch.Tensor, float, float]:
        """Returns (optimised loss, taste CE, conc CE); the CEs are NaN if single-head."""
        rates, depths, regions, mask, taste_i, conc_i, cond_i = (
            b.to(DEVICE) for b in batch)
        if model.two_heads:
            t_logits, c_logits = model(rates, depths, regions, mask)
            t_ce = criterion(t_logits, taste_i)
            c_ce = criterion(c_logits, conc_i)
            loss = taste_wt * t_ce + (1 - taste_wt) * c_ce
            return loss, float(t_ce.item()), float(c_ce.item())
        loss = criterion(model(rates, depths, regions, mask), cond_i)
        return loss, float("nan"), float("nan")

    best_val = float("inf")
    best_state = None
    no_improve = 0
    epoch_stopped = max_epochs
    history: list[tuple[int, float, float]] = []
    head_history: list[dict] = []

    for epoch in range(max_epochs):
        model.train()
        tr_losses, tr_taste, tr_conc = [], [], []
        for batch in tr_loader:
            optimizer.zero_grad()
            loss, t_ce, c_ce = _batch_loss(batch)
            loss.backward()
            optimizer.step()
            tr_losses.append(loss.item())
            tr_taste.append(t_ce)
            tr_conc.append(c_ce)
        train_loss = float(np.mean(tr_losses))

        model.eval()
        val_losses, val_taste, val_conc = [], [], []
        with torch.no_grad():
            for batch in val_loader:
                loss, t_ce, c_ce = _batch_loss(batch)
                val_losses.append(loss.item())
                val_taste.append(t_ce)
                val_conc.append(c_ce)
        val_loss = float(np.mean(val_losses))

        history.append((epoch + 1, train_loss, val_loss))
        head_history.append({
            "epoch": epoch + 1,
            "train_taste_loss": float(np.mean(tr_taste)),
            "train_conc_loss": float(np.mean(tr_conc)),
            "val_taste_loss": float(np.mean(val_taste)),
            "val_conc_loss": float(np.mean(val_conc)),
        })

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
    return model, epoch_stopped, final[1], final[2], history, head_history


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------
def cv_decode_transformer_encode_lr(
        per_session_fr: list[dict], conditions: list[str], total_units: int,
        max_neurons: int = 60, seed: int = 0, n_splits: int = 5, n_repeats: int = 1,
        n_per_class: int = 50, d_model: int = 64, n_layers: int = 2, n_heads: int = 4,
        dropout: float = 0.2, d_neuron: int = 32, n_pool_bins: int = 4,
        lr: float = 1e-3, weight_decay: float = 1e-4, max_epochs: int = 100,
        patience: int = 15, batch_size: int = 32, two_heads: bool = False,
        taste_weight: float = 0.5, lr_C: float = 1.0,
        win_start: float = TFM_WIN_START, win_end: float = TFM_WIN_END) -> dict:
    """
    CV of the two-stage transformer-encoder -> meta-LR decoder.

    Per fold: (1) KFold-split each session x condition's real trials; (2) train a
    fresh encoder on the train trials of every session pooled; (3) extract its
    logits for all real trials; (4) build pseudo-population logit features by
    sampling one train trial per session (and, independently, one held-out trial
    per session) ``n_per_class`` times per condition; (5) fit meta-LRs for taste
    and concentration on the train features and score the held-out features.

    When ``two_heads`` is used with ``taste_weight`` at 0 or 1, the untrained
    head's logits are noise and are excluded from the meta-LR features.
    """
    n_bins = int((win_end - win_start) * 1000 / TFM_COARSE_MS)
    conditions = list(conditions)
    taste_classes = np.asarray(sorted({c.rsplit("_", 1)[0] for c in conditions}))
    conc_classes = np.asarray(sorted({c.rsplit("_", 1)[1] for c in conditions}))
    taste_to_idx = {c: i for i, c in enumerate(taste_classes)}
    conc_to_idx = {c: i for i, c in enumerate(conc_classes)}
    cond_to_idx = {c: i for i, c in enumerate(conditions)}

    n_sessions = len(per_session_fr)
    n_tc, n_cc, n_jc = len(taste_classes), len(conc_classes), len(conditions)

    taste_only = two_heads and taste_weight == 1.0     # conc head untrained
    conc_only = two_heads and taste_weight == 0.0      # taste head untrained
    if taste_only:
        feat_dim = n_sessions * n_tc
    elif conc_only:
        feat_dim = n_sessions * n_cc
    elif two_heads:
        feat_dim = n_sessions * (n_tc + n_cc)
    else:
        feat_dim = n_sessions * n_jc

    log.info(f"  [Transformer->LR] sessions={n_sessions} | total_units={total_units}"
             f" | max_neurons={max_neurons} | n_per_class={n_per_class}"
             f" | win=[{win_start},{win_end}]s | n_bins={n_bins}"
             f" | d_model={d_model} | layers={n_layers} | heads={n_heads}"
             f" | d_neuron={d_neuron} | pool_bins={n_pool_bins} | dropout={dropout}"
             f" | lr={lr} | wd={weight_decay} | meta lr_C={lr_C}"
             f" | cv={n_splits}x{n_repeats} | patience={patience}"
             f" | max_epochs={max_epochs}" + (" | two_heads" if two_heads else ""))

    min_trials = min(sfd["n_real_trials_per_condition"][c]
                     for sfd in per_session_fr for c in conditions)
    effective_n_splits = min(n_splits, min_trials)
    if effective_n_splits < 2:
        raise RuntimeError(f"Too few real trials per condition (min={min_trials}) "
                           f"to cross-validate.")

    # Pre-compute per-(repeat, session, condition) KFold splits of the REAL trials.
    kfold_splits: dict = {}
    for repeat_i in range(n_repeats):
        kfold_splits[repeat_i] = {}
        for sess_i, sfd in enumerate(per_session_fr):
            kfold_splits[repeat_i][sess_i] = {}
            for cond in conditions:
                n_real = sfd["n_real_trials_per_condition"][cond]
                rng_kf = np.random.default_rng([seed, repeat_i, sess_i, cond_to_idx[cond]])
                shuffled = rng_kf.permutation(n_real)
                kfold_splits[repeat_i][sess_i][cond] = [
                    (shuffled[tr], shuffled[te])
                    for tr, te in KFold(n_splits=effective_n_splits).split(shuffled)
                ]

    total_folds = effective_n_splits * n_repeats

    def _rows_to_tensors(rows: list[dict]) -> dict:
        n = len(rows)
        d = {
            "rates": np.zeros((n, max_neurons, n_bins), dtype=np.float32),
            "depths": np.zeros((n, max_neurons), dtype=np.float32),
            "regions": np.zeros((n, max_neurons), dtype=np.int64),
            "mask": np.ones((n, max_neurons), dtype=bool),
            "taste_idx": np.empty(n, dtype=np.int64),
            "conc_idx": np.empty(n, dtype=np.int64),
            "cond_idx": np.empty(n, dtype=np.int64),
        }
        for i, r in enumerate(rows):
            off, end = r["off"], r["end"]
            d["rates"][i, off:end] = r["fr"]
            d["depths"][i, off:end] = r["deps"]
            d["regions"][i, off:end] = r["regs"]
            d["mask"][i, off:end] = False
            d["taste_idx"][i] = r["taste_idx"]
            d["conc_idx"][i] = r["conc_idx"]
            d["cond_idx"][i] = r["cond_idx"]
        return d

    taste_accs, conc_accs, joint_accs = [], [], []
    y_taste_true_all, y_taste_pred_all = [], []
    y_conc_true_all, y_conc_pred_all = [], []
    all_epoch_histories, all_head_histories = [], []
    train_losses_fold, val_losses_fold, epochs_per_fold = [], [], []
    n_params = None

    for fold_i in range(total_folds):
        repeat_i, split_i = divmod(fold_i, effective_n_splits)

        # ── Stage 1a: assemble real training trials from every session ───────
        tr_rows, val_rows = [], []
        for sess_i, sfd in enumerate(per_session_fr):
            off = sfd["unit_offset"]
            end = min(off + sfd["n_units"], max_neurons)
            actual = end - off
            if actual <= 0:
                continue
            deps = sfd["unit_depths"][:actual]
            regs = sfd["unit_regions"][:actual]

            for cond in conditions:
                taste, conc = cond.rsplit("_", 1)
                fr_mat = sfd["cond_to_fr"][cond]
                train_avail, _ = kfold_splits[repeat_i][sess_i][cond][split_i]

                # 80/20 train/val split of the TRAIN pool (early stopping only).
                rng_split = np.random.default_rng([seed, fold_i, sess_i, cond_to_idx[cond]])
                perm = rng_split.permutation(len(train_avail))
                n_val = max(1, len(perm) // 5)
                val_idx = train_avail[perm[:n_val]]
                trn_idx = train_avail[perm[n_val:]]

                base = dict(deps=deps, regs=regs, off=off, end=end,
                            taste_idx=taste_to_idx[taste],
                            conc_idx=conc_to_idx[conc],
                            cond_idx=cond_to_idx[cond])
                tr_rows.extend({**base, "fr": fr_mat[ti, :actual]} for ti in trn_idx)
                val_rows.extend({**base, "fr": fr_mat[ti, :actual]} for ti in val_idx)

        tr_data = _rows_to_tensors(tr_rows)
        val_data = _rows_to_tensors(val_rows)

        # ── Stage 1b: train the shared encoder ───────────────────────────────
        torch.manual_seed(seed + fold_i)
        model = TasteTransformer(
            d_model=d_model, n_layers=n_layers, n_heads=n_heads,
            d_ff=max(d_model * 2, 64), dropout=dropout, d_neuron=d_neuron,
            n_taste_classes=n_tc, n_conc_classes=n_cc, n_joint_classes=n_jc,
            two_heads=two_heads, taste_weight=taste_weight, n_pool_bins=n_pool_bins,
        ).to(DEVICE)
        n_params = sum(p.numel() for p in model.parameters())
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        model, ep, tr_loss, vl_loss, fold_hist, fold_head_hist = _train_encoder(
            tr_data, val_data, model, optimizer,
            max_epochs=max_epochs, patience=patience, batch_size=batch_size,
        )
        epochs_per_fold.append(ep)
        train_losses_fold.append(tr_loss)
        val_losses_fold.append(vl_loss)
        all_epoch_histories.append(fold_hist)
        all_head_histories.append(fold_head_hist)

        # The taste head's TRAINING cross-entropy is the quantity of interest
        # (vs ln(3)); the combined two-head loss is not comparable to it.
        fold_min_taste = (min(h["train_taste_loss"] for h in fold_head_hist)
                          if two_heads else min(h[1] for h in fold_hist))
        log.debug(f"    fold {fold_i + 1}/{total_folds}: real trials "
                  f"train={len(tr_rows)} val={len(val_rows)} | epochs={ep}"
                  f" | min train taste loss={fold_min_taste:.4f} (ln3={LN3:.4f})"
                  f" | final val={vl_loss:.4f}")

        # ── Stage 2a: encoder logits for EVERY real trial ────────────────────
        model.eval()
        logit_store: dict[int, dict[str, dict[int, tuple]]] = {}
        with torch.no_grad():
            for sess_i, sfd in enumerate(per_session_fr):
                logit_store[sess_i] = {}
                off = sfd["unit_offset"]
                end = min(off + sfd["n_units"], max_neurons)
                actual = end - off

                for cond in conditions:
                    fr_mat = sfd["cond_to_fr"][cond]
                    n_trials = fr_mat.shape[0]
                    logit_store[sess_i][cond] = {}

                    if actual <= 0:
                        zeros = (np.zeros(n_tc, np.float32), np.zeros(n_cc, np.float32))
                        for ti in range(n_trials):
                            logit_store[sess_i][cond][ti] = zeros
                        continue

                    deps = sfd["unit_depths"][:actual]
                    regs = sfd["unit_regions"][:actual]

                    for start in range(0, n_trials, batch_size):
                        b_fr = fr_mat[start:start + batch_size, :actual]
                        B = len(b_fr)

                        rates_np = np.zeros((B, max_neurons, n_bins), dtype=np.float32)
                        depths_np = np.zeros((B, max_neurons), dtype=np.float32)
                        regions_np = np.zeros((B, max_neurons), dtype=np.int64)
                        mask_np = np.ones((B, max_neurons), dtype=bool)

                        rates_np[:, off:end] = b_fr
                        depths_np[:, off:end] = deps
                        regions_np[:, off:end] = regs
                        mask_np[:, off:end] = False

                        out = model(torch.from_numpy(rates_np).to(DEVICE),
                                    torch.from_numpy(depths_np).to(DEVICE),
                                    torch.from_numpy(regions_np).to(DEVICE),
                                    torch.from_numpy(mask_np).to(DEVICE))
                        if model.two_heads:
                            tl_np = out[0].cpu().numpy()
                            cl_np = out[1].cpu().numpy()
                        else:
                            tl_np = cl_np = out.cpu().numpy()

                        for i in range(B):
                            logit_store[sess_i][cond][start + i] = (tl_np[i], cl_np[i])

        # ── Stage 2b: pseudo-population logit features ───────────────────────
        n_pseudo = len(conditions) * n_per_class
        tr_feats = np.zeros((n_pseudo, feat_dim), dtype=np.float32)
        te_feats = np.zeros((n_pseudo, feat_dim), dtype=np.float32)
        tr_taste_y = np.empty(n_pseudo, dtype=np.int64)
        te_taste_y = np.empty(n_pseudo, dtype=np.int64)
        tr_conc_y = np.empty(n_pseudo, dtype=np.int64)
        te_conc_y = np.empty(n_pseudo, dtype=np.int64)

        rng_tr = np.random.default_rng([seed, fold_i, 10])
        rng_eval = np.random.default_rng([seed, fold_i, 11])

        row = 0
        for cond in conditions:
            taste, conc = cond.rsplit("_", 1)
            tidx, cidx = taste_to_idx[taste], conc_to_idx[conc]

            for _ in range(n_per_class):
                tr_feat = np.zeros(feat_dim, dtype=np.float32)
                te_feat = np.zeros(feat_dim, dtype=np.float32)

                for sess_i in range(n_sessions):
                    train_avail, test_avail = kfold_splits[repeat_i][sess_i][cond][split_i]
                    tr_tl, tr_cl = logit_store[sess_i][cond][int(rng_tr.choice(train_avail))]
                    te_tl, te_cl = logit_store[sess_i][cond][int(rng_eval.choice(test_avail))]

                    if taste_only:
                        tr_feat[sess_i * n_tc:(sess_i + 1) * n_tc] = tr_tl
                        te_feat[sess_i * n_tc:(sess_i + 1) * n_tc] = te_tl
                    elif conc_only:
                        tr_feat[sess_i * n_cc:(sess_i + 1) * n_cc] = tr_cl
                        te_feat[sess_i * n_cc:(sess_i + 1) * n_cc] = te_cl
                    elif two_heads:
                        tr_feat[sess_i * n_tc:(sess_i + 1) * n_tc] = tr_tl
                        te_feat[sess_i * n_tc:(sess_i + 1) * n_tc] = te_tl
                        base_c = n_sessions * n_tc
                        tr_feat[base_c + sess_i * n_cc:base_c + (sess_i + 1) * n_cc] = tr_cl
                        te_feat[base_c + sess_i * n_cc:base_c + (sess_i + 1) * n_cc] = te_cl
                    else:
                        tr_feat[sess_i * n_jc:(sess_i + 1) * n_jc] = tr_tl
                        te_feat[sess_i * n_jc:(sess_i + 1) * n_jc] = te_tl

                tr_feats[row] = tr_feat
                te_feats[row] = te_feat
                tr_taste_y[row] = te_taste_y[row] = tidx
                tr_conc_y[row] = te_conc_y[row] = cidx
                row += 1

        # ── Stage 2c: meta logistic regression ───────────────────────────────
        lr_taste = LogisticRegression(C=lr_C, max_iter=2000, random_state=seed + fold_i)
        lr_taste.fit(tr_feats, tr_taste_y)
        pred_taste = taste_classes[lr_taste.predict(te_feats)]

        lr_conc = LogisticRegression(C=lr_C, max_iter=2000, random_state=seed + fold_i)
        lr_conc.fit(tr_feats, tr_conc_y)
        pred_conc = conc_classes[lr_conc.predict(te_feats)]

        true_taste = taste_classes[te_taste_y]
        true_conc = conc_classes[te_conc_y]

        taste_accs.append(float(np.mean(pred_taste == true_taste)))
        conc_accs.append(float(np.mean(pred_conc == true_conc)))
        joint_accs.append(float(np.mean((pred_taste == true_taste) & (pred_conc == true_conc))))

        y_taste_true_all.extend(true_taste.tolist())
        y_taste_pred_all.extend(pred_taste.tolist())
        y_conc_true_all.extend(true_conc.tolist())
        y_conc_pred_all.extend(pred_conc.tolist())

    gap_mean = float(np.mean(val_losses_fold)) - float(np.mean(train_losses_fold))
    min_train_loss = float(min(h[1] for hist in all_epoch_histories for h in hist))

    # Capacity control. With two heads the optimised loss mixes taste and
    # concentration, so it is the TASTE head's training cross-entropy that must be
    # compared with ln(3); with a single 6-way head the reference is ln(6).
    if two_heads:
        min_train_taste = float(min(h["train_taste_loss"]
                                    for hist in all_head_histories for h in hist))
        reference, ref_name = LN3, "ln(3), 3-way taste"
    else:
        min_train_taste = min_train_loss
        reference, ref_name = math.log(len(conditions)), f"ln({len(conditions)}), joint"

    log.info(f"  [Transformer->LR] params={n_params}"
             f" | epochs avg={np.mean(epochs_per_fold):.0f}"
             f" | train_loss={np.mean(train_losses_fold):.4f}"
             f"  val_loss={np.mean(val_losses_fold):.4f}  gap={gap_mean:+.4f}"
             f" | taste={np.mean(taste_accs):.3f}±{np.std(taste_accs):.3f}"
             f"  conc={np.mean(conc_accs):.3f}±{np.std(conc_accs):.3f}"
             f"  joint={np.mean(joint_accs):.3f}±{np.std(joint_accs):.3f}")
    log.info(f"  [Transformer->LR] CAPACITY CONTROL: lowest TASTE training loss over "
             f"all folds/epochs = {min_train_taste:.4f}  vs chance = {reference:.4f} "
             f"({ref_name}) -> "
             f"{'NEVER fell below chance' if min_train_taste >= reference else 'fell below chance'}"
             f"  — per-epoch values in epoch_losses.csv")

    return {
        **_summarise(taste_accs, conc_accs, joint_accs),
        "y_taste_true": np.asarray(y_taste_true_all),
        "y_taste_pred": np.asarray(y_taste_pred_all),
        "y_conc_true": np.asarray(y_conc_true_all),
        "y_conc_pred": np.asarray(y_conc_pred_all),
        "taste_classes": taste_classes,
        "conc_classes": conc_classes,
        "epoch_histories": all_epoch_histories,
        "head_histories": all_head_histories,
        "train_loss_mean": float(np.mean(train_losses_fold)),
        "val_loss_mean": float(np.mean(val_losses_fold)),
        "gap_mean": gap_mean,
        "min_train_loss": min_train_loss,
        "min_train_taste_loss": min_train_taste,
        "chance_cross_entropy": reference,
        "decoder": "transformer_encode_lr",
        "lr_C": lr_C,
        "two_heads": two_heads,
        "taste_weight": taste_weight if two_heads else np.nan,
    }


def permutation_null_transformer_encode_lr(
        per_session_fr: list[dict], conditions: list[str], total_units: int,
        n_perm: int = 100, seed: int = 0, **cv_kwargs
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Permutation null: independently shuffle the condition -> firing-rate mapping
    within each session, then rerun the whole two-stage pipeline (encoder
    training included).
    """
    rng = np.random.default_rng(seed + 888_888)
    conditions = list(conditions)
    taste_vals, conc_vals, joint_vals = [], [], []

    prev_level = log.level
    log.setLevel(logging.CRITICAL)
    try:
        for _ in range(n_perm):
            order = rng.permutation(len(conditions))
            shuffled = [{
                **sfd,
                "cond_to_fr": {conditions[i]: sfd["cond_to_fr"][conditions[order[i]]]
                               for i in range(len(conditions))},
                "n_real_trials_per_condition": {
                    conditions[i]: sfd["n_real_trials_per_condition"][conditions[order[i]]]
                    for i in range(len(conditions))},
            } for sfd in per_session_fr]

            res = cv_decode_transformer_encode_lr(
                shuffled, conditions, total_units, seed=seed, **cv_kwargs)
            taste_vals.append(res["taste_acc_mean"])
            conc_vals.append(res["conc_acc_mean"])
            joint_vals.append(res["joint_acc_mean"])
    finally:
        log.setLevel(prev_level)

    null_taste = np.asarray(taste_vals, float)
    null_conc = np.asarray(conc_vals, float)
    null_joint = np.asarray(joint_vals, float)

    log.info(f"  [perm Transformer->LR] n={n_perm}"
             f" | taste_null={null_taste.mean():.3f}±{null_taste.std():.3f}"
             f" | conc_null={null_conc.mean():.3f}±{null_conc.std():.3f}"
             f" | joint_null={null_joint.mean():.3f}±{null_joint.std():.3f}")

    return null_taste, null_conc, null_joint
