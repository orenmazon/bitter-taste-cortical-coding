"""
Decoder architectures for population taste decoding.

Scientific rationale
--------------------
Three decoders are used, deliberately spanning a complexity ladder. Comparing
them answers a scientific question, not an engineering one: *is the taste
information in cortex linearly available, or does reading it out require
non-linear mixing across neurons and time?*

1. **Logistic regression (LR)** — a linear readout of epoch-averaged firing
   rates. This is the standard population-decoding baseline: if a downstream
   region could extract taste identity with a simple weighted sum of firing
   rates, LR will find it. Everything LR cannot decode is, by definition, not
   linearly available in the mean-rate code.

2. **TasteNet (MLP)** — a small 2-hidden-layer network on the same epoch-rate
   features. It can exploit non-linear combinations of neurons that LR cannot,
   but sees the same (time-collapsed) input. Any gain over LR is therefore
   attributable to non-linear *population* structure, not to temporal structure.
   ``TasteNetTwoHeads`` shares a trunk and splits into a taste (3-class) and a
   concentration (2-class) head, testing whether the two variables are best read
   out from a common representation.

3. **TasteTransformer** — the only model that sees the *time course* of firing.
   Its key design choice is that **each NEURON is a token**, not each time bin:
   a shared 1-D CNN reads each neuron's whole firing-rate trajectory and
   compresses it into an embedding, to which a learned embedding of the neuron's
   cortical depth and its region label (GC / S1 / other) is concatenated. The
   transformer's self-attention then mixes information *across neurons*, and a
   learned CLS token aggregates the population into one vector for the readout
   head.

   Why neurons-as-tokens: the population is unordered and of variable size, and
   what matters biologically is which *cells* carry the signal and how they
   combine — not a fixed feature position. Attention over neuron tokens is
   permutation-equivariant (order of units on the probe is arbitrary) and
   handles a variable neuron count by padding + a key-padding mask. Depth and
   region embeddings give the model the anatomy it would otherwise have to
   infer, letting it learn region-specific readouts.

Architectures here are ported verbatim from the thesis analysis code — layer
sizes, activations, and initialisation are unchanged, so results reproduce
exactly.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression

# Single device for every torch model in this package.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Linear baseline
# ---------------------------------------------------------------------------
def make_logistic_regression(lr_C: float = 1.0) -> LogisticRegression:
    """
    The linear baseline decoder, configured exactly as in the thesis.

    ``class_weight='balanced'`` guards against any residual imbalance in
    trials-per-condition; ``lbfgs`` fits all 6 joint conditions in one
    multinomial softmax rather than one-vs-rest. ``C`` is the inverse
    regularisation strength — with more neurons than trials, this is the main
    knob against overfitting.

    Note: the original code passed ``multi_class='multinomial'`` explicitly.
    That argument is deprecated (removed in scikit-learn 1.7) and multinomial is
    what ``lbfgs`` resolves to anyway, so it is omitted here — the fitted model
    is identical.
    """
    return LogisticRegression(
        solver="lbfgs",
        max_iter=2000,
        class_weight="balanced",
        C=lr_C,
    )


def hidden_sizes(n_features: int, h1: int | None = None,
                 h2: int | None = None) -> tuple[int, int]:
    """
    Default MLP hidden widths, scaled to the number of input features.

    Deliberately tiny (h1 <= 32, h2 <= 16): with only ~90 pseudo-trials, a wide
    network would memorise the training set. Explicit ``h1``/``h2`` override.
    """
    h1_out = h1 if h1 is not None else max(16, min(32, n_features // 2))
    h2_out = h2 if h2 is not None else max(8, min(16, h1_out // 2))
    return h1_out, h2_out


# ---------------------------------------------------------------------------
# MLP decoders
# ---------------------------------------------------------------------------
class TasteNet(nn.Module):
    """
    2-hidden-layer MLP over epoch firing rates, one softmax over the 6 joint
    (taste x concentration) conditions.

    Dropout after each hidden layer is the main regulariser; the population is
    small and trials are few, so capacity is kept low on purpose.
    """

    def __init__(self, n_features: int, n_classes: int, h1: int, h2: int,
                 dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TasteNetTwoHeads(nn.Module):
    """
    Same trunk as ``TasteNet``, but with separate taste (3-class) and
    concentration (2-class) heads.

    Scientifically this asks whether taste identity and concentration are read
    out from a *shared* population representation: the trunk is forced to serve
    both tasks, and the loss weights them by ``taste_weight``.
    """

    def __init__(self, n_features: int, n_taste_classes: int, n_conc_classes: int,
                 h1: int, h2: int, dropout: float):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(n_features, h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.taste_head = nn.Linear(h2, n_taste_classes)
        self.conc_head = nn.Linear(h2, n_conc_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.shared(x)
        return self.taste_head(feat), self.conc_head(feat)


# ---------------------------------------------------------------------------
# Transformer decoder: one token per NEURON
# ---------------------------------------------------------------------------
class _NeuronTokenizer(nn.Module):
    """
    Turn each neuron into one transformer token: ``(B, N, T) -> (B, N, d_model)``.

    Per neuron, three sources are concatenated and projected:

    * **Firing pattern** — a shared 1-D CNN (two conv layers, then adaptive
      average pooling to ``n_pool_bins``) reads the neuron's smoothed firing-rate
      trace over the trial window. The CNN is shared across all neurons, so it
      learns a generic vocabulary of response *shapes* (onset transient, late
      ramp, suppression) rather than a per-cell template. ``n_pool_bins=1``
      collapses time entirely, reducing the token to a mean-rate code.
    * **Depth** — the unit's normalised cortical depth through a small MLP.
    * **Region** — a learned embedding of GC / S1 / outside.

    Giving the model depth and region explicitly means attention can learn
    anatomy-specific readouts instead of having to rediscover the laminar and
    areal organisation from the firing patterns alone.
    """

    def __init__(self, d_neuron: int = 32, d_depth: int = 8, d_region: int = 4,
                 d_model: int = 64, n_pool_bins: int = 4):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(n_pool_bins),
            nn.Flatten(),
            nn.Linear(32 * n_pool_bins, d_neuron), nn.ReLU(),
        )
        self.depth_mlp = nn.Sequential(
            nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, d_depth),
        )
        self.region_emb = nn.Embedding(3, d_region)   # 0=GC, 1=S1, 2=outside
        self.proj = nn.Linear(d_neuron + d_depth + d_region, d_model)

    def forward(self, rates: torch.Tensor, depths: torch.Tensor,
                regions: torch.Tensor) -> torch.Tensor:
        B, N, T = rates.shape
        r_emb = self.cnn(rates.view(B * N, 1, T)).view(B, N, -1)
        d_emb = self.depth_mlp(depths.unsqueeze(-1))
        reg_emb = self.region_emb(regions)
        return self.proj(torch.cat([r_emb, d_emb, reg_emb], dim=-1))


class TasteTransformer(nn.Module):
    """
    CNN neuron-tokenizer + transformer encoder + CLS readout.

    The sequence fed to the encoder is ``[CLS, neuron_1, ..., neuron_N]``.
    Self-attention lets every neuron token be interpreted in the context of the
    rest of the population — the natural formalisation of "population coding" —
    and the CLS token accumulates whatever the population jointly implies about
    the stimulus. Padded neuron slots (sessions differ in unit count) are
    excluded via ``key_padding_mask``, so a session with fewer units is not
    penalised by phantom zero-rate neurons.

    With ``two_heads`` the CLS vector feeds separate taste and concentration
    heads; otherwise a single head over the 6 joint conditions.
    """

    def __init__(self, d_model: int = 64, n_layers: int = 2, n_heads: int = 4,
                 d_ff: int = 128, dropout: float = 0.2,
                 d_neuron: int = 32, d_depth: int = 8, d_region: int = 4,
                 n_taste_classes: int = 3, n_conc_classes: int = 2,
                 n_joint_classes: int = 6,
                 two_heads: bool = False, taste_weight: float = 0.5,
                 n_pool_bins: int = 4):
        super().__init__()
        self.two_heads = two_heads
        self.taste_weight = taste_weight

        self.tokenizer = _NeuronTokenizer(d_neuron, d_depth, d_region, d_model,
                                          n_pool_bins=n_pool_bins)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        if two_heads:
            self.taste_head = nn.Linear(d_model, n_taste_classes)
            self.conc_head = nn.Linear(d_model, n_conc_classes)
        else:
            self.head = nn.Linear(d_model, n_joint_classes)

    def forward(self, rates: torch.Tensor, depths: torch.Tensor,
                regions: torch.Tensor, key_padding_mask: torch.Tensor | None = None):
        """
        rates   : (B, N, T) smoothed firing rates
        depths  : (B, N)    normalised cortical depth
        regions : (B, N)    region id (0=GC, 1=S1, 2=outside)
        key_padding_mask : (B, N) True where the neuron slot is padding
        """
        B = rates.shape[0]
        tokens = self.tokenizer(rates, depths, regions)       # (B, N, d_model)
        cls = self.cls_token.expand(B, -1, -1)                # (B, 1, d_model)
        x = torch.cat([cls, tokens], dim=1)                   # (B, 1+N, d_model)

        if key_padding_mask is not None:
            # The CLS token is never masked.
            cls_mask = torch.zeros(B, 1, dtype=torch.bool, device=rates.device)
            full_mask = torch.cat([cls_mask, key_padding_mask], dim=1)
        else:
            full_mask = None

        out = self.transformer(x, src_key_padding_mask=full_mask)
        cls_out = out[:, 0, :]                                # (B, d_model)

        if self.two_heads:
            return self.taste_head(cls_out), self.conc_head(cls_out)
        return self.head(cls_out)
