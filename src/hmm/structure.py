"""
State-space architecture of the structured feed-forward HMM.

Scientific rationale
--------------------
Cortical taste responses are not a smooth ramp: the population jumps between
discrete, quasi-stable firing-rate states, and those states arrive in a fixed
*sequence* — an early somatosensory/detection response, a middle chemosensory
identity response, and a late palatability-related response (Katz et al. 2001;
Jones et al. 2007, PNAS 104:18772; Sadacca et al. 2016, J Neurosci 36:655).
Crucially, the *timing* of the jumps varies from trial to trial while their
*order* does not. A free (ergodic) HMM is free to ignore that order, and will
happily spend its states on nuisance structure. Moran & Katz (2014, J Neurosci
34:1248) therefore constrain the transition matrix so that the model can only
express the sequence the biology is claimed to have.

This module defines that constraint. It contains no fitting code — only the
layout of the states and the boolean masks of *allowed* transitions. Everything
downstream (``fitting.py``, ``decoding.py``) consumes those masks.

Architecture
------------
Two topologies are provided; both share the same three ideas.

1. ``structured_*`` — ONE pooled model per session, all conditions together::

       n_baseline fully-interconnected baseline states
                 |          (baseline -> any baseline, freely)
                 |
                 +--> cond_0 early --> [middle] --> late  (sink)
                 +--> cond_1 early --> [middle] --> late  (sink)
                 ...
                 +--> cond_C early --> [middle] --> late  (sink)

2. ``chain_*`` — a SEPARATE model per condition, fit on that condition's trials
   only (the Sadacca et al. 2016 per-tastant design): the same baseline block
   plus a single driven chain, with nothing shared across conditions.

The three load-bearing properties, in both topologies:

* **Baseline block is fully interconnected.** Pre-stimulus / undriven activity
  is *not* assumed to be a single state — several interchangeable baseline
  states can be visited in any order. Every trial starts here (``startprob`` is
  baseline-only and is held fixed during EM), so the model cannot "start"
  already inside a taste response.

* **The driven chain is strictly feed-forward.** From an epoch state the only
  legal moves are the self-loop (stay: this is what makes states quasi-stable
  and dwell times long) and one step to the *next* epoch. There is no route
  back to an earlier epoch and no route back to baseline. The sequence
  early -> [middle ->] late is thus imposed by construction, not hoped for.

* **The late state is an ABSORBING SINK.** ``mask[late, late] = 1`` and nothing
  else in that row. Once the population enters the late/palatability state
  within the analysis window it stays there. This is what makes the late-state
  *onset* a well-defined, single-valued, per-trial quantity — the read-out the
  whole analysis rests on.

* **ALL cross-condition transitions are masked to zero.** A state in taste *c*'s
  chain can never reach a state in taste *c'*'s chain, and a baseline state can
  only enter a chain at its *early* state. The chains are parallel, disjoint
  hypotheses about what the trial was. This is exactly what licenses the
  generative decoding in ``decoding.py``: scoring a held-out trial under one
  condition's restricted sub-model is a genuine likelihood for "this trial was
  that taste", because no probability mass can leak in from another taste's
  chain.

The masks are enforced *throughout* Baum-Welch, not merely at initialisation —
see the re-masking M-step in ``models.py``.
"""

from __future__ import annotations

import numpy as np

# State roles, used to colour epoch-coded rasters and to group analyses.
ROLE_BASELINE, ROLE_EARLY, ROLE_MIDDLE, ROLE_LATE = 0, 1, 2, 3

# Windows (s, relative to stimulus onset) used ONLY to initialise each driven
# state's firing-rate vector. They are the canonical taste-coding epochs
# (Katz et al. 2001; Jones et al. 2007; Sadacca et al. 2016). They are *not* a
# constraint: EM is free to move the states in time. They only give each chain
# state a sensible, distinct starting rate vector so restarts do not collapse.
INIT_EARLY_WIN = (0.0, 0.25)
INIT_MIDDLE_WIN = (0.25, 0.80)
INIT_LATE_WIN = (0.80, 1.50)

_NAME_TO_ROLE = {"early": ROLE_EARLY, "middle": ROLE_MIDDLE, "late": ROLE_LATE}


def chain_epoch_names(n_epochs: int) -> list[str]:
    """Epoch labels of a driven chain: 3 -> early/middle/late, 2 -> early/late."""
    if n_epochs == 3:
        return ["early", "middle", "late"]
    if n_epochs == 2:
        return ["early", "late"]
    raise ValueError(f"--n_epochs must be 2 or 3, got {n_epochs}")


def chain_init_windows(n_epochs: int) -> list[tuple[float, float]]:
    """
    Rate-initialisation window per chain epoch.

    3 epochs: early 0-0.25 / middle 0.25-0.80 / late 0.80-1.50 s.
    2 epochs (the exact Sadacca / Moran & Katz split): early 0-0.80 /
    late 0.80-1.50 s — 'early' is widened to span the whole pre-late period so
    that no part of the response is left uninitialised.
    """
    if n_epochs == 3:
        return [INIT_EARLY_WIN, INIT_MIDDLE_WIN, INIT_LATE_WIN]
    return [(INIT_EARLY_WIN[0], INIT_MIDDLE_WIN[1]), INIT_LATE_WIN]


# ---------------------------------------------------------------------------
# Pooled model: baseline block + one feed-forward chain per condition
# ---------------------------------------------------------------------------
def structured_state_layout(n_baseline: int, n_conditions: int, n_epochs: int
                            ) -> tuple[int, list[int], list[list[int]]]:
    """
    Index layout of the pooled model.

    States are ordered ``[baseline_0 .. baseline_{B-1}]`` followed by each
    condition's chain in condition order.

    Returns
    -------
    (n_states, baseline_indices, chains) where ``chains[c]`` lists condition
    ``c``'s driven state indices in temporal order (early .. late).
    """
    base = list(range(n_baseline))
    chains = [[n_baseline + n_epochs * c + k for k in range(n_epochs)]
              for c in range(n_conditions)]
    n_states = n_baseline + n_epochs * n_conditions
    return n_states, base, chains


def structured_transition_mask(n_baseline: int, n_conditions: int,
                               n_epochs: int) -> np.ndarray:
    """
    Allowed-transition mask of the pooled model, ``(n_states, n_states)``, 1 = allowed.

    Allowed: baseline -> any baseline; baseline -> any condition's EARLY state;
    epoch -> itself; epoch -> the next epoch of the SAME condition.
    Everything else — including every cross-condition transition, every step
    backwards, and every route out of the late state — is 0.
    """
    n_states, base, chains = structured_state_layout(
        n_baseline, n_conditions, n_epochs)
    mask = np.zeros((n_states, n_states))
    for i in base:
        for j in base:
            mask[i, j] = 1.0                 # baseline -> baseline (fully connected)
        for chain in chains:
            mask[i, chain[0]] = 1.0          # baseline -> each condition's early
    for chain in chains:
        for k, s in enumerate(chain):
            mask[s, s] = 1.0                 # self-loop (quasi-stable dwell)
            if k < len(chain) - 1:
                mask[s, chain[k + 1]] = 1.0  # feed forward to the next epoch
            # last chain state: self only -> ABSORBING SINK
    return mask


def role_of_state_array(n_baseline: int, n_conditions: int,
                        n_epochs: int) -> np.ndarray:
    """Map every pooled-model state index to its role (baseline/early/middle/late)."""
    n_states, _, chains = structured_state_layout(
        n_baseline, n_conditions, n_epochs)
    roles = np.full(n_states, ROLE_BASELINE, dtype=int)
    names = chain_epoch_names(n_epochs)
    for chain in chains:
        for s, nm in zip(chain, names):
            roles[s] = _NAME_TO_ROLE[nm]
    return roles


# ---------------------------------------------------------------------------
# Per-condition model: baseline block + a single feed-forward chain
# ---------------------------------------------------------------------------
def chain_state_layout(n_baseline: int, n_epochs: int
                       ) -> tuple[int, list[int], list[int]]:
    """
    Index layout of one condition's model: baseline block, then its chain.

    Returns ``(n_states, baseline_indices, chain_indices)`` with the chain in
    temporal order (early .. late).
    """
    base = list(range(n_baseline))
    chain = [n_baseline + k for k in range(n_epochs)]
    return n_baseline + n_epochs, base, chain


def chain_transition_mask(n_baseline: int, n_epochs: int) -> np.ndarray:
    """
    Allowed-transition mask of one condition's model, 1 = allowed.

    Same rules as the pooled mask with a single chain: baseline is fully
    interconnected and feeds forward into ``early``; epochs self-loop or advance
    one step; the late state is an absorbing sink.
    """
    n_states, base, chain = chain_state_layout(n_baseline, n_epochs)
    mask = np.zeros((n_states, n_states))
    for i in base:
        for j in base:
            mask[i, j] = 1.0                 # baseline -> baseline (fully connected)
        mask[i, chain[0]] = 1.0              # baseline -> early
    for k, s in enumerate(chain):
        mask[s, s] = 1.0                     # self-loop
        if k < len(chain) - 1:
            mask[s, chain[k + 1]] = 1.0      # feed forward
        # last chain state: self only -> ABSORBING SINK
    return mask


def chain_role_array(n_baseline: int, n_epochs: int) -> np.ndarray:
    """Map every state of one condition's model to its role."""
    n_states, _, chain = chain_state_layout(n_baseline, n_epochs)
    roles = np.full(n_states, ROLE_BASELINE, dtype=int)
    for s, nm in zip(chain, chain_epoch_names(n_epochs)):
        roles[s] = _NAME_TO_ROLE[nm]
    return roles
