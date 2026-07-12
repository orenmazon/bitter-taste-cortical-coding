# Extended methods

Supplementary detail to the [README](../README.md). Covers the choices that are easy to
get wrong and the reasoning behind them.

---

## 1. Unit inclusion

Units enter analysis only if they are **`good` ∩ ZETA-responsive**.

**Why ZETA and not a binned t-test.** The obvious approach — bin spikes into a response
window, compare to baseline with a t-test — requires choosing the window. Cortical taste
responses have heterogeneous latencies, so any fixed window is wrong for some neurons.
Choosing the window *per neuron*, by looking at the response, is circular. The ZETA test
(Montijn et al. 2021) sidesteps this: it operates on the cumulative spike-time
distribution and requires no binning and no window at all.

**Region assignment.** Units are assigned to GC or S1 by depth along the probe shank. The
boundaries are per-rat — they depend on the actual insertion, not on a canonical atlas —
and are supplied as CLI arguments (`--gc_ranges`, `--s1_ranges`). Units outside both
ranges are dropped. If a unit falls in both (overlapping ranges), it is kept in both and
this should be rare; if it is not rare, the boundaries need re-checking.

---

## 2. Feature construction

### Epoch windows

| Epoch | Window | Interpretation (Katz et al. 2001; Jones et al. 2007) |
|---|---|---|
| early | 0.00 – 0.25 s | somatosensory / detection |
| middle | 0.25 – 0.80 s | chemosensory identity |
| late | 0.80 – 1.50 s | palatability |
| full | 0.00 – 2.00 s | pooled, used as a control |

`full` overlaps the other three and is therefore *excluded* from the multi-epoch feature
vector — including it would duplicate signal and inflate the feature count without adding
information.

### Baseline z-scoring

Each neuron's epoch rate is z-scored against **its own** pre-stimulus baseline
(−0.5 – 0 s), with baseline mean and SD computed **across all trials of all conditions**.

Using a *condition-specific* baseline would be a mistake: it would absorb part of the
very between-condition difference the decoder is meant to detect, and would bias accuracy
downward in a way that varies with the effect size.

Neurons silent during baseline (SD = 0) are mean-centred rather than divided by zero.

### Pseudo-population

Only ~10–30 responsive units are recorded per session — far too few. Because the 6
conditions are identical across sessions, trial *i* of condition *c* is formed by
concatenating trial *i* of condition *c* from every session. Sessions contribute equally:
`min(n_trials)` across sessions is taken per condition.

**The cost, stated plainly.** This destroys genuine noise correlations between neurons
recorded in different sessions. Reported accuracies therefore measure the information
*available* in the population, not what a downstream neuron reading a single
simultaneously-recorded population could actually extract. Pseudo-population decoding can
be optimistic when noise correlations are information-limiting. This does not threaten the
*negative* result on taste identity — if anything it makes the failure to decode identity
more striking, since the analysis is if anything biased toward finding structure.

---

## 3. Decoding

### Cross-validation

`RepeatedStratifiedKFold`, 5 splits × 20 repeats = **100 folds**. Stratification preserves
condition balance in every fold, which matters here because the 6 conditions are balanced
by design and an unstratified split could break that.

### Scaling

`StandardScaler` is fit on the **training fold only** and applied to the held-out fold.
Fitting the scaler on the full matrix leaks the test set's mean and variance into
training. The effect is usually small, but it is free to avoid.

### Permutation null

Labels are shuffled and the **entire pipeline** re-run — including feature selection and
scaling — 100 times. Chance is *measured*, not assumed.

This is not a formality. The empirical nulls do not sit exactly at the analytic chance
level: GC concentration nulls at 49.1% (not 50.0%), taste nulls at 33.4 – 34.3% (not
33.3%). With finite trials and a stratified CV scheme, the analytic chance level is not
quite right, and comparing against it rather than against the measured null would be
slightly wrong.

### Within-fold ANOVA selection — the anti-circularity variant

The tempting analysis: run a 2-way ANOVA (taste × concentration) over all trials, keep the
significant neurons, decode from them. This is **double dipping** (Kriegeskorte et al.
2009). The selection step has already seen the labels of the trials you will test on, so
the "selected" neurons are partly selected *for* their ability to separate the test set.
On pure noise this procedure can produce accuracies far above chance.

The correct version, implemented in `src/decoding/anova_select.py`: the ANOVA is refit
**inside each training fold**, using training trials only. The held-out trials are never
seen by the selector.

The result is instructive: GC taste accuracy drops from **44.5% → 37.6%** when selection
is done correctly. That ~7-point gap *is* the selection bias. Reporting the 44.5% number
from a full-dataset selection would have been a real, publishable-looking error.

### Transformer architecture

Each **neuron is a token**:

1. Its binned firing pattern → 1D CNN (Conv1d 1→16→32, kernel 5) → per-neuron embedding
2. Add a **depth embedding** and a **region embedding** (GC / S1 / unassigned)
3. Prepend a learned **CLS token**
4. `TransformerEncoder` self-attention over the neuron tokens
5. Classify from the CLS output

This is permutation-equivariant over neurons — the correct inductive bias, since a
population has no canonical neuron ordering. The depth/region embeddings are the only
thing that breaks the symmetry, and they do so with anatomically meaningful information.

**Why include it at all.** Not because a transformer was expected to work on ~15 trials
per condition — it plainly cannot. It is a **capacity control**: if a model with
self-attention and millions of parameters cannot fit taste identity *even on the training
set*, the failure of logistic regression cannot be blamed on linearity. The observation
that the transformer's training loss never fell below `ln(3)` (= chance cross-entropy for
3 classes) is the single most informative negative result in this thesis.

---

## 4. Hidden Markov model

### Why an HMM

Trial-averaged PSTHs suggest smooth ramps. But Jones et al. (2007) showed that on
*single trials* the population jumps abruptly between quasi-stable states, and that the
jump *times* vary from trial to trial. Averaging over trials smears these jumps into
apparent ramps — the smoothness is an artefact of averaging.

An HMM infers the state sequence on each trial independently, so it recovers the jumps
and their timing.

### The structure, and why it is imposed

An unconstrained K-state HMM would be free to use any state for any condition, and would
happily fit states that mix conditions. That would not test the hypothesis. The
architecture instead *encodes* it:

- **Baseline states** (default 5), fully interconnected, shared across all conditions.
  These absorb pre-stimulus activity and the between-trial variability in it.
- **One driven chain per condition** (6 chains), strictly feed-forward:
  early → middle → late (or early → late for the 2-epoch variant).
- **The late state is an absorbing sink.** Once entered, it is never left. This makes
  "the time of the transition into the late state" a well-defined scalar per trial —
  the quantity Katz-lab work identifies as behaviourally relevant.
- **All cross-condition transitions are masked to zero.** A trial cannot begin in
  condition 2's chain and end in condition 5's.

### Keeping the mask through EM — the part that is easy to get wrong

Initialising the transition matrix with structural zeros is **not enough**. Baum–Welch's
M-step re-estimates transitions from the expected sufficient statistics, and floating-point
mass leaks back into the forbidden entries within a few iterations. After 100 EM
iterations the architecture has quietly dissolved and you are fitting an unconstrained HMM
while believing you are not.

`src/hmm/models.py` subclasses `hmmlearn.hmm.PoissonHMM` and overrides `_do_mstep()` to
**re-apply the mask and renormalise after every EM update**. A runtime assertion checks
that the off-mask transition mass stays at zero:

```python
leak = float((model.transmat_ * (1.0 - mask)).max())
assert leak == 0.0, f"transition mask leaked: {leak}"
```

`hmmlearn` is pinned to **0.3.3** because `_do_mstep` is a private API.

### Leak-free generative decoding — the part that is easiest to get wrong

The naive decode: fit the model on all trials, run Viterbi on a trial, see which
condition's chain it visits, call that the prediction. **This is circular.** That trial
contributed to fitting the very chain it is now being assigned to.

The correct procedure (`src/hmm/decoding.py`):

1. **Fit** on 80% of trials (5-fold CV). Freeze the parameters.
2. For each **held-out** trial, build **six restricted single-condition models** from the
   frozen fit. Restricted model *c* contains the baseline states plus **only** condition
   *c*'s chain.
3. Score the trial's likelihood under all six: `lls = [restricted[c].score(X) for c in range(6)]`
4. Predict `argmax(lls)`.

The trial is never routed to its own chain, and it never contributed to the parameters it
is scored against. Both **state timing** and **condition prediction** are evaluated on
held-out trials only.

This is a genuinely generative decode — no discriminative classifier is trained on top of
the HMM — which is why it is a methodologically independent line of evidence rather than a
restatement of the logistic regression.

### Robustness

Results hold across:
- 2-epoch (early → late) vs 3-epoch (early → middle → late) chains
- 3 vs 5 baseline states
- Poisson rate-vector vs categorical single-spike (Sadacca et al. 2016) emissions
- free-K mode with AIC/BIC model selection

---

## 5. Victor–Purpura distance + TDA

An assumption-light cross-check with no classifier anywhere in it.

The **Victor–Purpura distance** (Victor & Purpura 1996) is a metric on spike trains: the
minimum cost of transforming one train into another by inserting, deleting, and shifting
spikes. The cost parameter `q` sets the price of shifting a spike by one second. At
`q = 0` the metric is pure spike-count distance (rate coding); as `q` grows, precise spike
*timing* dominates. Sweeping `q` therefore asks *at what timescale*, if any, the conditions
separate.

From the 6 × 6 condition distance matrix a **separation index** is computed for taste and
for concentration, compared against a trial-shuffled null. Persistent homology (`ripser`)
summarises the topological structure of the distance matrix.

---

## References

See the [README reference list](../README.md#references).
