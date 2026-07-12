# Bitter taste coding in rat gustatory cortex

### Concentration is robustly encoded; identity is not

**MSc thesis — Neuroscience, Tel Aviv University**

Neuropixels recordings from rat gustatory cortex (GC) and somatosensory cortex (S1)
during delivery of three bitter tastants at two concentrations. The question:
**does the cortical population encode bitter taste *identity*, or only *intensity*?**

Three methodologically independent approaches — a **linear decoder**, a **transformer
decoder**, and a **generative hidden Markov model** — converge on the same answer.
The population tells you *how bitter* a stimulus is with near-perfect reliability
(81–95% accuracy), but it carries **little decodable information about *which* bitter
compound** was delivered (at or near chance). Critically, the transformer's **taste-head
training cross-entropy never fell below `ln(3)`** — the model could not fit taste identity
*even on the data it was trained on*. The signal is genuinely weak in the data; this is
not a modelling failure.

---

## Contents

- [Background](#background)
- [Experiment](#experiment)
- [Methods](#methods)
- [Results](#results)
- [Methodological rigor](#methodological-rigor)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Data availability](#data-availability)
- [References](#references)

---

## Background

**Gustatory cortex** is the primary cortical taste area. Decades of work from the
Katz lab established that GC responses are not static tuning curves but **temporally
structured sequences**. A single GC neuron's response to a taste unfolds through
successive coding epochs (Katz et al. 2001; Jones et al. 2007):

| Epoch | ~Timing | What it carries |
|---|---|---|
| **Early** | 0 – 0.25 s | Somatosensory / detection — *something* is in the mouth |
| **Middle** | 0.25 – 0.80 s | Chemosensory **identity** — *what* the stimulus is |
| **Late** | 0.80 – 1.50 s | **Palatability** — whether it is worth swallowing |

Crucially, these epochs are not smooth ramps. At the level of the **population on
single trials**, activity jumps abruptly between quasi-stable states, and the
*timing* of those jumps varies substantially from trial to trial (Jones et al. 2007;
Moran & Katz 2014; Sadacca et al. 2016). Trial-averaging smears this structure away —
which is precisely why a **hidden Markov model**, which infers state transitions on
each trial independently, is the right tool.

**Why bitter specifically?** Bitter compounds are aversive and behaviourally
interchangeable — a rat rejects quinine and denatonium alike. This sets up a sharp
question: does GC bother to represent *which* bitter compound is present, or does it
collapse them into a single "aversive, and this intense" signal? Bitter taste is
therefore an unusually clean test case for separating **identity** coding from
**intensity** coding — they can be manipulated independently and the behavioural
readout does not confound them.

---

## Experiment

|  |  |
|---|---|
| **Recording** | Neuropixels, rat gustatory cortex (GC) + somatosensory cortex (S1) |
| **Tastants** | Quinine, denatonium, propofol |
| **Concentrations** | Low, high |
| **Conditions** | 3 tastants × 2 concentrations = **6** |
| **Trials** | 15 per condition |
| **Sessions** | 10, across 3 rats |
| **Spike sorting** | Kilosort4, manual curation in Phy |
| **Unit inclusion** | `good` (curated) **∩** ZETA-responsive (Montijn et al. 2021) |
| **Region assignment** | Cortical depth along the probe shank (per-rat boundaries) |

The **ZETA test** is a parameter-free test for time-locked modulation. It is used
deliberately in place of a binned t-test: choosing a response window by eye and then
testing within that window inflates false positives. ZETA requires no such choice.

---

## Methods

![Analysis pipeline](docs/figures/pipeline.png)

### 1. Population decoding — *is the information linearly readable?*

Responsive neurons are pooled across sessions into a **pseudo-population** (only
~10–30 responsive units are recorded per session — too few to decode from alone).
Features are each neuron's mean firing rate per epoch, **z-scored to its own
pre-stimulus baseline** (−0.5 – 0 s), so that high-firing cells do not dominate.

Three classifiers, deliberately spanning a wide capacity range:

- **Multinomial logistic regression** *(primary)* — linear, interpretable, hard to overfit
- **MLP** — two hidden layers, dropout
- **Transformer** — each **neuron is a token**: its firing pattern is embedded by a
  1D CNN, then summed with **depth** and **region** embeddings. A **CLS token**
  aggregates across the population via self-attention. This architecture is
  permutation-equivariant over neurons, which is the correct inductive bias for a
  population with no canonical ordering.

The point of the range is diagnostic: **if a 4-layer transformer with attention
cannot find taste identity where logistic regression cannot, the information is not
there to be found.**

### 2. Hidden Markov model — *how do the dynamics unfold on single trials?*

A **structured feed-forward Poisson HMM**, following Moran & Katz 2014 and
Sadacca et al. 2016. Spike counts in **10 ms bins** over **−0.2 – 2.5 s**. The window
starts *before* stimulus onset on purpose: the baseline states can only be estimated
from pre-stimulus activity.

The state space is not free — it is **architecturally constrained** to encode the
hypothesis:

![Structured feed-forward Poisson HMM](docs/figures/hmm_architecture.png)

Fully-interconnected **baseline states** (pre-stimulus, shared across conditions) feed
forward into **one driven chain per condition** (early → middle → late). The **late
state is an absorbing sink** — once the population commits to the late state it stays
there, which is what makes the transition *time* a well-defined, decodable quantity.

The mask is enforced **through EM**, not merely at initialisation: `src/hmm/models.py`
subclasses `hmmlearn.PoissonHMM` and overrides `_do_mstep()` to **re-impose the mask
after every Baum–Welch update**. Without this, EM leaks probability mass back into the
forbidden transitions within a few iterations and the architecture silently dissolves.
A runtime assertion verifies that the off-mask transition mass stays at zero.

Fit by multi-restart Baum–Welch; states decoded per trial by Viterbi. Also supports a
free-K mode with AIC/BIC model selection and a categorical single-spike emission
(Sadacca-style), used as robustness checks.

### 3. Spike-train distance + topology

An assumption-light cross-check that does not involve a classifier at all.
**Victor–Purpura distance** — a spike-train metric whose cost parameter `q`
interpolates between pure rate coding (`q = 0`) and precise spike timing (large `q`) —
gives a 6 × 6 condition distance matrix, summarised by a **separation index** for taste
and for concentration against a trial-shuffled null. Persistent homology (`ripser`)
characterises the topology of the resulting structure.

### 4. PSTH / raster visualisation

Per-unit rasters and PSTHs for `good ∩ responsive` neurons, plotted both **grouped by
condition** and in **chronological delivery order** — the latter exposes within-session
adaptation that condition-grouped plots hide.

---

## Results

### Decoding (logistic regression, pooled pseudo-population, late epoch 0.8–1.5 s)

5-fold CV × 20 repeats = **100 folds**; **100 permutations** for the null.
Mean ± SD across folds.

| Region | Taste identity | *(null)* | Concentration | *(null)* |
|---|---|---|---|---|
| **GC** (n = 87) | **44.5 ± 10.8%** | 33.4 ± 4.8% | **94.6 ± 4.5%** | 49.1 ± 4.8% |
| **S1** (n = 204) | 36.1 ± 9.1% | 34.3 ± 4.4% | **96.8 ± 3.5%** | 50.5 ± 4.9% |
| **Combined** (n = 285) | 38.5 ± 9.1% | 34.3 ± 4.6% | **98.2 ± 3.2%** | 50.6 ± 4.5% |

> Chance: taste **33.3%**, concentration **50%**.
> GC taste sits ~**+2.3 SD** above its permutation null — statistically significant,
> but a 44.5% 3-way classification is a *weak* effect. Concentration is far above null
> everywhere, in both regions.

### The same conclusion from every model class (GC, taste identity, chance 33.3%)

| Model | Taste | Note |
|---|---|---|
| Logistic regression | **44.5%** | primary |
| LR + within-fold ANOVA selection | 37.6% | ~10 neurons selected per fold |
| MLP | 33 – 44% | persistent overfitting |
| Transformer *(per-session)* | 33.3% | = chance; concentration 75.8% |
| Transformer-encoder → LR | 30.1% | concentration **90.8%** |

> **The decisive observation:** the transformer's **taste-head training cross-entropy
> never fell below `ln(3)` = 1.0986** — the chance cross-entropy for 3 classes. It could
> not fit taste identity *even on the data it was trained on*. A model with this much
> capacity failing to memorise its own training set is strong evidence that the label
> carries no learnable structure. **The signal is absent from the data, not missed by
> the model.**
>
> This is measured on the **taste head specifically**, not the combined two-head
> objective. The combined loss is `w·L_taste + (1−w)·L_conc`, and since concentration
> fits easily it drags the combined figure below `ln(3)` even when the taste term is
> pinned at chance — so comparing *that* to `ln(3)` would be meaningless. The decoder
> writes `epoch_losses.csv` with `train_taste_loss` and `train_conc_loss` as separate
> columns, and `summary.csv` records `min_train_taste_loss` against
> `chance_cross_entropy`.

### HMM (structured feed-forward Poisson HMM, GC, 6 sessions, 5-fold CV, 540 held-out trials)

| Target | Accuracy | Chance |
|---|---|---|
| **Concentration** | **81.5%** | 50% |
| Condition (6-way) | 27.2% | 16.7% |
| **Taste identity** | **33.3%** | 33.3% |

Decoded generatively and **leak-free** (see below) — each held-out trial is scored
against all 6 restricted single-condition models and assigned by argmax likelihood.

**Dynamics.** The population progresses through ordered early → late states, with
**large trial-to-trial variability in transition timing** — the single-trial signature
described by the Katz lab, and invisible to trial-averaging.

**Late-state onset does not differ by tastant:** Kruskal–Wallis *H* = 1.62, *p* = 0.45.
Not only is identity undecodable from the *rates* — it is absent from the *timing* too.

Robust across 2 vs 3 epochs and 3 vs 5 baseline states.

### Headline

> Three independent methods — a **linear decoder**, a **deep transformer**, and a
> **generative HMM** — converge on the same conclusion: **gustatory cortex robustly
> encodes bitter concentration (81–95%) but carries little decodable bitter-identity
> information (at or near chance).**

---

## Methodological rigor

Negative results are only worth anything if the analysis is airtight. Three specific
failure modes were designed against, explicitly:

### 1. Feature selection inside the fold — no circular analysis

Selecting neurons by an ANOVA run on the **full dataset** and then decoding from those
neurons is **double-dipping**: the selection has already seen the test labels, and
accuracy is inflated — sometimes far above chance on pure noise. This is the error
anatomised by **Kriegeskorte et al. (2009)**.

In `src/decoding/anova_select.py`, the two-way ANOVA is refit **inside every training
fold**, on training trials only. The held-out trials are never seen by the selector.
Accuracy drops when you do it correctly (44.5% → 37.6%) — which is exactly the point.

### 2. Leak-free generative HMM decoding

The naive way to decode a condition from a per-condition HMM is to fit the model on all
trials and ask which chain the trial's Viterbi path visits. That is **circular** — the
trial helped fit its own chain.

Instead (`src/hmm/decoding.py`):

1. Parameters are fit on **80% of trials** (5-fold CV).
2. For each **held-out** trial, six **restricted single-condition models** are built
   from the *frozen* fit — each one containing only the baseline states plus **one**
   condition's chain.
3. The trial is scored under all six and assigned by **argmax likelihood**.

The trial is **never routed to its own chain**. Both state timing *and* condition
prediction are evaluated on held-out trials only.

### 3. Permutation nulls throughout

Every reported accuracy is accompanied by a null distribution built by shuffling the
labels and re-running the **entire pipeline** — including feature selection and scaling —
100 times. Chance level is *measured*, not assumed. This matters: the empirical null for
GC concentration sits at 49.1%, not exactly 50%, and the null for taste at 33.4–34.3%,
not exactly 33.3%.

### Also

- `StandardScaler` is fit on **training folds only**, never on the full matrix.
- Stratified folds preserve condition balance.
- The HMM transition mask is **re-imposed after every EM step** and verified at runtime —
  structural zeros stay zero.
- The pseudo-population's cost is stated plainly: it destroys cross-neuron noise
  correlations, so these accuracies measure *available* information, not what a
  downstream neuron reading one simultaneous population could extract.

---

## Repository structure

```
src/
├── common/                     Shared foundation — all analyses see identical inputs
│   ├── io.py                   Session discovery, Kilosort/Phy loading, NIDQ event times
│   ├── units.py                good ∩ ZETA-responsive selection; depth → GC/S1 assignment
│   └── trials.py               Epoch features, baseline z-scoring, pseudo-population matrix
│
├── preprocessing/
│   └── run_rat_pipeline.py     Raw → responsive units. ZETA test (+ MaxStat alternative),
│                               baseline stability, per-session unit tables. YAML-driven.
│
├── decoding/
│   ├── models.py               Logistic regression · MLP · Transformer (neuron-as-token,
│   │                           1D-CNN embedding, depth/region embeddings, CLS aggregation)
│   ├── cv.py                   5×20 stratified CV, train-only scaling, permutation nulls
│   ├── anova_select.py         Within-fold ANOVA selection — the anti-circularity variant
│   ├── decode_population.py    ▶ CLI entry point
│   └── decode_anova_lr.py      ▶ CLI entry point (ANOVA-selection variant)
│
├── hmm/
│   ├── structure.py            State layout + transition mask (baseline → per-condition
│   │                           feed-forward chains, absorbing late state)
│   ├── models.py               Masked PoissonHMM: _do_mstep() re-imposes the mask every
│   │                           EM iteration. Categorical (Sadacca) emission also provided.
│   ├── fitting.py              Multi-restart Baum–Welch; free-K mode with AIC/BIC
│   ├── decoding.py             Leak-free generative decoding (restricted models, argmax LL)
│   └── hmm_taste_states.py     ▶ CLI entry point
│
├── spike_distance/
│   ├── vp_tda.py               Victor–Purpura metric + persistent homology
│   ├── run_vp_distances.py     ▶ CLI: 6×6 distance matrices, separation index, shuffle null
│   └── plot_separation_index.py  ▶ CLI: cross-session/cross-rat SI summary
│
└── visualization/
    └── plot_psth_raster.py     ▶ CLI: per-unit rasters + PSTHs, by condition and by
                                delivery order (reveals within-session adaptation)

configs/example_rat.yaml        Sanitized config template — set your own paths and depths
docs/methods.md                 Extended methods
```

---

## Installation

```bash
git clone https://github.com/orenmazon/bitter-taste-cortical-coding.git
cd bitter-taste-cortical-coding

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

Python ≥ 3.10.

> **`hmmlearn` is pinned to 0.3.3 deliberately.** `src/hmm/models.py` subclasses
> `PoissonHMM` and overrides the private `_do_mstep()`. Upgrading may silently break the
> transition mask — if you bump it, re-run the mask assertion.

A CUDA GPU is optional; the MLP and transformer fall back to CPU.

---

## Usage

All paths below are **placeholders** — substitute your own. No real paths, rat
identifiers, or data are contained in this repository.

### 1. Preprocessing — raw recordings → responsive units

```bash
# Copy the template and fill in your paths, depth ranges, and digital-line mapping
cp configs/example_rat.yaml configs/my_rat.yaml

python -m src.preprocessing.run_rat_pipeline --config configs/my_rat.yaml
```

### 2. Population decoding

```bash
# Primary result: logistic regression, GC, late epoch, pooled pseudo-population
python -m src.decoding.decode_population \
    --rat_dirs   /path/to/data/rat1 /path/to/data/rat2 /path/to/data/rat3 \
    --rat_names  rat1 rat2 rat3 \
    --gc_ranges  900,2200 580,1600 870,1280 \
    --s1_ranges  2200,3840 1600,3840 1280,3840 \
    --region     gc \
    --epoch      late \
    --decoder    lr \
    --n_splits   5 --n_repeats 20 --n_perm 100 \
    --out_folder /path/to/output/decode_gc_late
```

```bash
# Transformer decoder (neuron-as-token)
python -m src.decoding.decode_population \
    --rat_dirs /path/to/data/rat1 --rat_names rat1 \
    --gc_ranges 900,2200 --s1_ranges 2200,3840 \
    --region gc --epoch late --decoder transformer \
    --out_folder /path/to/output/decode_gc_transformer
```

```bash
# Per-session decoding (no pseudo-population): one decoder per session, on that
# session's simultaneously recorded neurons only. Reproduces the per-session
# transformer row of the results table.
python -m src.decoding.decode_population \
    --rat_dirs /path/to/data/rat1 --rat_names rat1 \
    --gc_ranges 900,2200 --s1_ranges 2200,3840 \
    --region gc --epoch late --decoder transformer --two_heads \
    --pooling per_session \
    --out_folder /path/to/output/decode_gc_tfm_persession
```

```bash
# The key negative control: transformer-encoder -> logistic regression.
# Logs training loss per epoch — the observation that it never falls below ln(3)
# (= 1.0986, chance cross-entropy for 3 classes) is the evidence that taste
# identity is absent from the data rather than missed by the model.
python -m src.decoding.decode_population \
    --rat_dirs /path/to/data/rat1 --rat_names rat1 \
    --gc_ranges 900,2200 --s1_ranges 2200,3840 \
    --region gc --epoch late --decoder transformer --two_heads --tfm_encode_lr \
    --out_folder /path/to/output/decode_gc_tfm_encode_lr
```

```bash
# Anti-circularity variant: ANOVA feature selection refit inside every training fold
python -m src.decoding.decode_anova_lr \
    --rat_dirs /path/to/data/rat1 --rat_names rat1 \
    --gc_ranges 900,2200 --s1_ranges 2200,3840 \
    --region gc --epoch late --anova_alpha 0.05 \
    --out_folder /path/to/output/decode_gc_anova
```

### 3. Hidden Markov model

```bash
python -m src.hmm.hmm_taste_states \
    --rat_dirs   /path/to/data/rat1 /path/to/data/rat2 /path/to/data/rat3 \
    --rat_names  rat1 rat2 rat3 \
    --gc_ranges  900,2200 580,1600 870,1280 \
    --s1_ranges  2200,3840 1600,3840 1280,3840 \
    --region     gc \
    --n_baseline_states 5 \
    --n_epochs   3 \
    --emission   poisson \
    --bin_ms     10 \
    --win_start  -0.2 --win_end 2.5 \
    --cv_folds   5 \
    --out_folder /path/to/output/hmm_gc
```

### 4. Spike-train distance

```bash
python -m src.spike_distance.run_vp_distances \
    --rat_dir  /path/to/data/rat1 --rat_name rat1 \
    --gc_range 900,2200 --s1_range 2200,3840 \
    --q_values 0,1,5,10 \
    --out_dir /path/to/output/vp_rat1
```

### 5. Rasters and PSTHs

```bash
python -m src.visualization.plot_psth_raster \
    --rat_dir /path/to/data/rat1 \
    --session rat1_d1_g0 \
    --window -0.5 2.0 --bin_ms 50 \
    --out_dir /path/to/output/psth_rat1
```

---

## Data availability

**No data is included in this repository, and none will be.** The recordings are
unpublished MSc thesis data. This repository contains **analysis code only**.

The code expects the on-disk layout documented in `src/common/io.py`. Reproducing the
figures requires the raw Neuropixels recordings, which are not public.

---

## References

- **Jones LM, Fontanini A, Sadacca BF, Miller P, Katz DB** (2007).
  Natural stimuli evoke dynamic sequences of states in sensory cortical ensembles.
  *PNAS* 104(47):18772–18777.
- **Moran A, Katz DB** (2014).
  Sensory cortical population dynamics uniquely track behavior across learning and
  extinction. *J Neurosci* 34(4):1248–1257.
- **Sadacca BF, Mukherjee N, Vladusich T, Li JX, Katz DB, Miller P** (2016).
  The behavioral relevance of cortical neural ensemble responses emerges suddenly.
  *J Neurosci* 36(3):655–669.
- **Kriegeskorte N, Simmons WK, Bellgowan PSF, Baker CI** (2009).
  Circular analysis in systems neuroscience: the dangers of double dipping.
  *Nature Neuroscience* 12(5):535–540.
- **Katz DB, Simon SA, Nicolelis MAL** (2001).
  Dynamic and multimodal responses of gustatory cortical neurons in awake rats.
  *J Neurosci* 21(12):4478–4489.
- **Montijn JS, Seignette K, Howlett MH, et al.** (2021).
  A parameter-free statistical test for neuronal responsiveness. *eLife* 10:e71969.
- **Victor JD, Purpura KP** (1996).
  Nature and precision of temporal coding in visual cortex: a metric-space analysis.
  *J Neurophysiol* 76(2):1310–1326.

---

## License

MIT — see [LICENSE](LICENSE).

## Author

**Oren Mazon** — MSc Neuroscience, Tel Aviv University
