"""
HMM backends: the masked (structure-preserving) Poisson HMM, the Sadacca
single-spike categorical HMM, and a self-contained numpy/scipy fallback.

Scientific rationale
--------------------
``structure.py`` says which transitions the model is *allowed* to make. This
module is what makes that constraint survive the fitting.

**The masked M-step — the core methodological contribution.**
Baum-Welch re-estimates the transition matrix from expected transition counts.
Those counts are strictly positive for every pair of states (the forward-backward
smoother assigns non-zero posterior mass almost everywhere), so a *standard* EM
update immediately fills in the zeros we so carefully placed: after one iteration
the model can step backwards from late to early, wander from one taste's chain
into another's, and escape the absorbing sink. The feed-forward architecture
would exist only in the initialisation and would be gone by convergence — and
worse, it would fail silently, because the log-likelihood happily improves.

``masked_poisson_hmm_cls()`` returns a subclass of ``hmmlearn.hmm.PoissonHMM``
whose ``_do_mstep()`` calls the parent update and then **re-applies the mask and
renormalises each row**, on *every* EM iteration:

    A = transmat_ * mask ;  A /= A.sum(axis=1, keepdims=True)

so the structural zeros stay exactly zero from initialisation through to
convergence. This is a projected/constrained EM: the M-step maximises the
expected complete-data log-likelihood over the *constrained* simplex of allowed
rows rather than the full one. The initial-state distribution is likewise held
fixed (``params="tl"`` at fit time excludes 's'), pinning every trial's start to
the baseline block.

Callers verify the invariant empirically rather than trusting it — see the leak
check ``(transmat_ * (1 - mask)).max()`` in ``decoding.py``, which must be ~0.

**Emission models.**
* *Poisson* (used by the structured models, following Moran & Katz 2014,
  J Neurosci 34:1248): each state is a vector of per-neuron firing rates and
  each bin's spike counts are conditionally independent Poisson draws.
* *Categorical single-spike* (Sadacca et al. 2016, J Neurosci 36:655): with 10 ms
  bins spikes are so sparse that each bin can be reduced to ONE symbol from an
  alphabet of size S = M + 1 (0 = no neuron spiked; i = neuron i spiked, chosen
  at random if several did). Used by the free-K model-selection path.

**Backends.** hmmlearn is the reference implementation and is required for the
categorical and structured models. For the free-K Poisson model a self-contained
numpy/scipy Baum-Welch / forward-backward / Viterbi implementation is kept as a
fallback so the analysis runs without hmmlearn; it is exercised against the same
API. In every backend trials are passed as separate sequences (hmmlearn: one
concatenated array plus a ``lengths`` vector), so the Markov chain is never
propagated across a trial boundary.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.special import gammaln, logsumexp
from sklearn.cluster import KMeans

log = logging.getLogger("bitter")

_EPS = 1e-8


# ---------------------------------------------------------------------------
# The masked (structure-preserving) Poisson HMM
# ---------------------------------------------------------------------------
_STRUCTURED_CLS = None


def masked_poisson_hmm_cls():
    """
    Return the ``StructuredPoissonHMM`` class (built lazily; needs hmmlearn).

    Subclasses ``hmmlearn.hmm.PoissonHMM`` and overrides ``_do_mstep`` to
    re-mask and renormalise ``transmat_`` after EVERY Baum-Welch update, so the
    structural zeros of ``structure.py`` persist through fitting instead of
    being filled in by the unconstrained M-step. Set ``model._transmask`` to the
    allowed-transition mask before calling ``fit``.
    """
    global _STRUCTURED_CLS
    if _STRUCTURED_CLS is None:
        from hmmlearn import hmm

        class StructuredPoissonHMM(hmm.PoissonHMM):
            """PoissonHMM whose transition matrix is re-masked after every M-step."""

            def _do_mstep(self, stats):
                super()._do_mstep(stats)
                # Project the freshly re-estimated rows back onto the allowed
                # (structurally non-zero) support, then renormalise.
                A = self.transmat_ * self._transmask
                rs = A.sum(axis=1, keepdims=True)
                self.transmat_ = np.divide(A, rs, out=np.zeros_like(A),
                                           where=rs > 0)

        _STRUCTURED_CLS = StructuredPoissonHMM
    return _STRUCTURED_CLS


# ---------------------------------------------------------------------------
# Free-K Poisson HMM — numpy/scipy fallback
# ---------------------------------------------------------------------------
# Notation: K states, N neurons, T bins per trial.
#   lambdas (K, N) expected spike count per bin per state
#   log_A   (K, K) log transition probabilities (row i -> col j)
#   log_pi  (K,)   log initial-state probabilities
# Poisson emission log-likelihood of an observation x (N,) under state k:
#   log P(x | k) = sum_n [ x_n log(lambda_kn) - lambda_kn - log(x_n!) ]
# The log(x!) term is constant across states (it cancels in state inference) but
# is kept so that reported and cross-validated log-likelihoods are exact.
def _poisson_log_emissions(X, log_lambdas, lambdas, gammaln_x):
    """``logB[t, k]`` = Poisson log-pmf of bin ``t`` under state ``k``. Shape (T, K)."""
    return (X @ log_lambdas.T) - lambdas.sum(axis=1)[None, :] - gammaln_x.sum(axis=1)[:, None]


def forward_backward(logB, log_pi, log_A):
    """Log-space forward-backward for one sequence -> (loglik, log_gamma, xi_sum)."""
    T, K = logB.shape
    log_alpha = np.empty((T, K))
    log_alpha[0] = log_pi + logB[0]
    for t in range(1, T):
        log_alpha[t] = logB[t] + logsumexp(log_alpha[t - 1][:, None] + log_A, axis=0)
    loglik = logsumexp(log_alpha[-1])

    log_beta = np.zeros((T, K))
    for t in range(T - 2, -1, -1):
        log_beta[t] = logsumexp(log_A + (logB[t + 1] + log_beta[t + 1])[None, :], axis=1)

    log_gamma = log_alpha + log_beta - loglik

    xi_sum = np.zeros((K, K))            # expected transition counts, summed over t
    if T > 1:
        for t in range(T - 1):
            log_xi = (log_alpha[t][:, None] + log_A
                      + (logB[t + 1] + log_beta[t + 1])[None, :] - loglik)
            xi_sum += np.exp(log_xi)
    return loglik, log_gamma, xi_sum


def viterbi(logB, log_pi, log_A):
    """Most-likely state path for one sequence. Returns an int array of shape (T,)."""
    T, K = logB.shape
    delta = np.empty((T, K))
    psi = np.zeros((T, K), dtype=int)
    delta[0] = log_pi + logB[0]
    for t in range(1, T):
        scores = delta[t - 1][:, None] + log_A          # (K_prev, K_cur)
        psi[t] = np.argmax(scores, axis=0)
        delta[t] = logB[t] + scores[psi[t], np.arange(K)]
    path = np.empty(T, dtype=int)
    path[-1] = int(np.argmax(delta[-1]))
    for t in range(T - 2, -1, -1):
        path[t] = psi[t + 1, path[t + 1]]
    return path


class NumpyPoissonHMM:
    """
    Self-contained Poisson HMM (EM + forward-backward + Viterbi), used when
    hmmlearn is unavailable.

    ``datas`` is a list of (T, N) integer count arrays, one per trial, so the
    chain is never propagated across trial boundaries.
    """

    def __init__(self, K, N, seed=0, n_restarts=3, max_iter=100, tol=1e-4):
        self.K = K
        self.N = N
        self.seed = seed
        self.n_restarts = n_restarts
        self.max_iter = max_iter
        self.tol = tol
        self.lambdas = None
        self.log_A = None
        self.log_pi = None

    def _init_params(self, datas, rng):
        """k-means starting rates + a strongly diagonal (quasi-stable) transition matrix."""
        Xall = np.vstack(datas).astype(float)
        K = self.K
        km = KMeans(n_clusters=K, n_init=5,
                    random_state=int(rng.integers(0, 2**31 - 1)))
        km.fit(Xall)
        lambdas = np.clip(km.cluster_centers_, _EPS, None)          # (K, N)
        A = np.full((K, K), 0.05 / max(K - 1, 1))
        np.fill_diagonal(A, 0.95)
        A = A / A.sum(axis=1, keepdims=True)
        pi = np.full(K, 1.0 / K)
        return lambdas, np.log(A + _EPS), np.log(pi + _EPS)

    def _em(self, datas, lambdas, log_A, log_pi):
        """One Baum-Welch run to convergence. Returns (lambdas, log_A, log_pi, ll)."""
        K, N = self.K, self.N
        gammaln_cache = [gammaln(X + 1.0) for X in datas]
        prev_ll = -np.inf
        for _ in range(self.max_iter):
            log_lambdas = np.log(lambdas + _EPS)

            pi_acc = np.zeros(K)
            A_num = np.zeros((K, K))
            gamma_for_A = np.zeros(K)        # sum of gamma over t < T-1
            lam_num = np.zeros((K, N))
            lam_den = np.zeros(K)
            total_ll = 0.0

            for X, gln in zip(datas, gammaln_cache):
                logB = _poisson_log_emissions(X, log_lambdas, lambdas, gln)
                ll, log_gamma, xi_sum = forward_backward(logB, log_pi, log_A)
                gamma = np.exp(log_gamma)             # (T, K)
                total_ll += ll
                pi_acc += gamma[0]
                A_num += xi_sum
                gamma_for_A += gamma[:-1].sum(axis=0) if len(X) > 1 else 0.0
                lam_num += gamma.T @ X
                lam_den += gamma.sum(axis=0)

            log_pi = np.log(pi_acc / pi_acc.sum() + _EPS)
            A = A_num / np.clip(gamma_for_A[:, None], _EPS, None)
            empty = A.sum(axis=1) < _EPS              # no expected transitions -> uniform
            A[empty] = 1.0 / K
            A = A / A.sum(axis=1, keepdims=True)
            log_A = np.log(A + _EPS)
            lambdas = np.clip(lam_num / np.clip(lam_den[:, None], _EPS, None), _EPS, None)

            if total_ll - prev_ll < self.tol and prev_ll > -np.inf:
                prev_ll = total_ll
                break
            prev_ll = total_ll
        return lambdas, log_A, log_pi, prev_ll

    def fit(self, datas):
        """Multi-restart EM; the highest training-LL restart is kept."""
        best_ll, best = -np.inf, None
        for r in range(self.n_restarts):
            rng = np.random.default_rng(self.seed + r)
            try:
                lam0, logA0, logpi0 = self._init_params(datas, rng)
                lam, logA, logpi, ll = self._em(datas, lam0, logA0, logpi0)
            except Exception as exc:
                log.debug(f"      restart {r}: EM failed ({exc})")
                continue
            log.debug(f"      restart {r}: train LL = {ll:.1f}")
            if ll > best_ll:
                best_ll = ll
                best = (lam, logA, logpi)
        if best is None:
            raise RuntimeError("All EM restarts failed.")
        self.lambdas, self.log_A, self.log_pi = best
        return self

    def log_likelihood(self, datas):
        """Total log-likelihood of a list of trials (held-out or training)."""
        log_lambdas = np.log(self.lambdas + _EPS)
        total = 0.0
        for X in datas:
            gln = gammaln(X + 1.0)
            logB = _poisson_log_emissions(X, log_lambdas, self.lambdas, gln)
            ll, _, _ = forward_backward(logB, self.log_pi, self.log_A)
            total += ll
        return float(total)

    def most_likely_states(self, X):
        """Viterbi path of one trial."""
        log_lambdas = np.log(self.lambdas + _EPS)
        gln = gammaln(X + 1.0)
        logB = _poisson_log_emissions(X, log_lambdas, self.lambdas, gln)
        return viterbi(logB, self.log_pi, self.log_A)

    def get_emissions(self):
        """(K, N) Poisson rates, in spikes per bin."""
        return np.asarray(self.lambdas)

    def get_transitions(self):
        """(K, K) transition matrix."""
        return np.exp(self.log_A)


# ---------------------------------------------------------------------------
# hmmlearn backends (free-K path)
# ---------------------------------------------------------------------------
class HMMLearnPoissonHMM:
    """
    ``hmmlearn.hmm.PoissonHMM`` behind the same API as ``NumpyPoissonHMM``.

    hmmlearn takes one concatenated (sum_T, N) array plus a ``lengths`` vector
    rather than a list of sequences; trials therefore remain separate chains.
    """

    def __init__(self, K, N, seed=0, n_restarts=3, max_iter=100, tol=1e-4):
        from hmmlearn import hmm
        self._hmm = hmm
        self.K, self.N = K, N
        self.seed = seed
        self.n_restarts = n_restarts
        self.max_iter = max_iter
        self.tol = tol
        self.model = None

    @staticmethod
    def _stack(datas):
        """List of (T, N) trials -> (sum_T, N) array + per-trial lengths."""
        X = np.vstack(datas).astype(np.int64)
        lengths = [len(d) for d in datas]
        return X, lengths

    def fit(self, datas):
        """Multi-restart Baum-Welch; the highest training-LL restart is kept."""
        X, lengths = self._stack(datas)
        best_ll, best_model = -np.inf, None
        for r in range(self.n_restarts):
            m = self._hmm.PoissonHMM(
                n_components=self.K, n_iter=self.max_iter,
                tol=self.tol, random_state=self.seed + r, verbose=False)
            m.fit(X, lengths)
            ll = m.score(X, lengths)
            log.debug(f"      hmmlearn restart {r}: train LL = {ll:.1f}")
            if ll > best_ll:
                best_ll, best_model = ll, m
        if best_model is None:
            raise RuntimeError("All hmmlearn restarts failed.")
        self.model = best_model
        return self

    def log_likelihood(self, datas):
        """Total log-likelihood of a list of trials."""
        X, lengths = self._stack(datas)
        return float(self.model.score(X, lengths))

    def most_likely_states(self, X):
        """Viterbi path of one trial."""
        return self.model.predict(np.asarray(X, dtype=np.int64))

    def get_emissions(self):
        """(K, N) Poisson rates, in spikes per bin."""
        return np.asarray(self.model.lambdas_)

    def get_transitions(self):
        """(K, K) transition matrix."""
        return np.asarray(self.model.transmat_)


class HMMLearnCategoricalHMM:
    """
    Sadacca et al. (2016) single-spike categorical HMM (``hmmlearn.CategoricalHMM``).

    Each bin emits one symbol in {0, ..., M}: 0 = no neuron spiked, i = neuron i
    spiked (one drawn at random if several did), so the alphabet size is
    S = M + 1. ``n_features=S`` is set explicitly so that the K x S emission
    matrix stays well-defined even when a tastant's handful of trials happens
    never to contain a given symbol. ``.converged`` reports whether the retained
    (best-LL) restart's EM converged.
    """

    def __init__(self, K, S, seed=0, n_restarts=25, max_iter=100, tol=1e-4):
        from hmmlearn import hmm
        self._hmm = hmm
        self.K, self.S = K, S
        self.seed = seed
        self.n_restarts = n_restarts
        self.max_iter = max_iter
        self.tol = tol
        self.model = None
        self.converged = False

    @staticmethod
    def _stack(datas):
        """List of (T,) symbol sequences -> (sum_T, 1) array + per-trial lengths."""
        X = np.concatenate([np.asarray(d).reshape(-1, 1) for d in datas]).astype(int)
        lengths = [int(np.asarray(d).shape[0]) for d in datas]
        return X, lengths

    def fit(self, datas):
        """Multi-restart Baum-Welch; the highest training-LL restart is kept."""
        X, lengths = self._stack(datas)
        best_ll, best = -np.inf, None
        for r in range(self.n_restarts):
            m = self._hmm.CategoricalHMM(
                n_components=self.K, n_features=self.S, n_iter=self.max_iter,
                tol=self.tol, random_state=self.seed + r, verbose=False)
            try:
                m.fit(X, lengths)
                ll = m.score(X, lengths)
            except Exception as exc:
                log.debug(f"      categorical restart {r}: fit failed ({exc})")
                continue
            log.debug(f"      categorical restart {r}: train LL = {ll:.1f} "
                      f"(converged={m.monitor_.converged})")
            if np.isfinite(ll) and ll > best_ll:
                best_ll, best = ll, m
        if best is None:
            raise RuntimeError("All categorical HMM restarts failed.")
        self.model = best
        self.converged = bool(best.monitor_.converged)
        return self

    def log_likelihood(self, datas):
        """Total log-likelihood of a list of symbol sequences."""
        X, lengths = self._stack(datas)
        return float(self.model.score(X, lengths))

    def most_likely_states(self, X):
        """Viterbi path of one trial."""
        return self.model.predict(np.asarray(X).reshape(-1, 1).astype(int))

    def posterior(self, X):
        """Per-bin state posterior probabilities, shape (T, K)."""
        return self.model.predict_proba(np.asarray(X).reshape(-1, 1).astype(int))

    def get_emissions(self):
        """(K, S) emission probabilities over the symbol alphabet."""
        return np.asarray(self.model.emissionprob_)

    def get_transitions(self):
        """(K, K) transition matrix."""
        return np.asarray(self.model.transmat_)


def make_hmm(K, N, seed=0, n_restarts=3, max_iter=100):
    """Free-K Poisson HMM: hmmlearn if importable, else the numpy/scipy fallback."""
    try:
        import hmmlearn  # noqa: F401
        return HMMLearnPoissonHMM(K, N, seed=seed, n_restarts=n_restarts,
                                  max_iter=max_iter)
    except Exception:
        return NumpyPoissonHMM(K, N, seed=seed, n_restarts=n_restarts,
                               max_iter=max_iter)


def make_categorical_hmm(K, S, seed=0, n_restarts=25, max_iter=100):
    """Free-K categorical single-spike HMM (requires hmmlearn)."""
    return HMMLearnCategoricalHMM(K, S, seed=seed, n_restarts=n_restarts,
                                  max_iter=max_iter)
