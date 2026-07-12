"""
Victor-Purpura spike-train metric and persistent homology of the resulting
distance structure.

Scientific rationale
--------------------
**Victor-Purpura (VP) distance.** VP (Victor & Purpura 1996) is a metric on
spike trains: the cost of morphing one train into the other using three
elementary operations — insert a spike (cost 1), delete a spike (cost 1), or
shift an existing spike in time by ``dt`` (cost ``q * |dt|``). The single
parameter ``q`` (units: 1/s, here 1/ms) sets the timescale at which spike timing
matters, and sweeping it interpolates between two coding hypotheses:

    q = 0        shifting is free, so only the number of spikes matters.
                 The metric reduces to a pure RATE code.
    q -> large   shifting is never worth it (any shift costs more than a
                 delete + insert), so spikes must coincide to within 1/q to be
                 matched. The metric becomes a precise SPIKE-TIMING code.

If a population's conditions separate better at large ``q`` than at ``q = 0``,
the information is carried by spike timing and not by rate alone. That is the
question this module exists to answer, so ``q`` is swept rather than fixed.

**Persistent homology.** Having reduced a population raster to a neuron x neuron
VP distance matrix, we still need a summary that does not depend on an arbitrary
choice of clustering threshold. Persistent homology gives one: grow a ball of
radius ``r`` around every neuron in VP space and track how the connected
components (H0) merge as ``r`` increases. The resulting *persistence barcode*
records the radius at which each component dies. It is a threshold-free,
permutation-invariant summary of how the population's spike trains are organised
under the VP metric.

Two conditions are then compared by the **bottleneck distance** between their H0
barcodes — the largest discrepancy in an optimal matching of the bars. A large
bottleneck distance means the two conditions induce genuinely different
population geometries.

Implementation notes
--------------------
Rasters are binary ``(n_neurons, n_time_bins)`` arrays at 1 ms resolution, with
trials of a condition concatenated along the time axis. Concatenation means a
spike index can exceed one trial's length, so ``t_stop`` must always be the FULL
raster width — passing a single-trial duration would silently truncate spikes.
"""

from __future__ import annotations

import numpy as np
import quantities as pq
from elephant.spike_train_dissimilarity import victor_purpura_distance
from neo.core import SpikeTrain
from ripser import ripser

# Above this q, shifting a spike by even one 1 ms bin costs more than deleting it
# and inserting a new one (cost 2), so the optimal alignment never shifts. In that
# regime the VP distance collapses to a closed form (see `_vp_large_q`), which is
# both exact and far cheaper than the general dynamic-programming solver.
_NO_SHIFT_Q = 2.0


def spike_times(spike_train: np.ndarray) -> np.ndarray:
    """Bin indices of the spikes in a binary spike train."""
    return np.where(spike_train)[0]


def _vp_large_q(raster: np.ndarray) -> np.ndarray:
    """
    Exact VP distance matrix in the no-shift regime (``q > 2`` at 1 ms bins).

    When shifting is never optimal, the VP cost between two trains is just the
    number of unmatched spikes: ``|A| + |B| - 2 * |A ∩ B|``, i.e. every spike
    that does not fall in an identical bin must be deleted and re-inserted.
    """
    n = raster.shape[0]
    distance_matrix = np.zeros((n, n), dtype=float)

    for i in range(n):
        for j in range(i, n):
            s1 = spike_times(raster[i])
            s2 = spike_times(raster[j])

            # Order so that set1 is the smaller of the two.
            if len(s1) <= len(s2):
                set1, set2 = set(s1), set(s2)
            else:
                set1, set2 = set(s2), set(s1)

            # 2 * |set1 \ set2| + (|set2| - |set1|)  ==  |set1| + |set2| - 2 * |set1 ∩ set2|
            d = 2 * len(set1.difference(set2)) + len(set2) - len(set1)
            distance_matrix[i, j] = d
            distance_matrix[j, i] = d

    np.fill_diagonal(distance_matrix, 0.0)
    return distance_matrix


def VP(raster: np.ndarray, q: float = 1.0, t_stop: float | None = None) -> np.ndarray:
    """
    Pairwise Victor-Purpura distance matrix between the rows (neurons) of a raster.

    Parameters
    ----------
    raster : (n_neurons, n_time_bins) binary array, trials concatenated in time.
    q : temporal-sensitivity parameter, in 1/ms. ``q = 0`` is a rate code;
        large ``q`` demands precise spike coincidence.
    t_stop : end of the spike trains, in ms. Defaults to the full raster width —
        which is what concatenated trials require.

    For ``q > 2`` the general solver is bypassed for the exact closed form
    (see ``_vp_large_q``); below that, elephant's dynamic-programming
    implementation is used.
    """
    if t_stop is None:
        t_stop = float(raster.shape[1])

    if q > _NO_SHIFT_Q:
        return _vp_large_q(raster)

    q_pq = q / (1.0 * pq.ms)
    spike_train_list = [
        SpikeTrain(spike_times(raster[i]), units="ms", t_stop=t_stop)
        for i in range(raster.shape[0])
    ]
    return victor_purpura_distance(spike_train_list, q_pq)


def compute_barcode_from_raster(raster: np.ndarray, dim: int = 0,
                                q: float = 3.0) -> np.ndarray:
    """
    Persistence barcode of a population raster, viewed through the VP metric.

    Builds the neuron x neuron VP distance matrix, then runs the Vietoris-Rips
    filtration on it (ripser) and returns the persistence diagram in homology
    dimension ``dim`` (``dim=0`` = connected components, the one used downstream).

    Returns
    -------
    (n_bars, 2) array of ``(birth, death)`` filtration values.
    """
    vp_dm = VP(raster, q=q, t_stop=float(raster.shape[1]))
    return ripser(vp_dm, distance_matrix=True)["dgms"][dim]


def bottleneck_zero(Y1, Y2) -> float:
    """
    Bottleneck distance between two H0 persistence diagrams.

    In dimension 0 every bar is born at 0, so a diagram is fully described by its
    sorted death times and the matching problem becomes one-dimensional: pair the
    k-th longest bar of ``Y1`` with the k-th longest of ``Y2``. Each pair costs
    either the difference of their deaths, or — if that exceeds the cost of
    instead sending both bars to the diagonal — the half-length penalty. Bars left
    unmatched (the diagrams differ in size) are sent to the diagonal at half their
    death. The bottleneck distance is the worst single cost over all pairs.

    The infinite bar of each diagram is dropped: it is present in every diagram of
    a connected filtration and carries no discriminative information.
    """
    Y1_sorted = np.sort(np.array([d for (_, d) in Y1]))[::-1]
    Y1_sorted = Y1_sorted[np.isfinite(Y1_sorted)]

    Y2_sorted = np.sort(np.array([d for (_, d) in Y2]))[::-1]
    Y2_sorted = Y2_sorted[np.isfinite(Y2_sorted)]

    n = min(len(Y1_sorted), len(Y2_sorted))

    costs = []
    for i in range(n):
        diff = abs(Y1_sorted[i] - Y2_sorted[i])
        half_penalty = max(Y1_sorted[i] / 2, Y2_sorted[i] / 2)
        costs.append(min(diff, half_penalty))

    # Cost of the first unmatched bar, if the diagrams have different sizes.
    if len(Y1_sorted) > len(Y2_sorted):
        costs.append(Y1_sorted[n] / 2)
    elif len(Y2_sorted) > len(Y1_sorted):
        costs.append(Y2_sorted[n] / 2)
    else:
        costs.append(0.0)

    return max(costs)
