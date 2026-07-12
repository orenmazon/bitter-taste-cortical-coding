"""
Unit selection and anatomical assignment.

Scientific rationale
--------------------
Two gates are applied to every recorded cluster before it enters any analysis:

1. **Quality** — the unit must be labelled ``good`` by Kilosort4 / Phy curation.
   This removes MUA and noise clusters that would inject variance unrelated to
   single-neuron coding.

2. **Responsiveness** — the unit must be significant under the ZETA test
   (Montijn et al. 2021), a parameter-free test for time-locked modulation that
   requires no choice of response window or bin size. Choosing a window by eye
   and then testing in that window would bias the result; ZETA avoids this.

The analysed population is the intersection, ``good ∩ ZETA-responsive``.

Units are then assigned to **gustatory cortex (GC)** or **somatosensory cortex
(S1)** by their depth along the probe shank. The depth boundaries differ per rat
(they depend on the actual insertion geometry) and are supplied as CLI arguments,
never hard-coded.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger("bitter")


def load_good_units(cluster_info_tsv: Path,
                    fallback_cluster_group_tsv: Path | None = None) -> set[int]:
    """
    Return cluster ids labelled ``good`` by Kilosort/Phy curation.

    Tolerant of the several column namings Phy has used over versions
    (``KSLabel`` / ``group`` / ``quality`` / ``label``). If no label column is
    present at all, every cluster is returned rather than silently returning
    an empty set.
    """
    if cluster_info_tsv.exists():
        df = pd.read_csv(cluster_info_tsv, sep="\t")
        cols = {c.lower(): c for c in df.columns}
        cid_col = cols.get("cluster_id", cols.get("id", df.columns[0]))

        label_col = next((cols[k] for k in ("kslabel", "group", "quality", "label")
                          if k in cols), None)
        if label_col is None:
            log.warning(f"No label column in {cluster_info_tsv.name}; keeping all clusters.")
            return set(df[cid_col].astype(int).tolist())

        good = df[df[label_col].astype(str).str.lower().str.strip() == "good"]
        return set(good[cid_col].astype(int).tolist())

    if fallback_cluster_group_tsv and fallback_cluster_group_tsv.exists():
        df = pd.read_csv(fallback_cluster_group_tsv, sep="\t")
        cols = {c.lower(): c for c in df.columns}
        cid_col = cols.get("cluster_id", df.columns[0])
        group_col = cols.get("group", df.columns[1] if len(df.columns) > 1 else df.columns[0])
        good = df[df[group_col].astype(str).str.lower().str.strip() == "good"]
        return set(good[cid_col].astype(int).tolist())

    raise FileNotFoundError("No cluster_info.tsv or cluster_group.tsv found.")


def load_responsive_units(responsivity_csv: Path) -> set[int]:
    """
    Return cluster ids flagged as taste-responsive by the ZETA test.

    Accepts the ``responsive_any`` / ``sig`` boolean columns written by the
    preprocessing pipeline, or falls back to thresholding ``p_zeta`` against the
    per-unit ``alpha`` recorded in the same table.
    """
    df = pd.read_csv(responsivity_csv)
    if "unit_id" not in df.columns:
        raise ValueError(f"{responsivity_csv} is missing a 'unit_id' column")

    if "responsive_any" in df.columns:
        resp = df[df["responsive_any"] == True]["unit_id"]       # noqa: E712
    elif "sig" in df.columns:
        resp = df[df["sig"] == True]["unit_id"]                  # noqa: E712
    elif {"p_zeta", "alpha"} <= set(df.columns):
        resp = df[df["p_zeta"] < df["alpha"]]["unit_id"]
    else:
        raise ValueError(
            f"{responsivity_csv} needs one of: 'responsive_any', 'sig', or 'p_zeta'+'alpha'"
        )

    return set(resp.astype(int).unique().tolist())


def load_cluster_depths(cluster_info_tsv: Path) -> dict[int, float]:
    """Return ``{cluster_id: depth_um}`` from the Phy cluster table."""
    if not cluster_info_tsv.exists():
        raise FileNotFoundError(f"Missing cluster_info.tsv: {cluster_info_tsv}")

    df = pd.read_csv(cluster_info_tsv, sep="\t")
    cols = {c.lower(): c for c in df.columns}
    cid_col = cols.get("cluster_id", cols.get("id", df.columns[0]))

    if "depth" not in cols:
        raise ValueError(
            f"cluster_info.tsv missing 'depth' column. Found: {list(df.columns)}"
        )
    depth_col = cols["depth"]

    depths: dict[int, float] = {}
    for _, r in df.iterrows():
        try:
            depths[int(r[cid_col])] = float(r[depth_col])
        except (TypeError, ValueError):
            continue
    return depths


def select_units(cluster_info: Path, cluster_group: Path | None,
                 responsivity_csv: Path) -> set[int]:
    """Return ``good ∩ ZETA-responsive`` — the population every analysis uses."""
    good = load_good_units(cluster_info, cluster_group)
    responsive = load_responsive_units(responsivity_csv)
    return good & responsive


def in_range(x: float, lo: float, hi: float) -> bool:
    """Inclusive membership test, tolerant of reversed bounds."""
    a, b = (lo, hi) if lo <= hi else (hi, lo)
    return a <= x <= b


def split_units_by_region(selected_units: list[int], depth_by_unit: dict[int, float],
                          gc_range: tuple[float, float],
                          s1_range: tuple[float, float]) -> dict[str, list[int]]:
    """
    Assign units to GC or S1 by cortical depth.

    Depth ranges are per-rat (probe geometry differs between insertions) and are
    passed in from the CLI. Units with no depth, or whose depth falls in neither
    range, are placed in ``outside`` and excluded from region-wise analyses.

    Returns
    -------
    dict with keys ``gc``, ``s1``, ``combined`` (union of GC and S1), ``outside``.
    """
    gc: list[int] = []
    s1: list[int] = []
    outside: list[int] = []

    for u in selected_units:
        d = depth_by_unit.get(u)
        if d is None:
            outside.append(u)
            continue

        is_gc = in_range(d, *gc_range)
        is_s1 = in_range(d, *s1_range)

        if is_gc and is_s1:
            # Overlapping ranges: the unit is ambiguous. Kept in both so that
            # region-wise results stay comparable, but this should be rare —
            # if it is not, the depth boundaries need re-checking.
            gc.append(u)
            s1.append(u)
        elif is_gc:
            gc.append(u)
        elif is_s1:
            s1.append(u)
        else:
            outside.append(u)

    return {
        "gc": sorted(gc),
        "s1": sorted(s1),
        "combined": sorted(set(gc) | set(s1)),
        "outside": sorted(outside),
    }
