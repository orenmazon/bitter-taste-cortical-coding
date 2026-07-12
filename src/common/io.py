"""
Session discovery and raw data I/O for Neuropixels taste-delivery recordings.

Scientific rationale
--------------------
Every analysis in this repository (population decoding, HMM, spike-train
distances, PSTHs) starts from the same raw ingredients: Kilosort4 spike times,
cluster assignments, and the stimulus-onset times of each taste delivery.
Centralising that loading here guarantees that all four analyses see *identical*
spikes, units, and trial onsets — so any difference between their results is a
difference in method, not in preprocessing.

Expected on-disk layout (produced by the upstream preprocessing pipeline):

    <rat_dir>/
        <RAT_ID>_d1_g0/
            kilosort4/
                spike_seconds.npy      spike times, in SECONDS
                spike_clusters.npy     unit id per spike
                cluster_info.tsv       Phy cluster table (KSLabel, depth, ...)
                cluster_group.tsv      fallback if cluster_info.tsv is absent
            <session>_tcat.nidq_XD_0_<line>_0_corr.txt   stimulus onsets, seconds
        analysis_results/
            sessions/<session>/tables/responsivity.csv   ZETA test output
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

import numpy as np

log = logging.getLogger("bitter")


def _make_console_unicode_safe() -> None:
    """
    Stop Windows consoles from crashing on the non-ASCII characters we print.

    Log lines and argparse help legitimately contain characters like ``∩``
    (as in "good ∩ responsive"). The default Windows console encoding is cp1252,
    which cannot represent them, so writing one raises UnicodeEncodeError and
    kills the process — even for something as harmless as ``--help``.

    Switch stdout/stderr to UTF-8 and, as a belt-and-braces measure, replace
    anything still unencodable rather than raising. No-op on POSIX, which is
    already UTF-8.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            # Not a reconfigurable TextIOWrapper (e.g. redirected/wrapped) — fine.
            pass


# Applied at import: argparse prints --help before any setup_logging() call, so
# this cannot wait until a logger is configured.
_make_console_unicode_safe()


def setup_logging(log_path: Path | None = None, name: str = "bitter") -> logging.Logger:
    """Configure a logger: INFO to console, DEBUG to file (if ``log_path`` given)."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s  %(levelname)-5s  %(message)s",
                            datefmt="%H:%M:%S")

    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.info(f"Log file: {log_path}")

    return logger


# ---------------------------------------------------------------------------
# Session discovery
# ---------------------------------------------------------------------------
def find_session_dirs(rat_dir: Path, rat_name: str,
                      include_sessions: list[str] | None = None) -> list[Path]:
    """
    Find this rat's recording-session folders, newest re-sort preferred.

    Session folders are named ``<RAT_ID>_d<day>[_new]_g<gate>``. When a session
    was re-recorded or re-sorted, a ``_new`` variant exists alongside the
    original; we always prefer ``_new``. Both gates (g0/g1) are kept when both
    exist, since they are separate probe insertions.

    Parameters
    ----------
    include_sessions : optional whitelist of session folder names. Used to
        restrict an analysis to the sessions that passed quality control.
    """
    pat = re.compile(
        rf"^{re.escape(rat_name)}_[dD](?P<day>\d+)(?P<new>_new)?_g(?P<g>\d+)$"
    )

    buckets: dict[tuple[int, int], dict[str, Path | None]] = {}
    for p in rat_dir.iterdir():
        if not p.is_dir():
            continue
        m = pat.match(p.name)
        if not m:
            continue
        key = (int(m.group("day")), int(m.group("g")))
        buckets.setdefault(key, {"new": None, "old": None})
        buckets[key]["new" if m.group("new") else "old"] = p

    chosen = [d["new"] if d["new"] is not None else d["old"] for d in buckets.values()]

    def _day(p: Path) -> int:
        return int(re.search(r"_[dD](\d+)", p.name).group(1))

    def _gate(p: Path) -> int:
        return int(re.search(r"_g(\d+)", p.name).group(1))

    sessions = sorted(chosen, key=lambda p: (_day(p), _gate(p), p.name))

    if include_sessions:
        sessions = [s for s in sessions if s.name in include_sessions]
        log.info(f"  Session filter active: keeping {[s.name for s in sessions]}")

    return sessions


def find_kilosort_dir(session_dir: Path) -> Path:
    """Return the ``kilosort4/`` folder inside a session directory."""
    ks = session_dir / "kilosort4"
    if ks.exists():
        return ks
    raise FileNotFoundError(f"Missing kilosort4 folder in {session_dir}")


def find_analysis_tables_dir(rat_dir: Path, session_name: str) -> Path:
    """
    Locate the per-session ``tables/`` folder written by the preprocessing
    pipeline (holds ``responsivity.csv``).

    The folder has moved around between pipeline versions, so several known
    layouts are tried before falling back to a recursive search.
    """
    candidates = [p for p in rat_dir.rglob("analysis_results") if p.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"analysis_results folder not found under: {rat_dir}")

    tried: list[str] = []
    for ar in candidates:
        for t in (ar / "sessions" / session_name / "tables",
                  ar / session_name / "tables",
                  ar / "tables" / session_name,
                  ar / "sessions" / session_name / "Tables"):
            tried.append(str(t))
            if t.exists():
                return t

    for ar in candidates:
        t = next(ar.rglob(f"{session_name}/tables"), None)
        if t is not None and Path(t).exists():
            return Path(t)

    raise FileNotFoundError(
        f"Could not find tables folder for {session_name}\nTried:\n" + "\n".join(tried[:20])
    )


# ---------------------------------------------------------------------------
# Raw arrays
# ---------------------------------------------------------------------------
def read_corr_times(corr_file: Path) -> np.ndarray:
    """Read stimulus-onset times (seconds) from a NIDQ digital-line corr file."""
    arr = np.loadtxt(corr_file, dtype=float)
    if arr.ndim == 0:
        arr = np.array([float(arr)])
    if arr.ndim > 1:
        arr = arr[:, 0]
    return np.asarray(arr, dtype=float)


def detect_units_are_seconds(spike_seconds: np.ndarray) -> bool:
    """
    Sanity check that spike times are in seconds, not raw samples.

    A recording is at most a few thousand seconds long, whereas the same data in
    30 kHz samples would exceed 1e6. Guards against silently decoding garbage.
    """
    return bool(spike_seconds.max() < 1e6)


def load_spikes(ks_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load ``(spike_seconds, spike_clusters)`` from a Kilosort4 output folder."""
    spike_seconds = np.load(ks_dir / "spike_seconds.npy")
    spike_clusters = np.load(ks_dir / "spike_clusters.npy").astype(int)

    if not detect_units_are_seconds(spike_seconds):
        raise RuntimeError(
            f"spike_seconds.npy in {ks_dir} does not look like seconds "
            f"(max={spike_seconds.max():.3g}) — was it saved in samples?"
        )
    return spike_seconds, spike_clusters


def load_onsets_by_condition(session_dir: Path, condition_ids: list[int],
                             id_to_condition: dict[int, str]) -> dict[str, np.ndarray]:
    """
    Read taste-delivery onset times, one array per condition.

    Each NIDQ digital line carries one of the 6 conditions
    (3 tastants x 2 concentrations); ``id_to_condition`` maps line -> label
    such as ``"quinine_high"``.
    """
    session_name = session_dir.name
    onsets: dict[str, np.ndarray] = {}

    for cid in condition_ids:
        expected = session_dir / f"{session_name}_tcat.nidq_XD_0_{cid}_0_corr.txt"
        if not expected.exists():
            matches = list(session_dir.glob(f"*XD_0_{cid}_0_corr.txt"))
            if not matches:
                raise FileNotFoundError(
                    f"Missing onset file for digital line {cid} in {session_dir}"
                )
            expected = matches[0]
        onsets[id_to_condition[cid]] = read_corr_times(expected)

    return onsets
