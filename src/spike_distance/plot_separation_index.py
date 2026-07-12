"""
Summary plots of the spike-train-distance separation index (SI), at two levels of
aggregation.

Scientific rationale
--------------------
``run_vp_distances`` produces one SI per (session, region, epoch): how much
further apart two conditions are than two halves of the *same* condition. A
single session's SI is noisy — few units, few trials — so the claim "GC separates
tastes in the middle epoch" only means something after averaging.

Two aggregation levels, both provided here because they answer different questions
and have different error bars:

``per-rat``     Average SI over the sessions of ONE rat. Error bars are SEM over
                sessions, so they describe within-animal reliability. Sessions are
                restricted to a chosen set of recording days (``--days``), because
                early days are habituation and late days can lose units to probe
                drift — including them would bias the mean downward.

``across-rat``  Take each rat's already-averaged SI as a single observation and
                average over rats. Error bars are SEM over ANIMALS, which is the
                error term that supports a population-level claim. Averaging raw
                sessions across rats instead would pseudo-replicate: a rat with
                more sessions would dominate.

Usage
-----
Per-rat (input: the ``*_vp_summary_all_sessions_regions.csv`` from run_vp_distances):

    python -m src.spike_distance.plot_separation_index per-rat \
        --summary_csv /path/to/output/<RAT_ID>/vp_distances/<RAT_ID>_vp_summary_all_sessions_regions.csv \
        --rat_name <RAT_ID> --days 1-3,5 --out_dir /path/to/output/<RAT_ID>/si

Across-rat (input: the per-rat CSVs written by the command above):

    python -m src.spike_distance.plot_separation_index across-rat \
        --summary_files /path/to/output/rat1/si/*_avg_si_*.csv \
                        /path/to/output/rat2/si/*_avg_si_*.csv \
        --out_dir /path/to/output/group
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EPOCH_ORDER = ["early", "middle", "late", "full"]
REGION_ORDER = ["gc", "s1", "combined"]
REGION_LABEL = {"gc": "GC", "s1": "S1", "combined": "Combined"}

# The two contrasts, as (column suffix, axis label).
FACTORS = [("taste", "taste"), ("conc", "concentration")]


def sem(x) -> float:
    """Standard error of the mean, ignoring NaNs."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) <= 1:
        return np.nan
    return float(np.std(x, ddof=1) / np.sqrt(len(x)))


def parse_days(days_str: str) -> set[int]:
    """Parse a day selection like ``"1,2,5"`` or ``"1-3,7"`` into a set of ints."""
    out: set[int] = set()
    for part in days_str.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = (int(v.strip()) for v in part.split("-", 1))
            out.update(range(min(a, b), max(a, b) + 1))
        else:
            out.add(int(part))
    return out


def session_day(session_name: str) -> int | None:
    """Recording-day number from a session folder name (``<RAT_ID>_d4_new_g0`` -> 4)."""
    m = re.search(r"_[dD](\d+)", session_name)
    return int(m.group(1)) if m else None


def aggregate(df: pd.DataFrame, group_col: str, count_name: str,
              extra_mean_cols: tuple[str, ...] = ()) -> pd.DataFrame:
    """
    Average SI over ``group_col`` (sessions, or rats) within each region x epoch cell.

    ``df`` must carry columns ``region``, ``epoch``, ``si_taste``, ``si_conc``, and
    ``group_col``. Returns mean + SEM per region x epoch, in canonical epoch order.
    """
    rows = []
    for region in REGION_ORDER:
        for epoch in EPOCH_ORDER:
            sub = df[(df["region"] == region) & (df["epoch"] == epoch)]
            if sub.empty:
                continue

            row = {
                "region": region,
                "epoch": epoch,
                count_name: int(sub[group_col].nunique()),
            }
            for factor, _ in FACTORS:
                vals = sub[f"si_{factor}"].to_numpy(float)
                vals = vals[~np.isnan(vals)]
                row[f"mean_si_{factor}"] = float(np.mean(vals)) if len(vals) else np.nan
                row[f"sem_si_{factor}"] = sem(vals)
            for col in extra_mean_cols:
                row[f"mean_{col}"] = float(sub[col].mean())
            rows.append(row)

    return pd.DataFrame(rows)


def plot_si(df_avg: pd.DataFrame, factor: str, ylabel: str, title: str,
            out_png: Path, kind: str) -> None:
    """
    SI per epoch, one series per region.

    ``kind="bar"`` (per-rat: emphasises the value in each epoch) or ``kind="line"``
    (across-rat: emphasises how SI evolves through the coding epochs).
    """
    mean_col, sem_col = f"mean_si_{factor}", f"sem_si_{factor}"
    epochs = [e for e in EPOCH_ORDER if e in set(df_avg["epoch"])]
    regions = [r for r in REGION_ORDER if r in set(df_avg["region"])]
    x = np.arange(len(epochs))

    fig, ax = plt.subplots(figsize=(9, 4.5) if kind == "bar" else (8, 4.5))
    width = 0.8 / max(1, len(regions))

    for ri, region in enumerate(regions):
        sub = df_avg[df_avg["region"] == region].set_index("epoch")
        means = [sub.loc[e, mean_col] if e in sub.index else np.nan for e in epochs]
        errs = [sub.loc[e, sem_col] if e in sub.index else np.nan for e in epochs]

        if kind == "bar":
            ax.bar(x + (ri - (len(regions) - 1) / 2) * width, means,
                   width=width, yerr=errs, capsize=3, label=REGION_LABEL[region])
        else:
            ax.errorbar(x, means, yerr=errs, marker="o", capsize=3,
                        label=REGION_LABEL[region])

    ax.set_xticks(x)
    ax.set_xticklabels(epochs)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Sub-commands
# ---------------------------------------------------------------------------
def run_per_rat(args) -> None:
    """Average SI over the selected recording days of one rat; SEM over sessions."""
    summary_csv = Path(args.summary_csv)
    out_dir = Path(args.out_dir) if args.out_dir else summary_csv.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(summary_csv)
    required = {"session", "region", "epoch", "sep_index_taste", "sep_index_conc"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{summary_csv} is missing columns: {sorted(missing)}")

    df["day"] = df["session"].apply(session_day)
    df = df[df["day"].isin(parse_days(args.days))].copy()
    if df.empty:
        raise RuntimeError(f"No sessions left after filtering to days: {args.days}")

    df = df.rename(columns={"sep_index_taste": "si_taste", "sep_index_conc": "si_conc"})
    df["region"] = df["region"].astype(str).str.lower().str.strip()
    df["epoch"] = df["epoch"].astype(str).str.lower().str.strip()

    df_avg = aggregate(df, group_col="session", count_name="n_sessions")

    tag = f"days_{args.days.replace(',', '_').replace('-', 'to')}"
    out_csv = out_dir / f"{args.rat_name}_avg_si_SELECTED_{tag}.csv"
    df_avg.to_csv(out_csv, index=False)

    for factor, label in FACTORS:
        plot_si(df_avg, factor,
                ylabel=f"Mean SI {label} ± SEM (over sessions)",
                title=f"{args.rat_name} | Mean SI ({label}) | days {args.days}",
                out_png=out_dir / f"{args.rat_name}_avg_SI_{factor}_SELECTED_{tag}.png",
                kind="bar")

    print(f"Saved per-rat SI summary to {out_dir}")


def run_across_rat(args) -> None:
    """Average each rat's SI over rats; SEM over ANIMALS (the population error term)."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rat_rows: list[dict] = []
    for f in args.summary_files:
        f = Path(f)
        df = pd.read_csv(f)

        required = {"region", "epoch", "n_sessions", "mean_si_taste", "mean_si_conc"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{f} is missing columns: {sorted(missing)}")

        # One observation per rat: the rat id is the leading token of the filename.
        rat = f.name.split("_")[0]
        for _, row in df.iterrows():
            rat_rows.append({
                "rat": rat,
                "region": str(row["region"]).lower().strip(),
                "epoch": str(row["epoch"]).lower().strip(),
                "si_taste": row["mean_si_taste"],
                "si_conc": row["mean_si_conc"],
                "n_sessions": row["n_sessions"],
            })

    df_avg = aggregate(pd.DataFrame(rat_rows), group_col="rat", count_name="n_rats",
                       extra_mean_cols=("n_sessions",))
    df_avg.to_csv(out_dir / "avg_si_across_rats_SELECTED_days.csv", index=False)

    for factor, label in FACTORS:
        plot_si(df_avg, factor,
                ylabel=f"SI {label} ± SEM (over rats)",
                title=f"Average SI {label} across rats (selected days)",
                out_png=out_dir / f"avg_si_{factor}_across_rats_SELECTED_days.png",
                kind="line")

    print(f"Saved across-rat SI summary to {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("Usage")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    p1 = sub.add_parser("per-rat", help="Average SI over one rat's sessions.")
    p1.add_argument("--summary_csv", required=True,
                    help="*_vp_summary_all_sessions_regions.csv from run_vp_distances")
    p1.add_argument("--rat_name", required=True, help="e.g. <RAT_ID>")
    p1.add_argument("--days", required=True,
                    help='Recording days to include, e.g. "1,2,5" or "1-3,7"')
    p1.add_argument("--out_dir", default=None,
                    help="Default: the folder holding --summary_csv")
    p1.set_defaults(func=run_per_rat)

    p2 = sub.add_parser("across-rat", help="Average the per-rat SI over rats.")
    p2.add_argument("--summary_files", nargs="+", required=True,
                    help="The per-rat CSVs written by the 'per-rat' sub-command.")
    p2.add_argument("--out_dir", required=True)
    p2.set_defaults(func=run_across_rat)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
