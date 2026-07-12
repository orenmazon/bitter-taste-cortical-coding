"""
Generate the schematic diagrams used in the README.

These are pure illustrations of the model architecture and the analysis flow.
They are drawn from hard-coded geometry and contain **no data whatsoever** — which
is why, uniquely, their output is committed to the repository (see .gitignore).

Run:  python docs/make_schematics.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_DIR = Path(__file__).parent / "figures"

INK = "#1f2933"
MUTED = "#7b8794"
BASE_C = "#c7d2e0"
CHAIN_C = ["#8ecae6", "#a8dadc", "#bde0fe"]
SINK_C = "#ffb4a2"
BLOCKED = "#d64545"


def _box(ax, x, y, w, h, label, color, fontsize=9, weight="normal"):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=1.1, edgecolor=INK, facecolor=color, zorder=2,
    ))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
            fontsize=fontsize, color=INK, weight=weight, zorder=3)


def _arrow(ax, p0, p1, color=INK, style="-|>", lw=1.2, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle=style, mutation_scale=11, linewidth=lw,
        color=color, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=1,
    ))


def hmm_architecture(path: Path) -> None:
    """The structured feed-forward Poisson HMM state space."""
    fig, ax = plt.subplots(figsize=(10, 6.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    # --- baseline block: fully interconnected, shared across conditions ---
    n_base = 5
    bw, bh = 0.88, 0.5
    by = 5.2
    bxs = [0.75 + i * 1.30 for i in range(n_base)]
    for i, bx in enumerate(bxs):
        _box(ax, bx, by, bw, bh, f"b{i+1}", BASE_C, fontsize=9)

    # Fully interconnected. Drawing all 10 edges explicitly turns into spaghetti,
    # so the block is enclosed and labelled instead, with adjacent bidirectional
    # arrows standing in for the all-to-all connectivity.
    for i in range(n_base - 1):
        _arrow(ax, (bxs[i] + bw, by + bh / 2), (bxs[i + 1], by + bh / 2),
               style="<|-|>", lw=1.0, color=MUTED)

    pad = 0.16
    ax.add_patch(FancyBboxPatch(
        (bxs[0] - pad, by - pad),
        (bxs[-1] + bw) - (bxs[0]) + 2 * pad, bh + 2 * pad,
        boxstyle="round,pad=0.01,rounding_size=0.03",
        linewidth=1.1, edgecolor=MUTED, facecolor="none",
        linestyle=(0, (4, 3)), zorder=1,
    ))

    ax.text(8.85, by + bh / 2 + 0.05, "baseline states\nfully interconnected",
            fontsize=8.5, color=MUTED, ha="center", va="center", style="italic")

    # --- three example condition chains (of 6) ---
    chain_x = [1.0, 4.0, 7.0]
    labels = ["condition 1", "condition 2", "condition 6"]
    epochs = ["early", "middle", "late"]
    cw, ch = 1.5, 0.62
    y0 = 3.55

    for ci, cx in enumerate(chain_x):
        # baseline -> chain entry
        _arrow(ax, (bxs[2] + bw / 2, by), (cx + cw / 2, y0 + ch),
               color=MUTED, lw=1.0, rad=0.12 * (ci - 1))
        for ei, ep in enumerate(epochs):
            y = y0 - ei * 1.02
            is_sink = ep == "late"
            _box(ax, cx, y, cw, ch, ep,
                 SINK_C if is_sink else CHAIN_C[ei],
                 fontsize=8.5, weight="bold" if is_sink else "normal")
            if ei > 0:
                _arrow(ax, (cx + cw / 2, y + ch + 0.40), (cx + cw / 2, y + ch))
            # self-loop: states are quasi-stable, they dwell
            _arrow(ax, (cx + cw, y + ch * 0.72), (cx + cw, y + ch * 0.28),
                   color=MUTED, lw=0.9, rad=-1.5)
        ax.text(cx + cw / 2, y0 + ch + 0.16, labels[ci],
                ha="center", fontsize=8.5, color=INK, weight="bold")
        # absorbing sink marker
        ax.text(cx + cw / 2, y0 - 2 * 1.02 - 0.24, "absorbing",
                ha="center", fontsize=7.5, color=BLOCKED, style="italic")

    # "...conditions 3-5 omitted" — placed between chains 2 and 6, clear of the boxes
    ax.text((chain_x[1] + cw + chain_x[2]) / 2, y0 + ch + 0.18, "· · ·",
            fontsize=16, color=MUTED, ha="center", va="center")

    # --- blocked cross-condition transitions ---
    for a, b in ((0, 1), (1, 2)):
        xa = chain_x[a] + cw
        xb = chain_x[b]
        ym = y0 - 1.02 + ch / 2
        _arrow(ax, (xa, ym), (xb, ym), color=BLOCKED, style="-", lw=1.3, ls=(0, (3, 2)))
        xm = (xa + xb) / 2
        ax.plot([xm - 0.14, xm + 0.14], [ym - 0.14, ym + 0.14],
                color=BLOCKED, lw=2.0, zorder=4)
        ax.plot([xm - 0.14, xm + 0.14], [ym + 0.14, ym - 0.14],
                color=BLOCKED, lw=2.0, zorder=4)

    ax.text(5.0, 0.30,
            "All cross-condition transitions masked to zero — and the mask is re-imposed\n"
            "after every EM update ($\\mathtt{\\_do\\_mstep}$), so the structural zeros stay zero.",
            ha="center", fontsize=9, color=BLOCKED)

    ax.set_title("Structured feed-forward Poisson HMM\n"
                 "(after Moran & Katz 2014; Sadacca et al. 2016)",
                 fontsize=12.5, weight="bold", color=INK, pad=14)

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def pipeline_flow(path: Path) -> None:
    """Raw recordings → the four analyses."""
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.set_xlim(0, 11)
    ax.set_ylim(-0.35, 4.9)
    ax.axis("off")

    aw, ah = 3.35, 0.80
    analyses = [
        (6.2, 3.55, "Population decoding\nLR · MLP · Transformer", "#8ecae6"),
        (6.2, 2.45, "Structured HMM\nleak-free generative decode", "#a8dadc"),
        (6.2, 1.35, "Victor–Purpura + TDA\nseparation index", "#bde0fe"),
        (6.2, 0.25, "PSTH / rasters\nby condition & delivery order", "#e4e7eb"),
    ]

    # Input chain, vertically centred on the fan of analyses.
    w, h = 1.55, 0.85
    y = (analyses[0][1] + analyses[-1][1] + ah) / 2 - h / 2
    stages = [
        (0.25, "Neuropixels\nrecording", "#e4e7eb"),
        (2.05, "Kilosort4\n+ Phy curation", "#e4e7eb"),
        (3.85, "good ∩ ZETA-\nresponsive units", "#c7d2e0"),
    ]
    for x, label, c in stages:
        _box(ax, x, y, w, h, label, c, fontsize=8.5)
    for i in range(len(stages) - 1):
        _arrow(ax, (stages[i][0] + w, y + h / 2), (stages[i + 1][0], y + h / 2))

    hub_x = stages[-1][0] + w
    for x, ay, label, c in analyses:
        _box(ax, x, ay, aw, ah, label, c, fontsize=8.5)
        _arrow(ax, (hub_x, y + h / 2), (x, ay + ah / 2), color=MUTED, lw=1.0, rad=0.08)

    ax.text(6.2 + aw / 2, analyses[0][1] + ah + 0.22,
            "cross-validated · permutation nulls · no circular analysis",
            ha="center", fontsize=8.5, color=MUTED, style="italic")

    ax.set_title("Analysis pipeline", fontsize=12.5, weight="bold", color=INK, pad=16)

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hmm_architecture(OUT_DIR / "hmm_architecture.png")
    pipeline_flow(OUT_DIR / "pipeline.png")
    print(f"Wrote schematics to {OUT_DIR}")


if __name__ == "__main__":
    main()
