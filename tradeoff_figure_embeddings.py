"""Accuracy-cost trade-off figure for all seven mechanisms.

Same reading as the SMF trade-off figure (micro F1 vs measured overhead,
log scale; square markers = anchored maintenance surface of 60 axioms,
circles = pairwise 1,542-axiom surface), extended with the dense matchers.
All values read from results/embedding_results.csv.
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from embedding_matcher import RESULTS

LABELS = {"direct": "Direct", "bridge": "Bridge", "vector": "TF-IDF",
          "annotation": "Annotation", "embedding": "Embedding",
          "embedding-en": "Embedding (EN)", "hybrid": "Hybrid"}
ANCHORED = {"bridge", "hybrid"}
COLORS = {"direct": "tab:gray", "bridge": "tab:blue",
          "vector": "tab:orange", "annotation": "tab:green",
          "embedding": "tab:red", "embedding-en": "tab:pink",
          "hybrid": "tab:purple"}


def main():
    with open(RESULTS / "embedding_results.csv") as fh:
        rows = list(csv.DictReader(fh))

    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for row in rows:
        approach = row["approach"]
        x = max(float(row["overhead_pct_vs_direct"]), 0.4)
        y = float(row["f1"])
        marker = "s" if approach in ANCHORED else "o"
        ax.scatter(x, y, marker=marker, s=46, color=COLORS[approach],
                   zorder=3)
        dy = 0.022 if approach not in ("embedding-en",) else -0.035
        dx = 1.0
        ax.annotate(LABELS[approach], (x, y), xytext=(5, 4 if dy > 0 else -10),
                    textcoords="offset points", fontsize=7,
                    color=COLORS[approach])
    ax.set_xscale("log")
    ax.set_xlabel("measured matching overhead (% of direct baseline, log)",
                  fontsize=8)
    ax.set_ylabel("micro F1 (27 reference correspondences)", fontsize=8)
    ax.set_ylim(0, 0.95)
    ax.grid(alpha=0.3, which="both")
    ax.tick_params(labelsize=7)
    from matplotlib.lines import Line2D
    legend = [Line2D([0], [0], marker="s", color="w", markerfacecolor="k",
                     markersize=7, label="anchored (60 axioms)"),
              Line2D([0], [0], marker="o", color="w", markerfacecolor="k",
                     markersize=7, label="pairwise (1,542 axioms)")]
    ax.legend(handles=legend, fontsize=7, loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_tradeoff_embeddings.png", dpi=300,
                bbox_inches="tight")
    fig.savefig(RESULTS / "fig_tradeoff_embeddings.pdf",
                bbox_inches="tight")
    print(f"Wrote {RESULTS / 'fig_tradeoff_embeddings.png'}")


if __name__ == "__main__":
    main()
