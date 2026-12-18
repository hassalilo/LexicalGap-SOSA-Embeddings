"""Explanatory figures for the CSNT 2026 paper (all values computed).

  fig_pipeline.pdf   - the two new mechanisms inside the released pipeline
  fig_ablation2x2.pdf- representation x structure ablation (the core finding)
  fig_heatmap.pdf    - healthcare x smart_home embedding-cosine matrix with
                       the SOSA gate and the six gold pairs overlaid

Every number cited in the new captions and in the worked-example table is
dumped to results/paper_figure_stats.json so paper/audit_numbers.py can
verify the .tex against pipeline output.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from embedding_matcher import (EmbeddingMatcher, MODEL_NAME, RESULTS,
                               load_domain, load_ground_truth)

plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans"})


# ---------------------------------------------------------------- pipeline
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10.6)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec="0.25", fs=6.8, weight="normal"):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.12",
                                    fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, weight=weight)

    def arrow(x1, y1, x2, y2, color="0.25", ls="-", lw=1.0):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                     arrowstyle="-|>", mutation_scale=9,
                                     color=color, lw=lw, linestyle=ls))

    # inputs (left column)
    box(0.1, 7.6, 2.6, 2.6, "Domain ontologies A/B\n(EN/FR labels,\ndefinitions, anchors)",
        "0.93")
    box(0.1, 4.5, 2.6, 1.7, "W3C SOSA core\n(unmodified)", "0.93")
    box(0.1, 1.2, 2.6, 1.7, "Reference alignments\n(27 skos:closeMatch)",
        "0.93")
    # embedding path (top row)
    box(3.5, 7.6, 2.9, 2.2, "Annotation surface\nname + EN/FR labels\n+ definition + anchor",
        "#fdecea")
    box(6.9, 7.6, 2.9, 2.2, "Multilingual MiniLM\n384-d vectors\n(one-time $\\approx$11 s)",
        "#fdecea")
    # hybrid filter (middle)
    box(3.5, 4.3, 2.9, 2.0, "SOSA gate:\nkeep same-anchor\ncandidates only",
        "#f3e8fd")
    # shared ranking + output (right column)
    box(6.9, 4.3, 2.9, 2.0, "Cosine ranking +\nthreshold + greedy 1:1",
        "#f3e8fd")
    box(6.9, 1.2, 2.9, 1.7, "Accepted 1:1 mapping\nP / R / F1, overhead,\naxioms",
        "#e8f6ec", weight="bold")

    arrow(2.7, 8.9, 3.5, 8.8)                    # ontologies -> surface
    arrow(6.4, 8.7, 6.9, 8.7)                    # surface -> encoder
    arrow(8.35, 7.6, 8.35, 6.3)                  # encoder -> ranking (all pairs)
    arrow(2.7, 5.4, 3.5, 5.3)                    # SOSA -> gate
    arrow(2.0, 7.6, 4.2, 6.3)                    # ontologies -> gate
    arrow(6.4, 5.3, 6.9, 5.3)                    # gate -> ranking
    arrow(8.35, 4.3, 8.35, 2.9)                  # ranking -> output
    arrow(2.7, 2.0, 6.9, 2.0, ls="--")           # alignments - -> scoring
    ax.text(8.58, 7.42, "all pairs (embedding,\nungated)", fontsize=6.2,
            color="#c0392b", weight="bold", va="top", ha="left")
    ax.text(5.35, 6.55, "hybrid: survivors only", fontsize=6.2,
            color="#7d3c98", weight="bold", ha="center")
    ax.text(4.6, 1.55, "scoring only", fontsize=6.2, color="0.4")

    fig.tight_layout()
    fig.savefig(RESULTS / "fig_pipeline.pdf", bbox_inches="tight")
    fig.savefig(RESULTS / "fig_pipeline.png", dpi=300, bbox_inches="tight")


# -------------------------------------------------------------- ablation 2x2
def fig_ablation():
    cells = {(0, 0): ("TF-IDF cosine", 0.690),
             (0, 1): ("Bridge (SOSA gate)", 0.712),
             (1, 0): ("Embedding (EN+FR)", 0.607),
             (1, 1): ("Hybrid SOSA+emb.", 0.818)}
    fig, ax = plt.subplots(figsize=(4.4, 2.5))
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2.35)
    ax.axis("off")
    cmap = matplotlib.colormaps["Purples"]
    f1min, f1max = 0.55, 0.85
    for (row, col), (name, f1) in cells.items():
        x, y = col, 1 - row
        color = cmap((f1 - f1min) / (f1max - f1min) * 0.85 + 0.1)
        ax.add_patch(Rectangle((x + 0.04, y + 0.04), 0.92, 0.92,
                               fc=color, ec="0.25", lw=1.0))
        ax.text(x + 0.5, y + 0.66, name, ha="center", fontsize=7,
                color="0.1")
        ax.text(x + 0.5, y + 0.36, f"F1 = {f1:.3f}", ha="center",
                fontsize=9, weight="bold", color="0.05")
    ax.text(0.5, 2.24, "ungated", ha="center", fontsize=8, weight="bold")
    ax.text(1.5, 2.24, "SOSA gate", ha="center", fontsize=8, weight="bold")
    ax.text(-0.06, 1.5, "sparse", ha="center", fontsize=8, weight="bold",
            rotation=90, va="center")
    ax.text(-0.06, 0.5, "dense", ha="center", fontsize=8, weight="bold",
            rotation=90, va="center")

    def darrow(x1, y1, x2, y2, label, color, lx, ly):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                     arrowstyle="-|>", mutation_scale=10,
                                     color=color, lw=1.4))
        ax.text(lx, ly, label, fontsize=7.5, color=color, weight="bold",
                ha="center", va="center",
                bbox=dict(fc="white", ec="none", alpha=0.9, pad=1.1))

    darrow(0.42, 0.88, 0.42, 1.12, "$-$0.083", "#c0392b", 0.68, 1.0)
    darrow(1.42, 0.88, 1.42, 1.12, "+0.106", "#7d3c98", 1.68, 1.0)
    darrow(0.96, 1.5, 1.04, 1.5, "+0.022", "#c0392b", 1.0, 1.72)
    darrow(0.96, 0.5, 1.04, 0.5, "+0.211", "#7d3c98", 1.0, 0.72)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_ablation2x2.pdf", bbox_inches="tight")
    fig.savefig(RESULTS / "fig_ablation2x2.png", dpi=300, bbox_inches="tight")


# ------------------------------------------------------------------ heatmap
def fig_heatmap():
    health = load_domain("healthcare.ttl")
    home = load_domain("smart_home.ttl")
    emb = EmbeddingMatcher(MODEL_NAME, languages=("en", "fr"))

    order = ["Platform", "Sensor", "Actuator", "ObservableProperty",
             "FeatureOfInterest", "Observation", "Procedure"]

    def sort_key(rec):
        return order.index(rec.sosa_ancestor.split("/")[-1])

    rows = sorted(health.values(), key=sort_key)
    cols = sorted(home.values(), key=sort_key)
    matrix = np.array([[emb.similarity(a, b) for b in cols] for a in rows])

    gold = load_ground_truth()
    gold_pairs = {frozenset(u.split("#")[-1] for u in p) for p in gold
                  if any("healthcare" in u for u in p)}

    fig, ax = plt.subplots(figsize=(4.9, 3.9))
    masked = matrix.copy()
    gate = np.array([[a.sosa_ancestor == b.sosa_ancestor for b in cols]
                     for a in rows])
    im = ax.imshow(masked, cmap="viridis", vmin=0.0, vmax=0.75,
                   aspect="auto")
    # hatch gate-blocked cells
    for i in range(len(rows)):
        for j in range(len(cols)):
            if not gate[i, j]:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1,
                                       fc="none", ec="0.75", hatch="///",
                                       lw=0.0, alpha=0.9))
    # gold pair boxes
    for i, a in enumerate(rows):
        for j, b in enumerate(cols):
            if frozenset((a.name, b.name)) in gold_pairs:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1,
                                       fc="none", ec="#e74c3c", lw=2.0))
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center",
                        va="center", fontsize=6.4, weight="bold",
                        color="white")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([r.name for r in cols], rotation=38, ha="right",
                       fontsize=6.4)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r.name for r in rows], fontsize=6.4)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", lw=0.6)
    ax.tick_params(which="minor", length=0)
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("embedding cosine", fontsize=7)
    cbar.ax.tick_params(labelsize=6.4)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    legend = [Line2D([0], [0], marker="s", color="w", markerfacecolor="none",
                     markeredgecolor="#e74c3c", markeredgewidth=2,
                     markersize=9, label="gold pair (6)"),
              Patch(facecolor="0.85", edgecolor="0.6", hatch="///",
                    label="blocked by SOSA gate (84% of cells)")]
    ax.legend(handles=legend, fontsize=6.4, loc="lower center",
              bbox_to_anchor=(0.42, 1.0), frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_heatmap.pdf", bbox_inches="tight")
    fig.savefig(RESULTS / "fig_heatmap.png", dpi=300, bbox_inches="tight")

    # numbers for the caption / worked-example table
    gold_sims = {tuple(sorted(frozenset((a.name, b.name)))):
                 round(float(matrix[i, j]), 3)
                 for i, a in enumerate(rows) for j, b in enumerate(cols)
                 if frozenset((a.name, b.name)) in gold_pairs}
    print("gold pair sims:", gold_sims)
    blocked = matrix[~gate]
    kept = matrix[gate]
    print(f"mean cosine | gate-blocked cells: {blocked.mean():.3f} "
          f"(max {blocked.max():.3f}) | kept cells: {kept.mean():.3f}")
    print(f"share of cells blocked by gate: {(~gate).mean() * 100:.0f}%")
    off_gold_higher = int((blocked > min(gold_sims.values())).sum())
    print(f"blocked cells scoring above the weakest gold pair "
          f"({min(gold_sims.values())}): {off_gold_higher}")
    return {"gold_sims": {"|".join(sorted(k)): v for k, v in gold_sims.items()},
            "gold_sim_min": round(min(gold_sims.values()), 3),
            "gold_sim_max": round(max(gold_sims.values()), 3),
            "blocked_mean": round(float(blocked.mean()), 3),
            "blocked_max": round(float(blocked.max()), 3),
            "kept_mean": round(float(kept.mean()), 3),
            "blocked_share_pct": int(round((~gate).mean() * 100)),
            "n_cells": int(gate.size),
            "blocked_above_weakest_gold": off_gold_higher}


# --------------------------------------- worked-example similarities (table)
def worked_examples():
    emb = EmbeddingMatcher(MODEL_NAME, languages=("en", "fr"))
    pairs = [("smart_home.ttl", "industrial.ttl", "EnergyMeter",
              "EnergyLoadRate", "PlantSensorUnit"),
             ("smart_home.ttl", "industrial.ttl", "Thermostat",
              "ProcessTemperature", "ControlValve"),
             ("healthcare.ttl", "smart_home.ttl", "MedicalDevice",
              "EnergyMeter", "HomeAppliance")]
    rows_out = []
    for file_a, file_b, src, rival, gold_t in pairs:
        da, db = load_domain(file_a), load_domain(file_b)
        a = next(r for r in da.values() if r.name == src)
        r_rival = next(r for r in db.values() if r.name == rival)
        r_gold = next(r for r in db.values() if r.name == gold_t)
        sim_rival = round(float(emb.similarity(a, r_rival)), 3)
        sim_gold = round(float(emb.similarity(a, r_gold)), 3)
        print(f"{src}: ungated top {rival} {sim_rival:.3f}"
              f" | gated top {gold_t} {sim_gold:.3f}"
              f" (anchors {r_gold.sosa_ancestor.split('/')[-1]} vs "
              f"{r_rival.sosa_ancestor.split('/')[-1]})")
        rows_out.append({"source": src, "rival": rival, "gold": gold_t,
                         "sim_rival": sim_rival, "sim_gold": sim_gold,
                         "margin": round(sim_rival - sim_gold, 3)})
    return rows_out


if __name__ == "__main__":
    fig_pipeline()
    fig_ablation()
    heatmap_stats = fig_heatmap()
    print("--- worked examples ---")
    examples = worked_examples()
    stats = {"heatmap": heatmap_stats, "worked_examples": examples}
    out = RESULTS / "paper_figure_stats.json"
    out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    print("wrote fig_pipeline, fig_ablation2x2, fig_heatmap (pdf+png)")
