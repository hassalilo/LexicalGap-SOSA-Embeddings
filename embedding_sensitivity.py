"""Threshold sensitivity for the dense matchers + combined figure.

Classical SMF mechanisms are swept over the original SMF range (0.05..0.55)
via the unmodified SMF sensitivity code; dense matchers over the extended
range 0.05..0.90. Writes results/embedding_sensitivity.csv and
results/fig_sensitivity_embeddings.png, plus a fresh measurement of the
one-time load+encode cost of the multilingual encoder (median of 3),
persisted into results/embedding_run_meta.json for the paper audit.
"""
import csv
import json
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from embedding_matcher import (BASE, EmbeddingMatcher, MODEL_NAME, RESULTS,
                               TfidfMatcher, load_domain, load_ground_truth,
                               propose_mappings_hybrid)
from run_embedding_experiments import (ALL_APPROACHES, EMB_THRESHOLDS,
                                       NEW_APPROACHES, SMF_APPROACHES)
from run_experiments import SCENARIOS, THRESHOLDS
from sensitivity_analysis import metrics_at


def dense_metrics_at(propose_fn, threshold, domains, gold):
    tp = fp = total_gold = 0
    for _, file_a, file_b in SCENARIOS:
        iris = {next(iter(domains[f].values())).uri.split("#")[0]
                for f in (file_a, file_b)}
        gold_here = {p for p in gold
                     if {u.split("#")[0] for u in p} == iris}
        proposed = propose_fn(domains[file_a], domains[file_b], threshold)
        hits = sum(1 for p in proposed if p in gold_here)
        tp += hits
        fp += len(proposed) - hits
        total_gold += len(gold_here)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / total_gold if total_gold else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return precision, recall, f1


def measure_encode_cost(reps=3):
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        EmbeddingMatcher(MODEL_NAME, languages=("en", "fr"), use_cache=False)
        times.append(time.perf_counter() - start)
    return times


def main():
    RESULTS.mkdir(exist_ok=True)
    gold = load_ground_truth()
    files = sorted(p.name for p in (BASE / "domains").glob("*.ttl"))
    domains = {f: load_domain(f) for f in files}
    tfidf = TfidfMatcher(domains)
    emb = EmbeddingMatcher(MODEL_NAME, languages=("en", "fr"))
    emb_en = EmbeddingMatcher(MODEL_NAME, languages=("en",))

    dense_proposers = {
        "embedding": lambda a, b, t: propose_mappings_hybrid(a, b, emb, t,
                                                             gate=False),
        "hybrid": lambda a, b, t: propose_mappings_hybrid(a, b, emb, t,
                                                          gate=True),
        "embedding-en": lambda a, b, t: propose_mappings_hybrid(a, b,
                                                                emb_en, t,
                                                                gate=False),
        "hybrid-en": lambda a, b, t: propose_mappings_hybrid(a, b, emb_en,
                                                             t, gate=True),
    }

    curves, rows = {}, []
    for approach in SMF_APPROACHES:
        curves[approach] = []
        for thr in THRESHOLDS:
            p, r, f = metrics_at(approach, thr, domains, gold, tfidf)
            curves[approach].append((thr, p, r, f))
            rows.append({"approach": approach, "threshold": thr,
                         "precision": round(p, 4), "recall": round(r, 4),
                         "f1": round(f, 4)})
    for approach, fn in dense_proposers.items():
        curves[approach] = []
        for thr in EMB_THRESHOLDS:
            p, r, f = dense_metrics_at(fn, thr, domains, gold)
            curves[approach].append((thr, p, r, f))
            rows.append({"approach": approach, "threshold": thr,
                         "precision": round(p, 4), "recall": round(r, 4),
                         "f1": round(f, 4)})

    with open(RESULTS / "embedding_sensitivity.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    styles = {"direct": ("Direct Mapping", "tab:gray", "-", 1.0),
              "bridge": ("Bridge Ontology (SOSA)", "tab:blue", "-", 1.0),
              "vector": ("TF-IDF Cosine", "tab:orange", "-", 1.0),
              "annotation": ("Semantic Annotation", "tab:green", "-", 1.0),
              "embedding": ("Embedding (EN+FR)", "tab:red", "--", 1.4),
              "embedding-en": ("Embedding (EN only)", "tab:pink", ":", 1.0),
              "hybrid": ("Hybrid SOSA+Embedding", "tab:purple", "-", 2.2),
              "hybrid-en": ("Hybrid (EN only)", "tab:brown", ":", 1.0)}
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.5), sharey=True)
    for ax, (metric, idx) in zip(axes,
                                 [("Precision", 1), ("Recall", 2),
                                  ("F1", 3)]):
        for approach, (label, color, ls, lw) in styles.items():
            xs = [c[0] for c in curves[approach]]
            ys = [c[idx] for c in curves[approach]]
            ax.plot(xs, ys, ls, lw=lw, color=color, label=label)
        ax.set_title(metric, fontsize=8)
        ax.set_xlabel("acceptance threshold", fontsize=7)
        ax.set_ylim(-0.02, 1.05)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=6.5)
    axes[0].set_ylabel("score", fontsize=7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=6.0,
               frameon=False, bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_sensitivity_embeddings.png", dpi=300,
                bbox_inches="tight")
    fig.savefig(RESULTS / "fig_sensitivity_embeddings.pdf",
                bbox_inches="tight")

    print("Best operating points per approach:")
    for approach in curves:
        best = max(curves[approach], key=lambda c: c[3])
        print(f"  {approach:>13}: best F1 {best[3]:.3f} at threshold "
              f"{best[0]:.2f} (P={best[1]:.3f} R={best[2]:.3f})")

    times = measure_encode_cost()
    meta_path = RESULTS / "embedding_run_meta.json"
    meta = (json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.exists() else {})
    meta["encode_cost_fresh_runs_seconds"] = [round(t, 3) for t in times]
    meta["encode_cost_median_seconds"] = round(statistics.median(times), 2)
    meta["encode_cost_max_seconds"] = round(max(times), 2)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nOne-time load+encode cost (60 classes, EN+FR, CPU): median "
          f"{statistics.median(times):.2f}s over {len(times)} fresh runs "
          f"(min {min(times):.2f}, max {max(times):.2f}); excludes the "
          f"one-off model download (~470 MB).")
    print(f"Wrote {RESULTS / 'embedding_sensitivity.csv'} and "
          f"fig_sensitivity_embeddings.png")


if __name__ == "__main__":
    main()
