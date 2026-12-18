"""Comparative evaluation: SMF classical mechanisms vs dense embedding matchers.

Protocol is identical to the SMF companion paper (same five scenarios, same
ground truth, same 1:1 greedy matching, same overhead measurement of 5
series x 20 repetitions, thresholds tuned on the reference alignments).
Two protocol extensions, both stated in the paper:
  * the acceptance-threshold sweep for dense matchers is extended to
    0.05..0.90 because cosine similarities of sentence embeddings occupy a
    higher range than fuzzy-Dice token scores (classical mechanisms keep
    the original SMF sweep 0.05..0.55; their optima are inside it);
  * 'embedding-en' is an ablation of 'embedding' restricted to the English
    annotation surface, isolating the contribution of the French labels.

Approaches evaluated:
  direct, bridge, vector, annotation   (SMF, re-run unmodified)
  embedding, hybrid                    (new, multilingual EN+FR)
  embedding-en                         (ablation, English surface only)

Writes results/embedding_results.csv, results/embedding_overhead_runs.csv,
results/embedding_per_scenario.csv and prints a comparison against the
published SMF numbers (results/mediation_results.csv of the SMF repo).
"""
import csv
import json
import statistics
import time
from pathlib import Path

from embedding_matcher import (BASE, EmbeddingMatcher, MODEL_NAME, RESULTS,
                               TfidfMatcher, load_domain, load_ground_truth,
                               propose_mappings, propose_mappings_hybrid)
from run_experiments import SCENARIOS, evaluate, maintainability_axioms

SMF_APPROACHES = ["direct", "bridge", "vector", "annotation"]
NEW_APPROACHES = ["embedding", "hybrid", "embedding-en"]
ALL_APPROACHES = SMF_APPROACHES + NEW_APPROACHES
EMB_THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 19)]  # 0.05..0.90
REPS = 20
SERIES = 5


def evaluate_dense(propose_fn, gold, domains, thresholds):
    """Mirror of run_experiments.evaluate() for the dense matchers."""
    best = None
    for thr in thresholds:
        tp = fp = total_gold = 0
        per_scenario = {}
        for label, file_a, file_b in SCENARIOS:
            iris = {next(iter(domains[f].values())).uri.split("#")[0]
                    for f in (file_a, file_b)}
            gold_here = {p for p in gold
                         if {u.split("#")[0] for u in p} == iris}
            proposed = propose_fn(domains[file_a], domains[file_b], thr)
            hits = sum(1 for p in proposed if p in gold_here)
            tp += hits
            fp += len(proposed) - hits
            total_gold += len(gold_here)
            per_scenario[label] = (hits, len(proposed), len(gold_here))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / total_gold if total_gold else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        if best is None or f1 > best["f1"]:
            best = {"threshold": thr, "precision": precision,
                    "recall": recall, "f1": f1, "tp": tp, "fp": fp,
                    "gold": total_gold, "per_scenario": per_scenario}
    return best


def main():
    RESULTS.mkdir(exist_ok=True)
    gold = load_ground_truth()
    files = sorted(p.name for p in (BASE / "domains").glob("*.ttl"))
    domains = {f: load_domain(f) for f in files}
    n_classes = sum(len(d) for d in domains.values())
    print(f"Loaded {len(domains)} domain ontologies, {n_classes} classes, "
          f"{len(gold)} ground-truth correspondences.")

    tfidf = TfidfMatcher(domains)
    emb = EmbeddingMatcher(MODEL_NAME, languages=("en", "fr"))
    emb_en = EmbeddingMatcher(MODEL_NAME, languages=("en",))
    print(f"Dense encoder: {MODEL_NAME}; one-time load+encode measured at "
          f"first build: {emb.encode_seconds:.2f}s (EN+FR), "
          f"{emb_en.encode_seconds:.2f}s (EN-only).")

    proposers = {
        "direct": lambda a, b, t: propose_mappings(a, b, "direct", t),
        "bridge": lambda a, b, t: propose_mappings(a, b, "bridge", t),
        "vector": lambda a, b, t: propose_mappings(a, b, "vector", t,
                                                   matcher=tfidf),
        "annotation": lambda a, b, t: propose_mappings(a, b, "annotation",
                                                       t),
        "embedding": lambda a, b, t: propose_mappings_hybrid(a, b, emb, t,
                                                             gate=False),
        "hybrid": lambda a, b, t: propose_mappings_hybrid(a, b, emb, t,
                                                          gate=True),
        "embedding-en": lambda a, b, t: propose_mappings_hybrid(a, b,
                                                                emb_en, t,
                                                                gate=False),
    }

    # --- accuracy ------------------------------------------------------
    bests = {}
    for approach in SMF_APPROACHES:
        bests[approach] = evaluate(approach, domains, gold, tfidf,
                                   sweep=True)
    for approach in NEW_APPROACHES:
        bests[approach] = evaluate_dense(proposers[approach], gold, domains,
                                         EMB_THRESHOLDS)

    # --- overhead (SMF protocol: 5 series x 20 reps, ratio vs direct) ---
    seconds = {a: [] for a in ALL_APPROACHES}
    for _ in range(SERIES):
        for approach in ALL_APPROACHES:
            start = time.perf_counter()
            for _ in range(REPS):
                for _, file_a, file_b in SCENARIOS:
                    proposers[approach](domains[file_a], domains[file_b],
                                        0.2)
            seconds[approach].append((time.perf_counter() - start) / REPS)
    ratios = {a: [t / seconds["direct"][i] * 100
                  for i, t in enumerate(ts)] for a, ts in seconds.items()}
    medians = {a: statistics.median(rs) for a, rs in ratios.items()}

    pairwise_ax, bridge_ax = maintainability_axioms(domains)

    # --- report --------------------------------------------------------
    rows = []
    print()
    for approach in ALL_APPROACHES:
        best = bests[approach]
        axioms = bridge_ax if approach in ("bridge", "hybrid") else pairwise_ax
        print(f"== {approach.upper()} ==")
        print(f"  tuned threshold: {best['threshold']:.2f}  micro "
              f"P={best['precision']:.3f} R={best['recall']:.3f} "
              f"F1={best['f1']:.3f} (TP={best['tp']}/{best['gold']}, "
              f"FP={best['fp']})")
        spread = ratios[approach]
        print(f"  overhead vs direct: {medians[approach]:.0f}% "
              f"(range {min(spread):.0f}-{max(spread):.0f}%)  "
              f"axioms: {axioms}")
        for label, (hits, prop, g) in best["per_scenario"].items():
            print(f"    {label}: {hits}/{prop}, gold={g}")
        rows.append({"approach": approach, "threshold": best["threshold"],
                     "precision": round(best["precision"], 4),
                     "recall": round(best["recall"], 4),
                     "f1": round(best["f1"], 4),
                     "tp": best["tp"], "fp": best["fp"],
                     "overhead_pct_vs_direct": round(medians[approach], 1),
                     "overhead_series_min": round(min(spread), 1),
                     "overhead_series_max": round(max(spread), 1),
                     "axioms_for_federation": axioms})

    with open(RESULTS / "embedding_results.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    with open(RESULTS / "embedding_overhead_runs.csv", "w",
              newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["approach"]
                        + [f"series_{i}_pct" for i in range(1, SERIES + 1)]
                        + ["median_pct", "min_pct", "max_pct"])
        for approach in ALL_APPROACHES:
            rs = ratios[approach]
            writer.writerow([approach] + [round(v, 1) for v in rs]
                            + [round(statistics.median(rs), 1),
                               round(min(rs), 1), round(max(rs), 1)])

    with open(RESULTS / "embedding_per_scenario.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        header = ["scenario", "gold"] + ALL_APPROACHES
        writer.writerow(header)
        for label, _, _ in SCENARIOS:
            row = [label, bests[ALL_APPROACHES[0]]["per_scenario"][label][2]]
            for approach in ALL_APPROACHES:
                hits, prop, _ = bests[approach]["per_scenario"][label]
                row.append(f"{hits}/{prop}")
            writer.writerow(row)

    meta = {"model": MODEL_NAME,
            "encode_seconds_en_fr": round(emb.encode_seconds, 3),
            "encode_seconds_en": round(emb_en.encode_seconds, 3),
            "emb_thresholds": EMB_THRESHOLDS,
            "reps": REPS, "series": SERIES}
    (RESULTS / "embedding_run_meta.json").write_text(json.dumps(meta,
                                                                indent=2))

    # --- sanity: re-run SMF numbers vs published SMF numbers -----------
    published = SMF_ROOT_RESULTS = Path(BASE).parent / "results" / "mediation_results.csv"
    if published.exists():
        with open(published) as fh:
            pub = {r["approach"]: r for r in csv.DictReader(fh)}
        print("\nSanity vs published SMF numbers:")
        for approach in SMF_APPROACHES:
            mine = bests[approach]
            p = pub.get(approach, {})
            print(f"  {approach:>10}: mine F1={mine['f1']:.3f} thr="
                  f"{mine['threshold']:.2f} | published F1="
                  f"{p.get('f1')} thr={p.get('threshold')}")

    print(f"\nResults written to {RESULTS}")


if __name__ == "__main__":
    main()
