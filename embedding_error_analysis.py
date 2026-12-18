"""Per-pair error analysis for the dense matchers, joined with the SMF table.

Replays the exact scoring path (same features, tuned thresholds, same 1:1
greedy dedup) and classifies every one of the 27 reference correspondences
for 'embedding' and 'hybrid', then merges with the published SMF
error_analysis.csv so the paper can report a single combined table.

Headline question inherited from the SMF error analysis: bridge mediation
lost 6 reference pairs whose label/definition surfaces share no token at
all (Dice = 0, 'lexical invisibility'). Does the SOSA-gated dense matcher
recover them?

Writes results/embedding_error_analysis.csv and prints tallies.
"""
import csv

from embedding_matcher import (BASE, EmbeddingMatcher, MODEL_NAME, RESULTS,
                               TfidfMatcher, load_domain, load_ground_truth,
                               propose_mappings_hybrid)
from run_embedding_experiments import evaluate_dense
from run_experiments import SCENARIOS

DENSE = ["embedding", "hybrid"]


def classify(pair, domains, matcher, threshold, accepted, gate):
    uri_a, uri_b = sorted(pair)
    for _, file_a, file_b in SCENARIOS:
        for src_f, dst_f, src, dst in ((file_a, file_b, uri_a, uri_b),
                                       (file_a, file_b, uri_b, uri_a)):
            if src not in domains[src_f] or dst not in domains[dst_f]:
                continue
            a, classes_b = domains[src_f][src], domains[dst_f]
            gold_rec = classes_b[dst]
            if frozenset((src, dst)) in accepted:
                return "recovered", matcher.similarity(a, gold_rec), None
            if gate and gold_rec.sosa_ancestor != a.sosa_ancestor:
                return "anchor_mismatch", 0.0, None
            best, best_sim = None, 0.0
            for b in classes_b.values():
                if gate and b.sosa_ancestor != a.sosa_ancestor:
                    continue
                sim = matcher.similarity(a, b)
                if sim > best_sim:
                    best, best_sim = b, sim
            if best is None:
                return "no_candidate", 0.0, None
            if best.uri != gold_rec.uri:
                return "outranked", best_sim, best
            if best_sim < threshold:
                return "below_threshold", best_sim, None
            return "conflict_1to1", best_sim, None
    return "not_in_scenario", 0.0, None


def main():
    gold = load_ground_truth()
    files = sorted(p.name for p in (BASE / "domains").glob("*.ttl"))
    domains = {f: load_domain(f) for f in files}
    emb = EmbeddingMatcher(MODEL_NAME, languages=("en", "fr"))

    matchers = {"embedding": (emb, False), "hybrid": (emb, True)}
    tuned, accepted = {}, {}
    for approach, (matcher, gate) in matchers.items():
        fn = (lambda a, b, t, m=matcher, g=gate:
              propose_mappings_hybrid(a, b, m, t, gate=g))
        best = evaluate_dense(fn, gold, domains,
                              [round(0.05 * i, 2) for i in range(1, 19)])
        tuned[approach] = best["threshold"]
        acc = set()
        for _, file_a, file_b in SCENARIOS:
            acc |= set(fn(domains[file_a], domains[file_b],
                          best["threshold"]))
        accepted[approach] = acc

    # merge with the published SMF per-pair table
    smf_csv = BASE.parent / "results" / "error_analysis.csv"
    smf_rows = {}
    if smf_csv.exists():
        with open(smf_csv) as fh:
            for row in csv.DictReader(fh):
                smf_rows[frozenset((row["class_a"], row["class_b"]))] = row

    rows = []
    for pair in sorted(gold, key=lambda p: sorted(p)):
        uri_a, uri_b = sorted(pair)
        rec_a = next(domains[f][uri_a] for f in files if uri_a in domains[f])
        rec_b = next(domains[f][uri_b] for f in files if uri_b in domains[f])
        row = {"class_a": rec_a.name, "class_b": rec_b.name,
               "anchor_a": (rec_a.sosa_ancestor or "-").split("/")[-1],
               "anchor_b": (rec_b.sosa_ancestor or "-").split("/")[-1]}
        smf = smf_rows.get(frozenset((rec_a.name, rec_b.name)), {})
        for old in ("direct", "bridge", "vector", "annotation"):
            row[old] = smf.get(old, "")
        for approach, (matcher, gate) in matchers.items():
            outcome, sim, rival = classify(pair, domains, matcher,
                                           tuned[approach],
                                           accepted[approach], gate)
            row[approach] = outcome
            row[f"{approach}_score"] = round(sim, 3)
            row[f"{approach}_top"] = rival.name if rival else ""
        rows.append(row)

    fields = (["class_a", "anchor_a", "class_b", "anchor_b",
               "direct", "bridge", "vector", "annotation"]
              + [f"{a}{s}" for a in DENSE
                 for s in ("", "_score", "_top")])
    with open(RESULTS / "embedding_error_analysis.csv", "w",
              newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print("tuned thresholds:", tuned)
    for approach in DENSE:
        tally = {}
        for row in rows:
            tally[row[approach]] = tally.get(row[approach], 0) + 1
        print(f"{approach:>10}: {tally}")

    bridge_misses = [r for r in rows if r["bridge"] != "recovered"]
    recovered_by_hybrid = [r for r in bridge_misses
                           if r["hybrid"] == "recovered"]
    print(f"\nbridge missed {len(bridge_misses)} reference pairs; hybrid "
          f"recovers {len(recovered_by_hybrid)} of them:")
    for r in recovered_by_hybrid:
        print(f"  {r['class_a']} <-> {r['class_b']} "
              f"(hybrid sim {r['hybrid_score']}, bridge outcome "
              f"'{r['bridge']}')")
    annotation_misses = [r for r in rows if r["annotation"] != "recovered"]
    rec_ann = [r for r in annotation_misses if r["hybrid"] == "recovered"]
    print(f"\nannotation missed {len(annotation_misses)} pairs; hybrid "
          f"recovers {len(rec_ann)} of them:")
    for r in rec_ann:
        print(f"  {r['class_a']} <-> {r['class_b']} (was "
              f"'{r['annotation']}' vs {r.get('annotation_top', '')})")

    hybrid_only = [r for r in rows
                   if r["hybrid"] == "recovered"
                   and all(r[a] != "recovered"
                           for a in ("bridge", "vector", "annotation"))]
    print(f"\npairs recovered ONLY by hybrid: {len(hybrid_only)}")
    for r in hybrid_only:
        print(f"  {r['class_a']} <-> {r['class_b']}")
    print(f"\nWrote {RESULTS / 'embedding_error_analysis.csv'}")


if __name__ == "__main__":
    main()
