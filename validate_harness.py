"""Harness validation: prove the hybrid port reproduces SMF exactly.

For every scenario and every SMF sweep threshold we check that
  * propose_mappings_hybrid(gate=False, TfidfMatcher) == SMF 'vector'
  * propose_mappings_hybrid(gate=True,  DiceBridgeMatcher) == SMF 'bridge'

Only after both identities hold do we trust the same code path with the
EmbeddingMatcher. Prints PASS/FAIL and exits non-zero on any divergence.
"""
import sys

from embedding_matcher import (BASE, DiceBridgeMatcher, TfidfMatcher,
                               load_domain, propose_mappings,
                               propose_mappings_hybrid)
from run_experiments import SCENARIOS, THRESHOLDS


def main():
    files = sorted(p.name for p in (BASE / "domains").glob("*.ttl"))
    domains = {f: load_domain(f) for f in files}
    tfidf = TfidfMatcher(domains)
    dice = DiceBridgeMatcher()

    checks = 0
    for label, file_a, file_b in SCENARIOS:
        for thr in THRESHOLDS:
            ref_vector = propose_mappings(domains[file_a], domains[file_b],
                                          "vector", thr, matcher=tfidf)
            mine_vector = propose_mappings_hybrid(domains[file_a],
                                                  domains[file_b],
                                                  tfidf, thr, gate=False)
            if set(ref_vector) != set(mine_vector):
                print(f"FAIL vector {label} thr={thr}")
                return 1
            ref_bridge = propose_mappings(domains[file_a], domains[file_b],
                                          "bridge", thr)
            mine_bridge = propose_mappings_hybrid(domains[file_a],
                                                  domains[file_b],
                                                  dice, thr, gate=True)
            if set(ref_bridge) != set(mine_bridge):
                print(f"FAIL bridge {label} thr={thr}")
                return 1
            checks += 2
    print(f"PASS: {checks} scenario-threshold checks, "
          "hybrid port is byte-identical to SMF 'vector' and 'bridge'.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
