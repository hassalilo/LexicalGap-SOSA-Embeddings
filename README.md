# Closing the Lexical Gap — replication package

Code, cached embeddings and result tables for the paper **“Closing the Lexical Gap:
Hybrid SOSA-Gated Sentence Embeddings for Cross-Domain IoT Ontology Mediation”**
(A. Hassaoui, M. Atmani, M. Amad).

The paper adds two mediation mechanisms to the **Semantic Mediation Framework (SMF)**,
the replication package of our ICAITC 2026 paper:

* `embedding` — cosine similarity over dense multilingual sentence-embedding surfaces;
* `hybrid` — the SMF bridge-ontology gate (shared W3C SOSA ancestor) combined with
  embedding-based candidate ranking.

Nothing here forks or edits SMF: the ontologies, the 27 expert reference alignments and
the scoring harness are **imported unmodified**, so the comparison against the published
TF-IDF baselines is byte-identical to the companion paper.

## Requirements

* Python 3.14 (tested on 3.14.7), CPU only — no GPU is needed;
* `pip install -r requirements.txt` (pinned versions that produced the reported numbers);
* the SMF repository, cloned next to this project (or pointed to by `SMF_ROOT`):

```bash
git clone https://github.com/hassalilo/SemanticMediationFramework
git clone https://github.com/hassalilo/LexicalGap-SOSA-Embeddings
```

Expected layout:

```
workdir/
├── SemanticMediationFramework/     # imported as-is, never modified
└── LexicalGap-SOSA-Embeddings/     # this repository
```

## Self-test (needs no model download)

```bash
python validate_harness.py
```

Expected output on the committed data:

```
PASS: 110 scenario-threshold checks, hybrid port is byte-identical to SMF 'vector' and 'bridge'.
```

That test is what licenses every comparison in the paper: the `hybrid` code path, run
with the SMF TF-IDF matcher and the gate switched off, must return exactly the SMF
`vector` alignment, and with the gate and the bridge matcher exactly the SMF `bridge`
alignment — for all five scenarios at all eleven reference thresholds, hence 110 checks.

## Full replay

| # | Script | Produces |
|---|--------|----------|
| 1 | `validate_harness.py` | harness identity check (exit code only) |
| 2 | `run_embedding_experiments.py` | `results/embedding_results.csv`, `embedding_per_scenario.csv`, `embedding_overhead_runs.csv`, `embedding_run_meta.json` |
| 3 | `embedding_sensitivity.py` | `results/embedding_sensitivity.csv`, `fig_sensitivity_embeddings.{pdf,png}` |
| 4 | `embedding_error_analysis.py` | `results/embedding_error_analysis.csv` |
| 5 | `paper_figures.py` | `fig_pipeline`, `fig_ablation2x2`, `fig_heatmap` + `paper_figure_stats.json` |
| 6 | `tradeoff_figure_embeddings.py` | `fig_tradeoff_embeddings.{pdf,png}` |

Step 2 encodes the 60 class surfaces with `paraphrase-multilingual-MiniLM-L12-v2`
(≈100 MB download on first use, CPU inference ≈11 s for the whole corpus). The vectors
used in the paper are committed as `results/embedding_cache_en.npz` and
`embedding_cache_en-fr.npz`, so the evaluation tables can be regenerated without the
download; the cache is validated against a SHA-256 hash of the corpus before use.

## Numbers this package reproduces

From `results/embedding_results.csv`:

| approach | threshold | precision | recall | F1 | overhead vs direct |
|----------|-----------|-----------|--------|------|--------------------|
| direct | 0.45 | 0.400 | 0.074 | 0.125 | 100.0 % |
| vector (TF-IDF) | 0.05 | 0.645 | 0.741 | 0.690 | 3.0 % |
| annotation (full semantics) | 0.05 | 0.727 | 0.889 | 0.800 | 2539.5 % |
| embedding (ungated) | 0.05 | 0.586 | 0.630 | 0.607 | 2.2 % |
| **hybrid (SOSA gate + embeddings)** | 0.05 | 0.692 | 1.000 | **0.818** | **0.4 %** |

Three findings are load-bearing, and all three are recomputed from the committed tables
(`embedding_results.csv`, `embedding_sensitivity.csv`): dense embeddings alone *lose* to
TF-IDF (0.607 vs 0.690); the SOSA gate alone buys +0.022 while on dense vectors it buys
+0.211; and F1 stays flat across gate thresholds 0.05–0.35, so the result is not a tuned
operating point.

The manuscript-level audit (56 checks tying every number in the prose to these tables)
runs against the LaTeX source, so it is kept out of the code release; the tables above
are the same values it compares.

## Data availability

`results/` contains every table cited in the paper. The benchmark assets (7 domain
ontologies, 60 classes, 5 cross-domain scenarios, 27 `skos:closeMatch` gold pairs) are
not duplicated here — they live in the SMF release
([DOI 10.5281/zenodo.24699076](https://doi.org/10.5281/zenodo.24699076)).

## License and citation

MIT — see [LICENSE](LICENSE). Please cite the paper and the software
([CITATION.cff](CITATION.cff)).
