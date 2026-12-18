"""Dense multilingual sentence-embedding matchers for semantic IoT mediation.

This module extends the four classical mediation mechanisms of the Semantic
Mediation Framework (SMF, Hassaoui et al., ICAITC 2026,
doi:10.5281/zenodo.24699076) with two new ones:

  embedding  - cosine similarity over dense sentence-embedding surfaces
               (camelCase class name, EN/FR labels, EN definition, SOSA
               anchor term), encoded by paraphrase-multilingual-MiniLM-L12-v2.
  hybrid     - the SMF bridge-ontology gate (shared W3C SOSA ancestor)
               combined with embedding-based candidate ranking.

Design rules:
  * the SMF repository is imported, never modified, so the matching and
    scoring protocol is byte-identical to the companion paper;
  * embeddings are computed once and cached under results/, so every run of
    the evaluation pipeline is deterministic up to float rounding;
  * no result is hard-coded: every score is computed from the SMF .ttl
    assets and the released ground-truth alignments.
"""
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from rdflib import Graph
from rdflib.namespace import OWL, RDF, RDFS, SKOS

# --- Locate the unmodified SMF repository ---------------------------------
_HERE = Path(__file__).resolve()


def _find_smf():
    """First folder that actually holds the SMF harness.

    Order: $SMF_ROOT, a checkout vendored in this project, then the folders
    next to this project and their subfolders, so a plain `git clone` of SMF
    beside this repository is enough.
    """
    candidates = []
    env = os.environ.get("SMF_ROOT")
    if env:
        candidates.append(Path(env))
    candidates.append(_HERE.parent / "SemanticMediationFramework")
    grandparent = _HERE.parent.parent
    if grandparent.is_dir():
        candidates += [p for d in sorted(grandparent.iterdir()) if d.is_dir()
                       for p in (d, d / "SemanticMediationFramework")]
    for candidate in candidates:
        if (candidate / "mediation_approaches.py").exists():
            return candidate
    raise SystemExit(
        "SMF repository not found. Clone it next to this project with:\n"
        "  git clone https://github.com/hassalilo/SemanticMediationFramework\n"
        "or point the SMF_ROOT environment variable at an existing checkout."
    )


SMF_ROOT = _find_smf()
sys.path.insert(0, str(SMF_ROOT))

from mediation_approaches import (  # noqa: E402
    BASE, TfidfMatcher, _sosa_closure, fuzzy_dice, load_domain,
    load_ground_truth, propose_mappings,
)

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
RESULTS = _HERE.parent / "results"


def _cache_paths(languages):
    tag = "-".join(languages)
    return (RESULTS / f"embedding_cache_{tag}.npz",
            RESULTS / f"embedding_cache_{tag}.json")


def split_camel(name):
    """'EnergyMeter' -> 'Energy Meter' (same rule as SMF tokenization)."""
    return re.sub(r"([a-z])([A-Z])", r"\1 \2", name)


def load_raw_surfaces():
    """Raw (untokenized) annotation surface of every class of the corpus.

    Returns {uri: {"name", "labels_en", "labels_fr", "definition",
                   "anchor", "ontology"}}.
    """
    surfaces = {}
    for path in sorted((BASE / "domains").glob("*.ttl")):
        graph = Graph()
        graph.parse(path, format="turtle")
        for cls in graph.subjects(RDF.type, OWL.Class):
            if not str(cls).startswith("http://example.org/ontology/"):
                continue
            labels = [str(l) for l in graph.objects(cls, RDFS.label)]
            labels_en = [str(l) for l in graph.objects(cls, RDFS.label)
                         if getattr(l, "language", None) == "en"]
            labels_fr = [str(l) for l in graph.objects(cls, RDFS.label)
                         if getattr(l, "language", None) == "fr"]
            definitions = [str(d) for d in graph.objects(cls, SKOS.definition)]
            anchor = _sosa_closure(graph, cls)
            surfaces[str(cls)] = {
                "name": str(cls).split("#")[-1],
                "labels_en": labels_en or labels,
                "labels_fr": labels_fr,
                "definition": " ".join(definitions),
                "anchor": anchor.split("/")[-1] if anchor else "",
                "ontology": path.name,
            }
    return surfaces


def surface_text(surface, languages=("en", "fr")):
    """Single document string per class, mirroring the SMF 'annotation'
    token surface (name + labels + definition + SOSA anchor term)."""
    parts = [split_camel(surface["name"])]
    parts.extend(surface["labels_en"])
    if "fr" in languages:
        parts.extend(surface["labels_fr"])
    if surface["definition"]:
        parts.append(surface["definition"])
    if surface["anchor"]:
        parts.append(split_camel(surface["anchor"]))
    return ". ".join(p for p in parts if p)


def _corpus_hash(texts):
    digest = hashlib.sha256()
    for uri, text in texts:
        digest.update(uri.encode())
        digest.update(b"\x00")
        digest.update(text.encode())
        digest.update(b"\x00")
    return digest.hexdigest()


class EmbeddingMatcher:
    """Cosine similarity over multilingual sentence-embedding surfaces.

    Drop-in replacement for the SMF matcher interface: similarity(rec_a,
    rec_b) -> float in [-1, 1]. Vectors are L2-normalised once at load time,
    so online matching reduces to a 384-dimensional dot product, exactly
    like the SMF TF-IDF matcher reduces to a sparse dot product.
    """

    def __init__(self, model_name=MODEL_NAME, languages=("en", "fr"),
                 use_cache=True):
        self.model_name = model_name
        self.languages = languages
        surfaces = load_raw_surfaces()
        self.uris = sorted(surfaces)
        texts = [(uri, surface_text(surfaces[uri], languages))
                 for uri in self.uris]
        corpus_hash = _corpus_hash(texts)
        self.encode_seconds = 0.0
        cache_npz, cache_json = _cache_paths(languages)

        if use_cache and cache_npz.exists() and cache_json.exists():
            meta = json.loads(cache_json.read_text())
            if (meta.get("model") == model_name
                    and meta.get("languages") == list(languages)
                    and meta.get("corpus_hash") == corpus_hash):
                data = np.load(cache_npz)
                self.vectors = {uri: data[uri] for uri in self.uris}
                self.encode_seconds = meta.get("encode_seconds", 0.0)
                return

        from sentence_transformers import SentenceTransformer
        start = time.perf_counter()
        model = SentenceTransformer(model_name, device="cpu")
        matrix = model.encode([t for _, t in texts], batch_size=32,
                              convert_to_numpy=True,
                              normalize_embeddings=True,
                              show_progress_bar=False)
        self.encode_seconds = time.perf_counter() - start
        self.vectors = {uri: matrix[i].astype(np.float32)
                        for i, (uri, _) in enumerate(texts)}

        RESULTS.mkdir(exist_ok=True)
        np.savez(cache_npz, **self.vectors)
        cache_json.write_text(json.dumps({
            "model": model_name, "languages": list(languages),
            "corpus_hash": corpus_hash,
            "encode_seconds": round(self.encode_seconds, 3),
            "n_classes": len(self.uris),
        }, indent=2))

    def similarity(self, rec_a, rec_b):
        vec_a = self.vectors.get(rec_a.uri)
        vec_b = self.vectors.get(rec_b.uri)
        if vec_a is None or vec_b is None:
            return 0.0
        return float(np.dot(vec_a, vec_b))


def propose_mappings_hybrid(classes_a, classes_b, matcher, threshold,
                            gate=True):
    """Byte-faithful port of SMF propose_mappings() with a pluggable dense
    matcher and the bridge-ontology SOSA gate.

    With gate=False and a TfidfMatcher this must reproduce SMF 'vector'
    exactly, and with gate=True and a Dice-over-labels/definitions matcher
    it must reproduce SMF 'bridge' exactly; validate_harness.py checks both.
    """
    scored = []
    for a in classes_a.values():
        if a.sosa_ancestor is None:
            continue
        best, best_sim = None, 0.0
        for b in classes_b.values():
            if gate and b.sosa_ancestor != a.sosa_ancestor:
                continue
            sim = matcher.similarity(a, b)
            if sim > best_sim:
                best, best_sim = b.uri, sim
        if best is not None and best_sim >= threshold:
            scored.append((best_sim, a.uri, best))
    scored.sort(reverse=True)
    taken_a, taken_b, mapping = set(), set(), []
    for sim, src, dst in scored:
        if src in taken_a or dst in taken_b:
            continue
        taken_a.add(src)
        taken_b.add(dst)
        mapping.append(frozenset((src, dst)))
    return mapping


class DiceBridgeMatcher:
    """fuzzy_dice over the SMF bridge surface (labels + definitions), wrapped
    in the matcher interface -- used only to validate that
    propose_mappings_hybrid reproduces SMF 'bridge' byte for byte."""

    def similarity(self, rec_a, rec_b):
        return fuzzy_dice(rec_a.label_tokens | rec_a.def_tokens,
                          rec_b.label_tokens | rec_b.def_tokens)
