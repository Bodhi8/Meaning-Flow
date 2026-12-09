"""Smoke tests for SemanticGraph on pre-computed embeddings.

No embedding model is downloaded: each test builds well-separated synthetic topic
clusters, so the expected clusters and gaps are known in advance.
"""

import numpy as np
import pytest

from meaningflow import Cluster, GapCluster, SemanticGraph

DIM = 32
TOPICS = {
    "dogs": ["puppy training tips", "best dog food", "dog leash guide", "walking your dog"],
    "cats": ["cat litter reviews", "kitten care basics", "cat scratching post", "feeding cats"],
    "fish": ["aquarium setup", "goldfish care", "fish tank filter", "betta fish food"],
}


def _corpus(topics, per_topic=40, seed=0):
    """Texts and embeddings with one tight, well-separated cluster per topic."""
    rng = np.random.default_rng(seed)
    centers = {name: rng.normal(size=DIM) * 10 for name in TOPICS}
    texts, rows = [], []
    for name in topics:
        phrases = TOPICS[name]
        for i in range(per_topic):
            texts.append(phrases[i % len(phrases)])
            rows.append(centers[name] + rng.normal(scale=0.3, size=DIM))
    return texts, np.vstack(rows)


def _graph(topics, **kwargs):
    texts, emb = _corpus(topics, seed=kwargs.pop("seed", 0))
    params = dict(min_cluster_size=10, min_samples=5, umap_n_neighbors=15, umap_n_components=5)
    params.update(kwargs)
    return SemanticGraph(texts=texts, embeddings=emb, **params).fit()


def test_fit_finds_one_cluster_per_topic():
    sg = _graph(["dogs", "cats", "fish"])
    assert sg.n_clusters == 3
    assert 0.0 <= sg.noise_ratio < 0.2
    assert all(isinstance(c, Cluster) for c in sg.clusters)
    assert sum(c.size for c in sg.clusters) + round(sg.noise_ratio * 120) == 120


def test_coverage_gap_is_the_missing_topic():
    demand = _graph(["dogs", "cats", "fish"])
    supply = _graph(["dogs", "cats"])
    gaps = demand.coverage_gaps(reference=supply, similarity_threshold=0.55)
    assert len(gaps) >= 1
    assert all(isinstance(g, GapCluster) for g in gaps)
    gap_terms = " ".join(" ".join(g.top_terms) for g in gaps)
    assert any(word in gap_terms for word in ("fish", "aquarium", "goldfish", "betta", "tank"))


def test_unfitted_graph_raises():
    texts, emb = _corpus(["dogs"])
    sg = SemanticGraph(texts=texts, embeddings=emb)
    with pytest.raises(RuntimeError):
        sg.coverage_gaps(reference=sg)


def test_package_version_matches_pyproject():
    from pathlib import Path

    tomllib = pytest.importorskip("tomllib")

    import meaningflow

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    version = tomllib.loads(pyproject.read_text())["project"]["version"]
    assert meaningflow.__version__ == version
