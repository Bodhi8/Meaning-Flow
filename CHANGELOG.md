# Changelog

## 0.2.0 (2026-12-09)

- First release on PyPI as `meaningflow`, published by a trusted-publishing workflow.
- Fixed `SemanticGraph.fit()`, which raised `RuntimeError` whenever it found a cluster:
  the graph stage called `cluster_similarities()`, which refuses to run before `fit()`
  finishes. The graph stage now uses an internal helper.
- Added tests on synthetic embeddings with known topics (no model download) and CI on
  Python 3.10 to 3.13.
- `pyproject.toml` version now matches `meaningflow.__version__` (0.2.0); minimum
  Python is 3.10.
- Removed `meaning-flow-update/`, an older copy of the 0.1.0 package.
