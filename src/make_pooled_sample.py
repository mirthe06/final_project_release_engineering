"""Rebuild data/phase2/pooled_sample.npz from samples.npz and the embedding shards.

Same procedure as the pooled-sample cell of notebooks/Embeddings.ipynb: draw 0 of every
cohort, concatenated in cohort order. Run from the repository root:

    python src/make_pooled_sample.py
"""
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
p2 = root / "data/phase2"

z = np.load(p2 / "samples.npz")
cohorts = sorted(k[1:] for k in z.files)                 # keys are "c2025-10", ...
rows = np.concatenate([z[f"c{c}"][0] for c in cohorts])
cohort = np.concatenate([[c] * z[f"c{c}"].shape[1] for c in cohorts])

shards = sorted((p2 / "embeddings").glob("shard_*.npz"))
emb = np.concatenate([np.load(s)["emb"] for s in shards])
print(f"{len(rows):,} pooled rows from {len(cohorts)} cohorts, embeddings {emb.shape}")

np.savez_compressed(p2 / "pooled_sample.npz", rows=rows, cohort=cohort, emb=emb[rows])
