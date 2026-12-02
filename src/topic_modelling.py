"""Topic modelling and topic evolution across monthly cohorts (GitSkills).

Pipeline (run the stages in order; each stage reads the previous one's output):

    python src/topic_modelling.py fit       # fit BERTopic once on the pooled sample
    python src/topic_modelling.py assign    # label every sampled skill with the fixed model
    python src/topic_modelling.py analyse   # proportions, entropy, outlier share, changes
    python src/topic_modelling.py plot      # figures -> figures/

Inputs (from the data pipeline):
    data/phase1/contents.parquet            text, sorted by content_hash (row = index)
    data/phase2/embeddings/shard_*.npz      BGE-M3 embeddings, same row order
    data/phase2/samples.npz                 B draws of N skills per cohort (row indices)
    data/phase2/pooled_sample.npz           one draw per cohort, pooled (rows, cohort, emb)
    data/phase2/languages.parquet           language label per row

Outputs go to data/topics/ and figures/.

Design choices (documented so the report can state them):
  * BERTopic is fitted ONCE on the pooled sample, so topics are fixed across cohorts.
  * Every sampled skill (including the pooled fit rows) is labelled by the same
    procedure, model.transform() on precomputed embeddings, so cohorts are labelled
    consistently. Agreement with the fit labels is reported as a sanity check.
  * Shares are computed over ALL sampled skills of a cohort; the outlier group
    (topic -1) is one of the shares and they sum to 1.
  * Entropy is Shannon entropy over the K fitted topics, outliers excluded, normalised
    by log K. Variants including the outlier group and with the Miller-Madow bias
    correction are also stored (small cohorts bias the plug-in estimate downwards).
  * Intervals are percentile intervals across the B equal-sized draws. They express
    resampling variability of the draw, not a confidence interval for the population
    share, and are degenerate (zero width) for cohorts smaller than N, where every draw
    contains all skills.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SEED = 20270
FIRST_COHORT, LAST_COHORT, PARTIAL_COHORT = "2025-10", "2026-07", "2026-07"
MAX_DOC_CHARS = 2000          # text given to c-TF-IDF (embeddings are precomputed)
OUTLIER = -1
NOT_ASSIGNED = -2             # marker for rows that were never labelled

UMAP_PARAMS = dict(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine")
HDBSCAN_PARAMS = dict(min_cluster_size=100, min_samples=10, metric="euclidean",
                      cluster_selection_method="eom")
# NB: BERTopic fits the vectorizer on ONE concatenated document PER TOPIC, so min_df counts
# topics, not skills. min_df > 1 would drop terms that are exclusive to a single topic, i.e.
# exactly the best labels. Vocabulary size is capped with max_features instead.
VECTORIZER_PARAMS = dict(stop_words="english", min_df=1, max_features=100_000, ngram_range=(1, 2))


def paths(root):
    root = Path(root)
    return dict(
        p1=root / "data/phase1", p2=root / "data/phase2",
        out=root / "data/topics", fig=root / "figures",
    )


# ------------------------------------------------------------------ helpers
def load_embeddings(p2):
    shards = sorted((p2 / "embeddings").glob("shard_*.npz"))
    assert shards, "no embedding shards found"
    return np.concatenate([np.load(s)["emb"] for s in shards])   # float16, (n, 1024)


def load_samples(p2):
    z = np.load(p2 / "samples.npz")
    return {k[1:]: z[k] for k in sorted(z.files)}                # {"2025-10": (B, n)}


def load_texts(p1, rows):
    """Texts of the given rows only, read in batches (contents.parquet is ~3 GB)."""
    import pyarrow.parquet as pq

    rows = np.asarray(rows)
    order = np.argsort(rows)
    sorted_rows = rows[order]
    out = [None] * len(rows)
    offset, ptr = 0, 0
    pf = pq.ParquetFile(p1 / "contents.parquet")
    for batch in pf.iter_batches(columns=["text"], batch_size=50_000):
        n = batch.num_rows
        hi = np.searchsorted(sorted_rows, offset + n)
        if hi > ptr:
            texts = batch.column(0).to_pylist()
            for j in range(ptr, hi):
                out[order[j]] = texts[sorted_rows[j] - offset]
            ptr = hi
        offset += n
    assert ptr == len(rows), "some rows were not found in contents.parquet"
    return out


def short_label(topic_id, terms, n=3):
    return f"T{topic_id}: " + ", ".join(terms[:n])


# --------------------------------------------------------------------- fit
def fit(a):
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    P = paths(a.root)
    P["out"].mkdir(parents=True, exist_ok=True)

    z = np.load(P["p2"] / "pooled_sample.npz")
    rows, cohort, emb = z["rows"], z["cohort"].astype(str), z["emb"].astype(np.float32)
    docs = [t[:MAX_DOC_CHARS] for t in load_texts(P["p1"], rows)]
    print(f"fitting on {len(rows):,} pooled skills, embedding dim {emb.shape[1]}")

    hdb = dict(HDBSCAN_PARAMS, min_cluster_size=a.min_cluster_size)
    model = BERTopic(
        embedding_model=None,                       # embeddings are precomputed
        umap_model=UMAP(random_state=SEED, **UMAP_PARAMS),
        hdbscan_model=HDBSCAN(prediction_data=True, **hdb),
        vectorizer_model=CountVectorizer(**VECTORIZER_PARAMS),
        calculate_probabilities=False,
        verbose=True,
    )
    topics, _ = model.fit_transform(docs, emb)
    topics = np.asarray(topics)

    # pickle keeps the UMAP + HDBSCAN models, which transform() needs.
    # (safetensors would drop them and change how new documents are assigned.)
    model.save(P["out"] / "bertopic_model.pkl", serialization="pickle")
    np.savez(P["out"] / "fit_topics.npz", rows=rows, cohort=cohort, topics=topics)

    # label table for manual verification of every topic
    lang = pd.read_parquet(P["p2"] / "languages.parquet", columns=["lang"])["lang"].to_numpy()
    info = model.get_topic_info()
    recs = []
    for tid in info["Topic"]:
        terms = [w for w, _ in model.get_topic(tid)][:10]
        reps = model.get_representative_docs(tid) or []
        members = lang[rows[topics == tid]]
        recs.append(dict(
            topic=int(tid), size=int((topics == tid).sum()),
            label=short_label(tid, terms) if tid != OUTLIER else "outliers",
            top_terms=", ".join(terms),
            share_en=float((members == "en").mean()) if len(members) else np.nan,
            rep_docs=" || ".join(d[:200].replace("\n", " ") for d in reps[:3]),
        ))
    pd.DataFrame(recs).to_csv(P["out"] / "topic_labels.csv", index=False)

    n_topics = int(topics.max() + 1) if (topics >= 0).any() else 0
    print(f"{n_topics} topics, outlier share in fit sample {(topics == OUTLIER).mean():.1%}")
    (P["out"] / "fit_params.json").write_text(json.dumps(dict(
        seed=SEED, umap=UMAP_PARAMS, hdbscan=hdb, vectorizer=VECTORIZER_PARAMS,
        n_pooled=int(len(rows)), n_topics=n_topics), indent=2, default=str))


# ------------------------------------------------------------------ assign
def assign(a):
    from bertopic import BERTopic

    P = paths(a.root)
    model = BERTopic.load(P["out"] / "bertopic_model.pkl")
    samples = load_samples(P["p2"])
    needed = np.unique(np.concatenate([S[: a.draws].ravel() for S in samples.values()]))
    emb = load_embeddings(P["p2"])
    print(f"labelling {len(needed):,} distinct sampled skills (first {a.draws} draws/cohort)")

    topics = np.full(len(emb), NOT_ASSIGNED, dtype=np.int32)
    for i in range(0, len(needed), a.batch):
        idx = needed[i : i + a.batch]
        # transform() requires `documents`, but with precomputed embeddings the text
        # is not used for assignment, so placeholders avoid loading the corpus.
        t, _ = model.transform([""] * len(idx), embeddings=emb[idx].astype(np.float32))
        topics[idx] = np.asarray(t, dtype=np.int32)
        print(f"  {min(i + a.batch, len(needed)):,}/{len(needed):,}", end="\r")
    np.save(P["out"] / "topics_all.npy", topics)

    # sanity check: transform() labels vs the labels from the fit itself
    f = np.load(P["out"] / "fit_topics.npz")
    agree = float((topics[f["rows"]] == f["topics"]).mean())
    print(f"\nagreement transform vs fit labels on the pooled rows: {agree:.1%}")
    (P["out"] / "assign_meta.json").write_text(json.dumps(
        dict(draws=a.draws, n_labelled=int(len(needed)), fit_agreement=agree), indent=2))


# ----------------------------------------------------------------- metrics
def shannon(counts, miller_madow=False):
    n = counts.sum()
    p = counts[counts > 0] / n
    h = -(p * np.log(p)).sum()
    if miller_madow:
        h += (len(p) - 1) / (2 * n)
    return float(h)


def analyse(a):
    P = paths(a.root)
    P["out"].mkdir(parents=True, exist_ok=True)
    samples = load_samples(P["p2"])
    topics = np.load(P["out"] / "topics_all.npy")
    meta = json.loads((P["out"] / "assign_meta.json").read_text())
    labels = pd.read_csv(P["out"] / "topic_labels.csv").set_index("topic")["label"].to_dict()
    K = int(max(t for t in labels if t >= 0) + 1)
    cohorts = list(samples)
    B = min(meta["draws"], min(S.shape[0] for S in samples.values()))
    lang = None
    if a.english_only:
        lang = pd.read_parquet(P["p2"] / "languages.parquet", columns=["lang"])["lang"].to_numpy()

    # Plug-in entropy is biased downwards for small samples, and Oct/Nov are smaller than N.
    # Size-matched entropy re-computes it on n_match skills per draw (the smallest cohort).
    n_match = min(int((lang[S[0]] == "en").sum()) if lang is not None else len(S[0])
                  for S in samples.values())
    rng = np.random.default_rng(SEED)

    props = np.zeros((len(cohorts), B, K + 1))       # column 0 = outliers, 1..K = topics 0..K-1
    recs = []
    for ci, c in enumerate(cohorts):
        S = samples[c][:B]
        degenerate = bool((S == S[0]).all())         # cohort smaller than N: all draws identical
        for b in range(B):
            idx = S[b]
            if lang is not None:
                idx = idx[lang[idx] == "en"]
            t = topics[idx]
            assert (t != NOT_ASSIGNED).all(), "unlabelled rows in a draw; re-run assign"
            counts = np.bincount(t + 1, minlength=K + 1).astype(float)
            props[ci, b] = counts / counts.sum()
            tc = counts[1:]
            logk = np.log(K)
            sub = rng.choice(idx, n_match, replace=False)
            tcm = np.bincount(topics[sub] + 1, minlength=K + 1)[1:].astype(float)
            recs.append(dict(
                cohort=c, draw=b, n=int(counts.sum()), degenerate=degenerate,
                outlier_share=counts[0] / counts.sum(),
                entropy_norm=shannon(tc) / logk,
                entropy_norm_mm=shannon(tc, True) / logk,
                entropy_norm_matched=shannon(tcm) / logk,
                entropy_incl_outlier_norm=shannon(counts) / np.log(K + 1),
            ))
    sfx = "_en" if a.english_only else ""
    draws = pd.DataFrame(recs)
    draws.to_csv(P["out"] / f"metrics_by_draw{sfx}.csv", index=False)

    def q(x, p):
        return np.percentile(x, p)

    summ = draws.groupby("cohort").agg(
        n=("n", "mean"), degenerate=("degenerate", "first"),
        **{f"{m}_{s}": (m, f) for m in
           ["outlier_share", "entropy_norm", "entropy_norm_mm", "entropy_norm_matched",
            "entropy_incl_outlier_norm"]
           for s, f in [("mean", "mean"), ("lo", lambda x: q(x, 2.5)), ("hi", lambda x: q(x, 97.5))]},
    ).reset_index()
    summ["partial"] = summ["cohort"] == PARTIAL_COHORT
    summ.to_csv(P["out"] / f"metrics_by_cohort{sfx}.csv", index=False)

    # topic proportions per cohort (mean and interval over draws)
    rows = []
    for ci, c in enumerate(cohorts):
        for k in range(K + 1):
            x = props[ci, :, k]
            rows.append(dict(cohort=c, topic=k - 1, share_mean=x.mean(),
                             share_lo=q(x, 2.5), share_hi=q(x, 97.5)))
    shares = pd.DataFrame(rows)
    labels.setdefault(OUTLIER, "outliers")
    shares["label"] = shares["topic"].map(labels)
    shares.to_csv(P["out"] / f"topic_share_by_cohort{sfx}.csv", index=False)

    # largest changes first -> last cohort (draw b of one cohort paired with draw b of the other)
    i0, i1 = cohorts.index(a.first), cohorts.index(a.last)
    delta = props[i1] - props[i0]                    # (B, K+1)
    ch = pd.DataFrame(dict(
        topic=np.arange(-1, K), share_first=props[i0].mean(0), share_last=props[i1].mean(0),
        delta_mean=delta.mean(0), delta_lo=np.percentile(delta, 2.5, axis=0),
        delta_hi=np.percentile(delta, 97.5, axis=0)))
    ch["label"] = ch["topic"].map(labels)
    n_by_cohort = draws.groupby("cohort")["n"].mean()
    ch["count_first"] = ch["share_first"] * n_by_cohort[a.first]   # skills behind the first share
    ch["count_last"] = ch["share_last"] * n_by_cohort[a.last]
    ch["abs_delta"] = ch["delta_mean"].abs()
    ch = ch.sort_values("abs_delta", ascending=False).drop(columns="abs_delta")
    ch.to_csv(P["out"] / f"topic_changes_{a.first}_{a.last}{sfx}.csv", index=False)
    print(summ.round(3).to_string(index=False))
    print("\ntop changes:\n", ch.head(10).round(4).to_string(index=False))


# -------------------------------------------------------------------- plot
def plot(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    P = paths(a.root)
    P["fig"].mkdir(parents=True, exist_ok=True)
    sfx = "_en" if a.english_only else ""
    shares = pd.read_csv(P["out"] / f"topic_share_by_cohort{sfx}.csv")
    summ = pd.read_csv(P["out"] / f"metrics_by_cohort{sfx}.csv")
    ch = pd.read_csv(P["out"] / f"topic_changes_{a.first}_{a.last}{sfx}.csv")
    cohorts = list(summ["cohort"])
    x = np.arange(len(cohorts))
    ix_partial = [i for i, c in enumerate(cohorts) if c == PARTIAL_COHORT]
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

    def mark_partial(ax):
        for i in ix_partial:
            ax.axvspan(i - 0.5, i + 0.5, color="0.9", zorder=0)

    # Fig 1: shares of the topics with the largest change
    top = ch[ch["topic"] >= 0].head(a.top)["topic"].tolist()
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    mark_partial(ax)
    for t in top:
        s = shares[shares["topic"] == t].set_index("cohort").loc[cohorts]
        ax.plot(x, s["share_mean"] * 100, marker="o", ms=2.5, lw=1,
                label=s["label"].iloc[0][:28])
        ax.fill_between(x, s["share_lo"] * 100, s["share_hi"] * 100, alpha=0.15)
    ax.set_xticks(x, cohorts, rotation=60, ha="right")
    ax.set_ylabel("share of cohort (%)")
    ax.legend(fontsize=5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(P["fig"] / f"topic_share_evolution{sfx}.pdf", bbox_inches="tight")
    fig.savefig(P["fig"] / f"topic_share_evolution{sfx}.png", dpi=200, bbox_inches="tight")

    # Fig 2: size-matched entropy and outlier share (plug-in entropy is biased for small cohorts)
    short = [c[2:] for c in cohorts]                     # "2025-10" -> "25-10"
    fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.9), sharex=True)
    for ax, col, ttl, ylim in [
        (axs[0], "entropy_norm_matched", "normalised topic entropy\n(size-matched)", (0.85, 1.0)),
        (axs[1], "outlier_share", "outlier share", (0.40, 0.55)),
    ]:
        mark_partial(ax)
        ax.plot(x, summ[f"{col}_mean"], marker="o", ms=2.5, lw=1)
        ax.fill_between(x, summ[f"{col}_lo"], summ[f"{col}_hi"], alpha=0.2)
        ax.set_ylim(*ylim)
        ax.set_title(ttl, fontsize=7)
        ax.set_xticks(x, short, rotation=60, ha="right", fontsize=6)
    fig.tight_layout()
    fig.savefig(P["fig"] / f"topic_entropy_outliers{sfx}.pdf", bbox_inches="tight")
    fig.savefig(P["fig"] / f"topic_entropy_outliers{sfx}.png", dpi=200, bbox_inches="tight")

    # Fig 3: largest share changes first -> last
    sel = ch[ch["topic"] >= 0].head(a.top * 2).iloc[::-1]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    err = np.vstack([sel["delta_mean"] - sel["delta_lo"], sel["delta_hi"] - sel["delta_mean"]])
    ax.barh(range(len(sel)), sel["delta_mean"] * 100, xerr=err * 100, height=0.6, capsize=1.5)
    ax.set_yticks(range(len(sel)), [s[:30] for s in sel["label"]], fontsize=5)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel(f"change in share, {a.first} to {a.last} (pp)")
    fig.savefig(P["fig"] / f"topic_share_changes{sfx}.pdf", bbox_inches="tight")
    fig.savefig(P["fig"] / f"topic_share_changes{sfx}.png", dpi=200, bbox_inches="tight")
    print("figures written to", P["fig"])


# --------------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("stage", choices=["fit", "assign", "analyse", "plot"])
    ap.add_argument("--root", default=str(ROOT), help="repository root")
    ap.add_argument("--min-cluster-size", type=int, default=HDBSCAN_PARAMS["min_cluster_size"])
    ap.add_argument("--draws", type=int, default=100, help="draws per cohort to label/analyse")
    ap.add_argument("--batch", type=int, default=20_000)
    ap.add_argument("--first", default=FIRST_COHORT)
    ap.add_argument("--last", default=LAST_COHORT)
    ap.add_argument("--top", type=int, default=6, help="topics shown in the figures")
    ap.add_argument("--english-only", action="store_true",
                    help="restrict sampled skills to English (robustness)")
    a = ap.parse_args()
    {"fit": fit, "assign": assign, "analyse": analyse, "plot": plot}[a.stage](a)


if __name__ == "__main__":
    main()
