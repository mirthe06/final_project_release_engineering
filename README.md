# final_project_release_engineering

Final Project Release Engineering November 2026

First make a new virtual environment, then use pip install -r requirements.txt to download the requirements for this project.

To get all the data, run Data_processing and Robustness notebooks. Do not run embeddings, unless you have a very powerful computer. It works on google colab, but for 2 out of 21 shards, it can already take 23 hours.

## Topic modelling (RQ1, topic composition)

Requires the outputs of the data pipeline: `data/phase1/contents.parquet` and `data/phase2/` (`embeddings/shard_*.npz`, `samples.npz`, `pooled_sample.npz`, `languages.parquet`). 

Run from the repository root, in this order:

    python src/topic_modelling.py fit        # fit BERTopic once on the pooled sample
    python src/topic_modelling.py assign     # label all sampled skills with the fixed model
    python src/topic_modelling.py analyse    # topic shares, entropy, outlier share, share changes
    python src/topic_modelling.py plot       # figures

Robustness variants: add `--english-only` to `analyse` and `plot`; `--last 2026-06` excludes the partial July cohort from the first-to-last comparison.

Outputs: tables in `data/topics/` (e.g. `topic_labels.csv`, `topic_changes_2025-10_2026-07.csv`), figures in `figures/`.