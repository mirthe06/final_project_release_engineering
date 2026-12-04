# final_project_release_engineering

Final Project Release Engineering November 2026

First make a new virtual environment, then use pip install -r requirements.txt to download the requirements for this project.

## Pre-processing
Set download to True if you do not have the start data to replicate. After that, keep it on false. 
Running the processing and robustness notebook both take approximately half an hour, do not run embeddings unless you have a good GPU or implement the code to use it on a device like Google Colab. Simple computers can not properly process the shards, and thus can take more than half a day per shard. 

## Topic modelling (RQ1, topic composition)

Requires the outputs of the data pipeline: `data/phase1/contents.parquet` and `data/phase2/` (`embeddings/shard_*.npz`, `samples.npz`, `pooled_sample.npz`, `languages.parquet`). 

Run from the repository root, in this order:

    python src/topic_modelling.py fit        # fit BERTopic once on the pooled sample
    python src/topic_modelling.py assign     # label all sampled skills with the fixed model
    python src/topic_modelling.py analyse    # topic shares, entropy, outlier share, share changes
    python src/topic_modelling.py plot       # figures

Robustness variants: add `--english-only` to `analyse` and `plot`; `--last 2026-06` excludes the partial July cohort from the first-to-last comparison.

Outputs: tables in `data/topics/` (e.g. `topic_labels.csv`, `topic_changes_2025-10_2026-07.csv`), figures in `figures/`.
