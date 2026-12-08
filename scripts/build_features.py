"""Bước 2: xây dựng đặc trưng TF-IDF, FastText và embedding PhoBERT.

Mọi bộ biểu diễn chỉ được fit/suy diễn theo train pipeline để tránh rò rỉ dữ liệu.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.features.fasttext import mean_pool, train_fasttext
from src.features.phobert import extract_phobert_features
from src.features.tf_idf import build_tfidf, save_tfidf
from src.utils.config import load_config, resolve, set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    tok_col, label_col = cfg["dataset"]["tokenized_column"], cfg["dataset"]["label_column"]
    proc, feat, art = resolve(cfg, "processed_dir"), resolve(cfg, "features_dir"), resolve(cfg, "artifacts_dir") / "features"
    feat.mkdir(parents=True, exist_ok=True)
    art.mkdir(parents=True, exist_ok=True)

    parts = {n: pd.read_csv(proc / f"{n}.csv") for n in ("train", "val", "test")}
    texts = {n: d[tok_col].astype(str).tolist() for n, d in parts.items()}
    tokens = {n: [t.split() for t in v] for n, v in texts.items()}
    for n, d in parts.items():
        np.save(feat / f"y_{n}.npy", d[label_col].to_numpy())

    # ---- TF-IDF ----
    vec = build_tfidf(cfg["tfidf"])
    X_train = vec.fit_transform(texts["train"])
    save_tfidf(vec, X_train, art / "tfidf_vectorizer.joblib", feat / "X_train_tfidf.npz")
    for n in ("val", "test"):
        sp.save_npz(feat / f"X_{n}_tfidf.npz", vec.transform(texts[n]))
    print(f"TF-IDF vocab_size = {len(vec.vocabulary_)}")

    # ---- FastText ----
    ft = train_fasttext(tokens["train"], cfg["fasttext"], cfg["seed"])
    ft.save(str(art / "fasttext.model"))
    for n in ("train", "val", "test"):
        np.save(feat / f"X_{n}_fasttext.npy", mean_pool(ft, tokens[n]))

    # ---- PhoBERT embeddings (cho các bộ phân loại ML) ----
    pb = cfg["phobert"]
    for n in ("train", "val", "test"):
        np.save(
            feat / f"X_{n}_phobert.npy",
            extract_phobert_features(
                texts[n],
                model_name=pb["model_name"],
                max_length=pb["max_length"],
                batch_size=pb["batch_size"],
            ),
        )
    print(f"PhoBERT model = {pb['model_name']} | max_length = {pb['max_length']}")


if __name__ == "__main__":
    main()
