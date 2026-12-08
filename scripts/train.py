"""Bước 3: huấn luyện + đánh giá các mô hình ML trên TF-IDF và PhoBERT."""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.evaluation.metrics import compute_metrics
from src.evaluation.plots import plot_confusion_matrix
from src.utils.config import load_config, resolve, set_seed


def run_baselines(cfg, feat, rep):
    Xtr, Xte = sp.load_npz(feat / "X_train_tfidf.npz"), sp.load_npz(feat / "X_test_tfidf.npz")
    ytr, yte = np.load(feat / "y_train.npy"), np.load(feat / "y_test.npy")
    models = {
        "tfidf_logreg": LogisticRegression(**cfg["baselines"]["logistic_regression"]),
        "tfidf_linear_svm": LinearSVC(**cfg["baselines"]["linear_svm"]),
    }
    for name, clf in models.items():
        clf.fit(Xtr, ytr)
        res = compute_metrics(yte, clf.predict(Xte))
        (rep / f"metrics_{name}.json").write_text(json.dumps(res, indent=2))
        plot_confusion_matrix(res["confusion_matrix"], rep / "figures" / f"cm_{name}.png", name)
        print(name, {k: round(v, 4) for k, v in res.items() if k != "confusion_matrix"})


def _with_seed(params: dict, seed: int) -> dict:
    out = dict(params)
    if "random_state" not in out:
        out["random_state"] = seed
    return out


def build_phobert_models(cfg: dict, seed: int) -> dict:
    ml_cfg = cfg["ml_models"]
    return {
        "phobert_logreg": make_pipeline(
            StandardScaler(),
            LogisticRegression(**_with_seed(ml_cfg["phobert_logreg"], seed)),
        ),
        "phobert_linear_svm": make_pipeline(
            StandardScaler(),
            LinearSVC(**_with_seed(ml_cfg["phobert_linear_svm"], seed)),
        ),
        "phobert_random_forest": RandomForestClassifier(**_with_seed(ml_cfg["phobert_random_forest"], seed)),
    }


def run_phobert_ml(cfg, feat, art, rep, seed, selected_models: set[str] | None = None):
    Xtr = np.load(feat / "X_train_phobert.npy")
    Xte = np.load(feat / "X_test_phobert.npy")
    ytr, yte = np.load(feat / "y_train.npy"), np.load(feat / "y_test.npy")

    models = build_phobert_models(cfg, seed)
    for name, clf in models.items():
        if selected_models is not None and name not in selected_models:
            continue
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)
        res = compute_metrics(yte, pred)

        (art / "models").mkdir(parents=True, exist_ok=True)
        joblib.dump(clf, art / "models" / f"{name}.joblib")
        (rep / f"metrics_{name}.json").write_text(json.dumps(res, indent=2))
        plot_confusion_matrix(res["confusion_matrix"], rep / "figures" / f"cm_{name}.png", name)
        print(name, {k: round(v, 4) for k, v in res.items() if k != "confusion_matrix"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument(
        "--model",
        default="all",
        choices=["all", "baselines", "phobert", "phobert_logreg", "phobert_linear_svm", "phobert_random_forest"],
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    feat, art, rep = resolve(cfg, "features_dir"), resolve(cfg, "artifacts_dir"), resolve(cfg, "reports_dir")
    (rep / "figures").mkdir(parents=True, exist_ok=True)

    if args.model in ("all", "baselines"):
        run_baselines(cfg, feat, rep)
    if args.model in ("all", "phobert"):
        run_phobert_ml(cfg, feat, art, rep, cfg["seed"])
    elif args.model.startswith("phobert_"):
        run_phobert_ml(cfg, feat, art, rep, cfg["seed"], {args.model})


if __name__ == "__main__":
    main()
