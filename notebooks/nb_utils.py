"""Tiện ích dùng chung cho các notebook.

- Tự tìm thư mục gốc dự án (nơi có configs/config.yaml) nên chạy được từ bất kỳ thư mục nào.
- Đọc configs/config.yaml (hoặc file trong biến môi trường FAKENEWS_CONFIG).
- `pkg(...)` import module của dự án, chạy được cả với cấu trúc `src/fakenews/...` lẫn `src/...`.
"""
from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml


def find_root(start: Path | None = None) -> Path:
    p = Path(start or Path.cwd()).resolve()
    for d in [p, *p.parents]:
        if (d / "configs" / "config.yaml").exists():
            return d
    raise FileNotFoundError("Không tìm thấy configs/config.yaml - hãy mở notebook từ bên trong thư mục dự án.")


ROOT = find_root()
for _p in (ROOT, ROOT / "src"):          # ROOT/src để import được `fakenews` khi chưa `pip install -e .`
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

CFG_PATH = Path(os.environ.get("FAKENEWS_CONFIG") or ROOT / "configs" / "config.yaml")
with open(CFG_PATH, encoding="utf-8") as _f:
    CFG = yaml.safe_load(_f)

LABELS = {0: "Real", 1: "Fake"}
COLORS = {"Real": "#3a7ca5", "Fake": "#e07a1f"}
SPLITS = ("train", "val", "test")


def P(key: str) -> Path:
    """Đường dẫn tuyệt đối của cfg['paths'][key]."""
    return ROOT / CFG["paths"][key]


def pkg(sub: str):
    """import_module('<package>.<sub>'), thử `fakenews` rồi `src`."""
    err = None
    for base in ("fakenews", "src"):
        try:
            return importlib.import_module(f"{base}.{sub}")
        except ModuleNotFoundError as e:
            err = e
    raise err


def setup_plots() -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 110, "axes.titleweight": "bold", "axes.titlesize": 11,
                         "figure.autolayout": False})


# ----------------------------------------------------------------------------- dữ liệu
def load_raw_splits() -> dict[str, pd.DataFrame]:
    ds = CFG["dataset"]
    if ds.get("split_mode") != "presplit":
        raise NotImplementedError("Notebook hiện hỗ trợ split_mode: presplit (3 file train/val/test).")
    raw = P("raw_dir")
    files = {"train": ds["train_file"], "val": ds["val_file"], "test": ds["test_file"]}
    return {n: pd.read_csv(raw / f) for n, f in files.items()}


def load_processed() -> dict[str, pd.DataFrame]:
    return {n: pd.read_csv(P("processed_dir") / f"{n}.csv") for n in SPLITS}


def load_features() -> dict:
    f = P("features_dir")
    out = {"emb": np.load(f / "embedding_matrix.npy")}
    for n in SPLITS:
        out[f"y_{n}"] = np.load(f / f"y_{n}.npy")
        out[f"seq_{n}"] = np.load(f / f"seq_{n}.npy")
        out[f"ft_{n}"] = np.load(f / f"X_{n}_fasttext.npy")
        out[f"tfidf_{n}"] = sp.load_npz(f / f"X_{n}_tfidf.npz")
    return out


def load_stopwords() -> set[str]:
    return {w.strip().lower() for w in P("stopwords_file").read_text(encoding="utf-8").splitlines() if w.strip()}


def load_deep(name: str, emb: np.ndarray):
    """Dựng mô hình và nạp trọng số đã lưu bởi scripts/train.py (None nếu chưa có)."""
    import torch

    ckpt = P("artifacts_dir") / "models" / f"{name}.pt"
    if not ckpt.exists():
        return None
    model = pkg("models.networks").build_model(name, emb.shape[0], emb.shape[1], emb, CFG)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return model.eval()


# ----------------------------------------------------------------------------- phân tích từ
def log_odds(c_pos, c_neg, min_count: int = 20) -> pd.Series:
    """Log-odds (có làm mượt +1) của từng từ giữa lớp dương (Fake) và lớp âm (Real).
    Giá trị dương = từ nghiêng về Fake, âm = nghiêng về Real."""
    vocab = [w for w in set(c_pos) | set(c_neg) if c_pos[w] + c_neg[w] >= min_count]
    n_pos, n_neg, v = sum(c_pos.values()), sum(c_neg.values()), len(vocab)
    lo = {w: np.log((c_pos[w] + 1) / (n_pos + v)) - np.log((c_neg[w] + 1) / (n_neg + v)) for w in vocab}
    return pd.Series(lo).sort_values()


def plot_log_odds(lo: pd.Series, ax_fake, ax_real, top: int = 15, unit: str = "từ") -> None:
    lo.tail(top).plot.barh(ax=ax_fake, color=COLORS["Fake"])
    ax_fake.set_title(f"{unit.capitalize()} nghiêng về FAKE")
    (-lo.head(top)).iloc[::-1].plot.barh(ax=ax_real, color=COLORS["Real"])
    ax_real.set_title(f"{unit.capitalize()} nghiêng về REAL")
    for a in (ax_fake, ax_real):
        a.set_xlabel("log-odds")
