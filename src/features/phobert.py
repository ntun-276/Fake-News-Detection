"""Trích xuất embedding PhoBERT để dùng cho các mô hình ML."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def masked_mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean pooling theo attention mask để bỏ qua token padding."""
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def extract_phobert_features(
    texts: Iterable[str],
    model_name: str,
    max_length: int,
    batch_size: int,
    device: str | None = None,
) -> np.ndarray:
    texts = list(texts)
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    run_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(run_device)
    model.eval()

    all_vecs: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(run_device) for k, v in encoded.items()}
            out = model(**encoded).last_hidden_state
            vecs = masked_mean_pool(out, encoded["attention_mask"]).cpu().numpy().astype(np.float32)
            all_vecs.append(vecs)

    return np.concatenate(all_vecs, axis=0)

