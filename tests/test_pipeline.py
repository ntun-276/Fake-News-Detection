import numpy as np
import torch

from src.data.preprocess import TextPreprocessor, clean_text, expand_abbreviations
from src.features.sequence import Vocab, pad_truncate
from src.features.phobert import masked_mean_pool

CFG = {"lowercase": True, "remove_urls": True, "remove_html": True, "remove_special_chars": True,
       "normalize_unicode": True, "expand_abbreviations": True, "remove_stopwords": True,
       "tokenizer": "underthesea"}


def test_clean_text_removes_url_and_symbols():
    out = clean_text("Tin nóng!!! Chính phủ công bố chính sách mới tại https://example.com", CFG)
    assert out == "tin nóng chính phủ công bố chính sách mới tại"


def test_expand_abbreviations():
    m = {"bn": "bạn", "ko": "không", "bít": "biết"}
    assert expand_abbreviations("bn ko bít chuyện này hả", m) == "bạn không biết chuyện này hả"


def test_preprocessor_tokenizes_compound_words():
    pre = TextPreprocessor(CFG, {}, {"và", "là"})
    out = pre("Chính phủ công bố chính sách mới")
    assert "chính_phủ" in out.split()


def test_vocab_and_padding():
    v = Vocab.build([["a", "b"], ["a", "c"]])
    ids = v.encode(["a", "zzz"])
    assert ids[1] == v.stoi["<UNK>"]
    arr = pad_truncate([[2, 3, 4, 5], [2]], max_len=3)
    assert arr.shape == (2, 3) and arr[0].tolist() == [2, 3, 4] and arr[1].tolist() == [2, 0, 0]


def test_masked_mean_pool():
    hidden = torch.tensor(
        [
            [[1.0, 3.0], [3.0, 5.0], [100.0, 100.0]],
            [[2.0, 4.0], [4.0, 6.0], [6.0, 8.0]],
        ]
    )
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    pooled = masked_mean_pool(hidden, mask)
    expected = torch.tensor([[2.0, 4.0], [4.0, 6.0]])
    assert torch.allclose(pooled, expected)
