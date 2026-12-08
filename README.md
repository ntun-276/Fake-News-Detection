# Phát hiện tin giả tiếng Việt — Fake News Detection

Dự án phân loại tin giả/tin thật tiếng Việt theo hướng:
1. Tiền xử lý tiếng Việt.
2. Trích xuất đặc trưng bằng **PhoBERT**.
3. Huấn luyện các mô hình **Machine Learning** để phân loại.

Dataset: [Vietnamese Fake-News-Dataset-PBL7](https://www.kaggle.com/datasets/goumanguyen/vietnamese-fake-news-dataset-pbl7) trên Kaggle.

## Cấu trúc chính
```text
Fake-News-Detection/
├── configs/config.yaml
├── data/
│   ├── raw/                    # dữ liệu gốc
│   ├── interim/                # cleaned.csv
│   ├── processed/              # train.csv, val.csv, test.csv
│   └── features/               # TF-IDF / FastText / PhoBERT features
├── artifacts/
│   ├── features/
│   └── models/                 # mô hình ML đã train (.joblib)
├── reports/
│   ├── metrics_*.json
│   ├── comparison.csv
│   └── figures/
├── scripts/
│   ├── preprocess.py
│   ├── build_features.py
│   ├── train.py
│   └── compare.py
└── src/
    ├── data/
    ├── features/               # tf_idf.py, fasttext.py, phobert.py
    ├── evaluation/
    └── utils/
```

## Pipeline
### 1) Tiền xử lý
- Chuẩn hóa Unicode, lowercase, xóa URL/HTML/ký tự đặc biệt.
- Mở rộng viết tắt tiếng Việt.
- Tách từ bằng `underthesea`.
- Loại stopword.

### 2) Trích xuất đặc trưng
- **TF-IDF** (unigram + bigram) cho baseline.
- **FastText mean pooling** (giữ lại cho phân tích so sánh đặc trưng).
- **PhoBERT embeddings** (mean pooling theo attention mask) cho các mô hình ML.

### 3) Mô hình phân loại
- TF-IDF + Logistic Regression
- TF-IDF + Linear SVM
- PhoBERT + Logistic Regression
- PhoBERT + Linear SVM
- PhoBERT + Random Forest

> **Lưu ý:** PhoBERT chỉ dùng để trích xuất embedding đặc trưng; bước phân loại nhãn dùng các mô hình ML truyền thống, không dùng CNN/LSTM.

## Kết quả mô hình
| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| tfidf_linear_svm | 0.9379 | 0.8861 | 0.9859 | 0.9333 |
| tfidf_logreg | 0.9193 | 0.8625 | 0.9718 | 0.9139 |
| phobert_logreg | 0.8758 | 0.8592 | 0.8592 | 0.8592 |
| phobert_linear_svm | 0.8758 | 0.8592 | 0.8592 | 0.8592 |
| phobert_random_forest | 0.8447 | 0.8966 | 0.7324 | 0.8062 |

## Cài đặt
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Chạy pipeline
```bash
python -m scripts.preprocess
python -m scripts.build_features
python -m scripts.train --model all
python -m scripts.compare
```

Tùy chọn huấn luyện:
- `--model baselines`: chỉ train TF-IDF baselines.
- `--model phobert`: train toàn bộ mô hình ML dùng PhoBERT.
- `--model phobert_logreg|phobert_linear_svm|phobert_random_forest`: train từng mô hình.

## Kiểm thử
```bash
python -m pytest -q
```
