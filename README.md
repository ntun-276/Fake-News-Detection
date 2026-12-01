# Phát hiện tin giả tiếng Việt — Fake News Detection
Dự án phát hiện tin giả/tin thật bằng tiếng Việt, sử dụng hai mô hình học sâu NN và LSTM
cùng hai mô hình đối chứng TF-IDF + Logistic Regression và TF-IDF + Linear SVM.

Dataset: [Vietnamese Fake-News-Dataset-PBL7](https://www.kaggle.com/datasets/goumanguyen/vietnamese-fake-news-dataset-pbl7) trên Kaggle.
- 1015 bài viết: 555 tin thật (`Real`, nhãn `0`) và 460 tin giả (`Fake`, nhãn `1`).
- Cột văn bản: `Maintext`.
- Cột nhãn: `Label`.
- Cấu hình chính: `configs/config.yaml`.
- Kết quả chạy lưu trữ: `reports/comparison.csv`.


## Cấu trúc thư mục
```
Fake-News-Detection/
├── README.md                   <- Giới thiệu tổng quan về dự án, cung cấp hướng dẫn sử dụng.
├── requirements.txt            <- Các thư viện cần thiết để chạy dự án.
├── configs/config.yaml         <- Cấu hình dự án (đường dẫn dữ liệu, tham số huấn luyện, v.v.)
│
├── data/
│   ├── raw/                    <- Dữ liệu gốc (raw.csv)
│   ├── interim/                <- Văn bản đã làm sạch + tách từ (cleaned.csv)
│   ├── processed/              <- Dữ liệu đã được chia train/val/test (train.csv, val.csv, test.csv)
│   └── features/               <- Các đặc trưng đã được xây dựng (TF-IDF, FastText, chuỗi chỉ số)
│
├── artifacts/                  <- Thư mục lưu trữ các tệp dữ liệu trung gian và kết quả huấn luyện mô hình.
│   ├── features/
│   └── models/
│
├── notebooks/
│
├── reports/                    <- Thư mục chứa các báo cáo, metrics và hình ảnh.
│   └── figures/                <- Chứa các hình ảnh sử dụng trong báo cáo.
│
├── resources/
│   ├── vietnamese_abbreviation_normalization.csv       <- Bảng chuẩn hóa viết tắt tiếng Việt
│   └── vietnamese_stopwords.txt                        <- Danh sách từ dừng tiếng Việt
│
├── src/
│   ├── data/                   <- loader.py (đọc + chia tập), preprocess.py (làm sạch, tách từ)
│   ├── evaluation/             <- metrics.py (đánh giá mô hình), plots.py (vẽ biểu đồ)
│   ├── features/               <- tf_idf.py, fasttext.py, sequence.py (vocab, padding/truncating)
│   ├── models/                 <- networks.py (CNN/LSTM), trainer.py
│   └── utils/                  <- config.py (đọc YAML, seed)
│
├── scripts/
│   ├── build_features.py       <- Xây dựng các đặc trưng từ dữ liệu đã làm sạch
│   ├── compare.py              <- So sánh các mô hình khác nhau
│   ├── download_data.py        <- Tải dữ liệu từ Kaggle
│   ├── preprocess.py           <- EDA + làm sạch dữ liệu + tách từ
│   └── train.py                <- Huấn luyện mô hình
│
└── tests/
    └── test_pipeline.py
```


## 1. Kết quả
Các kết quả dưới đây được tính trên 161 bài thuộc tập test đã lưu trong dự án.

| Mô hình | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| TF-IDF + Linear SVM | 0.9379 | 0.8861 | 0.9859 | **0.9333** |
| CNN | 0.9317 | 0.9054 | 0.9437 | 0.9241 |
| TF-IDF + Logistic Regression | 0.9193 | 0.8625 | 0.9718 | 0.9139 |
| LSTM | 0.8882 | 0.8732 | 0.8732 | 0.8732 |

Trong lần chạy đã lưu:
- Linear SVM là mô hình có F1 cao nhất.
- CNN là mô hình học sâu có kết quả cao hơn LSTM.
- CNN và Linear SVM có accuracy gần nhau trên tập test nhỏ gồm 161 bài, vì vậy không nên coi thứ hạng là tuyệt đối.

Các file kết quả chi tiết:
- `reports/comparison.csv`: bảng so sánh chính.
- `reports/metrics_*.json`: metrics từng mô hình.
- `reports/history_*.json`: lịch sử loss/accuracy của CNN và LSTM.
- `reports/figures/`: confusion matrix, biểu đồ lịch sử huấn luyện và EDA.
- `artifacts/models/cnn.pt`, `artifacts/models/lstm.pt`: checkpoint CNN và LSTM.


## 2. Pipeline dự án
### Tiền xử lý
- Chuẩn hóa Unicode NFC.
- Chuyển chữ thường.
- Loại URL, thẻ HTML và ký tự đặc biệt.
- Mở rộng viết tắt tiếng Việt.
- Tách từ bằng `underthesea`.
- Loại stopword tiếng Việt.
- Loại trùng lặp và chống trùng train với val/test.

### Biểu diễn đặc trưng
- F-IDF: unigram + bigram, dùng cho Logistic Regression và Linear SVM.
- FastText: vector 100 chiều; mỗi văn bản được biểu diễn bằng trung bình vector từ.
- Chuỗi chỉ số: độ dài tối đa 1000 token, dùng làm đầu vào cho CNN và LSTM.
- TF-IDF, FastText và vocabulary được fit từ tập train để tránh rò rỉ dữ liệu.

### Mô hình
- CNN: convolution với kernel 3, 4, 5; 100 filter mỗi kernel; max pooling.
- LSTM: một lớp, hidden size 128.
- Huấn luyện PyTorch bằng Adam, binary cross entropy, gradient clipping và early stopping.


## 3. Cài đặt
Yêu cầu khuyến nghị: Python 3.10–3.12.

### Windows
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Linux/macOS
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 4. Chuẩn bị dữ liệu
Dataset đã được lưu sẵn trong `data/raw/origin_data/`:
- `train_data.csv`: 683 bài.
- `val_data.csv`: 171 bài.
- `fix_test_data.csv`: 161 bài.

Sau tiền xử lý, train còn 680 bài do loại bỏ bài trùng/rỗng. `--limit` chỉ dùng để chạy thử trên ít dữ liệu.

Có thể tải lại dataset bằng Kaggle:
```bash
python -m scripts.download_data
```
Cần đăng nhập Kaggle và cấu hình API/token theo tài khoản của bạn.


## 5. Chạy pipeline
```bash
python -m scripts.preprocess                  # EDA, làm sạch, tách từ, chia train/val/test
python -m scripts.build_features              # tạo TF-IDF, FastText, chuỗi token và embedding matrix
python -m scripts.train --model baselines     # huấn luyện Logistic Regression và Linear SVM
python -m scripts.train --model all           # huấn luyện CNN và LSTM
python -m scripts.compare                     # tổng hợp metrics thành reports/comparison.csv
```

Ví dụ chạy thử:
```bash
python -m scripts.preprocess --limit 200
python -m scripts.train --model cnn --epochs 3 --batch-size 16 --lr 0.001
```
Các tham số huấn luyện và đường dẫn dữ liệu có thể thay trong `configs/config.yaml`.


## 6. Notebook
1. `notebooks/01_eda.ipynb`: khám phá dữ liệu và độ dài văn bản.
2. `notebooks/02_preprocessing.ipynb`: minh họa tiền xử lý.
3. `notebooks/03_feature_engineering.ipynb`: kiểm tra TF-IDF, FastText và chuỗi chỉ số.
4. `notebooks/04_baselines.ipynb`: đánh giá hai baseline.
5. `notebooks/05_deep_learning.ipynb`: đánh giá CNN và LSTM.
6. `notebooks/06_comparison_error_analysis.ipynb`: bootstrap, McNemar và phân tích lỗi.

Mở notebook:
```bash
jupyter lab
```
Các notebook này nạp dữ liệu và kết quả đã lưu nên có thể chạy lại mà không huấn luyện lại mô hình mặc định.


## 7. Kiểm thử
Chạy unit test:
```bash
python -m pytest -q
```

Test hiện phủ:
- Làm sạch URL và ký tự đặc biệt.
- Mở rộng từ viết tắt.
- Tách từ tiếng Việt.
- Vocab và padding/truncating.
- Forward shape của CNN và LSTM.


## 8. Lưu ý
- Bộ test có 161 bài nên một bài sai tương đương khoảng 0.62 điểm accuracy.
- Kết quả học sâu có thể dao động khi thay đổi seed, thư viện hoặc phần cứng.
- Tập dữ liệu chủ yếu cho phép đánh giá theo văn phong và chủ đề; mô hình chưa kiểm chứng sự thật từ nguồn bên ngoài.
- Dự án hiện chưa cung cấp API REST hoặc giao diện web.
- Với mục tiêu phát hiện tin giả, nên theo dõi cả Recall/FN; với mục tiêu giảm báo nhầm tin thật, nên theo dõi Precision/FP.

## 9. Hướng phát triển
- Ensemble CNN, LSTM và baseline.
- Fine-tune mô hình ngôn ngữ tiếng Việt như PhoBERT.
- Thu thập dữ liệu đa nguồn và tin giả mang văn phong báo chính thống.
- Xây dựng API, giao diện demo và kiểm tra suy luận trên văn bản mới.
- Thêm cross-validation nhiều seed và confidence interval cho kết quả.