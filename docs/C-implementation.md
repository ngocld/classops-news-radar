# Phần C – Implementation (40%)

> **Đọc file này để nắm:** hệ thống được hiện thực thế nào, từ dữ liệu đến model, API, Docker và giám sát. Mỗi mục có: làm gì, vì sao, nằm ở file nào và số liệu đo được.
>
> - Số liệu model lấy từ `reports/metrics.json` (lần train đầy đủ gần nhất trên máy dev).
> - Số liệu "chạy thật" lấy từ stack Docker Compose (log worker, MLflow, API).
> - Bối cảnh bài toán: [A-problem-definition.md](A-problem-definition.md). Kiến trúc: [B-system-design.md](B-system-design.md).

---

## 0. Đề yêu cầu gì và đã làm ở đâu

| Yêu cầu của đề (phần C) | Đã làm | File chính | Mục |
|---|---|---|---|
| **ML pipeline:** data ingestion và preprocessing | Tải AG News + 20 Newsgroups, làm sạch, validate, khử trùng lặp, chống rò rỉ | `src/classops/data/` | §2 |
| Feature engineering | TF-IDF từ (1–2-gram) + ký tự (3–5-gram), embedding SVD 64 chiều | `src/classops/models/bundle.py` | §3 |
| Model training với experiment tracking | Logistic Regression + temperature scaling; 8 thí nghiệm và mọi lần retrain đều log vào MLflow | `train.py`, `experiments.py`, `registry.py` | §4, §5 |
| Model evaluation và validation | F1 từng lớp, ECE, đường coverage–accuracy, OOD AUROC, phân cấp, latency, fairness | `evaluate.py` | §6 |
| **Model serving:** REST API | FastAPI, 17 endpoint, Swagger tự sinh | `src/classops/api/` | §7 |
| Containerization (Docker) | 1 Dockerfile multi-stage, user không phải root, healthcheck | `Dockerfile` | §8 |
| Docker Compose | 9 service, healthcheck, thứ tự khởi động, volume | `docker-compose.yml` | §9 |
| **Monitoring:** Prometheus metrics | 18 metric hệ thống + model | `api/metrics.py` | §11 |
| Grafana dashboards | 2 dashboard provision sẵn, 25 panel | `monitoring/grafana/` | §11 |
| Alerting rules | 6 luật, Alertmanager gửi webhook về API | `monitoring/alerts.yml` | §11 |
| *(Riêng phương án 3)* Vòng học liên tục | Drift → nhãn → retrain → shadow → quality gate → promote/rollback | `flows/`, `registry.py` | §10 |

---

## 1. Tóm tắt trong 1 phút

- **Dữ liệu:** AG News (120.000 tin train, 7.600 tin test, 4 nhãn) là dataset chính. 20 Newsgroups dùng để đo phát hiện tin ngoài phạm vi và làm nhãn con cho Sci/Tech.
- **Model:** TF-IDF từ + ký tự → Logistic Regression. Kết quả: **Macro-F1 0.919**, ECE 0.012, p95 27 ms trên CPU.
- **Định tuyến 3 tầng:** tự động 85.9% tin với độ chính xác 96.2%. Tin mơ hồ được gắn cờ hoặc đưa người duyệt; tin rác bị chặn (AUROC 0.962).
- **Phục vụ:** FastAPI trong Docker, chạy cùng 8 service khác bằng Docker Compose.
- **Giám sát:** Prometheus + Grafana + Alertmanager, theo dõi cả hệ thống (latency, lỗi) lẫn model (drift, độ tin cậy, tỉ lệ báo sai).
- **Tự học:** khi có ≥ 20 nhãn mới hoặc drift, worker tự retrain, đăng ký challenger, chạy shadow; promote khi qua quality gate.

---

## 2. Dữ liệu: thu thập và tiền xử lý

### 2.1. Hai dataset

| | **AG News** (dataset chính) | **20 Newsgroups** (dataset phụ) |
|---|---|---|
| Vai trò | Train và đánh giá model 4 kênh | (1) Đo khả năng chặn tin ngoài phạm vi, **không dùng để train** model chính; (2) train nhánh con Sci/Tech |
| Kích thước | 120.000 train, 7.600 test | 6 nhóm OOD (2.001 bài test) và 7 nhóm cho nhánh con |
| Nội dung | Tiêu đề + tóm tắt tin, trung bình ~236 ký tự, tiếng Anh, năm 2004 | Bài diễn đàn, được cắt còn 400 ký tự cho giống độ dài tin |
| Nhãn | World, Sports, Business, Sci/Tech (cân bằng ~25% mỗi nhãn) | OOD: `misc.forsale`, `alt.atheism`, `soc.religion.christian`, `talk.religion.misc`, `rec.autos`, `rec.motorcycles` |
| | | Nhánh con: Hardware & Components (3 nhóm), Software & Platforms (3 nhóm), Cybersecurity (`sci.crypt`) |
| Nguồn | Parquet trên Hugging Face (`fancyzhx/ag_news`) | `sklearn.datasets.fetch_20newsgroups` (bỏ header, footer, trích dẫn) |

**Vì sao cần 2 dataset:**
- Đề tài 9 yêu cầu phát hiện tin ngoài phạm vi (OOD) và phân loại phân cấp.
- AG News chỉ có 4 nhãn. Mọi tin trong đó đều "hợp lệ", nên không thể đo bộ lọc rác.
- Chính nhờ 20 Newsgroups mà nhóm phát hiện cách kNN-cosine, nghe rất hợp lý, chỉ đạt AUROC 0.42 (kém hơn đoán ngẫu nhiên).

**Ánh xạ nhãn sang phòng ban** (`config/routing.json`). Đây là bảng cấu hình, không phải ML, nên sửa được mà không cần train lại:

| Kênh | Phòng ban nhận |
|---|---|
| World | Quản trị rủi ro & Pháp chế; Xuất nhập khẩu & Chuỗi cung ứng |
| Sports | Marketing & Thương hiệu |
| Business | Ban Chiến lược & Đầu tư; Tài chính – Kế toán |
| Sci/Tech | Khối Công nghệ & R&D; IT – An toàn thông tin |

Dữ liệu được tải tự động lần đầu chạy vào `data/raw/` và **không commit vào repo** (giấy phép chỉ cho nghiên cứu).

### 2.2. Làm sạch văn bản (`data/clean.py`)

| Bước | Ví dụ trước → sau | Lý do |
|---|---|---|
| Giải mã ký tự mã hóa | `it#39;s` → `it's` | AG News lưu dấu nháy dưới dạng `#39;` |
| Bỏ thẻ HTML, URL, dấu `\` | `<b>Oil</b> http://...` → `Oil` | Nhiễu, không mang nghĩa chủ đề |
| **Xóa tên hãng tin** | `(AFP) AFP - Iraq's interim...` → `Iraq's interim...` | Chống **học lối tắt** (xem dưới) |
| Gộp khoảng trắng | | Chuẩn hóa |

**Vì sao phải xóa tên hãng tin.** Nhóm đếm trên 120.000 tin train:

| Thẻ | Số tin | Tỉ lệ nhãn |
|---|---|---|
| `(SPACE.com)` | 148 | **100% Sci/Tech** |
| `(AFP)` | 2.501 | **72.5% World** |
| `(Reuters)` | 12.801 | 43% Business, 31% World |
| `(AP)` | 8.290 | 37% Sports, 35% World |

Nếu giữ lại, model học "thấy AFP thì đoán World" thay vì đọc nội dung. Model như vậy hỏng ngay khi Sen Vàng nhận tin từ nguồn khác.

- Có tên nguồn: macro-F1 0.924. Bỏ tên nguồn: 0.915 (baseline đo ở phần A).
- Nhóm **chấp nhận mất 0.9 điểm** để model học đúng nội dung.
- Kiểm chứng: sau khi làm sạch, accuracy của tin có và không có tên hãng chỉ chênh **0.03 điểm** (0.9191 so với 0.9194).

### 2.3. Kiểm tra chất lượng dữ liệu (`data/validate.py`)

Hàm `validate_frame` dừng pipeline nếu phát hiện một trong các lỗi sau:

| Kiểm tra | Ngưỡng |
|---|---|
| Thiếu cột `text`, `label` hoặc dữ liệu rỗng | Lỗi ngay |
| Giá trị null | 0 |
| Nhãn lạ (ngoài 0–3) | 0 |
| Văn bản quá ngắn / quá dài | < 20 hoặc > 5.000 ký tự |
| Trùng văn bản nhưng nhãn mâu thuẫn | 0 |
| Mất cân bằng lớp | Chênh tỉ lệ lớn nhất – nhỏ nhất vượt ngưỡng |
| **Rò rỉ train/test** | Không tin train nào trùng tin test |

### 2.4. Khử trùng lặp

Chạy **sau khi làm sạch**, vì xóa tên hãng tin làm một số tin trở thành giống hệt nhau:

| Loại bị loại | Số tin |
|---|---|
| Trùng nhau nhưng mang nhãn mâu thuẫn (bỏ cả nhóm) | 115 |
| Trùng lặp thường (giữ 1 bản) | 601 |
| Trùng với tập test (rò rỉ) | 71 |
| **Còn lại để huấn luyện** | **113.146** |

### 2.5. Dòng tin mô phỏng (production stream holdout)

- 5% tập train (**6.067 tin**) được giữ riêng, chọn cố định theo `md5(text) % 20 == 0`, không bao giờ dùng để train model ban đầu.
- Script mô phỏng lưu lượng (`scripts/simulate_traffic.py`) và nhãn "của reviewer" đều lấy từ phần này.
- Nhờ vậy **tập test chính thức không bao giờ lọt vào dữ liệu retrain**. Khi retrain, pipeline còn tự lọc mọi nhãn trùng với tập test.
- Có test riêng kiểm tra phần giữ lại không giao với train và test, và ổn định giữa các lần chạy.

### 2.6. Chia tập

`train_test_split(test_size=0.05, stratify=label, random_state=42)`: 95% để fit, 5% làm validation dùng cho temperature scaling, ngưỡng `t_auto` và ngưỡng OOD. Tập test 7.600 tin của AG News giữ cố định cho mọi lần đánh giá.

---

## 3. Feature engineering

| Đặc trưng | Cấu hình | Vai trò |
|---|---|---|
| TF-IDF **từ** | 1–2-gram, `min_df=2`, tối đa 300.000 đặc trưng, `sublinear_tf`, bỏ dấu | Nắm chủ đề qua từ và cụm từ ("interest rates", "world cup") |
| TF-IDF **ký tự** | `char_wb` 3–5-gram, `min_df=3`, tối đa 300.000 đặc trưng | Bắt biến thể từ, tên riêng, lỗi chính tả, từ hiếm |
| Embedding | TruncatedSVD 64 chiều trên TF-IDF từ, chuẩn hóa L2 | Tìm "tin huấn luyện gần nhất" để giải thích; đo drift |

- Ghép 2 ma trận TF-IDF thành 600.000 đặc trưng thưa (sparse).
- Đặc trưng ký tự là thay đổi đem lại nhiều nhất trong các thí nghiệm: +0.5 điểm F1 và giảm ECE (§5).
- Không dùng embedding của transformer: lý do ở [B-system-design.md](B-system-design.md) §6.

---

## 4. Huấn luyện model (`models/bundle.py`, `train.py`)

`NewsClassifier` là một "bundle" gồm mọi thứ cần để phục vụ, lưu thành một file `joblib` (~80 MB):

| Thành phần | Chi tiết |
|---|---|
| Bộ phân loại | `LogisticRegression(C=4, max_iter=1000)`, đa lớp |
| Hiệu chỉnh xác suất | **Temperature scaling**: chia logit cho T tìm trên tập val. Nhờ đó "độ tin cậy 0.9" thật sự đúng khoảng 90% |
| Ngưỡng tự động `t_auto` | Tự hiệu chỉnh: ngưỡng thấp nhất mà nhóm tin vượt ngưỡng có độ chính xác ≥ 96% trên val. Model hiện tại: **0.788** |
| Điểm OOD | Trung bình z-score của **energy** (−logsumexp logit) và **tỉ lệ thiếu từ vựng** (ít n-gram quen thuộc trên mỗi từ). Ngưỡng = phân vị 95 trên val, tức chấp nhận 5% tin hợp lệ bị gắn nhầm |
| Embedding | SVD 64 chiều + 20.000 tin tham chiếu để tìm ví dụ gần nhất (k = 10) |
| Nhánh cấp 2 | TF-IDF 1-gram + LR riêng cho Sci/Tech → Hardware / Software / Cybersecurity |

**Huấn luyện lại với nhãn người gán:**
- Nhãn mới được làm sạch, loại bỏ mọi tin trùng tập test.
- Sau đó **nhân 20 lần** rồi ghép vào dữ liệu gốc, để 20–100 nhãn mới đủ sức thay đổi một model học từ 113.000 tin.
- Rủi ro overfit vào nhãn nhiễu được kiểm soát bằng: reviewer xác nhận trước, quality gate trên tập test cố định.

**Thời gian:** train đầy đủ khoảng 3 phút trên 4 vCPU. Đặt `TRAIN_SAMPLE=20000` để chạy nhanh khi thử.

**Lệnh chạy:**

```powershell
python -m classops.train              # train đầy đủ, log MLflow nếu có MLFLOW_TRACKING_URI
python -m classops.train --no-mlflow  # chỉ lưu local, ghi reports/metrics.json + biểu đồ
```

---

## 5. Experiment tracking với MLflow

**Mỗi run lưu:**
- Tham số: số đặc trưng, C, chiều SVD, số nhãn người dùng.
- Metric: macro-F1, F1 từng kênh, ECE, coverage, AUROC OOD, latency.
- Biểu đồ: ma trận nhầm lẫn, đường coverage, độ tin cậy, fairness.
- Mã băm dữ liệu và thống kê khử trùng lặp.

**Model Registry:** model `classops-news` với 3 alias: `champion` (đang phục vụ), `challenger` (đang thử shadow), `previous` (để rollback).

**8 thí nghiệm chọn cấu hình** (`python -m classops.experiments --sample 40000`). Mỗi run train trên 40.000 tin, đánh giá trên toàn bộ 7.600 tin test:

| Cấu hình | Macro-F1 | ECE |
|---|---|---|
| word 1-gram, C=1 | 0.8966 | 0.026 |
| word 1-gram, C=4 | 0.8995 | 0.024 |
| word 1–2-gram 100k, C=4 | 0.8988 | 0.022 |
| word 1–2-gram 300k, C=4 | 0.8997 | 0.022 |
| word 1–2-gram 300k, C=8 | 0.8997 | 0.021 |
| word + char, C=1 | 0.9018 | 0.021 |
| **word + char, C=4 (chọn)** | **0.9047** | **0.018** |
| word + char, C=8 | 0.9039 | 0.020 |

**Kết luận:**
- Thêm đặc trưng ký tự đem lại nhiều nhất (0.8997 → 0.9047) và giảm ECE.
- Bigram gần như không giúp khi chỉ dùng từ.
- C=4 tốt hơn C=1 (thiếu khớp) và C=8 (bắt đầu quá khớp).
- Model cuối cùng train trên toàn bộ 113.146 tin với cấu hình đã chọn, đạt 0.919.

Trong MLflow còn có run `bootstrap` (model v1) và các run `retrain-labels-*` (mỗi lần retrain là một run, so sánh trực tiếp được).

---

## 6. Đánh giá model (`evaluate.py`)

### 6.1. Chỉ số chính (test AG News, 7.600 tin)

| Chỉ số | Kết quả | Mục tiêu (phần A) | Đạt? |
|---|---|---|---|
| Macro-F1 | **0.919** | ≥ 0.915 | Đạt |
| Accuracy | 0.919 | – | |
| F1 thấp nhất (Business) | 0.886 | Mọi kênh ≥ 0.88 | Đạt |
| ECE (sai số hiệu chỉnh) | 0.012 | ≤ 0.05 | Đạt |
| Tỉ lệ tự động / độ chính xác phần tự động | 85.9% / 96.2% | ≥ 80% / ≥ 95% | Đạt |
| Gửi sai trên tin tự động | 3.8% | ≤ 5% | Đạt |
| OOD AUROC | 0.962 | ≥ 0.90 | Đạt |
| Tin hợp lệ bị lọc nhầm | 4.7% | ≤ 5% | Đạt |
| Macro-F1 cấp 2 (Sci/Tech) | 0.821 | 0.85 (mức *Could*) | **Chưa đạt** |
| Latency 1 tin (p50 / p95) | 23.9 / 27.0 ms | p95 ≤ 200 ms | Đạt |

### 6.2. F1 từng kênh và ma trận nhầm lẫn

| Kênh | F1 |
|---|---|
| World | 0.919 |
| Sports | 0.970 |
| Business | 0.886 |
| Sci/Tech | 0.901 |

Ma trận nhầm lẫn (hàng là nhãn thật, cột là dự đoán):

| | World | Sports | Business | Sci/Tech |
|---|---|---|---|---|
| **World** | 1723 | 49 | 83 | 45 |
| **Sports** | 18 | 1863 | 11 | 8 |
| **Business** | 60 | 13 | 1681 | **146** |
| **Sci/Tech** | 47 | 15 | **118** | 1720 |

Cặp nhầm lớn nhất là **Business ↔ Sci/Tech** (264 tin, khoảng 43% tổng lỗi). Đây là kiểu tin "Nvidia báo lãi kỷ lục": vừa kinh doanh vừa công nghệ. Hệ thống xử lý bằng cách gửi cả 2 kênh khi kênh thứ hai có xác suất ≥ 0.30.

### 6.3. Đường coverage – accuracy (định tuyến chọn lọc)

Sắp tin theo độ tin cậy giảm dần, chỉ tự động phần đầu:

| Tự động bao nhiêu % tin | Độ chính xác phần đó | Ngưỡng tương ứng |
|---|---|---|
| 50% | 98.9% | 0.979 |
| 70% | 97.8% | 0.931 |
| 80% | 97.0% | 0.860 |
| **85.9% (điểm vận hành, `t_auto` 0.788)** | **96.2%** | 0.788 |
| 90% | 95.4% | 0.708 |
| 100% | 91.9% | – |

**Ý nghĩa business:** thay vì tự động hết với độ chính xác 92% (cứ 12 tin có 1 tin gửi sai), hệ thống chỉ tự động khi chắc chắn. Phần còn lại vẫn được gửi kèm cờ "chưa chắc" hoặc đưa người duyệt.

### 6.4. Phát hiện tin ngoài phạm vi (OOD)

Đo trên 7.600 tin AG News (trong phạm vi) và 2.001 bài 20 Newsgroups (ngoài phạm vi):

| Phương pháp | AUROC | Ghi chú |
|---|---|---|
| kNN-cosine trên embedding SVD | 0.415 | **Loại.** Kém hơn đoán ngẫu nhiên: tin rác ngắn, chung chung lại "gần" nhiều tin |
| MSP (xác suất lớn nhất) | 0.882 | |
| Energy (−logsumexp logit) | 0.913 | |
| **Energy + tỉ lệ thiếu từ vựng** | **0.962** | **Chọn.** Không cần dữ liệu rác khi train |

Với ngưỡng phân vị 95: chặn **76.3%** tin ngoài phạm vi, gắn nhầm **4.7%** tin hợp lệ. Tỉ lệ chặn theo nhóm: rao vặt 75.6%, ô tô 75.4%, xe máy 76.5%, các nhóm tôn giáo 72.8–81.4%.

Tin bị đánh giá OOD **không bị xóa**: vẫn được lưu và vào hàng đợi duyệt, để không mất tin quan trọng do gắn nhầm.

### 6.5. Phân tích theo nhóm (fairness)

Accuracy theo vùng địa lý được nhắc trong tin, theo độ dài, theo tên hãng tin. Chi tiết và cách giảm thiểu ở [E-responsible-ai.md](E-responsible-ai.md).

### 6.6. Biểu đồ sinh ra (`reports/figures/`)

`confusion_matrix.png`, `coverage_curve.png`, `reliability.png` (biểu đồ hiệu chỉnh), `fairness_region.png`. Cả 4 được log vào MLflow ở mỗi run.

---

## 7. Phục vụ model: REST API (`src/classops/api/`)

### 7.1. Danh sách endpoint

| Nhóm | Endpoint | Chức năng |
|---|---|---|
| Dự đoán | `POST /predict` | Phân loại 1 tin, trả kênh, phòng ban, quyết định, độ tin cậy |
| | `POST /predict/batch` | Tối đa 1.000 tin/lần, kèm thống kê tóm tắt |
| | `POST /explain` | Giải thích: LIME, đóng góp tuyến tính, tin gần nhất |
| | `GET /routing` | Bảng kênh → phòng ban và các ngưỡng |
| Phản hồi và gán nhãn | `POST /feedback` | Phòng ban xác nhận / báo sai kênh / báo không liên quan |
| | `GET /labeling/queue` | Hàng đợi cần gán nhãn: tin bị báo sai trước, sau đó entropy cao trước |
| | `POST /labeling/{id}` | Reviewer gán nhãn (4 kênh hoặc `OOD`) |
| | `GET /labeling/stats` | Số nhãn, số nhãn mới chưa dùng để train |
| Model | `GET /model/info` | Phiên bản champion/challenger, metric, độ đồng thuận shadow |
| | `POST /admin/promote` | Promote challenger (qua quality gate; `force=true` để bỏ qua) |
| | `POST /admin/rollback` | Quay về phiên bản `previous` |
| | `POST /admin/reload` | Nạp lại model từ registry |
| | `POST /admin/retrain` | Kích hoạt retrain thủ công |
| Vận hành | `GET /health` | Trạng thái model, database, cache |
| | `GET /metrics` | Metric Prometheus (ẩn khỏi Swagger) |
| | `POST /alerts/webhook`, `GET /alerts` | Nhận và liệt kê cảnh báo từ Alertmanager |
| | `GET /stats` | Thống kê lưu lượng gần đây cho giao diện |

Ngoài ra: `/docs` (Swagger), `/ui` (giao diện web: phân loại, hàng đợi gán nhãn, trạng thái model). Đặc tả OpenAPI xuất sẵn ở `docs/openapi.json`.

**Bảo mật:** `/admin/*` yêu cầu header `X-Admin-Token` (trả 401 nếu thiếu hoặc sai).

### 7.2. Ví dụ thật

Yêu cầu:

```json
POST /predict
{
  "title": "US weighs new tariffs on Southeast Asian electronics imports",
  "text": "Washington is considering tariffs of up to 25% on electronic components assembled in Vietnam and Thailand, officials said on Monday.",
  "source": "Reuters RSS"
}
```

Kết quả trả về từ API đang chạy trong Docker (model v1):

```json
{
  "id": "30e999ba-2732-4047-bd51-e75a0da8a5fc",
  "channel": "Business",
  "probabilities": {"World": 0.1938, "Sports": 0.0113, "Business": 0.7253, "Sci/Tech": 0.0695},
  "confidence": 0.7253,
  "entropy": 0.5677,
  "decision": "flag",
  "is_ood": false,
  "ood_score": 0.3893,
  "secondary_channel": null,
  "departments": ["Ban Chiến lược & Đầu tư", "Tài chính – Kế toán"],
  "level2": null,
  "model_version": "1",
  "cached": false
}
```

**Cách đọc:**
- Độ tin cậy 0.73 thấp hơn `t_auto` 0.79 nên quyết định là `flag`: vẫn gửi Ban Chiến lược, nhưng kèm cờ "chưa chắc".
- Kênh thứ hai (World 0.19) dưới 0.30 nên không gửi kép.
- Tin này mơ hồ thật (thương mại quốc tế, có thể là World hoặc Business), nên gắn cờ là hợp lý.

Với tin rao vặt *"For sale: 1998 Honda Civic, 120k miles…"*, `ood_score` là 2.31, vượt ngưỡng, nên `decision = "ood"` và `departments = []`, không gửi cho ai.

**Kiểm tra đầu vào (Pydantic):**
- `text` từ 10 đến 5.000 ký tự, không được rỗng; `title` ≤ 300 ký tự.
- Batch từ 1 đến 1.000 tin.
- Nhãn feedback phải thuộc 4 kênh hoặc `OOD`.
- Sai thì trả mã **422** kèm mô tả lỗi.

### 7.3. Quy tắc quyết định 3 tầng (`api/service.py::decide`)

```
nếu ood_score > ngưỡng OOD           → "ood"     (không gửi, lưu lại để duyệt)
ngược lại, nếu p_max ≥ t_auto (0.79) → "auto"    (gửi thẳng phòng ban)
ngược lại, nếu p_max ≥ 0.5           → "flag"    (gửi kèm cờ; nếu kênh 2 ≥ 0.30 thì gửi cả kênh 2)
còn lại                              → "review"  (vào hàng đợi người duyệt)
```

Các ngưỡng đặt được qua biến môi trường `T_AUTO`, `T_FLAG`, `DUAL_ROUTE_MIN`.

### 7.4. Bên trong một request

1. **Cache Redis:** khóa `pred:{phiên bản model}:{sha256(văn bản)}`, TTL 1 giờ, LRU 128 MB. Đổi model thì khóa đổi, không trả kết quả cũ. Redis lỗi thì tự chuyển sang cache trong bộ nhớ.
2. **Dự đoán:** model nạp sẵn trong RAM. Lần gọi đầu sau khi khởi động chậm hơn (~230 ms), các lần sau ~25 ms.
3. **Shadow:** nếu có challenger, nó dự đoán cùng tin. Kết quả chỉ ghi lại để đo độ đồng thuận, **không trả cho client**.
4. **Ghi log nền** (`BackgroundTasks`, không làm chậm phản hồi): văn bản **đã che PII**, xác suất, quyết định, 8 chiều đầu của embedding (cho drift).
5. **Metric Prometheus:** đếm theo kênh, quyết định, phiên bản; histogram độ tin cậy, entropy, điểm OOD.

**Tự nạp model mới:** mỗi 30 giây API kiểm tra alias trong MLflow. Thấy `champion` hoặc `challenger` đổi thì nạp lại, không cần khởi động lại container.

---

## 8. Đóng gói Docker (`Dockerfile`)

Một Dockerfile, 4 stage, dùng chung cho `api` và `worker` (chỉ khác lệnh chạy):

| Stage | Nội dung |
|---|---|
| `base` | `python:3.12-slim`, biến môi trường chuẩn |
| `deps` | Cài `requirements.txt` vào thư mục riêng |
| `runtime` | Chép thư viện + `src/` + `config/`; tạo user `app` (uid 1000), **không chạy bằng root**; `HEALTHCHECK` gọi `/health` mỗi 15 giây; lệnh mặc định là `uvicorn` 1 tiến trình |
| `test` | Thêm `requirements-dev.txt` + `tests/`; chạy `pytest` unit + integration. CI dùng stage này |

**Vì sao uvicorn chỉ 1 tiến trình:** counter Prometheus nằm trong bộ nhớ từng tiến trình. Nhiều worker trong một container sẽ cho số đếm sai. Muốn tăng tải thì chạy thêm replica.

---

## 9. Docker Compose (`docker-compose.yml`)

| Service | Image | Cổng host | Healthcheck | Chờ service nào |
|---|---|---|---|---|
| `api` | `classops:latest` | 8000 | `/health` | postgres, redis, mlflow (healthy) |
| `worker` | `classops:latest`, lệnh `python -m classops.flows.serve` | – (metric 9101 nội bộ) | `/metrics` | postgres, mlflow, prefect |
| `postgres` | `postgres:16-alpine` | không mở | `pg_isready` | – |
| `redis` | `redis:7-alpine`, 128 MB LRU, không lưu đĩa | không mở | `redis-cli ping` | – |
| `mlflow` | `ghcr.io/mlflow/mlflow:v2.22.0` | 5001 | `/health` | – |
| `prefect` | `prefecthq/prefect:3-python3.12` | 4200 | `/api/health` | – |
| `prometheus` | `prom/prometheus:v2.55.0` | 9090 | | api, worker |
| `alertmanager` | `prom/alertmanager:v0.27.0` | 9093 | | |
| `grafana` | `grafana/grafana:11.3.0` | 3000 | | prometheus |

- **Volume:** dữ liệu Postgres, artifact MLflow, dữ liệu tải về, model, report, Grafana. `docker compose down` không mất dữ liệu; `down -v` mới xóa.
- **Cấu hình:** `.env.example` chứa mọi biến (mật khẩu, token admin, salt PII, ngưỡng retrain, cổng). Chép thành `.env` và đổi secret trước khi triển khai thật.
- **Lần đầu chạy:** worker tự tải dữ liệu, train model đầu tiên (~3–4 phút), đăng ký làm champion. API chờ đến khi có model.

```powershell
copy .env.example .env
docker compose up -d --build
```

**RAM đo khi chạy** (`docker stats`):

| Service | RAM |
|---|---|
| api (đã nạp model) | ~0.7 GB |
| worker (khi rảnh / khi retrain) | ~1.3 GB / ~2.2 GB |
| mlflow | ~1.1 GB |
| Các service còn lại | dưới 0.25 GB mỗi service |

Toàn bộ chạy được trên 1 máy 4 vCPU / 16 GB, không cần GPU.

---

## 10. Vòng học liên tục (`flows/pipeline.py`, `registry.py`)

Worker chạy 2 flow Prefect:

**Flow `drift-check`** (mỗi 120 giây):
1. Lấy 500 dự đoán gần nhất, tính **PSI** so với phân bố lúc train trên 3 khía cạnh: phân bố nhãn dự đoán, độ tin cậy, embedding. Lấy giá trị lớn nhất.
2. Ghi báo cáo drift vào Postgres. API đọc báo cáo này để xuất metric `classops_drift_psi`.
3. **Quyết định retrain** khi không có retrain nào đang chạy **và** một trong hai:
   - có ≥ 20 nhãn mới, hoặc
   - PSI > 0.2 **và** đã qua 30 phút từ lần train trước **và** có ít nhất 1 nhãn mới.
4. Xóa dữ liệu chưa gán nhãn quá 90 ngày (chính sách lưu trữ).

**Flow `retrain-on-feedback`:**
1. Ghi sự kiện `train_started` (dùng làm khóa, tránh 2 lần retrain chồng nhau).
2. Train với AG News + nhãn người (×20), log vào MLflow, đăng ký phiên bản mới với alias `challenger`.
3. Đánh dấu các nhãn đã dùng; ghi sự kiện `train` hoặc `train_failed`.

**PSI là gì:** `PSI = Σ (cur − ref) × ln(cur / ref)` trên các bin. Dưới 0.1: ổn định; 0.1–0.2: thay đổi nhẹ; trên 0.2: drift đáng kể.

**Quality gate** (`registry.gate_check`). Challenger chỉ được promote khi đạt cả 4 điều kiện:
1. Macro-F1 ≥ champion − 0.005 (trên tập test cố định).
2. Không kênh nào giảm F1 quá 0.02.
3. p95 latency không tăng quá 20%.
4. Độ chính xác trên nhãn người gán ≥ champion (khi có ≥ 10 nhãn).

Điều kiện 4 chỉ là kiểm tra hợp lý: challenger đã train trên chính các nhãn này nên gần như luôn thắng. Chốt chặn chính là điều kiện 1–2.

**Promote:** `champion` ← challenger, `previous` ← champion cũ. **Rollback:** `champion` ← `previous`. Cả hai ghi sự kiện vào bảng `model_events`.

**Kết quả chạy thật trên Docker:**

| Bước | Kết quả |
|---|---|
| Lưu lượng bình thường | 659 tin; 546 tin (83%) tự động, ~1% chờ duyệt |
| Mô phỏng mùa World Cup (tin thể thao tăng vọt) | PSI 0.53, cảnh báo `DataDriftDetected` bật |
| Reviewer gán nhãn | 30 nhãn |
| Worker tự retrain | ~3 phút, challenger v2: F1 0.9196 so với champion 0.9208 (giảm 0.0012, trong ngưỡng) |
| Shadow | Đồng thuận 224/227 tin (98.7%) |
| Promote rồi rollback | Thành công; rollback về v1 trong vài giây |

Tỉ lệ tự động 83% khi chạy thật thấp hơn 85.9% trên tập test, vì lưu lượng mô phỏng có trộn tin rác và tin mơ hồ.

---

## 11. Giám sát

### 11.1. Metric Prometheus (`api/metrics.py`)

| Loại | Metric | Ý nghĩa |
|---|---|---|
| Hệ thống | `classops_http_requests_total{method,path,status}` | Số request, theo mã trạng thái |
| | `classops_http_request_duration_seconds` | Histogram latency theo endpoint |
| | `classops_cache_hits_total` | Số lần trúng cache |
| Model | `classops_predictions_total{channel,decision,model_version}` | Số dự đoán theo kênh và quyết định |
| | `classops_prediction_confidence`, `classops_prediction_entropy`, `classops_ood_score` | Phân bố độ tin cậy, entropy, điểm OOD |
| | `classops_drift_psi{kind}` | PSI mới nhất (nhãn, độ tin cậy, embedding, max) |
| | `classops_model_macro_f1{role,version}` | F1 trên tập test của champion và challenger |
| | `classops_shadow_predictions_total{agree}` | Số lần challenger đồng ý / không đồng ý với champion |
| | `classops_model_info`, `classops_model_reloads_total` | Phiên bản đang nạp, số lần nạp lại |
| Vòng học | `classops_feedback_total{kind,role}` | Phản hồi của phòng ban và reviewer |
| | `classops_labels_total`, `classops_labels_new`, `classops_labeling_queue_size` | Nhãn đã gán, nhãn chưa dùng, độ dài hàng đợi |
| | `classops_retrain_runs{status}` | Số lần retrain thành công / thất bại |
| | `classops_alerts_received_total` | Cảnh báo API đã nhận |

Metric drift, F1 và số lần retrain được API **tính lúc Prometheus scrape**, đọc từ Postgres và model đang nạp. Lý do: flow Prefect chạy trong tiến trình con, metric đặt trong đó Prometheus không nhìn thấy.

### 11.2. Dashboard Grafana (provision sẵn, sinh bằng `scripts/build_dashboards.py`)

| Dashboard | Panel |
|---|---|
| **ClassOps – Service** | API up, Worker up, Request/s, p95 latency `/predict`, tỉ lệ lỗi 5xx, số cảnh báo đang bật; biểu đồ request theo endpoint, latency, response theo mã trạng thái, cache hit |
| **ClassOps – Model health** | Macro-F1 champion, tỉ lệ tự động, tỉ lệ OOD, drift (PSI max), độ dài hàng đợi, số nhãn mới (retrain khi đủ 20); biểu đồ tin theo kênh, tỉ lệ quyết định, PSI theo thời gian, độ tin cậy và entropy, phản hồi và tỉ lệ báo sai, độ đồng thuận shadow, phiên bản model và số lần retrain, số cảnh báo nhận được |

### 11.3. Luật cảnh báo (`monitoring/alerts.yml`)

| Cảnh báo | Điều kiện | Kéo dài | Mức | Gắn với |
|---|---|---|---|---|
| `ServiceDown` | api hoặc worker không scrape được | 1 phút | critical | Sẵn sàng ≥ 99% |
| `HighLatencyP95` | p95 `/predict*` > 200 ms | 2 phút | warning | NFR-01 |
| `HighErrorRate` | Tỉ lệ 5xx > 0.5% | 2 phút | critical | System metric |
| `HighOODRate` | > 15% tin là OOD (bình thường ~5%) | 2 phút | warning | Nguồn tin mới gửi rác |
| `DataDriftDetected` | PSI max > 0.2 | ngay | warning | Kích hoạt gán nhãn / retrain |
| `ModelQualityDegraded` | Phòng ban báo sai > 5% số tin tự động trong 1 giờ | 5 phút | warning | Business KPI ≤ 5% |

**Luồng cảnh báo:** Prometheus đánh giá luật → Alertmanager gom nhóm → webhook về `POST /alerts/webhook` của API → hiện trên giao diện `/ui` và lưu Postgres. Mỗi cảnh báo có hướng xử lý trong [operations.md](operations.md#alerts).

**Đã kiểm chứng:** khi mô phỏng World Cup, `DataDriftDetected` bật thật, dashboard Model health hiện PSI ~0.53.

---

## 12. Tái lập kết quả

| Muốn xem | Lệnh / nơi xem |
|---|---|
| Chạy toàn bộ hệ thống | `docker compose up -d --build`, sau đó mở http://localhost:8000/ui |
| Train lại và xem metric | `python -m classops.train --no-mlflow`, xem `reports/metrics.json` và `reports/figures/` |
| Chạy lại 8 thí nghiệm | `python -m classops.experiments --sample 40000`, xem MLflow http://localhost:5001 |
| Mô phỏng lưu lượng và drift | `python scripts/simulate_traffic.py normal` · `worldcup` · `spam` · `label --n 30` |
| Thử API | http://localhost:8000/docs |
| Dashboard | Grafana http://localhost:3000, Prometheus http://localhost:9090, Prefect http://localhost:4200 |

---

## 13. Câu hỏi hội đồng có thể hỏi

| Câu hỏi | Ý trả lời |
|---|---|
| Vì sao không dùng BERT / transformer? | 0.919 đã vượt mục tiêu 0.915; p95 27 ms trên CPU; retrain 3 phút; giải thích chính xác. Transformer có thể đạt ~0.94–0.95 nhưng cần GPU hoặc chậm hơn nhiều, image nặng thêm ~1 GB. Registry cho phép thay model mà không đổi API. |
| Vì sao F1 thấp hơn kết quả công bố trên AG News (~0.92–0.95)? | Nhóm **cố ý xóa tên hãng tin** để chống học lối tắt, mất ~0.9 điểm. Kết quả công bố thường giữ tên hãng. |
| `t_auto` 0.79 lấy ở đâu ra? | Tự tính khi train: ngưỡng thấp nhất giữ độ chính xác ≥ 96% trên tập validation. Không chỉnh tay. |
| Vì sao tỉ lệ tự động khi chạy thật (83%) khác trên test (86%)? | Lưu lượng mô phỏng có trộn tin rác và tin mơ hồ, giống thực tế hơn tập test sạch. |
| Retrain có làm model kém đi không? | Có thể, nên có quality gate trên tập test cố định, shadow trước khi promote, và rollback trong vài giây. Lần chạy thật: v2 giảm 0.0012, nằm trong ngưỡng 0.005. |
| Tập test có bị lọt vào dữ liệu retrain không? | Không. Nhãn mô phỏng lấy từ 5% train giữ riêng; pipeline còn tự loại mọi nhãn trùng tập test; validate dừng pipeline nếu thấy rò rỉ. |
| Nhân nhãn người 20 lần có overfit không? | Có rủi ro. Kiểm soát bằng reviewer xác nhận nhãn, gate trên test cố định, shadow. |
| Nhánh cấp 2 chưa đạt 0.85? | Đúng, 0.821. Đây là mục tiêu mức *Could*. Lý do: dữ liệu 20 Newsgroups là bài diễn đàn, khác văn phong tin tức. Đã ghi vào phần hạn chế. |
