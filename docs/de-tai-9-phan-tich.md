# Đề tài 9 – Document Classification System

> DDM501 – AI in Production · Final Project (40%) · 4 tuần · nhóm 3–4 người

## 1. Đề bài nói gì

| Mục | Nội dung trong đề |
|---|---|
| Mô tả | Tự động **phân loại và định tuyến (route)** tài liệu/email |
| Hướng ML gợi ý | Text classification, **multi-label** classification, transformer models |
| Thách thức bắt buộc xử lý | (1) **Hierarchical categories** – nhãn phân cấp; (2) **Out-of-domain (OOD) detection** – nhận ra văn bản không thuộc lớp nào; (3) **Continuous learning** – mô hình học tiếp khi dữ liệu thay đổi |
| Dataset gợi ý | 20 Newsgroups, Reuters (21578 / RCV1), AG News |

Điểm cần hiểu đúng:

- **"Route"** nghĩa là output không chỉ là nhãn, mà là **hành động**: đưa văn bản tới hàng đợi/phòng ban, và văn bản kém tự tin phải đi tới **người review** (human-in-the-loop).
- **3 thách thức là phần giảng viên sẽ hỏi.** Mỗi thách thức nên có: thiết kế, code, metric đo được, và demo được.
- Dataset → thách thức tương ứng:
  - **20 Newsgroups**: có sẵn phân cấp qua tên nhóm (`comp.sys.mac.hardware` → `comp` › `sys` › `mac`) → hợp cho *hierarchical*.
  - **Reuters-21578**: mỗi bài có nhiều topic → hợp cho *multi-label*.
  - **AG News**: 120k mẫu, 4 lớp → dễ train, hợp để làm *baseline* và mô phỏng *drift*.
  - **OOD**: lấy 1 dataset làm in-domain và dataset còn lại làm OOD, ví dụ train trên AG News rồi test OOD bằng 20NG `rec.*`/`talk.*`.

## 2. Ánh xạ yêu cầu chung (A–F) vào đề tài 9

### A. Problem Definition (10%)
- Bối cảnh: doanh nghiệp nhận hàng nghìn email/tài liệu mỗi ngày, phân loại thủ công thì chậm và sai.
- Use case: (1) user gửi văn bản và nhận nhãn + hàng đợi; (2) reviewer sửa nhãn sai; (3) admin retrain/promote model.
- **Success metrics 3 tầng (bắt buộc):**
  - *Business*: tỉ lệ tự động route ≥ 80%, giảm thời gian xử lý ≥ 50%, tỉ lệ route sai < 5%.
  - *System*: p95 latency < 200 ms (classic) / < 500 ms (transformer), uptime ≥ 99%, throughput ≥ 50 req/s.
  - *Model*: Macro-F1 ≥ 0.85 (flat), hierarchical-F1, micro/macro-F1 cho multi-label, OOD AUROC ≥ 0.90, FPR@95TPR.
- Scope/constraints: tiếng Anh (có thể thêm tiếng Việt), chạy CPU, nhận text/PDF, không lưu PII.

### B. System Design (15%)
- Sơ đồ: Client/UI → API Gateway (FastAPI) → Model Service → Feature/Preprocess → Model Registry (MLflow) → Postgres (log dự đoán + feedback) → Prometheus/Grafana/Alertmanager → Retrain pipeline.
- Data flow: ingest → clean → split → train → log MLflow → register → serve → log prediction → feedback → retrain.
- Trade-offs: TF-IDF+LR (nhanh, rẻ, dễ giải thích) so với Transformer (chính xác, nặng, chậm). Tách service train/serve. Batch so với realtime.

### C. Implementation (40%) – cụ thể cho đề 9
- **Pipeline**: tải dataset → làm sạch (bỏ header/footer/quote của 20NG) → tokenize → TF-IDF / embedding → train → evaluate (confusion matrix, per-class F1, hierarchical-F1) → log MLflow (params, metrics, artifacts, model).
- **Serving**: `POST /predict`, `POST /predict/batch`, `POST /feedback`, `GET /health`, `GET /metrics`, `GET /model/info`.
- **Docker Compose**: `api`, `mlflow`, `postgres`, `prometheus`, `grafana`, `alertmanager` (+ `minio`, `worker` tùy phương án).
- **Monitoring**:
  - Metric hệ thống: request count, latency histogram, error rate.
  - Metric ML: phân phối nhãn dự đoán, confidence trung bình, **tỉ lệ OOD**, **tỉ lệ cần review**, drift score.
  - **Alert**: p95 > ngưỡng, error rate > 5%, tỉ lệ OOD > 15%, drift > ngưỡng.

### D. Testing & CI/CD (15%)
- Unit: preprocess, tokenizer, hàm threshold OOD, hàm map nhãn phân cấp.
- Integration: gọi API bằng `TestClient`, kiểm tra schema và mã lỗi (text rỗng, quá dài).
- Data quality: không null, độ dài văn bản hợp lệ, cân bằng lớp, không trùng giữa train/test (Great Expectations / pandera).
- Model validation: F1 ≥ ngưỡng thì mới được register; model mới không tệ hơn champion; test bất biến (đổi tên riêng không đổi nhãn).
- GitHub Actions: lint (ruff) → test → build image → (tùy chọn) push GHCR → smoke test bằng compose.

### E. Responsible AI (10%)
- Fairness: so sánh F1 theo **nhóm con**, ví dụ độ dài văn bản, nguồn, ngôn ngữ, và văn bản có nhắc tới giới tính/quốc gia. Có thể kiểm tra counterfactual bằng cách thay tên riêng.
- Explainability: LIME / SHAP highlight từ quan trọng; với LR thì dùng trọng số hệ số.
- Privacy: che PII (email, SĐT, số tài khoản) bằng regex/Presidio **trước khi log**, đặt chính sách lưu trữ.
- Ethics: rủi ro route sai email khiếu nại, luôn có người review khi confidence thấp, minh bạch với người dùng.

### F. Documentation (10%)
README, ARCHITECTURE.md, CONTRIBUTING.md, Swagger tự sinh từ FastAPI, user guide vận hành.

---

## 3. Ba phương án thực hiện

### Phương án 1 – "MailRoute": định tuyến email bằng ML cổ điển (Lean & chắc chắn)

| Hạng mục | Lựa chọn |
|---|---|
| Bài toán | Phân loại email/ticket vào phòng ban (Billing, Tech Support, Sales, HR, Legal) + loại OOD/Spam |
| Data | AG News (baseline) + 20 Newsgroups (phân cấp) + bộ email tự tạo ~500 mẫu |
| Model | TF-IDF (1–2 gram) + **Logistic Regression / LinearSVC**, calibrated; so sánh với Naive Bayes |
| Hierarchical | **Top-down local classifier**: model cấp 1 (`comp`/`rec`/`sci`/`talk`…) rồi model cấp 2 cho từng nhánh |
| Multi-label | `OneVsRestClassifier` + threshold riêng cho từng nhãn (Reuters) |
| OOD | Max softmax probability (MSP) < τ → `unknown`, chọn τ trên tập validation có OOD |
| Continuous learning | Retrain theo lịch (cron) từ bảng `feedback` |
| Stack | FastAPI, scikit-learn, MLflow, Postgres, Prometheus, Grafana, Alertmanager |
| Explainability | LIME + trọng số hệ số LR |
| Compose | 6 service |
| Ưu | Train vài phút trên CPU, latency < 20 ms, ít rủi ro, dễ đạt điểm phần C/D |
| Nhược | Độ chính xác thấp hơn transformer, OOD bằng MSP còn đơn giản |
| Phù hợp | Nhóm 3 người, muốn chắc điểm |

### Phương án 2 – "DocSort Hub": Transformer phân cấp, đa nhãn (độ chính xác cao)

| Hạng mục | Lựa chọn |
|---|---|
| Bài toán | Phân loại tài liệu (PDF/DOCX/text) theo **cây chủ đề 2 cấp**, đa nhãn |
| Data | Reuters-21578 (multi-label) + 20 Newsgroups (phân cấp) |
| Model | Fine-tune **DistilBERT** (hoặc PhoBERT nếu làm tiếng Việt), export sang **ONNX Runtime** để serve trên CPU |
| Hierarchical | **Multi-task head**: 1 head cấp 1 + 1 head cấp 2, loss = L1 + L2, ràng buộc nhất quán cha–con lúc inference |
| Multi-label | Sigmoid + BCE, threshold tối ưu cho từng nhãn |
| OOD | **Energy score** hoặc Mahalanobis trên embedding [CLS] |
| Continuous learning | Fine-tune định kỳ trên dữ liệu mới + replay buffer để tránh *catastrophic forgetting* |
| Stack | FastAPI + ONNX Runtime, HuggingFace, MLflow, MinIO (artifact), Postgres, Prometheus/Grafana, Tika/pdfplumber |
| Explainability | SHAP (Partition explainer) / Integrated Gradients, highlight token |
| Compose | 7–8 service |
| Ưu | Điểm "wow" khi demo, chính xác cao, xử lý trọn vẹn hierarchical + multi-label |
| Nhược | Cần GPU (Colab/Kaggle) để fine-tune, image Docker nặng, latency cao hơn |
| Phù hợp | Nhóm có người mạnh về DL |

### Phương án 3 – "ClassOps": nền tảng học liên tục, có người trong vòng lặp (MLOps đầy đủ)

| Hạng mục | Lựa chọn |
|---|---|
| Bài toán | Hệ thống phân loại có **vòng đời model khép kín**: predict → review → retrain → promote |
| Data | AG News, chia theo thời gian để **mô phỏng drift**; 20NG làm OOD |
| Model | **Sentence embedding** (all-MiniLM-L6 / e5-small, frozen) + head nhẹ (LR/MLP) → retrain trong vài giây |
| Hierarchical | Embedding dùng chung + **nhiều head theo cấp** |
| OOD | Khoảng cách tới centroid / kNN trên embedding |
| Continuous learning | **Active learning** (uncertainty sampling) → hàng đợi gán nhãn → **Prefect** flow retrain khi đủ N nhãn mới hoặc drift > ngưỡng → **champion/challenger** trên MLflow Registry → **shadow deployment** → promote |
| Drift | **Evidently** (data drift trên embedding, prediction drift) → đẩy metric ra Prometheus |
| Stack | FastAPI, sentence-transformers, MLflow Registry, Prefect, Evidently, Postgres, Redis, Prometheus/Grafana/Alertmanager |
| Explainability | LIME + "nearest training examples" (giải thích bằng ví dụ) |
| Compose | 8–9 service |
| Ưu | Bao phủ **cả 3 thách thức** của đề 9 một cách thực chất, rất đúng tinh thần "AI in Production" |
| Nhược | Nhiều thành phần nên phải quản lý độ phức tạp, cần chia việc tốt |
| Phù hợp | Nhóm 4 người, muốn điểm cao phần B và C |

### So sánh nhanh

| Tiêu chí | PA1 MailRoute | PA2 DocSort | PA3 ClassOps |
|---|---|---|---|
| Độ khó | ★★ | ★★★★ | ★★★ |
| Accuracy | Khá | Cao nhất | Cao |
| Latency | < 20 ms | 150–400 ms | 30–60 ms |
| Hierarchical | Top-down | Multi-task head | Multi-head |
| OOD | MSP | Energy | Embedding distance |
| Continuous learning | Cron retrain | Fine-tune + replay | Active learning + drift-triggered |
| Cần GPU | Không | Có (lúc train) | Không |
| Điểm MLOps | Trung bình | Trung bình | **Cao** |

**Khuyến nghị:** **Phương án 3**. Nếu thiếu người thì chọn **PA1**, sau đó nâng cấp model lên embedding như PA3, vì kiến trúc vẫn giữ nguyên.

### Lộ trình 4 tuần (áp dụng cho cả 3 phương án)
- **Tuần 1**: chốt problem & metrics, EDA, baseline, MLflow, repo + CI skeleton.
- **Tuần 2**: model chính, hierarchical + OOD, FastAPI, Dockerfile, compose.
- **Tuần 3**: Prometheus/Grafana/alerts, feedback + retrain, test suite đầy đủ, Responsible AI.
- **Tuần 4**: UI demo, tài liệu, load test (Locust), slide + tập dượt demo.

## 4. UI mô phỏng
- `ui-prototypes/pa1-mailroute.html` – hộp thư định tuyến email
- `ui-prototypes/pa2-docsort.html` – hub tài liệu phân cấp, đa nhãn
- `ui-prototypes/pa3-classops.html` – console MLOps: giám sát, gán nhãn, registry
