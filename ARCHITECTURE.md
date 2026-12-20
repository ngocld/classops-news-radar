# ARCHITECTURE – ClassOps (Phần B: System Design & Architecture)

> Hệ thống **Radar tin tức doanh nghiệp** cho Sen Vàng Group (doanh nghiệp hư cấu). Bối cảnh và yêu cầu: [docs/A-problem-definition.md](docs/A-problem-definition.md). Bản giải thích đầy đủ của phần B: [docs/B-system-design.md](docs/B-system-design.md).
> Mọi số liệu trong tài liệu này được đo trên máy dev 22 vCPU, nếu không ghi chú khác. Kết quả đầy đủ nằm ở `reports/metrics.json` và trong MLflow.

## 1. Mục tiêu kiến trúc

| Mục tiêu | Lấy từ | Quyết định kiến trúc |
|---|---|---|
| Định tuyến tin trong ≤ 15 phút, p95 API ≤ 200 ms | NFR-01, §7 phần A | Model tuyến tính trên CPU, nạp sẵn trong RAM, cache Redis |
| Tự cải thiện theo phản hồi và theo drift | FR-06 → FR-10 | Tách hẳn **vùng Serving** (luôn chạy) khỏi **vùng Learning** (retrain nền) |
| Thay model an toàn, rollback được | FR-10, US-07 | MLflow Model Registry, alias `champion`/`challenger`/`previous`, shadow + quality gate |
| Quan sát được cả hệ thống lẫn model | FR-11 | Prometheus + Grafana + Alertmanager, metric model nằm cùng metric hệ thống |
| Chạy trên 1 máy, không GPU, mã nguồn mở | NFR-03 | 9 service Docker Compose, một image dùng chung cho api và worker |

## 2. Sơ đồ kiến trúc tổng thể

```mermaid
flowchart LR
  subgraph SRC[Nguồn tin bên ngoài]
    RSS[RSS / newsletter / Google Alerts]
  end
  subgraph USERS[Người dùng Sen Vàng]
    DEP[6 phòng ban nhận tin]
    REV[Reviewer - P. Truyền thông]
    OPS[Kỹ sư MLOps]
  end

  subgraph SERVING[Vùng Serving]
    API[api - FastAPI :8000<br/>predict · feedback · labeling · admin]
    REDIS[(redis<br/>cache dự đoán)]
    PG[(postgres<br/>predictions · feedback · labels<br/>drift_reports · alerts · events)]
  end

  subgraph LEARNING[Vùng Learning]
    WORKER[worker - Prefect flows<br/>drift-check · retrain-on-feedback]
    PREFECT[prefect server :4200]
    MLFLOW[mlflow :5001<br/>tracking + Model Registry]
  end

  subgraph OBS[Vùng Observability]
    PROM[prometheus :9090]
    AM[alertmanager :9093]
    GRAF[grafana :3000]
  end

  RSS -->|POST /predict/batch| API
  API -->|tin + phòng ban| DEP
  DEP -->|POST /feedback| API
  REV -->|/labeling/queue · /labeling/id| API
  API <--> REDIS
  API -->|log đã che PII| PG
  API -->|nạp champion/challenger| MLFLOW
  WORKER -->|đọc nhãn, log drift| PG
  WORKER -->|log run, đăng ký challenger| MLFLOW
  PREFECT <-->|lịch & trạng thái flow| WORKER
  PROM -->|scrape /metrics| API
  PROM --> WORKER
  PROM -->|rules| AM
  AM -->|webhook| API
  GRAF --> PROM
  OPS --> GRAF
  OPS -->|promote / rollback| API
```

**Cách đọc sơ đồ:**
- **Vùng Serving** trả kết quả trong vài chục ms và không phụ thuộc vào vùng Learning. MLflow hoặc Prefect có ngừng thì API vẫn phục vụ bằng model đang nạp.
- **Vùng Learning** chạy nền: worker đọc nhãn và log dự đoán từ Postgres, huấn luyện lại, rồi đăng ký phiên bản mới vào MLflow dưới alias `challenger`.
- API tự phát hiện alias thay đổi (mỗi 30 giây) và nạp challenger để chạy **shadow**.
- **Vùng Observability** scrape metric từ API và worker. Alertmanager gửi cảnh báo ngược về API (`/alerts/webhook`) để hiển thị trên giao diện.

## 3. Thiết kế thành phần

### 3.1. Các service (docker-compose.yml)

| Service | Trách nhiệm | Vào / ra | Cổng | Phụ thuộc |
|---|---|---|---|---|
| `api` | Phân loại, quyết định 3 tầng, định tuyến, giải thích, nhận feedback/nhãn, promote/rollback, xuất metric | HTTP JSON ↔ client; ghi Postgres; đọc Redis, MLflow | 8000 | postgres, redis, mlflow |
| `redis` | Cache kết quả dự đoán theo (phiên bản model, hash văn bản), TTL 1 giờ, LRU 128 MB | key/value | nội bộ | – |
| `postgres` | Lưu dự đoán (văn bản đã che PII), feedback, nhãn, báo cáo drift, cảnh báo, sự kiện model | SQL | nội bộ | – |
| `worker` | Khởi tạo model đầu tiên; flow `drift-check` (mỗi 120 s) và `retrain-on-feedback`; áp dụng chính sách lưu trữ 90 ngày | đọc Postgres + dữ liệu; ghi MLflow | 9101 (metrics) | postgres, mlflow, prefect |
| `prefect` | Điều phối flow: lịch, lịch sử chạy, giao diện, kích hoạt thủ công | API Prefect | 4200 | – |
| `mlflow` | Tracking thí nghiệm (params, metrics, figures) + Model Registry (alias) | REST + artifact proxy | 5001→5000 | – |
| `prometheus` | Thu metric mỗi 10 s, đánh giá 6 luật cảnh báo | scrape HTTP | 9090 | api, worker |
| `alertmanager` | Gom nhóm và gửi cảnh báo (webhook về API; có thể thêm email/Teams) | HTTP | 9093 | prometheus |
| `grafana` | 2 dashboard được provision sẵn: *Service* và *Model health* | PromQL | 3000 | prometheus |

### 3.2. Các module trong `src/classops`

| Module | Trách nhiệm |
|---|---|
| `data/ingest.py` | Tải AG News (Hugging Face parquet) và 20 Newsgroups (OOD + cấp 2); cắt bài 20NG về độ dài giống tin tóm tắt |
| `data/clean.py` | Giải mã `#39;`, HTML, bỏ URL, **xóa tên hãng tin** (chống học lối tắt) |
| `data/validate.py` | Kiểm tra chất lượng dữ liệu (null, nhãn lạ, độ dài, cân bằng, trùng lặp mâu thuẫn), khử trùng lặp, kiểm tra rò rỉ train/test |
| `models/bundle.py` | `NewsClassifier`: TF-IDF word + char → Logistic Regression; temperature scaling; điểm OOD; SVD embedding; nhánh cấp 2 |
| `drift.py` | PSI cho phân bố nhãn, độ tin cậy và embedding |
| `evaluate.py` | F1, ECE, đường coverage–accuracy, OOD AUROC, phân tích theo lát cắt (fairness), latency, biểu đồ |
| `explain.py` | LIME (tự cài đặt), đóng góp tuyến tính chính xác, ví dụ huấn luyện gần nhất |
| `privacy.py` | Che PII (email, điện thoại, thẻ, CMND/CCCD), giả danh hóa ID người dùng bằng HMAC |
| `registry.py` | Log run, đăng ký model, alias, **quality gate**, promote/rollback |
| `store.py` | Bảng và truy vấn (SQLAlchemy Core; Postgres hoặc SQLite) |
| `train.py` | Pipeline: ingest → khử trùng lặp → validate → train → evaluate → MLflow → register |
| `flows/pipeline.py`, `flows/serve.py` | Flow Prefect và entrypoint của worker |
| `api/` | FastAPI app, schema, service (nạp model, cache, shadow, quyết định), metric, giao diện tĩnh `/ui` |

## 4. Luồng dữ liệu

### 4.1. Luồng suy luận (một tin)

```mermaid
sequenceDiagram
  autonumber
  participant S as Scheduler / RSS
  participant A as api
  participant R as redis
  participant M as Model (RAM)
  participant C as Challenger (shadow)
  participant P as postgres
  S->>A: POST /predict {title, text, source}
  A->>R: GET pred:{version}:{sha256(text)}
  alt cache hit
    R-->>A: kết quả đã tính
  else cache miss
    A->>M: clean → TF-IDF → LR → softmax(z/T)
    M-->>A: xác suất 4 kênh, điểm OOD, embedding
    A->>A: quyết định: ood / auto / flag (+kênh 2) / review
    A->>R: SETEX 3600
  end
  A->>C: dự đoán shadow (không trả về client)
  A-->>S: kênh, phòng ban, quyết định, độ tin cậy, id
  A->>P: (nền) lưu dự đoán, văn bản đã che PII, 8 chiều embedding
```

**Quy tắc quyết định** (`api/service.py::decide`):
- Nếu điểm OOD vượt ngưỡng → `ood`, không gửi cho ai.
- Nếu xác suất cao nhất ≥ `t_auto` → `auto`, gửi cho phòng ban của kênh.
- Nếu xác suất cao nhất ≥ 0.5 → `flag`, gửi kèm nhãn "chưa chắc". Khi kênh thứ hai có xác suất ≥ 0.30 thì gửi thêm cho phòng ban của kênh đó.
- Còn lại → `review`, đưa vào hàng đợi cho người duyệt.

`t_auto` được tự hiệu chỉnh khi huấn luyện, là ngưỡng thấp nhất giữ độ chính xác ≥ 96% trên tập validation. Model hiện tại có `t_auto` = 0.79.

### 4.2. Vòng học liên tục

```mermaid
flowchart LR
  F[Phòng ban bấm 'sai / không liên quan'] --> Q[Hàng đợi gán nhãn<br/>bị báo sai trước, sau đó entropy giảm dần]
  RV[Tin review / flag / ood] --> Q
  Q -->|Reviewer gán nhãn| L[(labels)]
  D[drift-check mỗi 120 s<br/>PSI 500 dự đoán gần nhất] -->|PSI > 0.2| AL[Cảnh báo DataDriftDetected]
  L -->|≥ 20 nhãn mới| T[retrain-on-feedback]
  D -->|PSI > 0.2 và có nhãn mới, cooldown 30 phút| T
  T -->|AG News + nhãn người, nhân trọng số ×20| MR[MLflow: run + version mới<br/>alias = challenger]
  MR --> SH[API chạy shadow, đo độ đồng thuận]
  SH --> G{Quality gate}
  G -->|đạt| PR[promote: champion ← challenger<br/>previous ← champion cũ]
  G -->|không đạt| KEEP[giữ champion, ghi sự kiện gate_failed]
  PR -->|sự cố| RB[rollback: champion ← previous]
```

**Quality gate** (`registry.gate_check`). Challenger chỉ được promote khi đạt cả 4 điều kiện:
1. Macro-F1 ≥ macro-F1 của champion − 0.005, đo trên tập test cố định.
2. Không kênh nào giảm F1 quá 0.02.
3. p95 latency không tăng quá 20%.
4. Độ chính xác trên nhãn người gán trong 30 ngày không thấp hơn champion (khi có ít nhất 10 nhãn).

Điều kiện 4 chỉ là kiểm tra hợp lý: challenger đã được train trên chính các nhãn này, nên nó gần như luôn thắng (lần chạy thử: 1.0 so với 0.0). Điều kiện 1–2 trên tập test cố định mới là chốt chặn chính.

**Kết quả chạy thật trên Docker:**
- 30 nhãn mới kích hoạt retrain, tạo challenger v2 với macro-F1 0.9196, so với champion 0.9208. Mức giảm 0.0012 nằm trong ngưỡng 0.005.
- Shadow đồng thuận 224/227 dự đoán (98.7%).
- `promote` thành công. `rollback` đưa v1 trở lại champion trong vài giây.

### 4.3. Pipeline huấn luyện

`ingest → clean → dedupe → validate → split 95/5 (stratified) → fit → evaluate → figures → MLflow log → register → alias`

Bước khử trùng lặp chạy trên văn bản đã làm sạch. Khi xóa tên hãng tin, một số tin trở thành giống hệt nhau:

| Loại bị loại | Số tin |
|---|---|
| Trùng nhau nhưng mang nhãn mâu thuẫn | 115 |
| Trùng lặp thường | 601 |
| Trùng với tập test | 71 |

Còn lại 113.146 tin. Bước validate sẽ dừng pipeline nếu phát hiện rò rỉ dữ liệu.

**Dòng tin mô phỏng (production stream):** 5% tập train (6.067 tin, chọn cố định theo hash) được giữ riêng, không dùng để train. Script mô phỏng lưu lượng và nhãn của reviewer đều lấy từ phần này, nên **tập test chính thức không bao giờ lọt vào dữ liệu huấn luyện lại**. Khi retrain, pipeline còn tự loại mọi nhãn trùng với tập test.

## 5. Thiết kế model và kết quả đo

| Thành phần | Lựa chọn | Kết quả (test AG News, 7.600 tin) |
|---|---|---|
| Đặc trưng | TF-IDF word 1–2-gram (300k) + char_wb 3–5-gram (300k), sublinear tf | – |
| Bộ phân loại | Logistic Regression đa lớp, C = 4 | **Macro-F1 0.919**, accuracy 0.919, F1 thấp nhất 0.886 (Business) |
| Hiệu chỉnh xác suất | Temperature scaling trên tập val | **ECE 0.012** |
| Định tuyến chọn lọc | `t_auto` tự hiệu chỉnh | **85.9% tin tự động**, độ chính xác 96.2% trên phần tự động |
| OOD | Trung bình z-score của *energy* (−logsumexp logit) và tỉ lệ thiếu n-gram; ngưỡng = phân vị 95 trên val | **AUROC 0.962**; chặn 76% tin ngoài phạm vi; gắn nhầm 4.7% tin hợp lệ |
| Embedding | TruncatedSVD 64 chiều của TF-IDF word | Dùng cho ví dụ gần nhất và drift |
| Phân cấp (cấp 2) | Nhánh Sci/Tech: Hardware / Software / Cybersecurity (20NG) | Macro-F1 0.821 (mục tiêu Could là 0.85, chưa đạt) |
| Hiệu năng | 1 tin, 1 luồng CPU | p50 23.9 ms, **p95 27.0 ms**; train đầy đủ khoảng 3 phút; bundle 84 MB |

Phương pháp OOD được chọn qua thực nghiệm: **kNN-cosine trên SVD đạt AUROC 0.42 nên bị loại**; MSP đạt 0.88; energy đạt 0.91; energy kết hợp tỉ lệ phủ từ vựng đạt 0.96. Phương pháp cuối cùng **không cần dữ liệu OOD khi huấn luyện**.

**Thí nghiệm chọn cấu hình** (`python -m classops.experiments --sample 40000`). Có 8 run trong MLflow, experiment `classops`. Mỗi run train trên 40.000 tin và đánh giá trên toàn bộ tập test:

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

Đặc trưng ký tự là thay đổi đem lại nhiều nhất (+0.5 điểm F1). C=4 tốt hơn C=1 và C=8. Latency trong lần quét này bị nhiễu vì các run chạy song song với một lần retrain, nên không đưa vào bảng.

## 6. Lý do chọn công nghệ

| Nhu cầu | Chọn | Không chọn | Lý do |
|---|---|---|---|
| Model | TF-IDF + Logistic Regression | Sentence embedding (e5-small), fine-tune BERT | Đạt 0.919 ≥ mục tiêu 0.915 trên CPU với p95 27 ms; tuyến tính nên giải thích chính xác được; retrain 3 phút. Embedding cần PyTorch (image thêm khoảng 1 GB) và retrain lâu hơn nhiều lần. Đây là hướng nâng cấp khi chuyển sang tiếng Việt |
| API | FastAPI | Flask, Django | Validation bằng Pydantic, Swagger tự sinh (yêu cầu F), hỗ trợ async và background task |
| Tracking + registry | MLflow | Weights & Biases, DVC | Tự host được, có registry với alias cho champion/challenger, đúng gợi ý của đề |
| Orchestration | Prefect 3 | Airflow, cron | Nhẹ (1 server + 1 worker so với 3–4 service của Airflow), flow là code Python thường, có UI và kích hoạt qua API |
| Drift | PSI tự cài đặt (`drift.py`) | Evidently | Chỉ cần 40 dòng, có unit test, không thêm phụ thuộc nặng. Evidently phù hợp khi cần báo cáo HTML phong phú |
| Lưu trữ | PostgreSQL | MongoDB, SQLite | Truy vấn hàng đợi có thứ tự và join phản hồi, đảm bảo giao dịch; SQLite vẫn dùng cho test và chạy local nhờ SQLAlchemy |
| Cache | Redis | Cache trong tiến trình | Dùng chung khi scale nhiều replica; có fallback bộ nhớ khi Redis lỗi |
| Giám sát | Prometheus + Grafana + Alertmanager | ELK, Datadog | Đúng yêu cầu của đề, mã nguồn mở, PromQL đủ cho cả metric hệ thống lẫn metric model |
| Đóng gói | 1 Dockerfile multi-stage (runtime / test) | Image riêng cho từng service | Api và worker dùng chung code, chỉ khác lệnh chạy; stage `test` dùng cho CI |

## 7. Phân tích đánh đổi (trade-offs)

### 7.1. Các quyết định chính

| Quyết định | Được | Mất | Cách giảm rủi ro |
|---|---|---|---|
| Model tuyến tính thay vì transformer | p95 27 ms, chạy CPU, retrain 3 phút, giải thích chính xác | Trần chất lượng thấp hơn (fine-tune transformer trên AG News thường đạt khoảng 0.94–0.95) | Registry cho phép thay model mà không đổi API; gate chặn model mới kém hơn |
| Tự động định tuyến 86%, phần còn lại có cờ hoặc người duyệt | Độ chính xác phần tự động 96% | ~14% tin vẫn cần người xem | Ngân sách duyệt khoảng 100 tin/ngày; chỉ tin `review` bắt buộc phải duyệt |
| Shadow thay vì A/B test | Không người dùng nào nhận kết quả của model chưa kiểm chứng | So sánh chỉ dựa trên độ đồng thuận và nhãn hậu kiểm, không đo trực tiếp tác động business | Gate dùng tập test cố định và nhãn của reviewer |
| Retrain theo sự kiện (≥ 20 nhãn hoặc PSI > 0.2) thay vì theo lịch | Chỉ retrain khi có thông tin mới; phản ứng nhanh với drift | Phức tạp hơn cron | Cooldown 30 phút; retrain do drift chỉ chạy khi đã có nhãn mới |
| Nhân nhãn người ×20 khi retrain | 20–100 nhãn mới đủ sức thay đổi model 114k mẫu | Có nguy cơ overfit vào nhãn nhiễu | Reviewer xác nhận trước; gate trên tập test cố định |
| Uvicorn 1 tiến trình/container | Counter Prometheus nhất quán | Không tận dụng nhiều core trong một container | Scale ngang bằng nhiều replica sau load balancer |
| MLflow backend SQLite | Đơn giản, 1 volume | Không phù hợp nhiều người ghi đồng thời | Đổi sang `--backend-store-uri postgresql://...` khi lên production |
| Lưu văn bản đã che PII, không lưu toàn văn bài báo | Tuân thủ bản quyền và bảo vệ dữ liệu cá nhân | Không tái huấn luyện được trên toàn văn | Tin AG News vốn chỉ có tiêu đề + tóm tắt |

### 7.2. Khả năng mở rộng (scalability)

- **Tải hiện tại:** 5.000 tin/ngày, trung bình 0,06 tin/giây. Một replica API xử lý batch 50 tin trong khoảng 0,3 giây, dư tải rất nhiều.
- **Scale ngang:** API stateless (model trong RAM, trạng thái nằm ở Postgres và Redis). Chỉ cần `docker compose up --scale api=3` đặt sau một reverse proxy. Cache Redis dùng chung giữa các replica.
- **Điểm nghẽn tiếp theo:** ghi Postgres. Có thể chuyển sang ghi theo lô, hoặc đẩy qua hàng đợi (Redis Streams) khi vượt khoảng 500 tin/giây.
- **Retrain** chạy trong worker riêng nên không ảnh hưởng latency phục vụ. Khi dữ liệu lớn hơn, có thể chạy worker trên máy khác.

### 7.3. Chi phí

- **Phần cứng:** cả 9 service chạy trên 1 máy 4 vCPU / 16 GB.
- **RAM đo khi chạy:**

  | Service | RAM |
  |---|---|
  | api | khoảng 0,7 GB khi đã nạp model |
  | worker | khoảng 1,3 GB khi rảnh, 2,2 GB khi retrain |
  | mlflow | khoảng 1,1 GB |
  | Các service còn lại | dưới 0,25 GB mỗi service |

- **Không tốn phí dịch vụ ngoài:** không GPU, không bản quyền phần mềm, không gọi API trả tiền.
- **Chi phí vận hành:** khoảng 2 giờ/tuần của kỹ sư MLOps (giả định ở phần A).

### 7.4. Độ phức tạp và chế độ lỗi

| Thành phần lỗi | Ảnh hưởng | Hành vi của hệ thống |
|---|---|---|
| MLflow | Không nạp được model mới | API tiếp tục dùng model đang nạp, retrain thất bại và được ghi lại |
| Prefect / worker | Không retrain, không kiểm tra drift | Serving không bị ảnh hưởng; cảnh báo `ServiceDown` (worker) |
| Redis | Mất cache | Tự chuyển sang cache trong bộ nhớ, latency tăng nhẹ |
| Postgres | Không lưu được log và feedback | `/health` báo `degraded`; dự đoán vẫn trả về được |
| Model mới kém | Rủi ro định tuyến sai | Gate chặn trước khi promote; sau khi promote vẫn rollback được trong vài giây |

## 8. Bảo mật

- Các endpoint `/admin/*` yêu cầu header `X-Admin-Token`.
- Secret đặt trong `.env`, file này không được commit.
- Container chạy bằng user không phải root (uid 1000).
- Postgres và Redis không mở cổng ra máy host.
- PII được che trước khi ghi log. ID người dùng được giả danh hóa bằng HMAC-SHA256 có salt.
- Dữ liệu chưa được gán nhãn quá 90 ngày sẽ bị xóa tự động.

## 9. Cấu trúc repo

```
.
├─ src/classops/          code (data, models, api, flows, registry, drift, explain, privacy)
├─ tests/                 unit / integration / data / model
├─ monitoring/            prometheus.yml, alerts.yml, alertmanager.yml, grafana/
├─ scripts/               simulate_traffic.py, build_dashboards.py, export_openapi.py
├─ config/routing.json    bảng kênh → phòng ban (cấu hình, không phải ML)
├─ docs/                  tài liệu phần A–F, hướng dẫn vận hành, kịch bản demo, openapi.json
├─ Dockerfile, docker-compose.yml, requirements*.txt, pyproject.toml
└─ README.md, ARCHITECTURE.md, CONTRIBUTING.md
```
