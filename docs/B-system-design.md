# Phần B – System Design & Architecture (15%)

> **Đọc file này để nắm:** hệ thống gồm những khối nào, dữ liệu đi qua chúng ra sao, vì sao chọn công nghệ này, và đã đánh đổi những gì.
>
> - File này là bản **giải thích đầy đủ** cho người đọc. [ARCHITECTURE.md](../ARCHITECTURE.md) ở thư mục gốc là bản nộp theo yêu cầu đề, cùng nội dung nhưng ngắn gọn hơn.
> - Chi tiết hiện thực từng khối: [C-implementation.md](C-implementation.md).

---

## 0. Đề yêu cầu gì và đã làm ở đâu

| Yêu cầu của đề (phần B) | Đã làm | Mục |
|---|---|---|
| Architecture diagram (sơ đồ kiến trúc) | Sơ đồ 3 vùng: Serving, Learning, Observability | §2 |
| Component design (thiết kế thành phần) | 9 service, 13 module, 6 bảng dữ liệu | §3 |
| Data flow diagram (sơ đồ luồng dữ liệu) | 3 luồng: suy luận, vòng học liên tục, huấn luyện | §4 |
| Technology stack justification | Bảng chọn / không chọn / lý do cho 9 nhu cầu | §6 |
| Trade-offs: scalability, cost, complexity | Bảng 8 quyết định; mở rộng, chi phí, chế độ lỗi | §7 |

---

## 1. Tóm tắt trong 1 phút

Hệ thống chia làm **3 vùng tách biệt**:

| Vùng | Gồm | Nhiệm vụ | Nếu vùng này hỏng |
|---|---|---|---|
| **Serving** (luôn chạy) | api, redis, postgres | Nhận tin, phân loại trong ~25 ms, gửi đến phòng ban, ghi log | Hệ thống ngừng phục vụ (nên phải đơn giản, nhanh, ổn định) |
| **Learning** (chạy nền) | worker, prefect, mlflow | Đo drift, huấn luyện lại, quản lý phiên bản model | Serving vẫn chạy bằng model đang nạp; chỉ tạm ngừng tự học |
| **Observability** (quan sát) | prometheus, alertmanager, grafana | Thu metric, vẽ dashboard, cảnh báo | Serving và Learning vẫn chạy; chỉ mất khả năng nhìn thấy |

**Ý tưởng cốt lõi:** việc học (nặng, chậm, có thể lỗi) không bao giờ được làm chậm hay làm hỏng việc phục vụ. Model mới chỉ vào phục vụ sau khi qua shadow và quality gate, và luôn rollback được.

---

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
- **Mũi tên từ ngoài vào:** bộ thu thập tin (RSS, newsletter) gửi tin vào API theo lô. Trong đồ án, việc này được mô phỏng bằng `scripts/simulate_traffic.py`.
- **API trả kết quả về phòng ban.** Việc gửi email hoặc Teams thật nằm ngoài phạm vi; hệ thống trả danh sách phòng ban trong kết quả.
- **Ba nhóm người dùng** chạm vào hệ thống ở 3 chỗ khác nhau:
  - Phòng ban: phản hồi "đúng / sai kênh / không liên quan".
  - Reviewer: gán nhãn trong hàng đợi.
  - Kỹ sư MLOps: xem dashboard, promote hoặc rollback.
- **API và worker không gọi nhau trực tiếp.** Chúng trao đổi qua Postgres (nhãn, báo cáo drift, sự kiện) và MLflow (phiên bản model). Nhờ vậy một bên ngừng thì bên kia vẫn chạy.
- **Alertmanager gửi cảnh báo ngược về API**, để cảnh báo hiện ngay trên giao diện `/ui` mà không cần thêm hệ thống nhắn tin.

---

## 3. Thiết kế thành phần

### 3.1. Chín service

| Service | Trách nhiệm | Vào / ra | Cổng | Chờ |
|---|---|---|---|---|
| `api` | Phân loại, quyết định 3 tầng, định tuyến, giải thích, nhận feedback và nhãn, promote/rollback, xuất metric, giao diện web | HTTP JSON; ghi Postgres; đọc Redis, MLflow | 8000 | postgres, redis, mlflow |
| `redis` | Cache dự đoán theo (phiên bản model, hash văn bản), TTL 1 giờ, LRU 128 MB | key/value | nội bộ | – |
| `postgres` | Lưu dự đoán (đã che PII), phản hồi, nhãn, báo cáo drift, cảnh báo, sự kiện model | SQL | nội bộ | – |
| `worker` | Train model đầu tiên khi khởi động; chạy flow `drift-check` (mỗi 120 s) và `retrain-on-feedback`; xóa dữ liệu cũ sau 90 ngày | đọc Postgres + dataset; ghi MLflow | 9101 (metric) | postgres, mlflow, prefect |
| `prefect` | Điều phối flow: lịch chạy, lịch sử, giao diện, kích hoạt thủ công | API Prefect | 4200 | – |
| `mlflow` | Tracking thí nghiệm + Model Registry (alias) | REST | 5001 | – |
| `prometheus` | Thu metric mỗi 10 s, đánh giá 6 luật cảnh báo | scrape HTTP | 9090 | api, worker |
| `alertmanager` | Gom nhóm, gửi cảnh báo (webhook về API) | HTTP | 9093 | prometheus |
| `grafana` | 2 dashboard provision sẵn: *Service*, *Model health* | PromQL | 3000 | prometheus |

`api` và `worker` dùng **cùng một image**, chỉ khác lệnh chạy. Code dự đoán và code huấn luyện vì vậy luôn cùng phiên bản, tránh lỗi "train một kiểu, phục vụ một kiểu" (training–serving skew).

### 3.2. Các module trong `src/classops`

| Module | Trách nhiệm | Dùng bởi |
|---|---|---|
| `data/ingest.py` | Tải AG News (Hugging Face) và 20 Newsgroups; cắt bài 20NG về 400 ký tự; tách dòng tin mô phỏng 5% | worker, CI |
| `data/clean.py` | Giải mã ký tự, bỏ HTML và URL, **xóa tên hãng tin** | api, worker |
| `data/validate.py` | Kiểm tra chất lượng dữ liệu, khử trùng lặp, chặn rò rỉ train/test | worker, test |
| `models/bundle.py` | `NewsClassifier`: TF-IDF → LR, temperature, OOD, embedding, nhánh cấp 2 | api, worker |
| `drift.py` | PSI cho nhãn, độ tin cậy, embedding | worker |
| `evaluate.py` | F1, ECE, coverage, OOD AUROC, fairness, latency, biểu đồ | worker |
| `explain.py` | LIME tự cài, đóng góp tuyến tính, tin gần nhất | api |
| `privacy.py` | Che PII, giả danh hóa ID bằng HMAC | api |
| `registry.py` | Log run, đăng ký model, alias, **quality gate**, promote/rollback | api, worker |
| `store.py` | 6 bảng và truy vấn (SQLAlchemy Core; Postgres hoặc SQLite) | api, worker |
| `train.py`, `experiments.py` | Pipeline huấn luyện; quét 8 cấu hình | worker, CLI |
| `flows/` | Flow Prefect và entrypoint của worker | worker |
| `api/` | App FastAPI, schema, service (nạp model, cache, shadow, quyết định), metric, giao diện `/ui` | api |

### 3.3. Dữ liệu lưu trong Postgres (`store.py`)

| Bảng | Một dòng là | Cột chính | Dùng để |
|---|---|---|---|
| `predictions` | Một tin đã phân loại | văn bản **đã che PII**, kênh, xác suất, độ tin cậy, entropy, điểm OOD, quyết định, kênh 2, phiên bản model, dự đoán shadow, 8 chiều embedding, trạng thái (`open` / `disputed` / `labeled`) | Hàng đợi gán nhãn, đo drift, so sánh shadow |
| `feedback` | Một lần phản hồi | id dự đoán, loại (`confirm` / `correct` / `irrelevant`), nhãn, vai trò, **ID người dùng đã băm** | Tỉ lệ báo sai (KPI business), đưa tin vào hàng đợi |
| `labels` | Một nhãn người gán | id dự đoán, nhãn, người gán (đã băm), đã dùng ở phiên bản nào | Dữ liệu retrain |
| `drift_reports` | Một lần kiểm tra drift | PSI nhãn, độ tin cậy, embedding, max; có kích hoạt retrain không | Metric drift, lịch sử |
| `alerts` | Một cảnh báo nhận từ Alertmanager | tên, trạng thái, mức, tóm tắt | Hiển thị trên `/ui` |
| `model_events` | Một sự kiện vòng đời model | `bootstrap`, `train_started`, `train`, `train_failed`, `promote`, `gate_failed`, `rollback`; phiên bản; chi tiết | Khóa retrain, thời gian chờ, truy vết |

**Thiết kế đáng chú ý:**
- Hàng đợi gán nhãn chỉ là một truy vấn: lấy tin `disputed` hoặc có quyết định `review` / `flag` / `ood`, sắp tin bị báo sai trước, rồi entropy giảm dần. Đây là **active learning theo độ không chắc chắn**: người duyệt gán nhãn những tin model phân vân nhất, nên mỗi nhãn có giá trị nhất.
- Bảng `model_events` vừa là nhật ký kiểm toán, vừa là **khóa** chống 2 lần retrain chồng nhau.
- Không có bảng nào lưu tên, email người dùng hay toàn văn bài báo.

---

## 4. Luồng dữ liệu

### 4.1. Luồng suy luận: một tin đi qua hệ thống

```mermaid
sequenceDiagram
  autonumber
  participant S as Bộ thu thập tin
  participant A as api
  participant R as redis
  participant M as Champion (RAM)
  participant C as Challenger (shadow)
  participant P as postgres
  S->>A: POST /predict {title, text, source}
  A->>R: GET pred:{version}:{sha256(text)}
  alt có trong cache
    R-->>A: kết quả đã tính
  else chưa có
    A->>M: làm sạch → TF-IDF → LR → softmax(z/T)
    M-->>A: xác suất 4 kênh, điểm OOD, embedding
    A->>A: quyết định: ood / auto / flag (+kênh 2) / review
    A->>R: lưu 1 giờ
  end
  A->>C: dự đoán shadow (không trả về client)
  A-->>S: kênh, phòng ban, quyết định, độ tin cậy, id
  A->>P: (nền) lưu dự đoán đã che PII
```

**Kể bằng một ví dụ.** 07:00 sáng, bộ thu thập gửi tin *"US weighs new tariffs on Southeast Asian electronics imports…"*:

1. API kiểm tra cache: chưa có.
2. Làm sạch văn bản, tính TF-IDF, model cho xác suất: Business 0.73, World 0.19, Sci/Tech 0.07, Sports 0.01.
3. Điểm OOD 0.39, dưới ngưỡng: đây là tin trong phạm vi.
4. 0.73 thấp hơn `t_auto` 0.79 nhưng ≥ 0.5, nên quyết định là `flag`: gửi Ban Chiến lược và Tài chính, kèm cờ "chưa chắc". Kênh 2 (0.19) dưới 0.30 nên không gửi kép.
5. Trả kết quả kèm `id`. Sau đó, ở nền, ghi vào Postgres văn bản đã che PII.
6. Vì là tin `flag`, tin này cũng nằm trong hàng đợi để reviewer xem.
7. Nếu Ban Chiến lược bấm "không liên quan", tin chuyển trạng thái `disputed` và nhảy lên đầu hàng đợi.

**Quy tắc quyết định:**

| Điều kiện | Quyết định | Hành động |
|---|---|---|
| Điểm OOD > ngưỡng | `ood` | Không gửi ai; lưu lại để duyệt |
| Xác suất cao nhất ≥ `t_auto` (0.79) | `auto` | Gửi thẳng phòng ban |
| Xác suất cao nhất ≥ 0.5 | `flag` | Gửi kèm cờ; nếu kênh 2 ≥ 0.30 thì gửi cả phòng ban kênh 2 |
| Còn lại | `review` | Vào hàng đợi người duyệt |

`t_auto` không chỉnh tay: khi train, hệ thống tìm ngưỡng thấp nhất giữ độ chính xác ≥ 96% trên tập validation.

### 4.2. Vòng học liên tục

```mermaid
flowchart LR
  F[Phòng ban bấm 'sai / không liên quan'] --> Q[Hàng đợi gán nhãn<br/>bị báo sai trước, entropy cao trước]
  RV[Tin review / flag / ood] --> Q
  Q -->|Reviewer gán nhãn| L[(labels)]
  D[drift-check mỗi 120 s<br/>PSI 500 dự đoán gần nhất] -->|PSI > 0.2| AL[Cảnh báo DataDriftDetected]
  L -->|≥ 20 nhãn mới| T[retrain-on-feedback]
  D -->|PSI > 0.2 và có nhãn mới, chờ 30 phút| T
  T -->|AG News + nhãn người ×20| MR[MLflow: phiên bản mới<br/>alias = challenger]
  MR --> SH[API chạy shadow, đo độ đồng thuận]
  SH --> G{Quality gate}
  G -->|đạt| PR[promote: champion ← challenger<br/>previous ← champion cũ]
  G -->|không đạt| KEEP[giữ champion, ghi gate_failed]
  PR -->|sự cố| RB[rollback: champion ← previous]
```

**Bốn chốt an toàn trên đường từ nhãn mới đến model phục vụ:**

| Chốt | Ngăn chặn điều gì |
|---|---|
| Reviewer xác nhận nhãn | Nhãn sai hoặc phản hồi ác ý từ một người |
| Shadow | Model mới hành xử khác lạ trên lưu lượng thật, trước khi ai nhận kết quả của nó |
| Quality gate: F1 không giảm quá 0.005, không kênh nào giảm quá 0.02, latency không tăng quá 20%, không thua trên nhãn người | Model mới kém hơn trên tập test cố định |
| Rollback | Sự cố phát hiện sau khi promote |

**Vì sao promote cần con người bấm**, không tự động hoàn toàn: đây là thay đổi ảnh hưởng đến mọi phòng ban. Bước 2–4 (phát hiện drift, retrain, đăng ký challenger) tự động; quyết định cuối thuộc về kỹ sư MLOps sau khi xem dashboard.

**Đã chạy thật trên Docker:**

| Bước | Kết quả |
|---|---|
| Lưu lượng bình thường | 659 tin |
| Mô phỏng mùa World Cup | PSI 0.53, cảnh báo bật |
| Reviewer gán nhãn | 30 nhãn |
| Tự retrain | ~3 phút, ra challenger v2: F1 0.9196 so với 0.9208 |
| Shadow | Đồng thuận 98.7% |
| Promote, rồi rollback | Thành công |

### 4.3. Luồng huấn luyện

```
tải dữ liệu → làm sạch → khử trùng lặp → validate → tách 5% dòng tin mô phỏng
  → chia 95/5 (train/val) → fit (TF-IDF, LR, temperature, t_auto, ngưỡng OOD, SVD, cấp 2)
  → đánh giá trên test cố định → vẽ biểu đồ → log MLflow → đăng ký phiên bản → gán alias
```

- **Lần đầu khởi động:** worker chạy luồng này và gán alias `champion`.
- **Khi retrain:** thêm nhãn người (đã lọc trùng tập test, nhân ×20) và gán alias `challenger`.
- **Bước validate dừng pipeline** nếu phát hiện rò rỉ train/test hoặc dữ liệu lỗi.

---

## 5. Thiết kế model (tóm tắt)

| Thành phần | Lựa chọn | Kết quả (test AG News) |
|---|---|---|
| Đặc trưng | TF-IDF từ 1–2-gram (300k) + ký tự 3–5-gram (300k) | – |
| Bộ phân loại | Logistic Regression, C = 4 | **Macro-F1 0.919**, F1 thấp nhất 0.886 |
| Hiệu chỉnh | Temperature scaling | **ECE 0.012** |
| Định tuyến chọn lọc | `t_auto` tự hiệu chỉnh | **85.9% tự động**, chính xác 96.2% |
| Phát hiện OOD | Energy + tỉ lệ thiếu từ vựng | **AUROC 0.962** (kNN chỉ 0.42, MSP 0.88, energy 0.91) |
| Embedding | SVD 64 chiều | Dùng cho tin gần nhất và drift |
| Phân cấp | Nhánh Sci/Tech → 3 nhãn con | Macro-F1 0.821 |
| Hiệu năng | 1 tin, CPU | **p95 27 ms**; train ~3 phút; file model ~80 MB |

Chi tiết và cách chọn cấu hình: [C-implementation.md](C-implementation.md) §3–§6.

---

## 6. Lý do chọn công nghệ

| Nhu cầu | Chọn | Không chọn | Lý do |
|---|---|---|---|
| Model | TF-IDF + Logistic Regression | Sentence embedding (e5-small), fine-tune BERT | Đạt 0.919 ≥ mục tiêu 0.915 trên CPU, p95 27 ms; tuyến tính nên giải thích chính xác; retrain 3 phút. Embedding cần PyTorch (image nặng thêm ~1 GB), retrain lâu hơn nhiều lần. Là hướng nâng cấp khi chuyển sang tiếng Việt |
| API | FastAPI | Flask, Django | Kiểm tra dữ liệu bằng Pydantic; Swagger tự sinh (phục vụ phần F); có background task |
| Tracking + registry | MLflow | Weights & Biases, DVC | Tự host được; registry có alias cho champion / challenger / previous; đúng gợi ý của đề |
| Orchestration | Prefect 3 | Airflow, cron | Nhẹ: 1 server + 1 worker (Airflow cần 3–4 service). Flow là hàm Python thường; có giao diện và kích hoạt qua API |
| Drift | PSI tự viết (~40 dòng) | Evidently | Đủ dùng, có unit test, không thêm thư viện nặng. Evidently hợp khi cần báo cáo HTML phong phú |
| Lưu trữ | PostgreSQL | MongoDB, SQLite | Truy vấn hàng đợi có thứ tự, join phản hồi, đảm bảo giao dịch. SQLite vẫn dùng cho test nhờ SQLAlchemy |
| Cache | Redis | Cache trong tiến trình | Dùng chung giữa nhiều replica; tự chuyển sang cache bộ nhớ khi Redis lỗi |
| Giám sát | Prometheus + Grafana + Alertmanager | ELK, Datadog | Đúng yêu cầu đề, mã nguồn mở; PromQL đủ cho cả metric hệ thống lẫn metric model |
| Đóng gói | 1 Dockerfile multi-stage | Image riêng mỗi service | api và worker chung code; stage `test` dùng cho CI |

---

## 7. Phân tích đánh đổi

### 7.1. Tám quyết định chính

| Quyết định | Được | Mất | Giảm rủi ro bằng |
|---|---|---|---|
| Model tuyến tính thay transformer | Nhanh, chạy CPU, retrain 3 phút, giải thích chính xác | Trần chất lượng thấp hơn (transformer ~0.94–0.95) | Registry thay model mà không đổi API; gate chặn model kém |
| Chỉ tự động 86%, còn lại gắn cờ hoặc người duyệt | Độ chính xác phần tự động 96% | ~14% tin vẫn cần người xem | Chỉ tin `review` (~1%) bắt buộc phải duyệt; tin `flag` vẫn được gửi |
| Shadow thay A/B test | Không ai nhận kết quả của model chưa kiểm chứng | Không đo trực tiếp tác động business của model mới | Gate dùng test cố định + nhãn reviewer |
| Retrain theo sự kiện thay theo lịch | Chỉ train khi có thông tin mới; phản ứng nhanh với drift | Phức tạp hơn cron | Thời gian chờ 30 phút; khóa chống chạy chồng |
| Nhân nhãn người ×20 | 20–100 nhãn đủ thay đổi model 113k mẫu | Có thể overfit nhãn nhiễu | Reviewer xác nhận; gate trên test cố định |
| Uvicorn 1 tiến trình mỗi container | Counter Prometheus nhất quán | Không tận dụng nhiều core trong một container | Scale ngang bằng replica |
| MLflow dùng backend SQLite | Đơn giản, 1 volume | Không hợp nhiều người ghi đồng thời | Đổi sang Postgres khi lên production |
| Chỉ lưu văn bản đã che PII, không lưu toàn văn | Bảo vệ dữ liệu cá nhân, tôn trọng bản quyền | Không retrain được trên toàn văn | Tin AG News vốn chỉ là tiêu đề + tóm tắt |

### 7.2. Khả năng mở rộng

- **Tải hiện tại:** ~5.000 tin/ngày, tức khoảng 0.06 tin/giây. Một replica API xử lý batch 50 tin trong ~0.3 giây, dư tải rất nhiều.
- **Scale ngang:** API không giữ trạng thái (model trong RAM, trạng thái ở Postgres và Redis). Chạy `docker compose up --scale api=3` sau một reverse proxy; cache Redis dùng chung.
- **Điểm nghẽn tiếp theo:** ghi Postgres. Khi vượt ~500 tin/giây, chuyển sang ghi theo lô hoặc qua hàng đợi (Redis Streams).
- **Huấn luyện** chạy trong worker riêng nên không ảnh hưởng latency phục vụ. Dữ liệu lớn hơn thì đưa worker sang máy khác.

### 7.3. Chi phí

- **Phần cứng:** cả 9 service chạy trên 1 máy 4 vCPU / 16 GB, không GPU.
- **RAM đo bằng `docker stats`:** api ~0.7 GB; worker ~1.3 GB khi rảnh, ~2.2 GB khi retrain; mlflow ~1.1 GB; mỗi service còn lại dưới 0.25 GB.
- **Không phí dịch vụ ngoài:** không GPU, không bản quyền, không gọi API trả tiền.
- **Công vận hành:** khoảng 2 giờ/tuần của kỹ sư MLOps, cộng ~30 phút/ngày duyệt nhãn (giả định ở phần A).

### 7.4. Độ phức tạp và chế độ lỗi

**Độ phức tạp:** 9 service so với 1 script là đánh đổi lớn nhất. Đổi lại, mỗi service làm một việc và có thể hỏng riêng mà không kéo hệ thống sập theo:

| Thành phần lỗi | Ảnh hưởng | Hệ thống phản ứng |
|---|---|---|
| MLflow | Không nạp được model mới | API tiếp tục dùng model đang nạp; retrain ghi `train_failed` |
| Prefect / worker | Không retrain, không đo drift | Serving không ảnh hưởng; cảnh báo `ServiceDown` |
| Redis | Mất cache | Tự chuyển sang cache bộ nhớ; latency tăng nhẹ |
| Postgres | Không lưu log, phản hồi | `/health` báo `degraded`; dự đoán vẫn trả về |
| Model mới kém | Rủi ro định tuyến sai | Gate chặn trước; rollback trong vài giây nếu đã promote |

---

## 8. Bảo mật

| Biện pháp | Chi tiết |
|---|---|
| Xác thực quản trị | `/admin/*` yêu cầu header `X-Admin-Token`, sai trả 401 |
| Secret | Nằm trong `.env`, không commit; `.env.example` chỉ có giá trị mẫu |
| Container | Chạy bằng user không phải root (uid 1000) |
| Mạng | Postgres và Redis không mở cổng ra máy host |
| Dữ liệu cá nhân | Che PII trước khi ghi log; ID người dùng băm bằng HMAC-SHA256 có salt |
| Lưu trữ | Dữ liệu chưa gán nhãn quá 90 ngày bị xóa tự động |
| Mã nguồn | `ruff` với bộ luật bảo mật `S` (bandit) chạy trong CI |

---

## 9. Câu hỏi hội đồng có thể hỏi

| Câu hỏi | Ý trả lời |
|---|---|
| Vì sao cần 9 service, có phức tạp quá không? | Mỗi service đáp ứng một yêu cầu của đề (serving, tracking, orchestration, monitoring, alerting). Tách vùng giúp việc học không làm hỏng việc phục vụ. Tất cả chạy bằng một lệnh `docker compose up`. |
| API và worker giao tiếp thế nào? | Không gọi trực tiếp. Qua Postgres (nhãn, drift, sự kiện) và MLflow (alias model). API tự kiểm tra alias mỗi 30 giây. |
| Nếu MLflow chết thì sao? | API vẫn phục vụ bằng model đang nạp trong RAM. Chỉ không nạp được model mới. |
| Vì sao Prefect mà không Airflow? | Airflow cần scheduler, webserver, database riêng (3–4 service); Prefect chỉ cần 1 server, flow là hàm Python thường. Với 2 flow, Prefect đủ và nhẹ hơn. |
| Vì sao shadow mà không A/B test? | A/B nghĩa là một nhóm phòng ban nhận kết quả của model chưa kiểm chứng. Với tin quan trọng (pháp chế, rủi ro), shadow an toàn hơn. |
| Scale lên 100 lần thì sao? | 500.000 tin/ngày vẫn chỉ ~6 tin/giây. Thêm replica API; điểm nghẽn đầu tiên là ghi Postgres, xử lý bằng ghi theo lô. |
| Đơn vị đo latency 27 ms là gì? | Thời gian model xử lý 1 tin trên 1 luồng CPU, phân vị 95, đo trên 200 tin test. Lần gọi đầu sau khi khởi động chậm hơn (~230 ms) do nạp bộ nhớ. |
