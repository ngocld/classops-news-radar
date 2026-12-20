# Hướng dẫn triển khai và vận hành ClassOps (User guide – phần F)

Dành cho: kỹ sư MLOps (anh Khoa), người duyệt (chị Hà), phòng IT. Thời gian triển khai lần đầu: khoảng 10 phút.

## 1. Yêu cầu

| Thành phần | Tối thiểu |
|---|---|
| Docker Engine + Compose v2 | Docker Desktop 4.x / Engine 24+ |
| CPU / RAM / đĩa | 4 vCPU / 8 GB (khuyến nghị 16 GB) / 10 GB |
| Mạng lần chạy đầu | Tải image và dữ liệu (AG News khoảng 30 MB, 20 Newsgroups khoảng 14 MB) |
| Cổng trống trên máy host | 8000, 5001, 4200, 3000, 9090, 9093. Có thể đổi trong `.env` |

## 2. Triển khai

```bash
git clone <repo-url> classops && cd classops
cp .env.example .env              # đổi POSTGRES_PASSWORD, ADMIN_TOKEN, PII_SALT, GRAFANA_PASSWORD
docker compose up -d --build      # 9 service
docker compose ps                 # chờ api, worker, mlflow, prefect, postgres, redis ở trạng thái healthy
```

**Lần chạy đầu**, worker tự làm các bước sau:
1. Tải dữ liệu vào `./data/raw`.
2. Huấn luyện model đầu tiên. Với `TRAIN_SAMPLE=0` (toàn bộ 120k tin) mất khoảng 3–4 phút; đặt `TRAIN_SAMPLE=20000` thì nhanh hơn.
3. Đăng ký model vào MLflow với alias `champion`.

Trong lúc này, `/health` của API trả về `"model_loaded": false`. API tự nạp model trong vòng 30 giây sau khi worker đăng ký xong.

| Giao diện | URL | Đăng nhập |
|---|---|---|
| Giao diện ClassOps (phân loại, hàng đợi, model) | http://localhost:8000/ui | – (thao tác admin cần `ADMIN_TOKEN`) |
| Swagger / OpenAPI | http://localhost:8000/docs | – |
| Grafana | http://localhost:3000 | Xem ẩn danh được; admin / `GRAFANA_PASSWORD` |
| MLflow | http://localhost:5001 | – |
| Prefect | http://localhost:4200 | – |
| Prometheus / Alertmanager | http://localhost:9090 · http://localhost:9093 | – |

Dừng hệ thống: `docker compose down`. Thêm `-v` để **xóa toàn bộ dữ liệu**, gồm model, nhãn và log.

## 3. Sử dụng hằng ngày

### 3.1. Gửi tin (tích hợp với bộ thu thập RSS)

```bash
curl -X POST localhost:8000/predict/batch -H 'Content-Type: application/json' -d '{
  "items": [{"title": "US weighs new tariffs on Southeast Asian electronics imports",
             "text": "Washington is considering tariffs of up to 25% on components assembled in Vietnam...",
             "source": "Reuters RSS"}]}'
```

Mỗi kết quả trả về các trường sau:

| Trường | Ý nghĩa |
|---|---|
| `channel` | Kênh của tin |
| `departments` | Các phòng ban sẽ nhận tin |
| `decision` | `auto` = gửi luôn · `flag` = gửi kèm cờ "chưa chắc" · `review` = chờ duyệt · `ood` = ngoài phạm vi |
| `confidence` | Độ tin cậy |
| `id` | Dùng để gửi phản hồi |

Tham số `?explain=true` thêm lời giải thích cho dự đoán.

### 3.2. Phòng ban phản hồi

```bash
curl -X POST localhost:8000/feedback -H 'Content-Type: application/json' \
  -d '{"prediction_id": "<id>", "kind": "correct", "label": "Business", "user_id": "nv-0123"}'
```

`kind` nhận một trong 3 giá trị: `confirm` (đúng), `correct` (sai kênh, kèm `label`), `irrelevant` (không liên quan). `user_id` được giả danh hóa trước khi lưu.

### 3.3. Người duyệt gán nhãn (khoảng 30 phút/ngày)

1. Mở http://localhost:8000/ui → tab **Hàng đợi gán nhãn**.
2. Tin bị phòng ban báo sai nằm đầu danh sách; sau đó là tin có độ không chắc chắn cao nhất.
3. Bấm nhãn đúng: World / Sports / Business / Sci/Tech, hoặc **OOD** nếu tin ngoài phạm vi.
4. Khi đủ **20 nhãn mới**, lần drift-check kế tiếp (tối đa 2 phút) sẽ tự retrain.

## 4. Vòng đời model

| Việc | Cách làm |
|---|---|
| Xem model đang chạy | `GET /model/info`, tab **Model & vận hành** trên UI, hoặc MLflow → Models → `classops-news` (alias `champion`, `challenger`, `previous`) |
| Retrain thủ công | `curl -X POST localhost:8000/admin/retrain -H "X-Admin-Token: $ADMIN_TOKEN"`, hoặc nút *Run* của deployment `retrain-on-feedback` trên Prefect UI |
| So sánh challenger | Grafana → *Model health* → "Champion vs challenger (shadow agreement)"; MLflow → so sánh 2 run |
| Promote (có kiểm tra gate) | `curl -X POST localhost:8000/admin/promote -H "X-Admin-Token: $ADMIN_TOKEN"`. Nếu không đạt gate, kết quả trả về `promoted: false` kèm `reasons` |
| Promote bỏ qua gate (chỉ khi khẩn cấp) | Thêm `?force=true` vào lệnh trên. Lệnh này vẫn được ghi vào `model_events` |
| Rollback | `curl -X POST localhost:8000/admin/rollback -H "X-Admin-Token: $ADMIN_TOKEN"`. API nạp lại model cũ ngay lập tức |
| Thí nghiệm (≥ 8 run) | `docker compose exec worker python -m classops.experiments --sample 40000` |

## 5. Cảnh báo và cách xử lý (runbook) {#alerts}

Cảnh báo hiển thị ở Prometheus (`/alerts`) và Alertmanager. API cũng lưu lại cảnh báo: xem `GET /alerts` hoặc tab **Model & vận hành** trên UI.

| Cảnh báo | Mức | Ý nghĩa | Kiểm tra | Xử lý |
|---|---|---|---|---|
| `ServiceDown` | critical | api hoặc worker không scrape được trong 1 phút | `docker compose ps`, `docker compose logs api --tail 100` | `docker compose restart api`. Nếu lỗi do model: rollback |
| `HighLatencyP95` | warning | p95 `/predict` > 200 ms trong 2 phút | Grafana *Service* → Latency; `docker stats` | Kiểm tra CPU (có đang retrain trên cùng máy không?); scale `--scale api=2`; kiểm tra Redis |
| `HighErrorRate` | critical | Lỗi 5xx > 0.5% | `docker compose logs api`, `/health` (database, cache) | Thường do Postgres; khởi động lại service lỗi |
| `HighOODRate` | warning | > 15% tin bị đánh giá ngoài phạm vi (bình thường khoảng 5%) | `/labeling/queue` (lọc decision `ood`), xem nguồn (`source`) | Một nguồn mới đang gửi tin rác thì tắt nguồn đó; nếu là chủ đề hợp lệ mới thì gán nhãn và retrain |
| `DataDriftDetected` | warning | PSI > 0.2 so với dữ liệu huấn luyện | Grafana *Model health* → Drift PSI (label / confidence / embedding); `/model/info` → `drift` | Label PSI cao: phân bố chủ đề đổi (ví dụ World Cup). Embedding PSI cao: văn phong mới. **Ưu tiên gán nhãn hàng đợi**; retrain tự chạy khi có nhãn mới (cooldown 30 phút) |
| `ModelQualityDegraded` | warning | > 5% tin tự động bị phòng ban báo sai trong 1 giờ | Grafana → Feedback; hàng đợi các tin bị báo sai | Gán nhãn, retrain, promote; nếu sau một lần promote thì **rollback** |

## 6. Sao lưu và khôi phục

```bash
# Postgres (dự đoán, nhãn, phản hồi)
docker compose exec postgres pg_dump -U classops classops > backup/classops_$(date +%F).sql
docker compose exec -T postgres psql -U classops classops < backup/classops_2026-12-20.sql

# MLflow (runs + model registry + artifacts)
docker run --rm -v classops_mlflow-data:/mlflow -v "$PWD/backup":/b alpine tar czf /b/mlflow.tgz -C /mlflow .
docker run --rm -v classops_mlflow-data:/mlflow -v "$PWD/backup":/b alpine tar xzf /b/mlflow.tgz -C /mlflow
```

Khuyến nghị sao lưu hằng ngày cho Postgres và sau mỗi lần promote cho MLflow.

## 7. Cấu hình thường gặp

| Biến (`.env`) | Mặc định | Ý nghĩa |
|---|---|---|
| `TRAIN_SAMPLE` | 0 | Số tin dùng để train (0 = toàn bộ) |
| `RETRAIN_MIN_LABELS` | 20 | Số nhãn mới để kích hoạt retrain |
| `PSI_THRESHOLD` | 0.2 | Ngưỡng drift |
| `DRIFT_INTERVAL_S`, `DRIFT_WINDOW` | 120, 500 | Chu kỳ kiểm tra drift và số dự đoán gần nhất được so sánh |
| `RETENTION_DAYS` | 90 | Thời gian giữ tin chưa gán nhãn |
| `T_AUTO`, `T_FLAG`, `DUAL_ROUTE_MIN` | (theo model), 0.5, 0.30 | Ngưỡng quyết định 3 tầng |
| `config/routing.json` | – | Bảng kênh → phòng ban. Sửa xong chạy `docker compose restart api`, **không cần retrain** |

## 8. Xử lý sự cố

| Triệu chứng | Nguyên nhân thường gặp | Cách xử lý |
|---|---|---|
| `/predict` trả 503 "model not loaded" | Worker còn đang train model đầu tiên | `docker compose logs -f worker`, chờ dòng "serving Prefect deployments" |
| Worker dừng ở "waiting for MLflow" | MLflow chưa healthy | `docker compose logs mlflow` |
| Grafana không có số liệu | Chưa có lưu lượng, hoặc Prometheus chưa scrape được | Prometheus → *Status → Targets*; chạy `python scripts/simulate_traffic.py normal --n 300` |
| Không tự retrain dù đủ nhãn | Đang có lần retrain khác chạy (`train_started`), hoặc Prefect lỗi | Prefect UI → Flow runs; `GET /model/info` → `events` |
| Cổng bị trùng | Ứng dụng khác đã dùng 8000/3000/… | Đổi `API_PORT`, `GRAFANA_PORT`… trong `.env` |
