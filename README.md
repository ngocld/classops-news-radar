# ClassOps – Radar tin tức doanh nghiệp

**DDM501 – AI in Production · Final project · Topic 9: Document Classification System (Phương án 3)**

ClassOps là hệ thống phân loại và định tuyến tin tức **tự học** của Sen Vàng Group (một doanh nghiệp sản xuất và xuất khẩu hư cấu). Mỗi ngày hệ thống đọc khoảng 5.000 tin tiếng Anh và làm các việc sau:
- Phân loại vào 4 kênh: **World, Sports, Business, Sci/Tech**.
- Lọc tin ngoài phạm vi (OOD).
- Gửi tin đến đúng phòng ban nội bộ.
- Học lại từ phản hồi của người dùng và từ sự thay đổi của dòng tin (drift).

| Kết quả (test AG News, 7.600 tin) | Giá trị | Mục tiêu (phần A) |
|---|---|---|
| Macro-F1 / F1 kênh thấp nhất | **0.919** / 0.886 | ≥ 0.915 / ≥ 0.88 |
| Tỉ lệ tự động định tuyến / độ chính xác trên phần tự động | **86%** / 96.2% | ≥ 80% / ≥ 95% |
| Calibration (ECE) | 0.012 | ≤ 0.05 |
| Phát hiện tin ngoài phạm vi (AUROC) | 0.962 | ≥ 0.90 |
| Latency p95 cho 1 tin (CPU) | 27 ms | ≤ 200 ms |
| So với baseline "luật theo tên nguồn" | 92% so với 13% tin được định tuyến đúng | – |

## Kiến trúc

```mermaid
flowchart LR
  RSS[Nguồn tin] --> API[api · FastAPI]
  API --> DEP[6 phòng ban]
  DEP -- phản hồi --> API
  API <--> REDIS[(redis)]
  API --> PG[(postgres)]
  API <-- champion / challenger --> MLF[mlflow registry]
  WORKER[worker · Prefect flows] --> MLF
  WORKER <--> PG
  PREFECT[prefect] <--> WORKER
  PROM[prometheus] --> API
  PROM --> AM[alertmanager] --> API
  GRAF[grafana] --> PROM
```

9 service trong `docker-compose.yml`, chia 3 vùng:
- **Serving:** `api`, `redis`, `postgres`.
- **Learning:** `worker`, `prefect`, `mlflow`.
- **Observability:** `prometheus`, `alertmanager`, `grafana`.

Chi tiết xem [ARCHITECTURE.md](ARCHITECTURE.md).

## Khởi động nhanh (khoảng 10 phút)

Yêu cầu: Docker + Compose v2, 4 vCPU, 8 GB RAM.

```bash
cp .env.example .env            # đổi mật khẩu và token
docker compose up -d --build
docker compose logs -f worker   # lần đầu: tải dữ liệu + train model (~3–4 phút), chờ "serving Prefect deployments"
```

| Giao diện | URL |
|---|---|
| ClassOps UI (phân loại, hàng đợi gán nhãn, model) | http://localhost:8000/ui |
| Swagger API docs | http://localhost:8000/docs |
| Grafana (dashboard *Model health*, *Service*) | http://localhost:3000 |
| MLflow (runs, Model Registry) | http://localhost:5001 |
| Prefect (flows) | http://localhost:4200 |
| Prometheus / Alertmanager | http://localhost:9090 · http://localhost:9093 |

## Sử dụng API

```bash
# Phân loại + định tuyến, kèm giải thích
curl -X POST "localhost:8000/predict?explain=true" -H "Content-Type: application/json" -d '{
  "title": "Nvidia posts record quarterly profit on AI chip demand",
  "text": "Shares rose 6% after the chip maker reported revenue above analyst forecasts."}'

# Phòng ban báo sai kênh -> vào hàng đợi người duyệt
curl -X POST localhost:8000/feedback -H "Content-Type: application/json" \
  -d '{"prediction_id": "<id>", "kind": "correct", "label": "Sci/Tech"}'

# Hàng đợi gán nhãn (sắp theo độ không chắc chắn) và gán nhãn
curl localhost:8000/labeling/queue?limit=10
curl -X POST localhost:8000/labeling/<id> -H "Content-Type: application/json" -d '{"label": "Business"}'

# Vòng đời model (cần ADMIN_TOKEN)
curl -X POST localhost:8000/admin/promote -H "X-Admin-Token: $ADMIN_TOKEN"
curl -X POST localhost:8000/admin/rollback -H "X-Admin-Token: $ADMIN_TOKEN"
```

Danh sách endpoint đầy đủ có tại `/docs`. Bản OpenAPI export nằm ở [docs/openapi.json](docs/openapi.json).

## Demo vòng học liên tục

```bash
python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt   # Windows: .venv\Scripts\pip
export PYTHONPATH=src
python scripts/simulate_traffic.py normal --n 800      # lưu lượng bình thường
python scripts/simulate_traffic.py worldcup --n 700    # tin Sports lên 60% -> PSI > 0.2 -> cảnh báo DataDriftDetected
python scripts/simulate_traffic.py label --n 30        # người duyệt gán 30 nhãn -> worker tự retrain -> challenger
curl -X POST localhost:8000/admin/promote -H "X-Admin-Token: $ADMIN_TOKEN"   # promote qua quality gate
```

Kịch bản thuyết trình đầy đủ: [docs/demo-script.md](docs/demo-script.md).

## Phát triển và kiểm thử

```bash
pip install -r requirements-dev.txt
ruff check src tests scripts
pytest tests/unit tests/integration          # nhanh, không cần dữ liệu thật
PYTHONPATH=src python -m classops.train --no-mlflow   # train local -> models/champion.joblib, reports/
pytest tests/data tests/model                # kiểm tra dữ liệu thật + kiểm định model
```

CI/CD (`.github/workflows/ci.yml`) gồm các job:
1. **lint**
2. **unit + integration** (có coverage)
3. **data quality + model validation:** tải dữ liệu, train, chạy test model
4. **docker:** test trong image, rồi smoke test toàn bộ stack compose
5. **release:** push image lên GHCR khi merge vào `main`

## Cấu trúc repo

```
src/classops/      data/ (ingest, clean, validate) · models/bundle.py · train.py · evaluate.py · drift.py
                   explain.py · privacy.py · registry.py · store.py · api/ · flows/
tests/             unit/ · integration/ · data/ · model/
monitoring/        prometheus.yml · alerts.yml (6 luật) · alertmanager.yml · grafana/ (2 dashboard)
scripts/           simulate_traffic.py · build_dashboards.py · export_openapi.py
config/            routing.json (kênh -> phòng ban)
docs/              tài liệu phần A–F · hướng dẫn vận hành · kịch bản demo · openapi.json
reports/           metrics.json + biểu đồ của lần train gần nhất
```

## Tài liệu

| Phần | Tài liệu |
|---|---|
| A – Problem definition | [docs/A-problem-definition.md](docs/A-problem-definition.md) |
| B – System design | [ARCHITECTURE.md](ARCHITECTURE.md) · bản giải thích đầy đủ [docs/B-system-design.md](docs/B-system-design.md) |
| C – Implementation | [docs/C-implementation.md](docs/C-implementation.md) |
| D – Testing & CI/CD | [docs/D-testing-cicd.md](docs/D-testing-cicd.md) |
| E – Responsible AI | [docs/E-responsible-ai.md](docs/E-responsible-ai.md) |
| F – Documentation | [docs/F-documentation.md](docs/F-documentation.md) (bản đồ tài liệu, danh mục nộp bài) · [docs/operations.md](docs/operations.md) · Swagger `/docs` |
| Nhóm và quy trình | [CONTRIBUTING.md](CONTRIBUTING.md) |

## Dữ liệu và giấy phép

- **AG News** (Zhang et al., 2015) và **20 Newsgroups** chỉ được dùng cho mục đích học tập và nghiên cứu.
- Dữ liệu được tải tự động khi chạy, **không commit vào repo**.
- Sen Vàng Group và các nhân vật là hư cấu. Mọi con số kinh doanh trong tài liệu đều là giả định.
