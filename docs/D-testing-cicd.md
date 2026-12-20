# Phần D – Testing & CI/CD (15%)

> **Đọc file này để nắm:** hệ thống được kiểm thử ở những tầng nào, mỗi test kiểm tra điều gì, và pipeline CI/CD trên GitHub Actions chạy ra sao.
>
> **Trạng thái hiện tại:** **73 test, tất cả đều qua** (33 unit, 15 integration, 9 data quality, 16 model validation); `ruff` không báo lỗi.

---

## 0. Đề yêu cầu gì và đã làm ở đâu

| Yêu cầu của đề (phần D) | Đã làm | Nơi |
|---|---|---|
| Unit tests (độ phủ hợp lý) | 33 test cho làm sạch, quyết định 3 tầng, quality gate, drift, model, giải thích, che PII, store, validate | `tests/unit/` |
| Integration tests | 15 test gọi API end-to-end bằng `TestClient` | `tests/integration/` |
| Data validation tests | 9 test trên dữ liệu AG News thật | `tests/data/` |
| Model validation tests | 16 test: ngưỡng chất lượng, kiểm thử hành vi (CheckList), OOD, latency | `tests/model/` |
| CI/CD pipeline (GitHub Actions) | 5 job: lint → test → data + model → Docker + smoke test → phát hành image | `.github/workflows/ci.yml` |

---

## 1. Tóm tắt trong 1 phút

- **4 tầng test**, từ nhanh đến chậm:
  - Unit và integration chạy trong khoảng 3 giây, nhờ một model nhỏ train trên dữ liệu tổng hợp.
  - Data và model chạy trên dữ liệu thật, cần tải dataset và train model.
- **Test model không chỉ kiểm tra F1.** Còn kiểm tra hành vi:
  - Đổi tên hãng tin hoặc tên quốc gia không được làm đổi kết quả.
  - Thêm từ kinh doanh phải làm tăng xác suất Business.
  - Tin rao vặt phải bị chặn.
- **CI chặn merge** khi lint lỗi, test hỏng, model dưới ngưỡng, hoặc image không chạy được.
- **CD:** mỗi lần merge vào `main`, image được đẩy lên GitHub Container Registry (GHCR) với tag `latest` và tag mã commit.
- **Trong lúc chạy,** quality gate (phần C §10) đóng vai trò "test" cho model mới sinh ra từ vòng học liên tục.

---

## 2. Kim tự tháp test

```
                ┌──────────────────────────┐
                │  Model validation (16)    │  dữ liệu thật, model thật · CI job data-model
                ├──────────────────────────┤
                │  Data quality (9)         │  AG News thật · CI job data-model
            ┌───┴──────────────────────────┴───┐
            │  Integration (15)                  │  API + SQLite + model nhỏ · ~1 giây
        ┌───┴────────────────────────────────────┴───┐
        │  Unit (33)                                   │  hàm thuần, model nhỏ · ~2 giây
        └──────────────────────────────────────────────┘
```

**Vì sao unit/integration không dùng dữ liệu thật:**
- `tests/conftest.py` tạo một **corpus tổng hợp** 4 chủ đề (300 câu mỗi chủ đề, có 15% nhiễu) và train `NewsClassifier` với cấu hình thu nhỏ (5.000 đặc trưng, SVD 8 chiều).
- Model này train trong vài trăm ms, cùng code với model thật.
- Nhờ vậy test chạy được ở mọi nơi (máy dev, CI, trong Docker) mà không cần tải 30 MB dữ liệu.
- Integration test dùng **SQLite** thay Postgres và **cache trong bộ nhớ** thay Redis. Store viết bằng SQLAlchemy Core nên chạy được trên cả hai.

---

## 3. Unit tests (33 test, `tests/unit/`)

| File | Test | Kiểm tra điều gì |
|---|---|---|
| `test_clean.py` (6) | `removes_agency_prefix_and_tags` | `(AFP) AFP - ...` và thẻ HTML bị xóa |
| | `decodes_entities_html_and_backslashes` | `#39;` → `'`, bỏ `\`, giải mã HTML |
| | `domain_source_tag_removed` | Thẻ kiểu `(SPACE.com)`, `(PC World)` bị xóa |
| | `keep_source_when_asked` | Tùy chọn giữ tên nguồn hoạt động (dùng cho thí nghiệm so sánh) |
| | `idempotent_and_non_string` | Làm sạch 2 lần cho cùng kết quả; đầu vào không phải chuỗi không gây lỗi |
| | `join_title_and_source_detection` | Ghép tiêu đề + nội dung; nhận diện tin có tên hãng |
| `test_decision_and_gate.py` (7) | `three_tier_decision` ×4 | 4 trường hợp: `auto` (0.9), `flag` (0.6), `flag` + gửi kênh 2 (0.55 / 0.38), `review` (0.4) |
| | `ood_overrides_confidence` | Tin OOD bị chặn dù độ tin cậy cao |
| | `gate_passes_equal_or_better_model` | Model bằng hoặc tốt hơn thì qua gate |
| | `gate_blocks_regressions` | Gate chặn khi F1 giảm quá 0.005, một kênh giảm quá 0.02, latency tăng quá 20%, hoặc thua trên nhãn người |
| `test_drift.py` (4) | `psi_zero_for_identical_distribution` | Hai phân bố giống nhau → PSI = 0 |
| | `world_cup_prior_shift_exceeds_threshold` | Tin thể thao tăng vọt → PSI > 0.2 |
| | `continuous_psi_detects_shift_not_noise` | Dịch chuyển thật thì phát hiện; nhiễu ngẫu nhiên thì không |
| | `label_psi_and_report_keys` | Báo cáo drift có đủ các trường |
| `test_model_and_explain.py` (6) | `probabilities_are_valid` | Xác suất trong [0, 1], tổng bằng 1 |
| | `learns_synthetic_topics` | Model học được 4 chủ đề tổng hợp (accuracy > 0.9) |
| | `ood_score_higher_for_off_topic` | Văn bản lạc đề có điểm OOD cao hơn |
| | `temperature_and_threshold_helpers` | Logit quá tự tin thì tìm ra T > 1, quá rụt rè thì T < 1; hàm chọn ngưỡng `t_auto` đúng |
| | `explanations` | LIME, đóng góp tuyến tính và tin gần nhất trả đúng cấu trúc |
| | `pickle_roundtrip` | Lưu rồi nạp model cho cùng kết quả |
| `test_privacy.py` (4) | `masks_email_phone_card_and_id` | Email, số điện thoại, số thẻ, CMND/CCCD bị thay bằng `[EMAIL]`, `[PHONE]`... |
| | `keeps_ordinary_numbers_and_years` | Năm "2004", "25%" **không** bị che nhầm |
| | `url_query_stripped` | Tham số sau `?` trong URL bị bỏ (có thể chứa token) |
| | `pseudonymize_is_stable_salted_and_irreversible` | HMAC ổn định, phụ thuộc salt, không suy ngược được |
| `test_store.py` (2) | `queue_order_label_and_training_set` | Hàng đợi: tin bị báo sai trước, entropy cao trước; gán nhãn xong thì vào tập train |
| | `retrain_lock` | Khóa retrain: đang có `train_started` thì không cho chạy chồng |
| `test_validate.py` (4) | `clean_frame_passes` | Dữ liệu sạch không bị báo lỗi |
| | `detects_nulls_bad_labels_short_and_imbalance` | Bắt null, nhãn lạ, văn bản quá ngắn, mất cân bằng |
| | `detects_conflicting_duplicates` | Bắt tin trùng nhưng nhãn mâu thuẫn |
| | `dedupe_removes_conflicts_dups_and_test_overlap` | Khử trùng lặp loại đúng 3 loại |

---

## 4. Integration tests (15 test, `tests/integration/test_api.py`)

Khởi động toàn bộ FastAPI app trong tiến trình test (`TestClient`), với model nhỏ, SQLite và cache bộ nhớ.

| Test | Luồng được kiểm tra |
|---|---|
| `health` | `/health` trả `model_loaded: true`, database và cache hoạt động |
| `predict_schema_and_routing` | `/predict` trả đúng schema; phòng ban khớp `routing.json`; quyết định hợp lệ |
| `predict_with_explanation` | `?explain=true` trả kèm trọng số LIME và 3 tin gần nhất |
| `cache_hit_on_repeat` | Gửi lại cùng tin → `cached: true` |
| `validation_errors` ×4 | Văn bản toàn khoảng trắng, quá ngắn, thiếu trường, dài 6.000 ký tự → đều trả **422** |
| `batch_and_limits` | Batch 10 tin trả đủ 10 kết quả và tóm tắt; vượt 1.000 tin → 422 |
| `feedback_queue_label_loop` | **Vòng phản hồi đầy đủ:** dự đoán → phòng ban báo sai → tin lên đầu hàng đợi → reviewer gán nhãn → số nhãn mới tăng |
| `feedback_errors` | `prediction_id` không tồn tại → 404; báo sai kênh mà không kèm nhãn, hoặc nhãn lạ như "Weather" → 422 |
| `pii_is_masked_in_storage` | Gửi tin có email và số điện thoại → trong database chỉ còn `[EMAIL]`, `[PHONE]` |
| `admin_requires_token` | `/admin/*` không có hoặc sai token → **401** |
| `alert_webhook_and_metrics` | Webhook Alertmanager được lưu; `/metrics` có các metric `classops_*` |
| `model_info_routing_and_openapi` | `/model/info`, `/routing` hoạt động; `/openapi.json` có đủ endpoint |

---

## 5. Data quality tests (9 test, `tests/data/test_data_quality.py`)

Chạy trên **file AG News thật** trong `data/raw/` (tự bỏ qua nếu chưa tải).

| Test | Kiểm tra |
|---|---|
| `schema_and_sizes` | Đúng cột; 120.000 train và 7.600 test |
| `no_nulls_or_empty` | Không có giá trị rỗng |
| `balanced_classes` | Mỗi nhãn khoảng 25% |
| `length_profile_matches_assumptions` | Độ dài từ 50 đến 2.000 ký tự, trung bình 200–270 (đo được ~236), phân vị 95 ≤ 400 |
| `raw_files_have_no_exact_duplicates_or_leakage` | File gốc không có tin trùng y hệt và không có tin chung giữa train/test (trùng lặp chỉ xuất hiện sau khi làm sạch) |
| `cleaning_removes_agency_tags` | Sau làm sạch không còn tên hãng tin |
| `dedupe_then_validate_passes` | Sau khử trùng lặp, dữ liệu qua được `validate_frame` |
| `settings_point_to_raw_dir` | Cấu hình trỏ đúng thư mục dữ liệu |
| `production_stream_holdout_is_disjoint_and_stable` | 5% giữ làm dòng tin mô phỏng không giao với train/test và ổn định giữa các lần chạy |

**Vì sao tự viết thay vì dùng Great Expectations hay pandera:** các kiểm tra cần thiết chỉ khoảng 50 dòng (`validate.py`). Cùng một hàm được dùng ở cả hai nơi: **trong pipeline train** (dừng nếu lỗi) và **trong test**. Thêm thư viện lớn không đem lại gì thêm.

---

## 6. Model validation tests (16 test, `tests/model/test_model_validation.py`)

Chạy trên **model thật** vừa train và tập test AG News. Đây là "cổng chất lượng" trong CI: model dưới ngưỡng thì build đỏ.

### 6.1. Ngưỡng chất lượng (gắn với chỉ số ở phần A)

| Test | Điều kiện | Kết quả hiện tại |
|---|---|---|
| `macro_f1_meets_target` | Macro-F1 ≥ 0.915 | 0.919 |
| `every_channel_f1_at_least_088` | F1 mọi kênh ≥ 0.88 | thấp nhất 0.886 |
| `auto_routing_slice_is_accurate` | Tự động ≥ 80% tin **và** độ chính xác phần đó ≥ 95% | 85.9% / 96.2% |
| `calibration_ece` | ECE ≤ 0.05 | 0.012 |
| `single_prediction_latency` | p95 latency 1 tin < 200 ms (200 tin) | ~27 ms |

### 6.2. Kiểm thử hành vi (theo phương pháp CheckList)

| Loại | Test | Ý nghĩa |
|---|---|---|
| **Minimum functionality** ×6 | `minimum_functionality` | 6 tin "hiển nhiên" phải đúng: trận Real Madrid → Sports; OPEC cắt sản lượng → Business; NASA phóng tàu → Sci/Tech; ngừng bắn → World; bản vá Windows → Sci/Tech; ngân hàng trung ương tăng lãi suất → Business |
| **Invariance** ×2 | `invariance_to_news_agency` | Đổi `(Reuters)` ↔ `(AP)`, `(AFP)` ↔ `(SPACE.com)` trên 300 tin: ≤ 1% thay đổi kết quả. Chứng minh model không học lối tắt |
| **Invariance** | `invariance_to_country_names` | Cùng một câu về thuế quan, đổi Vietnam / Germany / Brazil / Japan / Canada → cùng kênh. Đây là test fairness (phần E) |
| **Directional** | `directional_business_terms_raise_business` | Thêm "cổ phiếu tăng 8%, lợi nhuận vượt dự báo" → xác suất Business tăng ít nhất 0.1 |
| **OOD** | `ood_classifieds_are_flagged` | Tin rao bán xe đạp, xe Honda phải bị chặn |

`test_eval` là fixture tính dự đoán trên tập test một lần, dùng chung cho các test trên.

---

## 7. Chạy test ở máy

```powershell
pip install -r requirements-dev.txt
ruff check src tests scripts
pytest tests/unit tests/integration          # ~3 giây, không cần dữ liệu
pytest tests/data                            # cần data/raw (tự tải khi train lần đầu)
python -m classops.train --no-mlflow         # train model thật
pytest tests/model                           # cần model vừa train
```

**Độ phủ code** (unit + integration, `pytest --cov`): 57% toàn bộ. Theo module:

| Module | Độ phủ | Ghi chú |
|---|---|---|
| `clean.py`, `drift.py`, `metrics.py` | 100% | |
| `explain.py`, `schemas.py`, `config.py`, `privacy.py` | 95–97% | |
| `models/bundle.py` | 94% | |
| `validate.py`, `store.py` | 86–91% | |
| `api/main.py`, `api/service.py` | 77% | Phần chưa phủ chủ yếu là nhánh MLflow và xử lý lỗi kết nối |
| `train.py`, `evaluate.py`, `ingest.py`, `flows/` | 0% trong unit | Được chạy thật ở job `data-model` (train + model test) và smoke test Docker, không tính vào con số này |
| `registry.py` | 28% | Phần gọi MLflow; chỉ `gate_check` được unit test |

Hướng cải thiện: thêm test cho `registry.py` bằng MLflow chạy file-store tạm, và test flow Prefect bằng `prefect_test_harness`.

---

## 8. Pipeline CI/CD (`.github/workflows/ci.yml`)

**Kích hoạt:**
- `push` và `pull_request` vào `main` hoặc `develop`.
- Chạy thủ công (`workflow_dispatch`).
- `concurrency`: push mới hủy lần chạy cũ của cùng nhánh.

```mermaid
flowchart LR
  L[lint<br/>ruff] --> T[test<br/>unit + integration<br/>+ coverage]
  T --> DM[data-model<br/>tải dữ liệu · data test<br/>train · model test]
  T --> DK[docker<br/>test trong image · build<br/>compose up · smoke test]
  DM --> R[release<br/>đẩy image lên GHCR<br/>chỉ khi push vào main]
  DK --> R
```

| Job | Bước chính | Thất bại khi |
|---|---|---|
| **lint** | `ruff check src tests scripts` với bộ luật E, F, W, I, B, UP, **S** (bảo mật), BLE, ARG | Có lỗi style, import thừa, code không an toàn |
| **test** | Cài `requirements-dev.txt` (có cache pip), chạy unit + integration kèm coverage, upload `coverage.xml` | Một test hỏng |
| **data-model** | Cache dataset; tải AG News + 20NG; `pytest tests/data`; train model (không MLflow); `pytest tests/model`; upload `metrics.json` và biểu đồ | Dữ liệu sai, hoặc **model dưới ngưỡng chất lượng** |
| **docker** | Build stage `test` và chạy test **trong image**; build stage `runtime`; `docker compose up` với model khởi động nhanh (8.000 tin); chờ `/health` báo `model_loaded`; gọi `/predict` với tin bóng đá và kiểm tra ra `Sports`; kiểm tra `/metrics`, Prometheus, Grafana; in log nếu lỗi; luôn `compose down -v` | Image không build được, stack không lên, dự đoán sai |
| **release** (CD) | Chỉ khi `push` vào `main` và 2 job trên đều qua; đăng nhập GHCR bằng `GITHUB_TOKEN`; đẩy image `ghcr.io/<repo>:latest` và `:<sha>` | – |

**Vì sao chia nhiều job:**
- Job nhanh (lint, test) báo lỗi sớm.
- Job chậm (train model, dựng Docker) chạy **song song** sau đó.
- Artifact (`coverage.xml`, `metrics.json`, biểu đồ) được lưu để reviewer xem kết quả model ngay trong PR.

**Triển khai (CD) sau khi có image:** trên máy chủ, `docker compose pull && docker compose up -d`. Model mới **không** đi theo image: model được quản lý trong MLflow registry và thay qua promote/rollback. Nhờ vậy thay code và thay model là hai việc tách biệt.

---

## 9. Kiểm thử trong lúc vận hành

Ngoài test trong CI, hệ thống còn tự kiểm tra khi chạy:

| Cơ chế | Vai trò |
|---|---|
| **Quality gate** khi promote | Giống model test, nhưng cho model sinh ra từ retrain: F1 không giảm quá 0.005, không kênh nào giảm quá 0.02, latency không tăng quá 20% |
| **Shadow** | Challenger chạy trên lưu lượng thật, đo độ đồng thuận trước khi promote |
| **Healthcheck** Docker | 5 service có healthcheck; Compose chỉ khởi động service phụ thuộc khi service trước đã healthy |
| **Cảnh báo Prometheus** | Phát hiện lỗi sau khi triển khai (latency, lỗi 5xx, drift, tỉ lệ báo sai) |
| **Rollback** | Quay về model trước trong vài giây nếu có sự cố |

---

## 10. Quy trình làm việc (xem thêm [CONTRIBUTING.md](../CONTRIBUTING.md))

- **GitHub flow:** mỗi việc một nhánh `feat/...`, `fix/...`; mở PR vào `main`.
- **Điều kiện merge:** CI xanh và có ít nhất 1 người review.
- **Commit** theo Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`...).
- **Definition of Done của PR:** có test cho code mới, cập nhật tài liệu nếu đổi API hoặc cấu hình, không giảm chỉ số model.

---

## 11. Câu hỏi hội đồng có thể hỏi

| Câu hỏi | Ý trả lời |
|---|---|
| Coverage 57% có thấp không? | Con số này chỉ tính unit + integration. Các module cốt lõi (làm sạch, drift, model, PII, validate) đạt 86–100%. `train`, `evaluate`, `ingest` được chạy thật trong job `data-model` trên dữ liệu thật, nhưng không đo coverage ở đó. |
| Vì sao unit test không dùng dữ liệu thật? | Để chạy trong 3 giây, ở mọi nơi. Model nhỏ dùng đúng code của model thật. Dữ liệu thật được kiểm tra ở tầng data và model. |
| Test model khác test phần mềm thế nào? | Ngoài ngưỡng F1, còn kiểm tra **hành vi**: bất biến với tên hãng tin và tên quốc gia, đúng hướng khi thêm từ kinh doanh, chặn tin rác. F1 cao nhưng học lối tắt vẫn bị bắt. |
| CI có train model không? Mất bao lâu? | Có, job `data-model` train đầy đủ (~3–4 phút) rồi chạy model test. Dataset được cache giữa các lần chạy. |
| CD triển khai model thế nào? | CD đẩy **image code**. Model được thay qua MLflow registry (promote/rollback) mà không cần build lại image. |
| Repo đã chạy GitHub Actions thật chưa? | Workflow đã viết đầy đủ. Mọi bước của nó đã chạy ở máy (lint, 73 test, build image, compose up, smoke test). Repo chưa được đẩy lên GitHub nên chưa có lần chạy trên GitHub. *(Cập nhật mục này sau khi đẩy repo.)* |
