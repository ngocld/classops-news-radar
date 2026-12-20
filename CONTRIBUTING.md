# CONTRIBUTING – Nhóm, vai trò và quy trình làm việc

> Thay `TV1`–`TV4` bằng họ tên và GitHub username thật của từng thành viên trước khi nộp.

## 1. Thành viên và trách nhiệm

| Thành viên | Vai trò chính | Phụ trách (thư mục / file) | Phần đề bài | Phần demo |
|---|---|---|---|---|
| TV1 (@github-1) | ML Engineer – dữ liệu & model | `src/classops/data/`, `models/`, `train.py`, `evaluate.py`, `experiments.py` | A, C (ML pipeline) | Kết quả model, MLflow, giải thích |
| TV2 (@github-2) | Backend / API Engineer | `src/classops/api/`, `store.py`, `privacy.py`, `api/static/` | C (serving), E (privacy) | Gọi API, UI, phản hồi, hàng đợi |
| TV3 (@github-3) | MLOps Engineer – vòng học liên tục | `flows/`, `registry.py`, `drift.py`, `docker-compose.yml`, `Dockerfile` | B, C (deploy) | Drift → retrain → shadow → promote/rollback |
| TV4 (@github-4) | SRE / QA – giám sát và chất lượng | `monitoring/`, `tests/`, `.github/workflows/`, `docs/operations.md` | C (monitoring), D, F | Grafana, cảnh báo, CI |

Phần E (Responsible AI) và slide được **cả nhóm viết chung**. Mỗi thành viên phụ trách mục gần với phần việc của mình.

## 2. Quy trình Git (GitHub flow)

- `main` luôn ở trạng thái chạy được (`docker compose up` thành công) và được bảo vệ: chỉ merge qua Pull Request, cần CI xanh và **1 người review**.
- `develop` là nhánh tích hợp trong tuần, không bắt buộc.
- Nhánh tính năng đặt tên `feature/<phần>-<mô tả>`, ví dụ `feature/api-feedback`, `feature/flows-drift-check`. Sửa lỗi dùng `fix/<mô tả>`; tài liệu dùng `docs/<mô tả>`.
- Mỗi PR nhỏ hơn khoảng 400 dòng thay đổi, kèm mô tả "cái gì / vì sao / test thế nào".

```bash
git checkout -b feature/api-feedback
# ... code + test ...
ruff check src tests scripts && pytest tests/unit tests/integration
git commit -m "feat(api): add /feedback endpoint with pseudonymised user id"
git push -u origin feature/api-feedback   # mở PR vào main
```

## 3. Quy ước commit (Conventional Commits)

Cú pháp: `<type>(<scope>): <mô tả ngắn>`
- `type`: `feat` · `fix` · `test` · `docs` · `refactor` · `ci` · `chore`
- `scope`: `data` · `model` · `api` · `flows` · `monitoring` · `ci` · `docs`

Ví dụ: `fix(data): drop conflicting duplicates created by source-tag removal`.

**Yêu cầu của đề:** mọi thành viên phải có commit có ý nghĩa. Mỗi người commit phần mình phụ trách theo bảng ở mục 1.

## 4. Chuẩn code

- Python 3.12, `ruff` (cấu hình trong `pyproject.toml`), độ dài dòng tối đa 130.
- Hàm public có docstring ngắn. Không để secret trong code; cấu hình qua biến môi trường (`config.py`).
- Không commit dữ liệu (`data/raw/`), model (`models/`, `*.joblib`) và `.env` (đã có trong `.gitignore`).

## 5. Definition of Done cho một PR

- [ ] Có test cho logic mới (unit hoặc integration); `pytest tests/unit tests/integration` xanh
- [ ] `ruff check` sạch
- [ ] Nếu đổi API: cập nhật schema / ví dụ trong Swagger và `docs/openapi.json` (`python scripts/export_openapi.py`)
- [ ] Nếu đổi metric hay cảnh báo: cập nhật dashboard (`python scripts/build_dashboards.py`) và runbook trong `docs/operations.md`
- [ ] Nếu đổi model: số liệu mới trong MLflow, model qua được quality gate, cập nhật `reports/` và model card (phần E)
- [ ] CI xanh, có 1 người review đồng ý

## 6. Nhịp làm việc

- Họp nhanh 15 phút mỗi ngày.
- Demo nội bộ ở cuối mỗi mốc M1–M4 (xem báo cáo kế hoạch).
- Đổi người review luân phiên để mọi người đều hiểu toàn hệ thống. Đây cũng là chuẩn bị cho phần Q&A, nơi **ai cũng phải trả lời được câu hỏi về mọi phần**.
