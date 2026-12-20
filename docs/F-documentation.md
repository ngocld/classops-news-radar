# Phần F – Documentation (10%) và danh mục bài nộp

> **Đọc file này để nắm:** dự án có những tài liệu nào, mỗi tài liệu dành cho ai và nói gì, nên đọc theo thứ tự nào, và đối chiếu với yêu cầu nộp bài (mục 3.1, 3.2, 3.3 của đề).

---

## 0. Đề yêu cầu gì và đã làm ở đâu

**Phần F của đề (10%):**

| Yêu cầu | Đã làm | Nơi |
|---|---|---|
| README đầy đủ, có hướng dẫn cài đặt | Giới thiệu, kết quả, kiến trúc, khởi động nhanh ~10 phút, ví dụ gọi API, demo vòng học, chạy test, cấu trúc repo, mục lục tài liệu | [README.md](../README.md) |
| Tài liệu API (Swagger / OpenAPI) | Swagger tự sinh tại `/docs`, ReDoc tại `/redoc`; mỗi endpoint có mô tả, schema, ví dụ; xuất sẵn file đặc tả | http://localhost:8000/docs · [openapi.json](openapi.json) |
| Hướng dẫn triển khai và vận hành | Cài đặt, sử dụng hằng ngày theo từng vai trò, vòng đời model, xử lý từng cảnh báo, sao lưu, cấu hình, xử lý sự cố | [operations.md](operations.md) |

**Ngoài yêu cầu, nhóm viết thêm:** tài liệu chi tiết cho từng phần A–F (thư mục `docs/`), kịch bản demo, slide thuyết trình, docstring trong code.

---

## 1. Tóm tắt trong 1 phút

- **3 tài liệu bắt buộc của phần F** đều có: README, Swagger/OpenAPI, hướng dẫn vận hành.
- **3 file bắt buộc ở mục 3.2** đều có: README.md, ARCHITECTURE.md, CONTRIBUTING.md, cùng `requirements.txt`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/`.
- **Mỗi phần A–F có một file riêng** trong `docs/`, theo cùng cấu trúc: đề yêu cầu gì → tóm tắt 1 phút → chi tiết → câu hỏi hội đồng có thể hỏi.
- **Mọi con số trong tài liệu** lấy từ `reports/metrics.json` hoặc lần chạy thật trên Docker. Số giả định (về Sen Vàng) được ghi rõ "giả định".

---

## 2. Bản đồ tài liệu

| Tài liệu | Dành cho | Nội dung |
|---|---|---|
| [README.md](../README.md) | Mọi người, đọc đầu tiên | Hệ thống là gì, kết quả chính, chạy thế nào, gọi API ra sao, tài liệu khác ở đâu |
| [A-problem-definition.md](A-problem-definition.md) | Giảng viên, người làm sản phẩm | Bối cảnh Sen Vàng, nỗi đau, vì sao cần ML, chân dung người dùng, 11 user story, 12 yêu cầu chức năng, 7 phi chức năng, 6 use case, chỉ số 3 cấp, phạm vi, rủi ro, kết quả đạt được |
| [ARCHITECTURE.md](../ARCHITECTURE.md) | Giảng viên (file bắt buộc) | Thiết kế hệ thống bản nộp: sơ đồ, thành phần, luồng dữ liệu, công nghệ, đánh đổi |
| [B-system-design.md](B-system-design.md) | Người muốn hiểu kỹ kiến trúc | Bản giải thích đầy đủ của ARCHITECTURE.md: thêm lược đồ dữ liệu, ví dụ một tin đi qua hệ thống, chốt an toàn, câu hỏi hội đồng |
| [C-implementation.md](C-implementation.md) | Kỹ sư, giảng viên | Dữ liệu, làm sạch, đặc trưng, huấn luyện, MLflow, đánh giá, API, Docker, Compose, vòng học, giám sát |
| [D-testing-cicd.md](D-testing-cicd.md) | Kỹ sư, QA | 73 test theo 4 tầng, mỗi test kiểm tra gì, pipeline CI/CD 5 job |
| [E-responsible-ai.md](E-responsible-ai.md) | Giảng viên, pháp chế, lãnh đạo | Công bằng, giải thích, quyền riêng tư, đạo đức, model card |
| [F-documentation.md](F-documentation.md) | Mọi người | File này: bản đồ tài liệu, danh mục nộp bài |
| [operations.md](operations.md) | Kỹ sư vận hành, reviewer | Hướng dẫn triển khai và vận hành (user guide) |
| [CONTRIBUTING.md](../CONTRIBUTING.md) | Thành viên nhóm (file bắt buộc) | Vai trò 4 thành viên, quy trình Git, quy ước commit, chuẩn code, Definition of Done |
| [demo-script.md](demo-script.md) | Nhóm thuyết trình | Phân bổ thời gian, kịch bản demo từng bước, câu hỏi Q&A |
| [openapi.json](openapi.json) | Tích hợp hệ thống khác | Đặc tả OpenAPI 3 của 17 endpoint |
| [de-tai-9-phan-tich.md](de-tai-9-phan-tich.md), [phan-A-cac-cau-chuyen-kha-thi.md](phan-A-cac-cau-chuyen-kha-thi.md) | Nhóm (tài liệu làm việc) | Phân tích đề tài 9 và các phương án; các câu chuyện bài toán đã cân nhắc |
| `reports/metrics.json`, `reports/figures/` | Kiểm chứng số liệu | Kết quả và biểu đồ của lần train gần nhất |

---

## 3. README.md

**Các mục chính:**
1. **Giới thiệu:** hệ thống làm gì, bảng kết quả so với mục tiêu.
2. **Kiến trúc:** sơ đồ rút gọn, dẫn sang ARCHITECTURE.md.
3. **Khởi động nhanh (~10 phút):** yêu cầu (Docker, 4 vCPU, 8–16 GB RAM), chép `.env.example`, `docker compose up -d --build`, danh sách địa chỉ các giao diện.
4. **Sử dụng API:** ví dụ `curl` cho phân loại, phản hồi, hàng đợi gán nhãn, promote/rollback.
5. **Demo vòng học liên tục:** các lệnh `simulate_traffic.py` theo thứ tự.
6. **Phát triển và kiểm thử:** cài môi trường, chạy lint và test.
7. **Cấu trúc repo**, **mục lục tài liệu**, **dữ liệu và giấy phép**.

**Địa chỉ sau khi chạy:**

| Giao diện | Địa chỉ |
|---|---|
| Giao diện web (phân loại, gán nhãn, trạng thái model) | http://localhost:8000/ui |
| Swagger | http://localhost:8000/docs |
| MLflow | http://localhost:5001 |
| Prefect | http://localhost:4200 |
| Grafana | http://localhost:3000 |
| Prometheus | http://localhost:9090 |
| Alertmanager | http://localhost:9093 |

---

## 4. Tài liệu API (Swagger / OpenAPI)

- **Tự sinh từ code:** FastAPI đọc schema Pydantic (`api/schemas.py`) để sinh tài liệu. Tài liệu vì vậy **luôn khớp với code**, không thể lỗi thời.
- **Mỗi endpoint có:** nhóm (`prediction`, `feedback`, `model`, `ops`), mô tả, schema yêu cầu và phản hồi, ràng buộc (độ dài, giá trị cho phép), ví dụ mẫu, mã lỗi (401, 404, 409, 422).
- **Thử trực tiếp:** bấm "Try it out" trên `/docs`. Endpoint `/admin/*` cần nhập `X-Admin-Token`.
- **File đặc tả tĩnh:** `docs/openapi.json` dùng khi cần tích hợp mà không chạy server. Tạo lại bằng:

```powershell
python scripts/export_openapi.py
```

Danh sách 17 endpoint và ví dụ request/response thật: [C-implementation.md](C-implementation.md) §7.

---

## 5. Hướng dẫn triển khai và vận hành ([operations.md](operations.md))

| Mục | Nội dung |
|---|---|
| 1. Yêu cầu | Phần cứng, phần mềm, cổng cần trống |
| 2. Triển khai | Cấu hình `.env`, khởi động, kiểm tra sức khỏe, lần đầu train model |
| 3. Sử dụng hằng ngày | Gửi tin (tích hợp bộ thu thập RSS); phòng ban phản hồi; reviewer gán nhãn (~30 phút/ngày) |
| 4. Vòng đời model | Retrain tự động, xem challenger, promote, rollback |
| 5. Cảnh báo và cách xử lý (runbook) | Với mỗi cảnh báo trong 6 luật: nghĩa là gì, kiểm tra gì, xử lý thế nào |
| 6. Sao lưu và khôi phục | Lệnh sao lưu Postgres và MLflow |
| 7. Cấu hình thường gặp | Các biến môi trường: ngưỡng, chu kỳ drift, thời gian lưu trữ |
| 8. Xử lý sự cố | Các lỗi thường gặp và cách sửa |

File `monitoring/alerts.yml` trỏ đến runbook này, và mô tả của từng cảnh báo nói rõ nên làm gì (ví dụ `DataDriftDetected`: gán nhãn hàng đợi, retrain sẽ tự kích hoạt).

---

## 6. Tài liệu trong code

| Hình thức | Ví dụ |
|---|---|
| Docstring đầu module giải thích thiết kế | `models/bundle.py` mô tả cách tính điểm OOD và lý do; `drift.py` giải thích công thức PSI và ngưỡng |
| Type hints | Toàn bộ hàm public có kiểu tham số và giá trị trả về |
| Comment giải thích "vì sao" | Ví dụ: vì sao nhân nhãn người ×20; vì sao uvicorn chỉ 1 tiến trình; vì sao loại nhãn trùng tập test |
| Mô tả trong schema API | `Field(description=...)` hiện thẳng trên Swagger |
| Cấu hình có chú thích | `.env.example`, `monitoring/alerts.yml`, `docker-compose.yml` |

---

## 7. Gợi ý thứ tự đọc

| Bạn là | Đọc theo thứ tự |
|---|---|
| **Giảng viên chấm bài** | README → A (tóm tắt + §11 kết quả) → ARCHITECTURE → C (§0, §6, §10) → D (§0, §8) → E (§0 + tóm tắt) |
| **Thành viên chuẩn bị thuyết trình** | A → B → C → D → E (mỗi file đọc phần tóm tắt và câu hỏi hội đồng) → demo-script |
| **Người vận hành hệ thống** | README (khởi động nhanh) → operations → C §9–§11 |
| **Người muốn phát triển tiếp** | README → B → C → D → CONTRIBUTING |

---

## 8. Danh mục bài nộp (mục 3 của đề)

### 3.1. GitHub repository

| Yêu cầu | Trạng thái | Việc còn lại |
|---|---|---|
| Repo public hoặc thêm giảng viên làm collaborator | **Chưa làm**: repo mới ở máy (git local, nhánh `main`) | Tạo repo trên GitHub, đẩy code, mở quyền cho giảng viên |
| Mọi thành viên có commit có ý nghĩa | **Chưa đủ**: hiện có 1 commit tổng | Mỗi thành viên commit phần mình phụ trách theo CONTRIBUTING.md (TV1 data/model, TV2 API, TV3 MLOps, TV4 monitoring/test) |
| Commit message rõ ràng, có phân nhánh | Quy ước đã viết trong CONTRIBUTING.md (Conventional Commits, GitHub flow) | Áp dụng khi làm tiếp trên GitHub: mỗi việc một nhánh, merge qua PR |
| Có `.gitignore` | **Đã có**: bỏ qua dữ liệu, model, `mlruns/`, `.env`, file đề bài | – |

### 3.2. Các file bắt buộc

| File | Trạng thái |
|---|---|
| `README.md`: tổng quan, cài đặt, hướng dẫn sử dụng | Đã có |
| `ARCHITECTURE.md`: thiết kế hệ thống | Đã có |
| `CONTRIBUTING.md`: vai trò và trách nhiệm thành viên | Đã có. **Cần thay** `TV1–TV4` và `@github-1..4` bằng tên và tài khoản GitHub thật |
| `requirements.txt` | Đã có (cùng `requirements-dev.txt` cho test) |
| `Dockerfile` và `docker-compose.yml` | Đã có |
| `.github/workflows/` | Đã có `ci.yml` (5 job) |

### 3.3. Thuyết trình

| Yêu cầu | Trạng thái |
|---|---|
| 15–20 phút trình bày + 10 phút Q&A | Bộ slide 25 slide, ghi chú lời nói từng slide; kịch bản và phân bổ thời gian ở demo-script.md |
| Định dạng PowerPoint / Google Slides / Canva | Slide đang ở dạng artifact trên Claude. **Cần xuất sang PowerPoint (.pptx)** trước khi nộp |
| Demo trực tiếp, mọi thành viên tham gia | Kịch bản demo 6 bước, chia cho TV1–TV4; slide 18 là phương án dự phòng nếu demo lỗi |

`docs/demo-script.md` đã khớp bộ 25 slide: phân bổ 20 phút theo từng slide và người trình bày, 10 bước demo có thời gian, phương án dự phòng.

---

## 9. Câu hỏi hội đồng có thể hỏi

| Câu hỏi | Ý trả lời |
|---|---|
| Làm sao biết tài liệu API không lỗi thời? | Swagger sinh tự động từ schema trong code. Test `model_info_routing_and_openapi` kiểm tra đặc tả có đủ endpoint. |
| Người mới cần bao lâu để chạy được hệ thống? | Khoảng 10 phút theo README: chép `.env`, chạy 1 lệnh `docker compose up`, chờ worker train model đầu tiên. |
| Khi cảnh báo bật lúc nửa đêm, người trực làm gì? | Mỗi cảnh báo có runbook trong operations.md §5: ý nghĩa, cần kiểm tra gì, xử lý ra sao. |
| Số liệu trong tài liệu có tái lập được không? | Có. Lệnh tái lập ở C-implementation.md §12; kết quả ghi trong `reports/metrics.json` và MLflow. |
