# Kịch bản thuyết trình và demo (20 phút + 10 phút Q&A)

**Yêu cầu của đề:** trình bày 15–20 phút, cộng 10 phút hỏi đáp; **mọi thành viên tham gia demo trực tiếp**; slide ở định dạng PowerPoint, Google Slides hoặc Canva.

**Slide:**
- Bộ 25 slide ClassOps trên Claude, mỗi slide có ghi chú lời nói và nhãn yêu cầu A–E ở góc phải dưới.
- Trước khi nộp, xuất sang PowerPoint và lưu bản xuất vào `docs/slides/`.

## 1. Chuẩn bị (30 phút trước giờ trình bày)

```powershell
docker compose up -d          # stack đã có champion từ trước, không cần train lại
docker compose ps             # 9 service, các service có healthcheck đều "healthy"
.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "src"
python scripts/simulate_traffic.py normal --n 600     # để Grafana có số liệu nền
```

**Kiểm tra trước:**
- Gửi thử 1 tin trên UI để "làm nóng" model. Lần gọi đầu sau khởi động mất ~230 ms, các lần sau ~25 ms.
- `GET /model/info` cho thấy champion đúng phiên bản mong muốn và chưa có challenger.
- Giá trị `ADMIN_TOKEN` trong `.env` đã sẵn để nhập vào ô `x-admin-token` của các endpoint `/admin/*` trên Swagger.

**Mở sẵn 6 tab theo thứ tự dùng:**

| Tab | Địa chỉ | Dùng ở bước |
|---|---|---|
| ClassOps UI | http://localhost:8000/ui | 1–3, 5, 6 |
| Grafana – *Model health* | http://localhost:3000 | 4, 5, 9 |
| Prometheus – Alerts | http://localhost:9090/alerts | 5 |
| Prefect – Flow runs | http://localhost:4200 | 7 |
| MLflow – Models | http://localhost:5001 | 8 |
| Swagger | http://localhost:8000/docs | 7, 9, 10 |

## 2. Phân bổ thời gian

| Thời gian | Slide | Người trình bày | Nội dung chính | Phần đề |
|---|---|---|---|---|
| 0:00–0:30 | 1 | TV1 | Giới thiệu nhóm, đề tài 9, phương án 3 – ClassOps | – |
| 0:30–4:00 | 2–6 | TV1 | **Slide 2–3:** Sen Vàng nhận 5.000 tin/ngày, chỉ đọc được 8%, mất 4 giờ/ngày; luật đúng 13% so với ML đúng 92%. **Slide 4:** 4 nhóm người dùng, 6 use case. **Slide 5:** phạm vi, ràng buộc. **Slide 6:** chỉ số 3 cấp | A |
| 4:00–7:00 | 7–10 | TV3 | **Slide 7:** 3 vùng, 9 service. **Slide 8:** một tin đi qua hệ thống trong ~27 ms. **Slide 9:** vòng học và quality gate. **Slide 10:** chọn công nghệ và đánh đổi | B |
| 7:00–9:30 | 11–13, 15 | TV1 | **Slide 11:** 2 dataset và vai trò. **Slide 12:** chống học lối tắt, khử trùng lặp, rò rỉ. **Slide 13:** model TF-IDF + LR, F1 0,919. **Slide 15:** tự động 86% / 96,2%, OOD AUROC 0,96. *Bỏ qua slide 14, trình bày trong lúc chờ retrain* | C |
| 9:30–10:15 | 16 | TV2 | REST API 17 endpoint, Docker multi-stage, Compose 9 service | C |
| 10:15–16:15 | 17 (+14) | **Cả nhóm** | **Demo trực tiếp**, xem mục 3. Trong lúc chờ retrain, TV1 quay lại slide 14 (8 thí nghiệm MLflow) | C |
| 16:15–16:45 | 18 | TV3 | Kết quả vòng học đã chạy thật. Demo thành công thì chỉ lướt 30 giây; demo lỗi thì dùng slide này thay | C |
| 16:45–18:15 | 19–20 | TV4 | **Slide 19:** metric, dashboard, 6 cảnh báo. **Slide 20:** 73 test ở 4 tầng, CI/CD 5 job | C, D |
| 18:15–19:30 | 21–23 | TV2 | **Slide 21:** công bằng theo vùng (châu Á −2 điểm), tin ngắn. **Slide 22:** giải thích bằng LIME. **Slide 23:** che PII, đạo đức, trách nhiệm | E |
| 19:30–20:00 | 24–25 | TV4 | Hạn chế đã đo, hướng phát triển; chuyển sang hỏi đáp | – |

**Thời lượng nói của mỗi người** (không tính demo): TV1 ~6 phút 30 giây, TV3 ~3 phút 30 giây, TV2 ~2 phút, TV4 ~2 phút. Trong demo, TV2, TV3, TV4 thao tác nhiều hơn để cân bằng.

**Nếu bị chậm giờ:** rút slide 4–5 còn 30 giây, slide 10 chỉ nói 2 đánh đổi chính, bỏ qua slide 18 khi demo đã thành công.

## 3. Demo trực tiếp (slide 17, khoảng 6 phút)

| # | Người làm | Thao tác | Điều cần chỉ ra | Thời gian |
|---|---|---|---|---|
| 1 | TV2 | UI → gửi tin *"US weighs new tariffs on Southeast Asian electronics imports"* | Kênh Business, 2 phòng nhận, quyết định `flag` vì độ tin cậy 0,73 < 0,79; latency ~25 ms | 0:45 |
| 2 | TV2 | Chọn ví dụ "Rao vặt (ngoài phạm vi)" | Quyết định `ood`, không gửi cho phòng nào | 0:20 |
| 3 | TV2 | Chọn ví dụ "Tin mơ hồ Business/Tech", mở phần giải thích; bấm 👎 | LIME tô màu từ, 3 tin huấn luyện gần nhất; tin vào đầu hàng đợi | 0:45 |
| 4 | TV4 | Grafana *Model health* (lưu lượng bình thường), rồi chạy `python scripts/simulate_traffic.py worldcup --n 700` | Biểu đồ tin theo kênh lệch hẳn về Sports | 0:30 |
| 5 | TV4 | Trong ≤ 2 phút: panel Drift PSI vượt 0,2; Prometheus → Alerts: `DataDriftDetected` firing; tab Cảnh báo trên UI | Đường đi của cảnh báo: Prometheus → Alertmanager → webhook về API | 0:45 |
| 6 | TV3 | UI → Hàng đợi: gán 2–3 nhãn bằng tay, rồi chạy `python scripts/simulate_traffic.py label --n 25` | Bộ đếm "Nhãn mới" vượt 20 | 0:30 |
| 7 | TV3 | Để không phải chờ lượt `drift-check` kế tiếp (tối đa 120 giây), gọi `POST /admin/retrain` trên Swagger; mở Prefect → flow `retrain-on-feedback` đang chạy | Retrain tự kích hoạt khi đủ nhãn hoặc có drift; gọi tay chỉ để tiết kiệm thời gian | 0:20 |
| – | TV1 | **Trong lúc chờ retrain (~3 phút): trình bày slide 14**, 8 thí nghiệm MLflow | Đặc trưng ký tự +0,5 điểm F1; C=4 tốt nhất | (3:00) |
| 8 | TV3 | MLflow → model `classops-news`: phiên bản mới mang alias `challenger`; so sánh với run trước | Params, metrics, biểu đồ, `data_hash`, `git_sha` | 0:30 |
| 9 | TV3 | Grafana → panel "Champion vs challenger (shadow agreement)"; Swagger → `POST /admin/promote` | Gate đạt → champion mới; `feedback_check` trong kết quả; API tự nạp lại; `GET /model/info` → events | 0:40 |
| 10 | TV3 | Swagger → `POST /admin/rollback` | Quay về phiên bản trước trong vài giây | 0:15 |

**Điều cần nói thẳng khi promote:** điều kiện 4 của gate (chấm trên nhãn người) gần như luôn đạt, vì challenger đã học chính các nhãn này. Chốt chặn thật là F1 trên tập test cố định: không giảm quá 0,005, không kênh nào giảm quá 0,02.

## 4. Phương án dự phòng

| Sự cố | Xử lý |
|---|---|
| Retrain chưa xong khi hết giờ chờ | Dùng challenger đã tạo sẵn từ buổi tập (MLflow giữ các phiên bản cũ), hoặc chuyển sang slide 18 |
| Cảnh báo drift chưa bật | Mở panel Drift PSI để chỉ PSI đang tăng; cảnh báo sẽ bật ở lượt `drift-check` kế tiếp (≤ 120 giây) |
| Stack không lên hoặc mạng lỗi | Dùng slide 17–19 (ảnh Grafana, MLflow thật) và slide 18 (kết quả đã chạy), cùng `reports/metrics.json` |
| Swagger không nhận token | Gọi bằng PowerShell: `Invoke-RestMethod -Method Post http://localhost:8000/admin/promote -Headers @{"X-Admin-Token"=$env:ADMIN_TOKEN}` |

**Sau buổi tập:** nếu đã promote rồi rollback, champion quay lại v1. Kiểm tra `GET /model/info` trước buổi thật để demo bắt đầu từ cùng trạng thái.

## 5. Câu hỏi Q&A thường gặp

Mọi thành viên phải trả lời được câu hỏi về mọi phần. Mỗi tài liệu A–F trong `docs/` có mục "Câu hỏi hội đồng có thể hỏi" chi tiết hơn.

| Câu hỏi | Ý chính để trả lời | Người trả lời chính |
|---|---|---|
| Tin đã có chuyên mục sẵn, cần gì ML? | ~60% đầu vào không có chuyên mục; mỗi nguồn đặt nhãn một kiểu; đích đến là phòng ban. Luật theo tên nguồn chỉ đúng ~13% | TV1 |
| Vì sao dùng 2 dataset? | AG News chỉ có 4 nhãn hợp lệ nên không đo được bộ lọc tin rác. 20 Newsgroups cho tin ngoài phạm vi (chỉ để đo) và nhãn con Sci/Tech. Nhờ đó phát hiện kNN chỉ đạt AUROC 0,42 | TV1 |
| Vì sao không dùng BERT hay embedding? | TF-IDF + char đạt 0,919 > mục tiêu 0,915; p95 27 ms trên CPU; giải thích chính xác; retrain 3 phút. Embedding đa ngôn ngữ là hướng nâng cấp khi làm tiếng Việt | TV1 |
| OOD làm thế nào khi không có dữ liệu OOD lúc train? | Trung bình z-score của energy và tỉ lệ thiếu n-gram, ngưỡng là phân vị 95 trên tập val | TV1 |
| Retrain có làm model tệ đi không? | Model mới chỉ là challenger chạy shadow; quality gate 4 điều kiện; rollback được | TV3 |
| Tập test có lọt vào dữ liệu retrain không? | Không: nhãn mô phỏng lấy từ 5% train giữ riêng; pipeline tự loại nhãn trùng tập test | TV3 |
| Nhãn từ người dùng có nhiễu thì sao? | Reviewer xác nhận trước khi đưa vào train; gate trên tập test cố định | TV3 |
| Coverage test 57% có thấp không? | Chỉ tính unit + integration; module cốt lõi đạt 86–100%; train/evaluate chạy thật ở job data-model | TV4 |
| Công bằng gì với tin tức? | Chất lượng phục vụ theo vùng: tin châu Á thấp hơn 2 điểm; nguyên nhân và cách giảm thiểu | TV2 |
| Scale thế nào? | API stateless, thêm replica, cache Redis dùng chung; ghi Postgres theo lô khi tải lớn | TV3 |
| Bảo vệ dữ liệu cá nhân? | Che PII trước khi ghi log, giả danh hóa HMAC, tự xóa sau 90 ngày, endpoint admin có token | TV2 |
