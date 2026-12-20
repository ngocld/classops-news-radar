# Kịch bản thuyết trình và demo (15–20 phút + 10 phút Q&A)

Yêu cầu của đề: **mọi thành viên tham gia demo trực tiếp.** Slide: deck ClassOps trên Claude (xuất PowerPoint qua Share › Export), bản xuất lưu ở `docs/slides/`.

## Chuẩn bị trước buổi thuyết trình (30 phút trước)

```bash
docker compose up -d                       # stack đã có champion từ trước, không cần train lại
docker compose ps                          # 9 service healthy
export PYTHONPATH=src
python scripts/simulate_traffic.py normal --n 600     # để Grafana có số liệu nền
```

Mở sẵn các tab: `localhost:8000/ui` · `localhost:8000/docs` · Grafana *Model health* · MLflow *Models* · Prefect *Flow runs* · Prometheus *Alerts*.

**Phương án dự phòng** khi demo trực tiếp gặp sự cố: dùng các ảnh chụp màn hình trong `docs/slides/`, và kết quả trong `reports/metrics.json`.

## Phân bổ thời gian

| Phút | Slide | Người trình bày | Nội dung |
|---|---|---|---|
| 0–2 | 1–3 | TV1 | Bài toán Sen Vàng: 5.000 tin/ngày, mới đọc được 8%, mất 4 giờ/ngày. Vì sao cần ML: luật đúng 13% so với ML đúng 92% |
| 2–4 | 4–5 | TV1 | Yêu cầu, chỉ số 3 cấp, phạm vi |
| 4–7 | 6–8 | TV3 | Kiến trúc 9 service, 3 vùng; vòng học liên tục; lựa chọn công nghệ và đánh đổi |
| 7–9 | 9–10 | TV1 | Model: TF-IDF word + char, LR, calibration, OOD energy; kết quả và MLflow |
| 9–15 | – | **Demo trực tiếp** (cả nhóm) | Xem bảng bên dưới |
| 15–17 | 11–12 | TV4 | Kiểm thử (73 test), CI/CD 5 job, giám sát và 6 cảnh báo |
| 17–19 | 13–14 | TV2 | Responsible AI: công bằng theo vùng (châu Á −2 điểm), lối tắt tên hãng tin, che PII, đạo đức |
| 19–20 | 15 | TV4 | Hạn chế và hướng phát triển; cảm ơn |

## Demo trực tiếp (khoảng 6 phút)

| # | Người làm | Thao tác | Điều cần chỉ ra |
|---|---|---|---|
| 1 | TV2 | UI → gửi tin *"US weighs new tariffs on Southeast Asian electronics imports"* | Kênh, phòng nhận, quyết định `flag`, độ tin cậy, latency khoảng 30 ms |
| 2 | TV2 | Chọn ví dụ "Rao vặt" | `ood`, không gửi cho phòng nào |
| 3 | TV2 | Ví dụ "Tin mơ hồ Business/Tech" + phần giải thích | LIME (từ tô màu), 3 tin huấn luyện gần nhất; bấm 👎 → tin vào hàng đợi |
| 4 | TV4 | Grafana *Model health* (lưu lượng bình thường), rồi chạy `python scripts/simulate_traffic.py worldcup --n 700` | Biểu đồ kênh lệch về Sports |
| 5 | TV4 | Sau ≤ 2 phút: panel Drift PSI vượt 0.2; Prometheus → Alerts: `DataDriftDetected` firing; tab cảnh báo trên UI | Đường đi của cảnh báo: Prometheus → Alertmanager → API |
| 6 | TV3 | UI → Hàng đợi: gán vài nhãn bằng tay, rồi `python scripts/simulate_traffic.py label --n 25` | Bộ đếm "Nhãn mới 25/20" |
| 7 | TV3 | Prefect → flow `retrain-on-feedback` đang chạy (khoảng 3–4 phút). **Trong lúc chờ, TV1 trình bày slide model** | Retrain tự kích hoạt bởi nhãn và drift |
| 8 | TV3 | MLflow → model `classops-news`: version mới với alias `challenger`; so sánh 2 run | Có params, metrics, figures, dữ liệu (data_hash) |
| 9 | TV3 | Grafana → "shadow agreement"; gọi `POST /admin/promote` | Gate đạt → champion mới; API tự nạp lại; `/model/info` → events |
| 10 | TV3 | `POST /admin/rollback` | Quay về phiên bản trước trong vài giây |

**Dự phòng thời gian:** nếu retrain chưa xong, dùng challenger đã tạo sẵn từ buổi tập (MLflow giữ lại các version cũ), hoặc ảnh chụp màn hình.

## Câu hỏi Q&A thường gặp

| Câu hỏi | Ý chính để trả lời |
|---|---|
| Tin đã có chuyên mục sẵn, cần gì ML? | Nhiều nguồn không có nhãn, mỗi nguồn đặt nhãn một kiểu, đích đến là phòng ban. Baseline luật chỉ đúng 13.4% (phần A §3) |
| Vì sao không dùng BERT hay embedding? | TF-IDF + char đạt 0.919, cao hơn mục tiêu 0.915; p95 27 ms trên CPU; giải thích được chính xác; retrain 3 phút. Embedding đa ngôn ngữ là hướng nâng cấp khi làm tiếng Việt (ARCHITECTURE §6–7) |
| OOD làm thế nào khi không có dữ liệu OOD lúc train? | Trung bình z-score của energy và tỉ lệ thiếu n-gram, ngưỡng là phân vị 95 trên tập val. kNN-cosine đã thử và bị loại (AUROC 0.42) |
| Retrain có làm model tệ đi không? | Model mới chỉ là challenger chạy shadow; quality gate 4 điều kiện; rollback được |
| Nhãn từ người dùng có nhiễu thì sao? | Reviewer xác nhận trước khi đưa vào train; gate đánh giá trên tập test cố định |
| Công bằng gì với tin tức? | Chất lượng phục vụ theo vùng: tin châu Á thấp hơn 2 điểm; nguyên nhân và cách giảm thiểu (phần E §1.2) |
| Scale thế nào? | API stateless, chạy thêm replica, cache Redis dùng chung; ghi Postgres theo lô hoặc qua hàng đợi (ARCHITECTURE §7.2) |
| Bảo vệ dữ liệu cá nhân? | Che PII trước khi ghi log, giả danh hóa HMAC, tự xóa sau 90 ngày, endpoint admin có token |
