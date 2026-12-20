# Phần A – Các câu chuyện bài toán khả thi với AG News (note để review)

> Đề tài 9 – Document Classification · Phương án 3 (ClassOps)
> Trạng thái: **chưa chốt**, dùng để thảo luận trong nhóm.
> Mọi con số về doanh nghiệp, lưu lượng và giá trong note là **giả định để minh họa**. Số liệu về dữ liệu ở mục 1 là **số đo thật** trên file trong `data/raw/ag_news/`.

---

## 1. Dữ kiện cố định (câu chuyện nào cũng phải tôn trọng)

| Dữ kiện | Giá trị | Hệ quả cho câu chuyện |
|---|---|---|
| Số mẫu | 120.000 mẫu train, 7.600 mẫu test, không trùng lặp, không rò rỉ giữa train và test | Đủ lớn để huấn luyện và đánh giá nghiêm túc |
| Nhãn | 4 nhãn phẳng: World, Sports, Business, Sci/Tech; cân bằng tuyệt đối (30.000 mẫu mỗi nhãn) | Danh mục đích phải ánh xạ được về 4 nhóm này |
| Độ dài | Trung bình 236 ký tự / 38 từ; p95 là 343 ký tự; tối đa 1.012 ký tự | Văn bản ngắn (tiêu đề + tóm tắt), không phải toàn văn bài báo, nên dễ đạt p95 < 200 ms |
| Ngôn ngữ | Tiếng Anh | Câu chuyện ở Việt Nam phải nói rõ: demo bằng tiếng Anh, khi triển khai thật thì đổi sang embedding đa ngôn ngữ |
| Phân cấp | Không có nhãn cấp 2 | Phần phân cấp và phát hiện văn bản lạc đề (OOD) dùng 20 Newsgroups |
| Nhiễu | ~31.000 mẫu có mã ký tự kiểu `#39;`, ~13.000 có `\`, ~5.000 có HTML, ~1.800 có URL | Cần bước làm sạch, đưa vào pipeline |
| Rò rỉ nhãn qua tên nguồn | `(SPACE.com)`, `(PC World)`, `(Ziff Davis)`: 100% Sci/Tech; `(AFP)`: 72% World | Bằng chứng thật cho phần E (rủi ro model học lối tắt), phải xóa tên nguồn |
| Giấy phép | Chỉ dùng cho nghiên cứu, phi thương mại | Câu chuyện thương mại phải ghi: AG News chỉ dùng cho bản thử nghiệm (PoC), khi bán thật thì huấn luyện lại trên dữ liệu của khách hàng |

## 2. Câu hỏi phản biện mà câu chuyện nào cũng phải trả lời

**"Tin tức đã có chuyên mục sẵn, cần gì AI?"**

Câu trả lời chuẩn, câu chuyện nên cài sẵn trong phần mô tả nỗi đau:
1. Nhiều nguồn không có nhãn: newsletter, Google Alerts, PDF, mạng xã hội.
2. Mỗi nguồn đặt chuyên mục một kiểu ("Kinh doanh" / "Thị trường" / "Biz"); có những nhãn vô nghĩa về chủ đề như "Tin nóng".
3. Danh mục đích là của doanh nghiệp (phòng ban, box, phân khúc quảng cáo), không phải chuyên mục của tòa soạn.
4. Nhãn nguồn có thể sai, và không nguồn nào báo "bài này lạc đề" (OOD).
5. Nguồn và chủ đề thay đổi theo thời gian, nên cần học liên tục.

→ Thiết kế **lai luật + mô hình**: nhãn nguồn rõ ràng thì dùng luật và lưu làm dữ liệu huấn luyện; không có nhãn hoặc nhãn mơ hồ thì dùng model; nhãn nguồn và model mâu thuẫn thì đưa vào hàng đợi review.
→ Đặt **baseline "nhãn nguồn + luật ánh xạ"** để so sánh với model.

**"Lấy dữ liệu mạng xã hội được không?"** Có, qua API chính thức (Reddit) hoặc dataset công khai (`tweet_topic`). **Không tự cào Facebook.** Facebook chỉ ghi là hướng mở rộng trong tương lai, sau khi pháp chế duyệt.

---

## 3. Các câu chuyện ứng viên

### Ứng viên 1 – Radar tin tức doanh nghiệp *(đề xuất hiện tại)*
- **Pitch:** tập đoàn nhận ~5.000 tin/ngày từ RSS, newsletter, Alerts; hệ thống tự gửi tin đến đúng phòng ban và lọc tin rác.
- **Ánh xạ nhãn:**
  - Business → Chiến lược / Tài chính
  - Sci/Tech → IT / R&D
  - World → Rủi ro / Xuất nhập khẩu
  - Sports → Marketing tài trợ
- **Trả lời "cần gì AI":** mạnh, vì nguồn lẫn lộn, phần lớn không có nhãn, và đích đến là phòng ban.
- **Demo drift:**
  - "Khủng hoảng tài chính": tin Business tăng vọt.
  - Hoặc mượn kịch bản "World Cup" từ ứng viên 2: phòng Marketing bị ngập tin.
- **Demo OOD:** tin quảng cáo, thông cáo, giải trí.
- **Metric business:**
  - giảm 4 giờ/ngày đọc và chuyển tin xuống < 30 phút;
  - ≥ 80% tin được tự động định tuyến;
  - < 5% tin bị phòng ban báo nhầm.
- **Điểm mạnh:**
  - khớp chữ "categorize **and route**" của đề bài;
  - chất doanh nghiệp rõ nhất;
  - khớp với giao diện ClassOps đã làm.
- **Điểm yếu:** ánh xạ nhãn sang phòng ban là quy ước nhóm tự đặt; 1 tin có thể liên quan nhiều phòng nhưng AG News là bài toán 1 nhãn.
- **Khả thi:** ★★★★★

### Ứng viên 2 – Bàn biên tập tự động cho tòa soạn
- **Pitch:** báo điện tử nhận ~3.000 tin/ngày; hệ thống chuyển tin về đúng 4 ban biên tập.
- **Ánh xạ nhãn:** 1:1 với 4 ban, không cần quy ước thêm.
- **Trả lời "cần gì AI":** yếu, vì hãng thông tấn thường đã gắn mã chủ đề. Phải nói rõ đầu vào là tin cộng tác viên và tin chưa phân loại.
- **Demo drift:** World Cup hoặc bầu cử, rất dễ hình dung.
- **Metric business:** ≥ 85% tin tự động chuyển; thời gian tin vào đúng ban giảm từ ~1 phút xuống < 5 giây.
- **Điểm mạnh:** dễ hiểu nhất; ánh xạ nhãn tự nhiên nhất.
- **Điểm yếu:** ít chất doanh nghiệp; dễ bị hỏi vặn "đã có nhãn rồi".
- **Khả thi:** ★★★★★ về kỹ thuật, ★★★ về sức thuyết phục.

### Ứng viên 3 – Chuẩn hóa chuyên mục cho app tổng hợp tin / API gắn thẻ cho CMS
- **Pitch:** app lấy tin từ 200 nguồn, mỗi nguồn đặt chuyên mục một kiểu; hệ thống phân loại lại theo 4 chuyên mục thống nhất. Bản B2B là API gắn thẻ cho CMS.
- **Trả lời "cần gì AI":** rất mạnh, vì chính sự lộn xộn của nhãn nguồn là nỗi đau.
- **Demo drift:** thêm "nguồn mới" có văn phong khác (dùng `tweet_topic` hoặc Reddit): PSI tăng, rồi retrain.
- **Metric business:**
  - < 2% bài bị người dùng báo sai chuyên mục;
  - giảm công viết luật ánh xạ mỗi khi thêm nguồn.
  - Riêng tỉ lệ giữ chân người dùng thì không đo được trong đồ án.
- **Điểm mạnh:** vòng "người dùng báo sai → học lại" rất trực quan.
- **Điểm yếu:** dễ bị kéo sang hướng cá nhân hóa (ngoài phạm vi); giá trị trên mỗi khách hàng thấp.
- **Khả thi:** ★★★★☆

### Ứng viên 4 – Bộ lọc tin tài chính cho công ty chứng khoán / fintech
- **Pitch:** chỉ giữ Business, Sci/Tech và một phần World để đưa vào bước phân tích tiếp theo; lọc nhiễu cho chuyên viên phân tích.
- **Trả lời "cần gì AI":** trung bình. Đặc biệt, drift ở đây vừa là tín hiệu thị trường (tin Business tăng đột biến) vừa là tín hiệu cần retrain.
- **Metric business:** tỉ lệ tin nhiễu lọt qua; số tin chuyên viên phải đọc mỗi ngày.
- **Điểm mạnh:** giá trị trên mỗi khách hàng cao; câu chuyện drift độc đáo.
- **Điểm yếu:**
  - chỉ dùng 2–3 trên 4 nhãn;
  - phải ghi rõ "không đưa khuyến nghị đầu tư";
  - khách tài chính đòi lưu vết (audit) cao.
- **Khả thi:** ★★★★☆

### Ứng viên 5 – Quảng cáo theo ngữ cảnh / an toàn thương hiệu
- **Pitch:** phân loại trang đang hiển thị để chọn quảng cáo phù hợp; OOD chặn quảng cáo trên trang không an toàn.
- **Trả lời "cần gì AI":** mạnh, vì không dùng cookie mà phân tích nội dung trang theo thời gian thực.
- **Metric:**
  - p95 < 50–100 ms (khắt khe nhất);
  - CTR tăng (giả định, không đo được trong đồ án).
- **Điểm mạnh:** tận dụng latency thấp; hấp dẫn khi thuyết trình.
- **Điểm yếu:**
  - 4 nhãn quá thô so với chuẩn ngành (IAB taxonomy);
  - metric business không đo được;
  - an toàn thương hiệu cần dữ liệu nội dung độc hại mà nhóm không có.
- **Khả thi:** ★★★☆☆ cho đồ án.

### Ứng viên 6 – Phân luồng và kiểm duyệt bài cho cộng đồng / diễn đàn
- **Pitch:** tự chuyển bài vào đúng box; OOD đánh dấu bài lạc đề và spam; mỗi lần người kiểm duyệt sửa là thêm một nhãn.
- **Trả lời "cần gì AI":** mạnh, vì bài đăng không có nhãn hoặc người dùng tự chọn sai box.
- **Demo drift:** bài cộng đồng ngắn, nhiều tiếng lóng, nên lệch miền rõ so với AG News.
- **Điểm mạnh:** dùng trọn OOD, hàng đợi review và active learning.
- **Điểm yếu:** văn phong AG News (báo chí) khác xa văn phong diễn đàn, nên phải gán nhãn thêm khá nhiều; dữ liệu cộng đồng có PII.
- **Khả thi:** ★★★★☆

---

## 4. Bảng chấm điểm để chọn

Trọng số gợi ý theo cách chấm phần A (10%) và mức độ dùng được tính năng của PA3. Điểm trong bảng là **đánh giá chủ quan, nhóm nên chấm lại**.

| Tiêu chí (trọng số) | 1 Radar DN | 2 Tòa soạn | 3 App tổng hợp / CMS | 4 Tài chính | 5 Quảng cáo | 6 Cộng đồng |
|---|---|---|---|---|---|---|
| Khớp đề bài "categorize and route" (25%) | 5 | 4 | 3 | 3 | 3 | 4 |
| Trả lời được "cần gì AI" (20%) | 5 | 2 | 5 | 3 | 4 | 4 |
| Ánh xạ tự nhiên với 4 nhãn AG News (15%) | 4 | 5 | 5 | 3 | 2 | 4 |
| Metric business đo được trong demo (15%) | 5 | 5 | 3 | 4 | 2 | 4 |
| Kịch bản drift / OOD / học liên tục (15%) | 5 | 5 | 4 | 4 | 3 | 5 |
| Dễ hiểu khi thuyết trình (10%) | 4 | 5 | 4 | 3 | 4 | 4 |
| **Tổng có trọng số (thang 5)** | **4,75** | **4,15** | **3,95** | **3,30** | **3,00** | **4,15** |

## 5. Đề xuất

- **Chính:** Ứng viên 1 – Radar tin tức doanh nghiệp.
- **Mượn từ các ứng viên khác:**
  - kịch bản drift World Cup từ ứng viên 2 để demo sinh động;
  - "thêm nguồn mạng xã hội mới" từ ứng viên 3 hoặc 6 làm kịch bản drift thứ hai.
- **Đưa vào mục "Hướng mở rộng thương mại":** ứng viên 3 (API gắn thẻ) và 4 (lọc tin tài chính).
- **Dự phòng:** ứng viên 2 và 6 đồng điểm (4,15).
  - Muốn câu chuyện đơn giản nhất thì chọn ứng viên 2, nhưng phải chuẩn bị kỹ câu trả lời "cần gì AI".
  - Muốn khoe trọn OOD và active learning thì chọn ứng viên 6, nhưng phải gán nhãn thêm dữ liệu cộng đồng.

## 6. Câu hỏi cần nhóm quyết khi review

1. Chọn ứng viên nào làm câu chuyện chính? Có giữ ứng viên dự phòng không?
2. Đặt bối cảnh doanh nghiệp Việt Nam (phải giải thích chuyện tiếng Anh / đa ngôn ngữ) hay doanh nghiệp quốc tế (đơn giản hơn)?
3. Có làm **baseline "nhãn nguồn + luật"** không? AG News đã bị gộp nhãn nguồn, nên baseline phải mô phỏng, ví dụ chỉ dùng tên nguồn để đoán nhãn.
4. Có cần **1 tin → nhiều phòng ban** (đa nhãn) không? Nếu có thì vượt khả năng của AG News, nên ghi là ngoài phạm vi.
5. Nguồn dữ liệu cho kịch bản drift thứ hai: `tweet_topic`, Reddit qua API, hay 20 Newsgroups?
6. Các con số giả định (5.000 tin/ngày, 4 giờ/ngày, 80% định tuyến tự động) có giữ nguyên không, hay nhóm có số liệu khảo sát thật?
