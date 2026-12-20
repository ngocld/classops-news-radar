# Phần A – Problem Definition & Requirements

## Radar tin tức doanh nghiệp: phân loại và định tuyến tin tức tự học cho Sen Vàng Group

> **Đề tài 9 – Document Classification System** · Phương án 3 (ClassOps) · Dataset chính: AG News
> **Ghi chú:**
> - *Sen Vàng Group* là **doanh nghiệp hư cấu**, dựng theo mô hình phổ biến của doanh nghiệp sản xuất – xuất khẩu Việt Nam. Tên, nhân sự, quy trình và các con số kinh doanh đều là **giả định để minh họa**.
> - Các con số đánh dấu **[đo thật]** được nhóm đo trực tiếp trên AG News, trong `data/raw/ag_news/`, bằng baseline TF-IDF + Logistic Regression.

### Đối chiếu yêu cầu đề bài (phần A – 10%)

| Yêu cầu của đề | Mục trong tài liệu |
|---|---|
| Clear problem statement with business context | §1 Bối cảnh, §2 Phát biểu bài toán, §3 Vì sao cần ML |
| User requirements and use cases | §4 Các bên liên quan, §5 Yêu cầu người dùng, §6 Use cases |
| Success metrics (business, system, model) | §7 Chỉ số thành công 3 cấp |
| Scope definition and constraints | §8 Phạm vi, §9 Ràng buộc và giả định, §10 Rủi ro |
| *(Bổ sung)* Kết quả đạt được so với mục tiêu | §11 |
| *(Bổ sung)* Câu hỏi hội đồng có thể hỏi | §12 |

### Tóm tắt trong 1 phút

- **Ai:** Sen Vàng Group (hư cấu), doanh nghiệp sản xuất – xuất khẩu, 6 phòng ban cần theo dõi tin quốc tế.
- **Vấn đề:** ~5.000 tin tiếng Anh/ngày, một chuyên viên chỉ đọc lướt được ~8%, mất ~4 giờ/ngày; tin quan trọng đến muộn 12–24 giờ hoặc bị bỏ sót.
- **Giải pháp:** hệ thống tự đọc toàn bộ tin, phân vào 4 kênh (World, Sports, Business, Sci/Tech), gửi đến phòng ban phụ trách trong ≤ 15 phút, lọc tin rác, và **tự học** từ phản hồi của phòng ban.
- **Vì sao cần ML:** ~60% đầu vào không có chuyên mục (giả định); luật theo tên nguồn chỉ định tuyến đúng ~13% tin, trong khi một model đơn giản đạt 91,5% **[đo thật]**.
- **Thành công nghĩa là:** ≥ 80% tin được tự động định tuyến với độ chính xác ≥ 95%, phòng ban báo nhầm ≤ 5%, p95 ≤ 200 ms, Macro-F1 ≥ 0,915.
- **Kết quả:** đạt toàn bộ chỉ số bắt buộc (xem §11).

---

## 1. Bối cảnh doanh nghiệp

### 1.0. Ai xây, ai dùng, tin gửi cho ai

**"Radar tin tức doanh nghiệp" là tên một công cụ nội bộ, không phải sản phẩm bán ra ngoài.** Giống như một chiếc radar quét liên tục xung quanh doanh nghiệp, hệ thống đọc tin tức thế giới và báo cho đúng người trong công ty khi có tin liên quan.

| Câu hỏi | Trả lời |
|---|---|
| Sen Vàng là ai? | Doanh nghiệp **sản xuất và xuất khẩu**: linh kiện điện tử, cà phê, hạt điều, hồ tiêu. Sen Vàng **không** kinh doanh dịch vụ tin tức |
| Ai dùng hệ thống? | **Chính Sen Vàng**: 6 phòng ban nội bộ là người nhận tin, Phòng Truyền thông là người duyệt |
| Ai xây và vận hành? | **Đội Data/AI nội bộ** thuộc Khối Công nghệ của Sen Vàng. Nhóm đồ án đóng vai đội này |
| Tin được gửi cho ai? | Cho **phòng ban của Sen Vàng** (§2), **không gửi ra ngoài**. Các đối tác Hàn Quốc, Nhật Bản, Mỹ chỉ là khách mua hàng của Sen Vàng; họ không liên quan đến hệ thống |
| Ai trả tiền? | Không có ai mua. Đây là chi phí nội bộ, được bù lại bằng giờ công tiết kiệm (§7.1) và việc không bỏ lỡ tin quan trọng |

```
Thế giới bên ngoài                       │  Bên trong Sen Vàng Group
                                         │
Reuters, AP, newsletter, Google Alerts ──┼──► Radar tin tức (hệ thống ML) ──► Kênh World    ──► P. Xuất nhập khẩu, P. Quản trị rủi ro
(~5.000 tin tiếng Anh/ngày)              │      do đội Data/AI vận hành     ──► Kênh Business ──► Ban Chiến lược, P. Tài chính
                                         │                                  ──► Kênh Sci/Tech ──► Khối Công nghệ & R&D, P. IT
                                         │                                  ──► Kênh Sports   ──► P. Marketing & Thương hiệu
                                         │                                  ──► Tin khó       ──► Chị Hà (P. Truyền thông) duyệt
```

*Hướng mở rộng (ngoài phạm vi đồ án):* nếu chạy tốt nội bộ, công cụ có thể được đóng gói thành dịch vụ bán cho doanh nghiệp khác. Khi đó mới có khái niệm "khách hàng" và "phòng ban của khách hàng".

### 1.1. Về Sen Vàng Group *(hư cấu)*

| Thông tin | Giá trị (giả định) |
|---|---|
| Trụ sở | TP. Hồ Chí Minh; nhà máy tại Khu Công nghệ cao TP.HCM và Bình Dương; vùng nguyên liệu Tây Nguyên |
| Nhân sự | ~4.200 người |
| Mảng kinh doanh | (1) Sản xuất linh kiện điện tử cho đối tác Hàn Quốc, Nhật Bản, Mỹ; (2) Chế biến và xuất khẩu nông sản: cà phê, hạt điều, hồ tiêu |
| Thị trường | ~70% doanh thu từ xuất khẩu: Mỹ, EU, Nhật Bản, Hàn Quốc |
| Hoạt động thương hiệu | Tài trợ một giải chạy marathon và một câu lạc bộ bóng chuyền |

Vì phụ thuộc vào xuất khẩu, Sen Vàng **chịu tác động trực tiếp của tin tức quốc tế bằng tiếng Anh**:
- chính sách thuế quan của Mỹ;
- quy định của EU về nông sản không gây phá rừng;
- chuỗi cung ứng chip và linh kiện;
- giá cà phê trên sàn quốc tế;
- biến động tỷ giá;
- xung đột ảnh hưởng tuyến vận tải biển.

### 1.2. Quy trình hiện tại (AS-IS)

Mỗi sáng, **chị Hà**, chuyên viên Phòng Truyền thông, làm 3 việc:
1. Mở khoảng 40 nguồn: RSS của các hãng tin quốc tế, newsletter ngành, Google Alerts theo từ khóa công ty và đối thủ.
2. Đọc lướt khoảng **350–400 tin** trong tổng số khoảng **5.000 tin/ngày** các nguồn đổ về.
3. Chọn khoảng 60 tin rồi soạn **6 email riêng** gửi 6 phòng ban.

```
40 nguồn ──► ~5.000 tin/ngày ──► Chị Hà đọc lướt ~8% ──► chọn ~60 tin ──► 6 email thủ công ──► 6 phòng ban
                                   (≈ 4 giờ/ngày)                          (gửi lúc ~11h trưa)
```

### 1.3. Nỗi đau (pain points)

| # | Vấn đề | Hệ quả (minh họa, hư cấu) |
|---|---|---|
| P1 | **Chỉ đọc được khoảng 8% lượng tin**, 92% còn lại không ai xem | Tháng 3, phòng Xuất nhập khẩu biết muộn **3 ngày** việc một thị trường EU siết hồ sơ truy xuất nguồn gốc cà phê, nên phải bổ sung chứng từ gấp cho 2 lô hàng |
| P2 | **Chậm:** tin gửi đi lúc khoảng 11h trưa hôm sau, không có kênh cho tin khẩn | Ban Chiến lược đọc tin đối thủ ra mắt sản phẩm qua báo chí thay vì qua kênh nội bộ |
| P3 | **Tốn công:** khoảng 4 giờ/ngày của 1 chuyên viên (~50% FTE), cộng thời gian các trưởng phòng lọc email | Khoảng 88 giờ công/tháng cho việc lặp lại |
| P4 | **Không nhất quán:** chất lượng phụ thuộc vào một người; khi chị Hà nghỉ phép thì không có bản tin | Không đo được tin nào bị bỏ sót hay gửi nhầm |
| P5 | **Nhiễu:** newsletter và Alerts lẫn rất nhiều quảng cáo, thông cáo PR, tin giải trí | Trưởng phòng bỏ qua email vì quá nhiều tin không liên quan |

---

## 2. Phát biểu bài toán (Problem Statement)

> **Sen Vàng Group cần một hệ thống tự động đọc toàn bộ khoảng 5.000 tin tức tiếng Anh mỗi ngày, phân loại mỗi tin vào một trong 4 kênh chủ đề, lọc bỏ tin ngoài phạm vi, và định tuyến đến đúng phòng ban trong vòng vài phút. Hệ thống phải tự cải thiện theo phản hồi của người dùng và theo sự thay đổi của dòng tin, thay vì phụ thuộc vào một chuyên viên đọc thủ công khoảng 8% lượng tin.**

**Dạng bài toán ML:**
- Phân loại văn bản ngắn **đơn nhãn, 4 lớp**: World, Sports, Business, Sci/Tech.
- Kèm **phát hiện văn bản ngoài phạm vi (OOD)**.
- Kèm **phân loại có lựa chọn (selective classification)**: chỉ tự động định tuyến khi đủ tự tin; trường hợp còn lại gắn cờ hoặc đưa người duyệt.
- Có **vòng học liên tục**: feedback → hàng đợi gán nhãn theo độ không chắc chắn → retrain → champion/challenger.

**Định tuyến:** model phân loại vào **kênh**; mỗi phòng ban **đăng ký kênh**. Bảng đăng ký là cấu hình, không phải ML. Nhờ vậy thêm hay bớt phòng ban không cần huấn luyện lại.

| Kênh (nhãn AG News) | Phòng ban đăng ký | Ví dụ tin quan trọng với Sen Vàng |
|---|---|---|
| **Business** | Ban Chiến lược & Đầu tư; Tài chính – Kế toán | Giá cà phê Arabica tăng 8% trong tuần; đối thủ Hàn Quốc mở nhà máy mới |
| **Sci/Tech** | Khối Công nghệ & R&D; IT – An toàn thông tin | Thiếu hụt chip nhớ; lỗ hổng bảo mật trong phần mềm ERP phổ biến |
| **World** | Quản trị rủi ro & Pháp chế; Xuất nhập khẩu & Chuỗi cung ứng | Mỹ điều chỉnh thuế nhập khẩu; xung đột làm tắc tuyến vận tải biển |
| **Sports** | Marketing & Thương hiệu | Giải marathon quốc tế đổi lịch; cơ hội tài trợ sự kiện thể thao |
| *OOD (ngoài phạm vi)* | *Không gửi; lưu để kiểm tra mẫu* | Quảng cáo, rao vặt, thông cáo PR, tin tôn giáo, đời sống, giải trí |

---

## 3. Vì sao cần ML (và vì sao không chỉ dùng nhãn có sẵn hay luật)

**Phản biện thường gặp:** *"Tin tức đã có chuyên mục sẵn, chỉ cần dùng lại?"* Câu trả lời dưới đây dựa trên số liệu.

### 3.1. Lý do thực tế
1. Khoảng 60% đầu vào của Sen Vàng (Google Alerts, newsletter, bài chuyển tiếp) **không có chuyên mục** (giả định).
2. Các nguồn có chuyên mục thì **mỗi nguồn đặt một kiểu**, có cả nhãn vô nghĩa về chủ đề như "Top Stories" hay "Editor's Pick".
3. Đích đến là **phòng ban của Sen Vàng**, không phải chuyên mục của tòa soạn.
4. **Không nguồn nào báo "tin này ngoài phạm vi"**, nên OOD bắt buộc phải tự làm.
5. Chủ đề và nguồn **thay đổi theo thời gian**, nên luật viết tay sẽ hỏng dần.

### 3.2. Bằng chứng định lượng trên AG News **[đo thật]**

AG News được tổng hợp từ hơn 2.000 nguồn tin tiếng Anh, nên mô phỏng sát dòng tin quốc tế mà Sen Vàng nhận. Nhóm so sánh 3 cách:

| Cách làm | Độ phủ (tỉ lệ tin xử lý được) | Độ chính xác trên phần xử lý được | Tỉ lệ tin được định tuyến đúng / tổng |
|---|---|---|---|
| **Luật theo tên nguồn** (52 nguồn có ≥ 20 mẫu, gán nhãn đa số) | 24,8% | 54,2% | **13,4%** |
| Luật theo tên nguồn, chỉ giữ nguồn "thuần" (≥ 90% một nhãn) | 3,4% | 97,7% | 3,3% |
| **Baseline ML: TF-IDF + Logistic Regression** (đã làm sạch, bỏ tên nguồn) | 100% | 91,5% | **91,5%** |
| Baseline ML, chỉ tự động định tuyến **80%** tin tự tin nhất | 80% | **96,5%** | 77,2% (20% còn lại gắn cờ hoặc đưa người duyệt) |

**Kết luận:**
- Luật dựa trên tên nguồn chỉ định tuyến đúng khoảng 13% tin.
- Một model ML đơn giản đã đạt 91,5%.
- Khi chỉ tự động hóa 80% tin tự tin nhất, độ chính xác lên 96,5%.

Chừng đó đủ để chứng minh **ML là cần thiết**, và nên dùng thiết kế **lai**: nguồn có nhãn rõ ràng thì dùng luật và lưu làm dữ liệu huấn luyện; trường hợp còn lại để model xử lý.

### 3.3. Vì sao cần học liên tục, không chỉ huấn luyện một lần

| Tình huống | Điều gì thay đổi | Hệ thống cần làm gì |
|---|---|---|
| Mùa World Cup / Olympic | Tin Sports tăng gấp 3, kéo theo nhiều tên riêng mới | Phát hiện lệch phân bố nhãn (prior shift); kênh Marketing bị ngập |
| Khủng hoảng tài chính, làn sóng AI | Từ vựng Business và Sci/Tech thay đổi; ranh giới Business ↔ Sci/Tech mờ đi | Phát hiện drift trên embedding (PSI > 0,2), tăng số tin cần review, retrain |
| Thêm nguồn mới (mạng xã hội, newsletter ngành) | Văn phong ngắn, nhiều hashtag; lệch miền | Phát hiện drift, gán nhãn bổ sung, retrain, đánh giá shadow, promote |
| Phòng ban báo "tin này không phải của tôi" | Phát sinh nhãn mới từ người dùng | Đưa vào hàng đợi gán nhãn; đủ 20 nhãn mới thì kích hoạt retrain |

**Điểm yếu cụ thể của model [đo thật]:** nhầm lẫn lớn nhất là **Business ↔ Sci/Tech**.
- 157 tin Business bị đoán là Sci/Tech.
- 126 tin Sci/Tech bị đoán là Business.

Tổng cộng chiếm khoảng 44% số lỗi. Đó là kiểu tin *"Nvidia báo lãi quý kỷ lục"*, mà với Sen Vàng thì **cả Ban Chiến lược lẫn Khối Công nghệ đều cần đọc**. Đây là nơi hàng đợi review và feedback mang lại giá trị lớn nhất.

---

## 4. Các bên liên quan và chân dung người dùng

| Vai trò | Nhân vật (hư cấu) | Họ cần gì | Tương tác với hệ thống |
|---|---|---|---|
| **Nhà tài trợ dự án** | Chị Mai – Giám đốc Ban Chiến lược | Không bỏ lỡ tin thị trường và đối thủ; giảm chi phí | Xem dashboard KPI hằng tuần |
| **Người duyệt (reviewer)** | Chị Hà – Chuyên viên Truyền thông | Bớt việc đọc thủ công; chỉ xử lý tin khó | Hàng đợi review, gán nhãn, sửa nhãn |
| **Người nhận tin** | Anh Tuấn – Trưởng phòng XNK & Chuỗi cung ứng (đại diện 6 phòng) | Nhận đúng tin, ít nhiễu, có tin khẩn ngay | Bản tin kênh, nút 👍 / 👎 "không liên quan" |
| **Người vận hành ML** | Anh Khoa – Kỹ sư MLOps | Biết model đang tốt hay xấu; retrain và rollback an toàn | MLflow, Prefect, Grafana, Alertmanager |
| **Hạ tầng & bảo mật** | Phòng IT | Chạy on-premise, không lộ dữ liệu, dễ bảo trì | Docker Compose, log, phân quyền |
| **Tuân thủ** | Phòng Pháp chế | Tuân thủ bản quyền nội dung và bảo vệ dữ liệu cá nhân | Duyệt chính sách lưu trữ và nguồn dữ liệu |

---

## 5. Yêu cầu người dùng

### 5.1. User stories (MoSCoW)

| ID | User story | Ưu tiên |
|---|---|---|
| US-01 | Là **trưởng phòng XNK**, tôi muốn **chỉ nhận tin thuộc kênh World** mà phòng tôi đăng ký, để không phải lọc email thủ công | Must |
| US-02 | Là **trưởng phòng**, tôi muốn **bấm "không liên quan"** trên một tin, để hệ thống học và gửi chính xác hơn | Must |
| US-03 | Là **chị Hà (reviewer)**, tôi muốn **chỉ duyệt những tin hệ thống không chắc chắn**, sắp theo mức độ cần duyệt, tối đa khoảng 100 tin/ngày | Must |
| US-04 | Là **chị Hà**, tôi muốn **quảng cáo, PR và tin ngoài phạm vi bị lọc tự động**, và tôi được xem mẫu để kiểm tra | Must |
| US-05 | Là **người nhận**, tôi muốn **biết vì sao một tin được gửi cho tôi** (các từ khóa hoặc các tin tương tự), để tin tưởng hệ thống | Must |
| US-06 | Là **anh Khoa (MLOps)**, tôi muốn **được cảnh báo khi dữ liệu drift hoặc chất lượng giảm**, và hệ thống **tự retrain khi đủ nhãn mới** | Must |
| US-07 | Là **anh Khoa**, tôi muốn **chạy model mới ở chế độ shadow, so sánh rồi mới promote**, và **rollback trong vài phút** nếu có sự cố | Must |
| US-08 | Là **chị Mai (nhà tài trợ)**, tôi muốn **xem dashboard KPI**: tỉ lệ tự động, tỉ lệ báo nhầm, khối lượng theo kênh | Should |
| US-09 | Là **trưởng phòng**, tôi muốn **tin mơ hồ giữa 2 kênh** (ví dụ Business/Sci-Tech) được **gửi cả 2 phòng kèm nhãn "chưa chắc"** | Should |
| US-10 | Là **Khối Công nghệ**, tôi muốn kênh Sci/Tech được **chia nhỏ** thành Phần cứng & linh kiện / Phần mềm / An toàn thông tin (phân cấp cấp 2) | Could |
| US-11 | Là **người dùng**, tôi muốn hệ thống **đọc được tin tiếng Việt** | Won't (giai đoạn này) |

### 5.2. Yêu cầu chức năng (Functional Requirements)

| ID | Yêu cầu | Truy vết |
|---|---|---|
| FR-01 | API `POST /predict` nhận 1 tin (tiêu đề + tóm tắt), trả về kênh, xác suất 4 kênh, điểm OOD, quyết định (`auto` / `flag` / `review` / `ood`), phiên bản model | US-01 |
| FR-02 | API `POST /predict/batch` xử lý tối đa 1.000 tin/lần cho các đợt kéo RSS | US-01 |
| FR-03 | Làm sạch đầu vào: giải mã HTML entity, bỏ thẻ HTML, URL, **xóa tên hãng tin** trước khi phân loại | US-05, phần E |
| FR-04 | Quyết định 3 tầng theo ngưỡng độ tin cậy (có thể cấu hình): tự động định tuyến / gửi kèm cờ "chưa chắc" / đưa vào hàng đợi review; OOD thì không gửi | US-03, US-09 |
| FR-05 | Phát hiện OOD bằng khoảng cách tới centroid/kNN trong không gian embedding | US-04 |
| FR-06 | API `POST /feedback` ghi nhận 👍/👎 hoặc nhãn đúng từ người nhận và reviewer | US-02 |
| FR-07 | Hàng đợi gán nhãn sắp theo entropy, có ngân sách gán nhãn mỗi ngày | US-03 |
| FR-08 | Giải thích dự đoán: các từ đóng góp nhiều nhất (LIME) và 3 tin huấn luyện gần nhất (kNN) | US-05 |
| FR-09 | Pipeline retrain tự kích hoạt khi có ≥ 20 nhãn mới **hoặc** PSI > 0,2; ghi log thí nghiệm vào MLflow | US-06 |
| FR-10 | Champion/challenger: shadow deployment, cổng chất lượng trước khi promote, rollback một lệnh | US-07 |
| FR-11 | Giám sát: metric Prometheus, dashboard Grafana, cảnh báo Alertmanager | US-06, US-08 |
| FR-12 | Bảng đăng ký kênh → phòng ban có thể cấu hình, không cần retrain | US-01 |

### 5.3. Yêu cầu phi chức năng (Non-functional Requirements)

| ID | Nhóm | Yêu cầu |
|---|---|---|
| NFR-01 | Hiệu năng | p95 latency `/predict` ≤ 200 ms trên CPU; batch 1.000 tin ≤ 30 giây |
| NFR-02 | Sẵn sàng | ≥ 99% trong giờ hành chính (7h–19h, thứ 2 đến thứ 7) |
| NFR-03 | Triển khai | Toàn bộ chạy bằng Docker Compose trên 1 máy 4 vCPU / 16 GB RAM, **không cần GPU**, đặt on-premise |
| NFR-04 | Khả năng tái lập | Mọi model gắn với phiên bản dữ liệu, code và tham số trong MLflow; có thể dựng lại từ commit |
| NFR-05 | Bảo mật & riêng tư | Che thông tin cá nhân (PII) trước khi ghi log; ID người dùng trong feedback được mã hóa giả danh; chỉ lưu tiêu đề + tóm tắt + link, không lưu toàn văn bài báo |
| NFR-06 | Giải thích được | Mọi tin được gửi đi đều xem được lý do |
| NFR-07 | Khả năng bảo trì | Thêm kênh hoặc phòng ban mới bằng cấu hình; thay model không đổi API |

---

## 6. Use cases chính

### UC-01 – Định tuyến tin tự động *(luồng chính)*
- **Tác nhân:** Hệ thống thu thập tin (scheduler), Người nhận.
- **Kích hoạt:** mỗi 15 phút, scheduler kéo tin mới từ 40 nguồn.
- **Luồng:**
  1. Làm sạch tin.
  2. Gọi `/predict/batch`.
  3. Nếu điểm OOD vượt ngưỡng, gắn `ood` và không gửi.
  4. Nếu độ tin cậy ≥ τ_auto, gửi vào kênh tương ứng.
  5. Nếu τ_flag ≤ độ tin cậy < τ_auto, gửi kèm cờ "chưa chắc"; nếu 2 kênh đầu sát nhau, gửi cả 2 (US-09).
  6. Nếu độ tin cậy < τ_flag, đưa vào hàng đợi review.
  7. Ghi log dự đoán vào Postgres và cập nhật metric.
- **Tiêu chí chấp nhận:** ≥ 80% tin trong phạm vi được tự động định tuyến; độ chính xác trên nhóm tự động ≥ 95%.

### UC-02 – Phản hồi của người nhận
- **Tác nhân:** Trưởng phòng.
- **Luồng:**
  1. Trong bản tin, người nhận bấm 👎 "không liên quan" và có thể chọn kênh đúng.
  2. Gọi `/feedback`.
  3. Tin được đưa vào hàng đợi gán nhãn để reviewer xác nhận.
- **Tiêu chí chấp nhận:** phản hồi được ghi nhận dưới 1 giây và xuất hiện trong hàng đợi.

### UC-03 – Duyệt và gán nhãn (active learning)
- **Tác nhân:** Chị Hà.
- **Luồng:**
  1. Mở hàng đợi; tin đã sắp theo entropy giảm dần, kèm gợi ý của model và giải thích.
  2. Chọn nhãn đúng, hoặc đánh dấu OOD.
  3. Bộ đếm nhãn mới tăng lên.
- **Tiêu chí chấp nhận:** ngân sách khoảng 100 tin/ngày, mỗi tin ≤ 20 giây, tổng ≤ 30 phút/ngày.

### UC-04 – Phát hiện drift và retrain
- **Tác nhân:** Hệ thống, anh Khoa.
- **Kích hoạt:** có ≥ 20 nhãn mới, **hoặc** PSI trên embedding > 0,2 (job hằng ngày).
- **Luồng:**
  1. Alertmanager báo động.
  2. Prefect chạy `retrain_on_feedback`: lấy dữ liệu, huấn luyện, đánh giá, đăng ký model *challenger* vào MLflow.
  3. Chạy shadow ít nhất 1 ngày.
- **Tiêu chí chấp nhận:** pipeline xong trong ≤ 30 phút; challenger có đầy đủ metric để so sánh.

### UC-05 – Promote / rollback model
- **Tác nhân:** anh Khoa.
- **Luồng:**
  1. Xem so sánh champion và challenger (tập test cố định + tập feedback gần nhất + kết quả shadow).
  2. Nếu qua cổng chất lượng (§7.3), promote.
  3. Nếu có sự cố, rollback về phiên bản trước.
- **Tiêu chí chấp nhận:** promote hoặc rollback xong ≤ 5 phút, không gián đoạn API.

### UC-06 – Theo dõi KPI
- **Tác nhân:** chị Mai.
- **Luồng:** mở dashboard Grafana để xem tỉ lệ tự động, tỉ lệ báo nhầm, khối lượng theo kênh và xu hướng 30 ngày.

### Kịch bản minh họa end-to-end (dùng cho demo)

> **08:15** – Reuters đăng tin *"US weighs new tariffs on Southeast Asian electronics imports"*.
>
> **08:30** – Đợt kéo RSS lấy được tin, model trả về **World 0,71 / Business 0,24**. Độ tin cậy nằm giữa τ_flag và τ_auto, và hai kênh đầu không sát nhau, nên tin được gửi vào **kênh World**, kèm cờ "chưa chắc".
>
> **08:31** – Phòng XNK và Quản trị rủi ro nhận thông báo trên Teams. Anh Tuấn mở xem giải thích: các từ "tariffs", "imports", "US" đóng góp nhiều nhất.
>
> **08:40** – Ban Chiến lược cũng muốn nhận tin này, nên bấm 👎 và chọn "Business" ở kênh của mình. Tin vào hàng đợi; chiều hôm đó chị Hà xác nhận nhãn.
>
> **Cuối tuần** – Đủ 20 nhãn mới, retrain tự chạy, challenger v9 được đánh giá shadow. Anh Khoa promote, và dashboard cho thấy tỉ lệ báo nhầm giảm.
>
> So với quy trình cũ: tin này **đến tay phòng XNK trong 16 phút**, thay vì khoảng 11h trưa hôm sau, nếu chị Hà kịp đọc tới nó.

---

## 7. Chỉ số thành công (3 cấp)

### 7.1. Business metrics

| Chỉ số | Hiện tại (AS-IS, giả định) | Mục tiêu | Cách đo |
|---|---|---|---|
| Tỉ lệ tin được xem xét | ~8% (~400/5.000) | **100%** được phân loại | Đếm log dự đoán / tổng tin thu thập |
| Thời gian công xử lý tin | ~4 giờ/ngày | **≤ 30 phút/ngày** (chỉ duyệt hàng đợi) | Thời gian làm việc trên hàng đợi |
| Tỉ lệ tự động định tuyến | 0% | **≥ 80%** tin trong phạm vi | Số tin `auto` / số tin trong phạm vi |
| Tỉ lệ phòng ban báo nhầm | Không đo được | **≤ 5%** trên tin tự động | Số feedback 👎 / số tin `auto` đã gửi |
| Thời gian tin đến tay phòng ban | 12–24 giờ | **≤ 15 phút** (theo chu kỳ kéo tin) | Thời điểm gửi trừ thời điểm thu thập |
| Tỉ lệ tin rác lọt vào bản tin | Cao (định tính) | **≤ 5%** | Kiểm tra mẫu 100 tin/tuần |

**Ước tính lợi ích (giả định):**
- Tiết kiệm khoảng 88 giờ công/tháng của chuyên viên, cộng khoảng 6 trưởng phòng × 20 phút/ngày lọc email, tức khoảng **130 giờ/tháng**.
- Chi phí vận hành: 1 máy chủ on-premise sẵn có, cộng khoảng 2 giờ/tuần của kỹ sư MLOps.
- Giá trị lớn nhất **không nằm ở giờ công** mà ở việc **không bỏ lỡ tin quan trọng** (P1). Phần này đo gián tiếp qua khảo sát người dùng sau 1 tháng.

### 7.2. System metrics

| Chỉ số | Mục tiêu | Metric Prometheus / cách đo |
|---|---|---|
| Latency `/predict` | p95 ≤ 200 ms, p99 ≤ 500 ms | `http_request_duration_seconds` (histogram) |
| Thông lượng | Batch 1.000 tin ≤ 30 s; ≥ 20 req/s liên tục trên 4 vCPU | Kiểm thử tải (Locust) |
| Tỉ lệ lỗi | 5xx < 0,5% | `http_requests_total{status=~"5.."}` |
| Sẵn sàng | ≥ 99% giờ hành chính | `up`, `/health` |
| Thời gian phát hiện drift | ≤ 24 giờ | Job PSI hằng ngày; `drift_psi` gauge |
| Thời gian retrain | ≤ 30 phút end-to-end | Thời lượng flow Prefect |
| Thời gian rollback | ≤ 5 phút | Thao tác trên MLflow Registry + reload model |

### 7.3. Model metrics

| Chỉ số | Baseline **[đo thật]** TF-IDF + LR | Mục tiêu / cổng chất lượng |
|---|---|---|
| Accuracy / Macro-F1 (test AG News, đã làm sạch) | 0,915 / 0,915 | **Macro-F1 ≥ 0,915**: model chọn làm champion không được kém baseline; kỳ vọng ≥ 0,93 |
| F1 từng kênh | World 0,917 · Sports 0,965 · Business 0,881 · Sci/Tech 0,897 | **Mọi kênh ≥ 0,88** |
| Độ chính xác trên nhóm tự động khi tự động 80% tin | 0,965 | **≥ 0,95** (gắn với business: báo nhầm ≤ 5%) |
| Phát hiện OOD (20 Newsgroups: rao vặt, tôn giáo, xe cộ, sở thích) | Chưa đo | **AUROC ≥ 0,90**; ≤ 5% tin hợp lệ bị lọc nhầm |
| Hiệu chỉnh xác suất (ECE) | Chưa đo | **≤ 0,05**, vì quyết định 3 tầng dựa trên xác suất |
| Phụ thuộc vào tên nguồn (shortcut) | Macro-F1 0,924 khi giữ tên nguồn, 0,915 khi bỏ: chênh 0,9 điểm | Huấn luyện và đánh giá **trên dữ liệu đã bỏ tên nguồn**; báo cáo ở phần E |
| **Cổng promote challenger** | – | Macro-F1 ≥ champion − 0,005 trên test cố định **và** ≥ champion trên tập feedback 30 ngày **và** không kênh nào giảm > 2 điểm **và** p95 latency không tăng > 20% |

> **Lưu ý đồng bộ:** báo cáo kế hoạch trước đó đặt mục tiêu Macro-F1 ≥ 0,88. Sau khi đo baseline thật, mục tiêu được **nâng lên ≥ 0,915**. Báo cáo kế hoạch cần cập nhật theo.

---

## 8. Phạm vi (Scope)

### 8.1. Trong phạm vi (In scope)
- Phân loại tin **tiếng Anh**, dạng ngắn (tiêu đề + tóm tắt), vào **4 kênh**: World, Sports, Business, Sci/Tech.
- Phát hiện OOD, quyết định 3 tầng (auto / flag / review), gửi 2 kênh khi mơ hồ.
- Hàng đợi gán nhãn theo entropy, thu thập feedback, retrain tự động, champion/challenger, shadow, rollback.
- Giám sát drift (PSI trên embedding, phân bố nhãn), Prometheus/Grafana/Alertmanager.
- Giải thích dự đoán (LIME + kNN).
- REST API + giao diện tối giản cho reviewer. Việc gửi bản tin qua email hoặc Teams được **mô phỏng** bằng webhook/log.
- **Should / Could:** phân cấp cấp 2 cho kênh Sci/Tech, dùng các nhóm `comp.*`, `sci.*` của 20 Newsgroups.

### 8.2. Ngoài phạm vi (Out of scope)
- Tin **tiếng Việt**; dự kiến giai đoạn 2 với embedding đa ngôn ngữ.
- **Đa nhãn thật** (1 tin thuộc nhiều kênh với nhãn huấn luyện riêng). Chỉ hỗ trợ "gửi 2 kênh" dựa trên xác suất.
- Thu thập tin thật từ Internet hoặc mạng xã hội; tích hợp thật với email/Teams/SSO.
- Tóm tắt tin, phân tích cảm xúc, khuyến nghị đầu tư hay ra quyết định kinh doanh.
- Cá nhân hóa theo từng người dùng.

### 8.3. Dữ liệu sử dụng

| Bộ dữ liệu | Vai trò | Đặc điểm **[đo thật]** |
|---|---|---|
| **AG News** | Huấn luyện và đánh giá 4 kênh; mô phỏng dòng tin quốc tế | 120.000 train / 7.600 test; 4 nhãn cân bằng (30.000 / 1.900 mỗi nhãn); trung bình 236 ký tự (p95: 343) / 38 từ; không trùng lặp, không rò rỉ train–test |
| **20 Newsgroups** | OOD (rao vặt `misc.forsale`, tôn giáo, xe cộ, sở thích); phân cấp cấp 2 cho Sci/Tech | Bài diễn đàn dài hơn, văn phong khác, nên cũng là ví dụ lệch miền |
| **Dữ liệu mô phỏng drift** | Đổi tỉ lệ nhãn (World Cup: Sports ×3); thêm "nguồn mới" văn phong mạng xã hội (`tweet_topic`) | Dùng để demo vòng học liên tục |

**Làm sạch bắt buộc [đo thật trên train]:**

| Loại nhiễu | Số mẫu |
|---|---|
| Mã ký tự kiểu `#39;`, `#36;` | ~31.000 |
| Ký tự `\` | ~13.000 |
| Thẻ HTML mã hóa | ~5.000 |
| URL | ~1.800 |
| **Tên hãng tin trong ngoặc** (làm lộ nhãn: `(SPACE.com)`, `(PC World)` 100% là Sci/Tech; `(AFP)` 72% là World) | ~29,5% số mẫu |

---

## 9. Ràng buộc và giả định

### 9.1. Ràng buộc

| Loại | Ràng buộc |
|---|---|
| Thời gian & nhân lực | 4 tuần, 4 thành viên; mọi thành viên có commit và tham gia demo |
| Hạ tầng | CPU-only, 1 máy 4 vCPU / 16 GB; toàn bộ dịch vụ bằng Docker Compose; công cụ mã nguồn mở |
| Giấy phép dữ liệu | AG News chỉ dùng cho **nghiên cứu, phi thương mại**. Hệ thống này là **bản thử nghiệm (PoC)**; khi triển khai thật phải huấn luyện lại trên dữ liệu tin mà Sen Vàng có quyền sử dụng |
| Bản quyền nội dung | Chỉ lưu tiêu đề, tóm tắt và đường link về bài gốc; không lưu hay phân phối lại toàn văn |
| Dữ liệu cá nhân | Tin tức có tên người của công chúng; log feedback có thông tin nhân viên. Áp dụng che PII, giả danh hóa, giới hạn thời gian lưu, theo tinh thần Nghị định 13/2023/NĐ-CP và Luật Bảo vệ dữ liệu cá nhân 2025. *Khi triển khai thật, cần bộ phận Pháp chế rà soát* |
| Ngôn ngữ | Giai đoạn này chỉ tiếng Anh |

### 9.2. Giả định

| ID | Giả định | Nếu sai thì sao |
|---|---|---|
| AS-01 | Dòng tin quốc tế của Sen Vàng có phân bố chủ đề và văn phong tương tự AG News | Retrain trên dữ liệu gán nhãn của Sen Vàng; vòng học liên tục đã có sẵn cho việc này |
| AS-02 | 4 kênh đủ cho nhu cầu định tuyến giai đoạn đầu | Mở rộng bằng phân cấp cấp 2 (US-10) |
| AS-03 | Có reviewer dành khoảng 30 phút/ngày cho hàng đợi | Giảm ngân sách gán nhãn; retrain thưa hơn |
| AS-04 | Khối lượng khoảng 5.000 tin/ngày, tối đa khoảng 1.000 tin mỗi đợt kéo | Mở rộng worker; API là stateless |
| AS-05 | Người nhận sẵn sàng bấm feedback | Gamification nhẹ; mặc định tính "không phản hồi" là chấp nhận ngầm |

---

## 10. Rủi ro chính (ở góc độ bài toán)

| Rủi ro | Khả năng | Ảnh hưởng | Giảm thiểu |
|---|---|---|---|
| Model học theo tên nguồn thay vì nội dung | Cao (đã đo: chênh 0,9 điểm) | Kém khi gặp nguồn mới | Xóa tên nguồn khi làm sạch; kiểm thử với nguồn chưa thấy |
| Nhầm Business ↔ Sci/Tech | Cao (đã đo: ~44% số lỗi) | Phòng ban bỏ lỡ tin | Gửi 2 kênh khi mơ hồ; ưu tiên các tin này trong hàng đợi review |
| Feedback nhiễu hoặc thiên lệch (chỉ một vài phòng bấm) | Trung bình | Retrain làm model lệch | Reviewer xác nhận trước khi đưa vào tập huấn luyện; cổng promote trên tập test cố định |
| Lệch miền giữa AG News và tin thật của doanh nghiệp | Trung bình | Metric thực tế thấp hơn khi demo | Giám sát drift; chạy shadow trước khi promote |
| Người dùng không tin hệ thống | Trung bình | Không dùng, quay lại làm thủ công | Giải thích dự đoán (US-05); công khai KPI báo nhầm |

---

## 11. Kết quả đạt được so với mục tiêu

Mục tiêu đặt ở §7; kết quả đo trên hệ thống đã hoàn thành (chi tiết: [C-implementation.md](C-implementation.md) §6, §10).

| Cấp | Chỉ số | Mục tiêu | Kết quả | Đạt? |
|---|---|---|---|---|
| Business | Tỉ lệ tin được phân loại | 100% | 100% (mọi tin qua API đều có kết quả) | Đạt |
| | Tỉ lệ tự động định tuyến | ≥ 80% | 85,9% trên test; 83% khi chạy thật (có trộn tin rác) | Đạt |
| | Gửi sai trên tin tự động | ≤ 5% | 3,8% | Đạt |
| | Tin rác lọt vào bản tin | ≤ 5% | Chặn 76% tin ngoài phạm vi; tin hợp lệ bị lọc nhầm 4,7% | Một phần* |
| | Thời gian tin đến phòng ban | ≤ 15 phút | Vài chục ms mỗi tin; phụ thuộc chu kỳ thu thập RSS | Đạt (về phía hệ thống) |
| System | p95 latency `/predict` | ≤ 200 ms | 27 ms (model); lần gọi đầu sau khởi động ~230 ms | Đạt |
| | Tỉ lệ lỗi 5xx | < 0,5% | 0 trong các lần chạy thử; có cảnh báo `HighErrorRate` | Đạt |
| | Sẵn sàng | ≥ 99% giờ hành chính | Healthcheck + cảnh báo `ServiceDown`; chưa đo dài hạn | Chưa đo |
| Model | Macro-F1 | ≥ 0,915 | 0,919 | Đạt |
| | F1 mọi kênh | ≥ 0,88 | Thấp nhất 0,886 (Business) | Đạt |
| | Độ chính xác nhóm tự động | ≥ 0,95 | 0,962 | Đạt |
| | ECE | ≤ 0,05 | 0,012 | Đạt |
| | OOD AUROC | ≥ 0,90 | 0,962 | Đạt |
| | Tin hợp lệ bị lọc nhầm | ≤ 5% | 4,7% | Đạt |
| | Macro-F1 cấp 2 (mức *Could*) | ≥ 0,85 | 0,821 | Chưa đạt |
| Vòng học | Retrain tự động khi đủ nhãn hoặc drift | Có | Đã chạy thật: 30 nhãn → challenger v2 → shadow 98,7% → promote → rollback | Đạt |

\* 24% tin rác còn lọt qua bộ lọc OOD vẫn được gửi kèm cờ hoặc vào hàng đợi duyệt trong nhiều trường hợp, vì độ tin cậy của chúng thường thấp. Chỉ số "tin rác lọt vào bản tin" cần đo trên dòng tin thật bằng kiểm tra mẫu 100 tin/tuần như §7.1.

Các chỉ số business (thời gian đọc giảm từ 4 giờ xuống ~30 phút, tin đến sớm hơn 12–24 giờ) là **giả định** và chỉ đo được khi triển khai thật.

## 12. Câu hỏi hội đồng có thể hỏi

| Câu hỏi | Ý trả lời |
|---|---|
| Tin tức vốn đã có chuyên mục, sao cần ML? | ~60% đầu vào (Google Alerts, newsletter, bài chuyển tiếp) không có chuyên mục; chuyên mục của mỗi báo khác nhau và không khớp với phòng ban. Luật theo tên nguồn chỉ đúng ~13%. |
| Sen Vàng có thật không? Số liệu kinh doanh lấy đâu? | Hư cấu, dựng theo mô hình doanh nghiệp xuất khẩu Việt Nam. Số kinh doanh là giả định và được đánh dấu rõ; số đo trên dữ liệu được đánh dấu **[đo thật]**. |
| AG News là tin năm 2004, tiếng Anh, có hợp với doanh nghiệp Việt không? | Sen Vàng theo dõi tin quốc tế tiếng Anh (thị trường Mỹ, EU, Nhật, Hàn), nên ngôn ngữ phù hợp. Tin cũ là hạn chế; vòng học liên tục và giám sát drift là cách hệ thống thích nghi với tin mới. Hướng mở rộng: tiếng Việt bằng embedding đa ngôn ngữ. |
| Vì sao 4 kênh mà không theo 6 phòng ban? | 4 kênh là nhãn có dữ liệu để học. Kênh → phòng ban là bảng cấu hình (`routing.json`), đổi được mà không train lại. |
| Vì sao mục tiêu F1 là 0,915 chứ không phải 0,85 như gợi ý của đề? | Nhóm đo baseline thật được 0,915, nên đặt mục tiêu không thấp hơn baseline. |
| Chỉ tự động 86% thì 14% còn lại ai lo? | Phần lớn vẫn được gửi kèm cờ "chưa chắc"; chỉ ~1% bắt buộc người duyệt. Ngân sách duyệt ~30 phút/ngày. |

---

### Phụ lục – Cách tái lập số liệu [đo thật]

| Hạng mục | Thiết lập |
|---|---|
| Dữ liệu | `data/raw/ag_news/{train,test}.parquet` (cột `text`, `label`: 0 = World, 1 = Sports, 2 = Business, 3 = Sci/Tech) |
| Làm sạch | Giải mã `#NN;` và HTML entity; bỏ `\`, thẻ HTML; bỏ cụm "(Nguồn) Nguồn -" |
| Baseline ML | `TfidfVectorizer(ngram_range=(1,2), min_df=2, sublinear_tf=True)` + `LogisticRegression(C=4, max_iter=1000)`, huấn luyện trên toàn bộ train, đánh giá trên test |
| Baseline luật | Trích tên nguồn trong ngoặc; mỗi nguồn có ≥ 20 mẫu train được gán nhãn đa số; áp dụng lên test |
| Độ phủ – độ chính xác | Sắp tin test theo xác suất lớn nhất giảm dần; tính accuracy trên top-k% |

*Code tương ứng trong repo: làm sạch ở `src/classops/data/clean.py`, đánh giá và đường coverage ở `src/classops/evaluate.py`. Số liệu của model cuối cùng nằm trong `reports/metrics.json`.*
