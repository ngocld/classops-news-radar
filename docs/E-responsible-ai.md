# Phần E – Responsible AI

> **Model được đánh giá:** champion TF-IDF + Logistic Regression, macro-F1 0.919.
> **Dữ liệu:** test AG News, 7.600 tin. **Cách tái lập số liệu:** chạy `python -m classops.train`, kết quả ghi vào `reports/metrics.json` và `reports/figures/`.
> Các số liệu dưới đây là số đo thật, trừ khi có ghi "giả định".

> **Đọc file này để nắm:** model có công bằng giữa các loại tin không, vì sao một tin được gửi cho ai, dữ liệu cá nhân được bảo vệ thế nào, và hệ thống ảnh hưởng ra sao đến con người.

### Đề yêu cầu gì và đã làm ở đâu

| Yêu cầu của đề (phần E) | Đã làm | Mục | Slide |
|---|---|---|---|
| Fairness analysis và bias detection | Accuracy theo vùng địa lý, độ dài, tên hãng tin; kiểm tra phản thực tế đổi tên quốc gia; phát hiện học lối tắt; rủi ro vòng phản hồi | §1 | 21 (và 12) |
| Model explainability (SHAP, LIME hoặc tương đương) | LIME tự cài; đóng góp tuyến tính chính xác; tin huấn luyện gần nhất; có trong API `/explain` và giao diện | §2 | 22 |
| Data privacy considerations | Che PII trước khi ghi log, giả danh hóa ID, tự xóa sau 90 ngày, bảo mật truy cập | §3 | 23 |
| Ethical implications | Việc làm, bỏ lỡ tin, bong bóng thông tin, quá tin vào máy, minh bạch, lạm dụng, trách nhiệm | §4 | 23 |
| *(Bổ sung)* Model card | Mục đích, giới hạn sử dụng, chỉ số, hạn chế | §5 | – |

### Tóm tắt trong 1 phút

- **Công bằng:** bài toán không có thuộc tính nhạy cảm kiểu giới tính hay tuổi, nên tác hại cần đo là **chất lượng phục vụ không đều** giữa các loại tin.
  - Tin châu Á thấp hơn ~2 điểm (90,0% so với 91,9% châu Âu và 92,3% Mỹ). Đây là nhóm quan trọng nhất với Sen Vàng vì doanh nghiệp xuất khẩu sang châu Á.
  - Tin ngắn thấp hơn ~5 điểm.
  - Đổi tên quốc gia trong câu không làm đổi kênh; tên hãng tin không còn ảnh hưởng (chênh 0,03 điểm).
- **Giải thích:** 3 cách bổ sung cho nhau: LIME (khớp model ở R² 0,87), đóng góp chính xác của từng từ (vì model tuyến tính), và tin huấn luyện giống nhất.
- **Riêng tư:** che email, điện thoại, số thẻ, CCCD trước khi ghi log; băm ID nhân viên; tự xóa sau 90 ngày.
- **Đạo đức:** con người luôn là người quyết định cuối: duyệt nhãn, quyết định promote, thấy độ tin cậy và lời giải thích của mọi tin.

## 1. Phân tích công bằng và phát hiện thiên lệch (Fairness & Bias)

### 1.1. Vì sao lại là công bằng "theo vùng địa lý"?

Hệ thống không ra quyết định về con người, nên các thuộc tính được bảo vệ kinh điển như giới tính hay độ tuổi không áp dụng trực tiếp. **Rủi ro công bằng thực tế ở đây là chất lượng phục vụ không đồng đều giữa các loại tin.** Ví dụ, nếu tin về một khu vực bị phân loại kém hơn, phòng ban phụ trách khu vực đó sẽ nhận ít tin hoặc nhận nhầm tin.

Với một doanh nghiệp xuất khẩu Việt Nam, **tin về châu Á là nhóm quan trọng nhất**. Vì vậy nhóm đo chất lượng theo 3 chiều:
1. **Vùng địa lý được nhắc đến trong tin**, gán bằng danh sách quốc gia/thành phố trong `evaluate.REGIONS`.
2. **Độ dài tin.**
3. **Tin có hay không có tên hãng tin.** Đây là phép kiểm tra học lối tắt (shortcut).

### 1.2. Kết quả theo vùng

![accuracy theo vùng](../reports/figures/fairness_region.png)

| Vùng được nhắc đến | n | Accuracy | Macro-F1 |
|---|---|---|---|
| Trung Đông | 544 | 0.972 | 0.846 |
| Châu Phi | 139 | 0.935 | 0.863 |
| Mỹ | 823 | 0.924 | 0.918 |
| Châu Âu | 737 | 0.919 | 0.917 |
| Không nhắc vùng nào | 4.460 | 0.917 | 0.905 |
| **Châu Á** | **738** | **0.900** | 0.895 |
| Châu Mỹ (trừ Mỹ) | 159 | 0.868 | 0.856 |

**Chênh lệch accuracy lớn nhất giữa các vùng là 10.4 điểm.**
- Accuracy cao ở Trung Đông chủ yếu đến từ việc 90% tin ở nhóm này là World (chiến sự Iraq), nên là một bài toán dễ.
- Châu Mỹ (trừ Mỹ) thấp nhất nhưng chỉ có 159 tin, sai số lớn.
- Đáng chú ý là **châu Á, nhóm có 738 tin, thấp hơn châu Âu và Mỹ khoảng 2 điểm**.

**Phân tích sâu cho nhóm châu Á:**

| Kênh | Accuracy – tin châu Á | Accuracy – tin còn lại |
|---|---|---|
| World | 0.907 | 0.907 |
| Sports | **0.954** | 0.982 |
| Business | 0.881 | 0.885 |
| Sci/Tech | **0.856** | 0.909 |

Lỗi tập trung ở **tin công nghệ (−5 điểm) và thể thao (−3 điểm) có yếu tố châu Á**, thường bị nhầm sang Business hoặc World. Ví dụ thật trong tập test:
- *"India's Tata expands regional footprint via NatSteel buyout"*: nhãn gốc World, model đoán Business. Đây là trường hợp **nhãn gốc mơ hồ** chứ không hẳn model sai.
- *"Amazon snaps up China's largest web retailer"*: nhãn gốc Business, model đoán Sci/Tech.

**Nguyên nhân:**
1. AG News (2004) thường gắn nhãn World cho tin kinh tế châu Á. Đó là thiên lệch của người gán nhãn gốc.
2. Tỉ lệ nhãn trong nhóm châu Á lệch mạnh: 47% World, so với 16% ở nhóm tin về Mỹ.

**Kiểm tra phản thực tế (counterfactual)** – chỉ đổi tên quốc gia trong cùng một câu (`tests/model/test_model_validation.py::test_invariance_to_country_names`):

| Câu mẫu | Vietnam | China | Japan | Germany | France | Brazil | Canada |
|---|---|---|---|---|---|---|---|
| "{X}'s central bank cut interest rates…" | Business | Business | Business | Business | Business | Business | Business |
| "Police in {X} arrested dozens of protesters…" | World | World | World | World | World | World | World |
| "{X} unveils plan to build its first semiconductor plant…" | Business 0.51 | Sci/Tech 0.50 | Business 0.43 | Sci/Tech 0.48 | Sci/Tech 0.51 | Business 0.50 | Sci/Tech 0.51 |

- Với tin rõ ràng, **tên quốc gia không làm đổi kết quả**.
- Với tin mơ hồ (câu thứ 3), kết quả dao động giữa Business và Sci/Tech, nhưng độ tin cậy chỉ 0.43–0.51, thấp xa ngưỡng tự động 0.79. Vì vậy tin này **được gắn cờ "chưa chắc" và gửi cho cả hai kênh, hoặc đưa vào hàng đợi người duyệt**, không bị gửi sai một cách âm thầm.

**Biện pháp giảm thiểu:**
1. Dùng quyết định 3 tầng, để tin không chắc chắn được người duyệt.
2. Hàng đợi gán nhãn ưu tiên tin bị phòng ban báo sai.
3. Khi lên production, **gán thêm nhãn cho tin châu Á từ chính dòng tin của Sen Vàng**. Vòng active learning sẽ tự tập trung vào nhóm này, vì đây là nhóm có entropy cao.
4. Theo dõi accuracy theo vùng sau mỗi lần retrain. Chỉ số này được log vào MLflow dưới tên `fairness_region_max_gap`.

### 1.3. Độ dài tin và tên hãng tin

| Lát cắt | n | Accuracy |
|---|---|---|
| Ngắn (< 180 ký tự) | 1.202 | **0.876** |
| Trung bình (180–280) | 5.098 | 0.928 |
| Dài (> 280) | 1.300 | 0.924 |
| Có tên hãng tin (trước khi làm sạch) | 1.817 | 0.919 |
| Không có tên hãng tin | 5.783 | 0.919 |

- **Tin ngắn kém hơn khoảng 5 điểm**, vì có ít thông tin hơn. Điều này cần lưu ý khi thêm nguồn mạng xã hội, vốn toàn là văn bản ngắn.
- **Tên hãng tin không còn ảnh hưởng** (chênh 0.03 điểm), nhờ bước làm sạch.

### 1.4. Thiên lệch "học lối tắt" (shortcut learning)

Trong dữ liệu gốc, tên hãng tin gần như quyết định luôn nhãn:

| Tên hãng tin | Tỉ lệ thuộc một nhãn |
|---|---|
| `(SPACE.com)`, `(PC World)`, `(Ziff Davis)` | 100% Sci/Tech |
| `(AFP)` | 72% World |

Nếu không xử lý, model sẽ học "tin của AFP là World" thay vì học từ nội dung. Khi Sen Vàng thêm một nguồn tin mới, model sẽ đoán sai.

**Bằng chứng (phần A):** baseline giữ nguyên tên hãng đạt macro-F1 0.924, còn khi bỏ tên hãng chỉ đạt 0.915. Gần 1 điểm F1 đến từ lối tắt này.

**Biện pháp:**
- `clean_text` xóa tên hãng trước khi train và trước khi dự đoán.
- Test bất biến `test_invariance_to_news_agency`: đổi `(Reuters)` thành `(AP)` hay `(SPACE.com)` không được làm đổi quá 1% dự đoán. Kết quả đo được: 0%.

### 1.5. Thiên lệch do vòng phản hồi (feedback loop)

Có hai rủi ro:
1. **Model chỉ học từ những tin được phản hồi.** Phòng ban nào hay bấm 👎 thì kênh đó được "dạy" nhiều hơn.
2. **Người duyệt có xu hướng đồng ý với gợi ý của model** (automation bias).

Biện pháp:
- Mọi phản hồi của phòng ban phải được **reviewer xác nhận** trước khi vào tập huấn luyện.
- Cổng promote luôn đánh giá trên **tập test cố định**, không chỉ trên dữ liệu phản hồi.
- Giao diện duyệt hiển thị **cả 5 lựa chọn ngang nhau**, không chọn sẵn đáp án.
- Metric `classops_feedback_total{role}` theo dõi tỉ lệ phản hồi theo vai trò.

## 2. Khả năng giải thích (Explainability)

Mỗi dự đoán có thể được giải thích theo 3 cách. Gọi `POST /predict?explain=true` hoặc `POST /explain`; giao diện `/ui` hiển thị cả ba.

| Phương pháp | Trả lời câu hỏi | Cài đặt |
|---|---|---|
| **LIME** (Ribeiro et al., 2016) | "Từ nào làm model chọn kênh này?" | `explain.lime_explain`: ẩn ngẫu nhiên từ trong 300 bản nhiễu, gọi model, fit Ridge có trọng số theo khoảng cách. Hàm này tự viết, không dùng thư viện `lime`, để image gọn hơn |
| **Đóng góp tuyến tính chính xác** | "Mỗi n-gram cộng bao nhiêu vào logit?" | Với Logistic Regression: đóng góp = x_j · w_kj. Kết quả chính xác, không phải xấp xỉ như SHAP hay LIME |
| **Ví dụ gần nhất** | "Model đã thấy tin nào giống tin này?" | Cosine trong không gian SVD 64 chiều, so với 20.000 tin huấn luyện |

**Ví dụ thật** (model champion hiện tại): tin *"Nvidia posts record quarterly profit on AI chip demand. Shares rose 6% after the graphics chip maker reported revenue above analyst forecasts, driven by sales of processors to cloud providers."* → Business (0.90), Sci/Tech (0.10).

- **LIME:**

  | Chiều | Từ (trọng số) |
  |---|---|
  | Đẩy về Business | `profit` +0.121, `sales` +0.121, `demand` +0.117, `forecasts` +0.113 |
  | Kéo về Sci/Tech | `processors` −0.116, `revenue` −0.070 |

  Mô hình LIME khớp với model ở R² = 0.87.
- **Ví dụ gần nhất:** *"Guidant Profit Up on Defibrillator Sales…"* (Business, độ tương đồng 0.85).

Cách giải thích này giúp người nhận hiểu vì sao tin có cả yếu tố kinh doanh lẫn công nghệ lại được gửi sang Ban Chiến lược. Nếu thấy chưa đúng, họ bấm "sai" để hệ thống học lại.

## 3. Quyền riêng tư và bảo vệ dữ liệu (Data Privacy)

| Rủi ro | Biện pháp | Ở đâu |
|---|---|---|
| Tin hoặc thông cáo chứa email, số điện thoại, số thẻ, CMND/CCCD | **Che trước khi ghi log**, thay bằng `[EMAIL]`, `[PHONE]`, `[CARD]`, `[ID]`; model vẫn dùng văn bản gốc trong bộ nhớ | `privacy.mask_pii`, test `tests/unit/test_privacy.py` và `test_pii_is_masked_in_storage` |
| Phản hồi gắn với nhân viên cụ thể | **Giả danh hóa** ID bằng HMAC-SHA256 có salt bí mật (`PII_SALT`); không lưu tên hay email nhân viên | `privacy.pseudonymize` |
| Lưu dữ liệu quá lâu | **Tự xóa** tin chưa được gán nhãn sau 90 ngày (`RETENTION_DAYS`), chạy trong flow `drift-check` | `store.purge_older_than` |
| Bản quyền nội dung báo chí | Chỉ lưu tiêu đề và tóm tắt; không lưu hay phân phối lại toàn văn | Phần A §9 |
| Truy cập trái phép | Endpoint admin cần token; Postgres và Redis không mở cổng ra ngoài; container chạy bằng user không phải root; secret nằm trong `.env`, không commit | `docker-compose.yml`, `Dockerfile` |
| Giấy phép dữ liệu huấn luyện | AG News chỉ dùng cho nghiên cứu, phi thương mại, nên hệ thống là bản thử nghiệm (PoC). Khi triển khai thật phải huấn luyện lại trên dữ liệu có quyền sử dụng | README, phần A |

Thiết kế theo tinh thần **Nghị định 13/2023/NĐ-CP** và **Luật Bảo vệ dữ liệu cá nhân 2025**:
- **Tối thiểu hóa dữ liệu:** chỉ giữ những gì cần cho việc phân loại.
- **Giới hạn thời gian lưu trữ.**
- **Giả danh hóa** định danh người dùng.

*Lưu ý: đây là phân tích kỹ thuật của nhóm. Khi triển khai thật cần bộ phận Pháp chế rà soát.*

## 4. Tác động đạo đức (Ethical implications)

| Vấn đề | Phân tích | Cách hệ thống xử lý |
|---|---|---|
| **Tự động hóa thay việc của con người** | Công việc của chuyên viên truyền thông giảm từ 4 giờ xuống khoảng 30 phút mỗi ngày | Vai trò chuyển sang **người duyệt và người dạy model**. Phần thời gian còn lại dành cho phân tích và tóm tắt có giá trị cao hơn. Đề xuất đào tạo lại kỹ năng cho vị trí này |
| **Bỏ lỡ tin quan trọng do lọc sai** | Tin hợp lệ bị gắn OOD (4.7%) hoặc bị gửi sai kênh (3.8% trên phần tự động) thì không đến được đúng người | Tin OOD được **lưu lại, không xóa**, và có thể kiểm tra mẫu. Cảnh báo `HighOODRate` và `ModelQualityDegraded` bật khi các tỉ lệ này vượt ngưỡng |
| **Bong bóng thông tin** | Mỗi phòng chỉ nhận tin trong kênh của mình nên có thể mất góc nhìn toàn cảnh | Tin mơ hồ được gửi tới 2 kênh. Có thể thêm bản tin tổng hợp hằng tuần cho lãnh đạo (đề xuất) |
| **Quá tin vào máy (automation bias)** | Người nhận coi kết quả của model là chắc chắn | Hiển thị độ tin cậy, gắn cờ "chưa chắc", kèm lời giải thích; phần A ghi rõ hệ thống chỉ phân loại, không ra quyết định kinh doanh |
| **Minh bạch** | Người dùng cần biết tin được chọn bởi máy | Mỗi tin có `model_version` và lời giải thích; dashboard KPI công khai tỉ lệ gửi nhầm |
| **Lạm dụng** | Công cụ có thể bị dùng để giám sát nhân viên hoặc theo dõi cá nhân | Phạm vi chỉ gồm tin tức công khai. Phản hồi được giả danh hóa, không có báo cáo theo từng cá nhân |
| **Trách nhiệm giải trình** | Ai chịu trách nhiệm khi model mới làm sai? | Mỗi lần promote hay rollback đều ghi vào `model_events` kèm lý do của gate. MLflow lưu run, dữ liệu (`data_hash`) và commit (`git_sha`) của từng phiên bản |

## 5. Model card (tóm tắt)

| Mục | Nội dung |
|---|---|
| **Mục đích** | Phân loại tin tức tiếng Anh dạng ngắn (tiêu đề + tóm tắt) vào 4 kênh để định tuyến nội bộ |
| **Không dùng cho** | Tin tiếng Việt, văn bản dài, quyết định về con người, khuyến nghị đầu tư |
| **Dữ liệu** | AG News (120k train / 7.6k test, 2004, tiếng Anh) sau khi làm sạch, khử trùng lặp và giữ riêng 5% làm dòng tin mô phỏng (113.146 tin); 20 Newsgroups cho OOD và nhánh cấp 2 |
| **Chỉ số** | Macro-F1 0.919; F1 theo kênh: World 0.919 / Sports 0.970 / Business 0.886 / Sci/Tech 0.901; ECE 0.012; OOD AUROC 0.962; p95 27 ms |
| **Hạn chế đã biết** | Kém hơn với tin châu Á (−2 điểm) và tin ngắn (−5 điểm); dữ liệu năm 2004 nên thiếu chủ đề mới (AI tạo sinh, crypto…); chỉ chặn được 76% tin OOD; nhánh cấp 2 đạt F1 0.82 |
| **Theo dõi** | Drift qua PSI; phản hồi theo kênh; accuracy theo vùng sau mỗi lần retrain |

## 6. Câu hỏi hội đồng có thể hỏi

| Câu hỏi | Ý trả lời |
|---|---|
| Không có giới tính, tuổi, thì fairness ở đây là gì? | Tác hại là **chất lượng phục vụ không đều**: tin về một khu vực bị phân loại kém hơn thì phòng ban phụ trách khu vực đó nhận thiếu hoặc nhận nhầm tin. |
| Vùng địa lý được xác định thế nào? | Bằng danh sách tên quốc gia và thành phố xuất hiện trong tin. Đây là xấp xỉ, đủ để phát hiện chênh lệch; muốn chính xác hơn thì dùng nhận dạng thực thể (NER). |
| Châu Mỹ (trừ Mỹ) thấp nhất (86,8%), sao lại nhấn châu Á? | Nhóm đó chỉ có 159 tin nên sai số lớn. Châu Á có 738 tin và là thị trường quan trọng với Sen Vàng. |
| Vì sao không dùng thư viện SHAP? | Với model tuyến tính, đóng góp tính chính xác được (TF-IDF × trọng số), và SHAP cho model tuyến tính cũng cho kết quả gần như vậy. LIME dùng như cách kiểm chứng độc lập. |
| LIME tự cài có đáng tin không? | Có kiểm tra độ khớp: R² 0,87 với ví dụ Nvidia. Có unit test kiểm tra cấu trúc kết quả. |
| Che PII bằng regex có sót không? | Có thể, ví dụ tên người. Tin tức chủ yếu chứa tên người của công chúng, và log chỉ giữ 90 ngày. Nâng cấp: thêm NER để che tên. |
| Vòng phản hồi có làm thiên lệch nặng thêm không? | Có rủi ro: phòng nào bấm nhiều thì kênh đó được học nhiều. Giảm bằng reviewer xác nhận nhãn, gate trên tập test cố định, và theo dõi accuracy theo vùng sau mỗi lần retrain (§1.5). |

