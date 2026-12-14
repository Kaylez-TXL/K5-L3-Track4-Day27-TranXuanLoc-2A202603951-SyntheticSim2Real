# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603951
- **Họ và tên:** Trần Xuân Lộc
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall đêm mưa sẽ tăng giả tạo vì các khung gần nhau của cùng một cảnh có đặc trưng tương tự và có thể nằm ở cả train và val. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa có thể tăng nhẹ nhờ thêm mẫu ca hiếm, nhưng nhiễu nhãn và lệch miền làm mức tăng kém ổn định. Recall ban ngày có thể giảm nhẹ do thay đổi phân bố huấn luyện. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. 360 lượt huấn luyện chỉ dựa trên 24 khung gốc. Trong nhóm này, 24 trọng số bằng nhau cho Kish ESS bằng 24. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Targeted DR sẽ cho Recall đêm mưa cao hơn vì mô phỏng mức rớt tín hiệu và thang đo quan sát được. Nhiễu quá rộng có thể xoá tín hiệu phân biệt lớp. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | Tôi dự đoán F1 ban ngày giảm sớm hơn Recall ban ngày do báo động giả làm giảm Precision, đặc biệt khi α = 0,85. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Chia đúng theo cảnh cho Recall ban ngày **96,67%**, Recall đêm mưa **60,00%** và macro Recall **89,17%**. Chia sai theo khung cho Recall đêm mưa **68,18%**, cao hơn **8,18 điểm phần trăm**.
- Trong bản chia theo cảnh, ban ngày chiếm 360/612 khung kiểm định. Các lát cắt dễ có nhiều ca dương tính hơn và đẩy Recall tổng lên **90,20%**, dù v1 bỏ sót 24/60 ca dương tính đêm mưa. Bản chia theo khung có 216 cảnh xuất hiện ở cả train và val. Toàn bộ 432 khung val có cảnh trùng, nên mô hình có thể tận dụng đặc trưng nền gần như lặp lại giữa các khung. Bản chia theo cảnh và mặt nạ do `group_scene_split` tạo đều có 0 cảnh trùng. Xem [biểu đồ CP1](../results/fig_cp1_slices.png).

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 | Kho dữ liệu sinh cho đêm mưa. |
| Lọc thiếu vật, lệch hộp và vật ma | Loại 73, 73 và 75. Còn 419. | Cổng giữ đúng 40 mẫu sạch trong 60 mẫu kiểm tay. Clean precision và dirty rejection recall đều 100%. |
| Khử rò rỉ kiểm định và gần trùng | Loại 27 rò rỉ và 85 gần trùng. Còn 307. | Loại rò rỉ trước khi khử trùng nội bộ ở ngưỡng cosine 0,95. |
| Chọn theo ngân sách CP3 | 140 | Chọn mẫu có xác suất v1 gần 0,5 và cấp hạn mức tối thiểu cho mỗi lớp. CP5 dùng toàn bộ 307 mẫu đã khử trùng theo luồng chính. |
| Kish ESS khi oversample ×15 | 215,27 | Tổng lượt danh nghĩa là 852. Nếu 852 mẫu có trọng số đều thì Kish ESS là 852. |

Gói MSHV thực tế có 12 khung đêm mưa và 672 khung khác trong tập huấn luyện. Khi lặp ×15, nhóm hiếm đóng góp 180 lượt và chỉ có 12 khung gốc. Bình phương trọng số khiến 12 khung này đóng góp `12 × 225 = 2700` vào mẫu số ESS. Trong phép đối chứng CP5 cùng tổng ngân sách, oversample đạt Recall đêm mưa 75,00% và F1 ban ngày 95,00%.

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

Log đêm mưa chưa gán nhãn cho `dropout_p` **26,38%** và khoảng cách L2 giữa các vector trung bình từng kênh **9,0253**. Bước làm sạch giữ 407/420 mẫu sim sau khi loại 9 hàng có NaN/Inf và 4 hàng có gai vượt ngưỡng.

| Cấu hình | Recall đêm mưa | Recall ban ngày | F1 ban ngày |
|---|---:|---:|---:|
| `real_only` | 60,00% | 96,67% | 96,67% |
| `raw_sim` | 53,33% | 53,89% | 61,39% |
| `wide_dr` | 70,00% | 98,33% | 98,61% |
| `targeted_dr` | 96,67% | 95,56% | 95,56% |

`raw_sim` có độ lệch tâm và thang đo theo kênh, đồng thời thiếu rớt tín hiệu như khi gặp mưa thật. Khi đơn vị và độ phân tán của dữ liệu mô phỏng chi phối hệ số học được, tín hiệu trên khung thật đi qua biên quyết định khác với lúc huấn luyện. `wide_dr` đã căn chỉnh miền, nhưng dropout 78% và jitter 340% làm mất hoặc nhiễu các kênh mang tín hiệu phân lớp. Targeted DR căn chỉnh theo thống kê của các giá trị còn tín hiệu rồi mô phỏng dropout 26,38%, tăng Recall đêm mưa **43,33 điểm phần trăm** so với `raw_sim` và **26,67 điểm** so với `wide_dr`.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

Chọn **α* = 0,30**. Hai tỷ lệ 0,30 và 0,45 cùng đạt Recall đêm mưa 96,67%, nên quy tắc ưu tiên tỷ lệ nhỏ hơn. Các tỷ lệ 0,65 và 0,85 đều bị loại vì F1 và Recall ban ngày thấp hơn sàn **92,67%**. F1 ở hai mức đó lần lượt là 91,97% và 84,51%. Kết hợp cả hai chỉ số giúp phát hiện cả bỏ sót và tăng báo động giả. Ngưỡng quyết định được chọn là **0,50**, FPR ban ngày **4,44%** (8/180 mẫu âm), ECE **0,051234** và F1 đêm mưa **97,48%**.

| Cấu hình, cùng tổng trọng số 684 | Recall đêm mưa | Precision ban ngày | Recall ban ngày | F1 ban ngày |
|---|---:|---:|---:|---:|
| `v1` (α = 0) | 60,00% | 96,67% | 96,67% | 96,67% |
| Trộn gen chưa lọc và sim chưa thích nghi (α = 0,30) | 51,67% | 79,17% | 73,89% | 76,44% |
| `det-v2`, đã lọc và Targeted DR (α = 0,30) | 96,67% | 95,60% | 96,67% | 96,13% |

Đường `corrupted_synth_test_recall` đánh giá 240 mẫu từ chính kho tổng hợp đã dùng để huấn luyện cùng 60 mẫu thật. Giá trị cao nhất là **96,08% tại α = 0,45**, trong khi Recall đêm mưa thật ở mức đó bằng α = 0,30 và F1 ban ngày thấp hơn (95,00% so với 96,13%). Kiểm tra trên mẫu đã góp vào huấn luyện ưu tiên khả năng dự đoán trong kho sinh. Quyết định phát hành cần tập thật theo cảnh và phải tính cả rủi ro ban ngày.

| Lỗi | Vị trí | Hậu quả |
|---|---|---|
| B1 | `audit.optimism_gap` | Phép trừ ngược làm mức thổi phồng mang dấu âm. |
| B2 | `label_trust.box_area` | Kích thước đảo cho diện tích âm, hoặc dương giả nếu đảo cả hai trục, làm sai kiểm tra hộp hợp lệ và IoU. |
| B3 | `sim_adapt.channel_mean_std` | Dùng chung một mean/std che mất lệch tâm và thang đo riêng của từng kênh. |
| B4 | `mixing.expected_calibration_error` | Trung bình đều theo bin khiến bin thưa có ảnh hưởng ngang bin đông, làm sai ECE. |

Thử thách mở `build_v2_recipe` cân bằng lớp trong từng nguồn với trọng số giới hạn, thử tỷ trọng gen/sim và tổng tỷ lệ tổng hợp, rồi chọn điểm vận hành bằng tập val thật. Mỗi mẫu sim được thích nghi qua ba lần lấy nhiễu với tổng trọng số sim cố định. Hiệu chuẩn dùng ánh xạ logit affine có co về cấu hình ban đầu. Điểm thử công khai của thử thách là **14,71/15** trên P1/P2. P1 có F1 đêm mưa khoảng 0,92, F1 ban ngày khoảng 0,97 và ECE 0,025. P2 lần lượt khoảng 0,93, 0,97 và 0,027. Các kết quả này dùng val để xem trước. Điểm trên test độc lập E1–E5 chưa xác nhận.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

1. **Đúng.** Recall đêm mưa tăng 8,18 điểm phần trăm trong bản chia theo khung, nơi toàn bộ val thuộc cảnh từng xuất hiện ở train.
2. **Lệch về chiều và mức thay đổi.** Với đối chứng trộn gen chưa lọc và sim chưa thích nghi, Recall đêm mưa giảm 8,33 điểm và Recall ban ngày giảm 22,78 điểm. Đối chứng gộp hai nguồn nên số đo phản ánh cả nhiễu nhãn lẫn lệch miền.
3. **Đúng.** 852 lượt từ 684 khung thật chỉ có Kish ESS 215,27 dưới trọng số ×15, phù hợp với cơ chế lặp cùng thông tin.
4. **Đúng.** Targeted DR đạt 96,67% Recall đêm mưa so với 70,00% của Wide DR. Wide DR giữ Recall ban ngày cao hơn 2,78 điểm, cho thấy lợi ích chính của Targeted DR nằm ở lát cắt mục tiêu.
5. **Đúng về cảnh báo, lệch về cơ chế chi phối tại α = 0,85.** Tại α = 0,30, F1 đã giảm nhẹ trong khi Recall ban ngày giữ nguyên. Ở α = 0,85, cả hai cùng giảm. Recall mất 13,33 điểm và Precision mất 10,95 điểm, nên bỏ sót cũng là nguyên nhân lớn.

Buổi 13 có thể lấy trọng số, bias và ngưỡng từ [gói bàn giao](../results/candidate_v2.json) để phát lại cùng một tập log của các cảnh mới cho v1 và v2. Đo Recall/F1 đêm mưa, F1/Recall và FPR ban ngày, kèm khoảng tin cậy lấy mẫu lại theo cảnh. Sau đó chạy mô phỏng vòng kín trên các ca rớt cảm biến và tình huống người đi bộ, xe đạp cắt ngang để đo bỏ sót và phanh giả. Áp dụng cổng đã định trước cho cả mức cải thiện ca hiếm và mức suy giảm nhóm bảo vệ trước khi phát hành.
