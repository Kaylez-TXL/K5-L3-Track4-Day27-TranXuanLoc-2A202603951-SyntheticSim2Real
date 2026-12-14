# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

Tôi dùng OpenAI Codex để gợi ý dự đoán ở CP0, hỗ trợ triển khai mã và chuẩn bị bản nháp báo cáo. Tôi đã đọc lại mã và kiểm tra kết quả sau khi chạy bài.

## 2. Kiểm chứng độc lập

Khi rà kết quả CP5, tôi chú ý cả Recall đêm mưa và tỷ lệ báo động giả ban ngày. Ứng viên phát hiện đúng 58/60 ca dương tính đêm mưa, tương ứng Recall 96,67%, và báo nhầm 8/180 ca âm tính ban ngày, tương ứng FPR 4,44%.

Kết quả ở α = 0,85 cũng cho tôi thấy dự đoán ban đầu về nhóm ban ngày chỉ đúng một phần. F1 giảm như dự đoán, nhưng Recall giảm mạnh hơn Precision. Tỷ lệ trộn quá cao vì vậy làm tăng cả bỏ sót lẫn báo động giả.
