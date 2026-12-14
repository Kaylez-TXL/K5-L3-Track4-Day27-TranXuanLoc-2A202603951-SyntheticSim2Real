# Phần mở rộng · Lab Day 27

Hai thí nghiệm dùng gói MSHV `2A202603951`, tập kiểm định thật chia theo cảnh và tổng trọng số huấn luyện bằng 684. Chạy từ thư mục gốc của repo.

```powershell
uv run --locked python -m stretch.tune_trust
uv run --locked python -m stretch.hard_mining --plot stretch/fig_st2_mixing.png
```

## ST1 · Tự chọn ngưỡng Label Trust

Quét cả `min_iou` và `min_score` từ 0,10 đến 0,95 với bước 0,05 trên đúng 60 mẫu kiểm tay. Cổng vẫn yêu cầu 0 vật ma. Trong số các cấu hình có clean precision ≥ 98%, chọn cấu hình giữ nhiều mẫu kiểm tay nhất. Khi hoà, ưu tiên precision cao hơn rồi gần ngưỡng mặc định hơn.

| Chỉ số | Ngưỡng mặc định | Ngưỡng từ quét lưới |
|---|---:|---:|
| `min_iou` | 0,60 | 0,60 |
| `min_score` | 0,55 | 0,55 |
| Mẫu giữ trong tập kiểm tay | 40/60 | 40/60 |
| Clean precision | 100% | 100% |
| Mẫu gen giữ trước và sau khử trùng/rò rỉ | 419 → 307 | 419 → 307 |
| α* | 0,30 | 0,30 |
| Recall đêm mưa sau hiệu chuẩn | 96,67% | 96,67% |

Tập kiểm tay có 40 mẫu sạch và ngưỡng mặc định đã giữ đủ cả 40. Với chỉ 40 mẫu sạch, giữ thêm dù chỉ một mẫu bẩn cũng kéo precision xuống tối đa 40/41 ≈ 97,56%, thấp hơn yêu cầu. Quét lưới vì vậy xác nhận ngưỡng hiện tại trên tập kiểm tay, và Recall đêm mưa thay đổi **0,00 điểm phần trăm**. Precision báo ở đây được đo trên chính tập dùng để chọn ngưỡng.

## ST2 · Hard mining 50% và lấy mẫu ngẫu nhiên 50%

Kho sau xử lý có 307 mẫu gen và 407 mẫu sim đã áp Targeted DR. Với cùng một mô hình v1 chỉ học từ dữ liệu thật, hard mining giữ 357/714 mẫu có `|p − 0,5|` nhỏ nhất. Nhóm ngẫu nhiên cũng giữ 357 mẫu mỗi lượt, lấy không hoàn lại với 10 seed từ 0 đến 9. Hai nhóm dùng cùng lưới α của CP5 và cùng ngưỡng 0,50 khi đo đường cong. Cột ngẫu nhiên trình bày trung bình ± độ lệch chuẩn qua seed, theo đơn vị phần trăm.

| α | Recall đêm mưa, hard | Recall đêm mưa, ngẫu nhiên | F1 ban ngày, hard | F1 ban ngày, ngẫu nhiên |
|---:|---:|---:|---:|---:|
| 0,00 | 60,00 | 60,00 ± 0,00 | 96,67 | 96,67 ± 0,00 |
| 0,10 | 83,33 | 86,67 ± 1,49 | 96,65 | 96,93 ± 0,12 |
| 0,20 | 88,33 | 93,00 ± 0,67 | 96,07 | 96,50 ± 0,42 |
| 0,30 | 93,33 | 96,50 ± 0,50 | 96,63 | 95,85 ± 0,48 |
| 0,45 | 96,67 | 96,67 ± 0,00 | 95,53 | 94,49 ± 0,47 |
| 0,65 | 96,67 | 97,50 ± 0,83 | 94,08 | 92,02 ± 0,86 |
| 0,85 | 98,33 | 98,33 ± 0,00 | 88,76 | 84,33 ± 1,64 |

![Đường cong Recall đêm mưa và F1 ban ngày của hai cách lấy mẫu](../stretch/fig_st2_mixing.png)

Hard mining chọn **α* = 0,45**, đạt Recall 96,67% và F1 ban ngày 95,53%. Nhóm ngẫu nhiên chọn α = 0,30 ở 9/10 lượt và 0,45 ở lượt còn lại. Tại α = 0,30, hard mining giảm Recall 3,17 điểm so với trung bình ngẫu nhiên và tăng F1 ban ngày 0,78 điểm. Tại α = 0,45, hai cách đạt cùng Recall và hard mining giữ thêm 1,04 điểm F1 ban ngày. Độ bất định ở biên của v1 có thể gom cả mẫu khó hữu ích lẫn mẫu ít tín hiệu, phù hợp với việc hard mining cần α cao hơn để đạt cùng Recall trong gói này.
