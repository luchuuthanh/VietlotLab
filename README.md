# VietlotLab

## V2 · Kiểm định hồi cứu

Chỉ so sánh bộ **5, 7, 8 và 9 số**. Mỗi mô hình xếp hạng 9 số cho mỗi kỳ, sau đó lấy lần lượt 5, 7, 8 hoặc 9 số đầu. Các bộ lồng nhau, không thể coi là những thử nghiệm độc lập.

| Trò | Kỳ chấm | Số kỳ | Kỳ để riêng cho V2 |
|---|---|---:|---|
| Mega 6/45 | 101–1396 | 1.296 | 1397–1596 |
| Power 6/55 | 101–1231 | 1.131 | 1232–1431 |
| Keno | 303088–304868 | 1.781 | 304869–305068 |

Dữ liệu [VietlotFast](https://github.com/LuongTanDat/VietlotFast/tree/6945ae4497f8eb57f57f266641ac981d8659ea8a/data/canonical) được cố định bằng phiên bản và SHA-256 trong train.py. Chưa xác minh độc lập từng kỳ với Vietlott. 100 kỳ đầu làm lịch sử. Các kỳ để riêng cho V2 có thể đã xuất hiện trong nghiên cứu khác.

XGBoost, Random Forest, LSTM và Transformer học lại sau mỗi 100 kỳ, tối đa 300 mẫu gần nhất. Đầu vào cập nhật từng kỳ. Markov đo chuyển trạng thái của từng số. Bayes làm trơn tần suất. Luật kết hợp dùng cặp số kỳ trước. Borda tổng hợp thứ hạng của 7 thuật toán với trọng số bằng nhau.

Nhật ký nằm ở nhánh [progress](https://github.com/luchuuthanh/VietlotLab/tree/progress/results/v2). Mỗi dòng có id kỳ, cutoff là kỳ cuối dùng để tính đặc trưng, fit_end là kỳ cuối huấn luyện cây và mạng, top theo đúng thứ tự summary.algorithms. hist[k][j][h] đếm số kỳ trùng đúng h số của mô hình j với bộ k số. Tỷ lệ đạt ngưỡng là số kỳ trùng từ ngưỡng trở lên chia cho số kỳ chấm. Chọn mô hình tốt nhất sau khi xem nhiều kết quả có thể gây thiên lệch. Kết quả không dự báo xác suất trúng thưởng.

## Kiểm tra lại

Dùng Python 3.12 và các phiên bản thư viện trong [quy trình chạy](.github/workflows/train.yml). Từ nhánh main trong thư mục mới, chạy

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python compare.py
python audit_v2.py
```

Mã kiểm tra đếm lại toàn bộ 96 bảng, thay kết quả mục tiêu và bỏ tương lai tại 4 mốc mỗi trò để kiểm tra thứ hạng không thay đổi. Sai khác số học có thể xảy ra giữa các CPU.

Supabase kiểm tra tiến độ mỗi 2 giờ. Khi đủ cả ba trò, lịch không gửi thêm lượt huấn luyện. V2 chưa tự thu thập kỳ quay mới.
