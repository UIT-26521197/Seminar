# Regularization — notebook xuất CSV

1. Cài `numpy pandas matplotlib scikit-learn` trên máy của bạn.
2. Mở exercise.ipynb cạnh notebook_export.py và dữ liệu đi kèm.
3. Hoàn thiện các phần `# YOUR CODE HERE`. Giữ `SEED = 42` và các thiết lập đã cho.
4. Chạy notebook từ đầu đến cuối. Ô cuối tự tạo submission.csv và submission.zip.
5. Chọn Output Only trên UITAIC, nộp **submission.zip chứa đúng submission.csv ở gốc ZIP**. Không nộp code Python, notebook hoặc package.zip.

## Kết quả cần xuất

- `predict`: dự đoán train/validation của mô hình ban đầu, sau L1 và sau L2.
- `mse`: MSE train/validation của cả ba mô hình (không có hệ số 1/2).
- `l1`, `l2`: độ lớn regularization của cả ba bộ trọng số, bỏ w0.
- `compute_gradient_l1`, `compute_gradient_l2`: gradient trên training, tại w_overfit, với lambda=0 và 0.01; gradient[0]=0.
- `fit_l1`, `fit_l2`: trọng số cuối với lambda=0.01, learning rate=0.4, epochs=6000, khởi tạo w_overfit.copy(), giữ w0 cố định.

Giữ nguyên các mảng dữ liệu và w_overfit trong notebook. L1 chọn sign(0)=0. Không đổi learning rate, epochs hoặc lambda để tối ưu loss; bài chấm kết quả đúng của quy trình đã quy định.

`submission_schema.csv` liệt kê toàn bộ id và nhóm kết quả. `sample_submission.csv` chỉ minh họa định dạng, các số 0 không phải đáp án. Code xuất file đã được cung cấp trong ô cuối và notebook_export.py; không sửa tên id hoặc thứ tự dữ liệu thí nghiệm.

## Chấm điểm

Grader đọc CSV và so với ground_truth.csv; không chạy code sinh viên. Chấp nhận khi |actual-expected| <= max(1e-7, 1e-5 * max(|actual|, |expected|)). Mỗi nhóm nhận trọn điểm nếu mọi giá trị của nhóm có đủ và đúng; sai/thiếu một giá trị thì nhóm đó 0 điểm, nhóm khác vẫn được chấm.

- `mse`: 10 điểm
- `l1`: 10 điểm
- `l2`: 10 điểm
- `predict`: 10 điểm
- `compute_gradient_l1`: 15 điểm
- `compute_gradient_l2`: 15 điểm
- `fit_l1`: 15 điểm
- `fit_l2`: 15 điểm

CSV phải có đúng hai cột id,value, UTF-8. Thứ tự dòng không ảnh hưởng kết quả. ID trùng, ID lạ, số không hợp lệ, NaN/Inf làm bài nộp không hợp lệ. Cờ diverged xuất 0 hoặc 1. ZIP không mật khẩu, chứa đúng một file submission.csv; giới hạn ZIP và CSV đều 4 MiB.

Đây là đánh giá kết quả thực hành, không xác minh sinh viên tự cài đặt thuật toán. Giữ notebook đã làm để giảng viên xem khi cần.
