# Feature Scaling — notebook xuất CSV

1. Cài `numpy pandas matplotlib scikit-learn` trên máy của bạn.
2. Mở exercise.ipynb cạnh notebook_export.py và dữ liệu đi kèm.
3. Hoàn thiện các phần `# YOUR CODE HERE`. Giữ `SEED = 42` và các thiết lập đã cho.
4. Chạy notebook từ đầu đến cuối. Ô cuối tự tạo submission.csv và submission.zip.
5. Chọn Output Only trên UITAIC, nộp **submission.zip chứa đúng submission.csv ở gốc ZIP**. Không nộp code Python, notebook hoặc package.zip.

## Kết quả cần xuất

- `predict`: dự đoán của mô hình đã scaling trên toàn bộ train và test.
- `compute_loss`: loss train/test tại w=0 và trọng số cuối, công thức MSE / 2.
- `compute_gradient`: gradient ban đầu của dữ liệu raw, normalized và gradient cuối của normalized.
- `gradient_descent`: weights, loss_history (gồm loss ban đầu), diverged của hai thí nghiệm raw/normalized.
- `fit_minmax`: train_min và train_ranges (cột hằng dùng range=1).
- `min_max_scaling`: 20 dòng đầu train/test sau scaling theo tham số train, chưa thêm bias.

Chỉ dùng sqft_living, bedrooms, bathrooms; y = price / 100000. Chia train/test 80/20 bằng train_test_split(random_state=42), giữ thứ tự dòng gốc. Learning rate 0.1, 2000 iterations, w ban đầu bằng 0. Dừng raw khi loss > 1e12 * max(1, initial_loss); không ép raw phải hội tụ. Không clip test vào [0,1].

`submission_schema.csv` liệt kê toàn bộ id và nhóm kết quả. `sample_submission.csv` chỉ minh họa định dạng, các số 0 không phải đáp án. Code xuất file đã được cung cấp trong ô cuối và notebook_export.py; không sửa tên id hoặc thứ tự dữ liệu thí nghiệm.

## Chấm điểm

Grader đọc CSV và so với ground_truth.csv; không chạy code sinh viên. Chấp nhận khi |actual-expected| <= max(1e-7, 1e-5 * max(|actual|, |expected|)). Mỗi nhóm nhận trọn điểm nếu mọi giá trị của nhóm có đủ và đúng; sai/thiếu một giá trị thì nhóm đó 0 điểm, nhóm khác vẫn được chấm.

- `predict`: 10 điểm
- `compute_loss`: 15 điểm
- `compute_gradient`: 20 điểm
- `gradient_descent`: 25 điểm
- `fit_minmax`: 15 điểm
- `min_max_scaling`: 15 điểm

CSV phải có đúng hai cột id,value, UTF-8. Thứ tự dòng không ảnh hưởng kết quả. ID trùng, ID lạ, số không hợp lệ, NaN/Inf làm bài nộp không hợp lệ. Cờ diverged xuất 0 hoặc 1. ZIP không mật khẩu, chứa đúng một file submission.csv; giới hạn ZIP và CSV đều 4 MiB.

Đây là đánh giá kết quả thực hành, không xác minh sinh viên tự cài đặt thuật toán. Giữ notebook đã làm để giảng viên xem khi cần.
