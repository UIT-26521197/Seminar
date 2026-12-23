# BÀI TOÁN: PHÂN LOẠI CHIM CÁNH CỤT VỚI K-NEAREST NEIGHBORS (KNN)
**Mã bài toán**: `penguin_knn`

---

## 1. Tổng quan bài toán
Bài toán yêu cầu thí sinh xây dựng mô hình **K-Nearest Neighbors (KNN)** để phân loại chính xác 3 loài chim cánh cụt (*Adelie, Chinstrap, Gentoo*).

- **Tập huấn luyện (`data/train.csv`)**: Gồm **2,059 mẫu** (kết hợp 344 mẫu từ bộ Palmer Penguins gốc và 1,715 mẫu từ bộ dữ liệu mở rộng Palmer Penguins Extended trên Kaggle), có đầy đủ nhãn `species`.
- **Tập kiểm tra (`data/test.csv`)**: Gồm **1,715 mẫu** thử thách từ Kaggle (`samybaladram/palmers-penguin-dataset-extended`), được chọn lọc giữ đúng tỷ lệ phân phối loài chuẩn (Adelie 45.48%, Gentoo 36.38%, Chinstrap 18.13%) và chứa các trường hợp gần ranh giới quyết định (decision boundary), không chứa cột nhãn `species`.

---

## 2. Quy cách nộp bài & Yêu cầu của Máy chấm

1. **BẮT BUỘC NỘP FILE JUPYTER NOTEBOOK (`.ipynb`)**:
   - Thí sinh nộp file `submission.zip` chứa file notebook `.ipynb` của bài làm và file dự đoán `predictions.csv` (hoặc nộp trực tiếp file `.ipynb`).
   - Máy chấm sẽ tự động kiểm tra cấu trúc mã nguồn trong notebook:
     * **Bắt buộc**: Phải sử dụng đúng mô hình **K-Nearest Neighbors (KNeighborsClassifier)**. Nếu không tìm thấy mã nguồn của mô hình tương ứng, máy chấm sẽ chấm **0.0 điểm**.
     * **Nghiêm cấm**: Không được để nguyên khối `raise NotImplementedError`. Thí sinh phải hoàn thành phần code huấn luyện trước khi nộp.
2. **File dự đoán (`predictions.csv`)**:
   - Gồm 1,716 dòng (1 dòng tiêu đề `id,species` và 1,715 dòng dự đoán tương ứng với tập test):
   ```csv
   id,species
   test_0000,Adelie
   test_0001,Gentoo
   test_0002,Chinstrap
   ...
   ```

---

## 3. Thang điểm (100.0 điểm)
Điểm số được tính tỷ lệ thuận theo độ chính xác (Accuracy) trên 1,715 mẫu kiểm tra:
$$\text{Điểm} = 100.0 \times \text{Accuracy}$$
