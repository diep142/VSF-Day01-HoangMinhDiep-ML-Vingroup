# Data Processing & Machine Learning

> **Nội dung:** Các bước xử lý dữ liệu, xây dựng model, các thuật toán ML.
>
> **Mục lục:** Nội dung tổng thể (Phần A) → Các bước xử lý dữ liệu (Phần B) → Xây dựng model (Phần C) → Các thuật toán ML được chia theo 4 nhóm (Phần D).

---

## A. Nội dung tổng thể

Một dự án ML là một **vòng lặp**, có thể gom các bước thành 4 giai đoạn lớn:

```mermaid
flowchart LR
    subgraph G1["① Hiểu bài toán & dữ liệu"]
        A1[Business Understanding] --> A2[Data Collection] --> A3[Data Understanding]
    end
    subgraph G2["② Xử lý dữ liệu"]
        B1[Data Cleaning] --> B2[Data Splitting] --> B3[EDA] --> B4[Preprocessing &<br/>Feature Engineering]
    end
    subgraph G3["③ Xây dựng model"]
        C1[Training & Tuning] --> C2[Evaluation]
    end
    subgraph G4["④ Đưa vào thực tế"]
        D1[Deployment] --> D2[Monitoring]
    end
    G1 --> G2 --> G3 --> G4
    D2 -. dữ liệu thay đổi → huấn luyện lại .-> G2
```

| Giai đoạn | Câu hỏi trả lời | Đầu ra |
|---|---|---|
| ① Hiểu bài toán & dữ liệu | Cần dự đoán gì? Dùng dữ liệu nào? | Bài toán ML rõ ràng (input, output, loại bài toán, tiêu chí thành công) |
| ② Xử lý dữ liệu | Dữ liệu có sạch, có an toàn và sẵn sàng đưa vào sử dụng hay chưa? | Các tập Train / Validation / Test sạch, dạng số, có feature tốt |
| ③ Xây dựng model | Thuật toán nào dự đoán tốt nhất trên dữ liệu? | Model đã chọn + kết quả đánh giá |
| ④ Đưa vào thực tế | Model còn đúng theo thời gian không? | Model chạy thật, được theo dõi |

> **Nguyên tắc xuyên suốt:** Dữ liệu tốt quan trọng hơn thuật toán phức tạp. Trong thực tế, phần lớn thời gian dự án nằm ở giai đoạn ②.

**Giai đoạn ① là đầu vào của xử lý dữ liệu.** Ví dụ ngân hàng muốn giảm nợ xấu: input là chân dung khách hàng (thu nhập, dư nợ, lịch sử tín dụng), output là có vỡ nợ hay không → bài toán phân loại. Dữ liệu lấy từ database, file, API…; cần kiểm tra nguồn có tin cậy, có quyền dùng, có thông tin nhạy cảm không. Không phải bài toán nào cũng cần ML: đôi khi một truy vấn SQL hoặc bộ quy tắc nghiệp vụ là đủ.

**Giai đoạn ④ là đích đến sau khi có model.** Model được đưa vào chạy thật (qua API hoặc dự đoán theo lô) và phải được theo dõi, vì nó xuống cấp theo thời gian khi dữ liệu đầu vào thay đổi (Data Drift) hoặc quan hệ giữa input và output thay đổi (Concept Drift). Khi đó cần quay lại giai đoạn ② để huấn luyện lại.

---

## B. Các bước xử lý dữ liệu

Đầu vào là **dữ liệu thô**, đầu ra là **các tập Train / Validation / Test sạch, dạng số, có feature tốt** để đưa vào model.

```mermaid
flowchart LR
    R[Dữ liệu thô] --> B1[B1. Làm sạch cơ bản<br/><i>toàn bộ dữ liệu</i>] --> B2[B2. Chia dữ liệu] --> B3[B3. EDA<br/><i>chỉ Train</i>] --> B4[B4. Tiền xử lý & tạo đặc trưng<br/><i>fit Train → áp dụng cả 3 tập</i>] --> O[Dữ liệu sẵn sàng cho model]
```

> **Quy tắc chống rò rỉ dữ liệu (Data Leakage):** chỉ B1 làm trên toàn bộ dữ liệu. Từ B3 trở đi, mọi giá trị dùng để xử lý (mean, min/max, ngưỡng, danh mục…) chỉ **tính trên Train**, rồi **áp dụng nguyên giá trị đó** cho Validation/Test.

### B1. Làm sạch cơ bản · *toàn bộ dữ liệu*

| Vấn đề | Cách xử lý |
|---|---|
| **Trùng lặp** (Duplicate) | Xóa bản ghi trùng theo khóa định danh (ID) |
| **Sai định dạng** | Chuẩn hóa kiểu dữ liệu, đơn vị, ngày tháng |
| **Giá trị vô lý** | Tuổi âm, ngày sinh ở tương lai → chuyển thành giá trị thiếu |

### B2. Chia dữ liệu (Data Splitting)

| Tập | Tỷ lệ thường dùng | Vai trò |
|---|---|---|
| Train | ~70% | Model học; tính các giá trị xử lý |
| Validation | ~15% | Chọn model, chỉnh hyperparameter |
| Test | ~15% | Đánh giá cuối cùng, chỉ dùng 1 lần |

- **Stratify:** giữ tỷ lệ các lớp giống nhau giữa các tập.
- **Cross Validation (K-Fold):** dùng thay cho một tập Validation cố định, phù hợp khi dữ liệu ít. Chia Train thành K phần bằng nhau, train K lần; mỗi lần để riêng 1 phần làm Validation, train trên K−1 phần còn lại. Điểm cuối cùng là trung bình của K lần. 
- **Dữ liệu thời gian:** không trộn ngẫu nhiên; train trên quá khứ, test trên tương lai.

### B3. Phân tích khám phá (EDA) · *chỉ Train*

Xác định biến thiếu nhiều, biến lệch, biến tương quan, nhãn mất cân bằng → làm căn cứ cho B4.

| Mức phân tích | Câu hỏi | Công cụ |
|---|---|---|
| Đơn biến | Một biến phân phối thế nào? | Histogram, Box plot |
| Hai biến | Hai biến liên quan thế nào? | Scatter plot, so sánh theo nhóm |
| Đa biến | Các biến tương quan với nhau ra sao? | Ma trận tương quan (heatmap) |

### B4. Tiền xử lý & tạo đặc trưng (Preprocessing & Feature Engineering)

Thực hiện theo thứ tự:

| # | Bước | Cách làm | Áp dụng |
|---|---|---|---|
| 1 | **Xử lý giá trị thiếu** (Missing) | Xóa dòng · điền Mean (dữ liệu cân đối) · Median (dữ liệu lệch) · Mode (biến phân loại) | Tính trên Train → áp dụng cả 3 tập |
| 2 | **Xử lý ngoại lệ** (Outlier) | Ngưỡng IQR hoặc Z-score → cắt ngưỡng; kiểm tra trước khi loại vì ngoại lệ có thể là giá trị thật | Tính trên Train → áp dụng cả 3 tập |
| 3 | **Tạo đặc trưng** (Feature Engineering) | Tỷ lệ · Log · tách thời gian (tháng, thứ, cuối tuần) · tổng hợp theo nhóm | Cả 3 tập, cùng công thức |
| 4 | **Mã hóa** (Encoding) | Biến nhị phân (2 giá trị: Có/Không, Đạt/Trượt) → 0/1 · Biến không thứ tự (≥ 3 giá trị: mèo/chó/cừu, tỉnh thành) → One-Hot · Biến có thứ tự (≥ 3 giá trị: Thấp/Trung bình/Cao) → Ordinal, đánh số 1, 2, 3 theo thứ bậc | Tính trên Train → cả 3 tập |
| 5 | **Chuẩn hóa** (Scaling) | Min-Max về [0, 1] · Standardization (trung bình 0, độ lệch chuẩn 1). Model dạng cây không cần | Tính trên Train → cả 3 tập |
| 6 | **Chọn đặc trưng** (Feature Selection) | Bỏ biến tương quan cao với biến khác hoặc ít liên quan đến output | Chọn trên Train → áp dụng cùng danh sách cột cho cả 3 tập |
| 7 | **Xử lý mất cân bằng dữ liệu** (Imbalanced) | SMOTE · Undersampling · Class Weight | **Chỉ Train** |

---

## C. Xây dựng model

Đầu vào là **các tập dữ liệu đã xử lý** từ Phần B, đầu ra là **model đã chọn kèm kết quả đánh giá**.

```mermaid
flowchart LR
    S1["1. Huấn luyện vài model ứng viên<br/><i>trên Train</i>"] --> S2["2. So sánh, chỉnh<br/>hyperparameter<br/><i>trên Validation</i>"]
    S2 -- lặp lại --> S1
    S2 --> S3["3. Chốt model,<br/>chấm điểm 1 lần<br/><i>trên Test</i>"] --> S4["4. Train lại trên<br/>Train + Validation<br/>→ triển khai"]
```

### C1. Huấn luyện & tối ưu (Training & Tuning)

Model dự đoán → so với đáp án → tính sai số (**Loss**) → điều chỉnh để giảm sai số → lặp lại.

- **Parameter:** model **tự học** từ dữ liệu (trọng số).
- **Hyperparameter:** người làm **đặt trước** (độ sâu cây, số cây, K trong KNN). Tìm giá trị tốt bằng Grid Search, Random Search hoặc Optuna.

| | Dấu hiệu | Cách khắc phục |
|---|---|---|
| **Underfitting** (model quá đơn giản) | Sai nhiều cả Train lẫn Validation | Model phức tạp hơn, thêm feature |
| **Overfitting** (model học thuộc cả nhiễu) | Train rất tốt, Validation kém hẳn | Giảm độ phức tạp, Regularization (L1/L2), thêm dữ liệu, bỏ feature thừa |

### C2. Đánh giá mô hình (Evaluation)

**Phân loại:** dựa trên ma trận nhầm lẫn: TP (bắt đúng), FN (**bỏ sót**), FP (**báo nhầm**), TN (bỏ qua đúng).

| Chỉ số | Trả lời câu hỏi | Ưu tiên khi |
|---|---|---|
| Accuracy | Đúng bao nhiêu % tổng thể? | Các lớp cân bằng |
| Precision | Trong những ca **báo** Positive, bao nhiêu ca đúng? | Báo nhầm gây tốn kém |
| Recall | Trong những ca Positive **thật**, bắt được bao nhiêu? | Bỏ sót gây nguy hiểm (gian lận, bệnh, vỡ nợ) |
| F1 | Cân bằng Precision và Recall | Dữ liệu mất cân bằng |
| ROC-AUC | Model phân biệt hai lớp tốt cỡ nào? | So sánh các model |

**Hồi quy:** MAE (sai số trung bình, dễ hiểu), RMSE (phạt nặng sai số lớn), R² (giải thích được bao nhiêu % biến động).

**Giải thích model:** Feature Importance, SHAP cho biết vì sao model ra quyết định đó, điều người dùng cần để tin tưởng trước khi sử dụng.

### C3. Ba lỗi hay gặp

| Lỗi | Dấu hiệu | Cách tránh |
|---|---|---|
| **Rò rỉ dữ liệu** (Data Leakage) | Điểm trên tập Test cao bất thường, nhưng chạy thật thì kém | Chia dữ liệu trước rồi mới xử lý, các giá trị xử lý chỉ tính trên Train. Không dùng thông tin mà lúc dự đoán thật chưa có, ví dụ dữ liệu phát sinh sau thời điểm dự đoán |
| **Chọn sai chỉ số đánh giá** | Accuracy 95% nhưng không phát hiện được ca gian lận nào, vì 95% giao dịch vốn đã bình thường | Chọn chỉ số theo loại sai lầm gây thiệt hại lớn hơn: bỏ sót tốn kém thì ưu tiên Recall, báo nhầm tốn kém thì ưu tiên Precision |
| **Dùng ngay model phức tạp** | Không biết model phức tạp có thật sự tốt hơn cách đơn giản không | Luôn huấn luyện một model đơn giản làm mốc để so sánh |

---

## D. Các thuật toán Machine Learning: 4 nhóm chính

### D0. Tổng quan

**Một số từ cần biết trước:**

| Từ | Nghĩa | Ví dụ với bảng dữ liệu khách hàng ngân hàng |
|---|---|---|
| **Mẫu** | Một dòng dữ liệu | Một khách hàng |
| **Đặc trưng** (feature) | Một cột thông tin dùng để dự đoán | Tuổi, thu nhập, dư nợ |
| **Nhãn** (label) | Đáp án đúng cần dự đoán | Khách đó có vỡ nợ hay không |
| **Model** | "Bộ quy tắc" máy rút ra sau khi học dữ liệu | Thu nhập thấp + dư nợ cao → dễ vỡ nợ |
| **Học vẹt** (overfitting) | Model nhớ thuộc lòng dữ liệu cũ nên gặp dữ liệu mới thì đoán sai | Đoán đúng gần hết trên dữ liệu học nhưng sai nhiều trên dữ liệu mới |

Các thuật toán được chia thành 4 nhóm, tùy vào **dữ liệu dùng để học có sẵn đáp án hay không**:

| Nhóm | Dữ liệu | Ví dụ |
|---|---|---|
| **1. Học có giám sát** (Supervised) | Mỗi mẫu đều có nhãn | Dự đoán giá nhà, khách có vỡ nợ không |
| **2. Học không giám sát** (Unsupervised) | Không có nhãn | Chia khách hàng thành các nhóm theo thói quen mua |
| **3. Học bán giám sát** (Semi-supervised) | Ít mẫu có nhãn, phần lớn không có | 1.000 ảnh đã gán nhãn + 100.000 ảnh chưa gán |
| **4. Học tăng cường** (Reinforcement) | Không có dữ liệu sẵn, tự thử và nhận thưởng/phạt | Robot học đi, AI chơi cờ |

```mermaid
flowchart TB
    ML((Machine Learning))
    ML --> S["<b>1. Có giám sát</b>"]
    ML --> U["<b>2. Không giám sát</b>"]
    ML --> SS["<b>3. Bán giám sát</b>"]
    ML --> R["<b>4. Tăng cường</b>"]

    S --> S1["Linear Regression · Logistic Regression<br/>Naive Bayes · KNN · SVM · Decision Tree"]
    S --> S2["Ghép nhiều cây (Ensemble)<br/>Random Forest · AdaBoost<br/>XGBoost · LightGBM · CatBoost"]
    S --> S3["Mạng nơ-ron (Deep Learning)<br/>ANN · CNN · RNN/LSTM"]

    U --> U1["Chia nhóm: K-Means · DBSCAN"]
    U --> U2["Bớt số cột: PCA"]
    U --> U3["Tìm điểm bất thường: Isolation Forest"]

    SS --> SS1["Self-training (tự gán nhãn)"]

    R --> R1["Q-Learning · DQN · PPO"]
```

---

### D1. Nhóm 1: Học có giám sát (Supervised Learning)

Học có giám sát là phương pháp huấn luyện model trên dữ liệu đã gán nhãn, tức mỗi đầu vào đều có sẵn đầu ra đúng. Model học mối quan hệ giữa đầu vào và đầu ra để dự đoán cho dữ liệu mới.

Có hai dạng câu hỏi:

- **Phân loại** (Classification): đáp án là **một lựa chọn**. Ví dụ: khách có vỡ nợ không (Có/Không), email là thư rác hay thư thường.
- **Hồi quy** (Regression): đáp án là **một con số**. Ví dụ: căn nhà giá bao nhiêu, tháng sau bán được bao nhiêu.

#### 1.1. Linear Regression (Hồi quy tuyến tính) · *đoán con số*

- **Khái niệm:** Hồi quy tuyến tính là một thuật toán học có giám sát cơ bản, được sử dụng để mô hình hóa mối quan hệ giữa một biến phụ thuộc và một hoặc nhiều biến độc lập. Thuật toán này dự đoán các giá trị liên tục bằng cách khớp một đường thẳng sao cho thể hiện dữ liệu một cách tốt nhất.
- **Nguyên lý:** mỗi đặc trưng được gán một **trọng số** (mức ảnh hưởng), nhân lên rồi cộng lại thành kết quả. Model tìm bộ trọng số sao cho sai số giữa dự đoán và giá trị thật nhỏ nhất.
- **Ví dụ:** giá nhà ≈ 0,04 tỷ × diện tích + 0,3 tỷ × số phòng + 0,5 tỷ.

  ![Linear Regression](images/linear-regression.png)

  *Các điểm là dữ liệu, đường thẳng là đường hồi quy model tìm được.*

- ✅ Đơn giản, nhanh, dễ giải thích.
- ❌ Chỉ bắt được quan hệ tuyến tính; dễ bị ngoại lệ kéo lệch.
- **Ứng dụng:** dự báo doanh thu, định giá nhà, ước tính nhu cầu hàng hóa.

#### 1.2. Logistic Regression (Hồi quy Logistic) · *phân loại*

- **Khái niệm:** Hồi quy Logistic là một thuật toán học có giám sát dùng cho bài toán phân loại, dự đoán xác suất một mẫu thuộc về một lớp nhất định. Khác với hồi quy tuyến tính dự đoán giá trị liên tục, hồi quy Logistic dùng hàm sigmoid để đưa kết quả về khoảng 0–1 rồi phân lớp.
- **Nguyên lý:** tính tổng có trọng số của các đặc trưng, rồi đưa qua **hàm sigmoid** để chuyển thành xác suất từ 0 đến 1. Xác suất vượt ngưỡng (thường là 0,5) thì xếp vào nhóm "Có". Model học bằng cách giảm **Log Loss**: phạt nặng khi tự tin mà đoán sai.
- **Ví dụ:** xác suất vỡ nợ 0,85 > 0,5 → xếp vào nhóm rủi ro.
- ✅ Dễ giải thích, cho ra xác suất, thường là model mốc cho bài toán phân loại.
- ❌ Ranh giới giữa hai nhóm là đường thẳng, kém với quy luật phức tạp.
- **Ứng dụng:** chấm điểm tín dụng, dự đoán khách rời bỏ, chẩn đoán có/không mắc bệnh.

#### 1.3. Naive Bayes · *phân loại*

- **Khái niệm:** Naive Bayes là nhóm thuật toán phân loại dựa trên định lý Bayes, với giả định "ngây thơ" rằng các đặc trưng độc lập với nhau. Thuật toán tính xác suất mẫu thuộc về từng lớp và chọn lớp có xác suất cao nhất.
- **Nguyên lý:** dựa vào **định lý Bayes**: tính xác suất mẫu thuộc từng nhóm dựa trên tần suất các đặc điểm xuất hiện trong nhóm đó, rồi chọn nhóm có xác suất cao nhất. Model coi các đặc điểm **độc lập** với nhau, nên được gọi là "ngây thơ" (naive).
- **Ví dụ:** email chứa "trúng thưởng", "miễn phí": hai từ này xuất hiện trong thư rác nhiều hơn hẳn thư thường → xác suất thư rác cao hơn → xếp vào thư rác.
- ✅ Rất nhanh, cần ít dữ liệu, hợp với văn bản.
- ❌ Giả định độc lập hiếm khi đúng hoàn toàn.
- **Ứng dụng:** lọc thư rác, phân loại bình luận tích cực/tiêu cực, phân loại chủ đề tin tức.

#### 1.4. KNN (K-Nearest Neighbors, K láng giềng gần nhất) · *phân loại / đoán con số*

- **Khái niệm:** K-Nearest Neighbors (KNN) là một thuật toán học có giám sát dùng cho cả phân loại và hồi quy. Thuật toán dự đoán cho một điểm dữ liệu mới dựa trên K điểm gần nó nhất trong tập huấn luyện, với giả định các điểm nằm gần nhau thì có đặc điểm giống nhau.
- **Nguyên lý:** với mẫu mới, tìm **K mẫu gần nó nhất** trong dữ liệu đã có. Phân loại thì theo số đông trong K mẫu đó; đoán con số thì lấy trung bình.
- **Ví dụ:** K = 5, trong 5 khách cũ gần khách mới nhất có 4 người đã mua → đoán khách mới sẽ mua.

  ![KNN](images/knn.png)

  *Điểm xanh lá cần phân loại; với K = 3, đa số láng giềng gần nhất màu xanh dương → xếp vào nhóm xanh dương.*

- ✅ Dễ hiểu, không cần bước huấn luyện.
- ❌ Bắt buộc scaling; dự đoán chậm khi dữ liệu lớn.
- **Ứng dụng:** gợi ý sản phẩm theo người dùng tương tự, nhận dạng chữ viết tay đơn giản.

#### 1.5. SVM (Support Vector Machine) · *phân loại*

- **Khái niệm:** Support Vector Machine (SVM) là một thuật toán học có giám sát dùng cho phân loại và hồi quy, chủ yếu là phân loại. SVM tìm đường (hoặc mặt) phân chia tốt nhất giữa các lớp, sao cho khoảng cách từ đường phân chia đến các điểm gần nhất của mỗi lớp là lớn nhất.
- **Nguyên lý:** tìm đường phân chia hai nhóm có **khoảng trống hai bên rộng nhất**. Các điểm nằm sát mép khoảng trống gọi là **support vector**. Nếu hai nhóm không chia được bằng đường thẳng, SVM dùng **kernel** để biến đổi dữ liệu sang không gian khác, nơi chia được.

  ![SVM](images/svm.png)

  *Trái: hai nhóm chia được bằng đường thẳng (Linear SVM). Phải: hai nhóm không chia được bằng đường thẳng, dùng kernel để tạo đường phân chia cong (Non-Linear SVM).*

- ✅ Chính xác với dữ liệu nhiều cột, ít dòng.
- ❌ Chậm với dữ liệu lớn; cần scaling; khó giải thích.
- **Ứng dụng:** phân loại văn bản, nhận dạng chữ viết tay, phân loại gen trong sinh học.

#### 1.6. Decision Tree (Cây quyết định) · *phân loại / đoán con số*

- **Khái niệm:** Cây quyết định là một thuật toán học có giám sát dùng cho cả phân loại và hồi quy, có cấu trúc dạng cây giống sơ đồ: mỗi nút là một câu hỏi về một đặc trưng, mỗi nhánh là một câu trả lời, mỗi nút lá là kết quả dự đoán.
- **Nguyên lý:** chuỗi câu hỏi Có/Không. Ở mỗi bước, model chọn câu hỏi tách dữ liệu **thuần nhất** (mỗi bên chủ yếu là một loại đáp án), rồi hỏi tiếp cho đến khi có kết luận.
- **Ví dụ:**

```mermaid
flowchart TB
    A{"Thu nhập > 20 triệu?"} -- Có --> B{"Tỷ lệ nợ < 40%?"}
    A -- Không --> C["Rủi ro cao"]
    B -- Có --> D["Duyệt vay"]
    B -- Không --> E["Rủi ro cao"]
```

- ✅ Rất dễ giải thích; không cần scaling.
- ❌ Dễ học vẹt nếu cây sâu; kém ổn định.
- **Ứng dụng:** duyệt hồ sơ vay, xây bộ quy tắc nghiệp vụ, hỗ trợ chẩn đoán theo quy trình.

#### 1.7. Ghép nhiều cây (Ensemble Learning)

Học kết hợp (Ensemble Learning) là phương pháp kết hợp dự đoán của nhiều model (thường là nhiều cây quyết định) để cho kết quả chính xác và ổn định hơn từng model riêng lẻ. Có hai cách kết hợp chính:

| | Bagging | Boosting |
|---|---|---|
| Nguyên lý | Nhiều cây học **độc lập, song song**, mỗi cây học trên một phần dữ liệu lấy ngẫu nhiên. Kết quả cuối theo số đông hoặc lấy trung bình | Các cây học **nối tiếp**; cây sau học phần sai số mà các cây trước còn để lại. Kết quả cuối là cộng dồn các cây |
| ✅ | Ổn định, ít học vẹt | Độ chính xác cao nhất với dữ liệu dạng bảng |
| ❌ | Chậm, tốn bộ nhớ hơn một cây | Nhiều tham số cần chỉnh; dễ học vẹt nếu chỉnh không kỹ |
| Thuật toán | Random Forest | AdaBoost, XGBoost, LightGBM, CatBoost |

| Thuật toán | Điểm riêng | Ứng dụng |
|---|---|---|
| **Random Forest** | Mỗi cây chỉ xét một phần ngẫu nhiên các cột → các cây khác nhau hơn; cho biết đặc trưng nào quan trọng | Chấm điểm tín dụng, phát hiện gian lận |
| **AdaBoost** | Mẫu bị đoán sai được tăng trọng số để cây sau chú ý hơn; dễ bị ngoại lệ làm lệch | Nhận diện khuôn mặt (thuật toán Viola–Jones) |
| **XGBoost** | Có thêm cơ chế phạt cây quá phức tạp để chống học vẹt; được dùng rất phổ biến | Dự đoán khách rời bỏ, chấm điểm rủi ro |
| **LightGBM** | Rất nhanh với dữ liệu lớn | Xếp hạng tìm kiếm, dự đoán lượt nhấp quảng cáo |
| **CatBoost** | Dùng trực tiếp cột dạng chữ, không cần encoding | Dữ liệu doanh nghiệp nhiều cột phân loại (tỉnh thành, ngành nghề) |

#### 1.8. Mạng nơ-ron (Deep Learning)

- **Khái niệm:** Deep Learning là một nhánh của học máy sử dụng mạng nơ-ron nhân tạo gồm nhiều lớp, mô phỏng cách bộ não xử lý thông tin, để tự học các đặc trưng phức tạp từ lượng dữ liệu lớn như ảnh, văn bản, âm thanh.
- **Nguyên lý:** dữ liệu đi qua nhiều lớp nơ-ron. Lớp đầu nhận dữ liệu, các lớp giữa **tự tìm ra đặc trưng**, lớp cuối đưa ra kết quả. Mạng học bằng cách đo sai số ở đầu ra rồi truyền ngược về để chỉnh trọng số (**lan truyền ngược**, backpropagation), lặp lại rất nhiều lần.

| Loại mạng | Hợp với | Nguyên lý | Ứng dụng |
|---|---|---|---|
| **ANN** | Bài toán chung | Mạng cơ bản, các lớp nối tiếp nhau | Nền tảng cho các loại mạng khác |
| **CNN** | Hình ảnh | Quét ảnh bằng các bộ lọc nhỏ để nhận ra nét → hình dạng → vật thể | Nhận diện khuôn mặt, kiểm tra lỗi sản phẩm, đọc ảnh X-quang |
| **RNN** | Dữ liệu có thứ tự: câu chữ, số liệu theo thời gian | Xử lý lần lượt từng phần tử và nhớ trạng thái của phần trước | Nhận dạng giọng nói, dữ liệu cảm biến |
| **LSTM** | Chuỗi dài | RNN có thêm các "cổng" chọn thông tin cần nhớ và cần quên, nên nhớ được thông tin ở xa | Dự báo nhu cầu, dự báo chuỗi thời gian |

- ✅ Rất mạnh với ảnh, chữ, âm thanh.
- ❌ Cần nhiều dữ liệu và máy mạnh; khó giải thích.

---

### D2. Nhóm 2: Học không giám sát (Unsupervised Learning)

Học không giám sát là phương pháp huấn luyện model trên dữ liệu **không có nhãn**. Model tự tìm ra cấu trúc, quy luật hoặc các nhóm ẩn trong dữ liệu.

#### 2.1. K-Means · *chia nhóm*

- **Khái niệm:** K-Means là một thuật toán học không giám sát dùng để phân cụm, chia dữ liệu thành K cụm sao cho các điểm trong cùng một cụm giống nhau nhất. Mỗi cụm được đại diện bởi một tâm (centroid).
- **Nguyên lý:** chọn số nhóm K → đặt ngẫu nhiên K điểm làm **tâm** → mỗi điểm dữ liệu về với tâm gần nhất → dời mỗi tâm về trung bình các điểm trong nhóm → lặp lại đến khi các tâm đứng yên.
- **Ví dụ:** chia khách hàng thành 3 nhóm: "chi nhiều, mua thường xuyên", "chi ít, mua thường xuyên", "hiếm khi mua".
- ✅ Đơn giản, nhanh.
- ❌ Phải chọn K trước; cần scaling; chỉ hợp với nhóm dạng tròn.
- **Ứng dụng:** phân khúc khách hàng, gom nhóm sản phẩm, giảm số màu khi nén ảnh.

#### 2.2. DBSCAN · *chia nhóm*

- **Khái niệm:** DBSCAN (Density-Based Spatial Clustering of Applications with Noise) là thuật toán phân cụm dựa trên mật độ: gom các điểm nằm sát nhau ở vùng dày đặc thành cụm và đánh dấu các điểm ở vùng thưa là nhiễu (ngoại lệ).
- **Nguyên lý:** nhóm là vùng có **mật độ điểm dày**. Điểm có đủ nhiều hàng xóm ở gần là **điểm lõi**; các điểm lõi gần nhau nối thành một nhóm; điểm không thuộc vùng dày nào là ngoại lệ.
- ✅ Không cần chọn số nhóm; nhóm hình dạng bất kỳ; tự tìm ngoại lệ.
- ❌ Kết quả phụ thuộc nhiều vào bán kính quy định thế nào là "gần" (`eps`); kém khi các nhóm có mật độ chênh lệch.
- **Ứng dụng:** gom cụm vị trí GPS (điểm nóng giao thông, khu vực tập trung khách hàng), phát hiện ngoại lệ.

#### 2.3. PCA · *bớt số cột*

- **Khái niệm:** Phân tích thành phần chính (PCA) là kỹ thuật giảm chiều dữ liệu, biến đổi tập đặc trưng ban đầu thành một tập đặc trưng mới ít hơn (gọi là thành phần chính) nhưng vẫn giữ lại phần lớn thông tin của dữ liệu.
- **Nguyên lý:** tìm các **hướng mới** trong dữ liệu (thành phần chính), xếp theo lượng thông tin (độ biến động) giảm dần. Giữ vài hướng đầu chứa nhiều thông tin nhất, bỏ các hướng còn lại.
- **Ví dụ:** 100 cột thông tin khách hàng → giữ 10 hướng đầu mà vẫn giữ khoảng 90% thông tin.
- ✅ Bớt số cột, giảm nhiễu, vẽ được dữ liệu nhiều chiều.
- ❌ Mất một phần thông tin; cột mới khó giải thích.
- **Ứng dụng:** giảm số cột trước khi huấn luyện, trực quan hóa dữ liệu, nén ảnh và nhận diện khuôn mặt.

#### 2.4. Isolation Forest · *tìm điểm bất thường*

- **Khái niệm:** Isolation Forest là thuật toán học không giám sát dùng để phát hiện bất thường, dựa trên ý tưởng: điểm bất thường ít và khác biệt nên dễ bị "cô lập" hơn điểm bình thường.
- **Nguyên lý:** chia dữ liệu ngẫu nhiên nhiều lần (chọn ngẫu nhiên một cột và một ngưỡng). Điểm bất thường nằm xa đám đông nên bị tách riêng **sau rất ít lần chia**; điểm bình thường cần nhiều lần chia hơn.
- ✅ Nhanh, chạy tốt với dữ liệu lớn, không cần nhãn.
- ❌ Kém khi điểm bất thường nằm lẫn trong đám đông.
- **Ứng dụng:** phát hiện giao dịch gian lận, cảm biến báo lỗi, phát hiện truy cập mạng bất thường.

---

### D3. Nhóm 3: Học bán giám sát (Semi-supervised Learning)

- **Khái niệm:** Học bán giám sát là phương pháp kết hợp một lượng nhỏ dữ liệu có nhãn với một lượng lớn dữ liệu chưa có nhãn trong quá trình huấn luyện, để model học tốt hơn so với chỉ dùng phần có nhãn.
- **Khi nào dùng:** gán nhãn **tốn công** (ví dụ cần bác sĩ đọc từng ảnh X-quang), trong khi dữ liệu chưa gán nhãn thì **có sẵn rất nhiều**.
- **Nguyên lý (Self-training):** học trên phần có nhãn → đoán nhãn cho phần chưa có nhãn → giữ những dự đoán có độ tin cậy cao (ví dụ xác suất ≥ 0,9) làm **nhãn tạm** → gộp vào dữ liệu học và học lại.

```mermaid
flowchart LR
    A["Học trên phần dữ liệu<br/>đã có nhãn"] --> B["Đoán nhãn cho<br/>phần chưa có nhãn"]
    B --> C["Giữ những dự đoán<br/>độ tin cậy cao<br/>làm 'nhãn tạm'"]
    C --> D["Gộp vào dữ liệu học,<br/>học lại"]
    D --> B
```

- ✅ Tiết kiệm công gán nhãn.
- ❌ Nhãn tạm sai thì lỗi tích lũy qua các vòng.
- **Ứng dụng:** phân loại ảnh y tế, nhận dạng giọng nói, phân loại văn bản khi ít dữ liệu có nhãn.

---

### D4. Nhóm 4: Học tăng cường (Reinforcement Learning)

- **Khái niệm:** Học tăng cường là một nhánh của học máy, trong đó tác nhân (agent) học cách ra quyết định bằng cách tương tác với môi trường, nhận phần thưởng hoặc hình phạt, nhằm tối đa hóa tổng phần thưởng.
- **Nguyên lý:** không có dữ liệu sẵn. Model (agent) tự thử hành động trong một môi trường, nhận thưởng hoặc phạt, rồi điều chỉnh cách chọn hành động. Mục tiêu là **tổng điểm thưởng về lâu dài** cao nhất, không chỉ điểm trước mắt.

```mermaid
flowchart LR
    AG["🤖 Agent<br/>(tác nhân)"] -- "Action (hành động)" --> ENV["🌍 Environment<br/>(môi trường)"]
    ENV -- "State mới + Reward" --> AG
```

| Thành phần | Ý nghĩa | Ví dụ: robot đi mê cung |
|---|---|---|
| Agent | Bên ra quyết định | Robot |
| Environment | Môi trường xung quanh | Mê cung |
| State | Tình trạng hiện tại | Robot đang đứng ở ô nào |
| Action | Hành động có thể làm | Tiến, lùi, rẽ trái, rẽ phải |
| Reward | Điểm thưởng hoặc phạt | +10 khi tới đích, −1 mỗi bước đi, −5 khi đâm tường |
| Policy | Cách chọn hành động đã học được | "Đứng ở ô này thì rẽ phải" |

| Thuật toán | Nguyên lý |
|---|---|
| **Q-Learning** | Lập một **bảng điểm Q**: ở mỗi tình trạng, làm hành động nào thì về lâu dài được bao nhiêu điểm. Agent chọn hành động có điểm cao nhất, và cập nhật bảng sau mỗi lần thử. |
| **DQN** | Khi có quá nhiều tình trạng (như mọi khung hình trong game), không lập bảng nổi, thì dùng mạng nơ-ron để **ước lượng** Q |
| **PPO** | Học trực tiếp cách chọn hành động (policy), nhưng giới hạn mỗi lần cập nhật chỉ thay đổi một chút để việc học ổn định |

- ✅ Học được chuỗi quyết định phức tạp mà không cần dữ liệu có nhãn.
- ❌ Cần thử rất nhiều lần; thiết kế điểm thưởng khó.
- **Ứng dụng:** robot, AI chơi game (AlphaGo), xe tự lái, tối ưu giá và quảng cáo theo thời gian thực.

---
