# VSF Intern – Day 01: Machine Learning & Tập đoàn Vingroup

Bài tìm hiểu ngày 1, gồm 2 tài liệu tổng hợp:

| # | Chủ đề | Tài liệu |
|---|---|---|
| 1 | Quy trình xử lý dữ liệu, xây dựng model và các thuật toán ML | [docs/01-data-processing-va-ml.md](docs/01-data-processing-va-ml.md) | 
| 2 | Tập đoàn Vingroup & 6 doanh nghiệp chính | [docs/02-tap-doan-vingroup.md](docs/02-tap-doan-vingroup.md) | 

## Nội dung

### 1. Data Processing & Machine Learning

- **A. Tổng quan:** 4 giai đoạn của một dự án ML: hiểu bài toán → xử lý dữ liệu → xây dựng model → đưa vào thực tế.
- **B. Xử lý dữ liệu:** làm sạch → chia Train/Validation/Test → EDA → tiền xử lý & tạo đặc trưng.
- **C. Xây dựng model:** huấn luyện mô hình & tối ưu tham số, các chỉ số đánh giá, các lỗi hay gặp.
- **D. Thuật toán ML theo 4 nhóm:** học có giám sát, không giám sát, bán giám sát, học tăng cường.

### 2. Tìm hiểu về tập đoàn Vingroup

- **A. Tổng quan:** giới thiệu tập đoàn, các mốc phát triển, hệ sinh thái.
- **B. 6 doanh nghiệp chính:** Vinhomes, VinFast, Vinpearl, Vinmec, GSM, Vinschool: lĩnh vực và sản phẩm chính.
- **C. So sánh:** bảng tổng hợp, mô hình doanh thu, bài toán ML có thể ứng dụng ở từng doanh nghiệp.

## Cấu trúc repo

```
.
├── docs/
│   ├── 01-data-processing-va-ml.md
│   ├── 02-tap-doan-vingroup.md
│   └── images       # Chứa các hình ảnh được sử dụng trong tài liệu markdown.
├── notebooks/                 # Notebook
├── sample_data/               # Dữ liệu mẫu 
├── src/vsf_intern/            # Code dùng chung
├── pyproject.toml
└── README.md
```

## Cài đặt môi trường (cho các bài có code)

Yêu cầu Python 3.10 trở lên.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -e ".[dev]"
```
