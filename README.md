# Phân tích Cảm xúc và Xu hướng Dư luận Xã hội từ Bình luận Mạng Xã hội

Bài tập lớn học phần **Học máy** — Khoa Công nghệ Thông tin, Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU) – Đại học Thái Nguyên.

- **Giảng viên hướng dẫn:** TS. Trần Quang Quý
- **Lớp:** CNTT K22G+A
- **Nhóm thực hiện:** Nhóm 22
  - Vi Minh Thông (Nhóm trưởng — `DTC235200725`): Ứng dụng, Xu hướng & Demo *(Chương 4.4, Chương 5, Phụ lục A–B)*
  - Nguyễn Hoàng Nam (`DTC235200533`): Dữ liệu, Tiền xử lý & Thiết kế *(Chương 1, Chương 3)*
  - Nguyễn Văn Hiệp (`DTC235200260`): Mô hình Học máy & Đánh giá *(Chương 2, Chương 4.1–4.3, Phụ lục C)*

---

## 1. Giới thiệu bài toán

Hệ thống tự động phân loại bình luận mạng xã hội tiếng Việt thành 3 lớp cảm xúc (**Tiêu cực**, **Trung lập**, **Tích cực**) và tổng hợp xu hướng dư luận xã hội theo lĩnh vực, chủ đề và thời gian:

- **Tiền xử lý tiếng Việt MXH (7 bước):** chuẩn hóa Unicode, lọc URL/`@mention`, quy đổi emoji/emoticon sang token ngữ nghĩa, rút gọn ký tự kéo dài, chuẩn hóa teencode (`ko` → `không`, `đc` → `được`...) và ghép cụm phủ định (`không_được`).
- **Trích xuất đặc trưng & Mô hình:** kết hợp Word TF-IDF (1–2 gram) và Char_WB TF-IDF (3–5 ký tự) với tổng `20.275` chiều; so sánh 4 thuật toán (`MultinomialNB`, `Logistic Regression`, `Linear SVM`, `Random Forest`) trên tập `UIT-VSMEC`.
- **Kết quả chính:** mô hình **Logistic Regression** (`C = 1.0`, `class_weight="balanced"`) đạt **Accuracy 67,37%**, **Macro F1 64,78%** trên `1.039` mẫu Test độc lập, dung lượng tệp mô hình `0,54 MB`, tốc độ suy luận trung bình `0,208 ms/bình luận` trên CPU.
- **Phân tích xu hướng & Ứng dụng Demo:** phân tích `9.928` bình luận thuộc 10 lĩnh vực xã hội (`UIT-ViCTSD`), khai phá 6 chủ đề bằng NMF, theo dõi chuỗi thời gian 31 ngày (`4.393` mẫu) với phát hiện đỉnh `z-score ≥ 1.5`, và đóng gói ứng dụng desktop **SocialPulse** bằng Python Tkinter.

---

## 2. Cấu trúc thư mục

```text
social-sentiment-trend-analysis/
├── Bao_Cao_Hoc_Phan_Nhom22_Hoan_Chinh.docx  # Báo cáo học phần Nhóm 22
├── sentiment_app.py                         # Ứng dụng desktop SocialPulse (Tkinter)
├── requirements.txt                         # Các thư viện Python sử dụng
├── README.md
├── src/
│   ├── preprocessing.py                     # Tiền xử lý bình luận tiếng Việt (7 bước)
│   ├── prepare_data.py                      # Lọc trùng lặp và chia tập 70/15/15
│   ├── train_models.py                      # Huấn luyện, tinh chỉnh và so sánh 4 mô hình
│   └── trend_analysis.py                    # Phân tích xu hướng 10 lĩnh vực, NMF & chuỗi 31 ngày
├── data_raw/                                # Dữ liệu gốc tải từ Hugging Face
├── data_processed/                          # Tập train/valid/test sạch và kết quả phân tích CSV
├── models/
│   ├── sentiment_pipeline.joblib            # Pipeline TF-IDF kép + Logistic Regression (0,54 MB)
│   ├── class_names.json                     # Danh sách 3 lớp cảm xúc
│   ├── training_summary.json                # Tổng hợp kết quả Validation & Test
│   └── trend_summary.json                   # Tổng hợp kết quả xu hướng dư luận
└── report_assets/                           # Biểu đồ hiển thị trên Tab 2 Dashboard của ứng dụng
```

---

## 3. Dữ liệu sử dụng

1. **UIT-VSMEC** (Ho et al., 2020): Bình luận Facebook tiếng Việt — https://huggingface.co/datasets/tridm/UIT-VSMEC
2. **UIT-ViCTSD** (Nguyen et al., 2021): 10.000 bình luận trên 10 lĩnh vực xã hội kèm nhãn Toxicity & Constructiveness — https://huggingface.co/datasets/tarudesu/ViCTSD
3. **Vietnamese Comment Sentiment**: Dữ liệu bình luận MXH có mốc thời gian và nguồn nền tảng — https://huggingface.co/datasets/minhtoan/vietnamese-comment-sentiment

---

## 4. Hướng dẫn cài đặt và chạy chương trình

Yêu cầu: **Python 3.10 trở lên** (chạy trên CPU, không cần GPU).

### Cài đặt thư viện
```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Chạy ứng dụng desktop SocialPulse
Mô hình đã được huấn luyện sẵn tại `models/sentiment_pipeline.joblib`, có thể chạy trực tiếp:
```bash
python sentiment_app.py
```

### Chạy lại toàn bộ pipeline huấn luyện & phân tích xu hướng (tùy chọn)
```bash
python src/prepare_data.py
python src/train_models.py
python src/trend_analysis.py
```
