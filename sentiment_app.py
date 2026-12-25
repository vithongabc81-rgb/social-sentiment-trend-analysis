# -*- coding: utf-8 -*-
"""
Ứng dụng desktop phân tích cảm xúc và xu hướng dư luận xã hội từ bình luận mạng xã hội.
Sử dụng Python + Tkinter + scikit-learn (TF-IDF + Logistic Regression).

Chức năng chính:
- Tab 1 (Phân tích cảm xúc bình luận): Nhập bình luận hoặc chọn mẫu, tiền xử lý tiếng Việt,
  dự đoán 3 lớp cảm xúc kèm thanh xác suất trực quan, đối chiếu nhãn kiểm chứng và lưu CSV.
- Tab 2 (Xu hướng dư luận xã hội): Trực quan hóa phân bố cảm xúc trên 10 lĩnh vực xã hội,
  diễn biến chuỗi thời gian 31 ngày, chủ đề NMF và hỗ trợ phân tích hàng loạt từ tệp CSV mới.
"""

import csv
import datetime
import json
import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageTk

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

from preprocessing import preprocess_comment

MODEL_PATH = BASE_DIR / "models" / "sentiment_pipeline.joblib"
CLASS_NAMES_PATH = BASE_DIR / "models" / "class_names.json"
TREND_SUMMARY_PATH = BASE_DIR / "models" / "trend_summary.json"
ASSETS_DIR = BASE_DIR / "report_assets"
HISTORY_CSV_PATH = BASE_DIR / "prediction_history.csv"

# Bảng màu hiện đại, thống nhất với báo cáo
BG_HEADER = "#0B3C5D"
BG_APP = "#F4F6F9"
BG_CARD = "#FFFFFF"
FG_TITLE = "#102A43"
FG_MUTED = "#627D98"
BORDER_COLOR = "#D9E2EC"

COLOR_MAP = {
    "Tích cực": "#1E8449",
    "Trung lập": "#D68910",
    "Tiêu cực": "#C0392B",
}


class SocialSentimentApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("SocialPulse - Phân tích Cảm xúc & Xu hướng Dư luận Mạng xã hội")
        self.root.geometry("1240x820")
        self.root.minsize(1120, 750)
        self.root.configure(bg=BG_APP)

        self.pipeline = None
        self.class_names = []
        self.trend_summary = {}
        self.last_result = None
        self.dashboard_img_ref = None

        self._load_artifacts()
        self._configure_styles()
        self._build_ui()

    def _load_artifacts(self):
        if not MODEL_PATH.exists():
            messagebox.showerror(
                "Thiếu tệp mô hình",
                f"Không tìm thấy tệp mô hình tại:\n{MODEL_PATH}\nVui lòng chạy src/train_models.py trước.",
            )
            self.root.destroy()
            sys.exit(1)

        if not CLASS_NAMES_PATH.exists():
            messagebox.showerror(
                "Thiếu tệp danh sách nhãn",
                f"Không tìm thấy tệp class_names.json tại:\n{CLASS_NAMES_PATH}",
            )
            self.root.destroy()
            sys.exit(1)

        self.pipeline = joblib.load(MODEL_PATH)
        with open(CLASS_NAMES_PATH, encoding="utf-8") as f:
            self.class_names = json.load(f)

        # Kiểm tra khớp số lớp giữa mô hình và danh sách nhãn
        n_classes_model = len(self.pipeline.classes_)
        if n_classes_model != len(self.class_names):
            messagebox.showerror(
                "Sai lệch cấu hình nhãn",
                f"Số lớp của mô hình ({n_classes_model}) không khớp với class_names.json ({len(self.class_names)}).",
            )
            self.root.destroy()
            sys.exit(1)

        if TREND_SUMMARY_PATH.exists():
            with open(TREND_SUMMARY_PATH, encoding="utf-8") as f:
                self.trend_summary = json.load(f)

    def _configure_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TNotebook", background=BG_APP, borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background="#DCE4EC",
            foreground=FG_TITLE,
            padding=(16, 8),
            font=("Segoe UI", 10, "bold"),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", BG_CARD)],
            foreground=[("selected", BG_HEADER)],
        )

    def _build_ui(self):
        # Thanh tiêu đề trên cùng
        header = tk.Frame(self.root, bg=BG_HEADER, height=54)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        tk.Label(
            header,
            text="SocialPulse",
            bg=BG_HEADER,
            fg="#FFFFFF",
            font=("Segoe UI", 15, "bold"),
        ).pack(side="left", padx=(22, 12))

        tk.Label(
            header,
            text="PHÂN TÍCH CẢM XÚC & XU HƯỚNG DƯ LUẬN MẠNG XÃ HỘI",
            bg=BG_HEADER,
            fg="#D6EAF8",
            font=("Segoe UI", 10, "bold"),
        ).pack(side="left")

        tk.Label(
            header,
            text="TF-IDF + Logistic Regression  /  3 lớp cảm xúc",
            bg=BG_HEADER,
            fg="#AED6F1",
            font=("Segoe UI", 9),
        ).pack(side="right", padx=22)

        # Vùng nội dung chính có 2 Tab
        body = tk.Frame(self.root, bg=BG_APP)
        body.pack(fill="both", expand=True, padx=18, pady=12)

        self.notebook = ttk.Notebook(body)
        self.notebook.pack(fill="both", expand=True)

        self.tab_predict = tk.Frame(self.notebook, bg=BG_APP)
        self.tab_trends = tk.Frame(self.notebook, bg=BG_APP)

        self.notebook.add(self.tab_predict, text="  Phân tích bình luận  ")
        self.notebook.add(self.tab_trends, text="  Xu hướng dư luận xã hội  ")

        self._build_predict_tab()
        self._build_trends_tab()

    # ==========================================================
    # TAB 1: PHÂN TÍCH CẢM XÚC BÌNH LUẬN ĐƠN LẺ & ĐỐI CHIẾU NHÃN
    # ==========================================================
    def _build_predict_tab(self):
        top_title = tk.Frame(self.tab_predict, bg=BG_APP)
        top_title.pack(fill="x", pady=(10, 8))
        tk.Label(
            top_title,
            text="Phân tích cảm xúc bình luận mạng xã hội",
            bg=BG_APP,
            fg=FG_TITLE,
            font=("Segoe UI", 15, "bold"),
        ).pack(anchor="w")
        tk.Label(
            top_title,
            text="Nhập bình luận tiếng Việt, xem dự đoán xác suất theo 3 lớp và đối chiếu với nhãn kiểm chứng.",
            bg=BG_APP,
            fg=FG_MUTED,
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(2, 0))

        cols = tk.Frame(self.tab_predict, bg=BG_APP)
        cols.pack(fill="both", expand=True)
        cols.grid_columnconfigure(0, weight=1, uniform="col")
        cols.grid_columnconfigure(1, weight=1, uniform="col")
        cols.grid_rowconfigure(0, weight=1)

        # ----- CỘT TRÁI: 01 BÌNH LUẬN ĐẦU VÀO -----
        left_card = tk.Frame(cols, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 9), pady=4)

        left_inner = tk.Frame(left_card, bg=BG_CARD)
        left_inner.pack(fill="both", expand=True, padx=18, pady=14)

        tk.Label(
            left_inner,
            text="01  Bình luận đầu vào",
            bg=BG_CARD,
            fg=FG_TITLE,
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w")

        self.txt_input = tk.Text(
            left_inner,
            height=5,
            wrap="word",
            font=("Segoe UI", 11),
            bg="#F8FAFC",
            fg="#102A43",
            relief="solid",
            bd=1,
            padx=10,
            pady=8,
        )
        self.txt_input.pack(fill="x", pady=(8, 8))

        # Khu vực hiển thị văn bản sau tiền xử lý
        tk.Label(
            left_inner,
            text="Văn bản sau tiền xử lý (Chuẩn hóa teencode, emoji & phủ định):",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", pady=(4, 3))

        self.lbl_cleaned = tk.Label(
            left_inner,
            text="(Chưa có dữ liệu tiền xử lý)",
            bg="#F1F5F9",
            fg="#334E68",
            font=("Consolas", 9),
            anchor="nw",
            justify="left",
            wraplength=520,
            padx=10,
            pady=6,
            height=3,
            relief="flat",
        )
        self.lbl_cleaned.pack(fill="x", pady=(0, 10))

        # Thanh chọn nhanh bình luận mẫu
        sample_frame = tk.Frame(left_inner, bg=BG_CARD)
        sample_frame.pack(fill="x", pady=(0, 10))
        tk.Label(
            sample_frame,
            text="Mẫu thử nhanh:",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 8, "bold"),
        ).pack(side="left", padx=(0, 6))

        samples = [
            ("Tích cực", "Bộ phim này nội dung cực kỳ ý nghĩa, diễn viên đóng tự nhiên và dễ thương quá :))"),
            ("Tiêu cực", "Dịch vụ quá tệ, chờ hơn tiếng đồng hồ mà nhân viên thái độ khó chịu ko thể chấp nhận 😡"),
            ("Trung lập", "Cho mình hỏi lịch thi học kỳ này đã có thông báo chính thức trên trang trường chưa ạ?"),
        ]
        for label_s, text_s in samples:
            tk.Button(
                sample_frame,
                text=label_s,
                command=lambda t=text_s: self.set_input_text(t),
                bg="#EBF5FB",
                fg=BG_HEADER,
                activebackground="#D6EAF8",
                relief="flat",
                font=("Segoe UI", 8, "bold"),
                padx=8,
                pady=3,
                cursor="hand2",
            ).pack(side="left", padx=3)

        # Hàng nút thao tác chính
        btn_row = tk.Frame(left_inner, bg=BG_CARD)
        btn_row.pack(fill="x", pady=(4, 4))

        tk.Button(
            btn_row,
            text="Phân tích bình luận",
            command=self.predict_sentiment,
            bg="#148F77",
            fg="#FFFFFF",
            activebackground="#117864",
            activeforeground="#FFFFFF",
            relief="flat",
            font=("Segoe UI", 10, "bold"),
            padx=18,
            pady=8,
            cursor="hand2",
        ).pack(side="right")

        tk.Button(
            btn_row,
            text="Phân tích tệp CSV...",
            command=self.analyze_csv_file,
            bg="#EBF5FB",
            fg=BG_HEADER,
            activebackground="#D6EAF8",
            relief="flat",
            font=("Segoe UI", 10, "bold"),
            padx=12,
            pady=8,
            cursor="hand2",
        ).pack(side="left")

        tk.Button(
            btn_row,
            text="Xóa",
            command=self.clear_input,
            bg="#F1F5F9",
            fg="#486581",
            activebackground="#E2E8F0",
            relief="flat",
            font=("Segoe UI", 10),
            padx=12,
            pady=8,
            cursor="hand2",
        ).pack(side="left", padx=(8, 0))

        self.lbl_meta = tk.Label(
            left_inner,
            text="Hỗ trợ tiếng Việt có dấu, teencode, emoticon (:)), :(() và biểu tượng cảm xúc.",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 8),
        )
        self.lbl_meta.pack(anchor="w", pady=(8, 0))

        # ----- CỘT PHẢI: 02 KẾT QUẢ NHẬN DẠNG & 03 KIỂM TRA NHÃN -----
        right_card = tk.Frame(cols, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
        right_card.grid(row=0, column=1, sticky="nsew", padx=(9, 0), pady=4)

        right_inner = tk.Frame(right_card, bg=BG_CARD)
        right_inner.pack(fill="both", expand=True, padx=18, pady=14)

        tk.Label(
            right_inner,
            text="02  Kết quả nhận dạng",
            bg=BG_CARD,
            fg=FG_TITLE,
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w")

        self.lbl_pred_class = tk.Label(
            right_inner,
            text="Chưa có dự đoán",
            bg=BG_CARD,
            fg=FG_TITLE,
            font=("Segoe UI", 21, "bold"),
        )
        self.lbl_pred_class.pack(anchor="w", pady=(6, 0))

        self.lbl_pred_conf = tk.Label(
            right_inner,
            text="Điểm dự đoán: --",
            bg=BG_CARD,
            fg="#148F77",
            font=("Segoe UI", 11, "bold"),
        )
        self.lbl_pred_conf.pack(anchor="w", pady=(2, 0))

        tk.Label(
            right_inner,
            text="Điểm xác suất phản ánh độ tin cậy ước lượng của mô hình, không đồng nghĩa chắc chắn tuyệt đối.",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 8),
            justify="left",
            wraplength=520,
        ).pack(anchor="w", pady=(2, 8))

        # 3 thanh xác suất cho 3 lớp cảm xúc
        self.bar_widgets = []
        bars_frame = tk.Frame(right_inner, bg=BG_CARD)
        bars_frame.pack(fill="x", pady=(0, 12))

        for i in range(3):
            row_f = tk.Frame(bars_frame, bg=BG_CARD)
            row_f.pack(fill="x", pady=4)

            top_r = tk.Frame(row_f, bg=BG_CARD)
            top_r.pack(fill="x")
            lbl_n = tk.Label(top_r, text=f"Lớp {i+1}", bg=BG_CARD, fg=FG_TITLE, font=("Segoe UI", 10, "bold"))
            lbl_n.pack(side="left")
            lbl_p = tk.Label(top_r, text="0,00%", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 10))
            lbl_p.pack(side="right")

            canvas = tk.Canvas(row_f, height=13, bg="#E9EEF4", highlightthickness=1, highlightbackground="#CBD5E1")
            canvas.pack(fill="x", pady=(2, 0))
            rect = canvas.create_rectangle(0, 0, 0, 13, fill="#148F77", outline="")
            self.bar_widgets.append((lbl_n, lbl_p, canvas, rect))

        # Đường kẻ ngăn cách
        tk.Frame(right_inner, height=1, bg=BORDER_COLOR).pack(fill="x", pady=(4, 10))

        # 03 Kiểm tra nhãn đối chiếu
        tk.Label(
            right_inner,
            text="03  Kiểm tra nhãn đối chiếu",
            bg=BG_CARD,
            fg=FG_TITLE,
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w")

        tk.Label(
            right_inner,
            text="Nhãn thực tế của bình luận (từ tập kiểm thử hoặc người đánh giá):",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(4, 4))

        ref_row = tk.Frame(right_inner, bg=BG_CARD)
        ref_row.pack(fill="x")

        self.ref_label_var = tk.StringVar(value="Chưa có nhãn đối chiếu")
        self.combo_ref = ttk.Combobox(
            ref_row,
            textvariable=self.ref_label_var,
            values=["Chưa có nhãn đối chiếu", "Tích cực", "Trung lập", "Tiêu cực"],
            state="readonly",
            font=("Segoe UI", 10),
            width=26,
        )
        self.combo_ref.pack(side="left", fill="x", expand=True)
        self.combo_ref.bind("<<ComboboxSelected>>", lambda _e: self._update_match_status())

        tk.Button(
            ref_row,
            text="Lưu kết quả CSV",
            command=self.save_prediction_csv,
            bg="#EBF5FB",
            fg=BG_HEADER,
            activebackground="#D6EAF8",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=4,
            cursor="hand2",
        ).pack(side="right", padx=(10, 0))

        self.lbl_match_title = tk.Label(
            right_inner,
            text="CHƯA ĐỐI CHIẾU",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 10, "bold"),
        )
        self.lbl_match_title.pack(anchor="w", pady=(10, 2))

        self.lbl_match_desc = tk.Label(
            right_inner,
            text="Chọn nhãn đã được xác nhận để đối chiếu với dự đoán của mô hình.",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 9),
            justify="left",
            wraplength=460,
        )
        self.lbl_match_desc.pack(anchor="w")

    # ==========================================================
    # TAB 2: DASHBOARD XU HƯỚNG DƯ LUẬN XÃ HỘI
    # ==========================================================
    def _build_trends_tab(self):
        # Thanh KPI tổng quan
        kpi_frame = tk.Frame(self.tab_trends, bg=BG_APP)
        kpi_frame.pack(fill="x", pady=(10, 8))
        for i in range(4):
            kpi_frame.grid_columnconfigure(i, weight=1, uniform="kpi")

        victsd_n = self.trend_summary.get("victsd_total", 0)
        ts_n = self.trend_summary.get("jan_2015_total", 0)
        neg_pct = self.trend_summary.get("victsd_overall_sentiment", {}).get("Tiêu cực", {}).get("pct", 0)
        domains = self.trend_summary.get("domains", [])
        most_neg = domains[0]["domain"] if domains else "--"
        most_pos = domains[-1]["domain"] if domains else "--"

        kpis = [
            ("Bình luận 10 lĩnh vực (UIT-ViCTSD)", f"{victsd_n:,}".replace(",", "."), "#0072BC"),
            ("Tỷ lệ dư luận Tiêu cực chung", f"{neg_pct:.2f}%".replace(".", ","), "#C0392B"),
            ("Tiêu cực / Tích cực nhất", f"{most_neg} / {most_pos}", "#148F77"),
            ("Chuỗi thời gian 31 ngày (01/2015)", f"{ts_n:,} mẫu".replace(",", "."), "#7D3C98"),
        ]
        for idx, (title, val, col) in enumerate(kpis):
            card = tk.Frame(kpi_frame, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
            card.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 6, 0))
            tk.Label(card, text=title, bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=12, pady=(8, 2))
            tk.Label(card, text=val, bg=BG_CARD, fg=col, font=("Segoe UI", 14, "bold")).pack(anchor="w", padx=12, pady=(0, 8))

        # Thanh chọn biểu đồ xu hướng
        ctrl_bar = tk.Frame(self.tab_trends, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
        ctrl_bar.pack(fill="x", pady=(0, 8))

        tk.Label(
            ctrl_bar,
            text="Chọn góc nhìn trực quan hóa:",
            bg=BG_CARD,
            fg=FG_TITLE,
            font=("Segoe UI", 10, "bold"),
        ).pack(side="left", padx=12, pady=8)

        self.chart_options = {
            "1. Xu hướng theo 10 lĩnh vực xã hội (UIT-ViCTSD)": ASSETS_DIR / "fig_3_7_domain_trends.png",
            "2. Diễn biến dư luận 31 ngày (Chuỗi thời gian)": ASSETS_DIR / "fig_3_10_timeseries_trend.png",
            "3. Đối chiếu Độc hại / Xây dựng & 6 chủ đề NMF": ASSETS_DIR / "fig_3_8_tox_con_nmf.png",
            "4. WordCloud từ khóa Tích cực vs Tiêu cực": ASSETS_DIR / "fig_3_9_wordclouds.png",
            "5. So sánh cảm xúc giữa các nền tảng MXH": ASSETS_DIR / "fig_3_11_channel_sentiment.png",
        }
        self.chart_var = tk.StringVar(value=list(self.chart_options.keys())[0])
        combo_chart = ttk.Combobox(
            ctrl_bar,
            textvariable=self.chart_var,
            values=list(self.chart_options.keys()),
            state="readonly",
            width=48,
            font=("Segoe UI", 10),
        )
        combo_chart.pack(side="left", padx=6, pady=8)
        combo_chart.bind("<<ComboboxSelected>>", lambda _e: self.display_selected_chart())

        # Khung hiển thị ảnh biểu đồ
        chart_card = tk.Frame(self.tab_trends, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
        chart_card.pack(fill="both", expand=True)
        self.lbl_chart_img = tk.Label(chart_card, bg=BG_CARD)
        self.lbl_chart_img.pack(fill="both", expand=True, padx=10, pady=10)

        self.display_selected_chart()

    def display_selected_chart(self):
        img_path = self.chart_options.get(self.chart_var.get())
        if not img_path or not img_path.exists():
            self.lbl_chart_img.configure(text="Không tìm thấy tệp biểu đồ. Vui lòng chạy src/generate_diagrams.py.", image="")
            return
        img = Image.open(img_path)
        img.thumbnail((1120, 490), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        self.dashboard_img_ref = photo
        self.lbl_chart_img.configure(image=photo, text="")

    # ==========================================================
    # LOGIC DỰ ĐOÁN & ĐỐI CHIẾU
    # ==========================================================
    def set_input_text(self, text: str, ref_label: str = "Chưa có nhãn đối chiếu"):
        self.txt_input.delete("1.0", "end")
        self.txt_input.insert("1.0", text)
        self.ref_label_var.set(ref_label)
        self.predict_sentiment()

    def clear_input(self):
        self.txt_input.delete("1.0", "end")
        self.lbl_cleaned.configure(text="(Chưa có dữ liệu tiền xử lý)")
        self.lbl_pred_class.configure(text="Chưa có dự đoán", fg=FG_TITLE)
        self.lbl_pred_conf.configure(text="Điểm dự đoán: --")
        self.ref_label_var.set("Chưa có nhãn đối chiếu")
        self.last_result = None
        for idx, (lbl_n, lbl_p, canvas, rect) in enumerate(self.bar_widgets):
            lbl_n.configure(text=f"Lớp {idx+1}")
            lbl_p.configure(text="0,00%")
            canvas.coords(rect, 0, 0, 0, 13)
        self._update_match_status()

    def predict_sentiment(self):
        raw_text = self.txt_input.get("1.0", "end").strip()
        if not raw_text:
            messagebox.showwarning("Chưa có bình luận", "Vui lòng nhập nội dung bình luận trước khi phân tích.")
            return

        cleaned = preprocess_comment(raw_text)
        if not cleaned:
            messagebox.showwarning("Nội dung không hợp lệ", "Bình luận không chứa từ khóa hợp lệ sau khi làm sạch.")
            return

        self.lbl_cleaned.configure(text=cleaned)
        probs = self.pipeline.predict_proba([cleaned])[0]
        order = np.argsort(probs)[::-1]

        top_idx = int(order[0])
        top_label = self.class_names[top_idx]
        top_prob = float(probs[top_idx]) * 100.0

        self.lbl_pred_class.configure(text=top_label, fg=COLOR_MAP.get(top_label, FG_TITLE))
        self.lbl_pred_conf.configure(
            text=f"Điểm dự đoán: {top_prob:.2f}%".replace(".", ","),
            fg=COLOR_MAP.get(top_label, "#148F77"),
        )

        # Cập nhật 3 thanh xác suất theo thứ tự giảm dần
        self.root.update_idletasks()
        for rank, cls_idx in enumerate(order):
            cname = self.class_names[int(cls_idx)]
            pct = float(probs[int(cls_idx)]) * 100.0
            lbl_n, lbl_p, canvas, rect = self.bar_widgets[rank]
            lbl_n.configure(text=cname)
            lbl_p.configure(text=f"{pct:.2f}%".replace(".", ","))
            cw = max(canvas.winfo_width(), 440)
            fill_w = max(2, int(cw * (pct / 100.0)))
            canvas.coords(rect, 0, 0, fill_w, 13)
            canvas.itemconfig(rect, fill=COLOR_MAP.get(cname, "#148F77") if rank == 0 else "#7F8C8D")

        self.last_result = {
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "text": raw_text,
            "cleaned_text": cleaned,
            "pred_label": top_label,
            "confidence_pct": round(top_prob, 2),
            "probs": {self.class_names[i]: round(float(probs[i]) * 100, 2) for i in range(len(self.class_names))},
        }
        self._update_match_status()

    def _update_match_status(self):
        ref = self.ref_label_var.get()
        if not self.last_result or ref == "Chưa có nhãn đối chiếu":
            self.lbl_match_title.configure(text="CHƯA ĐỐI CHIẾU", fg=FG_MUTED)
            self.lbl_match_desc.configure(
                text="Chọn nhãn đã được xác nhận từ tập kiểm thử hoặc người đánh giá để đối chiếu kết quả."
            )
            return

        if self.last_result["pred_label"] == ref:
            self.lbl_match_title.configure(text="KHỚP NHÃN ĐỐI CHIẾU", fg="#1E8449")
            self.lbl_match_desc.configure(
                text=f"Dự đoán ({self.last_result['pred_label']}) trùng khớp với nhãn đối chiếu bạn cung cấp ({ref})."
            )
        else:
            self.lbl_match_title.configure(text="KHÔNG KHỚP NHÃN", fg="#C0392B")
            self.lbl_match_desc.configure(
                text=f"Mô hình dự đoán '{self.last_result['pred_label']}', khác với nhãn đối chiếu '{ref}'. "
                     f"Trường hợp này có thể liên quan đến mỉa mai, ngữ cảnh ẩn hoặc từ vựng hiếm."
            )

    def save_prediction_csv(self):
        if not self.last_result:
            messagebox.showinfo("Chưa có kết quả", "Hãy thực hiện phân tích một bình luận trước khi lưu.")
            return

        ref = self.ref_label_var.get()
        if ref == "Chưa có nhãn đối chiếu":
            status = "Chưa đối chiếu"
        elif ref == self.last_result["pred_label"]:
            status = "Khớp nhãn"
        else:
            status = "Không khớp nhãn"

        file_exists = HISTORY_CSV_PATH.exists()
        with open(HISTORY_CSV_PATH, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["Thoi_gian", "Binh_luan", "Du_doan", "Diem_pct", "Nhan_doi_chieu", "Trang_thai"])
            writer.writerow([
                self.last_result["timestamp"],
                self.last_result["text"],
                self.last_result["pred_label"],
                self.last_result["confidence_pct"],
                ref,
                status,
            ])
        messagebox.showinfo("Đã lưu kết quả", f"Đã ghi lịch sử kiểm thử vào tệp:\n{HISTORY_CSV_PATH}")

    def analyze_csv_file(self):
        path = filedialog.askopenfilename(
            title="Chọn tệp CSV chứa cột bình luận (text / Comment / Content)",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            df = pd.read_csv(path)
            text_col = None
            for cand in ["text", "Comment", "Content", "Sentence", "comment", "binh_luan"]:
                if cand in df.columns:
                    text_col = cand
                    break
            if text_col is None:
                messagebox.showerror("Không tìm thấy cột văn bản", f"Các cột hiện có: {list(df.columns)}")
                return
            cleaned = df[text_col].fillna("").astype(str).apply(preprocess_comment)
            probs = self.pipeline.predict_proba(cleaned)
            preds = [self.class_names[i] for i in probs.argmax(axis=1)]
            df["Du_doan_cam_xuc"] = preds
            df["Do_tin_cay_pct"] = np.round(probs.max(axis=1) * 100, 2)

            out_path = Path(path).with_name(Path(path).stem + "_du_doan.csv")
            df.to_csv(out_path, index=False, encoding="utf-8-sig")
            counts = pd.Series(preds).value_counts().to_dict()
            summary_msg = (
                f"Đã phân tích xong {len(df):,} bình luận!\n\n"
                f"- Tích cực: {counts.get('Tích cực', 0):,}\n"
                f"- Trung lập: {counts.get('Trung lập', 0):,}\n"
                f"- Tiêu cực: {counts.get('Tiêu cực', 0):,}\n\n"
                f"Tệp kết quả đã lưu tại:\n{out_path}"
            )
            messagebox.showinfo("Hoàn tất phân tích hàng loạt", summary_msg)
        except Exception as exc:
            messagebox.showerror("Lỗi xử lý tệp CSV", f"Không thể phân tích tệp:\n{exc}")


def main():
    root = tk.Tk()
    SocialSentimentApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
