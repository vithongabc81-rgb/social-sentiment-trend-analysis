# -*- coding: utf-8 -*-
"""
Chuẩn bị, làm sạch, lọc trùng lặp và phân chia dữ liệu cho đề tài:
"Phân tích cảm xúc và xu hướng dư luận xã hội từ bình luận mạng xã hội".

Ba bộ dữ liệu công khai được sử dụng:
1. UIT-VSMEC (Ho et al., 2020): Bình luận Facebook tiếng Việt có nhãn cảm xúc,
   dùng để huấn luyện, xác thực và kiểm thử mô hình phân loại 3 lớp cảm xúc.
2. UIT-ViCTSD (Nguyen et al., 2021): 10.000 bình luận dư luận trên 10 lĩnh vực xã hội,
   dùng để phân tích xu hướng dư luận theo chủ đề, tính xây dựng và ngôn từ độc hại.
3. Vietnamese Comment Sentiment (minhtoan, Hugging Face): Bình luận và bài đăng MXH
   có mốc thời gian đăng (Published Date) và kênh (Facebook, News, Forums, YouTube),
   dùng để phân tích biến động xu hướng dư luận theo chuỗi thời gian.
"""

import json
import os
import sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

from preprocessing import preprocess_comment, preprocess_for_topics, normalize_dedup_key

RAW_DIR = BASE_DIR / "data_raw"
PROC_DIR = BASE_DIR / "data_processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

# Ánh xạ 7 nhãn cảm xúc gốc của UIT-VSMEC về 3 lớp cực tính cảm xúc chuẩn
EMOTION_TO_SENTIMENT = {
    "Anger": "Tiêu cực",
    "Disgust": "Tiêu cực",
    "Sadness": "Tiêu cực",
    "Fear": "Tiêu cực",
    "Other": "Trung lập",
    "Surprise": "Trung lập",
    "Enjoyment": "Tích cực",
}

CLASS_NAMES = ["Tiêu cực", "Trung lập", "Tích cực"]
LABEL_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}

VICTSD_TOPIC_VI = {
    "ThoiSu": "Thời sự",
    "GiaoDuc": "Giáo dục",
    "SucKhoe": "Sức khỏe",
    "PhapLuat": "Pháp luật",
    "KinhDoanh": "Kinh doanh",
    "TheThao": "Thể thao",
    "GiaiTri": "Giải trí",
    "KhoaHoc": "Khoa học",
    "TheGioi": "Thế giới",
    "OtoXemay": "Ô tô - Xe máy",
}


def prepare_vsmec() -> dict:
    records = []
    for split in ["train", "valid", "test"]:
        path = RAW_DIR / f"vsmec_{split}.json"
        with open(path, encoding="utf-8") as f:
            items = json.load(f)
        for item in items:
            records.append({
                "text": str(item["Sentence"]).strip(),
                "emotion_raw": item["Emotion"],
                "orig_split": split,
            })

    df = pd.DataFrame(records)
    raw_total = len(df)

    # Loại bỏ mẫu rỗng và lọc trùng lặp tuyệt đối trước khi chia tập để chống rò rỉ dữ liệu
    df = df[df["text"].str.len() > 0].copy()
    df["dedup_key"] = df["text"].apply(normalize_dedup_key)
    df = df.drop_duplicates(subset=["dedup_key"], keep="first").reset_index(drop=True)

    df["sentiment"] = df["emotion_raw"].map(EMOTION_TO_SENTIMENT)
    df["label_id"] = df["sentiment"].map(LABEL_TO_ID)
    df["clean_text"] = df["text"].apply(preprocess_comment)
    df["topic_text"] = df["text"].apply(preprocess_for_topics)
    df["word_count"] = df["text"].str.split().str.len()

    # Loại bỏ những câu sau tiền xử lý hoàn toàn rỗng (nếu có)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
    dedup_total = len(df)

    # Chia tập phân tầng (Stratified): 70% Train, 15% Validation, 15% Test
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=42, stratify=df["label_id"]
    )
    valid_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=42, stratify=temp_df["label_id"]
    )

    train_df = train_df.reset_index(drop=True)
    valid_df = valid_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_df.to_csv(PROC_DIR / "train.csv", index=False, encoding="utf-8-sig")
    valid_df.to_csv(PROC_DIR / "valid.csv", index=False, encoding="utf-8-sig")
    test_df.to_csv(PROC_DIR / "test.csv", index=False, encoding="utf-8-sig")

    stats = {
        "raw_total": int(raw_total),
        "dedup_total": int(dedup_total),
        "duplicates_removed": int(raw_total - dedup_total),
        "splits": {
            "train": {
                "total": int(len(train_df)),
                "by_class": {c: int((train_df["sentiment"] == c).sum()) for c in CLASS_NAMES},
            },
            "valid": {
                "total": int(len(valid_df)),
                "by_class": {c: int((valid_df["sentiment"] == c).sum()) for c in CLASS_NAMES},
            },
            "test": {
                "total": int(len(test_df)),
                "by_class": {c: int((test_df["sentiment"] == c).sum()) for c in CLASS_NAMES},
            },
        },
        "emotion_counts": {k: int(v) for k, v in df["emotion_raw"].value_counts().items()},
        "avg_word_count": round(float(df["word_count"].mean()), 2),
        "median_word_count": int(df["word_count"].median()),
        "max_word_count": int(df["word_count"].max()),
    }
    return stats


def prepare_victsd() -> dict:
    dfs = []
    for sp in ["train", "valid", "test"]:
        d = pd.read_csv(RAW_DIR / f"victsd_{sp}.csv")
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    df = df.rename(columns={
        "Comment": "text",
        "Constructiveness": "constructiveness",
        "Toxicity": "toxicity",
        "Title": "article_title",
        "Topic": "topic_code",
    })
    df = df[["text", "constructiveness", "toxicity", "article_title", "topic_code"]].dropna(subset=["text"]).copy()
    raw_n = len(df)
    df["dedup_key"] = df["text"].apply(normalize_dedup_key)
    df = df.drop_duplicates(subset=["dedup_key"], keep="first").reset_index(drop=True)
    df["topic_vi"] = df["topic_code"].map(VICTSD_TOPIC_VI).fillna(df["topic_code"])
    df["clean_text"] = df["text"].apply(preprocess_comment)
    df["topic_text"] = df["text"].apply(preprocess_for_topics)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
    df.to_csv(PROC_DIR / "victsd_clean.csv", index=False, encoding="utf-8-sig")
    return {
        "raw_total": int(raw_n),
        "clean_total": int(len(df)),
        "topics": {k: int(v) for k, v in df["topic_vi"].value_counts().items()},
        "toxic_count": int((df["toxicity"] == 1).sum()),
        "constructive_count": int((df["constructiveness"] == 1).sum()),
    }


def prepare_timeseries() -> dict:
    df = pd.read_csv(RAW_DIR / "minhtoan_sentiment.csv", low_memory=False)
    raw_n = len(df)
    df = df.dropna(subset=["Content", "Published Date"]).copy()
    df["published_dt"] = pd.to_datetime(df["Published Date"], errors="coerce")
    df = df.dropna(subset=["published_dt"]).copy()

    # Chuẩn hóa kênh nguồn
    def norm_channel(ch: str) -> str:
        c = str(ch).strip().lower()
        if "facebook" in c:
            return "Facebook"
        if "youtube" in c:
            return "YouTube"
        if "forum" in c:
            return "Diễn đàn (Forums)"
        return "Báo điện tử & Khác"

    df["channel_group"] = df["Channel"].apply(norm_channel)
    df["dedup_key"] = df["Content"].apply(normalize_dedup_key)
    df = df.drop_duplicates(subset=["dedup_key"], keep="first").reset_index(drop=True)

    # Giữ tập chuỗi thời gian liên tục 31 ngày tháng 01/2015 để phân tích diễn biến hàng ngày
    df["date"] = df["published_dt"].dt.strftime("%Y-%m-%d")
    df["month"] = df["published_dt"].dt.strftime("%Y-%m")

    # Cắt ngắn bài đăng quá dài về 600 ký tự đầu để phù hợp phân tích dư luận dạng bình luận/trạng thái
    df["text"] = df["Content"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip().str.slice(0, 600)
    df["clean_text"] = df["text"].apply(preprocess_comment)
    df["topic_text"] = df["text"].apply(preprocess_for_topics)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)

    out_cols = ["ID", "date", "month", "channel_group", "Group", "text", "clean_text", "topic_text"]
    df[out_cols].to_csv(PROC_DIR / "social_timeseries_clean.csv", index=False, encoding="utf-8-sig")

    jan_df = df[df["month"] == "2015-01"]
    return {
        "raw_total": int(raw_n),
        "dedup_total": int(len(df)),
        "jan_2015_total": int(len(jan_df)),
        "jan_2015_days": int(jan_df["date"].nunique()),
        "nov_2015_total": int((df["month"] == "2015-11").sum()),
        "channels": {k: int(v) for k, v in df["channel_group"].value_counts().items()},
    }


def main():
    print("[1/3] Đang chuẩn bị dữ liệu UIT-VSMEC...")
    vsmec_stats = prepare_vsmec()
    print("  -> Xong:", json.dumps(vsmec_stats, ensure_ascii=False))

    print("[2/3] Đang chuẩn bị dữ liệu UIT-ViCTSD...")
    victsd_stats = prepare_victsd()
    print("  -> Xong:", json.dumps(victsd_stats, ensure_ascii=False))

    print("[3/3] Đang chuẩn bị dữ liệu chuỗi thời gian MXH...")
    ts_stats = prepare_timeseries()
    print("  -> Xong:", json.dumps(ts_stats, ensure_ascii=False))

    summary = {
        "vsmec": vsmec_stats,
        "victsd": victsd_stats,
        "timeseries": ts_stats,
    }
    with open(PROC_DIR / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\nHoàn tất chuẩn bị dữ liệu! Lưu thống kê tại:", PROC_DIR / "dataset_stats.json")


if __name__ == "__main__":
    main()
