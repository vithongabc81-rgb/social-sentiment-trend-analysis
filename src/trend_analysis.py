# -*- coding: utf-8 -*-
"""
Phân tích xu hướng dư luận xã hội dựa trên mô hình phân loại cảm xúc tốt nhất đã huấn luyện:
1. Phân tích xu hướng dư luận theo 10 lĩnh vực xã hội (UIT-ViCTSD: 9.928 bình luận).
2. Đối chiếu cảm xúc với ngôn từ độc hại (Toxicity) và tính xây dựng (Constructiveness).
3. Khai phá chủ đề dư luận bằng phân rã ma trận không âm (NMF Topic Modeling) & Top từ khóa khen/chê.
4. Phân tích diễn biến cảm xúc dư luận theo chuỗi thời gian (31 ngày liên tiếp) và theo nền tảng MXH.
"""

import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

PROC_DIR = BASE_DIR / "data_processed"
MODEL_DIR = BASE_DIR / "models"


def extract_top_keywords(texts: pd.Series, top_n: int = 20) -> list:
    """Trích xuất top từ/cụm từ nổi bật theo điểm TF-IDF trung bình."""
    clean_series = texts.fillna("").astype(str)
    clean_series = clean_series[clean_series.str.len() > 2]
    if len(clean_series) < 5:
        return []
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, min_df=3, max_df=0.85, sublinear_tf=True)
    X = vec.fit_transform(clean_series)
    scores = np.asarray(X.mean(axis=0)).ravel()
    terms = vec.get_feature_names_out()
    top_idx = np.argsort(scores)[::-1][:top_n]
    return [{"term": str(terms[i]), "score": round(float(scores[i]), 5)} for i in top_idx]


def run_nmf_topics(df: pd.DataFrame, n_topics: int = 6) -> list:
    """Khai phá các chủ đề thảo luận nổi bật bằng thuật toán NMF trên ma trận TF-IDF."""
    texts = df["topic_text"].fillna("").astype(str)
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, min_df=5, max_df=0.80, sublinear_tf=True)
    X = vec.fit_transform(texts)
    nmf = NMF(n_components=n_topics, random_state=42, init="nndsvda", max_iter=400)
    W = nmf.fit_transform(X)
    H = nmf.components_
    terms = vec.get_feature_names_out()

    assigned = W.argmax(axis=1)
    df_tmp = df.copy()
    df_tmp["nmf_topic"] = assigned

    topics_out = []
    for t_idx in range(n_topics):
        top_word_idx = np.argsort(H[t_idx])[::-1][:8]
        top_words = [str(terms[i]) for i in top_word_idx]
        sub = df_tmp[df_tmp["nmf_topic"] == t_idx]
        n_doc = int(len(sub))
        if n_doc == 0:
            continue
        pct_neg = round(float((sub["pred_sentiment"] == "Tiêu cực").mean() * 100), 2)
        pct_neu = round(float((sub["pred_sentiment"] == "Trung lập").mean() * 100), 2)
        pct_pos = round(float((sub["pred_sentiment"] == "Tích cực").mean() * 100), 2)
        top_domain = sub["topic_vi"].value_counts().index[0]
        topics_out.append({
            "topic_id": t_idx + 1,
            "keywords": top_words,
            "n_comments": n_doc,
            "dominant_domain": str(top_domain),
            "pct_tieu_cuc": pct_neg,
            "pct_trung_lap": pct_neu,
            "pct_tich_cuc": pct_pos,
            "net_sentiment": round(pct_pos - pct_neg, 2),
        })
    return topics_out


def main():
    pipeline = joblib.load(MODEL_DIR / "sentiment_pipeline.joblib")
    with open(MODEL_DIR / "class_names.json", encoding="utf-8") as f:
        class_names = json.load(f)

    # =========================================================
    # 1. PHÂN TÍCH XU HƯỚNG DƯ LUẬN TRÊN 10 LĨNH VỰC (UIT-ViCTSD)
    # =========================================================
    print("[1/2] Đang phân tích xu hướng dư luận trên 10 lĩnh vực xã hội (UIT-ViCTSD)...")
    vdf = pd.read_csv(PROC_DIR / "victsd_clean.csv")
    v_probs = pipeline.predict_proba(vdf["clean_text"].fillna(""))
    v_preds = v_probs.argmax(axis=1)

    vdf["pred_id"] = v_preds
    vdf["pred_sentiment"] = [class_names[i] for i in v_preds]
    vdf["prob_tieu_cuc"] = np.round(v_probs[:, 0], 4)
    vdf["prob_trung_lap"] = np.round(v_probs[:, 1], 4)
    vdf["prob_tich_cuc"] = np.round(v_probs[:, 2], 4)
    vdf["confidence"] = np.round(v_probs.max(axis=1), 4)
    vdf.to_csv(PROC_DIR / "victsd_trends.csv", index=False, encoding="utf-8-sig")

    # Thống kê tổng thể trên UIT-ViCTSD
    overall_dist = {
        c: {
            "count": int((vdf["pred_sentiment"] == c).sum()),
            "pct": round(float((vdf["pred_sentiment"] == c).mean() * 100), 2),
        }
        for c in class_names
    }

    # Thống kê theo từng lĩnh vực xã hội
    domain_rows = []
    for dom, grp in vdf.groupby("topic_vi"):
        n = int(len(grp))
        c_neg = int((grp["pred_sentiment"] == "Tiêu cực").sum())
        c_neu = int((grp["pred_sentiment"] == "Trung lập").sum())
        c_pos = int((grp["pred_sentiment"] == "Tích cực").sum())
        p_neg = round(c_neg / n * 100, 2)
        p_neu = round(c_neu / n * 100, 2)
        p_pos = round(c_pos / n * 100, 2)
        tox_rate = round(float(grp["toxicity"].mean() * 100), 2)
        con_rate = round(float(grp["constructiveness"].mean() * 100), 2)
        domain_rows.append({
            "domain": str(dom),
            "total": n,
            "tieu_cuc": c_neg,
            "trung_lap": c_neu,
            "tich_cuc": c_pos,
            "pct_tieu_cuc": p_neg,
            "pct_trung_lap": p_neu,
            "pct_tich_cuc": p_pos,
            "net_sentiment": round(p_pos - p_neg, 2),
            "toxicity_pct": tox_rate,
            "constructiveness_pct": con_rate,
        })
    domain_rows.sort(key=lambda x: x["net_sentiment"])

    # Đối chiếu cảm xúc với Toxicity và Constructiveness
    tox_by_sent = {}
    con_by_sent = {}
    for c in class_names:
        sub = vdf[vdf["pred_sentiment"] == c]
        tox_by_sent[c] = round(float(sub["toxicity"].mean() * 100), 2)
        con_by_sent[c] = round(float(sub["constructiveness"].mean() * 100), 2)

    # Khai phá chủ đề bằng NMF & từ khóa khen/chê
    nmf_topics = run_nmf_topics(vdf, n_topics=6)
    pos_keywords = extract_top_keywords(vdf.loc[vdf["pred_sentiment"] == "Tích cực", "topic_text"], top_n=25)
    neg_keywords = extract_top_keywords(vdf.loc[vdf["pred_sentiment"] == "Tiêu cực", "topic_text"], top_n=25)

    # =========================================================
    # 2. PHÂN TÍCH DIỄN BIẾN XU HƯỚNG THEO CHUỖI THỜI GIAN
    # =========================================================
    print("[2/2] Đang phân tích xu hướng dư luận theo chuỗi thời gian & nền tảng...")
    tdf = pd.read_csv(PROC_DIR / "social_timeseries_clean.csv")
    t_probs = pipeline.predict_proba(tdf["clean_text"].fillna(""))
    t_preds = t_probs.argmax(axis=1)

    tdf["pred_id"] = t_preds
    tdf["pred_sentiment"] = [class_names[i] for i in t_preds]
    tdf["prob_tieu_cuc"] = np.round(t_probs[:, 0], 4)
    tdf["prob_trung_lap"] = np.round(t_probs[:, 1], 4)
    tdf["prob_tich_cuc"] = np.round(t_probs[:, 2], 4)
    tdf["confidence"] = np.round(t_probs.max(axis=1), 4)
    tdf.to_csv(PROC_DIR / "timeseries_trends.csv", index=False, encoding="utf-8-sig")

    # Chuỗi thời gian 31 ngày liên tiếp tháng 01/2015
    jan_df = tdf[tdf["month"] == "2015-01"].copy()
    daily_rows = []
    for dt_str, grp in jan_df.groupby("date"):
        n = int(len(grp))
        c_neg = int((grp["pred_sentiment"] == "Tiêu cực").sum())
        c_neu = int((grp["pred_sentiment"] == "Trung lập").sum())
        c_pos = int((grp["pred_sentiment"] == "Tích cực").sum())
        p_neg = round(c_neg / n * 100, 2)
        p_neu = round(c_neu / n * 100, 2)
        p_pos = round(c_pos / n * 100, 2)
        daily_rows.append({
            "date": str(dt_str),
            "total": n,
            "tieu_cuc": c_neg,
            "trung_lap": c_neu,
            "tich_cuc": c_pos,
            "pct_tieu_cuc": p_neg,
            "pct_trung_lap": p_neu,
            "pct_tich_cuc": p_pos,
            "net_sentiment": round(p_pos - p_neg, 2),
        })
    daily_rows.sort(key=lambda x: x["date"])

    # Tính trung bình trượt 3 ngày và phát hiện ngày cao điểm (z-score > 1.5 theo lượng thảo luận hoặc % tiêu cực)
    totals = np.array([r["total"] for r in daily_rows], dtype=float)
    negs = np.array([r["pct_tieu_cuc"] for r in daily_rows], dtype=float)
    nss = np.array([r["net_sentiment"] for r in daily_rows], dtype=float)
    ma3_nss = pd.Series(nss).rolling(3, min_periods=1).mean().round(2).tolist()
    vol_mean, vol_std = float(totals.mean()), float(totals.std(ddof=0) or 1.0)
    neg_mean, neg_std = float(negs.mean()), float(negs.std(ddof=0) or 1.0)

    spike_days = []
    for idx, r in enumerate(daily_rows):
        r["ma3_net_sentiment"] = ma3_nss[idx]
        z_vol = (r["total"] - vol_mean) / vol_std
        z_neg = (r["pct_tieu_cuc"] - neg_mean) / neg_std
        r["z_volume"] = round(float(z_vol), 2)
        r["z_negative"] = round(float(z_neg), 2)
        if z_vol >= 1.5 or z_neg >= 1.5:
            spike_days.append({
                "date": r["date"],
                "total": r["total"],
                "pct_tieu_cuc": r["pct_tieu_cuc"],
                "pct_tich_cuc": r["pct_tich_cuc"],
                "z_volume": r["z_volume"],
                "z_negative": r["z_negative"],
            })

    # So sánh theo kênh nền tảng MXH
    channel_rows = []
    for ch, grp in tdf.groupby("channel_group"):
        n = int(len(grp))
        p_neg = round(float((grp["pred_sentiment"] == "Tiêu cực").mean() * 100), 2)
        p_neu = round(float((grp["pred_sentiment"] == "Trung lập").mean() * 100), 2)
        p_pos = round(float((grp["pred_sentiment"] == "Tích cực").mean() * 100), 2)
        channel_rows.append({
            "channel": str(ch),
            "total": n,
            "pct_tieu_cuc": p_neg,
            "pct_trung_lap": p_neu,
            "pct_tich_cuc": p_pos,
            "net_sentiment": round(p_pos - p_neg, 2),
        })
    channel_rows.sort(key=lambda x: -x["total"])

    summary = {
        "victsd_total": int(len(vdf)),
        "victsd_overall_sentiment": overall_dist,
        "domains": domain_rows,
        "toxicity_rate_by_sentiment": tox_by_sent,
        "constructiveness_rate_by_sentiment": con_by_sent,
        "nmf_topics": nmf_topics,
        "positive_keywords": pos_keywords,
        "negative_keywords": neg_keywords,
        "timeseries_total": int(len(tdf)),
        "jan_2015_total": int(len(jan_df)),
        "daily_jan_2015": daily_rows,
        "spike_days": spike_days,
        "channels": channel_rows,
    }

    with open(MODEL_DIR / "trend_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== TÓM TẮT XU HƯỚNG DƯ LUẬN (UIT-ViCTSD) ===")
    print("  Phân bố tổng thể:", overall_dist)
    print("  Tỷ lệ Toxicity theo cảm xúc dự đoán:", tox_by_sent)
    print("  Tỷ lệ Constructiveness theo cảm xúc dự đoán:", con_by_sent)
    print("  Lĩnh vực tiêu cực nhất:", domain_rows[0]["domain"], f"({domain_rows[0]['pct_tieu_cuc']}% Tiêu cực, NSS={domain_rows[0]['net_sentiment']})")
    print("  Lĩnh vực tích cực nhất:", domain_rows[-1]["domain"], f"({domain_rows[-1]['pct_tich_cuc']}% Tích cực, NSS={domain_rows[-1]['net_sentiment']})")
    print("  Số ngày cao điểm biến động (Jan 2015):", len(spike_days), spike_days)
    print("\nHoàn tất phân tích xu hướng! Lưu tại:", MODEL_DIR / "trend_summary.json")


if __name__ == "__main__":
    main()
