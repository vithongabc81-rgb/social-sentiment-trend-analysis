# -*- coding: utf-8 -*-
"""
Huấn luyện, tinh chỉnh siêu tham số và đánh giá 4 mô hình Học máy truyền thống
cho bài toán phân loại cảm xúc bình luận mạng xã hội tiếng Việt (UIT-VSMEC).

Các mô hình so sánh:
1. Multinomial Naive Bayes (MultinomialNB)
2. Logistic Regression (Hồi quy Logistic đa lớp)
3. Linear Support Vector Machine (LinearSVC kết hợp hiệu chuẩn xác suất CalibratedClassifierCV)
4. Random Forest Classifier (Rừng ngẫu nhiên)

Quy trình tuân thủ chặt chẽ nguyên tắc không rò rỉ dữ liệu (No Data Leakage):
- TF-IDF chỉ fit trên tập train.
- Mọi lựa chọn siêu tham số và chọn mô hình tốt nhất chỉ dựa trên tập Validation.
- Tập Test được giữ độc lập hoàn toàn để đánh giá cuối cùng.
"""

import json
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

PROC_DIR = BASE_DIR / "data_processed"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["Tiêu cực", "Trung lập", "Tích cực"]


def build_feature_extractor() -> FeatureUnion:
    """Kết hợp TF-IDF mức từ (unigram + bigram) và mức chuỗi ký tự (char_wb 3-5)."""
    return FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=20000,
                min_df=2,
                max_df=0.95,
                sublinear_tf=True,
                token_pattern=r"(?u)\b\w+\b",
            ),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=25000,
                min_df=3,
                max_df=0.95,
                sublinear_tf=True,
            ),
        ),
    ])


def eval_predictions(y_true, y_pred, y_prob) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1, 2])),
    }


def run_ablation_raw(train_df, valid_df) -> dict:
    """Đánh giá mốc cơ sở (Baseline thô: chưa tiền xử lý MXH, chỉ dùng TF-IDF unigram)."""
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 1), max_features=15000, min_df=2)),
        ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
    ])
    pipe.fit(train_df["text"], train_df["label_id"])
    pv = pipe.predict(valid_df["text"])
    pb = pipe.predict_proba(valid_df["text"])
    res_lr = eval_predictions(valid_df["label_id"], pv, pb)

    pipe_nb = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 1), max_features=15000, min_df=2)),
        ("clf", MultinomialNB(alpha=1.0)),
    ])
    pipe_nb.fit(train_df["text"], train_df["label_id"])
    res_nb = eval_predictions(
        valid_df["label_id"],
        pipe_nb.predict(valid_df["text"]),
        pipe_nb.predict_proba(valid_df["text"]),
    )
    return {
        "raw_unigram_mnb": res_nb,
        "raw_unigram_logreg": res_lr,
    }


def main():
    train_df = pd.read_csv(PROC_DIR / "train.csv")
    valid_df = pd.read_csv(PROC_DIR / "valid.csv")
    test_df = pd.read_csv(PROC_DIR / "test.csv")

    X_train_text = train_df["clean_text"].fillna("")
    y_train = train_df["label_id"].values
    X_valid_text = valid_df["clean_text"].fillna("")
    y_valid = valid_df["label_id"].values
    X_test_text = test_df["clean_text"].fillna("")
    y_test = test_df["label_id"].values

    print("1. Chạy thử nghiệm đối chứng (Ablation - văn bản thô vs đã tiền xử lý)...")
    ablation = run_ablation_raw(train_df, valid_df)

    print("2. Trích xuất đặc trưng TF-IDF (Word 1-2 grams + Char_WB 3-5 grams)...")
    feat_union = build_feature_extractor()
    t0 = time.perf_counter()
    X_train = feat_union.fit_transform(X_train_text)
    X_valid = feat_union.transform(X_valid_text)
    X_test = feat_union.transform(X_test_text)
    tfidf_time = time.perf_counter() - t0
    print(f"   Kích thước ma trận đặc trưng: Train={X_train.shape}, Valid={X_valid.shape}, Test={X_test.shape} ({tfidf_time:.2f}s)")

    # Tinh chỉnh siêu tham số trên tập Validation cho 4 thuật toán Học máy
    candidates = {}

    # 2.1 Multinomial Naive Bayes
    print("3. Tinh chỉnh và huấn luyện Multinomial Naive Bayes...")
    best_mnb = None
    best_mnb_score = -1.0
    mnb_history = []
    for alpha in [0.1, 0.25, 0.5, 0.75, 1.0, 1.5]:
        t_start = time.perf_counter()
        clf = MultinomialNB(alpha=alpha)
        clf.fit(X_train, y_train)
        fit_t = time.perf_counter() - t_start
        val_m = eval_predictions(y_valid, clf.predict(X_valid), clf.predict_proba(X_valid))
        tr_m = eval_predictions(y_train, clf.predict(X_train), clf.predict_proba(X_train))
        mnb_history.append({"alpha": alpha, "train": tr_m, "valid": val_m})
        if val_m["macro_f1"] > best_mnb_score:
            best_mnb_score = val_m["macro_f1"]
            best_mnb = {
                "name": "Multinomial Naive Bayes",
                "short_name": "Naive Bayes",
                "params": {"alpha": alpha},
                "model": clf,
                "train_metrics": tr_m,
                "valid_metrics": val_m,
                "train_time_sec": round(fit_t, 3),
            }
    candidates["MultinomialNB"] = best_mnb

    # 2.2 Logistic Regression
    print("4. Tinh chỉnh và huấn luyện Logistic Regression...")
    best_lr = None
    best_lr_score = -1.0
    lr_c_curve = []
    for C in [0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]:
        for cw in [None, "balanced"]:
            t_start = time.perf_counter()
            clf = LogisticRegression(C=C, max_iter=1500, class_weight=cw, random_state=42)
            clf.fit(X_train, y_train)
            fit_t = time.perf_counter() - t_start
            val_m = eval_predictions(y_valid, clf.predict(X_valid), clf.predict_proba(X_valid))
            tr_m = eval_predictions(y_train, clf.predict(X_train), clf.predict_proba(X_train))
            if cw == "balanced":
                lr_c_curve.append({
                    "C": C,
                    "train_acc": tr_m["accuracy"],
                    "valid_acc": val_m["accuracy"],
                    "train_loss": tr_m["log_loss"],
                    "valid_loss": val_m["log_loss"],
                    "valid_macro_f1": val_m["macro_f1"],
                })
            if val_m["macro_f1"] > best_lr_score:
                best_lr_score = val_m["macro_f1"]
                best_lr = {
                    "name": "Logistic Regression",
                    "short_name": "Logistic Regression",
                    "params": {"C": C, "class_weight": str(cw)},
                    "model": clf,
                    "train_metrics": tr_m,
                    "valid_metrics": val_m,
                    "train_time_sec": round(fit_t, 3),
                }
    candidates["LogisticRegression"] = best_lr

    # 2.3 Linear SVM (CalibratedClassifierCV để xuất xác suất dự đoán hiệu chuẩn)
    print("5. Tinh chỉnh và huấn luyện Linear SVM (Calibrated LinearSVC)...")
    best_svm = None
    best_svm_score = -1.0
    svm_c_curve = []
    for C in [0.1, 0.25, 0.5, 1.0, 2.0]:
        for cw in [None, "balanced"]:
            t_start = time.perf_counter()
            base_svc = LinearSVC(C=C, class_weight=cw, random_state=42, max_iter=3000)
            clf = CalibratedClassifierCV(base_svc, method="sigmoid", cv=5)
            clf.fit(X_train, y_train)
            fit_t = time.perf_counter() - t_start
            val_m = eval_predictions(y_valid, clf.predict(X_valid), clf.predict_proba(X_valid))
            tr_m = eval_predictions(y_train, clf.predict(X_train), clf.predict_proba(X_train))
            if cw is None:
                svm_c_curve.append({
                    "C": C,
                    "train_acc": tr_m["accuracy"],
                    "valid_acc": val_m["accuracy"],
                    "train_loss": tr_m["log_loss"],
                    "valid_loss": val_m["log_loss"],
                    "valid_macro_f1": val_m["macro_f1"],
                })
            if val_m["macro_f1"] > best_svm_score:
                best_svm_score = val_m["macro_f1"]
                best_svm = {
                    "name": "Linear SVM (Calibrated)",
                    "short_name": "Linear SVM",
                    "params": {"C": C, "class_weight": str(cw), "calibration": "sigmoid (5-fold CV)"},
                    "model": clf,
                    "train_metrics": tr_m,
                    "valid_metrics": val_m,
                    "train_time_sec": round(fit_t, 3),
                }
    candidates["LinearSVM"] = best_svm

    # 2.4 Random Forest Classifier
    print("6. Tinh chỉnh và huấn luyện Random Forest...")
    best_rf = None
    best_rf_score = -1.0
    for md in [30, 60, None]:
        t_start = time.perf_counter()
        clf = RandomForestClassifier(
            n_estimators=250,
            max_depth=md,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        clf.fit(X_train, y_train)
        fit_t = time.perf_counter() - t_start
        val_m = eval_predictions(y_valid, clf.predict(X_valid), clf.predict_proba(X_valid))
        tr_m = eval_predictions(y_train, clf.predict(X_train), clf.predict_proba(X_train))
        if val_m["macro_f1"] > best_rf_score:
            best_rf_score = val_m["macro_f1"]
            best_rf = {
                "name": "Random Forest",
                "short_name": "Random Forest",
                "params": {"n_estimators": 250, "max_depth": str(md), "min_samples_leaf": 2, "class_weight": "balanced"},
                "model": clf,
                "train_metrics": tr_m,
                "valid_metrics": val_m,
                "train_time_sec": round(fit_t, 3),
            }
    candidates["RandomForest"] = best_rf

    print("\n=== TỔNG HỢP KẾT QUẢ TRÊN TẬP VALIDATION ===")
    for k, v in candidates.items():
        vm = v["valid_metrics"]
        print(
            f"  {v['name']:25s} | Val Acc={vm['accuracy']*100:5.2f}% | "
            f"Macro F1={vm['macro_f1']*100:5.2f}% | Weighted F1={vm['weighted_f1']*100:5.2f}% | "
            f"Val Loss={vm['log_loss']:.4f} | Params={v['params']}"
        )

    # Chọn mô hình tốt nhất strictly theo Validation Macro F1 (và phá hòa bằng Val Log-Loss thấp hơn)
    best_key = max(
        candidates.keys(),
        key=lambda k: (candidates[k]["valid_metrics"]["macro_f1"], -candidates[k]["valid_metrics"]["log_loss"]),
    )
    best_entry = candidates[best_key]
    print(f"\n==> MÔ HÌNH ĐƯỢC CHỌN THEO VALIDATION: {best_entry['name']} ({best_entry['params']})")

    # Xây dựng đường cong học tập (Learning Curve) cho mô hình tốt nhất trên tập Train & Validation
    print("7. Tính toán đường cong học tập (Learning Curve) cho mô hình tốt nhất...")
    fractions = [0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 1.00]
    learning_curve_records = []
    rng = np.random.RandomState(42)
    perm_idx = rng.permutation(len(train_df))

    def clone_best_estimator():
        p = best_entry["params"]
        if best_key == "LogisticRegression":
            cw = None if p["class_weight"] == "None" else p["class_weight"]
            return LogisticRegression(C=p["C"], max_iter=1500, class_weight=cw, random_state=42)
        if best_key == "LinearSVM":
            cw = None if p["class_weight"] == "None" else p["class_weight"]
            return CalibratedClassifierCV(LinearSVC(C=p["C"], class_weight=cw, random_state=42, max_iter=3000), method="sigmoid", cv=5)
        if best_key == "MultinomialNB":
            return MultinomialNB(alpha=p["alpha"])
        md = None if p["max_depth"] == "None" else int(p["max_depth"])
        return RandomForestClassifier(n_estimators=250, max_depth=md, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1)

    for frac in fractions:
        n_sub = max(100, int(len(train_df) * frac))
        sub_idx = perm_idx[:n_sub]
        sub_df = train_df.iloc[sub_idx]
        sub_pipe = Pipeline([
            ("features", build_feature_extractor()),
            ("clf", clone_best_estimator()),
        ])
        sub_pipe.fit(sub_df["clean_text"].fillna(""), sub_df["label_id"].values)
        tr_p = sub_pipe.predict(sub_df["clean_text"].fillna(""))
        tr_pb = sub_pipe.predict_proba(sub_df["clean_text"].fillna(""))
        va_p = sub_pipe.predict(X_valid_text)
        va_pb = sub_pipe.predict_proba(X_valid_text)
        tr_m = eval_predictions(sub_df["label_id"].values, tr_p, tr_pb)
        va_m = eval_predictions(y_valid, va_p, va_pb)
        learning_curve_records.append({
            "fraction": frac,
            "n_samples": int(n_sub),
            "train_acc": tr_m["accuracy"],
            "valid_acc": va_m["accuracy"],
            "train_macro_f1": tr_m["macro_f1"],
            "valid_macro_f1": va_m["macro_f1"],
            "train_loss": tr_m["log_loss"],
            "valid_loss": va_m["log_loss"],
        })

    # Tạo Pipeline hoàn chỉnh cho mô hình tốt nhất và lưu ra đĩa
    final_pipeline = Pipeline([
        ("features", feat_union),
        ("clf", best_entry["model"]),
    ])

    # Đo thời gian suy luận trên tập test
    t_inf0 = time.perf_counter()
    test_pred = final_pipeline.predict(X_test_text)
    test_prob = final_pipeline.predict_proba(X_test_text)
    inf_total_sec = time.perf_counter() - t_inf0
    avg_inf_ms = (inf_total_sec / len(test_df)) * 1000.0

    test_metrics = eval_predictions(y_test, test_pred, test_prob)
    cm = confusion_matrix(y_test, test_pred, labels=[0, 1, 2])
    cls_rep = classification_report(
        y_test, test_pred, labels=[0, 1, 2], target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )

    # Cũng tính kết quả test của các mô hình còn lại để tham khảo so sánh đầy đủ
    all_models_summary = {}
    for k, v in candidates.items():
        pipe_k = Pipeline([("features", feat_union), ("clf", v["model"])])
        tk_pred = pipe_k.predict(X_test_text)
        tk_prob = pipe_k.predict_proba(X_test_text)
        all_models_summary[k] = {
            "name": v["name"],
            "short_name": v["short_name"],
            "params": v["params"],
            "train_time_sec": v["train_time_sec"],
            "train_metrics": v["train_metrics"],
            "valid_metrics": v["valid_metrics"],
            "test_metrics": eval_predictions(y_test, tk_pred, tk_prob),
        }

    # Lưu bảng dự đoán từng mẫu test ra CSV để đối chiếu hoàn toàn minh bạch
    test_out = test_df[["text", "emotion_raw", "sentiment", "label_id"]].copy()
    test_out["pred_id"] = test_pred
    test_out["pred_sentiment"] = [CLASS_NAMES[i] for i in test_pred]
    test_out["prob_tieu_cuc"] = np.round(test_prob[:, 0], 6)
    test_out["prob_trung_lap"] = np.round(test_prob[:, 1], 6)
    test_out["prob_tich_cuc"] = np.round(test_prob[:, 2], 6)
    test_out["max_prob"] = np.round(test_prob.max(axis=1), 6)
    test_out["is_correct"] = test_out["label_id"] == test_out["pred_id"]
    test_out.to_csv(PROC_DIR / "test_predictions.csv", index=False, encoding="utf-8-sig")

    # Phân tích lỗi theo nhãn cảm xúc gốc (7 cảm xúc UIT-VSMEC)
    err_by_emotion = {}
    for emo, grp in test_out.groupby("emotion_raw"):
        n_tot = int(len(grp))
        n_ok = int(grp["is_correct"].sum())
        err_by_emotion[emo] = {
            "total": n_tot,
            "correct": n_ok,
            "wrong": n_tot - n_ok,
            "accuracy": round(n_ok / n_tot, 4) if n_tot else 0.0,
        }

    # Trích xuất các đặc trưng từ vựng trọng số cao nhất từ Logistic Regression (để giải thích mô hình)
    word_vec = feat_union.transformer_list[0][1]
    word_names = word_vec.get_feature_names_out()
    n_word = len(word_names)
    lr_coef = candidates["LogisticRegression"]["model"].coef_[:, :n_word]
    top_features_by_class = {}
    for cid, cname in enumerate(CLASS_NAMES):
        top_idx = np.argsort(lr_coef[cid])[::-1][:15]
        top_features_by_class[cname] = [
            {"term": str(word_names[i]), "weight": round(float(lr_coef[cid][i]), 4)}
            for i in top_idx
        ]

    # Lưu mô hình và danh sách nhãn
    model_path = MODEL_DIR / "sentiment_pipeline.joblib"
    joblib.dump(final_pipeline, model_path, compress=3)
    model_size_mb = model_path.stat().st_size / (1024 * 1024)

    with open(MODEL_DIR / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(CLASS_NAMES, f, ensure_ascii=False, indent=2)

    # Trích 8 ví dụ phân loại sai tiêu biểu từ tập Test để phân tích lỗi trong báo cáo
    wrong_df = test_out[~test_out["is_correct"]].sort_values("max_prob", ascending=False)
    sample_errors = []
    for _, r in wrong_df.head(12).iterrows():
        sample_errors.append({
            "text": r["text"],
            "emotion_raw": r["emotion_raw"],
            "true_label": r["sentiment"],
            "pred_label": r["pred_sentiment"],
            "confidence": round(float(r["max_prob"]), 4),
        })

    summary = {
        "feature_matrix": {
            "n_train": int(X_train.shape[0]),
            "n_valid": int(X_valid.shape[0]),
            "n_test": int(X_test.shape[0]),
            "n_features_total": int(X_train.shape[1]),
            "n_word_features": int(n_word),
            "n_char_features": int(X_train.shape[1] - n_word),
            "tfidf_fit_sec": round(tfidf_time, 3),
        },
        "ablation_valid": ablation,
        "models": all_models_summary,
        "best_model_key": best_key,
        "best_model_name": best_entry["name"],
        "best_model_params": best_entry["params"],
        "model_file_size_mb": round(model_size_mb, 2),
        "test_evaluation": {
            "n_test": int(len(test_df)),
            "n_correct": int((test_pred == y_test).sum()),
            "n_wrong": int((test_pred != y_test).sum()),
            "overall": test_metrics,
            "per_class": {
                cname: {
                    "support": int(cls_rep[cname]["support"]),
                    "precision": round(float(cls_rep[cname]["precision"]), 4),
                    "recall": round(float(cls_rep[cname]["recall"]), 4),
                    "f1": round(float(cls_rep[cname]["f1-score"]), 4),
                }
                for cname in CLASS_NAMES
            },
            "confusion_matrix": cm.tolist(),
            "inference_total_sec": round(inf_total_sec, 4),
            "avg_inference_ms": round(avg_inf_ms, 4),
            "error_by_raw_emotion": err_by_emotion,
            "sample_errors": sample_errors,
        },
        "learning_curve": learning_curve_records,
        "lr_c_curve": lr_c_curve,
        "svm_c_curve": svm_c_curve,
        "top_features_by_class": top_features_by_class,
    }

    with open(MODEL_DIR / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== KẾT QUẢ KIỂM THỬ MÔ HÌNH TỐT NHẤT TRÊN TẬP TEST ===")
    print(f"  Mô hình: {best_entry['name']}")
    print(f"  Số mẫu Test: {len(test_df)} | Đúng: {summary['test_evaluation']['n_correct']} | Sai: {summary['test_evaluation']['n_wrong']}")
    print(f"  Accuracy: {test_metrics['accuracy']*100:.2f}% | Macro F1: {test_metrics['macro_f1']*100:.2f}% | Weighted F1: {test_metrics['weighted_f1']*100:.2f}% | Log-Loss: {test_metrics['log_loss']:.4f}")
    print(f"  Thời gian suy luận TB: {avg_inf_ms:.3f} ms/bình luận | Dung lượng tệp mô hình: {model_size_mb:.2f} MB")
    print("  Ma trận nhầm lẫn (hàng=thực tế, cột=dự đoán [Tiêu cực, Trung lập, Tích cực]):")
    print(cm)
    print("\nHoàn tất huấn luyện và lưu kết quả tại:", MODEL_DIR / "training_summary.json")


if __name__ == "__main__":
    main()
