"""Điểm vào chính chạy lại toàn bộ thí nghiệm Nhóm 17 – Đề 4 (Phụ lục 2).

Cách chạy:
    python run_all.py --seed 2043
"""

from __future__ import annotations

import argparse
import time

from src.config import SEED, TABLES_DIR, ensure_output_dirs
from src.data_prep import generate_eda_figures, load_and_sort_sgcc, split_sgcc_data, summarize_splits
from src.features import (
    ZScoreScaler,
    analyze_feature_correlations,
    analyze_weekly_periodicity_r3,
    compute_fisher_scores,
    extract_domain_features,
    preprocess_sgcc_paper9,
    run_lda_and_feature_selection_b64,
    run_pca_analysis_b63,
    summarize_missing_by_label,
)
from src.hand_calc import compute_b73_pca_lda, print_six_samples, select_six_hand_calc_samples


def run_tv1_pipeline(seed: int) -> None:
    """Chạy toàn bộ phần TV1: B1 (EDA & chia tập), R1, B6.1–B6.4 (Đặc trưng, PCA, LDA), R3 và B7.3."""
    ensure_output_dirs()
    print(f"[1/6] Đọc và sắp xếp cột ngày dữ liệu SGCC (SEED = {seed})...")
    df_sorted, dates = load_and_sort_sgcc()
    splits = split_sgcc_data(df_sorted, dates, seed=seed)

    summary = summarize_splits(splits, save_csv=True)
    print(summary.to_string(index=False))

    print("[2/6] Sinh 4 biểu đồ EDA trên tập train (B1.3)...")
    generate_eda_figures(splits)

    print("[3/6] Thống kê tỉ lệ thiếu (R1), trích xuất 14 đặc trưng & tương quan (B6.1–B6.2)...")
    miss_df = summarize_missing_by_label(splits.X_seq_train, splits.y_train)
    miss_df.to_csv(TABLES_DIR / "tab_6_r1_missing_stats.csv", index=False, encoding="utf-8-sig")
    print(miss_df.to_string(index=False))

    df_feat_tr = extract_domain_features(splits.X_seq_train, dates)
    pairs_df = analyze_feature_correlations(df_feat_tr, threshold=0.85)
    print("\nCác cặp đặc trưng tương quan cao (|r| >= 0,85):")
    print(pairs_df.to_string(index=False) if len(pairs_df) else "Không có cặp nào >= 0,85.")

    scaler = ZScoreScaler().fit(df_feat_tr.to_numpy())
    X_feat_tr_z = scaler.transform(df_feat_tr.to_numpy())

    fisher_df = compute_fisher_scores(X_feat_tr_z, splits.y_train, list(df_feat_tr.columns))
    fisher_df.to_csv(TABLES_DIR / "tab_3_1_fisher_ranking.csv", index=False, encoding="utf-8-sig")
    print("\nTop 5 đặc trưng theo tiêu chí Fisher (tập Train):")
    print(fisher_df.head(5).to_string(index=False))

    print("[4/6] PCA tự cài trên chuỗi tiêu thụ (B6.3) & đối chiếu sklearn (<= 10^-6)...")
    X_seq_tr_norm = preprocess_sgcc_paper9(splits.X_seq_train, tsr_k=2.0, minmax_per_customer=True)
    X_seq_va_norm = preprocess_sgcc_paper9(splits.X_seq_val, tsr_k=2.0, minmax_per_customer=True)
    _, pca_df, k_80 = run_pca_analysis_b63(X_seq_tr_norm, X_seq_va_norm, dates)
    print(pca_df.to_string(index=False))
    print(f"Số thành phần chính đạt >= 80% phương sai tích lũy: k = {k_80}")

    print("[5/6] LDA tự cài & Chọn đặc trưng theo 2 họ (B6.4) + Chu kỳ tuần (R3)...")
    _, selected_dict, sel_df = run_lda_and_feature_selection_b64(
        X_feat_tr_z, splits.y_train, list(df_feat_tr.columns), df_feat_tr, seed=seed
    )
    print(sel_df.to_string(index=False))
    print("Đặc trưng giữ (Lọc Fisher):", selected_dict["filter_fisher"])
    print("Đặc trưng giữ (Nhúng L1)  :", selected_dict["embedded_l1"])

    r3_df = analyze_weekly_periodicity_r3(X_seq_tr_norm, splits.y_train, dates, df_feat_tr, seed=seed)
    print("\nKết quả kiểm định tính chu kỳ tuần (R3):")
    print(r3_df.to_string(index=False))

    print("[6/6] Xuất 6 mẫu chuẩn & Tính đối chiếu chi tiết B7.3 (PCA & LDA)...")
    top2_names = fisher_df["Đặc trưng"].iloc[:2].tolist()
    top2_idx = [list(df_feat_tr.columns).index(c) for c in top2_names]
    X6, y6, idx6 = select_six_hand_calc_samples(X_feat_tr_z, splits.y_train, top2_idx, seed=seed)
    print_six_samples(X6, y6, idx6, top2_names)
    compute_b73_pca_lda(X6, y6, top2_names, save_txt=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy lại toàn bộ kết quả Nhóm 17 – Đề 4 (SGCC).")
    parser.add_argument("--seed", type=int, default=SEED, help="Hạt giống ngẫu nhiên (mặc định 2043).")
    args = parser.parse_args()

    t0 = time.time()
    run_tv1_pipeline(seed=args.seed)
    # TODO: Sau khi TV1 hoàn thiện CustomPCA/CustomLDA, TV2 hoàn thiện optim_linear/perceptron/R4,
    # và TV3 hoàn thiện mlp/evaluate/B9, gọi tiếp các hàm tương ứng tại đây.
    elapsed = time.time() - t0
    print(f"\n[Hoàn tất phần TV1 hiện có] Thời gian chạy: {elapsed:.1f} giây.")


if __name__ == "__main__":
    main()
