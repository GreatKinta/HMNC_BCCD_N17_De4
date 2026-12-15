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
    analyze_weekly_periodicity_r3,
    compute_fisher_scores,
    extract_domain_features,
    preprocess_sgcc_paper9,
    summarize_missing_by_label,
)
from src.hand_calc import print_six_samples, select_six_hand_calc_samples


def run_tv1_pipeline(seed: int) -> None:
    """Chạy phần dữ liệu, EDA, R1 (thống kê), đặc trưng B6.1–B6.2, R3 và xuất 6 mẫu B7."""
    ensure_output_dirs()
    print(f"[1/4] Đọc và sắp xếp cột ngày dữ liệu SGCC (SEED = {seed})...")
    df_sorted, dates = load_and_sort_sgcc()
    splits = split_sgcc_data(df_sorted, dates, seed=seed)

    summary = summarize_splits(splits, save_csv=True)
    print(summary.to_string(index=False))

    print("[2/4] Sinh 4 biểu đồ EDA trên tập train (B1.3)...")
    generate_eda_figures(splits)

    print("[3/4] Thống kê tỉ lệ thiếu (R1) & trích xuất đặc trưng nghiệp vụ trên tập train (B6)...")
    miss_df = summarize_missing_by_label(splits.X_seq_train, splits.y_train)
    miss_df.to_csv(TABLES_DIR / "tab_6_r1_missing_stats.csv", index=False, encoding="utf-8-sig")
    print(miss_df.to_string(index=False))

    df_feat_tr = extract_domain_features(splits.X_seq_train, dates)
    scaler = ZScoreScaler().fit(df_feat_tr.to_numpy())
    X_feat_tr_z = scaler.transform(df_feat_tr.to_numpy())

    fisher_df = compute_fisher_scores(X_feat_tr_z, splits.y_train, list(df_feat_tr.columns))
    fisher_df.to_csv(TABLES_DIR / "tab_3_1_fisher_ranking.csv", index=False, encoding="utf-8-sig")
    print("\nTop 5 đặc trưng theo tiêu chí Fisher (tập Train):")
    print(fisher_df.head(5).to_string(index=False))

    # Xuất 6 mẫu chuẩn cho Phụ lục A (B7)
    top2_names = fisher_df["Đặc trưng"].iloc[:2].tolist()
    top2_idx = [list(df_feat_tr.columns).index(c) for c in top2_names]
    X6, y6, idx6 = select_six_hand_calc_samples(X_feat_tr_z, splits.y_train, top2_idx, seed=seed)
    print_six_samples(X6, y6, idx6, top2_names)

    print("[4/4] Phân tích chu kỳ tuần R3 (heatmap + kiểm định Mann-Whitney)...")
    X_seq_tr_norm = preprocess_sgcc_paper9(splits.X_seq_train, tsr_k=2.0, minmax_per_customer=True)
    r3_df = analyze_weekly_periodicity_r3(X_seq_tr_norm, splits.y_train, dates, df_feat_tr, seed=seed)
    print(r3_df.to_string(index=False))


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
