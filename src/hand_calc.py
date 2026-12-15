"""Đối chiếu tính tay cho Phụ lục A (Khối B7 – dùng chung 6 mẫu cố định với SEED = 2043).

Quy tắc chọn mẫu bắt buộc của đề (trang 8):
    rng = np.random.default_rng(SEED)  # SEED = 2026 + 17 = 2043
    pos_idx = np.flatnonzero(y_train == 1)
    neg_idx = np.flatnonzero(y_train != 1)
    p = rng.choice(pos_idx, 3, replace=False)
    n = rng.choice(neg_idx, 3, replace=False)
    idx = [p[0], n[0], p[1], n[1], p[2], n[2]]  # thứ tự duyệt xen kẽ +, -, +, -, +, -
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from src.config import SEED


def select_six_hand_calc_samples(
    X_train_zscore: np.ndarray,
    y_train: np.ndarray,
    top2_feature_indices: List[int],
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Trích đúng 6 mẫu × 2 đặc trưng Fisher lớn nhất theo đúng đoạn mã đề bài."""
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_train == 1)
    neg_idx = np.flatnonzero(y_train != 1)
    p = rng.choice(pos_idx, 3, replace=False)
    n = rng.choice(neg_idx, 3, replace=False)
    idx = [int(p[0]), int(n[0]), int(p[1]), int(n[1]), int(p[2]), int(n[2])]

    X6 = np.asarray(X_train_zscore[idx][:, top2_feature_indices], dtype=np.float64)
    y6 = np.asarray(y_train[idx], dtype=np.int64)
    return X6, y6, idx


def print_six_samples(X6: np.ndarray, y6: np.ndarray, idx: List[int], feat_names: List[str]) -> None:
    """In bảng 6 mẫu làm tròn 4 chữ số thập phân để 3 thành viên cùng tính tay."""
    print(f"\n=== 6 MẪU TÍNH TAY PHỤ LỤC A (SEED = {SEED}) ===")
    print(f"Hai đặc trưng Fisher lớn nhất: {feat_names[0]}, {feat_names[1]}")
    print(f"{'STT':<4} {'TrainIdx':<10} {'y(0/1)':<8} {'y(±1)':<8} {'x1':>10} {'x2':>10}")
    for i in range(6):
        y01 = int(y6[i])
        ypm = 1 if y01 == 1 else -1
        print(f"{i+1:<4} {idx[i]:<10} {y01:<8} {ypm:<+8} {X6[i, 0]:>10.4f} {X6[i, 1]:>10.4f}")
    print("===============================================\n")
