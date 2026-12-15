"""TV3 – Các chỉ số đánh giá (MAP@N, Precision@N, Recall@N, ROC-AUC), Bootstrap và R2.

Định nghĩa MAP@N chuẩn của Đề 4 (Mục 4.5d, trang 18):
    Sắp xếp khách hàng theo điểm nghi vấn giảm dần; r_i = 1 nếu KH thứ i trộm điện, ngược lại 0;
    P@i = (r_1 + ... + r_i) / i;
    MAP@N = (Σ_{i<=N} r_i * P@i) / (Σ_{i<=N} r_i).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def map_at_n(y_true: np.ndarray, y_score: np.ndarray, n: int) -> float:
    """Tính MAP@N theo đúng công thức của Đề 4."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(-y_score, kind="mergesort")
    top_r = y_true[order[:n]]
    n_pos_top = int(np.sum(top_r))
    if n_pos_top == 0:
        return 0.0
    ranks = np.arange(1, len(top_r) + 1, dtype=np.float64)
    prec_at_i = np.cumsum(top_r) / ranks
    return float(np.sum(top_r * prec_at_i) / n_pos_top)


def precision_recall_at_n(y_true: np.ndarray, y_score: np.ndarray, n: int) -> Tuple[float, float]:
    """Tính Precision@N và Recall@N tại ngân sách kiểm tra N khách hàng."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(-y_score, kind="mergesort")
    top_r = y_true[order[:n]]
    tp = int(np.sum(top_r))
    total_pos = int(np.sum(y_true))
    prec = tp / max(len(top_r), 1)
    rec = tp / max(total_pos, 1)
    return float(prec), float(rec)


def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn,
    n_boot: int = 1000,
    seed: int = 2043,
) -> Dict[str, float]:
    """Tính khoảng tin cậy 95% bằng bootstrap (B9.1, tối thiểu 1.000 lần lặp)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[b] = metric_fn(y_true[idx], y_score[idx])
    return {
        "point": float(metric_fn(y_true, y_score)),
        "ci_low": float(np.percentile(vals, 2.5)),
        "ci_high": float(np.percentile(vals, 97.5)),
        "std": float(np.std(vals)),
    }
