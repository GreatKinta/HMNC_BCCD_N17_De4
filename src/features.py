"""TV1 – Tiền xử lý R1, xây dựng đặc trưng nghiệp vụ (B6), chu kỳ tuần (R3) và khung tự cài PCA/LDA.

LƯU Ý LIÊM CHÍNH HỌC THUẬT (Mục 2.4 & Mục 7 của đề bài):
    - Các hàm tiền xử lý dữ liệu, trích xuất đặc trưng bảng và thống kê R1/R3 được tổ chức rõ ràng.
    - Riêng hai lớp lõi `CustomPCA` và `CustomLDA` (thuộc danh mục bắt buộc tự cài bằng NumPy
      ở Mục 2.4.iv) được giữ dạng khung TODO kèm công thức từng bước và hàm kiểm thử đối chiếu
      với `sklearn.decomposition.PCA` (ngưỡng 10^-6) để TV1 tự hoàn thiện và làm chủ khi vấn đáp.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.config import FIGURES_DIR, TABLES_DIR, ensure_output_dirs


# =====================================================================
# 1. TIỀN XỬ LÝ THEO BÀI BÁO [9] & ĐỐI CHỨNG (YÊU CẦU RIÊNG R1)
# =====================================================================
def preprocess_sgcc_paper9(
    X_seq: np.ndarray,
    tsr_k: float = 2.0,
    minmax_per_customer: bool = True,
) -> np.ndarray:
    """Tiền xử lý chuỗi điện năng theo Zheng et al. (2018) [9].

    Các bước chuẩn cần đối chiếu lại trực tiếp mục Data Preprocessing của [9]:
        1) Nội suy tuyến tính 1 điểm thiếu đơn lẻ: nếu x[t] là NaN và cả x[t-1], x[t+1]
           đều hợp lệ thì x[t] = (x[t-1] + x[t+1]) / 2; các điểm NaN còn lại điền 0.
        2) Xử lý ngoại lai theo quy tắc TSR (Three-Sigma Rule trong [9]):
           cắt các giá trị vượt ngưỡng avg(x_i) + tsr_k * std(x_i) về ngưỡng đó.
           (Kiểm tra kỹ trong bản PDF bài báo [9]: công thức gốc dùng avg + 2*std).
        3) Chuẩn hóa min–max theo từng khách hàng về [0, 1] (nếu minmax_per_customer=True).
    """
    X = np.asarray(X_seq, dtype=np.float32).copy()
    n_samples, n_days = X.shape

    # Bước 1: Nội suy tuyến tính điểm thiếu đơn lẻ (vectorized)
    is_nan = np.isnan(X)
    if n_days >= 3:
        left_valid = ~is_nan[:, :-2]
        mid_nan = is_nan[:, 1:-1]
        right_valid = ~is_nan[:, 2:]
        single_gap = left_valid & mid_nan & right_valid
        interp_vals = 0.5 * (
            np.where(left_valid, X[:, :-2], 0.0) + np.where(right_valid, X[:, 2:], 0.0)
        )
        mid_slice = X[:, 1:-1]
        mid_slice[single_gap] = interp_vals[single_gap]
        X[:, 1:-1] = mid_slice

    # Các điểm thiếu liên tiếp hoặc ở biên điền 0
    X = np.nan_to_num(X, nan=0.0)
    X = np.clip(X, a_min=0.0, a_max=None)

    # Bước 2: Cắt ngoại lai theo từng khách hàng (quy tắc TSR trong [9])
    row_mean = X.mean(axis=1, keepdims=True)
    row_std = X.std(axis=1, keepdims=True)
    upper = row_mean + tsr_k * row_std
    X = np.minimum(X, upper)

    # Bước 3: Chuẩn hóa min–max theo từng khách hàng
    if minmax_per_customer:
        row_min = X.min(axis=1, keepdims=True)
        row_max = X.max(axis=1, keepdims=True)
        denom = np.where((row_max - row_min) > 1e-8, row_max - row_min, 1.0)
        X = (X - row_min) / denom

    return X.astype(np.float32)


def preprocess_zero_fill(X_seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Nhánh tiền xử lý đối chứng cho R1: điền 0 cho giá trị thiếu + giữ mặt nạ thiếu."""
    missing_mask = np.isnan(X_seq).astype(np.float32)
    X_filled = np.nan_to_num(np.asarray(X_seq, dtype=np.float32), nan=0.0)
    X_filled = np.clip(X_filled, a_min=0.0, a_max=None)
    return X_filled, missing_mask


def summarize_missing_by_label(X_seq: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Thống kê tỉ lệ giá trị thiếu theo khách hàng và theo nhãn (R1 & Câu hỏi 3)."""
    miss_rate = np.isnan(X_seq).mean(axis=1) * 100.0
    rows = []
    for label_name, mask in [
        ("Toàn tập", np.ones(len(y), dtype=bool)),
        ("Bình thường (FLAG=0)", y == 0),
        ("Trộm điện (FLAG=1)", y == 1),
    ]:
        vals = miss_rate[mask]
        rows.append(
            {
                "Nhóm": label_name,
                "Số KH": int(mask.sum()),
                "Thiếu TB (%)": round(float(np.mean(vals)), 3),
                "Độ lệch chuẩn (%)": round(float(np.std(vals)), 3),
                "Trung vị (%)": round(float(np.median(vals)), 3),
                "Q75 (%)": round(float(np.percentile(vals, 75)), 3),
            }
        )
    return pd.DataFrame(rows)


# =====================================================================
# 2. XÂY DỰNG ĐẶC TRƯNG NGHIỆP VỤ (B6.1 & B6.2) VÀ GỘP THEO TUẦN
# =====================================================================
def _longest_zero_run(mask_2d: np.ndarray) -> np.ndarray:
    """Tính độ dài chuỗi ngày bằng 0 liên tiếp dài nhất cho từng khách hàng."""
    n_samples, n_days = mask_2d.shape
    out = np.zeros(n_samples, dtype=np.float32)
    for i in range(n_samples):
        row = mask_2d[i]
        if not np.any(row):
            continue
        padded = np.concatenate(([False], row, [False]))
        diffs = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1)
        out[i] = float(np.max(ends - starts))
    return out


def extract_domain_features(
    X_seq_raw: np.ndarray,
    dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Trích xuất bộ đặc trưng tổng hợp nghiệp vụ từ chuỗi tiêu thụ gốc (trước min–max).

    Mọi đặc trưng đều tính độc lập trên từng khách hàng (không rò rỉ giữa các khách hàng
    và không dùng nhãn y). Việc chuẩn hóa z-score theo cột thực hiện sau bằng ZScoreScaler
    CHỈ fit trên tập train.
    """
    X_raw = np.asarray(X_seq_raw, dtype=np.float64)
    n_samples, n_days = X_raw.shape
    is_nan = np.isnan(X_raw)
    X_clean = preprocess_sgcc_paper9(X_seq_raw, tsr_k=2.0, minmax_per_customer=False).astype(np.float64)

    eps = 1e-8
    mean_val = X_clean.mean(axis=1)
    std_val = X_clean.std(axis=1)
    median_val = np.median(X_clean, axis=1)
    q90_val = np.percentile(X_clean, 90, axis=1)
    cv_val = std_val / (mean_val + eps)

    missing_ratio = is_nan.mean(axis=1)
    zero_mask = (~is_nan) & (X_raw <= 1e-6)
    zero_ratio = zero_mask.mean(axis=1)
    longest_zero = _longest_zero_run(X_clean <= 1e-6)

    # Xu hướng (độ dốc hồi quy tuyến tính theo chỉ số ngày đã chuẩn hóa về [0, 1])
    t = np.linspace(0.0, 1.0, n_days)
    t_centered = t - t.mean()
    t_var = np.sum(t_centered ** 2)
    trend_slope = ((X_clean - mean_val[:, None]) @ t_centered) / t_var

    # Tỉ số tiêu thụ nửa sau / nửa đầu
    mid = n_days // 2
    first_half = X_clean[:, :mid].mean(axis=1)
    second_half = X_clean[:, mid:].mean(axis=1)
    half_ratio = (second_half + 0.1) / (first_half + 0.1)

    # Số lần sụt giảm đột ngột: ngày t giảm > 50% so với trung bình 7 ngày trước (khi trước đó > 1 kWh)
    csum = np.cumsum(np.pad(X_clean, ((0, 0), (1, 0))), axis=1)
    prev7_mean = (csum[:, 7:-1] - csum[:, :-8]) / 7.0
    curr_vals = X_clean[:, 7:-1] if X_clean[:, 7:-1].shape[1] == prev7_mean.shape[1] else X_clean[:, 7: 7 + prev7_mean.shape[1]]
    sudden_drop_count = np.sum((prev7_mean > 1.0) & (curr_vals < 0.5 * prev7_mean), axis=1).astype(np.float64)

    # Tự tương quan trễ 7 ngày (chu kỳ tuần)
    a = X_clean[:, :-7]
    b = X_clean[:, 7:]
    a_c = a - a.mean(axis=1, keepdims=True)
    b_c = b - b.mean(axis=1, keepdims=True)
    denom_ac = np.sqrt(np.sum(a_c ** 2, axis=1) * np.sum(b_c ** 2, axis=1)) + eps
    autocorr_lag7 = np.sum(a_c * b_c, axis=1) / denom_ac

    # Tỉ trọng năng lượng FFT quanh tần số chu kỳ 7 ngày (f ≈ 1/7 ngày^-1)
    X_zero_mean = X_clean - mean_val[:, None]
    fft_power = np.abs(np.fft.rfft(X_zero_mean, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_days, d=1.0)
    weekly_band = np.abs(freqs - (1.0 / 7.0)) <= (1.5 / n_days)
    total_power = np.sum(fft_power[:, 1:], axis=1) + eps
    fft_weekly_energy = np.sum(fft_power[:, weekly_band], axis=1) / total_power

    # Tỉ số tiêu thụ cuối tuần (T7, CN) / ngày thường (T2–T6)
    is_weekend = dates.dayofweek >= 5
    wknd_mean = X_clean[:, is_weekend].mean(axis=1)
    wkdy_mean = X_clean[:, ~is_weekend].mean(axis=1)
    weekend_weekday_ratio = (wknd_mean + 0.1) / (wkdy_mean + 0.1)

    return pd.DataFrame(
        {
            "mean_kwh": mean_val,
            "std_kwh": std_val,
            "median_kwh": median_val,
            "q90_kwh": q90_val,
            "cv_kwh": cv_val,
            "missing_ratio": missing_ratio,
            "zero_ratio": zero_ratio,
            "longest_zero_run": longest_zero,
            "trend_slope": trend_slope,
            "half_ratio": half_ratio,
            "sudden_drop_count": sudden_drop_count,
            "autocorr_lag7": autocorr_lag7,
            "fft_weekly_energy": fft_weekly_energy,
            "weekend_weekday_ratio": weekend_weekday_ratio,
        }
    )


def aggregate_weekly_series(X_seq_norm: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    """Gộp chuỗi tiêu thụ đã chuẩn hóa theo từng tuần đầy đủ (T2–CN) để TV3 dùng cho MLP."""
    dow = dates.dayofweek.to_numpy()
    first_mon = int(np.flatnonzero(dow == 0)[0])
    n_full_weeks = (len(dates) - first_mon) // 7
    trimmed = X_seq_norm[:, first_mon : first_mon + n_full_weeks * 7]
    return trimmed.reshape(len(X_seq_norm), n_full_weeks, 7).mean(axis=2).astype(np.float32)


@dataclass
class ZScoreScaler:
    """Chuẩn hóa z-score theo cột, CHỈ fit trên tập huấn luyện."""

    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "ZScoreScaler":
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_ = np.where(self.std_ > 1e-8, self.std_, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None, "Phải gọi fit() trên tập train trước."
        return ((np.asarray(X, dtype=np.float64) - self.mean_) / self.std_).astype(np.float64)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def compute_fisher_scores(X_train: np.ndarray, y_train: np.ndarray, feature_names: List[str]) -> pd.DataFrame:
    """Tính tiêu chí Fisher J_F = (μ_1 - μ_0)^2 / (σ_1^2 + σ_0^2) trên tập train (B6.1)."""
    X0 = X_train[y_train == 0]
    X1 = X_train[y_train == 1]
    mu0, mu1 = X0.mean(axis=0), X1.mean(axis=0)
    var0, var1 = X0.var(axis=0), X1.var(axis=0)
    scores = ((mu1 - mu0) ** 2) / (var0 + var1 + 1e-12)
    df = pd.DataFrame({"Đặc trưng": feature_names, "Fisher": scores})
    return df.sort_values("Fisher", ascending=False).reset_index(drop=True)


# =====================================================================
# 3. PHÂN TÍCH TÍNH CHU KỲ TUẦN (YÊU CẦU RIÊNG R3)
# =====================================================================
def analyze_weekly_periodicity_r3(
    X_seq_norm_train: np.ndarray,
    y_train: np.ndarray,
    dates: pd.DatetimeIndex,
    df_feat_train: pd.DataFrame,
    seed: int = 2043,
) -> pd.DataFrame:
    """Dựng heatmap ma trận tuần × thứ và kiểm định giả thuyết R3 (Fisher + Mann–Whitney)."""
    ensure_output_dirs()
    dow = dates.dayofweek.to_numpy()
    first_mon = int(np.flatnonzero(dow == 0)[0])
    n_full_weeks = (len(dates) - first_mon) // 7
    trimmed = X_seq_norm_train[:, first_mon : first_mon + n_full_weeks * 7]

    rng = np.random.default_rng(seed)
    idx0 = rng.choice(np.flatnonzero(y_train == 0), size=2, replace=False)
    idx1 = rng.choice(np.flatnonzero(y_train == 1), size=2, replace=False)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    day_labels = ["T2", "T3", "T4", "T5", "T6", "T7", "CN"]
    for k, (row_idx, title) in enumerate(
        [
            (idx0[0], "KH Bình thường #1"),
            (idx0[1], "KH Bình thường #2"),
            (idx1[0], "KH Trộm điện #1"),
            (idx1[1], "KH Trộm điện #2"),
        ]
    ):
        mat = trimmed[row_idx].reshape(n_full_weeks, 7)
        ax = axes[k // 2, k % 2]
        im = ax.imshow(mat, aspect="auto", cmap="viridis", interpolation="nearest")
        ax.set_xticks(range(7))
        ax.set_xticklabels(day_labels)
        ax.set_ylabel("Tuần (2014–2016)")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Chuẩn hóa [0,1]")

    fig.suptitle("R3 – Heatmap ma trận tuần × thứ của khách hàng bình thường và trộm điện")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_6_r3_weekly_heatmap.png", dpi=150)
    plt.close(fig)

    # Kiểm định Mann–Whitney U và Fisher trên các đặc trưng chu kỳ
    rows = []
    for col in ["autocorr_lag7", "fft_weekly_energy", "weekend_weekday_ratio"]:
        v0 = df_feat_train.loc[y_train == 0, col].to_numpy()
        v1 = df_feat_train.loc[y_train == 1, col].to_numpy()
        u_stat, p_val = stats.mannwhitneyu(v0, v1, alternative="two-sided")
        fisher = ((v1.mean() - v0.mean()) ** 2) / (v0.var() + v1.var() + 1e-12)
        rows.append(
            {
                "Đặc trưng chu kỳ": col,
                "Trung vị Bình thường": round(float(np.median(v0)), 4),
                "Trung vị Trộm điện": round(float(np.median(v1)), 4),
                "Fisher": round(float(fisher), 5),
                "Mann-Whitney U": round(float(u_stat), 1),
                "p-value": float(p_val),
            }
        )
    res_df = pd.DataFrame(rows)
    res_df.to_csv(TABLES_DIR / "tab_6_r3_periodicity_tests.csv", index=False, encoding="utf-8-sig")
    return res_df


# =====================================================================
# 4. PHẦN BẮT BUỘC TV1 TỰ CÀI ĐẶT BẰNG NUMPY (MỤC 2.4.iv – B6.3 & B6.4)
# =====================================================================
class CustomPCA:
    """PCA tự cài đặt bằng NumPy (SVD hoặc trị riêng ma trận hiệp phương sai).

    TODO (TV1 tự hoàn thiện theo Mục 2.4.iv và B6.3):
        1. fit(X):
           - Tính mean_ = X.mean(axis=0), căn giữa X_c = X - mean_.
           - Dùng SVD: U, S, Vt = np.linalg.svd(X_c, full_matrices=False)
             (hoặc tính ma trận hiệp phương sai C = (X_c.T @ X_c) / (n - 1) rồi np.linalg.eigh(C)).
           - Trị riêng (phương sai giải thích): eigenvalues_ = (S ** 2) / (n - 1).
           - Tỉ lệ phương sai giải thích: explained_variance_ratio_ = eigenvalues_ / eigenvalues_.sum().
           - Chuẩn hóa quy ước dấu (tùy chọn): thành phần có trị tuyệt đối lớn nhất dương.
           - Lưu components_ = Vt[:n_components].
        2. transform(X): trả về (X - mean_) @ components_.T.
        3. inverse_transform(Z): trả về Z @ components_ + mean_.
        4. reconstruction_error(X): trả về trung bình ||X - inverse_transform(transform(X))||_2^2.
    """

    def __init__(self, n_components: int) -> None:
        self.n_components = n_components
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.eigenvalues_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "CustomPCA":
        raise NotImplementedError("TV1 tự cài đặt PCA bằng NumPy theo hướng dẫn ở docstring (Mục 2.4.iv).")

    def transform(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("TV1 tự cài đặt phép chiếu Z = (X - mean_) @ components_.T.")

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        raise NotImplementedError("TV1 tự cài đặt phép tái tạo X_hat = Z @ components_ + mean_.")

    def reconstruction_error(self, X: np.ndarray) -> float:
        raise NotImplementedError("TV1 tự cài đặt tính sai số tái tạo trung bình.")


class CustomLDA:
    """LDA hai lớp (Fisher) tự cài đặt bằng NumPy.

    TODO (TV1 tự hoàn thiện theo Mục 2.4.iv và B6.4):
        1. fit(X, y):
           - Tách X_0 (y == 0) và X_1 (y == 1), tính m_0, m_1.
           - Tính ma trận phân tán trong lớp:
             S_W = (X_0 - m_0).T @ (X_0 - m_0) + (X_1 - m_1).T @ (X_1 - m_1).
           - Nếu S_W suy biến / điều kiện xấu, cộng reg * I (ví dụ reg = 1e-3).
           - Giải hệ S_W @ w = (m_1 - m_0) bằng np.linalg.solve, chuẩn hóa w = w / ||w||_2.
        2. transform(X): trả về giá trị chiếu 1 chiều (X @ w).
    """

    def __init__(self, reg: float = 1e-3) -> None:
        self.reg = reg
        self.w_: np.ndarray | None = None
        self.m0_: np.ndarray | None = None
        self.m1_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CustomLDA":
        raise NotImplementedError("TV1 tự cài đặt LDA Fisher hai lớp bằng NumPy (Mục 2.4.iv).")

    def transform(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("TV1 tự cài đặt phép chiếu 1D X @ w_.")


def verify_pca_against_sklearn(X_train: np.ndarray, n_components: int = 10) -> float:
    """Đối chiếu trị riêng của CustomPCA với sklearn.decomposition.PCA (yêu cầu B6.3: ≤ 10^-6)."""
    from sklearn.decomposition import PCA

    X64 = np.asarray(X_train, dtype=np.float64)
    my_pca = CustomPCA(n_components=n_components).fit(X64)
    sk_pca = PCA(n_components=n_components, svd_solver="full").fit(X64)
    assert my_pca.eigenvalues_ is not None
    max_diff = float(np.max(np.abs(my_pca.eigenvalues_[:n_components] - sk_pca.explained_variance_)))
    print(f"[Kiểm chứng PCA] Sai khác trị riêng lớn nhất so với sklearn: {max_diff:.3e}")
    assert max_diff <= 1e-6, f"Chưa đạt ngưỡng 10^-6 (hiện tại: {max_diff:.3e})"
    return max_diff
