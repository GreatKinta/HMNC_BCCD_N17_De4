"""TV1 – Tiền xử lý R1, đặc trưng nghiệp vụ (B6.1–B6.2), PCA/LDA tự cài (B6.3–B6.4) và chu kỳ tuần (R3)."""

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
# 4. PCA & LDA TỰ CÀI ĐẶT BẰNG NUMPY (MỤC 2.4.iv – B6.3 & B6.4)
# =====================================================================
class CustomPCA:
    """PCA tự cài đặt bằng NumPy qua phân rã giá trị kỳ dị SVD (float64)."""

    def __init__(self, n_components: int) -> None:
        self.n_components = int(n_components)
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.eigenvalues_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "CustomPCA":
        X64 = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X64.shape
        if n_samples < 2:
            raise ValueError("PCA cần ít nhất 2 mẫu để tính hiệp phương sai mẫu (chia n - 1).")

        # Bước 1: Căn giữa dữ liệu theo từng chiều
        self.mean_ = X64.mean(axis=0)
        X_centered = X64 - self.mean_

        # Bước 2: Phân rã SVD: X_c = U @ diag(S) @ Vt  =>  C = (X_c^T X_c)/(n-1) = V @ diag(S^2/(n-1)) @ V^T
        _, S, Vt = np.linalg.svd(X_centered, full_matrices=False)

        # Bước 3: Trị riêng (phương sai giải thích) và tỉ lệ phương sai
        eigenvalues = (S ** 2) / (n_samples - 1)
        total_var = float(np.sum(eigenvalues))
        explained_ratio = eigenvalues / total_var if total_var > 0 else np.zeros_like(eigenvalues)

        # Bước 4: Quy ước dấu nhất quán (thành phần có trị tuyệt đối lớn nhất trong mỗi véc tơ riêng là dương)
        max_abs_cols = np.argmax(np.abs(Vt), axis=1)
        signs = np.sign(Vt[np.arange(Vt.shape[0]), max_abs_cols])
        signs[signs == 0.0] = 1.0
        Vt = Vt * signs[:, None]

        k = min(self.n_components, Vt.shape[0])
        self.eigenvalues_ = eigenvalues
        self.explained_variance_ratio_ = explained_ratio
        self.components_ = Vt[:k]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.components_ is not None, "Phải gọi fit() trước."
        X64 = np.asarray(X, dtype=np.float64)
        return (X64 - self.mean_) @ self.components_.T

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.components_ is not None, "Phải gọi fit() trước."
        Z64 = np.asarray(Z, dtype=np.float64)
        return Z64 @ self.components_ + self.mean_

    def reconstruction_error(self, X: np.ndarray) -> float:
        """Sai số tái tạo trung bình MSE theo từng mẫu: mean(||x - x_hat||_2^2)."""
        X64 = np.asarray(X, dtype=np.float64)
        X_hat = self.inverse_transform(self.transform(X64))
        return float(np.mean(np.sum((X64 - X_hat) ** 2, axis=1)))


class CustomLDA:
    """LDA hai lớp (Fisher) tự cài đặt bằng NumPy (float64).

    Hỗ trợ nhãn y ∈ {0, 1} hoặc y ∈ {-1, +1} (quy ước lớp dương là y == 1).
    Nếu ma trận S_W suy biến hoặc điều kiện xấu, tự động cộng `reg * I` (mặc định 1e-3 * I).
    """

    def __init__(self, reg: float = 1e-3, auto_regularize: bool = True) -> None:
        self.reg = float(reg)
        self.auto_regularize = bool(auto_regularize)
        self.w_: np.ndarray | None = None
        self.m0_: np.ndarray | None = None
        self.m1_: np.ndarray | None = None
        self.sw_: np.ndarray | None = None
        self.sb_: np.ndarray | None = None
        self.was_regularized_: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CustomLDA":
        X64 = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        pos_mask = y_arr == 1
        neg_mask = ~pos_mask
        if not np.any(pos_mask) or not np.any(neg_mask):
            raise ValueError("LDA hai lớp yêu cầu cả hai lớp đều có ít nhất 1 mẫu.")

        X0 = X64[neg_mask]
        X1 = X64[pos_mask]
        self.m0_ = X0.mean(axis=0)
        self.m1_ = X1.mean(axis=0)

        D0 = X0 - self.m0_
        D1 = X1 - self.m1_
        self.sw_ = (D0.T @ D0) + (D1.T @ D1)
        diff = (self.m1_ - self.m0_).reshape(-1, 1)
        self.sb_ = diff @ diff.T

        d = X64.shape[1]
        sw_used = self.sw_.copy()
        self.was_regularized_ = False

        if self.auto_regularize:
            cond_num = np.linalg.cond(sw_used)
            if not np.isfinite(cond_num) or cond_num > 1e10:
                sw_used = sw_used + self.reg * np.eye(d, dtype=np.float64)
                self.was_regularized_ = True
        elif self.reg > 0.0:
            sw_used = sw_used + self.reg * np.eye(d, dtype=np.float64)
            self.was_regularized_ = True

        w_raw = np.linalg.solve(sw_used, self.m1_ - self.m0_)
        norm_w = float(np.linalg.norm(w_raw))
        if norm_w < 1e-12:
            raise ValueError("Véc tơ chiếu LDA có chuẩn bằng 0.")
        self.w_ = w_raw / norm_w
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.w_ is not None, "Phải gọi fit() trước."
        return np.asarray(X, dtype=np.float64) @ self.w_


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


# =====================================================================
# 5. PHÂN TÍCH TƯƠNG QUAN, PCA CHUỖI, LDA & CHỌN ĐẶC TRƯNG (B6.1, B6.3, B6.4)
# =====================================================================
def analyze_feature_correlations(df_feat_train: pd.DataFrame, threshold: float = 0.85) -> pd.DataFrame:
    """Vẽ ma trận tương quan (B6.1) và liệt kê các cặp đặc trưng dư thừa (|r| >= threshold)."""
    ensure_output_dirs()
    corr = df_feat_train.corr()

    fig, ax = plt.subplots(figsize=(9.5, 8.0))
    im = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1.0, vmax=1.0)
    cols = list(corr.columns)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(cols, fontsize=9)
    ax.set_title("Ma trận tương quan Pearson giữa 14 đặc trưng nghiệp vụ (tập Train)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Hệ số tương quan r")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_3_1_feature_correlation.png", dpi=150)
    plt.close(fig)

    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr.iloc[i, j])
            if abs(val) >= threshold:
                pairs.append({"Biến 1": cols[i], "Biến 2": cols[j], "Tương quan r": round(val, 4)})
    pairs_df = pd.DataFrame(pairs, columns=["Biến 1", "Biến 2", "Tương quan r"])
    pairs_df.to_csv(TABLES_DIR / "tab_3_1b_redundant_pairs.csv", index=False, encoding="utf-8-sig")
    return pairs_df


def run_pca_analysis_b63(
    X_seq_train_norm: np.ndarray,
    X_seq_val_norm: np.ndarray,
    dates: pd.DatetimeIndex,
    k_list: Tuple[int, ...] = (5, 10, 20, 50, 100),
) -> Tuple[CustomPCA, pd.DataFrame, int]:
    """Chạy PCA tự cài trên chuỗi tiêu thụ đã chuẩn hóa theo từng KH (B6.3).

    - Đối chiếu trị riêng với sklearn.decomposition.PCA (ngưỡng 10^-6).
    - Vẽ biểu đồ phương sai giải thích & tích lũy (Hình 3.2) và hệ số tải PC1–PC2 (Hình 3.3).
    - Tính sai số tái tạo trên train & val theo k (Bảng 3.2) và chọn k đạt ≥ 80% phương sai.
    """
    ensure_output_dirs()
    X_tr64 = np.asarray(X_seq_train_norm, dtype=np.float64)
    X_va64 = np.asarray(X_seq_val_norm, dtype=np.float64)

    max_k = max(k_list)
    pca_full = CustomPCA(n_components=max_k).fit(X_tr64)
    verify_pca_against_sklearn(X_tr64, n_components=20)

    assert pca_full.explained_variance_ratio_ is not None and pca_full.components_ is not None
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    k_80 = int(np.searchsorted(cum_var, 0.80) + 1)
    k_90 = int(np.searchsorted(cum_var, 0.90) + 1)

    # Bảng sai số tái tạo và phương sai tích lũy theo các mốc k
    rows = []
    for k in k_list:
        sub_pca = CustomPCA(n_components=k)
        sub_pca.mean_ = pca_full.mean_
        sub_pca.components_ = pca_full.components_[:k]
        rows.append(
            {
                "Số thành phần k": k,
                "Phương sai tích lũy (%)": round(float(cum_var[k - 1] * 100.0), 3),
                "Sai số tái tạo Train (MSE)": round(sub_pca.reconstruction_error(X_tr64), 4),
                "Sai số tái tạo Val (MSE)": round(sub_pca.reconstruction_error(X_va64), 4),
            }
        )
    pca_df = pd.DataFrame(rows)
    pca_df.to_csv(TABLES_DIR / "tab_3_2_pca_summary.csv", index=False, encoding="utf-8-sig")

    # Hình 3.2: Scree plot + Phương sai tích lũy (top 100 PC)
    n_plot = min(100, len(cum_var))
    xs = np.arange(1, n_plot + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    ax1.bar(xs[:30], pca_full.explained_variance_ratio_[:30] * 100.0, color="#2E6DA4")
    ax1.set_xlabel("Thành phần chính (PC)")
    ax1.set_ylabel("Phương sai giải thích (%)")
    ax1.set_title("Phương sai giải thích của 30 PC đầu tiên")
    ax1.grid(axis="y", alpha=0.3)

    ax2.plot(xs, cum_var[:n_plot] * 100.0, color="#1B365D", linewidth=1.8)
    ax2.axhline(80.0, color="#D9534F", linestyle="--", label=f"80% (k = {k_80})")
    ax2.axhline(90.0, color="#5CB85C", linestyle=":", label=f"90% (k = {k_90})")
    ax2.set_xlabel("Số thành phần chính k")
    ax2.set_ylabel("Phương sai tích lũy (%)")
    ax2.set_title("Đường cong phương sai tích lũy PCA chuỗi tiêu thụ")
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_3_2_pca_variance.png", dpi=150)
    plt.close(fig)

    # Hình 3.3: Diễn giải 2 thành phần chính đầu qua hệ số tải (loadings) theo thời gian
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.4), sharex=True)
    for idx_pc in range(2):
        ev_pct = pca_full.explained_variance_ratio_[idx_pc] * 100.0
        axes[idx_pc].plot(dates, pca_full.components_[idx_pc], linewidth=0.9, color="#1F5C99" if idx_pc == 0 else "#C9302C")
        axes[idx_pc].axhline(0.0, color="gray", linewidth=0.7, linestyle="--")
        axes[idx_pc].set_ylabel(f"Hệ số tải PC{idx_pc + 1}")
        axes[idx_pc].set_title(f"Hệ số tải PC{idx_pc + 1} (giải thích {ev_pct:.2f}% phương sai)")
        axes[idx_pc].grid(alpha=0.3)
    axes[1].set_xlabel("Thời gian (2014–2016)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_3_3_pca_loadings.png", dpi=150)
    plt.close(fig)

    return pca_full, pca_df, k_80


def run_lda_and_feature_selection_b64(
    X_feat_train_z: np.ndarray,
    y_train: np.ndarray,
    feature_names: List[str],
    df_feat_train: pd.DataFrame,
    seed: int = 2043,
) -> Tuple[CustomLDA, Dict[str, List[str]], pd.DataFrame]:
    """Chạy LDA hai lớp tự cài và chọn đặc trưng theo 2 họ (Lọc Fisher + Nhúng L1) trên tập train (B6.4)."""
    from sklearn.linear_model import LogisticRegression

    ensure_output_dirs()

    # 1) LDA hai lớp tự cài + vẽ phân bố giá trị chiếu 1D
    lda = CustomLDA(reg=1e-3, auto_regularize=True).fit(X_feat_train_z, y_train)
    proj = lda.transform(X_feat_train_z)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.hist(proj[y_train == 0], bins=40, density=True, alpha=0.6, label="Bình thường (0)", color="#2E6DA4")
    ax.hist(proj[y_train == 1], bins=40, density=True, alpha=0.6, label="Trộm điện (1)", color="#C9302C")
    ax.set_xlabel("Giá trị chiếu LDA 1D (w^T x)")
    ax.set_ylabel("Mật độ xác suất")
    ax.set_title("Phân bố hình chiếu LDA hai lớp trên 14 đặc trưng nghiệp vụ (tập Train)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_3_4_lda_projection.png", dpi=150)
    plt.close(fig)

    # 2) Họ lọc (Filter): xếp hạng Fisher + loại biến tương quan |r| > 0,90 giữ biến Fisher cao hơn
    fisher_df = compute_fisher_scores(X_feat_train_z, y_train, feature_names)
    corr_abs = df_feat_train.corr().abs()
    selected_filter: List[str] = []
    for feat in fisher_df["Đặc trưng"].tolist():
        if all(float(corr_abs.loc[feat, kept]) < 0.90 for kept in selected_filter):
            selected_filter.append(feat)
    selected_filter_top = selected_filter[:8]

    # 3) Họ nhúng (Embedded L1): LogisticRegression phạt L1 chỉ fit trên tập train
    import inspect

    sig_params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in sig_params:
        clf_l1 = LogisticRegression(
            alpha=20.0, l1_ratio=1.0, solver="saga", max_iter=3000, tol=1e-4, random_state=seed
        )
    else:
        clf_l1 = LogisticRegression(
            penalty="l1", solver="liblinear", C=0.05, max_iter=1000, random_state=seed
        )
    clf_l1.fit(X_feat_train_z, y_train)
    coefs = np.abs(clf_l1.coef_.ravel())
    l1_order = np.argsort(-coefs)
    selected_l1 = [feature_names[i] for i in l1_order if coefs[i] > 1e-3][:8]

    # Lưu bảng chọn đặc trưng của 2 họ
    fisher_map = dict(zip(fisher_df["Đặc trưng"], fisher_df["Fisher"]))
    coef_map = {feature_names[i]: float(clf_l1.coef_.ravel()[i]) for i in range(len(feature_names))}
    sel_rows = []
    for feat in feature_names:
        sel_rows.append(
            {
                "Đặc trưng": feat,
                "Fisher": round(float(fisher_map[feat]), 6),
                "Hệ số L1": round(float(coef_map[feat]), 5),
                "Giữ (Lọc Fisher)": "Có" if feat in selected_filter_top else "Không",
                "Giữ (Nhúng L1)": "Có" if feat in selected_l1 else "Không",
            }
        )
    sel_df = pd.DataFrame(sel_rows).sort_values("Fisher", ascending=False).reset_index(drop=True)
    sel_df.to_csv(TABLES_DIR / "tab_3_3_feature_selection.csv", index=False, encoding="utf-8-sig")

    selected_dict = {
        "filter_fisher": selected_filter_top,
        "embedded_l1": selected_l1,
    }
    return lda, selected_dict, sel_df
