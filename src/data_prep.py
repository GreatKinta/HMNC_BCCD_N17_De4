"""TV1 – Đọc, sắp xếp ngày, làm sạch nền, EDA và chia tập 60/20/20 theo khách hàng (B1).

Quy định Đề 4 (Mục 4.5, trang 17–18):
    - Mỗi dòng là một khách hàng: CONS_NO, FLAG (1 = trộm điện, 0 = bình thường), 1.035 cột ngày.
    - Bắt buộc chuyển tên cột ngày sang kiểu ngày và sắp xếp đúng trình tự thời gian.
    - Chia ngẫu nhiên phân tầng theo FLAG, tỉ lệ 60/20/20 theo khách hàng với SEED = 2043.
    - Tập test chỉ dùng đúng 1 lần cuối cùng (Mục 3.1d).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    DEFAULT_CSV_CANDIDATES,
    FIGURES_DIR,
    SEED,
    TABLES_DIR,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
    ensure_output_dirs,
)


@dataclass
class SGCCSplits:
    """Gói dữ liệu chuẩn (Data Contract) bàn giao từ TV1 cho TV2 và TV3."""

    dates: pd.DatetimeIndex
    cons_train: np.ndarray
    cons_val: np.ndarray
    cons_test: np.ndarray
    X_seq_train: np.ndarray  # shape (N_train, T), float32, còn NaN gốc
    X_seq_val: np.ndarray    # shape (N_val, T), float32, còn NaN gốc
    X_seq_test: np.ndarray   # shape (N_test, T), float32, còn NaN gốc
    y_train: np.ndarray      # shape (N_train,), int64 in {0, 1}
    y_val: np.ndarray        # shape (N_val,), int64 in {0, 1}
    y_test: np.ndarray       # shape (N_test,), int64 in {0, 1}


def locate_sgcc_csv(csv_path: str | Path | None = None) -> Path:
    """Tìm đường dẫn tệp CSV của bộ dữ liệu SGCC."""
    if csv_path is not None:
        p = Path(csv_path)
        if not p.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu: {p}")
        return p

    for cand in DEFAULT_CSV_CANDIDATES:
        if cand.exists():
            return cand

    any_csv = sorted(DATA_DIR.glob("*.csv"))
    if any_csv:
        return any_csv[0]

    raise FileNotFoundError(
        "Chưa tìm thấy tệp CSV SGCC trong thư mục data/. "
        "Hãy chạy `python data/download_data.py` trước."
    )


def load_and_sort_sgcc(csv_path: str | Path | None = None) -> Tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Đọc dữ liệu SGCC, kiểm tra trùng lặp và sắp xếp lại toàn bộ cột ngày tăng dần."""
    path = locate_sgcc_csv(csv_path)
    df = pd.read_csv(path)

    # Chuẩn hóa tên cột để tránh khoảng trắng thừa
    df.columns = [str(c).strip() for c in df.columns]
    required = {"CONS_NO", "FLAG"}
    if not required.issubset(df.columns):
        raise ValueError(f"Thiếu cột bắt buộc {required}. Các cột hiện có: {df.columns[:5].tolist()}")

    # Loại bỏ dòng trùng hoàn toàn hoặc trùng mã khách hàng (nếu có)
    n_before = len(df)
    df = df.drop_duplicates().copy()
    n_dup_rows = n_before - len(df)
    if n_dup_rows > 0:
        print(f"[Làm sạch] Đã loại {n_dup_rows} dòng trùng lặp hoàn toàn.")

    n_dup_cons = int(df["CONS_NO"].duplicated().sum())
    if n_dup_cons > 0:
        print(f"[Làm sạch] Phát hiện {n_dup_cons} mã CONS_NO trùng lặp -> giữ bản ghi đầu tiên.")
        df = df.drop_duplicates(subset=["CONS_NO"], keep="first").copy()

    # Tách các cột ngày, chuyển sang datetime và sắp xếp đúng trình tự thời gian
    meta_cols = ["CONS_NO", "FLAG"]
    raw_date_cols = [c for c in df.columns if c not in meta_cols]
    parsed_dates = pd.to_datetime(raw_date_cols, format="mixed")
    order = np.argsort(parsed_dates.to_numpy())

    sorted_date_cols = [raw_date_cols[i] for i in order]
    sorted_dates = pd.DatetimeIndex(parsed_dates[order])

    # Tạo bảng đã sắp xếp lại cột và ép kiểu số cho các cột điện năng
    df_sorted = pd.concat(
        [
            df[["CONS_NO", "FLAG"]].reset_index(drop=True),
            df[sorted_date_cols].apply(pd.to_numeric, errors="coerce").reset_index(drop=True),
        ],
        axis=1,
    )
    df_sorted["FLAG"] = df_sorted["FLAG"].astype(np.int64)
    return df_sorted, sorted_dates


def _stratified_split_indices(
    y: np.ndarray,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chia chỉ số phân tầng 60/20/20 theo nhãn y với hạt giống cố định.

    Ưu tiên dùng sklearn.model_selection.train_test_split; nếu máy chưa cài scikit-learn
    thì dùng bộ chia phân tầng tương đương bằng np.random.default_rng(seed).
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Tổng train_ratio + val_ratio + test_ratio phải bằng 1.0")

    idx_all = np.arange(len(y))
    try:
        from sklearn.model_selection import train_test_split

        idx_train, idx_temp, y_train, y_temp = train_test_split(
            idx_all,
            y,
            test_size=(val_ratio + test_ratio),
            stratify=y,
            random_state=seed,
        )
        rel_test = test_ratio / (val_ratio + test_ratio)
        idx_val, idx_test = train_test_split(
            idx_temp,
            test_size=rel_test,
            stratify=y_temp,
            random_state=seed,
        )
        return np.sort(idx_train), np.sort(idx_val), np.sort(idx_test)
    except ImportError:
        rng = np.random.default_rng(seed)
        tr_parts, va_parts, te_parts = [], [], []
        for cls in np.unique(y):
            cls_idx = idx_all[y == cls].copy()
            rng.shuffle(cls_idx)
            n_cls = len(cls_idx)
            n_tr = int(round(n_cls * train_ratio))
            n_va = int(round(n_cls * val_ratio))
            tr_parts.append(cls_idx[:n_tr])
            va_parts.append(cls_idx[n_tr : n_tr + n_va])
            te_parts.append(cls_idx[n_tr + n_va :])
        return (
            np.sort(np.concatenate(tr_parts)),
            np.sort(np.concatenate(va_parts)),
            np.sort(np.concatenate(te_parts)),
        )


def split_sgcc_data(
    df_sorted: pd.DataFrame,
    dates: pd.DatetimeIndex,
    seed: int = SEED,
) -> SGCCSplits:
    """Chia dữ liệu SGCC thành 60/20/20 phân tầng theo FLAG trên từng khách hàng."""
    cons_no = df_sorted["CONS_NO"].astype(str).to_numpy()
    y = df_sorted["FLAG"].to_numpy(dtype=np.int64)
    X_seq = df_sorted.iloc[:, 2:].to_numpy(dtype=np.float32)

    idx_tr, idx_va, idx_te = _stratified_split_indices(
        y, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, seed=seed
    )

    # Kiểm tra bảo đảm tuyệt đối không khách hàng nào nằm ở hai tập
    set_tr, set_va, set_te = set(cons_no[idx_tr]), set(cons_no[idx_va]), set(cons_no[idx_te])
    assert set_tr.isdisjoint(set_va) and set_tr.isdisjoint(set_te) and set_va.isdisjoint(set_te), (
        "Lỗi rò rỉ: phát hiện mã khách hàng xuất hiện ở nhiều tập!"
    )

    return SGCCSplits(
        dates=dates,
        cons_train=cons_no[idx_tr],
        cons_val=cons_no[idx_va],
        cons_test=cons_no[idx_te],
        X_seq_train=X_seq[idx_tr],
        X_seq_val=X_seq[idx_va],
        X_seq_test=X_seq[idx_te],
        y_train=y[idx_tr],
        y_val=y[idx_va],
        y_test=y[idx_te],
    )


def summarize_splits(splits: SGCCSplits, save_csv: bool = True) -> pd.DataFrame:
    """Lập bảng kích thước và tỉ lệ nhãn của 3 tập (B1.4 – Bảng 1.1)."""
    rows = []
    for name, X, y in [
        ("Huấn luyện (Train)", splits.X_seq_train, splits.y_train),
        ("Kiểm định (Val)", splits.X_seq_val, splits.y_val),
        ("Kiểm tra (Test)", splits.X_seq_test, splits.y_test),
    ]:
        n = len(y)
        n_pos = int(np.sum(y == 1))
        n_neg = n - n_pos
        miss_rate = float(np.isnan(X).mean() * 100.0)
        rows.append(
            {
                "Tập dữ liệu": name,
                "Số khách hàng": n,
                "Bình thường (FLAG=0)": n_neg,
                "Trộm điện (FLAG=1)": n_pos,
                "Tỉ lệ trộm điện (%)": round(100.0 * n_pos / n, 3),
                "Tỉ lệ giá trị thiếu (%)": round(miss_rate, 3),
            }
        )
    summary = pd.DataFrame(rows)
    if save_csv:
        ensure_output_dirs()
        summary.to_csv(TABLES_DIR / "tab_1_1_split_summary.csv", index=False, encoding="utf-8-sig")
    return summary


def generate_eda_figures(splits: SGCCSplits) -> None:
    """Sinh 4 biểu đồ EDA chuẩn trên tập TRAIN (tránh chạm tập test – B1.3).

    Hình 1.1: Phân bố nhãn FLAG trên tập huấn luyện.
    Hình 1.2: Phân bố tỉ lệ giá trị thiếu theo khách hàng (tách FLAG=0 và FLAG=1).
    Hình 1.3: Tỉ lệ giá trị thiếu theo thời gian (2014–2016) theo từng lớp.
    Hình 1.4: Đường điện năng tiêu thụ mẫu của 2 khách hàng bình thường và 2 trộm điện.
    """
    ensure_output_dirs()
    X_tr = splits.X_seq_train
    y_tr = splits.y_train
    dates = splits.dates

    # Hình 1.1: Phân bố nhãn
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    counts = [int(np.sum(y_tr == 0)), int(np.sum(y_tr == 1))]
    bars = ax.bar(["Bình thường (0)", "Trộm điện (1)"], counts, color=["#2E6DA4", "#C9302C"])
    for bar, c in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            c + max(counts) * 0.015,
            f"{c:,} ({100 * c / len(y_tr):.2f}%)",
            ha="center",
            fontsize=10,
        )
    ax.set_ylabel("Số lượng khách hàng")
    ax.set_title("Phân bố nhãn FLAG trên tập huấn luyện (SGCC)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_1_1_class_distribution.png", dpi=150)
    plt.close(fig)

    # Hình 1.2: Phân bố tỉ lệ thiếu theo khách hàng tách 2 lớp
    miss_per_cust = np.isnan(X_tr).mean(axis=1) * 100.0
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.hist(miss_per_cust[y_tr == 0], bins=30, alpha=0.6, density=True, label="Bình thường (0)")
    ax.hist(miss_per_cust[y_tr == 1], bins=30, alpha=0.6, density=True, label="Trộm điện (1)")
    ax.set_xlabel("Tỉ lệ ngày thiếu dữ liệu của từng khách hàng (%)")
    ax.set_ylabel("Mật độ xác suất")
    ax.set_title("Phân bố tỉ lệ thiếu theo khách hàng giữa hai lớp (tập Train)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_1_2_missing_by_customer.png", dpi=150)
    plt.close(fig)

    # Hình 1.3: Tỉ lệ thiếu theo thời gian
    miss_time_0 = np.isnan(X_tr[y_tr == 0]).mean(axis=0) * 100.0
    miss_time_1 = np.isnan(X_tr[y_tr == 1]).mean(axis=0) * 100.0
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    ax.plot(dates, miss_time_0, label="Bình thường (0)", linewidth=1.2)
    ax.plot(dates, miss_time_1, label="Trộm điện (1)", linewidth=1.2)
    ax.set_xlabel("Thời gian (ngày)")
    ax.set_ylabel("Tỉ lệ khách hàng thiếu dữ liệu (%)")
    ax.set_title("Diễn biến tỉ lệ thiếu dữ liệu theo thời gian (2014–2016, tập Train)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_1_3_missing_over_time.png", dpi=150)
    plt.close(fig)

    # Hình 1.4: Đường tiêu thụ mẫu của 2 KH bình thường & 2 KH trộm điện (có < 20% thiếu)
    rng = np.random.default_rng(SEED)
    good_0 = np.flatnonzero((y_tr == 0) & (miss_per_cust < 20.0))
    good_1 = np.flatnonzero((y_tr == 1) & (miss_per_cust < 20.0))
    sample_0 = rng.choice(good_0, size=min(2, len(good_0)), replace=False)
    sample_1 = rng.choice(good_1, size=min(2, len(good_1)), replace=False)

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.2), sharex=True)
    for idx_ax, (idx_row, label_txt, color) in enumerate(
        [
            (sample_0[0], "Bình thường #1", "#2E6DA4"),
            (sample_0[1], "Bình thường #2", "#2E6DA4"),
            (sample_1[0], "Trộm điện #1", "#C9302C"),
            (sample_1[1], "Trộm điện #2", "#C9302C"),
        ]
    ):
        ax = axes[idx_ax // 2, idx_ax % 2]
        ax.plot(dates, X_tr[idx_row], color=color, linewidth=0.8)
        ax.set_title(f"{label_txt} (CONS_NO: {splits.cons_train[idx_row]})")
        ax.set_ylabel("Điện năng (kWh/ngày)")
        ax.grid(alpha=0.3)
    axes[1, 0].set_xlabel("Thời gian")
    axes[1, 1].set_xlabel("Thời gian")
    fig.suptitle("Ví dụ chuỗi tiêu thụ điện hằng ngày trên tập Train (SGCC)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_1_4_sample_consumption.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    df_sorted, dates = load_and_sort_sgcc()
    splits = split_sgcc_data(df_sorted, dates, seed=SEED)
    summary = summarize_splits(splits, save_csv=True)
    print(summary.to_string(index=False))
    generate_eda_figures(splits)
    print("[OK] Đã xuất bảng B1.4 và 4 hình EDA vào results/.")
