"""Đọc, làm sạch, chia dữ liệu (SEED = 2026 + G)."""
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from .chung import ROOT

def load_raw():
    df = pd.read_csv(ROOT / "data" / "data.csv")
    cols = df.columns[2:]
    dates = pd.to_datetime(cols, format="%Y/%m/%d")
    order = np.argsort(dates.values)                       # sắp lại đúng trình tự thời gian
    X = df[cols[order]].to_numpy(dtype=np.float32)
    dates = dates[order]
    full = pd.date_range(dates[0], dates[-1], freq="D")    # bổ sung ngày không có cột
    Xf = np.full((len(df), len(full)), np.nan, dtype=np.float32)
    Xf[:, full.get_indexer(dates)] = X
    absent = [str(d.date()) for d in full.difference(dates)]
    return Xf, df["FLAG"].to_numpy().astype(np.int8), df["CONS_NO"].to_numpy(), full, absent

def duplicate_groups(X):
    """Gán chung mã nhóm cho các khách hàng có chuỗi giống hệt nhau."""
    keys, out = {}, np.empty(len(X), dtype=np.int64)
    Z = np.nan_to_num(X, nan=-1.0)
    for i in range(len(Z)):
        out[i] = keys.setdefault(Z[i].tobytes(), len(keys))
    return out

def split(y, groups, seed):
    """60/20/20 phân tầng theo FLAG, các chuỗi trùng nhau luôn cùng một tập."""
    g = np.arange(groups.max() + 1)
    gy = np.zeros(len(g), dtype=int)
    np.maximum.at(gy, groups, y)
    g_tr, g_tmp = train_test_split(g, test_size=0.4, stratify=gy, random_state=seed)
    g_va, g_te = train_test_split(g_tmp, test_size=0.5, stratify=gy[g_tmp], random_state=seed)
    rng = np.random.default_rng(seed)          # xáo trộn: tệp gốc xếp toàn bộ FLAG=1 lên đầu
    return tuple(rng.permutation(np.flatnonzero(np.isin(groups, s))) for s in (g_tr, g_va, g_te))

# ---------- tiền xử lý chuỗi (mỗi phép biến đổi chỉ dùng dữ liệu của chính khách hàng) ----------
def interpolate_zheng(X):
    """Công thức (1) của [9]: trung bình hai ngày kề; 0 nếu một trong hai ngày kề cũng thiếu."""
    left = np.full_like(X, np.nan); right = np.full_like(X, np.nan)
    left[:, 1:] = X[:, :-1]; right[:, :-1] = X[:, 1:]
    mid = np.nan_to_num((left + right) / 2, nan=0.0)
    return np.where(np.isnan(X), mid, X)

def clip_outliers(F):
    """Công thức (2) của [9]: chặn trên tại avg + 2*std."""
    cap = F.mean(1, keepdims=True) + 2 * F.std(1, keepdims=True)
    return np.minimum(F, cap)

def minmax_rows(F):
    """Công thức (3) của [9]."""
    lo = F.min(1, keepdims=True); hi = F.max(1, keepdims=True)
    return (F - lo) / np.where(hi > lo, hi - lo, 1)

def weekly(F):
    n = F.shape[1]
    return np.stack([F[:, s:s + 7].mean(1) for s in range(0, n, 7)], axis=1).astype(np.float32)

def prep_zheng(X):
    return minmax_rows(clip_outliers(interpolate_zheng(X))).astype(np.float32)

def prep_zero_indicator(X):
    daily = minmax_rows(clip_outliers(np.nan_to_num(X, nan=0.0)))
    return np.hstack([weekly(daily), weekly(np.isnan(X).astype(np.float32))])
