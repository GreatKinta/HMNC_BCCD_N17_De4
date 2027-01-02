"""Chỉ số xếp hạng và bootstrap."""
import numpy as np
from sklearn.metrics import roc_auc_score

def order_desc(s, seed=12345):
    """Xếp điểm giảm dần; các điểm bằng nhau được phá hòa NGẪU NHIÊN (không theo thứ tự dòng trong tệp)."""
    tie = np.random.default_rng(seed).random(len(s))
    return np.lexsort((tie, -np.round(s, 12)))

def ranked(y, s):
    return y[order_desc(s)]

def map_at(y, s, N):
    r = ranked(y, s)[:N].astype(float)
    if r.sum() == 0: return 0.0
    P = np.cumsum(r) / np.arange(1, len(r) + 1)
    return float((r * P).sum() / r.sum())

def precision_at(y, s, N):
    return float(ranked(y, s)[:N].mean())

def recall_at(y, s, N):
    return float(ranked(y, s)[:N].sum() / y.sum())

def auc(y, s):
    return float(roc_auc_score(y, s))

def summary(y, s):
    return {"MAP@100": map_at(y, s, 100), "MAP@200": map_at(y, s, 200), "AUC": auc(y, s),
            "P@100": precision_at(y, s, 100), "P@200": precision_at(y, s, 200)}

def sel(y, s):
    """Tiêu chí chọn mô hình trên tập kiểm định."""
    return (map_at(y, s, 100) + map_at(y, s, 200)) / 2

def bootstrap(y, scores: dict, B=1000, seed=0):
    """Bootstrap ghép cặp: cùng chỉ số mẫu lại cho mọi mô hình."""
    rng = np.random.default_rng(seed); n = len(y)
    out = {k: {"MAP@100": [], "MAP@200": [], "AUC": []} for k in scores}
    for _ in range(B):
        i = rng.integers(0, n, n); yi = y[i]
        for k, s in scores.items():
            si = s[i]; o = order_desc(si); r = yi[o]
            for N in (100, 200):
                t = r[:N].astype(float); P = np.cumsum(t) / np.arange(1, N + 1)
                out[k][f"MAP@{N}"].append((t * P).sum() / max(t.sum(), 1))
            # AUC theo hạng (điểm liên tục)
            rank = np.empty(n); rank[o[::-1]] = np.arange(1, n + 1)
            p = yi.sum()
            out[k]["AUC"].append((rank[yi == 1].sum() - p * (p + 1) / 2) / (p * (n - p)))
    return {k: {m: np.array(v) for m, v in d.items()} for k, d in out.items()}

def psi(a, b, bins=10):
    q = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    q[0], q[-1] = -np.inf, np.inf
    pa = np.histogram(a, q)[0] / len(a) + 1e-6; pb = np.histogram(b, q)[0] / len(b) + 1e-6
    return float(((pa - pb) * np.log(pa / pb)).sum())
