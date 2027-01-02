"""PLA, Pocket và kiểm tra khả tách tuyến tính. Nhãn ±1, x~=(x,1), w~0=0, sai khi y*g <= 0."""
import numpy as np
from scipy.optimize import linprog

def train(X, y, epochs=20, eta=1.0, seed=None):
    Xb = np.hstack([X, np.ones((len(X), 1))]); n = len(y)
    w = np.zeros(Xb.shape[1]); best_w = w.copy(); best_err = n
    rng = None if seed is None else np.random.default_rng(seed)
    pla_hist, pocket_hist, updates = [], [], 0
    for _ in range(epochs):
        order = np.arange(n) if rng is None else rng.permutation(n)
        start, changed = 0, False
        while start < n:
            chunk = order[start:start + 256]
            bad = np.flatnonzero(y[chunk] * (Xb[chunk] @ w) <= 0)    # tìm mẫu sai đầu tiên
            if len(bad) == 0:
                start += len(chunk); continue
            i = chunk[bad[0]]
            w = w + eta * y[i] * Xb[i]; updates += 1; changed = True
            start += bad[0] + 1
            err = np.count_nonzero(y * (Xb @ w) <= 0)
            if err < best_err: best_err, best_w = err, w.copy()
        pla_hist.append(np.count_nonzero(y * (Xb @ w) <= 0) / n)
        pocket_hist.append(best_err / n)
        if not changed: break
    return dict(w=w, pocket=best_w, pla_err=pla_hist, pocket_err=pocket_hist, updates=updates)

def score(w, X):
    return X @ w[:-1] + w[-1]

def separability_lp(X, y):
    """Bài toán khả thi: y_i (w.x_i + b) >= 1 với mọi i."""
    Xb = np.hstack([X, np.ones((len(X), 1))])
    res = linprog(np.zeros(Xb.shape[1]), A_ub=-(y[:, None] * Xb), b_ub=-np.ones(len(y)),
                  bounds=[(None, None)] * Xb.shape[1], method="highs")
    return res.status, res.message
