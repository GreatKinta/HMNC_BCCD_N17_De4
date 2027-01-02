"""Đặc trưng, PCA, LDA, chọn đặc trưng."""
import numpy as np
from scipy.linalg import eigh

BASIC = ["mean", "median", "std", "max", "min", "total", "n_valid"]
NEW = ["cv", "zero_ratio", "max_zero_run", "miss_ratio", "max_miss_run", "slope", "half_ratio",
       "drop_count", "acf7", "fft_week", "weekend_ratio", "last90_ratio"]
NAMES = BASIC + NEW
LOG_COLS = ["mean", "median", "std", "max", "min", "total", "cv", "max_zero_run", "max_miss_run",
            "half_ratio", "weekend_ratio", "last90_ratio"]

def longest_run(B):
    run = np.zeros(len(B)); best = np.zeros(len(B))
    for t in range(B.shape[1]):
        run = (run + 1) * B[:, t]
        best = np.maximum(best, run)
    return best

def _block(X, weekday):
    n, T = X.shape
    X = X.astype(np.float64)
    obs = ~np.isnan(X); cnt = obs.sum(1); c1 = np.maximum(cnt, 1)
    Z = np.where(obs, X, 0.0)
    total = Z.sum(1); mean = total / c1
    C = np.where(obs, X - mean[:, None], 0.0)
    var = (C ** 2).sum(1) / c1; std = np.sqrt(var)
    Xs = np.sort(np.where(obs, X, np.inf), axis=1)
    r = np.arange(n)
    median = np.where(cnt > 0, (Xs[r, (c1 - 1) // 2] + Xs[r, c1 // 2]) / 2, 0)
    mn = np.where(cnt > 0, Xs[:, 0], 0); mx = np.where(cnt > 0, Xs[r, c1 - 1], 0)
    mean_of = lambda m: (Z * m).sum(1) / np.maximum((obs & m).sum(1), 1)
    cv = std / (mean + 1e-6)
    zero = (obs & (X == 0)).sum(1) / c1
    mzr = longest_run(obs & (X == 0)); mmr = longest_run(~obs)
    t = np.arange(T, dtype=float)[None, :]
    tm = (obs * t).sum(1) / c1
    tc = np.where(obs, t - tm[:, None], 0)
    slope = (tc * C).sum(1) / np.maximum((tc ** 2).sum(1), 1) * 365 / (mean + 1e-6)   # thay đổi tương đối/năm
    slope = np.clip(slope, -10, 10)
    col = np.arange(T)[None, :]
    half = np.clip(mean_of(col >= T // 2) / (mean_of(col < T // 2) + 1e-6), 0, 100)
    last90 = np.clip(mean_of(col >= T - 90) / (mean + 1e-6), 0, 100)
    wk = np.stack([(Z[:, s:s + 7].sum(1)) / np.maximum(obs[:, s:s + 7].sum(1), 1) for s in range(0, T - 6, 7)], 1)
    wn = np.stack([obs[:, s:s + 7].sum(1) for s in range(0, T - 6, 7)], 1)
    drops = np.zeros(n)
    for w in range(4, wk.shape[1]):
        prev = wk[:, w - 4:w].mean(1)
        drops += (wn[:, w] >= 4) & (prev > 0) & (wk[:, w] < 0.5 * prev)
    den = (C ** 2).sum(1)
    acf7 = (C[:, 7:] * C[:, :-7]).sum(1) / np.where(den > 0, den, 1)
    P = np.abs(np.fft.rfft(C, axis=1)) ** 2
    f = np.fft.rfftfreq(T)
    band = np.abs(f - 1 / 7) < 0.004
    fftw = P[:, band].sum(1) / np.where(P[:, 1:].sum(1) > 0, P[:, 1:].sum(1), 1)
    we = weekday >= 5
    weekend = np.clip(mean_of(we[None, :]) / (mean_of(~we[None, :]) + 1e-6), 0, 100)
    return np.stack([mean, median, std, mx, mn, total, cnt, cv, zero, mzr, 1 - cnt / T, mmr,
                     slope, half, drops, acf7, fftw, weekend, last90], 1)

def engineer(X, dates):
    wd = dates.weekday.to_numpy()
    return np.vstack([_block(X[s:s + 5000], wd) for s in range(0, len(X), 5000)])

class Scaler:
    """log1p cho biến lệch phải -> chặn phân vị 0,5%-99,5% -> z-score; tất cả khớp trên huấn luyện."""
    def fit(self, F, names):
        self.log = np.array([n in LOG_COLS for n in names])
        G = self._log(F)
        self.lo, self.hi = np.quantile(G, .005, axis=0), np.quantile(G, .995, axis=0)
        G = np.clip(G, self.lo, self.hi)
        self.mu, self.sd = G.mean(0), G.std(0) + 1e-12
        return self
    def _log(self, F):
        G = F.copy(); G[:, self.log] = np.log1p(np.maximum(G[:, self.log], 0)); return G
    def transform(self, F):
        return (np.clip(self._log(F), self.lo, self.hi) - self.mu) / self.sd

def fisher(F, y):
    a, b = F[y == 1], F[y == 0]
    return (a.mean(0) - b.mean(0)) ** 2 / (a.var(0) + b.var(0) + 1e-12)

class PCA:
    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean = X.mean(0); C = X - self.mean
        S = C.T @ C / (len(X) - 1)
        lam, V = np.linalg.eigh(S)
        o = np.argsort(lam)[::-1]
        self.lam, V = np.maximum(lam[o], 0), V[:, o]
        sign = np.sign(V[np.abs(V).argmax(0), np.arange(V.shape[1])])
        self.V = V * sign
        self.ratio = self.lam / self.lam.sum()
        return self
    def transform(self, X, k):
        return (np.asarray(X, dtype=np.float64) - self.mean) @ self.V[:, :k]
    def k_for(self, share):
        return int(np.searchsorted(np.cumsum(self.ratio), share) + 1)
    def t2_spe(self, X, k):
        C = np.asarray(X, dtype=np.float64) - self.mean
        T = C @ self.V[:, :k]
        t2 = (T ** 2 / self.lam[:k]).sum(1)
        spe = ((C - T @ self.V[:, :k].T) ** 2).sum(1)
        return t2, spe

def lda(X, y, ridge=1e-3):   # cộng 1e-3*I vì S_W suy biến (n_valid cộng tuyến với miss_ratio)
    m1, m0 = X[y == 1].mean(0), X[y == 0].mean(0)
    SW = sum((X[y == c] - X[y == c].mean(0)).T @ (X[y == c] - X[y == c].mean(0)) for c in (0, 1))
    SW = SW + ridge * np.eye(X.shape[1])
    m = X.mean(0)
    SB = sum((y == c).sum() * np.outer(X[y == c].mean(0) - m, X[y == c].mean(0) - m) for c in (0, 1))
    lam, V = eigh(SB, SW)                       # S_B w = lambda S_W w
    w = V[:, -1]
    if w @ (m1 - m0) < 0: w = -w
    w_closed = np.linalg.solve(SW, m1 - m0)
    return w / np.linalg.norm(w), w_closed / np.linalg.norm(w_closed), lam[-1]
