"""Hồi quy logistic: GD theo lô, SGD, mini-batch, momentum, Nesterov, Adam (tự cài đặt)."""
import numpy as np

def sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))

def loss_grad(w, Xb, y, lam):
    """Xb đã thêm cột 1; w[-1] là hệ số tự do (không chính quy hóa)."""
    z = Xb @ w
    loss = np.mean(np.logaddexp(0, z) - y * z) + 0.5 * lam * np.sum(w[:-1] ** 2)
    g = Xb.T @ (sigmoid(z) - y) / len(y)
    g[:-1] += lam * w[:-1]
    return loss, g

def add_bias(X):
    return np.hstack([X, np.ones((len(X), 1))])

def train(X, y, eta=0.1, lam=1e-4, method="gd", batch=None, n_updates=1000, beta=0.9, seed=0, log_every=1, tol=None):
    Xb = add_bias(X); n = len(y); rng = np.random.default_rng(seed)
    w = np.zeros(Xb.shape[1]); v = np.zeros_like(w); s = np.zeros_like(w)
    bs = n if batch is None else batch
    perm = rng.permutation(n); pos = 0; hist = []
    for it in range(1, n_updates + 1):
        if bs < n:
            if pos + bs > n: perm = rng.permutation(n); pos = 0
            idx = perm[pos:pos + bs]; pos += bs
            Xi, yi = Xb[idx], y[idx]
        else:
            Xi, yi = Xb, y
        look = w - eta * beta * v if method == "nesterov" else w
        _, g = loss_grad(look, Xi, yi, lam)
        if method in ("momentum", "nesterov"):
            v = beta * v + g; w = w - eta * v
        elif method == "adam":
            v = 0.9 * v + 0.1 * g; s = 0.999 * s + 0.001 * g * g
            w = w - eta * (v / (1 - 0.9 ** it)) / (np.sqrt(s / (1 - 0.999 ** it)) + 1e-8)
        else:
            w = w - eta * g
        if it % log_every == 0 or it == 1:
            J = loss_grad(w, Xb, y, lam)[0]
            hist.append((it, J))
            if tol is not None and J <= tol: break
    return w, np.array(hist)

def predict(w, X):
    return sigmoid(add_bias(X) @ w)

def grad_check(X, y, lam, seed=0, eps=1e-6):
    rng = np.random.default_rng(seed); Xb = add_bias(X)
    w = rng.normal(0, 0.5, Xb.shape[1])
    g = loss_grad(w, Xb, y, lam)[1]
    num = np.array([(loss_grad(w + eps * e, Xb, y, lam)[0] - loss_grad(w - eps * e, Xb, y, lam)[0]) / (2 * eps)
                    for e in np.eye(len(w))])
    return np.linalg.norm(g - num) / (np.linalg.norm(g) + np.linalg.norm(num))
