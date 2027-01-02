"""MLP bằng NumPy: forward, backward (BP1-BP4), grad_check, train."""
import numpy as np

def sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))

ACT = {"relu": (lambda z: np.maximum(z, 0), lambda z, a: (z > 0).astype(z.dtype)),
       "tanh": (np.tanh, lambda z, a: 1 - a * a),
       "sigmoid": (sigmoid, lambda z, a: a * (1 - a))}

class MLP:
    def __init__(self, sizes, act="relu", init="he", lam=1e-4, dropout=0.0, seed=0, dtype=np.float64, const=0.5):
        rng = np.random.default_rng(seed); self.rng = np.random.default_rng(seed + 1)
        self.act, self.lam, self.dropout, self.dtype = act, lam, dropout, dtype
        self.W, self.b = [], []
        for i, o in zip(sizes[:-1], sizes[1:]):
            if init == "zeros": W = np.zeros((i, o))
            elif init == "const": W = np.full((i, o), const)
            elif init == "xavier": W = rng.uniform(-1, 1, (i, o)) * np.sqrt(6 / (i + o))
            else: W = rng.normal(0, np.sqrt(2 / i), (i, o))
            self.W.append(W.astype(dtype)); self.b.append(np.zeros(o, dtype=dtype))

    def forward(self, X, train=False):
        a = X; A, Z, M = [X], [], []
        for l in range(len(self.W) - 1):
            z = a @ self.W[l] + self.b[l]; a = ACT[self.act][0](z); m = None
            if train and self.dropout > 0:
                m = (self.rng.random(a.shape) >= self.dropout).astype(self.dtype) / (1 - self.dropout); a = a * m
            Z.append(z); A.append(a); M.append(m)
        z = a @ self.W[-1] + self.b[-1]; Z.append(z)
        return sigmoid(z), A, Z, M

    def loss(self, X, y):
        z = self.forward(X)[2][-1][:, 0]
        return float(np.mean(np.logaddexp(0, z) - y * z) + 0.5 * self.lam * sum(np.sum(W * W) for W in self.W))

    def backward(self, X, y, train=False):
        out, A, Z, M = self.forward(X, train)
        delta = (out - y[:, None]) / len(y)                              # BP1
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for l in range(len(self.W) - 1, -1, -1):
            gW[l] = A[l].T @ delta + self.lam * self.W[l]                # BP4
            gb[l] = delta.sum(0)                                         # BP3
            if l > 0:
                d = ACT[self.act][1](Z[l - 1], ACT[self.act][0](Z[l - 1]))
                delta = (delta @ self.W[l].T) * d                        # BP2
                if M[l - 1] is not None: delta = delta * M[l - 1]
        return gW, gb

    def grad_check(self, X, y, eps=1e-6):
        gW, gb = self.backward(X, y); rows = []
        for kind, params, grads in (("W", self.W, gW), ("b", self.b, gb)):
            for l, (p, g) in enumerate(zip(params, grads)):
                num = np.zeros_like(p)
                for idx in np.ndindex(p.shape):
                    old = p[idx]
                    p[idx] = old + eps; hi = self.loss(X, y)
                    p[idx] = old - eps; lo = self.loss(X, y)
                    p[idx] = old; num[idx] = (hi - lo) / (2 * eps)
                rel = np.linalg.norm(g - num) / max(np.linalg.norm(g) + np.linalg.norm(num), 1e-12)
                rows.append((f"{kind}({l + 1})", "x".join(map(str, p.shape)), float(rel)))
        return rows

    def predict(self, X):
        return np.concatenate([self.forward(X[s:s + 8192].astype(self.dtype))[0][:, 0] for s in range(0, len(X), 8192)])

    def fit(self, X, y, Xv=None, yv=None, opt="momentum", eta=0.05, batch=128, epochs=40, beta=0.9,
            patience=None, val_metric=None):
        X = X.astype(self.dtype); y = y.astype(self.dtype)
        P = self.W + self.b
        V = [np.zeros_like(p) for p in P]; S = [np.zeros_like(p) for p in P]
        hist = {"train": [], "val": [], "gnorm": []}; best = (-np.inf, None, 0); it = 0
        for ep in range(1, epochs + 1):
            perm = self.rng.permutation(len(y))
            for s in range(0, len(y), batch):
                idx = perm[s:s + batch]; it += 1
                if opt == "nesterov":
                    for p, v in zip(P, V): p -= eta * beta * v
                gW, gb = self.backward(X[idx], y[idx], train=True)
                if opt == "nesterov":
                    for p, v in zip(P, V): p += eta * beta * v
                for k, (p, g) in enumerate(zip(P, gW + gb)):
                    if opt == "sgd": p -= eta * g
                    elif opt in ("momentum", "nesterov"):
                        V[k] = beta * V[k] + g; p -= eta * V[k]
                    else:
                        V[k] = 0.9 * V[k] + 0.1 * g; S[k] = 0.999 * S[k] + 0.001 * g * g
                        p -= eta * (V[k] / (1 - 0.9 ** it)) / (np.sqrt(S[k] / (1 - 0.999 ** it)) + 1e-8)
            hist["train"].append(self.loss(X, y))
            hist["gnorm"].append([float(np.linalg.norm(g)) for g in self.backward(X[:2000], y[:2000])[0]])
            if Xv is not None:
                hist["val"].append(self.loss(Xv.astype(self.dtype), yv.astype(self.dtype)))
                score = val_metric(yv, self.predict(Xv)) if val_metric else -hist["val"][-1]
                if score > best[0]: best = (score, [p.copy() for p in P], ep)
                if patience and ep - best[2] >= patience: break
        if patience and best[1] is not None:
            for p, q in zip(P, best[1]): p[...] = q
        hist["best_epoch"] = best[2] if patience else len(hist["train"])
        return hist
