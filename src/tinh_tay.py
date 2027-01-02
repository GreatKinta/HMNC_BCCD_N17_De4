"""In kết quả đối chiếu cho Phụ lục A: tính tay từng bước và so với hàm trong src/."""
import numpy as np, json
from .chung import *
from . import dac_trung as ft, toi_uu_tuyen_tinh as ol, perceptron as pc
from .mang_noron import MLP

def f4(a): return np.round(a, 4).tolist()
def sg(z): return 1 / (1 + np.exp(-z))

def run(seed):
    d = np.load(CACHE / "prep.npz"); y = d["y"]; tr = d["tr"]; y_train = y[tr]; Z = d["Fz"][tr]
    cols = np.argsort(-ft.fisher(Z, y_train))[:2]
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y_train == 1); neg = np.flatnonzero(y_train != 1)
    p = rng.choice(pos, 3, replace=False); n = rng.choice(neg, 3, replace=False)
    idx = [p[0], n[0], p[1], n[1], p[2], n[2]]
    X = np.round(Z[idx][:, cols], 4); t01 = y_train[idx].astype(float); t = 2 * t01 - 1
    H = {"features": [ft.NAMES[c] for c in cols], "idx": [int(i) for i in idx], "X": X.tolist(), "y": t01.tolist()}
    # (a) một bước GD
    w = np.zeros(3); Xb = np.c_[X, np.ones(6)]; yh = sg(Xb @ w); J = -np.mean(t01 * np.log(yh) + (1 - t01) * np.log(1 - yh))
    g = Xb.T @ (yh - t01) / 6; w1 = w - 0.1 * g; yh1 = sg(Xb @ w1); J1 = -np.mean(t01 * np.log(yh1) + (1 - t01) * np.log(1 - yh1))
    wc, _ = ol.train(X, t01, eta=.1, lam=0, n_updates=1)
    H["gd"] = dict(yhat=f4(yh), J=round(J, 4), grad=f4(g), w1=f4(w1), z1=f4(Xb @ w1), yhat1=f4(yh1), J1=round(J1, 4), diff=float(np.abs(wc - w1).max()))
    # (b) một epoch PLA
    w = np.zeros(3); steps = []
    for i in range(6):
        gv = float(w @ Xb[i]); m = float(t[i] * gv); upd = m <= 0
        if upd: w = w + t[i] * Xb[i]
        steps.append(dict(i=i + 1, x=f4(Xb[i]), y=int(t[i]), g=round(gv, 4), yg=round(m, 4), upd=upd, w=f4(w)))
    H["pla"] = steps; H["pla_diff"] = float(np.abs(pc.train(X, t, epochs=1)["w"] - w).max())
    # mạng 2-2-1
    W1 = np.array([[.2, -.3], [.4, .1]]); b1 = np.zeros(2); w2 = np.array([.5, -.6]); b2 = 0.0
    x = X[0]; yy = t01[0]
    def fwd(W1, b1, w2, b2):
        z1 = W1 @ x + b1; a1 = sg(z1); z2 = w2 @ a1 + b2; o = sg(z2)
        return z1, a1, z2, o, -(yy * np.log(o) + (1 - yy) * np.log(1 - o))
    z1, a1, z2, o, J = fwd(W1, b1, w2, b2)
    d2 = o - yy; d1 = w2 * d2 * a1 * (1 - a1); gW1 = np.outer(d1, x); gw2 = d2 * a1
    nW1, nb1, nw2, nb2 = W1 - .5 * gW1, b1 - .5 * d1, w2 - .5 * gw2, b2 - .5 * d2
    e = 1e-5; P = W1.copy(); P[0, 0] += e; M = W1.copy(); M[0, 0] -= e
    num = (fwd(P, b1, w2, b2)[4] - fwd(M, b1, w2, b2)[4]) / (2 * e)
    m = MLP([2, 2, 1], act="sigmoid", init="zeros", lam=0)
    m.W = [W1.T.copy(), w2[:, None].copy()]; m.b = [b1.copy(), np.array([b2])]     # mã dùng quy ước hàng = đầu vào
    gW, gb = m.backward(x[None, :], np.array([yy]))
    H["mlp"] = dict(x=f4(x), y=yy, z1=f4(z1), a1=f4(a1), z2=round(float(z2), 4), yhat=round(float(o), 4), J=round(float(J), 4), d2=round(float(d2), 4), d1=f4(d1),
                    gW1=f4(gW1), gw2=f4(gw2), W1=f4(nW1), b1=f4(nb1), w2=f4(nw2), b2=round(float(nb2), 4), J1=round(float(fwd(nW1, nb1, nw2, nb2)[4]), 4),
                    num=float(num), ana=float(gW1[0, 0]), diff=float(max(np.abs(gW[0].T - gW1).max(), np.abs(gW[1][:, 0] - gw2).max())))
    # PCA, LDA trên 6 mẫu
    mu = X.mean(0); C = X - mu; S = C.T @ C / 5
    tr_, det = S[0, 0] + S[1, 1], S[0, 0] * S[1, 1] - S[0, 1] ** 2
    lam = np.array([(tr_ + np.sqrt(tr_ ** 2 - 4 * det)) / 2, (tr_ - np.sqrt(tr_ ** 2 - 4 * det)) / 2])
    V = []
    for l in lam:
        v = np.array([S[0, 1], l - S[0, 0]]); v = v / np.linalg.norm(v); v *= np.sign(v[np.abs(v).argmax()]); V.append(v)
    V = np.array(V).T; pm = ft.PCA().fit(X)
    mp, mn = X[t01 == 1].mean(0), X[t01 == 0].mean(0)
    SW = (X[t01 == 1] - mp).T @ (X[t01 == 1] - mp) + (X[t01 == 0] - mn).T @ (X[t01 == 0] - mn)
    singular = np.linalg.matrix_rank(SW) < 2
    if singular: SW = SW + 1e-3 * np.eye(2)
    detw = SW[0, 0] * SW[1, 1] - SW[0, 1] ** 2
    inv = np.array([[SW[1, 1], -SW[0, 1]], [-SW[0, 1], SW[0, 0]]]) / detw
    wl = inv @ (mp - mn); wn = wl / np.linalg.norm(wl)
    H["pca"] = dict(mean=f4(mu), C=f4(C), S=f4(S), trace=round(float(tr_), 4), det=round(float(det), 4), lam=f4(lam), V=f4(V), ratio=f4(lam / lam.sum()),
                    proj=f4(C[0] @ V), diff=float(max(np.abs(pm.lam - lam).max(), np.abs(pm.V - V).max())))
    H["lda"] = dict(mp=f4(mp), mn=f4(mn), SW=f4(SW), detw=round(float(detw), 4), inv=f4(inv), w=f4(wl), wn=f4(wn), proj=f4(X @ wn), singular=bool(singular),
                    diff=float(np.abs(ft.lda(X, t01.astype(int), ridge=0 if not singular else 1e-3)[1] - wn).max()))
    save_json("tinh_tay", H)
    print(json.dumps(H, default=float, ensure_ascii=False))
