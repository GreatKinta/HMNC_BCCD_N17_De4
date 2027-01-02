import numpy as np, pandas as pd, pickle, time
from sklearn.neural_network import MLPClassifier
from .chung import *
from .mang_noron import MLP
from . import danh_gia as ev

def zfit(M, tr):
    mu, sd = M[tr].mean(0), M[tr].std(0) + 1e-6
    return ((M - mu) / sd).astype(np.float32)

def train_mlp(X, y, tr, va, seed, hidden=(32, 16), act="relu", init="he", lam=1e-4, dropout=0.0, opt="momentum",
              eta=0.02, batch=128, epochs=40, patience=8, dtype=np.float64):
    m = MLP([X.shape[1], *hidden, 1], act=act, init=init, lam=lam, dropout=dropout, seed=seed, dtype=dtype)
    h = m.fit(X[tr], y[tr], X[va], y[va], opt=opt, eta=eta, batch=batch, epochs=epochs, patience=patience, val_metric=ev.auc)
    return m, h

def row(name, m, h, X, y, tr, va):
    s = m.predict(X[va])
    return {"Cấu hình": name, "Epoch dùng": h["best_epoch"], "J huấn luyện": round(h["train"][h["best_epoch"] - 1], 4),
            "J kiểm định": round(h["val"][h["best_epoch"] - 1], 4), "AUC huấn luyện": round(ev.auc(y[tr], m.predict(X[tr])), 4),
            "AUC": round(ev.auc(y[va], s), 4), "MAP@100": round(ev.map_at(y[va], s, 100), 4),
            "MAP@200": round(ev.map_at(y[va], s, 200), 4), "Tiêu chí chọn": round(ev.sel(y[va], s), 4)}

def run(seed):
    d = np.load(CACHE / "prep.npz"); y = d["y"].astype(float); tr, va = d["tr"], d["va"]
    Z = d["Fz"]; rng = np.random.default_rng(seed)
    # 5.2 kiểm tra gradient
    i = rng.choice(tr, 20, replace=False); rows = []
    for name, hidden, act in (("19-8-1 (tanh)", (8,), "tanh"), ("19-10-8-6-1 (sigmoid)", (10, 8, 6), "sigmoid"), ("19-10-8-1 (ReLU)", (10, 8), "relu")):
        m = MLP([Z.shape[1], *hidden, 1], act=act, init="xavier", lam=1e-3, seed=seed)
        rows += [{"Kiến trúc": name, "Tham số": a, "Kích thước": b, "Sai số tương đối": f"{c:.2e}"} for a, b, c in m.grad_check(Z[i].copy(), y[i])]
    save_table("bang_5_1", pd.DataFrame(rows)); gmax = max(float(r["Sai số tương đối"]) for r in rows)
    print("grad max", gmax, flush=True)

    base = dict(hidden=(32, 16))
    def batch_exp(name, variants):
        out, hs = [], {}
        for lab, kw in variants:
            m, h = train_mlp(Z, y, tr, va, seed, **{**base, **kw}); out.append(row(lab, m, h, Z, y, tr, va)); hs[lab] = (m, h, kw)
        t = pd.DataFrame(out); save_table(name, t); print(t.to_string(), flush=True)
        return t, hs
    t_arch, h_arch = batch_exp("bang_5_2", [(f"19-{'-'.join(map(str, a))}-1", dict(hidden=a)) for a in ((32,), (32, 16), (64, 32), (128, 64, 32))])
    t_init, h_init = batch_exp("bang_5_3", [("Toàn 0", dict(init="zeros")), ("Hằng số 0,5", dict(init="const")), ("Xavier", dict(init="xavier")), ("He", dict(init="he"))])
    t_act, h_act = batch_exp("bang_5_4", [("ReLU + He", dict(act="relu", init="he")), ("tanh + Xavier", dict(act="tanh", init="xavier")),
                                          ("sigmoid + Xavier", dict(act="sigmoid", init="xavier")),
                                          ("sigmoid 5 tầng ẩn", dict(act="sigmoid", init="xavier", hidden=(16,) * 5)),
                                          ("ReLU 5 tầng ẩn", dict(act="relu", init="he", hidden=(16,) * 5))])
    plt.figure(figsize=(7, 3.6))
    for lab in ("sigmoid 5 tầng ẩn", "ReLU 5 tầng ẩn"):
        G = np.array(h_act[lab][1]["gnorm"]); plt.plot(range(1, 7), G[:3].mean(0), "o-", label=lab)
    plt.yscale("log"); plt.xlabel("Tầng trọng số (1 = gần đầu vào)"); plt.ylabel("||∂J/∂W|| (TB 3 epoch đầu)"); plt.legend(); savefig("hinh_5_1")
    m0 = h_init["Toàn 0"][0]; mc = h_init["Hằng số 0,5"][0]
    sym = dict(zero_W1_max=float(np.abs(m0.W[0]).max()), const_W1_col_std=float(mc.W[0].std(1).max()), zero_pred_std=float(m0.predict(Z[va]).std()))
    t_opt, h_opt = batch_exp("bang_5_5", [("SGD mini-batch", dict(opt="sgd", eta=0.02, patience=None)), ("Momentum", dict(patience=None)),
                                          ("Nesterov", dict(opt="nesterov", patience=None)), ("Adam", dict(opt="adam", eta=0.002, patience=None))])
    plt.figure(figsize=(7, 3.6))
    for lab, (m, h, kw) in h_opt.items():
        plt.plot(range(1, len(h["train"]) + 1), h["train"], label=lab)
    plt.xlabel("Epoch"); plt.ylabel("J huấn luyện"); plt.legend(); savefig("hinh_5_2")
    big = dict(hidden=(64, 32))
    t_reg, h_reg = batch_exp("bang_5_6", [("L2 = 0, không dừng sớm", dict(**big, lam=0, epochs=80, patience=None)),
                                          ("L2 = 1e-4", dict(**big, lam=1e-4)), ("L2 = 1e-3", dict(**big, lam=1e-3)),
                                          ("L2 = 1e-2", dict(**big, lam=1e-2)), ("Dropout 0,3", dict(**big, dropout=.3))])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for a, lab in zip(ax, ("L2 = 0, không dừng sớm", "L2 = 1e-3")):
        h = h_reg[lab][1]
        a.plot(h["train"], label="huấn luyện"); a.plot(h["val"], label="kiểm định"); a.set_title(lab); a.set_xlabel("Epoch"); a.set_ylabel("J"); a.legend()
    savefig("hinh_5_3")
    # chọn cấu hình tốt nhất trên kiểm định
    cands = []
    for t, hs in ((t_arch, h_arch), (t_act, h_act), (t_opt, h_opt), (t_reg, h_reg)):
        for _, r in t.iterrows():
            cands.append((r["Tiêu chí chọn"], r["Cấu hình"], hs[r["Cấu hình"]]))
    _, bname, (mbest, hbest, kw) = max(cands, key=lambda c: c[0])
    cfg = {**base, **kw}
    print("BEST", bname, cfg)

    # đầu vào chuỗi
    W = zfit(d["W"], tr); A = zfit(d["A"], tr)
    srows = [row("Đặc trưng tổng hợp (19)", mbest, hbest, Z, y, tr, va)]; store = {"MLP-đặc trưng": mbest}
    for lab, X, kw2 in (("Chuỗi tuần (148)", W, dict(hidden=(64, 32), lam=1e-3, eta=0.01, dtype=np.float32)),
                        ("Chuỗi ngày (1035)", A, dict(hidden=(64, 32), lam=1e-3, eta=0.005, epochs=15, patience=4, dtype=np.float32))):
        best = None
        for l in (1e-3, 1e-2):
            m, h = train_mlp(X, y, tr, va, seed, **{**kw2, "lam": l}); r = row(lab, m, h, X, y, tr, va)
            if best is None or r["Tiêu chí chọn"] > best[0]["Tiêu chí chọn"]: best = (r, m, h, l)
        srows.append(best[0]); store["MLP-chuỗi tuần" if "tuần" in lab else "MLP-chuỗi ngày"] = best[1]
        print(best[0], flush=True)
    save_table("bang_5_7", pd.DataFrame(srows))
    # đối chứng sklearn cùng kiến trúc
    act = {"relu": "relu", "tanh": "tanh", "sigmoid": "logistic"}[cfg.get("act", "relu")]
    sk = MLPClassifier(hidden_layer_sizes=cfg["hidden"], activation=act, solver="sgd", learning_rate_init=0.02, momentum=0.9,
                       nesterovs_momentum=False, batch_size=128, alpha=cfg.get("lam", 1e-4) * 128, max_iter=hbest["best_epoch"],
                       random_state=seed, n_iter_no_change=1000).fit(Z[tr], y[tr])
    a, b = ev.summary(y[va], mbest.predict(Z[va])), ev.summary(y[va], sk.predict_proba(Z[va])[:, 1])
    save_table("bang_5_8", pd.DataFrame([{"Chỉ số": k, "Tự cài đặt": round(a[k], 4), "scikit-learn": round(b[k], 4), "Chênh lệch": round(a[k] - b[k], 4)} for k in a]))
    save_json("mlp", dict(grad_max=gmax, best_name=bname, best_cfg={**cfg}, best_epoch=hbest["best_epoch"], **sym))
    pickle.dump(store, open(CACHE / "mlp.pkl", "wb"))
    print(pd.DataFrame(srows).to_string()); print(pd.read_csv(TAB / "bang_5_8.csv").to_string()); print(sym)
