import numpy as np, pandas as pd, time
from sklearn.linear_model import LogisticRegression
from .chung import *
from . import toi_uu_tuyen_tinh as ol, danh_gia as ev, dac_trung as ft

LAMS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]

def fit_lr(Xtr, ytr, lam, n=600, eta=0.5):
    return ol.train(Xtr, ytr, eta=eta, lam=lam, method="nesterov", n_updates=n, beta=0.9, log_every=100)[0]

def run(seed):
    d = np.load(CACHE / "prep.npz"); y = d["y"].astype(float); tr, va, te = d["tr"], d["va"], d["te"]
    Z, F = d["Fz"], d["F"]; Xtr, ytr, Xv, yv = Z[tr], y[tr], Z[va], y[va]
    # chọn lambda trên kiểm định
    rows = []
    for lam in LAMS:
        w = fit_lr(Xtr, ytr, lam); s = ol.predict(w, Xv)
        rows.append({"lambda": lam, **ev.summary(yv, s), "Tiêu chí chọn": ev.sel(yv, s)})
    t = pd.DataFrame(rows); save_table("bang_4_0", t.round(4)); lam = float(t.loc[t["Tiêu chí chọn"].idxmax(), "lambda"])
    Xb = ol.add_bias(Xtr)
    wstar, _ = ol.train(Xtr, ytr, eta=0.5, lam=lam, method="nesterov", n_updates=4000, log_every=4000)
    Jstar = ol.loss_grad(wstar, Xb, ytr, lam)[0]

    # GD / SGD / mini-batch
    n = len(ytr); hist = {}; info = []
    for name, batch, eta, ups in (("GD theo lô", None, 0.5, 300), ("Mini-batch 128", 128, 0.1, 30 * (n // 128)), ("SGD (1 mẫu)", 1, 0.005, 5 * n)):
        t0 = time.time()
        w, h = ol.train(Xtr, ytr, eta=eta, lam=lam, method="gd", batch=batch, n_updates=ups, seed=seed, log_every=max(ups // 100, 1))
        dt = time.time() - t0; hist[name] = (h, batch or n)
        info.append({"Phương pháp": name, "eta": eta, "Số cập nhật": ups, "Số epoch": round(ups * (batch or n) / n, 1),
                     "J cuối": round(float(h[-1, 1]), 5), "MAP@200 (val)": round(ev.map_at(yv, ol.predict(w, Xv), 200), 4),
                     "Thời gian (s)": round(dt, 1)})
    save_table("bang_4_1", pd.DataFrame(info))
    plt.figure(figsize=(7, 3.6))
    for name, (h, bs) in hist.items():
        plt.plot(h[:, 0] * bs / n, h[:, 1], label=name)
    plt.xscale("log"); plt.xlabel("Số epoch (thang log)"); plt.ylabel("J (BCE + L2) trên tập huấn luyện"); plt.ylim(Jstar - .005, Jstar + .12); plt.legend(); savefig("hinh_4_1")

    # momentum, cùng khởi tạo w=0, cùng eta
    target = Jstar + 0.002; rows = []; plt.figure(figsize=(7, 3.6))
    for name, meth, eta in (("GD", "gd", .1), ("Momentum 0,9", "momentum", .1), ("Nesterov 0,9", "nesterov", .1), ("Adam", "adam", .1)):
        w, h = ol.train(Xtr, ytr, eta=eta, lam=lam, method=meth, n_updates=3000, log_every=1)
        k = np.flatnonzero(h[:, 1] <= target)
        rows.append({"Phương pháp": name, "eta": eta, "Số cập nhật để J <= J*+0,002": int(h[k[0], 0]) if len(k) else ">3000",
                     "J sau 3000 bước": round(float(h[-1, 1]), 6)})
        plt.plot(h[:, 0], h[:, 1], label=name)
    plt.axhline(target, ls="--", c="k", lw=.8, label="J* + 0,002"); plt.xscale("log"); plt.ylim(Jstar - .005, Jstar + .12)
    plt.xlabel("Số lần cập nhật"); plt.ylabel("J"); plt.legend(); savefig("hinh_4_2"); save_table("bang_4_2", pd.DataFrame(rows))

    # tốc độ học và chuẩn hóa
    R = np.nan_to_num(F[tr])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); rows = []
    for a, (data, lab, etas) in zip(ax, ((Xtr, "Có chuẩn hóa z-score", [1e-3, 1e-2, 1e-1, 1, 10, 100]),
                                          (R, "Không chuẩn hóa", [1e-8, 1e-6, 1e-3, 1e-2, 1e-1, 1]))):
        for eta in etas:
            w, h = ol.train(data, ytr, eta=eta, lam=lam, n_updates=500, log_every=1)
            J = h[:, 1]; ups = int((np.diff(J) > 1e-9).sum())
            state = "phân kỳ (J > ln 2)" if J[-1] > np.log(2) else ("dao động" if ups > 5 else ("hội tụ chậm" if J[-1] > Jstar + .005 else "hội tụ"))
            rows.append({"Dữ liệu": lab, "eta": f"{eta:g}", "J sau 500 bước": float(f"{J[-1]:.5g}"), "J lớn nhất": float(f"{J.max():.5g}"),
                         "Số bước J tăng": ups, "Trạng thái": state})
            a.plot(h[:, 0], J, label=f"η={eta:g}", lw=1)
        a.set_title(lab); a.set_yscale("log"); a.set_xlabel("Số lần cập nhật"); a.set_ylabel("J (thang log)"); a.legend(fontsize=8)
    savefig("hinh_4_3"); save_table("bang_4_3", pd.DataFrame(rows))
    cond = []
    for data, lab, w in ((Xtr, "z-score", wstar), (R, "không chuẩn hóa", None)):
        B = ol.add_bias(data)
        p = ol.sigmoid(B @ w) if w is not None else np.full(len(B), ytr.mean())
        D = np.ones(B.shape[1]) * lam; D[-1] = 0
        H = (B * (p * (1 - p))[:, None]).T @ B / len(B) + np.diag(D)
        e = np.linalg.eigvalsh(H)
        cond.append({"Dữ liệu": lab, "Trị riêng nhỏ nhất": f"{e[0]:.3e}", "Trị riêng lớn nhất L": f"{e[-1]:.3e}",
                     "Số điều kiện": f"{e[-1] / max(e[0], 1e-300):.3e}", "Ngưỡng 2/L": f"{2 / e[-1]:.3e}"})
    save_table("bang_4_4", pd.DataFrame(cond))

    # kiểm tra gradient và đối chiếu sklearn
    rng = np.random.default_rng(seed); i = rng.choice(len(ytr), 200, replace=False)
    rel = ol.grad_check(Xtr[i], ytr[i], lam, seed=seed)
    sk = LogisticRegression(C=1 / (lam * len(ytr)), tol=1e-10, max_iter=20000).fit(Xtr, ytr)
    wsk = np.r_[sk.coef_[0], sk.intercept_]
    a, b = ev.summary(yv, ol.predict(wstar, Xv)), ev.summary(yv, sk.predict_proba(Xv)[:, 1])
    save_table("bang_4_5", pd.DataFrame([{"Chỉ số": k, "Tự cài đặt": round(a[k], 4), "scikit-learn": round(b[k], 4),
                                          "Chênh lệch": round(abs(a[k] - b[k]), 4)} for k in a]))
    coef = pd.DataFrame({"Đặc trưng": ft.NAMES + ["(hệ số tự do)"], "Trọng số": np.round(wstar, 3)})
    save_table("bang_4_6", coef.reindex(coef["Trọng số"].abs().sort_values(ascending=False).index))
    info = dict(lam=lam, Jstar=Jstar, grad_rel=rel, w_maxdiff=float(np.abs(wstar - wsk).max()), Jsk=ol.loss_grad(wsk, Xb, ytr, lam)[0])
    save_json("tuyen_tinh", info); np.savez(CACHE / "linear.npz", w=wstar, lam=lam)
    print(info); print(t.to_string()); print(pd.DataFrame(info if False else []).to_string())
    for f in ("bang_4_1", "bang_4_2", "bang_4_3", "bang_4_4", "bang_4_5"): print(pd.read_csv(TAB / f"{f}.csv").to_string())
