import numpy as np, pandas as pd, pickle, json
from sklearn.decomposition import PCA as SkPCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from .chung import *
from . import dac_trung as ft, danh_gia as ev, toi_uu_tuyen_tinh as ol, perceptron as pc
from .mang_noron import MLP
from .buoc_tuyen_tinh import fit_lr
from .buoc_mang_noron import train_mlp, zfit

def ci(yv, s, seed):
    b = ev.bootstrap(yv, {"m": s}, B=300, seed=seed)["m"]
    out = {}
    for k, f in (("MAP@100", ev.map_at(yv, s, 100)), ("MAP@200", ev.map_at(yv, s, 200)), ("AUC", ev.auc(yv, s))):
        lo, hi = np.quantile(b[k], [.025, .975]); out[k] = f"{f:.3f} [{lo:.3f}; {hi:.3f}]"
    return out

def run(seed):
    d = np.load(CACHE / "prep.npz"); y = d["y"].astype(float); tr, va = d["tr"], d["va"]
    Z = d["Fz"]; ytr, yv = y[tr], y[va]
    cfg = json.loads((TAB / "mlp.json").read_text())["best_cfg"]; cfg["hidden"] = tuple(cfg["hidden"])
    lam = float(np.load(CACHE / "linear.npz")["lam"]); info = {}

    # PCA trên chuỗi tuần (cùng đơn vị) và trên 19 đặc trưng (đã z-score)
    W = d["W"].astype(np.float64); p = ft.PCA().fit(W[tr]); sk = SkPCA(svd_solver="full").fit(W[tr])
    k = p.k_for(.90)
    info.update(pca_k=k, pca_eig_diff=float(np.abs(p.lam - sk.explained_variance_).max()))
    ks = sorted({1, 2, 5, 10, 20, k, 50, 100, 148})
    save_table("bang_3_3", pd.DataFrame([{"k": j, "Phương sai tích lũy": round(float(p.ratio[:j].sum()), 4),
                "Sai số tái tạo TB (tổng bình phương)": round(float(p.lam[j:].sum()), 4)} for j in ks]))
    save_table("bang_3_2", pd.DataFrame([{"Thành phần": i + 1, "Trị riêng (tự cài)": f"{p.lam[i]:.8f}", "Trị riêng (sklearn)": f"{sk.explained_variance_[i]:.8f}",
                "Tỉ lệ": round(float(p.ratio[i]), 4)} for i in range(6)]))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].bar(range(1, 31), p.ratio[:30]); ax[0].set_xlabel("Thành phần"); ax[0].set_ylabel("Tỉ lệ phương sai")
    ax[1].plot(range(1, 149), np.cumsum(p.ratio)); ax[1].axhline(.9, ls="--", c="k", lw=.8); ax[1].axvline(k, ls="--", c="r", lw=.8)
    ax[1].set_xlabel("Số thành phần k"); ax[1].set_ylabel("Phương sai tích lũy"); savefig("hinh_3_3")
    plt.figure(figsize=(8, 3.2)); plt.plot(range(1, 149), p.V[:, 0], label="PC1"); plt.plot(range(1, 149), p.V[:, 1], label="PC2")
    plt.axhline(0, c="k", lw=.6); plt.xlabel("Tuần"); plt.ylabel("Hệ số tải"); plt.legend(); savefig("hinh_3_4")
    info["pc1_pos_share"] = float((p.V[:, 0] > 0).mean()); info["pc_ratio2"] = [float(p.ratio[0]), float(p.ratio[1])]
    info["pc2_first"] = float(p.V[:74, 1].mean()); info["pc2_last"] = float(p.V[74:, 1].mean())

    pf = ft.PCA().fit(Z[tr]); kf = pf.k_for(.95); info["pcaf_k"] = kf
    load = []
    for i in range(2):
        top = np.argsort(-np.abs(pf.V[:, i]))[:6]
        load.append({"Thành phần": f"PC{i + 1} ({pf.ratio[i]:.1%})", "Hệ số tải lớn nhất": ", ".join(f"{ft.NAMES[j]} ({pf.V[j, i]:+.2f})" for j in top)})
    save_table("bang_3_4", pd.DataFrame(load))

    # LDA
    w, wc, lam_l = ft.lda(Z[tr], ytr)
    skl = LinearDiscriminantAnalysis(solver="svd").fit(Z[tr], ytr).coef_[0]
    info.update(lda_cos_closed=float(w @ wc), lda_cos_sk=float(abs(w @ skl) / np.linalg.norm(skl)), lda_eig=float(lam_l))
    s = Z[va] @ w; info["lda_val"] = ev.summary(yv, s)
    plt.figure(figsize=(7, 3.2))
    for c, lab, col in ((0, "Bình thường", "#4c72b0"), (1, "Trộm điện", "#c44e52")):
        plt.hist((Z[tr] @ w)[ytr == c], bins=60, density=True, alpha=.55, label=lab, color=col)
    plt.xlabel("Giá trị chiếu LDA (tập huấn luyện)"); plt.ylabel("Mật độ"); plt.legend(); savefig("hinh_3_5")

    # chọn đặc trưng: lọc, bọc (SFS), nhúng (L1) - chỉ trên huấn luyện
    fz = ft.fisher(Z[tr], ytr); C = np.corrcoef(Z[tr].T); filt = []
    for j in np.argsort(-fz):
        if all(abs(C[j, i]) <= .9 for i in filt) and len(filt) < 10: filt.append(int(j))
    rng = np.random.default_rng(seed); perm = rng.permutation(tr); cut = int(.7 * len(tr)); a, b = perm[:cut], perm[cut:]
    chosen, trace = [], []
    for step in range(12):
        sc = {}
        for j in range(Z.shape[1]):
            if j in chosen: continue
            cols = chosen + [j]
            w_ = fit_lr(Z[a][:, cols], y[a], lam, n=120)
            sc[j] = ev.auc(y[b], ol.predict(w_, Z[b][:, cols]))
        j = max(sc, key=sc.get); chosen.append(j); trace.append(sc[j])
    n_sfs = int(np.argmax(np.array(trace) >= max(trace) - .002) + 1); sfs = chosen[:n_sfs]
    l1 = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=0.01).fit(Z[tr], ytr)
    l1s = [int(j) for j in np.flatnonzero(l1.coef_[0])]
    save_table("bang_3_5", pd.DataFrame([{"Họ phương pháp": n, "Số đặc trưng": len(s_), "Đặc trưng được giữ": ", ".join(ft.NAMES[j] for j in s_)}
                for n, s_ in (("Lọc: Fisher + loại |r| > 0,9", filt), ("Bọc: SFS (AUC trên 30% của tập huấn luyện)", sfs), ("Nhúng: L1 (C = 0,01)", l1s))]))
    info.update(sfs=[ft.NAMES[j] for j in sfs])
    plt.figure(figsize=(7, 3)); plt.plot(range(1, 13), trace, "o-"); plt.axvline(n_sfs, ls="--", c="r")
    plt.xticks(range(1, 13), [ft.NAMES[j] for j in chosen], rotation=55, ha="right", fontsize=8); plt.ylabel("AUC (kiểm định trong)"); savefig("hinh_3_6")

    # so sánh các bộ đặc trưng
    nb = len(ft.BASIC)
    Tpc = pf.transform(Z, kf); Tpc = (Tpc - Tpc[tr].mean(0)) / Tpc[tr].std(0)
    sets = [("(i) gốc (7)", Z[:, :nb]), ("(ii) gốc + mới (19)", Z), (f"(iii) PCA k={kf}", Tpc), (f"(iv) SFS ({n_sfs})", Z[:, sfs])]
    rows = []; models = {}
    for name, X in sets:
        wl = fit_lr(X[tr], ytr, lam); s = ol.predict(wl, X[va])
        rows.append({"Bộ đặc trưng": name, "Mô hình": "Logistic", **ci(yv, s, seed)})
        if name.startswith("(i) "): models["LR-gốc"] = wl
        ms = []
        for r in range(3):
            m, h = train_mlp(X, y, tr, va, seed + r, **cfg); s = m.predict(X[va])
            ms.append([ev.map_at(yv, s, 100), ev.map_at(yv, s, 200), ev.auc(yv, s)])
        ms = np.array(ms)
        rows.append({"Bộ đặc trưng": name, "Mô hình": "MLP (3 hạt giống)", **{k_: f"{ms[:, i].mean():.3f} ± {ms[:, i].std(ddof=1):.3f}" for i, k_ in enumerate(("MAP@100", "MAP@200", "AUC"))}})
    save_table("bang_3_6", pd.DataFrame(rows))

    # vai trò của thông tin thiếu dữ liệu
    miss = [ft.NAMES.index(n) for n in ("miss_ratio", "max_miss_run", "n_valid")]
    rest = [j for j in range(Z.shape[1]) if j not in miss]; rows = []
    for name, cols in (("Đủ 19 đặc trưng", list(range(Z.shape[1]))), ("Bỏ 3 đặc trưng thiếu dữ liệu", rest), ("Chỉ 3 đặc trưng thiếu dữ liệu", miss)):
        wl = fit_lr(Z[tr][:, cols], ytr, lam); m, h = train_mlp(Z[:, cols], y, tr, va, seed, **cfg)
        for mn, s in (("Logistic", ol.predict(wl, Z[va][:, cols])), ("MLP", m.predict(Z[va][:, cols]))):
            rows.append({"Đầu vào": name, "Mô hình": mn, **{k_: round(v, 4) for k_, v in ev.summary(yv, s).items()}})
    save_table("bang_6_6", pd.DataFrame(rows))

    # đường cong học
    W_z = zfit(d["W"], tr).astype(np.float64); fr = [.02, .05, .1, .25, .5, 1.0]; curves = {"Logistic, 19 đặc trưng": [], "Logistic, 148 tuần": [], "MLP, 19 đặc trưng": []}
    for f in fr:
        sub = tr[:int(f * len(tr))]
        for name, X in (("Logistic, 19 đặc trưng", Z), ("Logistic, 148 tuần", W_z)):
            curves[name].append(ev.auc(yv, ol.predict(fit_lr(X[sub], y[sub], lam), X[va])))
        m, h = train_mlp(Z, y, sub, va, seed, **{**cfg, "epochs": 30})
        curves["MLP, 19 đặc trưng"].append(ev.auc(yv, m.predict(Z[va])))
    plt.figure(figsize=(7, 3.4))
    for n_, v in curves.items(): plt.plot([int(f * len(tr)) for f in fr], v, "o-", label=n_)
    plt.xscale("log"); plt.xlabel("Số mẫu huấn luyện"); plt.ylabel("AUC kiểm định"); plt.legend(); savefig("hinh_3_7")
    info["curves"] = curves

    # R1: hai cách tiền xử lý
    B_z = zfit(d["B"], tr); rows = []; store = pickle.load(open(CACHE / "mlp.pkl", "rb"))
    for name, X in (("A: nội suy + chặn + min-max theo [9]", W_z), ("B: điền 0 + chỉ báo thiếu", B_z.astype(np.float64))):
        wl = fit_lr(X[tr], ytr, 1e-3); models["LR-tuần-" + name[0]] = wl
        rows.append({"Tiền xử lý": name, "Mô hình": "Logistic", **{k_: round(v, 4) for k_, v in ev.summary(yv, ol.predict(wl, X[va])).items()}})
        m, h = train_mlp(X.astype(np.float32), y, tr, va, seed, hidden=(64, 32), lam=1e-3 if name[0] == "A" else 1e-2, eta=0.01, dtype=np.float32)
        if name[0] == "B":
            m2, _ = train_mlp(X.astype(np.float32), y, tr, va, seed, hidden=(64, 32), lam=1e-3, eta=0.01, dtype=np.float32)
            if ev.sel(yv, m2.predict(X[va])) > ev.sel(yv, m.predict(X[va])): m = m2
            store["MLP-tuần-B"] = m
        else:
            m = store["MLP-chuỗi tuần"]
        rows.append({"Tiền xử lý": name, "Mô hình": "MLP 64-32", **{k_: round(v, 4) for k_, v in ev.summary(yv, m.predict(X[va])).items()}})
    save_table("bang_6_1", pd.DataFrame(rows))

    # vùng quyết định trên 2 thành phần chính
    P2 = pf.transform(Z, 2); P2 = (P2 - P2[tr].mean(0)) / P2[tr].std(0)
    t = np.where(ytr == 1, 1.0, -1.0); pk = pc.train(P2[tr], t, epochs=5)["pocket"]
    wl = fit_lr(P2[tr], ytr, lam)
    m2 = MLP([2, 16, 16, 1], act="tanh", init="xavier", lam=1e-4, seed=seed); m2.fit(P2[tr], ytr, opt="adam", eta=.005, epochs=30)
    lo, hi = np.quantile(P2[tr], .005, axis=0), np.quantile(P2[tr], .995, axis=0)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 250), np.linspace(lo[1], hi[1], 250)); G = np.c_[gx.ravel(), gy.ravel()]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    sub = tr[:4000]
    for a_, Zs, title, level in ((ax[0], pc.score(pk, G), "Perceptron (Pocket)", 0), (ax[1], m2.predict(G), "MLP 2-16-16-1", None)):
        for c, col, lab in ((0, "#4c72b0", "Bình thường"), (1, "#c44e52", "Trộm")):
            q = P2[sub][y[sub] == c]; a_.scatter(q[:, 0], q[:, 1], s=4, alpha=.35, c=col, label=lab)
        Zg = Zs.reshape(gx.shape)
        if level is None:
            cs = a_.contour(gx, gy, Zg, levels=[.05, .1, .2, .3], colors="k", linewidths=.8); a_.clabel(cs, fontsize=7)
        elif Zg.min() < 0 < Zg.max():
            a_.contour(gx, gy, Zg, levels=[0], colors="k")
        a_.set_xlim(lo[0], hi[0]); a_.set_ylim(lo[1], hi[1]); a_.set_title(title); a_.set_xlabel("PC1"); a_.set_ylabel("PC2")
    ax[0].legend(fontsize=8); savefig("hinh_4_5")
    info["boundary"] = dict(pocket_pos_share=float((pc.score(pk, P2[va]) > 0).mean()), mlp_max_p=float(m2.predict(P2[va]).max()),
                            auc_pocket=ev.auc(yv, pc.score(pk, P2[va])), auc_lr=ev.auc(yv, ol.predict(wl, P2[va])), auc_mlp=ev.auc(yv, m2.predict(P2[va])))

    # bảng so sánh perceptron - tuyến tính - MLP trên kiểm định
    per = np.load(CACHE / "perceptron.npz"); wl = np.load(CACHE / "linear.npz")["w"]
    rows = []
    for n_, s in (("PLA", pc.score(per["w"], Z[va])), ("Pocket", pc.score(per["pocket"], Z[va])), ("Hồi quy logistic", ol.predict(wl, Z[va])), ("MLP", store["MLP-đặc trưng"].predict(Z[va]))):
        rows.append({"Mô hình": n_, **{k_: round(v, 4) for k_, v in ev.summary(yv, s).items()}})
    save_table("bang_4_8", pd.DataFrame(rows))
    save_json("dac_trung", info)
    pickle.dump(store, open(CACHE / "mlp.pkl", "wb")); pickle.dump(models, open(CACHE / "lr.pkl", "wb"))
    for f in ("bang_3_2", "bang_3_3", "bang_3_4", "bang_3_5", "bang_3_6", "bang_6_6", "bang_6_1", "bang_4_8"):
        print(f); print(pd.read_csv(TAB / f"{f}.csv").to_string())
    print(info)
