"""Đánh giá trên tập kiểm tra (một lần), R2, R4, khoảng tin cậy, phân tích lỗi."""
import numpy as np, pandas as pd, pickle, json
from .chung import *
from . import chuan_bi_du_lieu as dp, dac_trung as ft, danh_gia as ev, toi_uu_tuyen_tinh as ol, perceptron as pc

BASE = ("Ngẫu nhiên", "Đoán lớp đông nhất")

def run(seed):
    d = np.load(CACHE / "prep.npz"); y = d["y"].astype(int); tr, va, te = d["tr"], d["va"], d["te"]
    X, _, ids, dates, _ = dp.load_raw()
    F, Z, W, B = d["F"], d["Fz"], d["W"], d["B"]
    sc = ft.Scaler().fit(F[tr], ft.NAMES)
    mlps = pickle.load(open(CACHE / "mlp.pkl", "rb")); lrs = pickle.load(open(CACHE / "lr.pkl", "wb" if False else "rb"))
    w_lr = np.load(CACHE / "linear.npz")["w"]; per = np.load(CACHE / "perceptron.npz")
    st = lambda M: (M[tr].mean(0), M[tr].std(0) + 1e-6)
    stW, stA, stB = st(W), st(d["A"]), st(B)
    nz = lambda M, s: ((M - s[0]) / s[1]).astype(np.float32)
    pca = ft.PCA().fit(W[tr][y[tr] == 0]); k = pca.k_for(.90)

    def all_scores(Xraw, Fz, Wm, Bm, A):
        Wz, Az, Bz = nz(Wm, stW), nz(A, stA), nz(Bm, stB)
        t2, spe = pca.t2_spe(Wm, k)
        return {"LR (biến gốc)": ol.predict(lrs["LR-gốc"], Fz[:, :len(ft.BASIC)]),
                "LR (19 đặc trưng)": ol.predict(w_lr, Fz),
                "PLA": pc.score(per["w"], Fz), "Pocket": pc.score(per["pocket"], Fz),
                "MLP (19 đặc trưng)": mlps["MLP-đặc trưng"].predict(Fz),
                "MLP (chuỗi tuần, tiền xử lý A)": mlps["MLP-chuỗi tuần"].predict(Wz),
                "MLP (chuỗi ngày 1035, A)": mlps["MLP-chuỗi ngày"].predict(Az),
                "LR (chuỗi tuần, A)": ol.predict(lrs["LR-tuần-A"], Wz),
                "LR (tuần + chỉ báo thiếu, B)": ol.predict(lrs["LR-tuần-B"], Bz),
                "MLP (tuần + chỉ báo thiếu, B)": mlps["MLP-tuần-B"].predict(Bz),
                "PCA T²": t2, "PCA SPE": spe}

    S = all_scores(X, Z, W, B, d["A"])
    S["Ngẫu nhiên"] = np.random.default_rng(seed).random(len(y))
    S["Đoán lớp đông nhất"] = np.zeros(len(y))        # mọi người cùng điểm -> thứ tự phá hòa ngẫu nhiên
    yv, yt = y[va], y[te]
    valsel = {m: ev.sel(yv, s[va]) for m, s in S.items() if m not in BASE}
    order = sorted(valsel, key=valsel.get, reverse=True); best, second = order[0], order[1]

    boot = ev.bootstrap(yt, {m: s[te] for m, s in S.items()}, B=1000, seed=seed)
    rows = []
    for m, s in S.items():
        r = {"Mô hình": m, "Tiêu chí chọn (val)": round(valsel.get(m, float("nan")), 4)}
        for key, val in (("MAP@100", ev.map_at(yt, s[te], 100)), ("MAP@200", ev.map_at(yt, s[te], 200)), ("AUC", ev.auc(yt, s[te]))):
            lo, hi = np.quantile(boot[m][key], [.025, .975]); r[key] = f"{val:.3f} [{lo:.3f}; {hi:.3f}]"
        rows.append(r)
    save_table("bang_6_2", pd.DataFrame(rows))
    pairs = []
    for a, b_ in ((best, second), (best, "LR (19 đặc trưng)"), ("MLP (19 đặc trưng)", "LR (19 đặc trưng)"), ("MLP (19 đặc trưng)", "MLP (chuỗi ngày 1035, A)")):
        for key in ("MAP@100", "MAP@200", "AUC"):
            diff = boot[a][key] - boot[b_][key]; lo, hi = np.quantile(diff, [.025, .975])
            pairs.append({"So sánh": f"{a} − {b_}", "Chỉ số": key, "Chênh lệch TB": round(float(diff.mean()), 4),
                          "KTC 95%": f"[{lo:.4f}; {hi:.4f}]", "p (hai phía)": round(float(min(1, 2 * (min((diff <= 0).sum(), (diff >= 0).sum()) + 1) / (len(diff) + 1))), 4), "Có ý nghĩa": "Có" if lo > 0 or hi < 0 else "Không"})
    save_table("bang_6_3", pd.DataFrame(pairs))

    # R2
    Ns = [100, 200, 500, 1000]; rows = []; base = yt.mean()
    for m, s in S.items():
        for N in Ns:
            hit = int(ev.ranked(yt, s[te])[:N].sum())
            rows.append({"Mô hình": m, "N": N, "Phát hiện": hit, "Precision@N": round(hit / N, 4),
                         "Recall@N": round(hit / yt.sum(), 4), "Gấp ngẫu nhiên": round(hit / N / base, 2)})
    r2 = pd.DataFrame(rows); save_table("bang_6_7", r2)
    plt.figure(figsize=(8.5, 4.8)); xs = np.arange(20, 1001, 10)
    styles = ["-", "--", "-.", ":"]
    for j, (m, s) in enumerate(S.items()):
        if m in BASE: continue
        c = np.cumsum(ev.ranked(yt, s[te])); plt.plot(xs, c[xs - 1] / xs, label=m, ls=styles[j % 4], lw=2 if m == best else 1.1)
    plt.axhline(base, c="k", lw=1, label="Chọn ngẫu nhiên (kỳ vọng)")
    plt.xlabel("N khách hàng được kiểm tra"); plt.ylabel("Precision@N"); plt.legend(fontsize=7, ncol=2); plt.ylim(0, 1.02); savefig("hinh_6_1")

    # R4a
    ta = []
    for m in ("PCA T²", "PCA SPE", "LR (19 đặc trưng)", "MLP (19 đặc trưng)", best):
        if m not in [r_["Mô hình"] for r_ in ta]:
            ta.append({"Mô hình": m, "MAP@100": round(ev.map_at(yt, S[m][te], 100), 4), "MAP@200": round(ev.map_at(yt, S[m][te], 200), 4), "AUC": round(ev.auc(yt, S[m][te]), 4)})
    save_table("bang_6_8", pd.DataFrame(ta))

    # R4b: tiêm can thiệp
    rng = np.random.default_rng(seed); normal = te[y[te] == 0]
    normal = normal[np.nan_to_num(X[normal]).sum(1) > 0]
    pick = rng.choice(normal, 500, replace=False); T = X.shape[1]
    def inject(kind):
        M = X[pick].copy(); r = np.random.default_rng(seed + 1 + ["a", "b", "c"].index(kind))
        for i in range(len(M)):
            s0 = int(r.integers(30, T - 180))
            if kind == "a": M[i, s0:] *= r.uniform(.1, .8)
            elif kind == "b": M[i] *= r.uniform(.1, .8, T)
            else: M[i, s0:s0 + int(r.integers(30, 181))] *= 0
        return M
    versions = {"Trước khi tiêm": X[pick], "1. α cố định từ một ngày": inject("a"), "2. β_t ngẫu nhiên từng ngày": inject("b"), "3. Báo 0 một đoạn": inject("c")}
    thr = {m: np.quantile(s[va], .95) for m, s in S.items() if m not in BASE}
    det = {m: {} for m in thr}
    for name, M in versions.items():
        Sm = all_scores(M, sc.transform(ft.engineer(M, dates)), dp.weekly(dp.prep_zheng(M)), dp.prep_zero_indicator(M), dp.prep_zheng(M))
        for m in thr: det[m][name] = round(100 * float((Sm[m] > thr[m]).mean()), 1)
    save_table("bang_6_9", pd.DataFrame([{"Mô hình": m, **v} for m, v in det.items()]))

    # phân tích lỗi của mô hình được chọn
    s = S[best][te]; o = ev.order_desc(s); rank = np.empty(len(o), int); rank[o] = np.arange(1, len(o) + 1)
    fp = [i for i in o if yt[i] == 0][:10]; fn = [i for i in o[::-1] if yt[i] == 1][:10]
    col = {n: j for j, n in enumerate(ft.NAMES)}
    def cause(f, kind):
        if f[col["miss_ratio"]] > .5: return "Thiếu dữ liệu nhiều"
        if f[col["zero_ratio"]] > .3 or f[col["max_zero_run"]] > 90: return "Nhiều ngày bằng 0"
        if f[col["last90_ratio"]] < .5 or f[col["half_ratio"]] < .6: return "Tiêu thụ giảm mạnh"
        if kind == "fn" and f[col["half_ratio"]] >= .9: return "Không có dấu hiệu sụt giảm"
        return "Khác (biến động/mức tiêu thụ)"
    rows = []
    for kind, lst in (("Báo nhầm", fp), ("Bỏ sót", fn)):
        for i in lst:
            f = F[te][i]
            rows.append({"Loại lỗi": kind, "Mã KH": str(ids[te][i])[:8], "Hạng": int(rank[i]), "kWh TB": round(float(f[col["mean"]]), 2),
                         "Thiếu": round(float(f[col["miss_ratio"]]), 2), "Ngày 0": round(float(f[col["zero_ratio"]]), 2),
                         "Nửa sau/đầu": round(float(f[col["half_ratio"]]), 2), "Nhóm nguyên nhân": cause(f, "fn" if kind == "Bỏ sót" else "fp")})
    save_table("bang_6_10", pd.DataFrame(rows))
    # đường tiêu thụ của 5 báo nhầm đầu bảng và 5 ca bỏ sót thấp nhất
    fig, ax = plt.subplots(5, 2, figsize=(10, 9), sharex=True)
    for col_, (lst, lab) in enumerate(((fp[:5], "Báo nhầm"), (fn[:5], "Bỏ sót"))):
        for r_, i in enumerate(lst):
            a_ = ax[r_, col_]; a_.plot(dates, X[te[i]], lw=.6, color="#4c72b0" if col_ == 0 else "#c44e52")
            a_.set_title(f"{lab}: {str(ids[te][i])[:8]} (hạng {rank[i]})", fontsize=9); a_.set_ylabel("kWh", fontsize=8)
            a_.tick_params(labelsize=7)
    fig.autofmt_xdate(); savefig("hinh_6_3")
    # nhóm lỗi trên diện rộng: trộm điện ngoài top 1000 và bình thường trong top 200
    rows = []
    for lab, lst, kind in (("Trộm điện ngoài top 1000", [i for i in o[1000:] if yt[i] == 1], "fn"), ("Bình thường trong top 200", [i for i in o[:200] if yt[i] == 0], "fp")):
        c = pd.Series([cause(F[te][i], kind) for i in lst]).value_counts()
        rows += [{"Tập lỗi": lab, "Nhóm nguyên nhân": a, "Số KH": int(b_), "Tỉ lệ (%)": round(100 * b_ / len(lst), 1)} for a, b_ in c.items()]
    save_table("bang_6_11", pd.DataFrame(rows))
    psi = ev.psi(S[best][tr], S[best][te])
    save_json("cuoi", dict(best=best, second=second, base=float(base), n_test=len(te), theft_test=int(yt.sum()), psi=psi, pca_k_normal=k))
    pd.DataFrame({"CONS_NO": ids[te], "FLAG": yt, "score": S[best][te]}).sort_values("score", ascending=False).to_csv(TAB / "danh_sach_nghi_van_test.csv", index=False)
    for f in ("bang_6_2", "bang_6_3", "bang_6_8", "bang_6_9", "bang_6_10", "bang_6_11"):
        print(f); print(pd.read_csv(TAB / f"{f}.csv").to_string())
    print(r2[r2["Mô hình"] == best].to_string()); print(best, second, psi)
