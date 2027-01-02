import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
from .chung import *
from . import chuan_bi_du_lieu as dp, dac_trung as ft

def run(seed):
    X, y, ids, dates, absent = dp.load_raw()
    groups = dp.duplicate_groups(X)
    tr, va, te = dp.split(y, groups, seed)
    F = ft.engineer(X, dates)
    sc = ft.Scaler().fit(F[tr], ft.NAMES); Fz = sc.transform(F)
    A = dp.prep_zheng(X)
    W = dp.weekly(A); B = dp.prep_zero_indicator(X)
    np.savez(CACHE / "prep.npz", y=y, tr=tr, va=va, te=te, F=F, Fz=Fz, W=W, B=B, A=A)

    m = np.isnan(X); dup = np.bincount(groups)[groups] > 1
    info = dict(first_block=int(np.argmin(y)), n=len(y), theft=int(y.sum()), days=X.shape[1], n_cols=X.shape[1] - len(absent), absent=absent,
                miss=float(m.mean()), all_missing=int(m.all(1).sum()), dup_rows=int(dup.sum()),
                dup_theft=int(y[dup].sum()), max_kwh=float(np.nanmax(X)), q50=float(np.nanquantile(X, .5)),
                q99=float(np.nanquantile(X, .99)), zero=float((X == 0).sum() / (~m).sum()), seed=seed)
    save_json("du_lieu", info)
    save_table("bang_1_3", pd.DataFrame([{"Tập": n, "Số khách hàng": len(i), "Trộm điện": int(y[i].sum()),
                "Tỉ lệ trộm (%)": round(100 * y[i].mean(), 2)} for n, i in
                (("Huấn luyện", tr), ("Kiểm định", va), ("Kiểm tra", te))]))
    Ftr, ytr = F[tr], y[tr]
    rows = []
    for j, n in enumerate(ft.NAMES):
        for c, lab in ((0, "Bình thường"), (1, "Trộm điện")):
            v = Ftr[ytr == c, j]
            rows.append({"Đặc trưng": n, "Lớp": lab, "Trung bình": round(float(v.mean()), 3),
                         "Trung vị": round(float(np.median(v)), 3), "Độ lệch chuẩn": round(float(v.std()), 3)})
    save_table("bang_1_2", pd.DataFrame(rows))

    # EDA chỉ trên tập huấn luyện
    Xtr = X[tr]; mtr = m[tr]
    plt.figure(figsize=(6, 3.2)); c = np.bincount(ytr)
    plt.bar(["Bình thường", "Trộm điện"], c, color=["#4c72b0", "#c44e52"])
    for i, v in enumerate(c): plt.text(i, v, f"{v} ({100 * v / len(ytr):.2f}%)", ha="center", va="bottom")
    plt.ylabel("Số khách hàng"); plt.ylim(0, c.max() * 1.15); savefig("hinh_1_1")
    plt.figure(figsize=(8, 3.2)); plt.plot(dates, 100 * mtr.mean(0), lw=.8)
    plt.xlabel("Ngày"); plt.ylabel("Khách hàng thiếu dữ liệu (%)"); savefig("hinh_1_2")
    mr = mtr.mean(1)
    plt.figure(figsize=(7, 3.2))
    for c, lab, col in ((0, "Bình thường", "#4c72b0"), (1, "Trộm điện", "#c44e52")):
        plt.hist(mr[ytr == c], bins=30, density=True, alpha=.55, label=lab, color=col)
    plt.xlabel("Tỉ lệ ngày thiếu"); plt.ylabel("Mật độ"); plt.legend(); savefig("hinh_1_3")
    mean_c = F[tr, 0]
    plt.figure(figsize=(7, 3.2))
    for c, lab, col in ((0, "Bình thường", "#4c72b0"), (1, "Trộm điện", "#c44e52")):
        plt.hist(np.log10(mean_c[ytr == c] + .01), bins=50, density=True, alpha=.55, label=lab, color=col)
    plt.xlabel("log10(điện năng trung bình ngày, kWh + 0,01)"); plt.ylabel("Mật độ"); plt.legend(); savefig("hinh_1_4")
    plt.figure(figsize=(8, 3.2))
    for c, lab, col in ((0, "Bình thường", "#4c72b0"), (1, "Trộm điện", "#c44e52")):
        plt.plot(dates, np.nanmedian(Xtr[ytr == c], axis=0), lw=.8, label=lab, color=col)
    plt.xlabel("Ngày"); plt.ylabel("Trung vị tiêu thụ (kWh/ngày)"); plt.legend(); savefig("hinh_1_5")

    # thống kê thiếu theo khách hàng và theo nhãn
    bins = [0, .1, .25, .5, .75, 1]; lab = ["(0;10%]", "(10;25%]", "(25;50%]", "(50;75%]", "(75;100%]"]
    cut = pd.cut(mr, bins, labels=lab)
    t = pd.DataFrame({"Tỉ lệ ngày thiếu": lab,
                      "Số KH": [int((cut == l).sum()) for l in lab],
                      "Trộm điện": [int(ytr[cut == l].sum()) for l in lab]})
    t["Tỉ lệ trộm (%)"] = (100 * t["Trộm điện"] / t["Số KH"].clip(lower=1)).round(2)
    save_table("bang_6_4", t)

    # Fisher
    Zt = Fz[tr]; fz = ft.fisher(Zt, ytr)
    rank = pd.DataFrame({"Đặc trưng": ft.NAMES, "Nhóm": ["gốc"] * len(ft.BASIC) + ["mới"] * len(ft.NEW),
                         "Fisher trước biến đổi": np.round(ft.fisher(Ftr, ytr), 4), "Fisher sau biến đổi": np.round(fz, 4)})
    save_table("bang_3_1", rank.sort_values("Fisher sau biến đổi", ascending=False))
    C = np.corrcoef(Zt.T)
    plt.figure(figsize=(8, 6.5)); plt.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1); plt.colorbar(label="Hệ số tương quan")
    plt.xticks(range(len(ft.NAMES)), ft.NAMES, rotation=90, fontsize=8); plt.yticks(range(len(ft.NAMES)), ft.NAMES, fontsize=8)
    plt.grid(False); savefig("hinh_3_1")
    pairs = [(ft.NAMES[i], ft.NAMES[j], round(float(C[i, j]), 3)) for i in range(len(C)) for j in range(i) if abs(C[i, j]) > .9]
    save_json("tuong_quan_cao", pairs)
    Atr = dp.interpolate_zheng(Xtr)
    fd = ft.fisher(np.log1p(Atr).astype(np.float64), ytr)
    plt.figure(figsize=(8, 3)); plt.plot(dates, fd, lw=.8); plt.xlabel("Ngày"); plt.ylabel("Tiêu chí Fisher"); savefig("hinh_3_2")
    save_json("fisher_ngay", dict(max=float(fd.max()), median=float(np.median(fd))))

    # R3 chu kỳ tuần
    start = int(np.flatnonzero(dates.weekday == 0)[0]); nw = (X.shape[1] - start) // 7
    Wk = X[:, start:start + 7 * nw].reshape(len(X), nw, 7)
    rng = np.random.default_rng(seed); ok = tr[m[tr].mean(1) < .05]
    ok = ok[np.nanstd(X[ok], axis=1) > 0]
    pick = [rng.choice(ok[y[ok] == c], 3, replace=False) for c in (0, 1)]
    fig, ax = plt.subplots(2, 3, figsize=(10, 7))
    for r, (idx, lab) in enumerate(zip(pick, ("Bình thường", "Trộm điện"))):
        for k, i in enumerate(idx):
            M = Wk[i]; im = ax[r, k].imshow(M, aspect="auto", cmap="viridis", vmin=0, vmax=np.nanquantile(M, .98))
            ax[r, k].set_title(f"{lab} #{k + 1}", fontsize=10); ax[r, k].set_xticks(range(7), ["T2", "T3", "T4", "T5", "T6", "T7", "CN"], fontsize=8)
            ax[r, k].set_ylabel("Tuần"); ax[r, k].grid(False); plt.colorbar(im, ax=ax[r, k], label="kWh")
    savefig("hinh_6_2")
    # tương quan giữa các thứ (trung bình các cặp) cho từng khách hàng
    mc = np.full(len(y), np.nan)
    iu = np.triu_indices(7, 1)
    for i in tr:
        M = Wk[i]; M = M[~np.isnan(M).any(1)]
        if len(M) >= 8 and (M.std(0) > 0).all():
            mc[i] = np.corrcoef(M.T)[iu].mean()
    def detrended_acf(i):
        v = pd.Series(X[i].astype(float))
        r = (v - v.rolling(29, center=True, min_periods=8).mean()).to_numpy()
        ok7 = ~np.isnan(r[7:]) & ~np.isnan(r[:-7]); den = np.nansum(r ** 2)
        return (r[7:][ok7] * r[:-7][ok7]).sum() / den if den > 0 else np.nan
    dac = np.full(len(y), np.nan)
    for i in tr:
        dac[i] = detrended_acf(i)
    rows = []
    for name, v in (("ACF trễ 7 sau khử xu hướng", dac), ("Tự tương quan trễ 7 ngày", F[:, ft.NAMES.index("acf7")]),
                    ("Tỉ trọng năng lượng chu kỳ tuần (FFT)", F[:, ft.NAMES.index("fft_week")]),
                    ("Tương quan trung bình giữa các thứ", mc)):
        a = v[tr][y[tr] == 1]; b = v[tr][y[tr] == 0]; a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
        U = mannwhitneyu(a, b, alternative="less")
        rows.append({"Đặc trưng chu kỳ": name, "TB bình thường": round(float(b.mean()), 4), "TB trộm": round(float(a.mean()), 4),
                     "Trung vị bt": round(float(np.median(b)), 4), "Trung vị trộm": round(float(np.median(a)), 4),
                     "Fisher": round(float((a.mean() - b.mean()) ** 2 / (a.var() + b.var())), 4),
                     "p một phía (trộm < bt)": f"{U.pvalue:.2e}", "p hai phía": f"{mannwhitneyu(a, b).pvalue:.2e}", "AUC hiệu ứng": round(float(U.statistic / (len(a) * len(b))), 4)})
    save_table("bang_6_5", pd.DataFrame(rows))
    print(info); print(rank.sort_values("Fisher sau biến đổi", ascending=False).to_string())
    print(t.to_string()); print(pd.DataFrame(rows).to_string()); print(pairs)
