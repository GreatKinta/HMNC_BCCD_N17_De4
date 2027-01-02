import numpy as np, pandas as pd
from .chung import *
from . import perceptron as pc, danh_gia as ev, dac_trung as ft

def run(seed):
    d = np.load(CACHE / "prep.npz"); y = d["y"]; tr, va = d["tr"], d["va"]
    Z, F = d["Fz"], d["F"]; Xtr, Xv = Z[tr], Z[va]; t = np.where(y[tr] == 1, 1.0, -1.0); E = 20
    main = pc.train(Xtr, t, epochs=E)
    R = np.nan_to_num(F)
    raw = pc.train(R[tr], t, epochs=E)
    plt.figure(figsize=(7, 3.6))
    ep = np.arange(1, E + 1)
    plt.plot(ep, np.array(main["pla_err"]) * len(t), label="PLA (z-score)")
    plt.plot(ep, np.array(main["pocket_err"]) * len(t), label="Pocket (z-score)")
    plt.plot(ep, np.array(raw["pla_err"]) * len(t), "--", label="PLA (không chuẩn hóa)")
    plt.plot(ep, np.array(raw["pocket_err"]) * len(t), "--", label="Pocket (không chuẩn hóa)")
    plt.yscale("log"); plt.xlabel("Epoch"); plt.ylabel("Số mẫu huấn luyện bị phân loại sai (log)"); plt.legend(fontsize=9); savefig("hinh_4_4")

    runs = []
    for lab, X_, Xv_ in (("z-score", Xtr, Xv), ("không chuẩn hóa", R[tr], R[va])):
        for k in range(5):
            r = pc.train(X_, t, epochs=E, seed=seed + k)
            for alg, w in (("PLA", r["w"]), ("Pocket", r["pocket"])):
                s = pc.score(w, Xv_)
                runs.append(dict(chuanhoa=lab, alg=alg, seed=seed + k, err_tr=np.mean(t * pc.score(w, X_) <= 0),
                                 err_va=np.mean((s > 0) != (y[va] == 1)), auc=ev.auc(y[va], s), map200=ev.map_at(y[va], s, 200)))
    r = pd.DataFrame(runs); r.to_csv(TAB / "perceptron_cac_lan_chay.csv", index=False)
    g = r.groupby(["chuanhoa", "alg"], sort=False)[["err_tr", "err_va", "auc", "map200"]].agg(["mean", "std"])
    rows = [{"Chuẩn hóa": a, "Thuật toán": b, **{lab: f"{g.loc[(a, b), (c, 'mean')]:.4f} ± {g.loc[(a, b), (c, 'std')]:.4f}"
             for c, lab in (("err_tr", "Lỗi huấn luyện"), ("err_va", "Lỗi kiểm định"), ("auc", "AUC"), ("map200", "MAP@200"))}} for a, b in g.index]
    save_table("bang_4_7", pd.DataFrame(rows))
    e1 = pc.train(Xtr, t, epochs=3, eta=1.0); e2 = pc.train(Xtr, t, epochs=3, eta=0.01)
    cos = float(e1["w"] @ e2["w"] / np.linalg.norm(e1["w"]) / np.linalg.norm(e2["w"]))
    ratio = float(np.linalg.norm(e1["w"]) / np.linalg.norm(e2["w"]))
    same = bool((np.sign(pc.score(e1["w"], Z)) == np.sign(pc.score(e2["w"], Z))).all())
    status, msg = pc.separability_lp(Xtr, t)
    info = dict(lp_status=status, lp_msg=msg, cos=cos, ratio=ratio, same_pred=same, updates=main["updates"],
                baseline_err=float(y[tr].mean()), pocket_err=main["pocket_err"][-1], pla_err=main["pla_err"][-1],
                pla_min=min(main["pla_err"]), pla_max=max(main["pla_err"]))
    save_json("perceptron", info); np.savez(CACHE / "perceptron.npz", w=main["w"], pocket=main["pocket"])
    print(info); print(pd.DataFrame(rows).to_string())
