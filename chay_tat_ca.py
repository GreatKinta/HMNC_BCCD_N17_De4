"""Chạy lại toàn bộ:  python chay_tat_ca.py --seed 2027   (SEED = 2026 + G)."""
import argparse, subprocess, sys, time, os

STAGES = ["prep", "linear", "perceptron", "mlp", "feature", "final", "hand"]
MODULE = {"prep": "src.buoc_chuan_bi", "linear": "src.buoc_tuyen_tinh", "perceptron": "src.buoc_perceptron",
          "mlp": "src.buoc_mang_noron", "feature": "src.buoc_dac_trung", "final": "src.buoc_danh_gia_cuoi", "hand": "src.tinh_tay"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2043)
    ap.add_argument("--stage", choices=STAGES)
    a = ap.parse_args()
    if a.stage:
        __import__(MODULE[a.stage], fromlist=["run"]).run(a.seed)
    else:
        t0 = time.time()
        for s in STAGES:                       # mỗi giai đoạn chạy trong tiến trình riêng để giải phóng bộ nhớ
            t = time.time()
            subprocess.run([sys.executable, __file__, "--stage", s, "--seed", str(a.seed)], check=True)
            print(f"[{s}] {time.time() - t:.0f} s")
        print(f"Tổng: {time.time() - t0:.0f} s")
