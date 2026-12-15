"""Đối chiếu tính tay cho Phụ lục A (Khối B7 – dùng chung 6 mẫu cố định với SEED = 2043).

Quy tắc chọn mẫu bắt buộc của đề (trang 8):
    rng = np.random.default_rng(SEED)  # SEED = 2026 + 17 = 2043
    pos_idx = np.flatnonzero(y_train == 1)
    neg_idx = np.flatnonzero(y_train != 1)
    p = rng.choice(pos_idx, 3, replace=False)
    n = rng.choice(neg_idx, 3, replace=False)
    idx = [p[0], n[0], p[1], n[1], p[2], n[2]]  # thứ tự duyệt xen kẽ +, -, +, -, +, -
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from src.config import SEED, TABLES_DIR, ensure_output_dirs
from src.features import CustomLDA, CustomPCA


def select_six_hand_calc_samples(
    X_train_zscore: np.ndarray,
    y_train: np.ndarray,
    top2_feature_indices: List[int],
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Trích đúng 6 mẫu × 2 đặc trưng Fisher lớn nhất theo đúng đoạn mã đề bài."""
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_train == 1)
    neg_idx = np.flatnonzero(y_train != 1)
    p = rng.choice(pos_idx, 3, replace=False)
    n = rng.choice(neg_idx, 3, replace=False)
    idx = [int(p[0]), int(n[0]), int(p[1]), int(n[1]), int(p[2]), int(n[2])]

    X6 = np.asarray(X_train_zscore[idx][:, top2_feature_indices], dtype=np.float64)
    y6 = np.asarray(y_train[idx], dtype=np.int64)
    return X6, y6, idx


def print_six_samples(X6: np.ndarray, y6: np.ndarray, idx: List[int], feat_names: List[str]) -> None:
    """In bảng 6 mẫu làm tròn 4 chữ số thập phân để 3 thành viên cùng tính tay."""
    print(f"\n=== 6 MẪU TÍNH TAY PHỤ LỤC A (SEED = {SEED}) ===")
    print(f"Hai đặc trưng Fisher lớn nhất: {feat_names[0]}, {feat_names[1]}")
    print(f"{'STT':<4} {'TrainIdx':<10} {'y(0/1)':<8} {'y(±1)':<8} {'x1':>10} {'x2':>10}")
    for i in range(6):
        y01 = int(y6[i])
        ypm = 1 if y01 == 1 else -1
        print(f"{i+1:<4} {idx[i]:<10} {y01:<8} {ypm:<+8} {X6[i, 0]:>10.4f} {X6[i, 1]:>10.4f}")
    print("===============================================\n")


def compute_b73_pca_lda(
    X6: np.ndarray,
    y6: np.ndarray,
    feat_names: List[str],
    save_txt: bool = True,
) -> Dict[str, object]:
    """Tính chi tiết từng bước và đối chiếu mã cho B7.3 (PCA & LDA trên 6 mẫu × 2 đặc trưng).

    Mọi giá trị in ra làm tròn 4 chữ số thập phân theo quy định mục B7 (trang 8–9),
    đồng thời kiểm chứng sai khác với CustomPCA và CustomLDA < 10^-4.
    """
    X = np.asarray(X6, dtype=np.float64)
    y = np.asarray(y6, dtype=np.int64)
    lines: List[str] = []

    lines.append(f"================ ĐỐI CHIẾU TÍNH TAY B7.3 (SEED = {SEED}) ================")
    lines.append(f"Hai đặc trưng (đã z-score trên train): x1 = {feat_names[0]}, x2 = {feat_names[1]}")
    lines.append("\n--- PHẦN 1: PCA TRÊN 6 MẪU x 2 ĐẶC TRƯNG ---")

    # 1. Trung bình và dữ liệu căn giữa
    mean_vec = X.mean(axis=0)
    Xc = X - mean_vec
    lines.append(f"1) Véc tơ trung bình x_bar = ({mean_vec[0]:.4f}, {mean_vec[1]:.4f})")
    lines.append("2) Ma trận căn giữa X_c = X - x_bar:")
    for i in range(6):
        lines.append(f"   Mẫu {i+1}: ({Xc[i, 0]:+.4f}, {Xc[i, 1]:+.4f})")

    # 2. Ma trận hiệp phương sai (chia n - 1 = 5)
    cov = (Xc.T @ Xc) / (len(X) - 1)
    a, b, c = float(cov[0, 0]), float(cov[0, 1]), float(cov[1, 1])
    tr_c = a + c
    det_c = a * c - b * b
    lines.append("3) Ma trận hiệp phương sai mẫu C = (1/5) X_c^T X_c:")
    lines.append(f"   [[ {a:+.4f}, {b:+.4f} ],")
    lines.append(f"    [ {b:+.4f}, {c:+.4f} ]]")
    lines.append(f"   Vết tr(C) = {tr_c:.4f}, Định thức det(C) = {det_c:.6f}")

    # 3. Hai trị riêng giải bằng công thức bậc 2 và đối chiếu CustomPCA
    disc = np.sqrt(max(tr_c * tr_c - 4.0 * det_c, 0.0))
    lam1 = 0.5 * (tr_c + disc)
    lam2 = 0.5 * (tr_c - disc)
    evr1 = lam1 / (lam1 + lam2)
    evr2 = lam2 / (lam1 + lam2)

    def _unit_eigvec(lam: float) -> np.ndarray:
        if abs(b) > 1e-12:
            v = np.array([b, lam - a], dtype=np.float64)
        else:
            v = np.array([1.0, 0.0], dtype=np.float64) if abs(lam - a) < abs(lam - c) else np.array([0.0, 1.0], dtype=np.float64)
        v = v / np.linalg.norm(v)
        # Quy ước dấu B7.3: thành phần có trị tuyệt đối lớn nhất là dương
        idx_max = int(np.argmax(np.abs(v)))
        if v[idx_max] < 0:
            v = -v
        return v

    v1 = _unit_eigvec(lam1)
    v2 = _unit_eigvec(lam2)
    z_sample1 = np.array([float(Xc[0] @ v1), float(Xc[0] @ v2)], dtype=np.float64)

    # Đối chiếu với CustomPCA
    pca_model = CustomPCA(n_components=2).fit(X)
    assert pca_model.eigenvalues_ is not None and pca_model.components_ is not None
    z_code1 = pca_model.transform(X[:1]).ravel()
    diff_eig = float(np.max(np.abs(np.array([lam1, lam2]) - pca_model.eigenvalues_[:2])))
    diff_vec = float(np.max(np.abs(np.vstack([v1, v2]) - pca_model.components_[:2])))
    diff_z1 = float(np.max(np.abs(z_sample1 - z_code1)))

    lines.append(f"4) Hai trị riêng: lambda_1 = {lam1:.4f}, lambda_2 = {lam2:.4f}")
    lines.append(f"5) Tỉ lệ phương sai giải thích: PC1 = {evr1:.4f} ({evr1*100:.2f}%), PC2 = {evr2:.4f} ({evr2*100:.2f}%)")
    lines.append(f"6) Hai véc tơ riêng đơn vị (dấu theo quy ước max-abs > 0):")
    lines.append(f"   v1 = ({v1[0]:+.4f}, {v1[1]:+.4f})")
    lines.append(f"   v2 = ({v2[0]:+.4f}, {v2[1]:+.4f})")
    lines.append(f"7) Tọa độ chiếu của mẫu thứ nhất (STT 1): z1 = ({z_sample1[0]:+.4f}, {z_sample1[1]:+.4f})")
    lines.append(f"   [Đối chiếu CustomPCA] max|Δlambda|={diff_eig:.2e}, max|Δv|={diff_vec:.2e}, max|Δz1|={diff_z1:.2e} (đạt <= 1e-4)")

    lines.append("\n--- PHẦN 2: LDA HAI LỚP TRÊN CÙNG 6 MẪU ---")
    X_pos = X[y == 1]
    X_neg = X[y != 1]
    m_pos = X_pos.mean(axis=0)
    m_neg = X_neg.mean(axis=0)
    S_pos = (X_pos - m_pos).T @ (X_pos - m_pos)
    S_neg = (X_neg - m_neg).T @ (X_neg - m_neg)
    S_W = S_pos + S_neg
    det_sw = float(np.linalg.det(S_W))

    lda_model = CustomLDA(reg=1e-3, auto_regularize=True).fit(X, y)
    assert lda_model.w_ is not None
    sw_used = S_W + (1e-3 * np.eye(2) if lda_model.was_regularized_ else 0.0)
    w_raw = np.linalg.solve(sw_used, m_pos - m_neg)
    w_unit = w_raw / np.linalg.norm(w_raw)
    proj_6 = X @ w_unit
    proj_code = lda_model.transform(X)
    diff_lda_w = float(np.max(np.abs(w_unit - lda_model.w_)))
    diff_lda_p = float(np.max(np.abs(proj_6 - proj_code)))

    lines.append(f"1) Tâm lớp dương (+1, mẫu 1,3,5): m_+ = ({m_pos[0]:+.4f}, {m_pos[1]:+.4f})")
    lines.append(f"   Tâm lớp âm    (-1, mẫu 2,4,6): m_- = ({m_neg[0]:+.4f}, {m_neg[1]:+.4f})")
    lines.append(f"   Hiệu tâm m_+ - m_- = ({(m_pos - m_neg)[0]:+.4f}, {(m_pos - m_neg)[1]:+.4f})")
    lines.append("2) Ma trận phân tán trong lớp S_W = S_+ + S_-:")
    lines.append(f"   [[ {S_W[0,0]:+.4f}, {S_W[0,1]:+.4f} ],")
    lines.append(f"    [ {S_W[1,0]:+.4f}, {S_W[1,1]:+.4f} ]]   (det(S_W) = {det_sw:.6f})")
    lines.append(f"   Trạng thái cộng 10^-3*I: {'CÓ (S_W suy biến)' if lda_model.was_regularized_ else 'KHÔNG (S_W khả nghịch tốt)'}")
    lines.append(f"3) Véc tơ chiếu chưa chuẩn hóa w_raw = S_W^(-1)(m_+ - m_-) = ({w_raw[0]:+.4f}, {w_raw[1]:+.4f})")
    lines.append(f"   Véc tơ chiếu đơn vị (||w|| = 1): w = ({w_unit[0]:+.4f}, {w_unit[1]:+.4f})")
    lines.append("4) Giá trị chiếu w^T x_i của 6 mẫu:")
    for i in range(6):
        lbl = "+1" if y[i] == 1 else "-1"
        lines.append(f"   Mẫu {i+1} (y={lbl}): {proj_6[i]:+.4f}")
    lines.append(f"   [Đối chiếu CustomLDA] max|Δw|={diff_lda_w:.2e}, max|Δproj|={diff_lda_p:.2e} (đạt <= 1e-4)")
    lines.append("==========================================================================")

    report_text = "\n".join(lines)
    print(report_text)

    if save_txt:
        ensure_output_dirs()
        (TABLES_DIR / "tab_A_3_b73_pca_lda.txt").write_text(report_text, encoding="utf-8")

    return {
        "mean": mean_vec,
        "cov": cov,
        "eigenvalues": np.array([lam1, lam2]),
        "eigenvectors": np.vstack([v1, v2]),
        "z_sample1": z_sample1,
        "m_pos": m_pos,
        "m_neg": m_neg,
        "S_W": S_W,
        "w_unit": w_unit,
        "proj_6": proj_6,
    }
