"""TV2 – Tự cài đặt PLA, Pocket và kiểm tra khả tách tuyến tính (B4).

Quy ước bắt buộc (B4.1, trang 6):
    - Nhãn y ∈ {+1 (trộm điện), -1 (bình thường)}.
    - Véc tơ mở rộng x̃ = (x, 1); khởi tạo w̃^(0) = 0.
    - Mẫu có y · (w̃^T x̃) ≤ 0 là sai (kể cả khi bằng 0).
"""

from __future__ import annotations

import numpy as np


class PerceptronPocket:
    """PLA và Pocket tự cài bằng NumPy (Mục 2.4.ii)."""

    def __init__(self, max_epochs: int = 100, lr: float = 1.0, use_pocket: bool = True, seed: int = 2043) -> None:
        self.max_epochs = max_epochs
        self.lr = lr
        self.use_pocket = use_pocket
        self.seed = seed
        self.w_ext_: np.ndarray | None = None
        self.error_history_: list[int] = []

    def fit(self, X: np.ndarray, y_pm1: np.ndarray) -> "PerceptronPocket":
        raise NotImplementedError("TV2 tự cài đặt PLA và Pocket đúng quy ước B4.1.")

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("TV2 tự cài đặt tính điểm tuyến tính x̃ @ w̃.")
