"""TV2 – Tự cài đặt GD, SGD, Mini-batch, Momentum (và Adam thưởng) cho Hồi quy Logistic + L2 (B3).

LƯU Ý: Toàn bộ phần lõi phải tự cài bằng NumPy, không dùng autograd (Mục 2.4.i).
"""

from __future__ import annotations

import numpy as np


class LogisticRegressionGD:
    """Hồi quy Logistic có chính quy hóa L2 huấn luyện bằng GD/SGD/Mini-batch/Momentum/Adam.

    TODO (TV2 tự hoàn thiện theo B3.1–B3.4):
        - Hàm kích hoạt sigmoid ổn định số học (clip z).
        - Hàm mất mát J(w, b) = -(1/N) Σ [y log ŷ + (1-y) log(1-ŷ)] + (lambda_l2 / 2) ||w||^2.
          (Chú ý: không phạt L2 lên hệ số tự do b).
        - Gradient: dJ/dw = (1/N) X^T (ŷ - y) + lambda_l2 * w; dJ/db = (1/N) Σ (ŷ - y).
        - Hỗ trợ optimizer in {'gd', 'sgd', 'minibatch', 'momentum', 'adam'}.
        - Viết hàm grad_check() ở float64 đạt sai số tương đối ≤ 10^-6.
    """

    def __init__(
        self,
        lr: float = 0.1,
        lambda_l2: float = 1e-3,
        optimizer: str = "minibatch",
        batch_size: int = 256,
        beta: float = 0.9,
        epochs: int = 100,
        seed: int = 2043,
    ) -> None:
        self.lr = lr
        self.lambda_l2 = lambda_l2
        self.optimizer = optimizer
        self.batch_size = batch_size
        self.beta = beta
        self.epochs = epochs
        self.seed = seed
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0
        self.loss_history_: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionGD":
        raise NotImplementedError("TV2 tự cài đặt Hồi quy Logistic bằng NumPy (Mục 2.4.i).")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("TV2 tự cài đặt hàm dự báo xác suất sigmoid(X @ w + b).")
