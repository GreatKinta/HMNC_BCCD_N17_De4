"""TV3 – Tự cài đặt Mạng Neural nhiều lớp (MLP) với lan truyền ngược BP1–BP4 (B5).

LƯU Ý: Bắt buộc tự cài bằng NumPy, không dùng autograd (Mục 2.4.iii).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


class CustomMLP:
    """Mạng neural nhiều lớp cho phân lớp nhị phân (tầng ra sigmoid + BCE + L2).

    TODO (TV3 tự hoàn thiện theo B5.1–B5.5):
        - forward_batch(X): lan truyền thuận dạng lô ma trận, lưu cache Z^(l), A^(l).
        - backward_batch(y): lan truyền ngược theo δ^(l) (BP1–BP4).
        - Hỗ trợ kích hoạt ẩn in {'relu', 'sigmoid', 'tanh'}, khởi tạo {'zeros', 'xavier', 'he'}.
        - Hỗ trợ tối ưu {'sgd', 'momentum'} + chính quy hóa L2 + early stopping trên tập val.
        - Viết grad_check() ở float64 trên ≥ 2 kiến trúc (có ≥ 2 tầng ẩn) đạt sai số ≤ 10^-6.
    """

    def __init__(
        self,
        layer_sizes: Sequence[int],
        activation: str = "relu",
        init: str = "he",
        lr: float = 1e-2,
        lambda_l2: float = 1e-4,
        optimizer: str = "momentum",
        beta: float = 0.9,
        batch_size: int = 256,
        epochs: int = 50,
        seed: int = 2043,
    ) -> None:
        self.layer_sizes = list(layer_sizes)
        self.activation = activation
        self.init = init
        self.lr = lr
        self.lambda_l2 = lambda_l2
        self.optimizer = optimizer
        self.beta = beta
        self.batch_size = batch_size
        self.epochs = epochs
        self.seed = seed

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, X_val=None, y_val=None) -> "CustomMLP":
        raise NotImplementedError("TV3 tự cài đặt MLP bằng NumPy theo Mục 2.4.iii.")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("TV3 tự cài đặt dự báo xác suất lớp dương.")
