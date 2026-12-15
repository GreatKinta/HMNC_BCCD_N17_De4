"""Cấu hình dùng chung cho Nhóm 17 – Đề 4 (SGCC Electricity Theft Detection)."""

from pathlib import Path

GROUP_ID: int = 17
SEED: int = 2026 + GROUP_ID  # 2043

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
TABLES_DIR: Path = RESULTS_DIR / "tables"

DEFAULT_CSV_CANDIDATES = (
    DATA_DIR / "data.csv",
    DATA_DIR / "sgcc_data.csv",
    DATA_DIR / "electricity_theft.csv",
)

# Tỉ lệ chia 60 / 20 / 20 theo khách hàng (B1.4 – Đề 4)
TRAIN_RATIO: float = 0.60
VAL_RATIO: float = 0.20
TEST_RATIO: float = 0.20

# Ngân sách kiểm tra bắt buộc (R2 – Đề 4)
INSPECTION_BUDGETS = (100, 200, 500, 1000)


def ensure_output_dirs() -> None:
    """Đảm bảo các thư mục xuất hình và bảng tồn tại."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
