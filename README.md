# HMNC_BCCD_N17_De4 – Phát hiện khách hàng trộm cắp điện từ dữ liệu công tơ (SGCC)

- **Học phần:** Học máy nâng cao (`004295`)
- **Đề bài:** Đề 4 – Phát hiện khách hàng trộm cắp điện từ dữ liệu công tơ (ngành điện)
- **Mã nhóm:** `G = 17`
- **Hạt giống cố định:** `SEED = 2026 + 17 = 2043`
- **Nhánh làm việc:** `tv1-data-features` (TV1), `tv2-linear-r4` (TV2), `tv3-mlp-eval` (TV3)

---

## 1. Môi trường Python và cài đặt thư viện

- **Phiên bản Python khuyến nghị:** Python 3.10 trở lên (nhóm kiểm thử trên Python 3.12).
- **Cài đặt thư viện:**

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 2. Nguồn dữ liệu và cách đặt tệp

- **Bộ dữ liệu:** SGCC Electricity Theft Dataset (State Grid Corporation of China), công bố kèm bài báo Zheng et al. (2018) `[9]`.
- **Nguồn tải gốc:** `https://github.com/henryRDlab/ElectricityTheftDetection` (tải đủ 3 tệp `data.zip`, `data.z01`, `data.z02` rồi giải nén cùng nhau), hoặc bản sao Kaggle *"SGCC Electricity Theft Detection"*.
- **Cách đặt tệp:** Đặt tệp CSV sau giải nén vào thư mục `data/` (ví dụ `data/data.csv`). Không commit tệp CSV lên GitHub.
- **Tải và kiểm tra mã băm SHA-256:**

```bash
python data/download_data.py
```

- **Thông tin xác thực tệp đã dùng (TV1 điền sau khi chạy `download_data.py`):**
  - Ngày tải: `.../.../2026`
  - Tên tệp CSV: `data/data.csv`
  - Kích thước: `... bytes`
  - Mã băm SHA-256: `...`

---

## 3. Lệnh chạy lại toàn bộ kết quả

```bash
python run_all.py --seed 2043
```

- **Thời gian chạy ước tính:** `... phút` (yêu cầu ≤ 60 phút trên PC / Google Colab miễn phí).

---

## 4. Cấu trúc thư mục (theo Phụ lục 2)

```text
HMNC_BCCD_N17_De4/
├── README.md
├── requirements.txt
├── run_all.py
├── data/
│   └── download_data.py      # tải/kiểm tra dữ liệu, in kích thước & SHA-256
├── src/
│   ├── config.py             # hằng số dùng chung (G=17, SEED=2043, đường dẫn)
│   ├── data_prep.py          # TV1: đọc, sort ngày, làm sạch, chia 60/20/20
│   ├── features.py           # TV1: R1, đặc trưng mới, PCA/LDA tự cài, R3
│   ├── optim_linear.py       # TV2: GD, SGD, mini-batch, momentum, Adam
│   ├── perceptron.py         # TV2: PLA, Pocket, kiểm tra khả tách
│   ├── mlp.py                # TV3: MLP forward, backward, grad_check, train
│   ├── evaluate.py           # TV3: MAP@N, Precision@N, bootstrap, R2, vẽ hình
│   └── hand_calc.py          # Cả 3 TV: đối chiếu tính tay cho Phụ lục A
├── notebooks/                # EDA, phân tích bổ trợ
└── results/
    ├── figures/              # tên tệp theo số hình trong báo cáo
    └── tables/               # tên tệp theo số bảng trong báo cáo
```

---

## 5. Bảng ánh xạ tệp kết quả với số hình, số bảng trong báo cáo (Phụ lục D)

| Số hiệu trong báo cáo | Tệp kết quả trong `results/` | Tệp / hàm sinh kết quả | Thành viên |
| :--- | :--- | :--- | :---: |
| Bảng 1.1 (Kích thước & tỉ lệ nhãn 3 tập) | `results/tables/tab_1_1_split_summary.csv` | `src/data_prep.py::summarize_splits` | TV1 |
| Hình 1.1–1.4 (EDA) | `results/figures/fig_1_*.png` | `src/data_prep.py` / `notebooks/` | TV1 |
| *(Cập nhật đủ mọi bảng, hình khi hoàn thiện)* | `...` | `...` | TV1/2/3 |
