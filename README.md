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

- **Thông tin xác thực tệp đã dùng (đã kiểm chứng bằng `python data/download_data.py`):**
  - Ngày tải: `15/12/2026`
  - Tên tệp CSV: `data/data.csv`
  - Kích thước: `175,194,613 bytes` (`167,08 MB`)
  - Mã băm SHA-256: `99f8fd315626b1f729a9a03a97cb52ed097ab4d43e5771e21554c9e0c369b9b7`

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
| Hình 1.1 (Phân bố nhãn FLAG) | `results/figures/fig_1_1_class_distribution.png` | `src/data_prep.py::generate_eda_figures` | TV1 |
| Hình 1.2 (Tỉ lệ thiếu theo KH & lớp) | `results/figures/fig_1_2_missing_by_customer.png` | `src/data_prep.py::generate_eda_figures` | TV1 |
| Hình 1.3 (Tỉ lệ thiếu theo thời gian) | `results/figures/fig_1_3_missing_over_time.png` | `src/data_prep.py::generate_eda_figures` | TV1 |
| Hình 1.4 (Chuỗi tiêu thụ mẫu) | `results/figures/fig_1_4_sample_consumption.png` | `src/data_prep.py::generate_eda_figures` | TV1 |
| Bảng 3.1 (Xếp hạng Fisher đặc trưng) | `results/tables/tab_3_1_fisher_ranking.csv` | `src/features.py::compute_fisher_scores` | TV1 |
| Bảng R1 (Thống kê thiếu theo nhãn) | `results/tables/tab_6_r1_missing_stats.csv` | `src/features.py::summarize_missing_by_label` | TV1 |
| Hình R3 (Heatmap tuần × thứ) | `results/figures/fig_6_r3_weekly_heatmap.png` | `src/features.py::analyze_weekly_periodicity_r3` | TV1 |
| Bảng R3 (Kiểm định Mann–Whitney chu kỳ) | `results/tables/tab_6_r3_periodicity_tests.csv` | `src/features.py::analyze_weekly_periodicity_r3` | TV1 |
| *(TV2 & TV3 bổ sung tiếp các bảng/hình còn lại)* | `...` | `...` | TV2/TV3 |
