# HMNC – Đề 4: Phát hiện khách hàng trộm cắp điện (SGCC)

## Chạy lại
```
pip install -r requirements.txt
python data/tai_du_lieu.py        # cần git; in kích thước và SHA-256
python chay_tat_ca.py --seed 2043       # Nhóm 17: SEED = 2026 + 17
python report/tao_bao_cao.py              # dựng báo cáo (cần pandoc, LibreOffice, pdftotext)
node slides/tao_slide.js         # dựng slide (cần pptxgenjs)
```
Chạy riêng một giai đoạn: `python chay_tat_ca.py --stage prep|linear|perceptron|mlp|feature|final|hand` (theo đúng thứ tự).

**Lưu ý khi đổi SEED:** bảng, hình được sinh lại tự động, nhưng nhận xét trong báo cáo và số liệu trên slide được viết theo SEED 2043, phải rà soát lại.

## Thời gian và cấu hình
Khoảng 6–8 phút trên 1 lõi CPU, không dùng GPU. Cần khoảng 3 GB RAM.

## Cấu trúc
- `src/`: mã nguồn (GD, perceptron, MLP, PCA, LDA tự cài đặt bằng NumPy)
- `results/tables`, `results/figures`: kết quả. Tệp `Bang_x.y`, `Hinh_x.y` đánh số theo báo cáo; `bang_x_y`, `hinh_x_y` là tệp trung gian do mã sinh.
- `report/`, `slides/`: báo cáo và slide

## SHA-256 dữ liệu
```
data.z01	20971520	c324df53c88358a50aa23fd843b1e15af06e7a20b72d901a98d957c304a52b67
data.z02	20971520	34a30c8eea0fdfa77d58e15cd01c5593ea354ead4cc408a1b87364f6c46d4ed7
data.zip	10527833	1e06ad5f5e13f56f2a72bea304864d259e060d6ad95b3b030a4ad050d8df82d4
data.csv	175194613	99f8fd315626b1f729a9a03a97cb52ed097ab4d43e5771e21554c9e0c369b9b7
```

## Dữ liệu: nguồn và ngày tải
https://github.com/henryRDlab/ElectricityTheftDetection (data.zip, data.z01, data.z02), đặt vào `data/`. Ngày tải: .../.../.... (nhóm điền).

## Ánh xạ tệp kết quả với hình, bảng trong báo cáo
| Hình/Bảng | Tệp (trong results/) | Hàm sinh |
|---|---|---|
| Bảng 1.1 | tables/Bang_1.1.csv | Đề bài, README kho dữ liệu |
| Bảng 1.2 | tables/Bang_1.2.csv | src/buoc_chuan_bi.py: run |
| Hình 1.1 | figures/Hinh_1.1.png | buoc_chuan_bi.run |
| Hình 1.2 | figures/Hinh_1.2.png | buoc_chuan_bi.run |
| Hình 1.3 | figures/Hinh_1.3.png | buoc_chuan_bi.run |
| Hình 1.4 | figures/Hinh_1.4.png | buoc_chuan_bi.run |
| Hình 1.5 | figures/Hinh_1.5.png | buoc_chuan_bi.run |
| Bảng 1.3 | tables/Bang_1.3.csv | src/chuan_bi_du_lieu.py: split |
| Bảng 3.1 | tables/Bang_3.1.csv | src/dac_trung.py: engineer, fisher |
| Hình 3.1 | figures/Hinh_3.1.png | buoc_chuan_bi.run |
| Hình 3.2 | figures/Hinh_3.2.png | buoc_chuan_bi.run |
| Bảng 3.2 | tables/Bang_3.2.csv | buoc_dac_trung.run |
| Bảng 3.3 | tables/Bang_3.3.csv | buoc_dac_trung.run |
| Hình 3.3 | figures/Hinh_3.3.png | buoc_dac_trung.run |
| Hình 3.4 | figures/Hinh_3.4.png | buoc_dac_trung.run |
| Bảng 3.4 | tables/Bang_3.4.csv | buoc_dac_trung.run |
| Hình 3.5 | figures/Hinh_3.5.png | buoc_dac_trung.run |
| Bảng 3.5 | tables/Bang_3.5.csv | buoc_dac_trung.run |
| Hình 3.6 | figures/Hinh_3.6.png | buoc_dac_trung.run |
| Bảng 3.6 | tables/Bang_3.6.csv | buoc_dac_trung.run |
| Hình 3.7 | figures/Hinh_3.7.png | buoc_dac_trung.run |
| Bảng 4.1 | tables/Bang_4.1.csv | buoc_tuyen_tinh.run |
| Bảng 4.2 | tables/Bang_4.2.csv | toi_uu_tuyen_tinh.train |
| Hình 4.1 | figures/Hinh_4.1.png | buoc_tuyen_tinh.run |
| Bảng 4.3 | tables/Bang_4.3.csv | buoc_tuyen_tinh.run |
| Hình 4.2 | figures/Hinh_4.2.png | buoc_tuyen_tinh.run |
| Bảng 4.4 | tables/Bang_4.4.csv | buoc_tuyen_tinh.run |
| Hình 4.3 | figures/Hinh_4.3.png | buoc_tuyen_tinh.run |
| Bảng 4.5 | tables/Bang_4.5.csv | buoc_tuyen_tinh.run |
| Bảng 4.6 | tables/Bang_4.6.csv | buoc_tuyen_tinh.run |
| Bảng 4.7 | tables/Bang_4.7.csv | buoc_tuyen_tinh.run |
| Hình 4.4 | figures/Hinh_4.4.png | perceptron.train |
| Bảng 4.8 | tables/Bang_4.8.csv | buoc_perceptron.run |
| Bảng 4.9 | tables/Bang_4.9.csv | buoc_dac_trung.run |
| Hình 4.5 | figures/Hinh_4.5.png | buoc_dac_trung.run |
| Bảng 5.1 | tables/Bang_5.1.csv | mang_noron.MLP.grad_check |
| Bảng 5.2 | tables/Bang_5.2.csv | buoc_mang_noron.run |
| Bảng 5.3 | tables/Bang_5.3.csv | buoc_mang_noron.run |
| Bảng 5.4 | tables/Bang_5.4.csv | buoc_mang_noron.run |
| Hình 5.1 | figures/Hinh_5.1.png | buoc_mang_noron.run |
| Bảng 5.5 | tables/Bang_5.5.csv | buoc_mang_noron.run |
| Hình 5.2 | figures/Hinh_5.2.png | buoc_mang_noron.run |
| Bảng 5.6 | tables/Bang_5.6.csv | buoc_mang_noron.run |
| Hình 5.3 | figures/Hinh_5.3.png | buoc_mang_noron.run |
| Bảng 5.7 | tables/Bang_5.7.csv | buoc_mang_noron.run |
| Bảng 5.8 | tables/Bang_5.8.csv | buoc_mang_noron.run |
| Bảng 6.1 | tables/Bang_6.1.csv | buoc_dac_trung.run; chuan_bi_du_lieu.py |
| Bảng 6.2 | tables/Bang_6.2.csv | buoc_chuan_bi.run |
| Bảng 6.3 | tables/Bang_6.3.csv | buoc_dac_trung.run |
| Hình 6.1 | figures/Hinh_6.1.png | buoc_danh_gia_cuoi.run |
| Bảng 6.4 | tables/Bang_6.4.csv | buoc_danh_gia_cuoi.run; bang_6_7.csv |
| Hình 6.2 | figures/Hinh_6.2.png | buoc_chuan_bi.run |
| Bảng 6.5 | tables/Bang_6.5.csv | buoc_chuan_bi.run |
| Bảng 6.6 | tables/Bang_6.6.csv | buoc_danh_gia_cuoi.run |
| Bảng 6.7 | tables/Bang_6.7.csv | buoc_danh_gia_cuoi.inject |
| Bảng 6.8 | tables/Bang_6.8.csv | buoc_danh_gia_cuoi.run; danh_gia.bootstrap |
| Bảng 6.9 | tables/Bang_6.9.csv | buoc_danh_gia_cuoi.run |
| Bảng 6.10 | tables/Bang_6.10.csv | buoc_danh_gia_cuoi.run |
| Bảng 6.11 | tables/Bang_6.11.csv | buoc_danh_gia_cuoi.run |
| Hình 6.3 | figures/Hinh_6.3.png | buoc_danh_gia_cuoi.run |
| Bảng A.1 | tables/Bang_A.1.csv | tinh_tay.run |
| Bảng A.2 | tables/Bang_A.2.csv | tinh_tay.run |
