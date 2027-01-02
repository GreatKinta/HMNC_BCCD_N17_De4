"""Sinh báo cáo .docx từ results/: python report/tao_bao_cao.py"""
import json, shutil, subprocess, re
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[1]; T = R / "results/tables"; G = R / "results/figures"; OUT = R / "report"
J = lambda n: json.loads((T / f"{n}.json").read_text())
C = lambda n: pd.read_csv(T / f"{n}.csv", dtype=str).fillna("–")
D, L, P, M, A, E, H = (J(n) for n in ("du_lieu", "tuyen_tinh", "perceptron", "mlp", "dac_trung", "cuoi", "tinh_tay"))

def v(x, n=3): return f"{float(x):.{n}f}".replace(".", ",")
def sci(x): a, b = f"{float(x):.2e}".split("e"); return f"{a.replace('.', ',')}·10^{int(b)}^"
def num(x): return f"{int(x):,}".replace(",", ".")
def cell(df, key, val, col): return df[df[key] == val].iloc[0][col]

md, trace, cnt = [], [], {"h": {}, "b": {}}
def add(s):
    s = re.sub(r"\\qquad \((\w\.\d)\)\$\$", lambda m: "\\text{\u2003\u2003\u2003}(" + m.group(1) + ")$$", s)
    md.append(s.strip("\n") + "\n\n")
def fig(ch, file, cap, src, width=6.0):
    n = cnt["h"][ch] = cnt["h"].get(ch, 0) + 1; name = f"Hinh_{ch}.{n}"
    shutil.copy(G / f"{file}.png", G / f"{name}.png"); trace.append((f"Hình {ch}.{n}", f"results/figures/{name}.png", src))
    add(f"Hình {ch}.{n} trình bày {cap[0].lower() + cap[1:]}."); add(f"![]({G / (name + '.png')}){{width={width}in}}"); add(f'::: {{custom-style="Caption"}}\nHình {ch}.{n}. {cap}\n:::'); 
def tab(ch, df, cap, src):
    n = cnt["b"][ch] = cnt["b"].get(ch, 0) + 1; name = f"Bang_{ch}.{n}"
    df.to_csv(T / f"{name}.csv", index=False); trace.append((f"Bảng {ch}.{n}", f"results/tables/{name}.csv", src))
    add(f"Số liệu về {cap[0].lower() + cap[1:]} được tổng hợp ở Bảng {ch}.{n}.")
    add(f'::: {{custom-style="TableCaption"}}\nBảng {ch}.{n}. {cap}\n:::')
    if len(df.columns) >= 8:      # rút gọn tiêu đề để số không bị xuống dòng (M@N = MAP@N)
        df = df.rename(columns={"Epoch dùng": "Ep.", "J huấn luyện": "J train", "J kiểm định": "J val", "AUC huấn luyện": "AUC train",
                                "MAP@100": "M@100", "MAP@200": "M@200", "Tiêu chí chọn": "Chọn"})
    cols = list(df.columns)
    esc = lambda x: str(x).replace("|", "\\|").replace("*", "\\*").replace("_", "\\_")
    w = [max(5, min(30, max([len(str(c))] + [len(str(x)) for x in df[c]]))) for c in cols]
    s = "| " + " | ".join(map(esc, cols)) + " |\n|" + "|".join("-" * k for k in w) + "|\n"
    s += "".join("| " + " | ".join(esc(x) for x in row) + " |\n" for row in df.astype(str).values)
    add(s)

miss_tab = C("bang_6_4"); r35 = C("bang_6_5"); t62 = C("bang_6_2"); t67 = C("bang_6_7"); best = E["best"]
bt = t62[t62["Mô hình"] == best].iloc[0]
def r2(N, col="Phát hiện", m=best): return t67[(t67["Mô hình"] == m) & (t67["N"] == str(N))].iloc[0][col]
f31 = C("bang_3_1")

# ===================== CHƯƠNG 1 =====================
add("# CHƯƠNG 1. TỔNG QUAN BÀI TOÁN VÀ DỮ LIỆU")
add("## 1.1. Bối cảnh và phát biểu bài toán")
add(f"""Tổn thất điện năng gồm tổn thất kỹ thuật (do tỏa nhiệt trên đường dây, máy biến áp) và tổn thất phi kỹ thuật, trong đó trộm cắp điện và can thiệp công tơ là nguyên nhân chính [9]. Công tơ điện tử ghi lại điện năng tiêu thụ hằng ngày của từng khách hàng, tạo điều kiện dùng học máy để sàng lọc đối tượng nghi vấn thay cho kiểm tra đại trà.

**Người dùng kết quả** là bộ phận kiểm tra, giám sát mua bán điện của công ty điện lực. **Quyết định** cần hỗ trợ là: trong kỳ này, đoàn kiểm tra đến hiện trường những khách hàng nào, khi chỉ đủ nguồn lực cho N lượt. Đầu ra của mô hình vì vậy là một **điểm nghi vấn** để xếp hạng, không phải kết luận vi phạm. Biến mục tiêu là FLAG (1 = trộm điện, 0 = bình thường).

**Chi phí của hai loại sai** không đối xứng. Ví dụ minh họa (số giả định để hình dung): một lần *báo nhầm* làm tốn một lượt kiểm tra (chẳng hạn hai nhân viên trong nửa ngày) và gây phiền hà, giảm thiện cảm của khách hàng trung thực. Một lần *bỏ sót* khiến điện tiếp tục bị lấy cắp: nếu một hộ kinh doanh giấu 20 kWh mỗi ngày thì sau một năm thất thu khoảng 7.300 kWh, chưa kể nguy cơ chập cháy do đấu nối trái phép.

**Chỉ số đánh giá.** Lớp dương chỉ chiếm {v(100*D['theft']/D['n'],2)}%, nên mô hình "mọi khách hàng đều bình thường" đã đạt accuracy khoảng {v(100-100*D['theft']/D['n'],1)}% mà không phát hiện được ai; accuracy do đó không được dùng. Theo quy định của đề và thông lệ trên bộ dữ liệu này [9], chỉ số chính là MAP@100 và MAP@200, vì chúng đo chất lượng của phần đầu danh sách, đúng với phần đoàn kiểm tra thực sự dùng tới. Chỉ số phụ là ROC-AUC (khả năng xếp hạng toàn cục), Precision@N và Recall@N. Sắp khách hàng theo điểm giảm dần, đặt r~i~ = 1 nếu người ở vị trí i trộm điện:""")
add(r"$$P@i=\frac{1}{i}\sum_{j=1}^{i}r_j,\qquad MAP@N=\frac{\sum_{i\le N}r_i\,P@i}{\sum_{i\le N}r_i}\qquad (1.1)$$")
add("Lưu ý định nghĩa (1.1) chuẩn hóa theo số trường hợp đúng **nằm trong** top N, nên MAP@N có thể cao khi top N chỉ có ít trường hợp đúng nhưng đều ở trên cùng. Vì vậy báo cáo luôn đọc MAP@N cùng Precision@N. Siêu tham số được chọn theo tiêu chí (MAP@100 + MAP@200)/2 trên tập kiểm định.")
add("## 1.2. Nguồn dữ liệu và từ điển dữ liệu")
sizes = [("data.z01", 20971520), ("data.z02", 20971520), ("data.zip", 10527833), ("data.csv", 175194613)]
add(f"""Dữ liệu SGCC do Tập đoàn Lưới điện Nhà nước Trung Quốc cung cấp, công bố kèm bài báo [9], tải từ kho *github.com/henryRDlab/ElectricityTheftDetection* gồm ba tệp nén chia phần: data.z01 ({num(sizes[0][1])} byte), data.z02 ({num(sizes[1][1])} byte), data.zip ({num(sizes[2][1])} byte); giải nén được data.csv ({num(sizes[3][1])} byte). Mã băm SHA-256 ghi trong README.md. Ngày tải: .../.../2026 (nhóm điền). README của kho không nêu giấy phép cụ thể; tác giả yêu cầu trích dẫn [9] khi sử dụng, và báo cáo chỉ dùng dữ liệu cho mục đích học tập.

Dữ liệu có {num(D['n'])} khách hàng, mỗi dòng một khách hàng, {num(D['theft'])} người có FLAG = 1. Tệp chứa {num(D['n_cols'])} cột ngày cho giai đoạn 01/01/2014 – 31/10/2016, ít hơn một ngày so với 1.035 ngày của khoảng này: thiếu cột ngày {D['absent'][0]}. Nhóm bổ sung cột đó dưới dạng toàn giá trị thiếu để trục thời gian liên tục.""")
tab(1, pd.DataFrame([["CONS_NO", "Mã khách hàng đã ẩn danh", "–", "chuỗi", "định danh"], ["FLAG", "1 = trộm điện; 0 = bình thường", "–", "số nguyên", "định danh (nhị phân)"],
    ["Cột ngày (1.035)", "Điện năng tiêu thụ trong ngày", "kWh", "số thực, có thiếu", "tỉ lệ"], ["Ngày (tên cột)", "Ngày ghi chỉ số", "ngày", "ngày tháng", "khoảng"],
    ["Đặc trưng tổng hợp (19)", "Thống kê theo khách hàng, xem Bảng 3.1", "kWh, ngày, tỉ lệ", "số thực", "tỉ lệ / khoảng"]], columns=["Biến", "Ý nghĩa", "Đơn vị", "Kiểu", "Thang đo"]), "Từ điển dữ liệu", "Đề bài, README kho dữ liệu")
add("## 1.3. Phân tích khám phá dữ liệu")
add("Toàn bộ phần khám phá dưới đây (trừ các số đếm chung) chỉ dùng tập huấn luyện để tránh thông tin của tập kiểm tra ảnh hưởng tới quyết định thiết kế.")
desc = C("bang_1_2"); desc = desc[desc["Đặc trưng"].isin(["mean", "std", "max", "zero_ratio", "miss_ratio"])]
tab(1, desc, "Thống kê mô tả một số biến theo lớp (tập huấn luyện)", "src/buoc_chuan_bi.py: run")
mb = desc[(desc["Đặc trưng"] == "mean")]
add(f"Trung vị của điện năng trung bình ngày ở nhóm bình thường là {v(mb.iloc[0]['Trung vị'],2)} kWh và ở nhóm trộm điện là {v(mb.iloc[1]['Trung vị'],2)} kWh. Độ lệch chuẩn giữa các khách hàng lớn hơn trung bình nhiều lần, cho thấy phân bố lệch phải rất mạnh.")
fig(1, "hinh_1_1", "Phân bố nhãn trên tập huấn luyện", "buoc_chuan_bi.run")
add(f"**Nhận xét.** Tỉ lệ lớp trộm điện khoảng {v(100*D['theft']/D['n'],2)}%, tức cứ khoảng 11 khách hàng bình thường mới có 1 trường hợp vi phạm. Đây là vấn đề mất cân bằng, được xử lý bằng cách đánh giá theo xếp hạng và phân tầng khi chia dữ liệu.")
fig(1, "hinh_1_2", "Tỉ lệ khách hàng thiếu dữ liệu theo ngày", "buoc_chuan_bi.run")
add(f"**Nhận xét.** Tính trên toàn bộ ma trận, {v(100*D['miss'],1)}% giá trị bị thiếu; {D['all_missing']} khách hàng không có giá trị nào. Tỉ lệ thiếu thay đổi theo từng giai đoạn chứ không đều theo thời gian, gợi ý nguyên nhân từ hệ thống thu thập (lắp công tơ theo đợt, lỗi truyền tin) hơn là hành vi riêng lẻ.")
fig(1, "hinh_1_3", "Phân bố tỉ lệ ngày thiếu theo nhãn", "buoc_chuan_bi.run", 5.6)
add(f"**Nhận xét.** Tỉ lệ trộm điện tăng từ {v(miss_tab.iloc[0]['Tỉ lệ trộm (%)'],2)}% ở nhóm thiếu không quá 10% số ngày lên {v(miss_tab.iloc[-1]['Tỉ lệ trộm (%)'],2)}% ở nhóm thiếu trên 75% (nhóm này chỉ có {miss_tab.iloc[-1]['Số KH']} người). Thiếu dữ liệu có mang tín hiệu nhưng yếu khi xét riêng.")
fig(1, "hinh_1_4", "Phân bố điện năng trung bình ngày (thang log)", "buoc_chuan_bi.run", 5.6)
add(f"**Nhận xét.** Hai phân bố chồng lấn phần lớn. Giá trị trung vị của một ô dữ liệu là {v(D['q50'],2)} kWh, phân vị 99% là {v(D['q99'],1)} kWh nhưng giá trị lớn nhất lên tới {num(D['max_kwh'])} kWh; đây là ngoại lai gần như chắc chắn do lỗi đo. Cách xử lý: chặn trên theo công thức của [9] cho chuỗi, và log(1+x) kết hợp chặn phân vị 0,5%–99,5% cho đặc trưng tổng hợp.")
fig(1, "hinh_1_5", "Trung vị tiêu thụ theo ngày của hai lớp", "buoc_chuan_bi.run")
add(f"**Nhận xét.** Cả hai nhóm có tính mùa vụ. Đỉnh đột biến của đường trộm điện (141 kWh) rơi vào ngày 03/10/2014, khi 99,6% khách hàng nhóm này thiếu dữ liệu, nên trung vị chỉ tính trên rất ít người; đây là giả tượng do thiếu dữ liệu, không phải hành vi. Ngoài ra {v(100*D['zero'],1)}% số ô quan sát được bằng 0, có thể là nhà vắng người, công tơ hỏng hoặc bị can thiệp; vì thế số ngày bằng 0 được đưa vào làm đặc trưng.")
add(f"""**Vấn đề dữ liệu phát hiện thêm.** (i) Có {num(D['dup_rows'])} khách hàng có chuỗi trùng hệt với ít nhất một khách hàng khác (trong đó {D['dup_theft']} người FLAG = 1). Nếu chia ngẫu nhiên, hai bản sao có thể rơi vào hai tập và làm kết quả lạc quan; nhóm gộp các chuỗi trùng thành một nhóm và chia theo nhóm. (ii) Tệp gốc xếp toàn bộ {num(D['first_block'])} khách hàng FLAG = 1 ở đầu. Khi nhiều người có cùng điểm số, sắp xếp ổn định sẽ giữ thứ tự tệp và làm **lộ nhãn**: trong lần thử đầu, một mạng khởi tạo bằng 0 (dự đoán hằng số) đạt MAP@100 = 1,0. Nhóm khắc phục bằng cách xáo trộn từng tập theo SEED và phá hòa ngẫu nhiên khi xếp hạng.""")
add("## 1.4. Tiền xử lý và chia dữ liệu")
add(f"""Dữ liệu được chia ngẫu nhiên 60/20/20 theo khách hàng, phân tầng theo FLAG, SEED = 2026 + G = {D['seed']} (G = 17). Các phép biến đổi trên chuỗi (nội suy, chặn, min-max) chỉ dùng dữ liệu của chính khách hàng đó; mọi tham số dùng chung giữa các khách hàng (phân vị chặn, trung bình và độ lệch chuẩn để chuẩn hóa, PCA, LDA, chọn đặc trưng) chỉ khớp trên tập huấn luyện. Tập kiểm tra chỉ dùng cho đánh giá cuối ở Chương 6.""")
tab(1, C("bang_1_3"), "Kích thước và tỉ lệ nhãn của ba tập", "src/chuan_bi_du_lieu.py: split")

# ===================== CHƯƠNG 2 =====================
add("# CHƯƠNG 2. CƠ SỞ LÝ THUYẾT")
add("Ký hiệu: x ∈ ℝ^d^ là véc tơ đặc trưng, y ∈ {0,1} là nhãn (perceptron dùng t = 2y − 1), n là số mẫu, w và b là trọng số và hệ số tự do, η là tốc độ học, λ là hệ số chính quy hóa.")
add("## 2.1. Gradient Descent, SGD, mini-batch và momentum")
add("Gradient Descent (GD) cập nhật tham số ngược hướng gradient của hàm mất mát [2, tr. 158–173], [3, chương 9]. Với hồi quy logistic có chính quy hóa L2:")
add(r"$$J(w,b)=\frac1n\sum_{i=1}^{n}\left[\ln(1+e^{z_i})-y_iz_i\right]+\frac{\lambda}{2}\|w\|^2,\quad z_i=w^\top x_i+b\qquad (2.1)$$")
add(r"$$\nabla_wJ=\frac1n\sum_{i}(\sigma(z_i)-y_i)x_i+\lambda w,\qquad \frac{\partial J}{\partial b}=\frac1n\sum_i(\sigma(z_i)-y_i)\qquad (2.2)$$")
add("GD theo lô dùng toàn bộ n mẫu cho mỗi lần cập nhật; SGD dùng một mẫu; mini-batch dùng B mẫu, cân bằng giữa chi phí mỗi bước và độ nhiễu của ước lượng gradient [1, tr. 115–146]. Momentum tích lũy vận tốc để giảm dao động theo hướng cong mạnh và tăng tốc theo hướng phẳng:")
add(r"$$v_{t}=\beta v_{t-1}+g_t,\qquad \theta_t=\theta_{t-1}-\eta v_t\qquad (2.3)$$")
add("Nesterov tính gradient tại điểm nhìn trước θ − ηβv. Adam ước lượng mô men bậc một và bậc hai của gradient, hiệu chỉnh chệch rồi chia bước theo từng tọa độ. Với hàm lồi L-trơn, GD với bước cố định bảo đảm giảm khi η < 2/L; tốc độ hội tụ phụ thuộc số điều kiện κ = λ~max~/λ~min~ của ma trận Hessian [3, chương 9].")
add("## 2.2. Perceptron, PLA và Pocket")
add("Perceptron phân lớp theo dấu của g(x) = w̃^⊤^x̃ với x̃ = (x, 1) [2, tr. 175–183]. Hàm mất mát perceptron chỉ cộng trên các mẫu sai:")
add(r"$$J_P(\tilde w)=\sum_{i:\,t_i g(x_i)\le 0}-t_i\,\tilde w^\top\tilde x_i\qquad (2.4)$$")
add("Thuật toán học perceptron (PLA) duyệt từng mẫu; khi t·g ≤ 0 thì w̃ ← w̃ + η t x̃. Nếu dữ liệu khả tách tuyến tính, PLA dừng sau hữu hạn bước; nếu không, nó dao động mãi [1, tr. 115–146]. Pocket giữ lại \"trong túi\" bộ trọng số có ít lỗi huấn luyện nhất từng gặp. Tính khả tách được kiểm tra bằng bài toán quy hoạch tuyến tính khả thi t~i~(w^⊤^x~i~ + b) ≥ 1 [3, mục 8.6.1].")
add("## 2.3. Mạng neural nhiều lớp và lan truyền ngược")
add("Mạng nhiều lớp (MLP) tính z^(l)^ = W^(l)^a^(l−1)^ + b^(l)^, a^(l)^ = f(z^(l)^), với a^(0)^ = x [2, tr. 214–232], [1, tr. 115–146]. Hàm kích hoạt ẩn gồm sigmoid, tanh, ReLU; tầng ra dùng sigmoid với entropy chéo nhị phân (BCE). Đặt δ^(l)^ = ∂J/∂z^(l)^, lan truyền ngược gồm bốn phương trình:")
add(r"$$\delta^{(L)}=\hat y-y\quad(BP1),\qquad \delta^{(l)}=\left(W^{(l+1)\top}\delta^{(l+1)}\right)\odot f'(z^{(l)})\quad(BP2)\qquad (2.5)$$")
add(r"$$\frac{\partial J}{\partial b^{(l)}}=\delta^{(l)}\quad(BP3),\qquad \frac{\partial J}{\partial W^{(l)}}=\delta^{(l)}a^{(l-1)\top}\quad(BP4)\qquad (2.6)$$")
add("Trong mã, dữ liệu xếp theo hàng (ma trận n × d) nên trọng số lưu dạng chuyển vị của W trong công thức; gradient được chia trung bình theo lô và cộng λW. Khởi tạo Xavier giữ phương sai tín hiệu cho sigmoid/tanh, khởi tạo He dành cho ReLU. Chính quy hóa gồm L2, dropout và dừng sớm [1, tr. 115–146]. Kiểm tra gradient so sánh đạo hàm giải tích g với sai phân trung tâm ĝ qua sai số tương đối ‖g − ĝ‖/(‖g‖ + ‖ĝ‖).")
add("## 2.4. Đặc trưng, PCA, LDA và chọn đặc trưng")
add("Tiêu chí Fisher của một đặc trưng đo độ tách hai lớp: F = (m~1~ − m~0~)² / (s~1~² + s~0~²) [2, chương về trích đặc trưng], [1, tr. 88–99]. PCA tìm các hướng trực giao giữ nhiều phương sai nhất, là véc tơ riêng của ma trận hiệp phương sai S [1, tr. 521–567]; sai số tái tạo trung bình khi giữ k thành phần bằng tổng các trị riêng bị bỏ. Với dữ liệu bất thường, hai thống kê thường dùng là T² = Σ~j≤k~ s~j~²/λ~j~ (độ xa trong không gian chính) và SPE = ‖x − x̂‖² (phần không giải thích được). LDA tìm hướng chiếu cực đại hóa tỉ số tán xạ giữa lớp và trong lớp, J(w) = (w^⊤^S~B~w)/(w^⊤^S~W~w) [2, chương về trích đặc trưng]. Chọn đặc trưng gồm ba họ: lọc (đánh giá độc lập mô hình), bọc (tìm tập con bằng chính mô hình, ví dụ SFS) và nhúng (chọn trong khi huấn luyện, ví dụ L1) [1, tr. 88–99].")
add("## 2.5. Các chỉ số đánh giá")
add("MAP@N và P@N theo (1.1); Recall@N là tỉ lệ số trường hợp trộm điện nằm trong top N trên tổng số; ROC-AUC là xác suất một khách hàng trộm điện nhận điểm cao hơn một khách hàng bình thường. Khoảng tin cậy 95% lấy phân vị 2,5% và 97,5% của 1.000 lần lấy mẫu lại có hoàn lại; so sánh hai mô hình dùng bootstrap ghép cặp (cùng bộ chỉ số mẫu cho cả hai).")
add("## 2.6. Suy dẫn chi tiết")
add("**(a) Chứng minh ∂J/∂z = ŷ − y.** Với một mẫu, ŷ = σ(z) = 1/(1+e^−z^) và J = −[y ln ŷ + (1−y) ln(1−ŷ)]. Bước 1:")
add(r"$$\frac{\partial J}{\partial\hat y}=-\frac{y}{\hat y}+\frac{1-y}{1-\hat y}=\frac{\hat y-y}{\hat y(1-\hat y)}$$")
add("Bước 2, đạo hàm sigmoid:")
add(r"$$\frac{\partial\hat y}{\partial z}=\frac{e^{-z}}{(1+e^{-z})^2}=\hat y(1-\hat y)$$")
add("Bước 3, nhân theo quy tắc chuỗi, thừa số ŷ(1−ŷ) triệt tiêu:")
add(r"$$\frac{\partial J}{\partial z}=\hat y-y\qquad (2.7)$$")
add("Vì vậy gradient không bị nhân thêm σ′(z) ở tầng ra, tránh bão hòa khi dự đoán sai nhiều. Đây chính là BP1 trong tệp src/mang_noron.py.")
add("**(b) Nghiệm LDA hai lớp.** Đạo hàm J(w) theo w và cho bằng 0 được (w^⊤^S~W~w) S~B~w = (w^⊤^S~B~w) S~W~w, tức S~B~w = J(w) S~W~w. Với hai lớp, S~B~ tỉ lệ với (m~1~−m~0~)(m~1~−m~0~)^⊤^, nên S~B~w luôn cùng phương với m~1~−m~0~ (vì (m~1~−m~0~)^⊤^w là một số). Suy ra S~W~w ∝ m~1~−m~0~ và khi S~W~ khả nghịch:")
add(r"$$w\propto S_W^{-1}(m_1-m_0)\qquad (2.8)$$")

# ===================== CHƯƠNG 3 =====================
add("# CHƯƠNG 3. XÂY DỰNG ĐẶC TRƯNG VÀ GIẢM CHIỀU")
add("## 3.1. Phân tích đặc trưng gốc và đặc trưng mới")
add("Biến gốc là chuỗi tiêu thụ ngày (thang tỉ lệ). Bảy đặc trưng \"gốc\" là thống kê cơ bản của chuỗi: mean, median, std, max, min, total và n_valid (số ngày có dữ liệu). Mười hai đặc trưng \"mới\" được xây dựng theo nghiệp vụ. Mọi đặc trưng chỉ dùng chuỗi của chính khách hàng trong cửa sổ quan sát, không dùng nhãn hay thống kê của khách hàng khác.")
desc_new = {"cv": ("std/mean", "Biến động tương đối"), "zero_ratio": ("#ngày = 0 / #ngày có số liệu", "Công tơ ngừng ghi"), "max_zero_run": ("chuỗi ngày 0 dài nhất", "Ngắt công tơ kéo dài"),
    "miss_ratio": ("1 − n_valid/1035", "Mất dữ liệu"), "max_miss_run": ("chuỗi thiếu dài nhất", "Mất tín hiệu liên tục"), "slope": ("hệ số góc LS × 365 / mean", "Xu hướng theo năm"),
    "half_ratio": ("TB nửa sau / TB nửa đầu", "Sụt giảm dài hạn"), "drop_count": ("#tuần < 50% TB 4 tuần trước", "Sụt giảm đột ngột"), "acf7": ("tự tương quan trễ 7", "Chu kỳ tuần"),
    "fft_week": ("tỉ trọng phổ tại chu kỳ 7 ngày", "Chu kỳ tuần"), "weekend_ratio": ("TB cuối tuần / TB ngày thường", "Thói quen sinh hoạt"), "last90_ratio": ("TB 90 ngày cuối / mean", "Thay đổi gần đây")}
rows = []
for _, r in f31.iterrows():
    n = r["Đặc trưng"]; d_, m_ = desc_new.get(n, ("thống kê trên ngày có số liệu", "Mức/quy mô tiêu thụ" if n != "n_valid" else "Độ đầy đủ"))
    rows.append([n, r["Nhóm"], d_, m_, r["Fisher trước biến đổi"], r["Fisher sau biến đổi"]])
tab(3, pd.DataFrame(rows, columns=["Đặc trưng", "Nhóm", "Công thức", "Ý nghĩa", "F trước", "F sau"]), "Xếp hạng đặc trưng theo tiêu chí Fisher (tập huấn luyện)", "src/dac_trung.py: engineer, fisher")
add("\"Trước\" là giá trị thô, \"sau\" là sau log(1+x), chặn phân vị và z-score. **Nhận xét.** (i) std và max từ gần như vô dụng khi để thô (do ngoại lai rất lớn) trở thành hai đặc trưng mạnh nhất sau biến đổi: khách hàng trộm điện trong dữ liệu có biến động tiêu thụ khác với khách hàng bình thường. (ii) acf7 là đặc trưng mới mạnh nhất, phản ánh thói quen theo tuần. (iii) last90_ratio và max_miss_run cho biết thay đổi gần đây và mất tín hiệu kéo dài. (iv) drop_count và cv rất yếu khi xét đơn lẻ, vì nhà đi vắng hoặc đổi mùa cũng tạo ra sụt giảm. Mọi giá trị F đều nhỏ hơn 1, nghĩa là không đặc trưng nào tự tách được hai lớp.")
pairs = J("tuong_quan_cao")
fig(3, "hinh_3_1", "Ma trận tương quan giữa 19 đặc trưng", "buoc_chuan_bi.run", 5.0)
add("**Nhóm dư thừa** (|r| > 0,9): " + "; ".join(f"{a}–{b} (r = {v(r,3)})" for a, b, r in pairs) + ". Đặc biệt miss_ratio và n_valid tương quan −1 (cộng tuyến hoàn toàn) nên ma trận S~W~ suy biến; khi tính LDA nhóm cộng 10^−3^·I.")
fd = J("fisher_ngay")
fig(3, "hinh_3_2", "Tiêu chí Fisher của từng ngày (log(1+kWh), đã nội suy)", "buoc_chuan_bi.run")
add(f"Xét từng cột ngày như một biến gốc, F lớn nhất chỉ {v(fd['max'],3)}, trung vị {v(fd['median'],3)}. Một ngày riêng lẻ hầu như không có khả năng phân biệt; thông tin nằm ở hình dạng cả chuỗi.")
add("## 3.2. Phân tích thành phần chính (PCA)")
add(f"PCA tự cài đặt bằng phân rã trị riêng của ma trận hiệp phương sai (lớp PCA, src/dac_trung.py), áp dụng trên chuỗi trung bình tuần (148 chiều) sau tiền xử lý min-max theo từng khách hàng. Các chiều cùng đơn vị nên chỉ trừ trung bình của tập huấn luyện, không chia độ lệch chuẩn. Sai lệch trị riêng lớn nhất so với sklearn.decomposition.PCA là {sci(A['pca_eig_diff'])}, đạt yêu cầu 10^−6^.")
tab(3, C("bang_3_2"), "Sáu trị riêng lớn nhất: đối chiếu với scikit-learn", "buoc_dac_trung.run")
tab(3, C("bang_3_3"), "Phương sai tích lũy và sai số tái tạo theo k", "buoc_dac_trung.run")
fig(3, "hinh_3_3", "Phương sai giải thích và phương sai tích lũy", "buoc_dac_trung.run")
add(f"Nhóm chọn k = {A['pca_k']} là số nhỏ nhất giải thích ít nhất 90% phương sai: đường tích lũy tăng rất chậm sau đó, thêm thành phần chủ yếu là thêm nhiễu theo tuần.")
fig(3, "hinh_3_4", "Hệ số tải của PC1 và PC2 theo tuần", "buoc_dac_trung.run")
add(f"**Diễn giải.** PC1 ({v(100*A['pc_ratio2'][0],1)}% phương sai) có hệ số tải cùng dấu dương ở mọi tuần, biểu diễn **mức tiêu thụ tương đối chung** của khách hàng so với đỉnh của chính họ. PC2 ({v(100*A['pc_ratio2'][1],1)}%) có hệ số trung bình {v(A['pc2_first'],3)} ở nửa đầu và {v(A['pc2_last'],3)} ở nửa sau, tức tương phản **nửa sau so với nửa đầu** của giai đoạn.")
add(f"Trên 19 đặc trưng đã z-score (khác đơn vị nên bắt buộc chuẩn hóa), cần k = {A['pcaf_k']} thành phần cho 95% phương sai.")
tab(3, C("bang_3_4"), "Hệ số tải lớn nhất của hai thành phần đầu trên 19 đặc trưng", "buoc_dac_trung.run")
add("PC1 gom các đặc trưng quy mô tiêu thụ (và ngược dấu với tỉ lệ ngày 0); PC2 là trục độ đầy đủ dữ liệu.")
add("## 3.3. Phân tích biệt thức tuyến tính (LDA)")
add(f"LDA tự cài đặt giải bài toán trị riêng tổng quát S~B~w = λS~W~w và đối chiếu với nghiệm đóng (2.8): cosin giữa hai véc tơ là {v(A['lda_cos_closed'],6)}, với scikit-learn là {v(A['lda_cos_sk'],6)}. Trị riêng duy nhất khác 0 là λ = {v(A['lda_eig'],4)}, rất nhỏ. Dùng giá trị chiếu làm điểm nghi vấn, tập kiểm định cho AUC = {v(A['lda_val']['AUC'])} và MAP@100 = {v(A['lda_val']['MAP@100'])}.")
fig(3, "hinh_3_5", "Phân bố giá trị chiếu LDA theo lớp", "buoc_dac_trung.run", 5.6)
add("Hai phân bố chồng lấn mạnh: một phép chiếu tuyến tính không đủ tách lớp.")
add("## 3.4. Chọn đặc trưng")
add("Ba họ phương pháp được thực hiện hoàn toàn trên tập huấn luyện. SFS dùng 70% tập huấn luyện để khớp hồi quy logistic và 30% còn lại để chấm AUC, nên tập kiểm định và kiểm tra không tham gia.")
tab(3, C("bang_3_5"), "Đặc trưng được giữ lại theo ba họ phương pháp", "buoc_dac_trung.run")
fig(3, "hinh_3_6", "Đường AUC theo số đặc trưng thêm vào của SFS", "buoc_dac_trung.run", 5.6)
add("**Nhận xét.** std, max_miss_run, last90_ratio được cả ba phương pháp hoặc đa số giữ lại. SFS và L1 loại bớt mean, total vì trùng thông tin với std, trong khi giữ những đặc trưng yếu khi đứng riêng (drop_count, fft_week) vì chúng bổ sung cho nhau.")
add("## 3.5. So sánh các bộ đặc trưng")
tab(3, C("bang_3_6"), "Cùng mô hình trên bốn bộ đặc trưng (tập kiểm định; LR: KTC 95%, MLP: TB ± ĐLC)", "buoc_dac_trung.run")
add("**Nhận xét.** Thêm 12 đặc trưng mới cải thiện cả hai mô hình so với 7 đặc trưng gốc. PCA làm hồi quy logistic kém đi so với bộ 19 đặc trưng vì phương sai lớn không đồng nghĩa với khả năng phân biệt; với MLP, PCA cho MAP tương đương (chênh lệch nằm trong độ lệch chuẩn) nhưng AUC thấp hơn. Bộ SFS gọn hơn nhưng kém bộ 19 đặc trưng ở cả hai mô hình về MAP, do SFS chọn theo AUC của mô hình tuyến tính. Khoảng tin cậy của MAP@100 rất rộng vì chỉ phụ thuộc vào 100 khách hàng đầu.")
fig(3, "hinh_3_7", "Đường cong học theo số mẫu huấn luyện", "buoc_dac_trung.run", 5.6)
c = A["curves"]
add(f"**Hiện tượng Hughes.** Mô hình 148 chiều có AUC {v(c['Logistic, 148 tuần'][0])} khi chỉ dùng 2% dữ liệu, thấp hơn nhiều so với mô hình 19 chiều ({v(c['Logistic, 19 đặc trưng'][0])}): số chiều cao cần nhiều mẫu hơn để ước lượng tin cậy. Logistic 19 đặc trưng bão hòa sớm (thiếu khớp), còn MLP tiếp tục cải thiện khi thêm dữ liệu.")

# ===================== CHƯƠNG 4 =====================
add("# CHƯƠNG 4. MÔ HÌNH TUYẾN TÍNH: TỐI ƯU GRADIENT DESCENT VÀ PERCEPTRON")
add("## 4.1. Hồi quy logistic với GD, SGD, mini-batch")
add(f"Mô hình dùng 19 đặc trưng chuẩn hóa, hàm mất mát (2.1) và gradient (2.2), cài đặt trong src/toi_uu_tuyen_tinh.py. Hệ số λ được chọn trên tập kiểm định trong năm giá trị, được λ = {sci(L['lam'])}.")
tab(4, C("bang_4_0"), "Chọn λ trên tập kiểm định", "buoc_tuyen_tinh.run")
tab(4, C("bang_4_1"), "Ba biến thể gradient descent", "toi_uu_tuyen_tinh.train")
fig(4, "hinh_4_1", "Hàm mất mát theo số epoch", "buoc_tuyen_tinh.run", 5.6)
add("Cả ba đường đều giảm và ổn định quanh J*. Tính theo epoch, SGD và mini-batch tiến nhanh hơn GD rất nhiều vì cập nhật hàng nghìn lần trong một lượt duyệt; đổi lại SGD còn dao động quanh nghiệm do nhiễu gradient. Mini-batch là lựa chọn cân bằng nhất về thời gian.")
add("## 4.2. Momentum, Nesterov và Adam")
tab(4, C("bang_4_2"), "Số lần cập nhật để đạt J ≤ J* + 0,002 (cùng khởi tạo w = 0, η = 0,1)", "buoc_tuyen_tinh.run")
fig(4, "hinh_4_2", "GD so với momentum, Nesterov và Adam", "buoc_tuyen_tinh.run", 5.6)
t42 = C("bang_4_2"); k = t42["Số cập nhật để J <= J*+0,002"].tolist()
add(f"Momentum đạt ngưỡng sau {k[1]} bước so với {k[0]} bước của GD. Với β = 0,9, bước hiệu dụng theo hướng gradient ổn định tăng tới khoảng 1/(1−β) = 10 lần, giúp đi nhanh theo các hướng phẳng. Nesterov ({k[2]} bước) nhỉnh hơn momentum nhờ nhìn trước nên giảm vọt quá. Adam ({k[3]} bước) nhanh nhất vì tự co giãn bước theo từng tọa độ, làm giảm ảnh hưởng của số điều kiện.")
add("## 4.3. Ảnh hưởng của tốc độ học và chuẩn hóa")
tab(4, C("bang_4_3"), "Kết quả 500 bước GD theo η, có và không chuẩn hóa", "buoc_tuyen_tinh.run")
fig(4, "hinh_4_3", "Hàm mất mát theo số bước với nhiều tốc độ học", "buoc_tuyen_tinh.run", 6.3)
cond = C("bang_4_4"); tab(4, cond, "Độ cong của hàm mất mát", "buoc_tuyen_tinh.run")
add(f"**Giải thích.** Với dữ liệu đã chuẩn hóa, Hessian tại nghiệm có L ≈ {v(cond.iloc[0]['Trị riêng lớn nhất L'],3)} và số điều kiện ≈ {v(cond.iloc[0]['Số điều kiện'],0)}. η quá nhỏ (0,001; 0,01) hội tụ chậm vì mỗi bước theo hướng cong nhỏ gần như không đáng kể; η = 0,1 đến 1 hội tụ tốt; η = 10 vượt ngưỡng 2/L ≈ {v(cond.iloc[0]['Ngưỡng 2/L'],2)} nên dao động; η = 100 phân kỳ. Không chuẩn hóa, số điều kiện tăng lên cỡ {cond.iloc[1]['Số điều kiện']}: ngưỡng ổn định chỉ cỡ {cond.iloc[1]['Ngưỡng 2/L']}, nên η phải cực nhỏ, khi đó các hướng phẳng hầu như không được cập nhật [3, chương 9]. Lưu ý gradient logistic bị chặn nên \"phân kỳ\" biểu hiện là J nhảy lên rất lớn và không giảm, không phải tràn số.")
add("## 4.4. Kiểm tra tính đúng")
add(f"Kiểm tra gradient bằng sai phân trung tâm trên 200 mẫu cho sai số tương đối {sci(L['grad_rel'])} (yêu cầu ≤ 10^−6^). So với LogisticRegression của scikit-learn cùng hệ số chính quy hóa C = 1/(λn), trọng số chênh tối đa {sci(L['w_maxdiff'])}.")
tab(4, C("bang_4_5"), "Đối chiếu chỉ số kiểm định với scikit-learn", "buoc_tuyen_tinh.run")
tab(4, C("bang_4_6").head(8), "Tám trọng số lớn nhất về trị tuyệt đối", "buoc_tuyen_tinh.run")
add("Trọng số của các đặc trưng tương quan cao (mean, median, total) cần đọc thận trọng: khi cộng tuyến, dấu và độ lớn từng hệ số có thể bù trừ lẫn nhau.")
add("## 4.5. Perceptron, Pocket và tính khả tách")
add(f"**Quy ước:** nhãn +1 = trộm điện, −1 = bình thường; x̃ = (x, 1); w̃~0~ = 0; mẫu có t·g ≤ 0 là sai (kể cả g = 0); duyệt theo thứ tự tập huấn luyện (đã xáo trộn theo SEED) hoặc xáo lại mỗi epoch; dừng khi một epoch không có cập nhật hoặc sau 20 epoch. Pocket cập nhật \"túi\" ngay sau mỗi lần sửa trọng số nếu số lỗi huấn luyện giảm.")
add(f"**Khả tách.** Bài toán LP khả thi t~i~(w^⊤^x~i~ + b) ≥ 1 trên toàn bộ tập huấn luyện được scipy.optimize.linprog (HiGHS) trả về trạng thái {P['lp_status']} (không khả thi). Vậy tập huấn luyện **không khả tách tuyến tính**, phù hợp với việc PLA không hội tụ sau 20 epoch ({num(P['updates'])} lần cập nhật).")
fig(4, "hinh_4_4", "Số lỗi huấn luyện theo epoch của PLA và Pocket", "perceptron.train", 5.6)
add(f"Số lỗi của PLA dao động (tỉ lệ từ {v(100*P['pla_min'],2)}% đến {v(100*P['pla_max'],2)}%), còn Pocket không tăng theo định nghĩa. Tuy nhiên lỗi tốt nhất của Pocket ({v(100*P['pocket_err'],2)}%) chỉ thấp hơn chút ít so với đoán tất cả bình thường ({v(100*P['baseline_err'],2)}%): với lớp mất cân bằng và chồng lấn, tối thiểu số lỗi 0–1 không phải mục tiêu phù hợp.")
tab(4, C("bang_4_7"), "PLA và Pocket qua 5 hạt giống thứ tự duyệt (TB ± ĐLC)", "buoc_perceptron.run")
add(f"**Thứ tự và chuẩn hóa.** PLA phụ thuộc mạnh vào thứ tự duyệt (độ lệch chuẩn AUC và MAP lớn) vì trọng số cuối chỉ là điểm dừng ngẫu nhiên trong quá trình dao động; Pocket ổn định hơn nhiều. Chuẩn hóa giúp Pocket đạt AUC và MAP cao hơn. **Bất biến theo η:** khi w̃~0~ = 0, so sánh η = 1 và η = 0,01 cho cos(w~1~, w~2~) = {v(P['cos'],6)}, tỉ số chuẩn = {v(P['ratio'],2)}, dự đoán trùng nhau trên toàn bộ {num(D['n'])} mẫu: η chỉ co giãn w̃, không đổi dấu của g.")
add("## 4.6. So sánh perceptron với logistic và MLP")
tab(4, C("bang_4_8"), "So sánh trên tập kiểm định", "buoc_dac_trung.run")
fig(4, "hinh_4_5", "Vùng quyết định trên hai thành phần chính đầu (Pocket: biên g = 0; MLP: các đường mức xác suất)", "buoc_dac_trung.run", 6.3)
B = A["boundary"]
add(f"**Giải thích.** J~P~ trong (2.4) bằng 0 với mọi mẫu đúng dù nằm sát biên, và không cho biết mức độ tin cậy; hồi quy logistic phạt cả mẫu đúng nhưng kém chắc chắn nên g = w^⊤^x + b dùng để xếp hạng tốt hơn. MLP tạo biên cong. Trên mặt phẳng PC, xác suất lớn nhất MLP gán là {v(B['mlp_max_p'],2)}, và AUC chỉ đạt {v(B['auc_mlp'])} (Pocket {v(B['auc_pocket'])}): hai chiều là không đủ. Giống bài toán XOR, khi vùng nghi vấn gồm nhiều cụm (vừa tiêu thụ rất biến động, vừa sụt về 0), một siêu phẳng không thể bao được mọi cụm, còn mạng có tầng ẩn thì có thể [1, tr. 115–146].")

# ===================== CHƯƠNG 5 =====================
add("# CHƯƠNG 5. MẠNG NEURAL NHIỀU LỚP")
add("## 5.1. Cài đặt và kiểm tra gradient")
add("Lớp MLP trong src/mang_noron.py cài đặt lan truyền thuận theo lô, lan truyền ngược (2.5)–(2.6), bốn bộ tối ưu (SGD, momentum, Nesterov, Adam), L2, dropout và dừng sớm theo AUC kiểm định. Đoạn lõi:")
add("""```python
delta = (out - y[:, None]) / len(y)                  # BP1
for l in range(L - 1, -1, -1):
    gW[l] = A[l].T @ delta + lam * W[l]              # BP4
    gb[l] = delta.sum(0)                             # BP3
    if l > 0:
        delta = (delta @ W[l].T) * fprime(Z[l - 1])  # BP2
```""")
tab(5, C("bang_5_1"), "Sai số tương đối của kiểm tra gradient theo từng ma trận tham số (20 mẫu)", "mang_noron.MLP.grad_check")
add(f"Sai số lớn nhất là {sci(M['grad_max'])}, đạt yêu cầu ≤ 10^−6^ trên cả ba kiến trúc.")
add("## 5.2. Kiến trúc, khởi tạo và hàm kích hoạt")
add("Mặc định: tầng ẩn 32–16, ReLU, khởi tạo He, λ = 10^−4^, momentum 0,9, η = 0,02, lô 128, tối đa 40 epoch, dừng sớm sau 8 epoch không cải thiện. Mỗi thí nghiệm chỉ thay đổi yếu tố đang xét. Các bảng đo trên tập kiểm định.")
tab(5, C("bang_5_2"), "Độ rộng và độ sâu", "buoc_mang_noron.run")
add("Mạng một tầng ẩn 32 nơ-ron cho MAP và AUC huấn luyện thấp nhất trong bốn cấu hình. Thêm tầng làm AUC huấn luyện và MAP tăng, còn AUC kiểm định gần như đứng yên. Mạng 128–64–32 dừng sớm rất nhanh, J kiểm định cao hơn và không tốt hơn mạng nhỏ: dung lượng lớn không giúp ích khi đầu vào chỉ có 19 chiều.")
tab(5, C("bang_5_3"), "Khởi tạo trọng số", "buoc_mang_noron.run")
add(f"**Hiện tượng đối xứng.** Khi khởi tạo toàn 0 hoặc hằng số, mọi nơ-ron trong một tầng nhận cùng đầu vào và cùng gradient nên mãi giống nhau (độ lệch giữa các cột của W^(1)^ bằng {v(M['const_W1_col_std'],1)}). Với toàn 0 và ReLU, gradient trọng số bằng 0 nên mạng chỉ học được hệ số tự do ở tầng ra và dự đoán hằng số (AUC = 0,5). Xavier và He phá vỡ đối xứng nên huấn luyện được.")
tab(5, C("bang_5_4"), "Hàm kích hoạt và độ sâu", "buoc_mang_noron.run")
fig(5, "hinh_5_1", "Chuẩn gradient theo tầng: sigmoid so với ReLU, 5 tầng ẩn", "buoc_mang_noron.run", 5.6)
add("**Bão hòa và triệt tiêu gradient.** σ′(z) ≤ 0,25, mỗi tầng sigmoid nhân thêm một thừa số nhỏ vào δ theo BP2, nên gradient ở các tầng gần đầu vào nhỏ đi nhiều bậc (Hình 5.1) và mạng 5 tầng sigmoid học rất kém. ReLU có đạo hàm bằng 1 ở miền dương nên giữ được gradient. tanh có đạo hàm cực đại 1 và đầu ra tâm 0 nên tốt hơn sigmoid rõ rệt.")
add("## 5.3. Bộ tối ưu và chính quy hóa")
tab(5, C("bang_5_5"), "Bộ tối ưu (40 epoch, không dừng sớm)", "buoc_mang_noron.run")
fig(5, "hinh_5_2", "Mất mát huấn luyện theo bộ tối ưu", "buoc_mang_noron.run", 5.6)
add("SGD thuần giảm chậm nhất và còn thiếu khớp sau 40 epoch. Momentum, Nesterov và Adam đạt J huấn luyện gần nhau; Nesterov cho MAP kiểm định cao nhất, Adam thấp hơn momentum. Vì J và AUC gần như bằng nhau mà MAP chênh nhiều, thứ hạng các bộ tối ưu theo MAP cần được đọc thận trọng.")
tab(5, C("bang_5_6"), "Chính quy hóa (kiến trúc 64–32)", "buoc_mang_noron.run")
fig(5, "hinh_5_3", "Đường cong huấn luyện – kiểm định", "buoc_mang_noron.run")
add("Không chính quy hóa và không dừng sớm, J huấn luyện tiếp tục giảm trong khi J kiểm định đi ngang rồi tăng: dấu hiệu **quá khớp**. λ = 10^−2^ làm mạng **thiếu khớp**. λ = 10^−3^ cho MAP cao nhất trong nhóm 64–32; dropout thu hẹp khoảng cách huấn luyện – kiểm định ở mức MAP tương đương λ = 10^−4^.")
cfg = M["best_cfg"]
add(f"**Cấu hình được chọn** theo (MAP@100+MAP@200)/2 trên kiểm định: \"{M['best_name']}\" (ẩn {'–'.join(map(str,cfg['hidden']))}, ReLU, He, Nesterov, λ = 10^−4^, {M['best_epoch']} epoch). Cùng thiết lập này, momentum thường cho MAP@100 thấp hơn đáng kể, cho thấy phần đầu danh sách nhạy với chi tiết tối ưu; MAP kiểm định của cấu hình được chọn vì thế có thể lạc quan.")
add("## 5.4. Đầu vào đặc trưng tổng hợp so với chuỗi tiêu thụ")
tab(5, C("bang_5_7"), "MLP với ba dạng đầu vào (tiền xử lý A cho chuỗi)", "buoc_mang_noron.run")
add("Đặc trưng tổng hợp tốt nhất trên cả AUC, MAP@100 và MAP@200 kiểm định, với chỉ vài nghìn tham số trở xuống. Chuỗi tuần và chuỗi ngày (1.035 chiều, hơn 68.000 tham số) có khoảng cách AUC huấn luyện – kiểm định khoảng 0,10–0,12, tức quá khớp rõ hơn; chuỗi ngày còn chịu nhiễu từ giá trị thiếu đã nội suy.")
add("## 5.5. Đối chứng với scikit-learn")
tab(5, C("bang_5_8"), "Cùng kiến trúc và siêu tham số với MLPClassifier", "buoc_mang_noron.run")
add("Chênh lệch MAP và AUC đều nhỏ. Phần còn lại đến từ khác biệt về phân phối khởi tạo, thứ tự xáo mini-batch, và cách MLPClassifier chia hệ số L2 theo lô (đã quy đổi alpha = λ·128). Precision@100 chênh vài điểm phần trăm tương ứng vài khách hàng ở biên top 100.")

# ===================== CHƯƠNG 6 =====================
add("# CHƯƠNG 6. ĐÁNH GIÁ TỔNG HỢP VÀ YÊU CẦU RIÊNG CỦA ĐỀ")
add("## 6.1. R1 – Tiền xử lý theo bài báo gốc và phương án thay thế")
add("Bài báo [9] (phần tiền xử lý dữ liệu, công thức (1)–(3)) thực hiện ba bước. Nội suy giá trị thiếu:")
add(r"$$f(x_i)=\begin{cases}\frac{x_{i-1}+x_{i+1}}{2}, & x_i\in NaN,\ x_{i-1},x_{i+1}\notin NaN\\ 0, & x_i\in NaN,\ x_{i-1}\ \text{hoặc}\ x_{i+1}\in NaN\\ x_i, & x_i\notin NaN\end{cases}\qquad (6.1)$$")
add("Xử lý ngoại lai theo quy tắc kinh nghiệm \"ba sigma\" (công thức thực tế của bài báo dùng ngưỡng hai độ lệch chuẩn):")
add(r"$$f(x_i)=\begin{cases}avg(x)+2\,std(x), & x_i>avg(x)+2\,std(x)\\ x_i, & \text{ngược lại}\end{cases}\qquad (6.2)$$")
add(r"$$f(x_i)=\frac{x_i-\min(x)}{\max(x)-\min(x)}\qquad (6.3)$$")
add("Phương án A áp dụng (6.1)–(6.3). Phương án B điền 0, chặn và min-max tương tự, rồi nối thêm chỉ báo thiếu (tỉ lệ ngày thiếu trong từng tuần). Cả hai dùng trung bình tuần; B có 296 chiều.")
tab(6, C("bang_6_1"), "Hai cách tiền xử lý trên cùng mô hình (tập kiểm định)", "buoc_dac_trung.run; chuan_bi_du_lieu.py")
add("Phương án B làm AUC tăng ở cả hai mô hình và làm MLP tốt hơn rõ trên cả MAP@100, MAP@200; với logistic, MAP gần như không đổi. Như vậy **vị trí thiếu dữ liệu** chứa thông tin giúp nhận ra các trường hợp ở đầu danh sách, mà nội suy và điền 0 của phương án A đã xóa mất.")
add("Thống kê thiếu theo khách hàng và theo nhãn (tập huấn luyện):")
tab(6, miss_tab, "Tỉ lệ trộm điện theo mức thiếu dữ liệu", "buoc_chuan_bi.run")
tab(6, C("bang_6_6"), "Vai trò của ba đặc trưng thiếu dữ liệu (tập kiểm định)", "buoc_dac_trung.run")
add("## 6.2. R2 – Đánh giá theo ngân sách kiểm tra trên tập kiểm tra")
add(f"Tập kiểm tra có {num(E['n_test'])} khách hàng, {E['theft_test']} trộm điện ({v(100*E['base'],2)}%). Chọn ngẫu nhiên N người thì kỳ vọng phát hiện {v(E['base'],4)}·N trường hợp.")
fig(6, "hinh_6_1", "Precision@N theo N của mọi mô hình (tập kiểm tra)", "buoc_danh_gia_cuoi.run", 6.3)
show = ["MLP (tuần + chỉ báo thiếu, B)", "MLP (19 đặc trưng)", "MLP (chuỗi tuần, tiền xử lý A)", "LR (19 đặc trưng)", "Pocket", "PCA SPE"]
rows = [[m] + [f"{r2(N,'Phát hiện',m)} ({r2(N,'Precision@N',m)} / {r2(N,'Recall@N',m)})" for N in (100, 200, 500, 1000)] for m in show]
rows.append(["Ngẫu nhiên (kỳ vọng)"] + [f"{E['base']*N:.0f} ({E['base']:.3f} / {N/E['n_test']:.3f})" for N in (100, 200, 500, 1000)])
tab(6, pd.DataFrame(rows, columns=["Mô hình", "N=100", "N=200", "N=500", "N=1000"]), "Số phát hiện (Precision / Recall) theo ngân sách", "buoc_danh_gia_cuoi.run; bang_6_7.csv")
add(f"**Diễn giải.** Nếu đoàn kiểm tra chỉ đến được 100 khách hàng theo danh sách của mô hình được chọn ({best}), họ phát hiện **{r2(100)} trường hợp**, so với khoảng {E['base']*100:.0f} nếu chọn ngẫu nhiên. Với 200 lượt là {r2(200)}, 500 lượt là {r2(500)}, 1.000 lượt là {r2(1000)} trường hợp. Hiệu quả mỗi lượt giảm dần khi N tăng nên nên đặt ngân sách theo chi phí biên.")
add("## 6.3. R3 – Tính chu kỳ tuần")
fig(6, "hinh_6_2", "Bản đồ nhiệt tuần × thứ: 3 khách hàng bình thường (trên) và 3 trộm điện (dưới)", "buoc_chuan_bi.run", 6.3)
add("Sáu khách hàng được chọn ngẫu nhiên theo SEED trong số người thiếu dưới 5% dữ liệu; ma trận chỉ gồm các tuần đầy đủ từ Thứ Hai đến Chủ Nhật. Sáu ví dụ chỉ để minh họa, kết luận dựa trên thống kê toàn tập huấn luyện.")
tab(6, r35[["Đặc trưng chu kỳ", "TB bình thường", "TB trộm", "Fisher", "p hai phía", "AUC hiệu ứng"]], "Kiểm định đặc trưng chu kỳ (Mann–Whitney; AUC hiệu ứng = P(trộm > bình thường))", "buoc_chuan_bi.run")
add("**Kết luận về giả thuyết \"khách hàng trộm điện có tính chu kỳ tuần yếu hơn\".** Bằng chứng **trái chiều**. Tỉ trọng phổ FFT tại chu kỳ 7 ngày và ACF trễ 7 sau khử xu hướng thấp hơn ở nhóm trộm điện (p rất nhỏ), ủng hộ giả thuyết. Ngược lại, tự tương quan trễ 7 tính trực tiếp và tương quan giữa các thứ lại **cao hơn** ở nhóm trộm điện. Hai đại lượng sau bị chi phối bởi thay đổi mức tiêu thụ dài hạn (mùa vụ, sụt giảm kéo dài làm mọi độ trễ đều tương quan cao), không phải bởi chu kỳ tuần thuần túy. Mọi Fisher chỉ khoảng 0,1 trở xuống và AUC hiệu ứng lệch khỏi 0,5 không quá 0,14: với cỡ mẫu lớn, p nhỏ không có nghĩa là khác biệt đủ mạnh để dùng riêng. Ngoài ra ACF khử xu hướng gần 0 hoặc âm ở cả hai lớp, cho thấy chu kỳ tuần của dữ liệu này nói chung yếu.")
add("## 6.4. R4 – Phát hiện không giám sát và can thiệp mô phỏng")
add(f"PCA được học trên chuỗi tuần của **khách hàng bình thường trong tập huấn luyện** (k = {E['pca_k_normal']}, 90% phương sai); điểm bất thường là T² hoặc SPE.")
tab(6, C("bang_6_8"), "Không giám sát so với có giám sát (tập kiểm tra)", "buoc_danh_gia_cuoi.run")
add("PCA kém xa các mô hình có giám sát. \"Bất thường so với đa số\" không đồng nghĩa với trộm điện: nhà nghỉ dưỡng, cơ sở mới mở hay đổi thiết bị cũng bất thường, còn người trộm điện lâu dài có thể có đường tiêu thụ rất ổn định.")
add("Tiếp theo, lấy 500 khách hàng bình thường của tập kiểm tra và tiêm ba kiểu can thiệp theo [10], điều chỉnh cho dữ liệu ngày: (1) nhân hằng số α ~ U(0,1; 0,8) từ một ngày ngẫu nhiên; (2) nhân hệ số β~t~ ~ U(0,1; 0,8) theo từng ngày; (3) báo 0 trong một đoạn 30–180 ngày liên tiếp. Ngưỡng cảnh báo là phân vị 95% điểm số trên tập kiểm định (cảnh báo 5% khách hàng).")
sel_m = ["MLP (tuần + chỉ báo thiếu, B)", "MLP (19 đặc trưng)", "MLP (chuỗi tuần, tiền xử lý A)", "LR (19 đặc trưng)", "Pocket", "PLA", "PCA T²", "PCA SPE"]
t69 = C("bang_6_9"); tab(6, t69.set_index("Mô hình").loc[sel_m].reset_index(), "Tỉ lệ (%) bị cảnh báo theo kiểu can thiệp × mô hình", "buoc_danh_gia_cuoi.inject")
add(f"**Nhận xét.** Cột \"Trước khi tiêm\" là tỉ lệ báo động vốn có của 500 người này; chỉ phần **tăng thêm** mới là khả năng phát hiện. Ở kiểu 1 và 2, các mô hình có giám sát hầu như không tăng, nhiều mô hình còn giảm; ở kiểu 3 chỉ tăng nhẹ vài điểm phần trăm. Lý do là chúng học từ nhãn thực rằng dấu hiệu nghi vấn gắn với tiêu thụ lớn và biến động mạnh, nên khi tiêu thụ bị co lại thì điểm giảm. T² nhận ra một phần kiểu 3 ({v(cell(t69,'Mô hình','PCA T²','3. Báo 0 một đoạn'),1)}% so với {v(cell(t69,'Mô hình','PCA T²','Trước khi tiêm'),1)}% trước khi tiêm) và tăng rất ít ở kiểu 1; SPE tăng nhẹ ở kiểu 3. Kiểu 2 hầu như bị bỏ sót: min-max theo khách hàng loại bỏ hệ số co giãn chung, trung bình tuần làm trơn nhiễu ngẫu nhiên. Kết luận: cần bổ sung luật hoặc mô hình so sánh khách hàng **với chính quá khứ của họ**.")
add("## 6.5. Bảng tổng hợp trên tập kiểm tra")
tab(6, t62.drop(columns=["Tiêu chí chọn (val)"]).assign(**{"Val": t62["Tiêu chí chọn (val)"]}), "Mọi mô hình trên tập kiểm tra (giá trị [KTC 95% bootstrap 1.000 lần])", "buoc_danh_gia_cuoi.run; danh_gia.bootstrap")
add(f"Mô hình được chọn **trước khi** xem tập kiểm tra, theo tiêu chí kiểm định cao nhất, là {best}. Trên tập kiểm tra, nó đạt MAP@100 = {bt['MAP@100'].replace('.',',')}, cũng là giá trị cao nhất bảng. Hai mô hình cơ sở \"ngẫu nhiên\" và \"đoán lớp đông nhất\" có AUC quanh 0,5. MAP@100 của mô hình ngẫu nhiên có thể cao hơn tỉ lệ nền do phương sai lớn khi ít trường hợp đúng, nên khi so \"gấp bao nhiêu lần ngẫu nhiên\" nhóm dùng Precision.")
tab(6, C("bang_6_3"), "Bootstrap ghép cặp giữa các mô hình", "buoc_danh_gia_cuoi.run")
pv = C("bang_6_3"); p1 = pv.iloc[0]["p (hai phía)"].replace(".", ",")
add(f"Hai mô hình tốt nhất theo kiểm định ({best} và {E['second']}) **khác nhau có ý nghĩa thống kê** trên cả ba chỉ số (MAP@100: p = {p1}), dù tiêu chí kiểm định của chúng gần bằng nhau. MLP dùng 19 đặc trưng hơn hồi quy logistic có ý nghĩa ở AUC nhưng **chưa có ý nghĩa** ở MAP@100 và MAP@200. p hai phía được ước lượng từ tỉ lệ mẫu bootstrap có chênh lệch trái dấu; các kiểm định không hiệu chỉnh cho so sánh nhiều lần.")
add("## 6.6. Phân tích lỗi")
tab(6, C("bang_6_10"), "20 trường hợp sai tiêu biểu của mô hình được chọn (mã khách hàng rút gọn)", "buoc_danh_gia_cuoi.run")
tab(6, C("bang_6_11"), "Phân nhóm lỗi trên diện rộng", "buoc_danh_gia_cuoi.run")
fig(6, "hinh_6_3", "Đường tiêu thụ của các ca báo nhầm đứng đầu và bỏ sót xếp thấp nhất", "buoc_danh_gia_cuoi.run", 6.3)
t611 = C("bang_6_11")
def share(a, b_): q = t611[(t611["Tập lỗi"] == a) & (t611["Nhóm nguyên nhân"] == b_)]; return v(q.iloc[0]["Tỉ lệ (%)"], 1) if len(q) else "0"
add(f"**Nhóm nguyên nhân** (gán bằng luật đơn giản trên đặc trưng, mang tính gợi ý). (1) *Thiếu dữ liệu nhiều*: chiếm {share('Trộm điện ngoài top 1000','Thiếu dữ liệu nhiều')}% số ca trộm nằm ngoài top 1.000, và cũng xuất hiện trong các ca báo nhầm đứng đầu. (2) *Không có dấu hiệu sụt giảm*: {share('Trộm điện ngoài top 1000','Không có dấu hiệu sụt giảm')}% ca bỏ sót ngoài top 1.000 có nửa sau không thấp hơn nửa đầu; có thể họ đã vi phạm từ trước khi có dữ liệu hoặc chỉ lấy một phần nhỏ. (3) *Nhiều ngày bằng 0*: nhà đi vắng và trộm điện để lại dấu vết giống nhau. (4) *Biến động lớn hợp pháp*: {share('Bình thường trong top 200','Khác (biến động/mức tiêu thụ)')}% ca báo nhầm trong top 200 thuộc nhóm khác, thường là tiêu thụ tăng mạnh hoặc thay đổi thất thường.")
add("## 6.7. Hạn chế, khuyến nghị triển khai và giám sát")
add(f"**Hạn chế.** Nhãn không cho biết thời điểm trộm; nhãn 0 có thể gồm người trộm chưa bị phát hiện. Tính toán dùng một lần chia với một hạt giống; khoảng tin cậy bootstrap chỉ phản ánh độ bất định do lấy mẫu tập kiểm tra. MAP kiểm định của MLP 19 đặc trưng cao hơn nhiều so với MAP kiểm tra, dấu hiệu lạc quan do chọn nhiều cấu hình trên cùng tập kiểm định. Dữ liệu từ một công ty điện lực, giai đoạn 2014–2016.")
add(f"**Khuyến nghị.** Dùng điểm mô hình để **xếp thứ tự kiểm tra**, không dùng để kết luận vi phạm; mỗi đợt nên dành một phần nhỏ lượt kiểm tra chọn ngẫu nhiên để có nhãn không chệch. Giám sát hằng tháng: tỉ lệ thiếu dữ liệu theo khu vực, chỉ số ổn định phân bố PSI của điểm số (giữa huấn luyện và kiểm tra hiện là {v(E['psi'],4)}; cảnh báo khi trên 0,2 theo ngưỡng kinh nghiệm), và Precision thực tế của các lượt kiểm tra. Huấn luyện lại định kỳ (ví dụ mỗi quý) khi có kết quả kiểm tra mới. Vì mô hình dựa vào mẫu hình thiếu dữ liệu, mỗi khi hệ thống thu thập thay đổi phải đánh giá lại.")

# ===================== KẾT LUẬN =====================
add("# KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN")
a100, a200 = r2(100), r2(200)
m19 = t62[t62["Mô hình"] == "MLP (19 đặc trưng)"].iloc[0]
add(f"""**(1) Ngân sách 100 và 200 khách hàng.** Mô hình tốt nhất (chọn theo kiểm định: {best}) phát hiện đúng **{a100}/100** và **{a200}/200** trường hợp trên tập kiểm tra, gấp khoảng {v(r2(100,'Gấp ngẫu nhiên'),1)} và {v(r2(200,'Gấp ngẫu nhiên'),1)} lần chọn ngẫu nhiên.

**(2) Đặc trưng tổng hợp hay chuỗi thô?** Tùy cách tiền xử lý. Với tiền xử lý A, đặc trưng tổng hợp tốt hơn chuỗi trên kiểm định; trên kiểm tra chúng có AUC cao hơn, còn MAP@100 tương đương. Khi chuỗi tuần giữ thêm chỉ báo thiếu (B), MLP trên chuỗi đạt tiêu chí kiểm định ngang đặc trưng tổng hợp và **tốt hơn có ý nghĩa** trên tập kiểm tra.

**(3) Tỉ lệ ngày thiếu có phải đặc trưng mạnh?** Không. Fisher của miss_ratio chỉ {v(f31[f31['Đặc trưng']=='miss_ratio'].iloc[0]['Fisher sau biến đổi'],3)}, logistic chỉ dùng ba đặc trưng thiếu có AUC khoảng 0,59, và bỏ ba đặc trưng này không làm MLP kém đi về MAP (Bảng 6.3). Tuy nhiên **mẫu hình thiếu theo từng tuần** lại nâng kết quả rõ rệt. Vì tỉ lệ thiếu biến động theo đợt thu thập (Hình 1.2), nhóm cho rằng đây nhiều khả năng là **dấu vết của quy trình thu thập và gán nhãn** hơn là hành vi trộm điện; dữ liệu hiện có không đủ để khẳng định.

**(4) PCA nhận ra kiểu can thiệp nào?** T² nhận được một phần kiểu báo 0 theo đoạn, rất yếu với kiểu nhân hằng số, bỏ sót kiểu hệ số ngẫu nhiên theo ngày; SPE chỉ tăng nhẹ ở kiểu báo 0.

**Hướng phát triển.** Đặc trưng so sánh với chính quá khứ và với nhóm khách hàng tương đồng; đánh giá lặp nhiều hạt giống; xử lý mất cân bằng bằng trọng số lớp hoặc hàm mất mát xếp hạng; mạng tích chập hai chiều theo tuần như [9]; thu thập thêm thời điểm vi phạm.""")

# ===================== TLTK + PHỤ LỤC =====================
add("# TÀI LIỆU THAM KHẢO")
for s in ["\\[1\\] Đinh Mạnh Tường, *Học máy: các kỹ thuật cơ bản và hiện đại*. Hà Nội: NXB Đại học Quốc gia Hà Nội, 2015.",
          "\\[2\\] K. Fukunaga, *Introduction to Statistical Pattern Recognition*, 2nd ed. Academic Press, 1990.",
          "\\[3\\] S. Boyd and L. Vandenberghe, *Convex Optimization*. Cambridge University Press, 2004.",
          "\\[9\\] Z. Zheng, Y. Yang, X. Niu, H.-N. Dai, and Y. Zhou, \"Wide and deep convolutional neural networks for electricity-theft detection to secure smart grids,\" *IEEE Trans. Ind. Informat.*, vol. 14, no. 4, pp. 1606–1615, 2018, doi: 10.1109/TII.2017.2785963.",
          "\\[10\\] P. Jokar, N. Arianpoo, and V. C. M. Leung, \"Electricity theft detection in AMI using customers' consumption patterns,\" *IEEE Trans. Smart Grid*, vol. 7, no. 1, pp. 216–226, 2016."]:
    add(s)
add("*Số hiệu tài liệu giữ theo danh mục của đề bài.*")
add("# PHỤ LỤC A. TÍNH TAY ĐỐI CHIẾU VỚI MÃ")
f4 = lambda x: f"{x:.4f}".replace(".", ",")
vec = lambda a: "(" + "; ".join(f4(x) for x in a) + ")"
X = H["X"]; gd = H["gd"]
add(f"Chọn mẫu đúng đoạn mã của đề với SEED = {D['seed']}; hai đặc trưng Fisher lớn nhất là **{H['features'][0]}** và **{H['features'][1]}** (sau biến đổi log, chặn phân vị và z-score khớp trên tập huấn luyện). Thứ tự duyệt +, −, +, −, +, −. Mã đối chiếu: src/tinh_tay.py (python chay_tat_ca.py --stage hand).")
tab("A", pd.DataFrame([[i + 1, H["idx"][i], f4(X[i][0]), f4(X[i][1]), int(H["y"][i]), 1 if H["y"][i] else -1] for i in range(6)], columns=["Mẫu", "Chỉ số trong y_train", "x1", "x2", "y", "t"]), "Sáu mẫu tính tay", "tinh_tay.run")
add("## A.1. Một bước GD theo lô (B7.1a)")
add("Với w̃^(0)^ = 0: z~i~ = 0 nên ŷ~i~ = σ(0) = 0,5 cho cả 6 mẫu. J = −(1/6)·6·ln 0,5 = ln 2 = " + f4(gd["J"]) + ".")
add("Sai số e = ŷ − y = (−0,5; 0,5; −0,5; 0,5; −0,5; 0,5). Gradient:")
add("; ".join([f"∂J/∂w~{j+1}~ = (1/6)[" + " ".join(("−" if H['y'][i] else "+") + f"0,5·({f4(X[i][j])})" for i in range(6)) + f"] = {f4(gd['grad'][j])}" for j in range(2)]) + f"; ∂J/∂b = (1/6)(3·0,5 − 3·0,5) = {f4(abs(gd['grad'][2]))}.")
add(f"Cập nhật w̃^(1)^ = 0 − 0,1·∇J = {vec(gd['w1'])}. Khi đó z = w^⊤^x + b lần lượt {vec(gd['z1'])}, ŷ = {vec(gd['yhat1'])}, J = −(1/6)Σ[y ln ŷ + (1−y) ln(1−ŷ)] = **{f4(gd['J1'])}** (giảm từ {f4(gd['J'])}). Sai khác với hàm toi_uu_tuyen_tinh.train: {gd['diff']:.1e}.")
add("## A.2. Một epoch PLA (B7.1b)")
tab("A", pd.DataFrame([[s["i"], s["y"], f4(s["g"]), f4(s["yg"]), "Có" if s["upd"] else "Không", vec(s["w"])] for s in H["pla"]], columns=["Bước", "t", "g = w·x̃", "t·g", "Cập nhật", "w̃ sau bước"]), "Một epoch PLA, w̃0 = 0, η = 1", "tinh_tay.run")
add(f"Khi cập nhật: w̃ ← w̃ + t·x̃ với x̃ = (x~1~, x~2~, 1). Sai khác với perceptron.train: {H['pla_diff']:.1e}.")
m = H["mlp"]
add("## A.3. Lan truyền thuận và ngược mạng 2–2–1 (B7.2)")
add(f"""Mẫu 1: x = {vec(m['x'])}, y = {int(m['y'])}.

- z^(1)^~1~ = 0,2·({f4(m['x'][0])}) − 0,3·({f4(m['x'][1])}) = {f4(m['z1'][0])}; z^(1)^~2~ = 0,4·({f4(m['x'][0])}) + 0,1·({f4(m['x'][1])}) = {f4(m['z1'][1])}.
- a^(1)^ = σ(z^(1)^) = {vec(m['a1'])}; z^(2)^ = 0,5·{f4(m['a1'][0])} − 0,6·{f4(m['a1'][1])} = {f4(m['z2'])}; ŷ = {f4(m['yhat'])}; J = −ln ŷ = {f4(m['J'])}.
- δ^(2)^ = ŷ − y = {f4(m['d2'])}.
- δ^(1)^~j~ = w^(2)^~j~·δ^(2)^·a~j~(1−a~j~): δ^(1)^ = {vec(m['d1'])}.
- ∂J/∂W^(1)^ = δ^(1)^x^⊤^: hàng 1 = {vec(m['gW1'][0])}, hàng 2 = {vec(m['gW1'][1])}; ∂J/∂b^(1)^ = δ^(1)^.
- ∂J/∂w^(2)^ = δ^(2)^a^(1)^ = {vec(m['gw2'])}; ∂J/∂b^(2)^ = δ^(2)^.
- Cập nhật η = 0,5: W^(1)^ hàng 1 = {vec(m['W1'][0])}, hàng 2 = {vec(m['W1'][1])}; b^(1)^ = {vec(m['b1'])}; w^(2)^ = {vec(m['w2'])}; b^(2)^ = {f4(m['b2'])}.
- J sau cập nhật = **{f4(m['J1'])}**.

**Kiểm chứng sai phân** (ε = 10^−5^) cho ∂J/∂W^(1)^~11~: số trị {m['num']:.8f}, giải tích {m['ana']:.8f}. Sai khác với mang_noron.MLP.backward: {m['diff']:.1e}.""")
p, l = H["pca"], H["lda"]
add("## A.4. PCA và LDA trên 6 mẫu (B7.3)")
add(f"""Trung bình x̄ = {vec(p['mean'])}. Ma trận hiệp phương sai (chia n − 1 = 5): S = [{f4(p['S'][0][0])}, {f4(p['S'][0][1])}; {f4(p['S'][1][0])}, {f4(p['S'][1][1])}].

Phương trình đặc trưng λ² − tr(S)λ + det(S) = 0 với tr = {f4(p['trace'])}, det = {f4(p['det'])}, cho λ~1~ = {f4(p['lam'][0])}, λ~2~ = {f4(p['lam'][1])}. Véc tơ riêng từ (S − λI)v = 0, chuẩn hóa và chọn dấu: v~1~ = ({f4(p['V'][0][0])}; {f4(p['V'][1][0])}), v~2~ = ({f4(p['V'][0][1])}; {f4(p['V'][1][1])}). Tỉ lệ phương sai: {vec(p['ratio'])}. Tọa độ chiếu mẫu 1: (x~1~ − x̄)^⊤^V = {vec(p['proj'])}. Sai khác với dac_trung.PCA: {p['diff']:.1e}.

LDA: m~+~ = {vec(l['mp'])}, m~−~ = {vec(l['mn'])}; S~W~ = [{f4(l['SW'][0][0])}, {f4(l['SW'][0][1])}; {f4(l['SW'][1][0])}, {f4(l['SW'][1][1])}], det = {f4(l['detw'])} nên {'suy biến, đã cộng 10^−3^·I' if l['singular'] else 'không suy biến'}. S~W~^−1^ = [{f4(l['inv'][0][0])}, {f4(l['inv'][0][1])}; {f4(l['inv'][1][0])}, {f4(l['inv'][1][1])}]; w = S~W~^−1^(m~+~ − m~−~) = {vec(l['w'])}; chuẩn hóa ‖w‖ = 1: {vec(l['wn'])}. Giá trị chiếu 6 mẫu: {vec(l['proj'])}. Sai khác với dac_trung.lda: {l['diff']:.1e}.""")
add("## A.5. Đoạn mã đối chiếu và kết quả in ra")
add("""```python
wc, _ = ol.train(X, y01, eta=.1, lam=0, n_updates=1)      # A.1
print(np.abs(wc - w1).max())
print(np.abs(pc.train(X, t, epochs=1)["w"] - w).max())    # A.2
gW, gb = m.backward(x[None, :], np.array([yy]))           # A.3
print(np.abs(gW[0].T - gW1).max(), np.abs(gW[1][:, 0] - gw2).max())
print(np.abs(ft.PCA().fit(X).lam - lam).max())            # A.4
print(np.abs(ft.lda(X, y01, ridge=0)[1] - wn).max())
```""")
add(f"Kết quả sai khác lớn nhất: A.1 = {gd['diff']:.1e}; A.2 = {H['pla_diff']:.1e}; A.3 = {m['diff']:.1e}; PCA = {p['diff']:.1e}; LDA = {l['diff']:.1e}. Tất cả nhỏ hơn 10^−4^.")
add("# PHỤ LỤC B. BẢNG PHÂN CÔNG VÀ TỈ LỆ ĐÓNG GÓP")
add("| STT | Họ và tên | Mã SV | Nhiệm vụ chính (mục báo cáo, tệp mã) | Đóng góp (%) | Ký tên |\n|--|------|------|------------------|----|---|\n"
    "| 1 | Nguyễn Văn Phan | 23810310309 | B1, B6, R1, R3, B7.3; Chương 1, 3; chuan\\_bi\\_du\\_lieu.py, dac\\_trung.py | 34 | |\n"
    "| 2 | Dương Văn Long | 23810310437 | B3, B4, R4, B7.1, B10; Chương 4; toi\\_uu\\_tuyen\\_tinh.py, perceptron.py, chay\\_tat\\_ca.py, README | 33 | |\n"
    "| 3 | Lê Đình Hoàng | 23810310289 | B5, B9, R2, B7.2; Chương 5, 6, Phụ lục D; mang\\_noron.py, danh\\_gia.py | 33 | |\n"
    "| Tổng | | | | 100 | |")
add("Chương 2, phần Kết luận và slide do cả nhóm cùng thực hiện.")
add("# PHỤ LỤC C. KHAI BÁO SỬ DỤNG CÔNG CỤ AI")
add("""| STT | Công cụ (tên, phiên bản) | Mục đích sử dụng | Phần báo cáo / tệp mã | Nội dung yêu cầu chính | Người dùng |
|--|-----|--------|------|------|----|
| 1 | Claude Sonnet 5.6 (Anthropic) | Viết mã nguồn và chạy thực nghiệm | src/, chay_tat_ca.py, data/tai_du_lieu.py | Thực hiện đầy đủ đề 4 theo đề bài | |
| 2 | Claude Sonnet 5.6 (Anthropic) | Soạn bản nháp báo cáo, phân tích kết quả, phụ lục tính tay | Toàn bộ báo cáo, report/tao_bao_cao.py | Viết báo cáo đầy đủ, chi tiết | |
| 3 | Claude Sonnet 5.6 (Anthropic) | Soạn slide và README | Slide, README.md | Chuẩn bị hồ sơ nộp | |""")
add("*Nhóm cam kết nội dung khai báo trên là trung thực; mọi thành viên hiểu và giải thích được toàn bộ báo cáo và mã nguồn nộp kèm.*")
add("# PHỤ LỤC D. HƯỚNG DẪN CHẠY MÃ VÀ BẢNG TRUY VẾT")
add(f"Cài đặt: pip install -r requirements.txt; tải dữ liệu: python data/tai_du_lieu.py; chạy lại toàn bộ: python chay_tat_ca.py --seed {D['seed']}; dựng lại báo cáo: python report/tao_bao_cao.py. Thời gian chạy thực nghiệm khoảng 6–8 phút trên một lõi CPU.")
add("| Hình / Bảng | Tệp kết quả | Hàm sinh |\n|---|-----------|------|\n" + "".join(f"| {a} | {b.replace('results/', '')} | {c_.replace('_', chr(92) + '_')} |\n" for a, b, c_ in trace))

(OUT / "body.md").write_text("".join(md))
subprocess.run(["python", str(OUT / "dinh_dang.py")], check=True)
