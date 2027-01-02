const P = require('pptxgenjs'); const fs = require('fs'); const path = require('path');
const R = path.join(__dirname, '..', 'results'); const F = n => path.join(R, 'figures', n + '.png');
const p = new P(); p.layout = 'LAYOUT_WIDE';
const NAVY = '12355B', RED = 'C44E52';
function slide(title) {
  const s = p.addSlide(); s.background = { color: 'FFFFFF' };
  s.addShape(p.shapes.RECTANGLE, { x: 0, y: 0, w: 13.33, h: 0.14, fill: { color: NAVY }, line: { color: NAVY } });
  s.addText(title, { x: 0.5, y: 0.35, w: 12.3, h: 0.8, fontSize: 28, bold: true, color: NAVY, margin: 0, isTextBox: true }); return s;
}
function bullets(s, items, x = 0.5, y = 1.4, w = 12.3, h = 5.6, size = 20) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })), { x, y, w, h, fontSize: size, color: '222222', valign: 'top', paraSpaceAfter: 12, margin: 0, isTextBox: true });
}
function img(s, name, x, y, w, h) {
  const b = fs.readFileSync(F(name)); const r = b.readUInt32BE(16) / b.readUInt32BE(20);
  let W = w, H = w / r; if (H > h) { H = h; W = h * r; }
  s.addImage({ path: F(name), x: x + (w - W) / 2, y: y + (h - H) / 2, w: W, h: H });
}
function table(s, rows, y, colW, size = 16) {
  s.addTable(rows.map((r, i) => r.map(c => ({ text: c, options: { bold: i === 0, fill: { color: i === 0 ? 'DCE6F2' : 'FFFFFF' } } }))), { x: 0.5, y, w: colW.reduce((a, b) => a + b), colW, fontSize: size, border: { pt: 0.5, color: '999999' }, rowH: 0.42 });
}
let s = slide('Phát hiện khách hàng trộm cắp điện từ dữ liệu công tơ');
s.addText('Đề 4 – Học máy nâng cao\nTrường Đại học Điện lực, Khoa Công nghệ thông tin\nNhóm 17 · Lớp D18CNPM4: Nguyễn Văn Phan, Dương Văn Long, Lê Đình Hoàng\nGiảng viên hướng dẫn: TS. Đặng Hoàng Anh', { x: 0.5, y: 2.2, w: 12.3, h: 3, fontSize: 22, color: '222222', isTextBox: true, margin: 0, paraSpaceAfter: 14 });
s = slide('Bài toán');
bullets(s, ['Người dùng: bộ phận kiểm tra của công ty điện lực; quyết định: kiểm tra N khách hàng nào', 'Đầu ra là điểm nghi vấn để xếp hạng, không phải kết luận vi phạm', 'Báo nhầm: tốn một lượt kiểm tra, phiền khách hàng; bỏ sót: tiếp tục thất thoát điện', 'Chỉ số chính MAP@100, MAP@200; phụ: AUC, Precision/Recall@N', 'Không dùng accuracy: đoán “tất cả bình thường” đã đúng khoảng 91,5%']);
s = slide('Dữ liệu SGCC');
bullets(s, ['42.372 khách hàng, 3.615 trộm điện (8,53%)', '1.034 cột ngày, 2014–2016 (thiếu 18/09/2016)', '25,7% giá trị bị thiếu', '1.014 khách hàng có chuỗi trùng: chia theo nhóm', 'Tệp xếp nhãn 1 lên đầu: phải xáo trộn, phá hòa ngẫu nhiên', 'Chia 60/20/20 phân tầng, SEED = 2043'], 0.5, 1.4, 5.8, 5.6, 19);
img(s, 'hinh_1_3', 6.6, 1.5, 6.3, 5);
s = slide('Phương pháp');
table(s, [['Thành phần', 'Nội dung (tự cài đặt bằng NumPy)'], ['Đặc trưng', '7 gốc + 12 mới; log, chặn phân vị, z-score khớp trên huấn luyện'], ['Tuyến tính', 'Logistic: GD, SGD, mini-batch, momentum, Nesterov, Adam'], ['Perceptron', 'PLA, Pocket, kiểm tra khả tách bằng quy hoạch tuyến tính'], ['MLP', 'Lan truyền ngược, kiểm tra gradient, L2, dropout, dừng sớm'], ['Giảm chiều', 'PCA (T², SPE), LDA, chọn đặc trưng lọc / bọc / nhúng']], 1.6, [2.6, 9.7], 18);
s = slide('Kiểm chứng cài đặt');
table(s, [['Phép kiểm tra', 'Kết quả'], ['Gradient logistic (sai số tương đối)', '≈ 2·10⁻¹⁰'], ['Gradient MLP, 3 kiến trúc', '≤ 8·10⁻⁸ (yêu cầu ≤ 10⁻⁶)'], ['Trọng số logistic so với scikit-learn', 'lệch ≤ 3·10⁻⁶'], ['Trị riêng PCA so với scikit-learn', 'lệch ≈ 10⁻¹⁴'], ['LDA so với nghiệm đóng', 'cosin = 1,000000'], ['Tính tay so với mã', 'lệch ≤ 10⁻¹⁵']], 1.6, [6.5, 5.8], 18);
s = slide('Tối ưu: momentum và chuẩn hóa'); img(s, 'hinh_4_2', 0.4, 1.3, 6.2, 4.4); img(s, 'hinh_4_3', 6.7, 1.3, 6.3, 4.4);
s.addText('GD cần 409 bước, momentum 62, Nesterov 56, Adam 36. Không chuẩn hóa: GD phân kỳ hoặc hội tụ rất chậm.', { x: 0.5, y: 6.1, w: 12.3, h: 0.8, fontSize: 18, isTextBox: true, margin: 0 });
s = slide('Perceptron và mạng nhiều lớp'); img(s, 'hinh_4_4', 0.4, 1.3, 6.2, 4.4); img(s, 'hinh_5_1', 6.7, 1.3, 6.3, 4.4);
s.addText('Dữ liệu không khả tách nên PLA dao động. Sigmoid 5 tầng bị triệt tiêu gradient; khởi tạo 0 không phá được đối xứng.', { x: 0.5, y: 6.1, w: 12.3, h: 0.8, fontSize: 18, isTextBox: true, margin: 0 });
s = slide('R1: tiền xử lý quyết định kết quả (kiểm định)');
table(s, [['Tiền xử lý', 'Mô hình', 'MAP@100', 'MAP@200', 'AUC'], ['A: theo bài báo gốc', 'Logistic', '0,647', '0,560', '0,650'], ['A: theo bài báo gốc', 'MLP', '0,797', '0,692', '0,730'], ['B: điền 0 + chỉ báo thiếu', 'Logistic', '0,645', '0,564', '0,691'], ['B: điền 0 + chỉ báo thiếu', 'MLP', '0,825', '0,772', '0,803']], 1.6, [4.3, 2.2, 1.9, 1.9, 2.0], 18);
bullets(s, ['Mẫu hình thiếu dữ liệu có thông tin; có thể là dấu vết quy trình thu thập hơn là hành vi'], 0.5, 4.5, 12.3, 1.5);
s = slide('R2: kết quả trên tập kiểm tra'); img(s, 'hinh_6_1', 0.3, 1.3, 8.3, 5.9);
bullets(s, ['Mô hình chọn theo kiểm định: MLP, chuỗi tuần + chỉ báo thiếu', '100 lượt: 76 trường hợp (≈ 8,9 lần ngẫu nhiên)', '200 lượt: 132', '500 lượt: 238; 1.000 lượt: 347', 'MAP@100 = 0,878 [0,792; 0,945]', 'Hơn MLP 19 đặc trưng có ý nghĩa thống kê (p = 0,018)'], 8.9, 1.5, 4, 5.6, 18);
s = slide('R3 và R4: những kết quả không như kỳ vọng');
bullets(s, ['Chu kỳ tuần yếu hơn ở nhóm trộm điện? Bằng chứng trái chiều: phổ FFT ủng hộ, tương quan giữa các thứ lại ngược', 'PCA không giám sát kém xa mô hình có giám sát (MAP@100: 0,24 so với 0,88)', 'Can thiệp mô phỏng: đa số mô hình không phát hiện được', 'T² chỉ nhận ra một phần kiểu báo 0: 13,8% so với 4,8% trước khi tiêm', 'Hệ số ngẫu nhiên theo ngày bị min-max và trung bình tuần che mất']);
s = slide('Hạn chế và khuyến nghị');
bullets(s, ['Nhãn không có thời điểm vi phạm; một hạt giống chia dữ liệu; cấu hình MLP chọn có nguy cơ quá khớp', 'Dùng điểm để xếp thứ tự kiểm tra, không dùng để kết luận vi phạm', 'Giữ một phần lượt kiểm tra ngẫu nhiên để có nhãn không chệch', 'Giám sát tỉ lệ thiếu dữ liệu, PSI và Precision thực tế; huấn luyện lại định kỳ', 'Bổ sung đặc trưng so sánh khách hàng với chính quá khứ của họ']);
s = slide('Demo và hỏi đáp');
bullets(s, ['python data/tai_du_lieu.py', 'python chay_tat_ca.py --seed 2043', 'Danh sách nghi vấn: results/tables/danh_sach_nghi_van_test.csv', 'Công cụ AI đã sử dụng được khai báo tại Phụ lục C của báo cáo']);
p.writeFile({ fileName: path.join(__dirname, 'HMNC_BCCD_N17_De4_slide.pptx') });
