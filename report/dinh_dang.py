"""Chuyển body.md -> docx và định dạng theo mục 2.3 của đề; dựng bìa, mục lục, danh mục."""
import subprocess, re, copy, json
from pathlib import Path
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

OUT = Path(__file__).resolve().parent
NAME = "HMNC_BCCD_N17_De4"
FONT = "Times New Roman"

def set_font(style, size, bold=None, italic=None):
    style.font.name = FONT; style.font.size = Pt(size); style.font.color.rgb = RGBColor(0, 0, 0)
    rpr = style.element.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
    if rf is None: rf = OxmlElement("w:rFonts"); rpr.insert(0, rf)
    for a in list(rf.attrib): del rf.attrib[a]
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"): rf.set(qn(a), FONT)
    if bold is not None: style.font.bold = bold
    if italic is not None: style.font.italic = italic

def body():
    subprocess.run(["pandoc", str(OUT / "body.md"), "-f", "markdown", "-o", str(OUT / "body.docx")], check=True)
    d = Document(OUT / "body.docx"); st = d.styles
    by = {x.name.lower(): x for x in st}
    def get(n):
        return by[n.lower()] if n.lower() in by else st.add_style(n, WD_STYLE_TYPE.PARAGRAPH)
    for n in ("Normal", "Body Text", "First Paragraph", "Compact", "Caption", "Table Caption", "Heading 1", "Heading 2", "Heading 3", "Source Code"):
        s = get(n)
        size = {"Compact": 11, "Caption": 12, "Table Caption": 12, "Heading 1": 14, "Source Code": 10}.get(n, 13)
        set_font(s, size, bold=n.startswith("Heading"), italic=n in ("Caption", "Table Caption"))
        pf = s.paragraph_format
        pf.line_spacing = 1.0 if n in ("Compact", "Source Code") else 1.3
        pf.space_before = Pt(0); pf.space_after = Pt(0 if n == "Compact" else 4)
        if n in ("Body Text", "First Paragraph", "Normal"): pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if n in ("Caption", "Table Caption"): pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if n == "Source Code": pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        if n == "Table Caption": pf.keep_with_next = True
        if n.startswith("Heading"): pf.keep_with_next = True; pf.space_before = Pt(8)
        if n == "Heading 1": pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if "verbatim char" in by: by["verbatim char"].font.name = "Courier New"; by["verbatim char"].font.size = Pt(10)
    for s in d.sections:
        s.page_width, s.page_height = Cm(21), Cm(29.7)
        s.top_margin = s.bottom_margin = Cm(2); s.left_margin = Cm(3); s.right_margin = Cm(2); s.footer_distance = Cm(1)
    for p in d.paragraphs:
        if p._p.findall(".//" + qn("w:drawing")):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
        if p.style.name.lower() == "heading 1": p.paragraph_format.page_break_before = True
    for t in d.tables:
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        tblPr = t._tbl.tblPr
        b = OxmlElement("w:tblBorders")
        for e in ("top", "left", "bottom", "right", "insideH", "insideV"):
            x = OxmlElement(f"w:{e}"); x.set(qn("w:val"), "single"); x.set(qn("w:sz"), "4"); x.set(qn("w:color"), "808080"); b.append(x)
        tblPr.append(b)
        mar = OxmlElement("w:tblCellMar")
        for e in ("left", "right"):
            x = OxmlElement(f"w:{e}"); x.set(qn("w:w"), "60"); x.set(qn("w:type"), "dxa"); mar.append(x)
        tblPr.append(mar)
        ncol = len(t.columns)
        lens = [max(7, min(30, max(len(r.cells[i].text) for r in t.rows))) for i in range(ncol)]
        total = 9070
        widths = [int(total * l / sum(lens)) for l in lens]
        for g, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths): g.set(qn("w:w"), str(w))
        for ri, row in enumerate(t.rows):
            trPr = row._tr.get_or_add_trPr(); cs = OxmlElement("w:cantSplit"); trPr.append(cs)
            for ci, c in enumerate(row.cells):
                c.width = widths[ci] * 635
                for p in c.paragraphs:
                    for r in p.runs:
                        r.font.size = Pt(8.5 if ncol >= 8 else (9.5 if ncol >= 5 else 11))
                        if ri == 0: r.font.bold = True
    return d

SYMBOLS = [("x, y, t", "đặc trưng; nhãn {0,1}; nhãn ±1"), ("w, b, w̃", "trọng số, hệ số tự do, véc tơ mở rộng"), ("η, λ, β", "tốc độ học, hệ số L2, hệ số momentum"),
    ("J", "hàm mất mát"), ("z, a, δ", "tổng có trọng số, đầu ra kích hoạt, sai số tầng"), ("S, S_W, S_B", "hiệp phương sai, tán xạ trong lớp, giữa lớp"),
    ("GD, SGD", "Gradient Descent, Stochastic Gradient Descent"), ("PLA", "thuật toán học perceptron"), ("MLP", "mạng neural nhiều lớp"), ("BCE", "entropy chéo nhị phân"),
    ("PCA, LDA", "phân tích thành phần chính, phân tích biệt thức tuyến tính"), ("SFS", "chọn đặc trưng tiến tuần tự"), ("MAP@N, P@N", "độ chính xác trung bình, độ chính xác tại N"),
    ("T², SPE", "thống kê Hotelling, sai số dự đoán bình phương"), ("KTC", "khoảng tin cậy")]

def front(d, pages):
    first = d.paragraphs[0]._p
    def para(text="", size=13, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.CENTER, brk=False, after=4):
        p = d.add_paragraph(); p.alignment = align; p.paragraph_format.space_after = Pt(after)
        p.paragraph_format.page_break_before = brk
        r = p.add_run(text); r.font.size = Pt(size); r.bold = bold; r.italic = italic
        first.addprevious(p._p); return p
    para("TRƯỜNG ĐẠI HỌC ĐIỆN LỰC", 15, True); para("KHOA CÔNG NGHỆ THÔNG TIN", 14, True, after=60)
    para("BÁO CÁO CHUYÊN ĐỀ", 22, True, after=12); para("HỌC PHẦN: HỌC MÁY NÂNG CAO", 16, True, after=36)
    para("ĐỀ SỐ 4: PHÁT HIỆN KHÁCH HÀNG TRỘM CẮP ĐIỆN TỪ DỮ LIỆU CÔNG TƠ", 16, True, after=48)
    L = WD_ALIGN_PARAGRAPH.LEFT
    para("Giảng viên hướng dẫn: TS. Đặng Hoàng Anh", align=L)
    para("Lớp: D18CNPM4  –  Mã nhóm: 17  –  SEED = 2043", align=L, after=12)
    para("Sinh viên thực hiện (họ và tên – mã sinh viên):", align=L)
    for i, sv in enumerate(("Nguyễn Văn Phan – 23810310309", "Dương Văn Long – 23810310437", "Lê Đình Hoàng – 23810310289"), 1): para(f"{i}. {sv}", align=L)
    para("", after=80); para("Hà Nội, tháng ...... năm 20......", italic=True)
    para("LỜI CAM ĐOAN", 14, True, brk=True, after=12)
    for s in ("Chúng em cam đoan báo cáo này được thực hiện cho học phần Học máy nâng cao, không sao chép báo cáo của nhóm khác. Số liệu trong báo cáo được sinh từ mã nguồn nộp kèm; tài liệu tham khảo được trích dẫn.",
              "Báo cáo và mã nguồn có sử dụng công cụ AI, được khai báo tại Phụ lục C. Chúng em chịu trách nhiệm kiểm tra, hiểu và giải thích được toàn bộ nội dung nộp."):
        para(s, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    para("Các thành viên ký tên", italic=True, align=WD_ALIGN_PARAGRAPH.RIGHT)
    def listing(title, items):
        para(title, 14, True, brk=True, after=8)
        for text, level, key in items:
            p = d.add_paragraph(); pf = p.paragraph_format; pf.line_spacing = 1.1; pf.space_after = Pt(1)
            pf.left_indent = Cm(.6 * level); pf.first_line_indent = 0
            pf.tab_stops.add_tab_stop(Cm(15.9), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
            r = p.add_run(f"{text}\t{pages.get(key, '00')}"); r.font.size = Pt(12); r.bold = level == 0 and title == "MỤC LỤC"
            first.addprevious(p._p)
    heads = [(p.text, 0 if p.style.name.lower() == "heading 1" else 1, p.text) for p in d.paragraphs if p.style.name.lower() in ("heading 1", "heading 2")]
    caps = [p.text for p in d.paragraphs if p.style.name.replace(" ", "") in ("Caption", "TableCaption")]
    listing("MỤC LỤC", heads)
    listing("DANH MỤC HÌNH", [(c, 0, c) for c in caps if c.startswith("Hình")])
    listing("DANH MỤC BẢNG", [(c, 0, c) for c in caps if c.startswith("Bảng")])
    para("BẢNG KÝ HIỆU VÀ CHỮ VIẾT TẮT", 14, True, brk=True, after=8)
    t = d.add_table(rows=1, cols=2); t.style = d.tables[0].style
    t.rows[0].cells[0].text, t.rows[0].cells[1].text = "Ký hiệu", "Ý nghĩa"
    for a, b in SYMBOLS:
        c = t.add_row().cells; c[0].text, c[1].text = a, b
    for row in t.rows:
        row.cells[0].width, row.cells[1].width = Cm(4), Cm(12)
        for c in row.cells:
            for p in c.paragraphs:
                for r in p.runs: r.font.size = Pt(12)
    t._tbl.tblPr.append(copy.deepcopy(d.tables[0]._tbl.tblPr.find(qn("w:tblBorders"))))
    first.addprevious(t._tbl)
    sec = d.sections[0]; sec.different_first_page_header_footer = True
    p = sec.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    f = OxmlElement("w:fldSimple"); f.set(qn("w:instr"), "PAGE")
    r = OxmlElement("w:r"); tx = OxmlElement("w:t"); tx.text = "1"; r.append(tx); f.append(r); p._p.append(f)
    return [h[2] for h in heads] + caps

def render(path):
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(OUT), str(path)], check=True, capture_output=True)
    pdf = path.with_suffix(".pdf")
    txt = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True).stdout
    return txt.split("\f")[:-1]

if __name__ == "__main__":
    final = OUT / f"{NAME}.docx"; pages = {}
    norm = lambda s: re.sub(r"\s+", "", s).replace("−", "-")[:28]
    for it in range(2):
        d = body(); keys = front(d, pages); d.save(final)
        pg = render(final)
        start = next(i for i, p in enumerate(pg) if re.search(r"^\s*CHƯƠNG 1\. TỔNG QUAN", p, re.M) and "......" not in p)
        flat = [re.sub(r"\s+", "", p).replace("−", "-") for p in pg]
        cur = start
        found = {}
        for group in (lambda k: not k.startswith(("Hình", "Bảng")), lambda k: k.startswith("Hình"), lambda k: k.startswith("Bảng")):
            cur = start
            for k in filter(group, keys):
                for i in range(cur, len(flat)):
                    if norm(k) in flat[i]:
                        found[k] = i + 1; cur = i; break
        pages = found
    end = next(i for i, p in enumerate(pg) if i > start and re.search(r"^\s*TÀI LIỆU THAM KHẢO", p, re.M))
    appx = next(i for i, p in enumerate(pg) if i > start and re.search(r"^\s*PHỤ LỤC A", p, re.M))
    print("Tổng trang:", len(pg), "| thân:", end - start, f"(trang {start + 1}-{end}) | phụ lục:", len(pg) - appx,
          "| phụ lục A:", next(i for i, p in enumerate(pg) if i > appx and re.search(r"^\s*PHỤ LỤC B", p, re.M)) - appx, "| thiếu:", [k for k in keys if k not in pages])
    (OUT / "body.docx").unlink()
