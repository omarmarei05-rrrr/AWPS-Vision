"""Small Word helpers for the AWPS-Vision final report (python-docx)."""
import json, re
from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT as VA
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
BLUE, NAVY, INK, SOFT = "0B4FA3", "0A2F5E", "12212F", "4C5D6E"
PALE, LINE, SAND = "EEF3F9", "CDD6DF", "FFF5DD"
W = 16.6                                   # text width, cm
PAGES = json.loads((HERE / "pages.json").read_text()) if (HERE / "pages.json").exists() else {}
doc = Document()
heads, caps, refs_used = [], {"Figure": [], "Table": []}, []
_id = [100]
ARABIC = re.compile(r"[\u0600-\u06FF](?:[\u0600-\u06FF\s]*[\u0600-\u06FF])?")
REFS = {}


def rgb(h): return RGBColor.from_string(h)


def setup():
    s = doc.sections[0]
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin = s.right_margin = Cm(2.2)
    s.top_margin, s.bottom_margin = Cm(2.3), Cm(2.0)
    s.header_distance = s.footer_distance = Cm(1)
    s.different_first_page_header_footer = True
    n = doc.styles["Normal"]
    font(n, 11, INK)
    n.paragraph_format.space_after = Pt(7)
    n.paragraph_format.line_spacing = 1.12
    for lvl, size, before, after in ((1, 22, 0, 10), (2, 14.5, 14, 5), (3, 12, 10, 3)):
        h = doc.styles[f"Heading {lvl}"]
        font(h, size, BLUE if lvl < 3 else NAVY, True)
        f = h.paragraph_format
        f.space_before, f.space_after, f.keep_with_next, f.line_spacing = Pt(before), Pt(after), True, 1.05
    font(doc.styles["Caption"], 9.5, SOFT)
    doc.styles["Caption"].font.italic = False
    for name in ("List Bullet", "List Number"):
        doc.styles[name].paragraph_format.space_after = Pt(3)
    from docx.enum.style import WD_STYLE_TYPE
    for i, ind in ((1, 0), (2, .7)):
        t = doc.styles.add_style(f"toc {i}", WD_STYLE_TYPE.PARAGRAPH)
        t.base_style = n
        font(t, 11, INK, i == 1)
        t.paragraph_format.space_after, t.paragraph_format.space_before = Pt(1.5), Pt(6 if i == 1 else 0)
        t.paragraph_format.left_indent = Cm(ind)
        t.paragraph_format.tab_stops.add_tab_stop(Cm(W), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
    t = doc.styles.add_style("table of figures", WD_STYLE_TYPE.PARAGRAPH)
    t.base_style = n
    font(t, 10.5, INK)
    t.paragraph_format.space_after = Pt(2)
    t.paragraph_format.tab_stops.add_tab_stop(Cm(W), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
    p = s.header.paragraphs[0]; p.style = n
    p.paragraph_format.tab_stops.clear_all()
    p.paragraph_format.tab_stops.add_tab_stop(Cm(W), WD_TAB_ALIGNMENT.RIGHT)
    run(p, "AWPS-Vision", size=9, color=BLUE, bold=True)
    run(p, "\tImage Processing course project, final report", size=9, color=SOFT)
    border(p, "bottom", LINE, 6)
    p = s.footer.paragraphs[0]; p.style = n
    p.alignment = AL.CENTER
    field(p, "PAGE", "1", 9.5, SOFT)


def font(style, size, color, bold=False):
    style.font.name, style.font.size, style.font.bold, style.font.italic = "Calibri", Pt(size), bold, False
    style.font.color.rgb = rgb(color)
    rf = style.element.get_or_add_rPr().get_or_add_rFonts()
    for a in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        rf.attrib.pop(qn("w:" + a), None)
    for a in ("ascii", "hAnsi", "eastAsia"):
        rf.set(qn("w:" + a), "Calibri")
    rf.set(qn("w:cs"), "Arial")


def border(p, side, color, sz, space=4):
    pPr = p._p.get_or_add_pPr()
    b = pPr.find(qn("w:pBdr"))
    if b is None:
        b = OxmlElement("w:pBdr")
        pPr.insert_element_before(b, "w:shd", "w:tabs", "w:suppressAutoHyphens", "w:bidi", "w:spacing", "w:ind", "w:jc", "w:outlineLvl", "w:rPr", "w:sectPr")
    e = OxmlElement("w:" + side)
    for k, v in (("val", "single"), ("sz", sz), ("space", space), ("color", color)):
        e.set(qn("w:" + k), str(v))
    b.append(e)


def run(p, text, size=None, color=None, bold=None, italic=None, mono=False, sup=False):
    last = None
    pos = 0
    for m in list(ARABIC.finditer(text)) + [None]:
        latin = text[pos:m.start()] if m else text[pos:]
        for t, ar in ((latin, False), (m.group() if m else "", True)):
            if not t:
                continue
            r = p.add_run(t)
            if size: r.font.size = Pt(size)
            if color: r.font.color.rgb = rgb(color)
            if bold is not None: r.font.bold = bold
            if italic: r.font.italic = True
            if sup: r.font.superscript = True
            if mono:
                r.font.name = "Consolas"
            if ar:
                rp = r._r.get_or_add_rPr()
                if bold:
                    rp.append(OxmlElement("w:bCs"))
                e = OxmlElement("w:szCs"); e.set(qn("w:val"), str(int((size or 11) * 2))); rp.append(e)
                rp.append(OxmlElement("w:rtl"))
            last = r
        if m:
            pos = m.end()
    return last


def rich(p, text, **kw):
    """**bold**, `code`, [[ref]] and Arabic inside plain text."""
    for part in re.split(r"(\*\*.+?\*\*|`[^`]+`|\[\[\w+\]\])", text):
        if part.startswith("**"):
            run(p, part[2:-2], **{**kw, "bold": True})
        elif part.startswith("`"):
            run(p, part[1:-1], **{**kw, "mono": True, "size": (kw.get("size") or 11) - 1})
        elif part.startswith("[["):
            k = part[2:-2]
            assert k in REFS, k
            if k not in refs_used:
                refs_used.append(k)
            run(p, f"[{refs_used.index(k) + 1}]", **kw)
        elif part:
            run(p, part, **kw)
    return p


def flush_picture(pic, descr):
    for side in ("distL", "distR", "distT", "distB"):
        pic._inline.set(side, "0")
    pic._inline.docPr.set("descr", descr)


def fchar(p, kind, size=None, color=None, bold=None):
    r = p.add_run(); fmt(r, size, color, bold); c = OxmlElement("w:fldChar"); c.set(qn("w:fldCharType"), kind); r._r.append(c); return r


def fmt(r, size, color, bold):
    if size: r.font.size = Pt(size)
    if color: r.font.color.rgb = rgb(color)
    if bold is not None: r.font.bold = bold


def field(p, code, shown, size=None, color=None, bold=None):
    k = (size, color, bold)
    fchar(p, "begin", *k)
    r = p.add_run(); fmt(r, *k); i = OxmlElement("w:instrText"); i.set(qn("xml:space"), "preserve"); i.text = f" {code} "; r._r.append(i)
    fchar(p, "separate", *k); run(p, shown, *k); fchar(p, "end", *k)


def bookmark(p, name):
    _id[0] += 1
    a, b = OxmlElement("w:bookmarkStart"), OxmlElement("w:bookmarkEnd")
    a.set(qn("w:id"), str(_id[0])); a.set(qn("w:name"), name); b.set(qn("w:id"), str(_id[0]))
    first = p._p.find(qn("w:r")); first.addprevious(a); p._p.append(b)


def H(text, lvl=1, new_page=True):
    p = doc.add_heading(level=lvl)
    run(p, text)
    name = f"_Toc{9000 + len(heads)}"
    bookmark(p, name)
    if lvl == 1:
        p.paragraph_format.page_break_before = new_page
        border(p, "bottom", BLUE, 12, 5)
        if not new_page: p.paragraph_format.space_before = Pt(26)
    if lvl < 3:
        heads.append((lvl, text, name))
    return p


def P(text, **kw):
    al = kw.pop("align", None); after = kw.pop("after", None); keep = kw.pop("keep", False)
    p = rich(doc.add_paragraph(), text, **kw)
    if al: p.alignment = al
    if after is not None: p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.keep_with_next = keep
    return p


def restart():
    """A new number list that starts at 1 again."""
    root = doc.part.numbering_part.element
    old = doc.styles["List Number"].element.pPr.numPr.numId.val
    abstract = next(n for n in root.num_lst if n.numId == old).abstractNumId.val
    new = root.add_num(abstract)
    new.add_lvlOverride(0).add_startOverride(1)
    return new.numId


def BL(*items, style="List Bullet"):
    num = restart() if style == "List Number" else None
    for t in items:
        p = rich(doc.add_paragraph(style=style), t)
        if num:
            pr = p._p.get_or_add_pPr().get_or_add_numPr()
            pr.get_or_add_ilvl().val, pr.get_or_add_numId().val = 0, num
    p.paragraph_format.space_after = Pt(8)


def caption(kind, text, above=False):
    p = doc.add_paragraph(style="Caption")
    n = len(caps[kind]) + 1
    run(p, kind + " ", bold=True, color=NAVY)
    field(p, f"SEQ {kind} \\* ARABIC", str(n), color=NAVY, bold=True)
    run(p, "  ")
    title, _, rest = text.partition("|")
    rich(p, title.strip().rstrip(".") + ".", color=INK, bold=True)
    if rest:
        rich(p, " " + rest.strip())
    name = f"_{kind}{n}"
    bookmark(p, name)
    caps[kind].append((f"{kind} {n}", title.strip(), name))
    f = p.paragraph_format
    f.space_before, f.space_after, f.keep_with_next = Pt(8 if above else 5), Pt(4 if above else 13), above


def F(name, text, width=W):
    p = doc.add_paragraph()
    p.alignment = AL.CENTER
    p.paragraph_format.space_before, p.paragraph_format.space_after, p.paragraph_format.keep_with_next = Pt(6), Pt(0), True
    pic = p.add_run().add_picture(str(FIG / f"{name}.png"), width=Cm(width))
    flush_picture(pic, text.replace("|", ". ").replace("**", ""))
    caption("Figure", text)


def shade(cell, color):
    cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{color}"/>'))


def margins(tbl, top=60, side=100):
    pr = tbl._tbl.tblPr
    pr.append(parse_xml(f'<w:tblCellMar {nsdecls("w")}><w:top w:w="{top}" w:type="dxa"/><w:left w:w="{side}" w:type="dxa"/><w:bottom w:w="{top}" w:type="dxa"/><w:right w:w="{side}" w:type="dxa"/></w:tblCellMar>'))


def grid(rows, cols, widths, borders):
    t = doc.add_table(rows, cols)
    t.alignment, t.autofit = WD_TABLE_ALIGNMENT.CENTER, False
    pr = t._tbl.tblPr
    b = "".join(f'<w:{k} w:val="{"single" if v else "nil"}" w:sz="{v or 0}" w:space="0" w:color="{LINE}"/>' for k, v in zip(("top", "left", "bottom", "right", "insideH", "insideV"), borders))
    pr.append(parse_xml(f'<w:tblBorders {nsdecls("w")}>{b}</w:tblBorders>'))
    lay = pr.find(qn("w:tblLayout"))
    if lay is not None:
        pr.remove(lay); pr.append(lay)
    k = W / sum(widths)
    for i, w in enumerate(widths):
        t.columns[i].width = Cm(w * k)
        for c in t.columns[i].cells:
            c.width = Cm(w * k)
    return t


def T(title, head, rows, widths, size=10, num=(), top=50):
    caption("Table", title, above=True)
    t = grid(1 + len(rows), len(head), widths, (4, 0, 4, 0, 4, 0))
    margins(t, top)
    for i, row in enumerate([head] + rows):
        tr = t.rows[i]._tr.get_or_add_trPr()
        tr.append(OxmlElement("w:cantSplit"))
        if i == 0:
            tr.append(OxmlElement("w:tblHeader"))
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.vertical_alignment = VA.CENTER
            p = c.paragraphs[0]
            p.paragraph_format.space_after, p.paragraph_format.line_spacing = Pt(0), 1.0
            p.paragraph_format.keep_with_next = i == 0 or (len(rows) < 12 and i < len(rows))
            if j in num: p.alignment = AL.RIGHT
            v = str(v)
            if i == 0:
                shade(c, BLUE); run(p, v, size, "FFFFFF", True)
            else:
                if i % 2 == 0: shade(c, "F6F8FB")
                rich(p, v, size=size)
    gap(8)


def LINK(p, url):
    """Append a clickable web link to a paragraph."""
    r = run(p, url, color=BLUE)
    h = OxmlElement("w:hyperlink"); h.set(qn("r:id"), doc.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True))
    p._p.append(h); h.append(r._r)
    return p


def gap(pt):
    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = Pt(pt)


def NOTE(title, text, color=PALE, edge=BLUE):
    t = grid(1, 1, [W], (0, 0, 0, 0, 0, 0))
    margins(t, 110, 200)
    c = t.cell(0, 0); shade(c, color)
    c._tc.tcPr.append(parse_xml(f'<w:tcBorders {nsdecls("w")}><w:left w:val="single" w:sz="36" w:space="0" w:color="{edge}"/></w:tcBorders>'))
    sh = c._tc.tcPr.find(qn("w:shd")); c._tc.tcPr.remove(sh); c._tc.tcPr.append(sh)
    p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0)
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    run(p, title + "  ", bold=True, color=NAVY); rich(p, text)
    gap(10)


def TILES(items):
    t = grid(1, len(items), [1] * len(items), (0, 0, 0, 0, 0, 0))
    margins(t, 120, 130)
    for c, (big, small) in zip(t.rows[0].cells, items):
        shade(c, PALE)
        c._tc.tcPr.append(parse_xml(f'<w:tcBorders {nsdecls("w")}><w:top w:val="single" w:sz="24" w:space="0" w:color="{BLUE}"/><w:left w:val="single" w:sz="36" w:space="0" w:color="FFFFFF"/><w:right w:val="single" w:sz="36" w:space="0" w:color="FFFFFF"/></w:tcBorders>'))
        sh = c._tc.tcPr.find(qn("w:shd")); c._tc.tcPr.remove(sh); c._tc.tcPr.append(sh)
        p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0); run(p, big, 22, BLUE, True)
        p = c.add_paragraph(); p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0; run(p, small, 10, SOFT)
    gap(12)


def CODE(title, text):
    P(title, bold=True, size=10, color=NAVY, after=3, keep=True)
    t = grid(1, 1, [W], (4, 4, 4, 4, 0, 0)); margins(t, 100, 160)
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    c = t.cell(0, 0); shade(c, "F6F8FB")
    for i, ln in enumerate(text.strip("\n").split("\n")):
        p = c.paragraphs[0] if i == 0 else c.add_paragraph()
        p.paragraph_format.space_after, p.paragraph_format.line_spacing = Pt(0), 1.0
        k = ln.find("#")
        run(p, ln if k < 0 else ln[:k], 8.5, INK, mono=True)
        if k >= 0: run(p, ln[k:], 8.5, SOFT, mono=True)
    gap(10)


# ---- equations (Word's own maths): "x_{ab}" gives a subscript, frac(a;b) a fraction
def _mr(t):
    t = t.replace("&", "&amp;").replace("<", "&lt;")
    return f'<m:r><w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr><m:t xml:space="preserve">{t}</m:t></m:r>'


def _m(s):
    out = ""
    for part in re.split(r"(frac\([^;]+;[^)]+\)|\w+_\{[^}]+\})", s):
        if part.startswith("frac("):
            a, b = part[5:-1].split(";")
            out += f"<m:f><m:num>{_m(a)}</m:num><m:den>{_m(b)}</m:den></m:f>"
        elif "_{" in part:
            a, b = part[:-1].split("_{")
            out += f"<m:sSub><m:e>{_mr(a)}</m:e><m:sub>{_mr(b)}</m:sub></m:sSub>"
        elif part:
            out += _mr(part)
    return out


def EQ(*formulas):
    """One centred line; several formulas are set side by side."""
    p = doc.add_paragraph(); p.alignment = AL.CENTER
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(3), Pt(9)
    for i, s in enumerate(formulas):
        if i: run(p, "\u2003\u2003\u2003")
        p._p.append(parse_xml(f'<m:oMath xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" {nsdecls("w")}>{_m(s)}</m:oMath>'))


def index_block(anchor, code, entries, style):
    """A real Word index field whose entries are already filled in (page numbers from the PDF pass)."""
    for i, (label, name, st) in enumerate(entries):
        p = doc.add_paragraph(style=st or style)
        anchor.addprevious(p._p)
        if i == 0:
            fchar(p, "begin"); r = p.add_run(); t = OxmlElement("w:instrText"); t.set(qn("xml:space"), "preserve"); t.text = f" {code} "; r._r.append(t); fchar(p, "separate")
        h = OxmlElement("w:hyperlink"); h.set(qn("w:anchor"), name); h.set(qn("w:history"), "1"); p._p.append(h)
        for txt in (label, "\t", str(PAGES.get(name, "0"))):
            r = p.add_run()
            if txt == "\t": r.add_tab()
            else: r.text = txt
            h.append(r._r)
        if i == len(entries) - 1:
            fchar(p, "end")


def tidy():
    """Put table properties in the order the Word schema asks for."""
    order = {"tcPr": "tcW gridSpan vMerge tcBorders shd noWrap tcMar vAlign".split(),
             "tblPr": "tblStyle tblW jc tblInd tblBorders shd tblLayout tblCellMar tblLook".split(),
             "rPr": "rStyle rFonts b bCs i iCs color sz szCs vertAlign rtl".split()}
    for tag, names in order.items():
        for e in doc.element.body.iter(qn("w:" + tag)):
            kids = list(e)
            if all(k.tag.split("}")[1] in names for k in kids):
                e[:] = sorted(kids, key=lambda k: names.index(k.tag.split("}")[1]))
    doc.settings.element.find(qn("w:zoom")).set(qn("w:percent"), "100")
