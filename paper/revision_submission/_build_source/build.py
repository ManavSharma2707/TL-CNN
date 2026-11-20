"""Build the revised manuscript in two layouts from ms.txt.

orig   : the submitted .docx, edited in place (front matter and paragraph formats kept).
plos   : PLOS ONE layout (sentence-case headings 18/16/14 pt, double spacing, line numbers,
         captions only, Word equations, Vancouver references).
Each layout is written twice: with yellow highlights on new or changed text, and clean.

usage: python build.py <outdir>
"""
import copy, os, re, sys, subprocess, tempfile, zipfile
import docx
from docx.shared import Pt, Inches, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from lxml import etree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from refs import R as REFS, fmt_plos, fmt_orig

ORIG = os.path.join(HERE, "src", "orig.docx")
FIGS = os.path.join(HERE, "figs")
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"

EQ_IDX = {1: 106, 2: 108, 3: 110, 4: 112, 5: 114, 6: 117, 9: 126, 10: 127, 11: 130, 12: 132, 13: 135,
          14: 139, 15: 141, 16: 143, 17: 145, 18: 148}
EQ_TEX = {
 1: r"\mathrm{Acc}(f,S)=\frac{1}{|S|}\sum_{(x,y)\in S}\mathbf{1}\left[\arg\max_{c} f_c(x)=y\right],\qquad \mathrm{Err}=1-\mathrm{Acc}",
 2: r"\mathrm{CE}_c(f)=1-\frac{1}{5}\sum_{s=1}^{5}\mathrm{Acc}(f,S_{c,s})",
 3: r"\mathrm{mCE}(f)=\frac{1}{15}\sum_{c=1}^{15}\mathrm{CE}_c(f)",
 4: r"\mathrm{rel\text{-}mCE}(f)=\frac{1}{15}\sum_{c=1}^{15}\frac{\mathrm{CE}_c(f)}{\mathrm{CE}_c(f_{\mathrm{scratch}})}",
 5: r"\mathrm{slope}(f,c)=\mathrm{OLS\ slope}\left\{\left(s,\ \mathrm{Acc}(f,S_{c,s})\right)\right\}_{s=1}^{5}",
 6: r"x_{\mathrm{lowlight}}=\mathrm{clamp}(b\cdot x+\varepsilon,\ 0,\ 1),\qquad \varepsilon\sim\mathcal{N}(0,\sigma^{2})",
 9: r"\mathrm{conf}(x)=\max_{c}\ \mathrm{softmax}(f(x))_c",
 10: r"\mathrm{ECE}=\sum_{m=1}^{M}\frac{|B_m|}{N}\left|\mathrm{acc}(B_m)-\mathrm{conf}(B_m)\right|",
 11: r"\mathrm{conf}_{\mathrm{wrong}}(f,S)=\mathrm{mean}\left\{\mathrm{conf}(x):(x,y)\in S,\ \arg\max_{c} f_c(x)\neq y\right\}",
 12: r"\mathrm{softmax}(f(x)/T),\qquad T^{*}=\arg\min_{T}\ \mathrm{NLL}(f(x)/T,\ y)",
 13: r"E(x)=-\log\sum_{c=1}^{C}\exp\left(f_c(x)\right)",
 14: r"\mathrm{CKA}(X,Y)=\frac{\|X^{\top}Y\|_F^{2}}{\|X^{\top}X\|_F\,\|Y^{\top}Y\|_F}",
 15: r"\mathrm{DB}=\frac{1}{K}\sum_{i=1}^{K}\max_{j\neq i}\frac{S_i+S_j}{\|\mu_i-\mu_j\|}",
 16: r"\mathrm{SB}_{\mathrm{proxy}}=\frac{\mathrm{mean}_{c\in\{\mathrm{elastic},\,\mathrm{pixelate}\}}\,\mathrm{Acc}_c}{\mathrm{mean}_{c\in\{\mathrm{defocus},\,\mathrm{motion}\}}\,\mathrm{Acc}_c}",
 17: r"\mathrm{SB}_{\mathrm{real}}=\frac{n_{\mathrm{shape}}}{n_{\mathrm{shape}}+n_{\mathrm{texture}}}",
 18: r"d=\frac{\mathrm{mean}(\Delta)}{\mathrm{sd}(\Delta)},\qquad \Delta_i=\mathrm{metric}_i^{\mathrm{pretrained}}-\mathrm{metric}_i^{\mathrm{scratch}}",
}

# ------------------------------------------------------------------------------------------- parsing
def parse(path):
    blocks, cur = [], None
    for raw in open(path, encoding="utf-8"):
        line = raw.rstrip("\n")
        if not line.strip() or line.startswith("//"):
            continue
        if line.startswith("#"):
            m = re.match(r"#(\d)(\+?) (.*?)(?: \{#(\w+)\})?$", line)
            lvl, plus, title, key = m.groups()
            alt = None
            if " || " in title:
                title, alt = title.split(" || ")
            blocks.append(dict(t="h", lvl=int(lvl), hl=bool(plus), text=title, alt=alt, key=key))
        elif line.startswith(("P ", "B ")):
            blocks.append(dict(t=line[0].lower(), text=line[2:]))
        elif line.startswith(("ABSTRACT ", "DATA ", "SI ")):
            k, txt = line.split(" ", 1)
            blocks.append(dict(t=k.lower(), text=txt))
        elif line.startswith("FIG|"):
            _, key, f, w, title, legend = line.split("|", 5)
            blocks.append(dict(t="fig", key=key, file=f, width=float(w), title=title, legend=legend))
        elif line.startswith(("TAB|", "TAB+|")):
            head, key, title = line.split("|", 2)
            widths = None
            if "|" in title:
                title, ws = title.rsplit("|", 1); widths = [float(x) for x in ws.split(",")]
            cur = dict(t="tab", key=key, title=title, hl=head.endswith("+"), rows=[], note=None, widths=widths)
            blocks.append(cur)
        elif line.startswith("R|"):
            cur["rows"].append(line[2:].split("|"))
        elif line.startswith("TN "):
            cur["note"] = line[3:]
        elif line.startswith("EQO|"):
            blocks.append(dict(t="eqo", n=int(line.split("|")[1])))
        elif line.startswith("EQN|"):
            _, key, tex = line.split("|", 2)
            blocks.append(dict(t="eqn", key=key, tex=tex))
        else:
            raise ValueError("unparsed line: " + line[:80])
    return blocks


def number(blocks):
    ctx = dict(sec={}, fig={}, tab={}, eq={}, cite={}, sec_title={}, sec_lvl={})
    c = [0, 0, 0]; nf = nt = ne = 0
    ctx["sec_lvl_plos"] = {}; in_rw = False
    for b in blocks:
        if b["t"] == "h":
            l = b["lvl"]; c[l - 1] += 1
            if l == 1: in_rw = (b["key"] == "rw")
            b["plos_lvl"] = min(l + 1, 3) if in_rw else l
            for j in range(l, 3): c[j] = 0
            num = ".".join(str(x) for x in c[:l])
            b["num"] = num
            if b["key"]:
                ctx["sec"][b["key"]] = num
                ctx["sec_title"][b["key"]] = re.sub(r"\{\+|\+\}", "", b["alt"] or b["text"])
                ctx["sec_lvl"][b["key"]] = l
                ctx["sec_lvl_plos"][b["key"]] = b["plos_lvl"]
        elif b["t"] == "fig":
            nf += 1; ctx["fig"][b["key"]] = nf; b["num"] = nf
        elif b["t"] == "tab":
            nt += 1; ctx["tab"][b["key"]] = nt; b["num"] = nt
        elif b["t"] in ("eqo", "eqn"):
            ne += 1; b["num"] = ne
            if b["t"] == "eqn": ctx["eq"][b["key"]] = ne
    # citation order: first appearance in reading order
    def texts(b):
        if b["t"] == "tab":
            return [b["title"]] + [c for r in b["rows"] for c in r] + [b["note"] or ""]
        if b["t"] == "fig":
            return [b["title"], b["legend"]]
        return [b.get("text", "")]
    for b in blocks:
        for t in texts(b):
            for grp in re.findall(r"\[@([\w,]+)\]", t):
                for k in grp.split(","):
                    if k not in REFS: raise KeyError(k)
                    if k not in ctx["cite"]: ctx["cite"][k] = len(ctx["cite"]) + 1
    return ctx


TOKEN = re.compile(r"(\{\+|\+\}|\*\*|\[@[\w,]+\]|\{(?:fig|tab|sec|Sec|eq|sfig|stab):[\w]+\}|d_z)")


def cite_str(nums, style):
    nums = sorted(nums)
    if style == "orig":
        return "[" + ", ".join(str(n) for n in nums) + "]"
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1: j += 1
        out.append(f"{nums[i]}–{nums[j]}" if j - i >= 2 else ",".join(str(n) for n in nums[i:j + 1]))
        i = j + 1
    return "[" + ",".join(out) + "]"


def runs_of(text, ctx, style, hl_on=True, base_hl=False, base_bold=False):
    """-> list of dict(text, b, hl, sub)"""
    out, hl, bold = [], base_hl, base_bold
    for tok in TOKEN.split(text):
        if not tok:
            continue
        if tok == "{+": hl = True; continue
        if tok == "+}": hl = base_hl; continue
        if tok == "**": bold = not bold; continue
        if tok == "d_z":
            out.append(dict(text="d", b=bold, hl=hl, sub=False, it=True))
            out.append(dict(text="z", b=bold, hl=hl, sub=True, it=True)); continue
        if tok.startswith("[@"):
            nums = [ctx["cite"][k] for k in tok[2:-1].split(",")]
            s = cite_str(nums, style)
        elif tok.startswith("{") and ":" in tok:
            kind, key = tok[1:-1].split(":")
            s = xref(kind, key, ctx, style)
        else:
            s = tok
        out.append(dict(text=s, b=bold, hl=hl, sub=False, it=False))
    if not hl_on:
        for r in out: r["hl"] = False
    return out


def xref(kind, key, ctx, style):
    if kind == "fig":
        return ("Figure " if style == "orig" else "Fig ") + str(ctx["fig"][key])
    if kind == "tab":
        return "Table " + str(ctx["tab"][key])
    if kind == "eq":
        return f"Eq ({ctx['eq'][key]})"
    if kind == "sfig":
        return f"Fig {key} in S1 File"
    if kind == "stab":
        return f"Table {key} in S1 File"
    if kind in ("sec", "Sec"):
        if style == "orig":
            return "Section " + ctx["sec"][key]
        t = ctx["sec_title"][key]; l = ctx["sec_lvl_plos"][key]
        s = f"the {t} section" if l == 1 else f"the subsection “{t}”"
        if l == 1 and t in ("Introduction", "Results", "Discussion", "Conclusions", "Related work", "Materials and methods"):
            s = f"the {t} section"
        return s[0].upper() + s[1:] if kind == "Sec" else s
    raise KeyError(kind)


# ------------------------------------------------------------------------------------------- xml helpers
def w(tag):
    return qn("w:" + tag)


def mk_run(r, sz=24, font=None):
    el = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    if font:
        f = OxmlElement("w:rFonts")
        for a in ("ascii", "hAnsi", "cs", "eastAsia"): f.set(w(a), font)
        rpr.append(f)
    if r.get("b"):
        rpr.append(OxmlElement("w:b"))
    if r.get("it"):
        rpr.append(OxmlElement("w:i"))
    s = OxmlElement("w:sz"); s.set(w("val"), str(sz)); rpr.append(s)
    s2 = OxmlElement("w:szCs"); s2.set(w("val"), str(sz)); rpr.append(s2)
    if r.get("hl"):
        h = OxmlElement("w:highlight"); h.set(w("val"), "yellow"); rpr.append(h)
    if r.get("sub") or r.get("sup"):
        v = OxmlElement("w:vertAlign"); v.set(w("val"), "subscript" if r.get("sub") else "superscript"); rpr.append(v)
    el.append(rpr)
    t = OxmlElement("w:t"); t.set(qn("xml:space"), "preserve"); t.text = r["text"]; el.append(t)
    return el


def clear_runs(p):
    for ch in list(p):
        if ch.tag != w("pPr"):
            p.remove(ch)


def para_from(proto, runs, sz=24, font=None):
    p = copy.deepcopy(proto); clear_runs(p)
    for r in runs:
        p.append(mk_run(r, sz, font))
    return p


def tab_run(r_hl=False, sz=24):
    el = OxmlElement("w:r"); rpr = OxmlElement("w:rPr")
    s = OxmlElement("w:sz"); s.set(w("val"), str(sz)); rpr.append(s); el.append(rpr)
    el.append(OxmlElement("w:tab")); return el


def add_picture(doc, p_el, path, width_in):
    from docx.text.paragraph import Paragraph
    P = Paragraph(p_el, doc._body)
    P.add_run().add_picture(path, width=Inches(width_in))


def build_table(rows, hl_all, ctx, style, hl_on, sz, font, widths=None, single=False, total=9360):
    ncol = len(rows[0])
    tbl = OxmlElement("w:tbl")
    pr = OxmlElement("w:tblPr")
    tw = OxmlElement("w:tblW"); tw.set(w("w"), str(total)); tw.set(w("type"), "dxa"); pr.append(tw)
    jc = OxmlElement("w:jc"); jc.set(w("val"), "center"); pr.append(jc)
    lay = OxmlElement("w:tblLayout"); lay.set(w("type"), "fixed"); pr.append(lay)
    cm = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        e = OxmlElement("w:" + side); e.set(w("w"), "70"); e.set(w("type"), "dxa"); cm.append(e)
    pr.append(cm)
    tbl.append(pr)
    if widths is None:
        first = 0.26 if ncol > 2 else 0.4
        widths = [first] + [(1 - first) / (ncol - 1)] * (ncol - 1)
    grid = OxmlElement("w:tblGrid")
    cols = [int(total * x) for x in widths]
    for c in cols:
        g = OxmlElement("w:gridCol"); g.set(w("w"), str(c)); grid.append(g)
    tbl.append(grid)
    for ri, row in enumerate(rows):
        tr = OxmlElement("w:tr")
        trpr = OxmlElement("w:trPr"); cs = OxmlElement("w:cantSplit"); trpr.append(cs)
        if ri == 0:
            th = OxmlElement("w:tblHeader"); trpr.append(th)
        tr.append(trpr)
        for ci, cell in enumerate(row):
            tc = OxmlElement("w:tc"); tcpr = OxmlElement("w:tcPr")
            cw = OxmlElement("w:tcW"); cw.set(w("w"), str(cols[ci])); cw.set(w("type"), "dxa"); tcpr.append(cw)
            b = OxmlElement("w:tcBorders")
            if ri == 0:
                for side, s in (("top", "8"), ("bottom", "6")):
                    e = OxmlElement("w:" + side); e.set(w("val"), "single"); e.set(w("sz"), s); e.set(w("space"), "0"); e.set(w("color"), "000000"); b.append(e)
            if ri == len(rows) - 1:
                e = OxmlElement("w:bottom"); e.set(w("val"), "single"); e.set(w("sz"), "8"); e.set(w("space"), "0"); e.set(w("color"), "000000"); b.append(e)
            tcpr.append(b); tc.append(tcpr)
            p = OxmlElement("w:p"); ppr = OxmlElement("w:pPr")
            sp = OxmlElement("w:spacing"); sp.set(w("before"), "0"); sp.set(w("after"), "0")
            sp.set(w("line"), "240" if single else "276"); sp.set(w("lineRule"), "auto"); ppr.append(sp)
            j = OxmlElement("w:jc"); j.set(w("val"), "left" if ci == 0 else "center"); ppr.append(j)
            p.append(ppr)
            for r in runs_of(cell, ctx, style, hl_on, base_hl=hl_all and hl_on, base_bold=(ri == 0)):
                p.append(mk_run(r, sz, font))
            tc.append(p); tr.append(tc)
        tbl.append(tr)
    return tbl


# ------------------------------------------------------------------------------------------- equations
def render_eq_png(tex, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"mathtext.fontset": "cm"})
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, "$" + tex.replace(r"\text{-}", "-").replace(r"\|", r"\Vert ").replace(r"\le ", r"\leq ").replace(r"\left(", "(").replace(r"\right)", ")") + "$", fontsize=15)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03, transparent=True)
    plt.close(fig)
    from PIL import Image
    im = Image.open(path)
    return im.size


def omml_for(texs):
    """LaTeX list -> list of m:oMath elements (via pandoc)."""
    tmp = tempfile.mkdtemp()
    md = os.path.join(tmp, "eq.md"); out = os.path.join(tmp, "eq.docx")
    with open(md, "w", encoding="utf-8") as f:
        for t in texs:
            f.write("$$" + t + "$$\n\n")
    subprocess.run(["pandoc", md, "-o", out], check=True)
    xml = zipfile.ZipFile(out).read("word/document.xml")
    root = etree.fromstring(xml)
    res = root.findall(".//{%s}oMath" % M)
    assert len(res) == len(texs), (len(res), len(texs))
    return res


# ------------------------------------------------------------------------------------------- ORIGINAL layout
def build_orig(blocks, ctx, out, hl_on):
    doc = docx.Document(ORIG)
    body = doc.element.body
    E = list(body.iterchildren())
    sect = E[-1]
    P_BODY, P_BUL, P_H1, P_H2, P_H3 = (copy.deepcopy(E[i]) for i in (15, 23, 14, 98, 104))
    P_FIG, P_FCAP, P_TCAP, P_NOTE, P_EQ, P_ABS, P_DATA, P_REF = (copy.deepcopy(E[i]) for i in (70, 71, 54, 79, 106, 12, 366, 370))
    eq_keep = {n: copy.deepcopy(E[i]) for n, i in EQ_IDX.items()}
    endkeep = [copy.deepcopy(E[i]) for i in (361, 362, 363, 364, 365)]
    authors_h, authors_p, ref_h = (copy.deepcopy(E[i]) for i in (367, 368, 369))
    # H1 prototype: drop automatic numbering, use typed numbers like the later sections of the original
    for np_ in P_H1.iter(w("numPr")):
        np_.getparent().remove(np_)
    ind = P_H1.find(".//" + w("ind"))
    if ind is not None:
        ind.set(w("left"), "0"); ind.set(w("hanging"), "0")
    keep_front = E[:12]
    for el in E[12:-1]:
        body.remove(el)
    # abstract (replaces paragraph 12), keywords kept (13)
    abst = para_from(P_ABS, [dict(text="Abstract: ", b=True)] + runs_of(next(b for b in blocks if b["t"] == "abstract")["text"], ctx, "orig", hl_on))
    body.insert(len(keep_front), abst)
    body.insert(len(keep_front) + 1, copy.deepcopy(E[13]))
    def add(el):
        body.insert(list(body).index(sect), el)
    eqdir = os.path.join(HERE, "eqimg"); os.makedirs(eqdir, exist_ok=True)
    for b in blocks:
        t = b["t"]
        if t == "h":
            proto = {1: P_H1, 2: P_H2, 3: P_H3}[b["lvl"]]
            num = b["num"] + ("." if b["lvl"] == 1 else "")
            rs = runs_of(b["text"], ctx, "orig", hl_on, base_hl=b["hl"] and hl_on)
            first = dict(text=num + " ", b=True, hl=b["hl"] and hl_on)
            for r in rs: r["b"] = True; r["it"] = (b["lvl"] == 3)
            first["it"] = b["lvl"] == 3
            add(para_from(proto, [first] + rs))
        elif t == "p":
            add(para_from(P_BODY, runs_of(b["text"], ctx, "orig", hl_on)))
        elif t == "b":
            add(para_from(P_BUL, runs_of(b["text"], ctx, "orig", hl_on)))
        elif t == "fig":
            p = copy.deepcopy(P_FIG); clear_runs(p); add(p)
            add_picture(doc, p, os.path.join(FIGS, b["file"] + ".png"), b["width"])
            cap = [dict(text=f"Figure {b['num']}: ", b=True)] + runs_of(b["title"], ctx, "orig", hl_on)
            add(para_from(P_FCAP, cap))
            add(para_from(P_NOTE, runs_of(b["legend"], ctx, "orig", hl_on)))
        elif t == "tab":
            cap = [dict(text=f"Table {b['num']}: ", b=True, hl=b["hl"] and hl_on)] + runs_of(b["title"], ctx, "orig", hl_on, base_hl=b["hl"] and hl_on)
            add(para_from(P_TCAP, cap))
            add(build_table(b["rows"], b["hl"], ctx, "orig", hl_on, 20, None, widths=b["widths"], single=True))
            if b["note"]:
                add(para_from(P_NOTE, runs_of(b["note"], ctx, "orig", hl_on, base_hl=b["hl"] and hl_on)))
        elif t == "eqo":
            el = copy.deepcopy(eq_keep[b["n"]])
            add(el)
        elif t == "eqn":
            png = os.path.join(eqdir, b["key"] + ".png")
            wpx, hpx = render_eq_png(b["tex"], png)
            p = copy.deepcopy(P_EQ); clear_runs(p); add(p)
            p.append(tab_run())
            from docx.text.paragraph import Paragraph
            h_emu = int(hpx / 300 * 914400 * 0.82); w_emu = int(wpx / 300 * 914400 * 0.82)
            cap = int(5.0 * 914400)
            if w_emu > cap:
                h_emu = int(h_emu * cap / w_emu)
            Paragraph(p, doc._body).add_run().add_picture(png, height=Emu(h_emu))
            p.append(tab_run())
            p.append(mk_run(dict(text=f"({b['num']})", hl=hl_on)))
    # end matter
    for el in endkeep:
        add(el)
    data = next(b for b in blocks if b["t"] == "data")
    add(para_from(P_DATA, [dict(text="Data Availability Statement: ", b=True)] + runs_of(data["text"], ctx, "orig", hl_on)))
    si = next(b for b in blocks if b["t"] == "si")
    add(para_from(P_DATA, [dict(text="Supporting Information: ", b=True, hl=hl_on)] + runs_of(si["text"], ctx, "orig", hl_on)))
    add(authors_h); add(authors_p); add(ref_h)
    for key, n in sorted(ctx["cite"].items(), key=lambda kv: kv[1]):
        add(para_from(P_REF, [dict(text=f"[{n}] " + fmt_orig(REFS[key]))], sz=20))
    doc.save(out)


# ------------------------------------------------------------------------------------------- PLOS layout
FRONT = dict(
    title="Uncovering photometric bias and calibration degradation in ImageNet-pretrained lightweight vision models under distribution shifts",
    authors=[("Manav S. Sharma", "1"), ("Vijay U. Rathod", "2"), ("Vaishali R. Khandave", "3"), ("Kalpana V. Metre", "4"),
             ("Sunita B. Borse", "5"), ("Dhwanit Shah", "6"), ("Aoudumber D. Londhe", "7"), ("Milon Selvam Dennison", "8*")],
    affil=[
        "Department of Computer Engineering, Vishwakarma Institute of Technology (Affiliated to Savitribai Phule Pune University), Pune, Maharashtra, India",
        "Department of Computer Science and Engineering (Artificial Intelligence and Machine Learning), Vishwakarma Institute of Technology (Affiliated to Savitribai Phule Pune University), Pune, Maharashtra, India",
        "Department of Computer Engineering, MET’s Institute of Engineering (Affiliated to Savitribai Phule Pune University), Nashik, Maharashtra, India",
        "Department of Computer Science and Engineering, SOCSET, ITM SLS Baroda University, Gujarat, India",
        "Department of Computer Engineering, MET’s Institute of Engineering (Affiliated to Savitribai Phule Pune University), Nashik, Maharashtra, India",
        "Department of Computer Science and Business Studies, Bharati Vidyapeeth (Deemed to be University) College of Engineering Pune, Nashik, Maharashtra, India",
        "Department of Artificial Intelligence and Data Science, Vishwakarma Institute of Technology (Affiliated to Savitribai Phule Pune University), Pune, Maharashtra, India",
        "Department of Mechanical Engineering, School of Engineering and Applied Sciences, Kampala International University, Western Campus, Uganda",
    ],
    corr="milon.selvam@kiu.ac.ug (MSD)",
)
CONTRIB = ("Writing, original draft: Manav S. Sharma (MSS). Writing, review and editing: Vijay U. Rathod (VUR), Vaishali R. Khandave (VRK), "
           "Kalpana V. Metre (KVM), Sunita B. Borse (SBB), Dhwanit Shah (DS), Aoudumber D. Londhe (ADL), Milon Selvam Dennison (MSD). "
           "Conceptualization, methodology, software, validation: MSS, VUR, SBB, DS, ADL, MSD. Formal analysis: MSS, VUR, VRK, KVM, SBB, DS, ADL. "
           "Investigation: MSS, VUR, VRK, KVM, SBB, DS, ADL, MSD. Resources: KVM, SBB, MSD. Data curation: MSS, VUR, DS, ADL. "
           "Visualization: VUR, VRK, KVM, SBB. Supervision: VUR, ADL, MSD. Project administration: VUR, VRK, KVM, MSD.")


def plos_doc():
    doc = docx.Document()
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"; st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    pf = st.paragraph_format; pf.line_spacing_rule = WD_LINE_SPACING.DOUBLE; pf.space_after = Pt(0); pf.space_before = Pt(0)
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    for a in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, a, Inches(1))
    ln = OxmlElement("w:lnNumType"); ln.set(w("countBy"), "1"); ln.set(w("restart"), "continuous"); ln.set(w("distance"), "360")
    sec._sectPr.append(ln)
    # page number in footer
    fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for kind, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        r = OxmlElement("w:r")
        if kind:
            fc = OxmlElement("w:fldChar"); fc.set(w("fldCharType"), kind); r.append(fc)
        else:
            it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = txt; r.append(it)
        fp._p.append(r)
    return doc


def plos_para(doc, runs, sz=24, align=None, indent_first=False, keep=False, space_before=0, space_after=0, hanging=None):
    p = doc.add_paragraph()
    if align: p.alignment = align
    pf = p.paragraph_format
    if indent_first: pf.first_line_indent = Inches(0.3)
    if hanging is not None:
        pf.left_indent = Inches(hanging); pf.first_line_indent = Inches(-hanging)
    pf.space_before = Pt(space_before); pf.space_after = Pt(space_after)
    if keep: pf.keep_with_next = True
    for r in runs:
        p._p.append(mk_run(r, sz))
    return p


def build_plos(blocks, ctx, out, hl_on, omml):
    doc = plos_doc()
    H = {1: 36, 2: 32, 3: 28}
    plos_para(doc, [dict(text=FRONT["title"], b=True)], sz=36, space_after=12)
    rs = []
    for i, (name, sup) in enumerate(FRONT["authors"]):
        rs.append(dict(text=name)); rs.append(dict(text=sup, sup=True))
        if i < len(FRONT["authors"]) - 1: rs.append(dict(text=", "))
    plos_para(doc, rs, space_after=12)
    for i, a in enumerate(FRONT["affil"], 1):
        plos_para(doc, [dict(text=str(i), sup=True), dict(text=" " + a)])
    plos_para(doc, [dict(text="")])
    plos_para(doc, [dict(text="* Corresponding author")])
    plos_para(doc, [dict(text="E-mail: " + FRONT["corr"])])
    plos_para(doc, [dict(text="Abstract", b=True)], sz=H[1], space_before=12, keep=True)
    plos_para(doc, runs_of(next(b for b in blocks if b["t"] == "abstract")["text"], ctx, "plos", hl_on))
    eqi = 0
    for b in blocks:
        t = b["t"]
        if t == "h":
            title = b["alt"] or b["text"]
            rs = runs_of(title, ctx, "plos", hl_on, base_hl=b["hl"] and hl_on)
            for r in rs: r["b"] = True
            plos_para(doc, rs, sz=H[b["plos_lvl"]], keep=True, space_before=12 if b["plos_lvl"] == 1 else 6)
        elif t == "p":
            plos_para(doc, runs_of(b["text"], ctx, "plos", hl_on))
        elif t == "b":
            p = plos_para(doc, [dict(text="•\t")] + runs_of(b["text"], ctx, "plos", hl_on), hanging=0.3)
        elif t == "fig":
            rs = [dict(text=f"Fig {b['num']}. ", b=True)] + [dict(r, b=True) for r in runs_of(b["title"].rstrip(".") , ctx, "plos", hl_on)]
            rs.append(dict(text=". ", b=True, hl=rs[-1]["hl"]))
            rs += runs_of(b["legend"], ctx, "plos", hl_on)
            plos_para(doc, rs, space_before=6, space_after=6)
        elif t == "tab":
            hl_all = b["hl"] and hl_on
            rs = [dict(text=f"Table {b['num']}. ", b=True, hl=hl_all)] + [dict(r, b=True) for r in runs_of(b["title"].rstrip("."), ctx, "plos", hl_on, base_hl=hl_all)]
            rs.append(dict(text=".", b=True, hl=rs[-1]["hl"]))
            plos_para(doc, rs, keep=True, space_before=6)
            doc.element.body.insert(len(doc.element.body) - 1, build_table(b["rows"], b["hl"], ctx, "plos", hl_on, 18, "Times New Roman", widths=b["widths"], single=True))
            if b["note"]:
                plos_para(doc, runs_of(b["note"], ctx, "plos", hl_on, base_hl=hl_all), sz=20, space_after=6)
        elif t in ("eqo", "eqn"):
            om = copy.deepcopy(omml[eqi]); eqi += 1
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.tab_stops.add_tab_stop(Inches(3.25), alignment=1); pf.tab_stops.add_tab_stop(Inches(6.5), alignment=2)
            p._p.append(tab_run()); p._p.append(om); p._p.append(tab_run())
            p._p.append(mk_run(dict(text=f"({b['num']})", hl=(t == "eqn") and hl_on)))
    plos_para(doc, [dict(text="References", b=True)], sz=H[1], keep=True, space_before=12)
    for key, n in sorted(ctx["cite"].items(), key=lambda kv: kv[1]):
        plos_para(doc, [dict(text=f"{n}.\t" + fmt_plos(REFS[key]))], hanging=0.4)
    si = next(b for b in blocks if b["t"] == "si")
    plos_para(doc, [dict(text="Supporting information", b=True, hl=hl_on)], sz=H[1], keep=True, space_before=12)
    plos_para(doc, runs_of(si["text"], ctx, "plos", hl_on))
    doc.save(out)


if __name__ == "__main__":
    outdir = sys.argv[1]; os.makedirs(outdir, exist_ok=True)
    blocks = parse(os.path.join(HERE, "ms.txt"))
    ctx = number(blocks)
    texs = []
    for b in blocks:
        if b["t"] == "eqo": texs.append(EQ_TEX[b["n"]])
        elif b["t"] == "eqn": texs.append(b["tex"])
    omml = omml_for(texs)
    build_orig(blocks, ctx, os.path.join(outdir, "orig_highlighted.docx"), True)
    build_orig(blocks, ctx, os.path.join(outdir, "orig_clean.docx"), False)
    build_plos(blocks, ctx, os.path.join(outdir, "plos_highlighted.docx"), True, omml)
    build_plos(blocks, ctx, os.path.join(outdir, "plos_clean.docx"), False, omml)
    print("figures", len(ctx["fig"]), "tables", len(ctx["tab"]), "refs", len(ctx["cite"]))
