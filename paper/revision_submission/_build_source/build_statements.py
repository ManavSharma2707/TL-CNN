"""Statements that PLOS ONE collects in the submission system rather than in the manuscript file.
usage: python build_statements.py <out.docx>"""
import os, re, sys
import docx
from docx.shared import Pt, Inches
from docx.oxml.ns import qn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build as B

ms = open(os.path.join(HERE, "ms.txt"), encoding="utf-8").read()
data = re.sub(r"\{\+|\+\}", "", re.search(r"^DATA (.*)$", ms, re.M).group(1))

doc = docx.Document()
st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(12)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
for a in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(doc.sections[0], a, Inches(1))


def head(t):
    p = doc.add_paragraph(); r = p.add_run(t); r.bold = True; r.font.size = Pt(13)


def para(t, italic=False):
    p = doc.add_paragraph(); r = p.add_run(t); r.italic = italic


head("Statements for the PLOS ONE submission system")
para("PLOS ONE collects the following statements in the online submission form rather than in the manuscript file, "
     "so they do not appear in the PLOS-formatted manuscript. Paste each one into the matching field. "
     "Make the GitHub repository public before submitting.", italic=True)
head("Data Availability Statement")
para(data)
head("Financial Disclosure (Funding)")
para("The authors received no specific funding for this work.")
head("Competing Interests")
para("The authors have declared that no competing interests exist.")
head("Author Contributions (CRediT)")
para(B.CONTRIB)
doc.save(sys.argv[1])
print("saved")
