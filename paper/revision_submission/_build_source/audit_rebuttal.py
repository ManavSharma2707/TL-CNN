"""Check that every location the rebuttal points to exists in the highlighted manuscript and carries highlighted changes.
usage: python audit_rebuttal.py <orig_highlighted.docx> <S1_File.docx>"""
import re, sys
import docx
from docx.oxml.ns import qn

ms_path, si_path = sys.argv[1], sys.argv[2]
d = docx.Document(ms_path)
sec_hl, sec_title, tables, figs, eqs = {}, {}, {}, {}, {}
cur = "0"
HEAD = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+(.+)$")
for el in d.element.body.iterchildren():
    if el.tag == qn("w:tbl"):
        hl = any(True for _ in el.iter(qn("w:highlight")))
        sec_hl[cur] = sec_hl.get(cur, 0) + (1 if hl else 0)
        continue
    if el.tag != qn("w:p"):
        continue
    t = "".join(x.text or "" for x in el.iter(qn("w:t"))).strip()
    hl = any(True for _ in el.iter(qn("w:highlight")))
    runs_bold = [r.find(qn("w:rPr")) for r in el.iter(qn("w:r"))]
    m = HEAD.match(t)
    if m and len(t) < 110 and all(rp is not None and rp.find(qn("w:b")) is not None for rp in runs_bold if rp is not None) and not t.startswith(("Figure", "Table")):
        cur = m.group(1); sec_title[cur] = m.group(2).strip(); sec_hl.setdefault(cur, 0)
        if hl: sec_hl[cur] += 1
        continue
    if hl: sec_hl[cur] = sec_hl.get(cur, 0) + 1
    fm = re.match(r"Figure (\d+):", t); tm = re.match(r"Table (\d+):", t); em = re.search(r"\((\d+)\)$", t)
    if fm: figs[int(fm.group(1))] = cur
    if tm: tables[int(tm.group(1))] = cur
    if em and len(t) < 8: eqs[int(em.group(1))] = cur

si = "\n".join(p.text for p in docx.Document(si_path).paragraphs)
si_tabs = set(re.findall(r"Table ([A-H])\.", si)); si_figs = set(re.findall(r"Fig ([A-J])\.", si))

rb = open("build_rebuttal.py", encoding="utf-8").read()
problems, n = [], 0
for line in re.findall(r"\*\*Changes:\*\*(.*?)(?<!\\)\"", rb):
    line = line.replace('\\"', '"')
    n += 1
    for s in re.findall(r"Sections? ([\d.]+(?:(?:, | and )[\d.]+)*)", line):
        for num in re.split(r", | and ", s):
            num = num.rstrip(".")
            if num not in sec_title and num not in ("1", "2", "3", "4", "5", "6"):
                problems.append(f"section {num} does not exist  <- {line[:80]}")
            elif sec_hl.get(num, 0) == 0 and not any(k.startswith(num + ".") and sec_hl.get(k, 0) for k in sec_hl):
                problems.append(f"section {num} has no highlighted change  <- {line[:80]}")
    for q in re.findall(r'Section ([\d.]+) "([^"]+)"', line):
        if sec_title.get(q[0]) != q[1]:
            problems.append(f'title mismatch: Section {q[0]} is "{sec_title.get(q[0])}", rebuttal says "{q[1]}"')
    for t in re.findall(r"Tables? (\d+)", line):
        if int(t) not in tables: problems.append(f"Table {t} missing")
    for a, b in re.findall(r"Figs? (\d+)(?: to | and )?(\d+)?", line):
        for f in filter(None, (a, b)):
            if int(f) not in figs: problems.append(f"Fig {f} missing")
    for e in re.findall(r"Eq (\d+)", line):
        if int(e) not in eqs: problems.append(f"Eq {e} missing")
    for grp in re.findall(r"S1 File, ((?:Tables?|Figs?) [A-J](?:(?:, | and )(?:Tables? |Figs? )?[A-J])*)", line):
        kind = "T" if grp.startswith("Table") else "F"
        for x in re.findall(r"\b([A-J])\b", grp):
            if (kind == "T" and x not in si_tabs) or (kind == "F" and x not in si_figs):
                problems.append(f"S1 {kind}{x} missing")

print(f"change pointers checked: {n}")
print(f"sections: {len(sec_title)}, tables {sorted(tables)}, figs {sorted(figs)}, eqs {sorted(eqs)}")
print("sections with highlighted changes:", sum(1 for k in sec_title if sec_hl.get(k, 0)), "of", len(sec_title))
print("sections WITHOUT highlighted changes:", [f"{k} {sec_title[k]}" for k in sec_title if not sec_hl.get(k, 0)])
print("problems:", len(problems))
for p in problems: print("  -", p)
