"""Render .docx files to PDF with the installed Microsoft Word and print page counts.
usage: python topdf.py file1.docx [file2.docx ...]"""
import os, subprocess, sys
import fitz

for f in sys.argv[1:]:
    src = os.path.abspath(f)
    pdf = os.path.splitext(src)[0] + ".pdf"
    cmd = ("$w = New-Object -ComObject Word.Application; $w.Visible = $false; "
           f"$d = $w.Documents.Open('{src}', $false, $true); "
           f"$d.SaveAs([ref]'{pdf}', [ref]17); $d.Close([ref]0); $w.Quit()")
    subprocess.run(["powershell", "-NoProfile", "-Command", cmd], check=True)
    print(os.path.basename(f), fitz.open(pdf).page_count, "pages")
