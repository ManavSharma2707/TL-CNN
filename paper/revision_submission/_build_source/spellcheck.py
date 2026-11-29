"""Spell-check documents with Microsoft Word, one lookup per distinct word (fast).
Word uses its default dictionary, so British spellings and proper names are listed too; read the list by eye.
usage: python spellcheck.py file1.docx [file2.docx ...]"""
import re, sys, subprocess, os, docx
words = set()
for f in sys.argv[1:]:
    d = docx.Document(f)
    t = ' '.join(p.text for p in d.paragraphs)
    for tb in d.tables:
        for r in tb.rows:
            for c in r.cells:
                t += ' ' + c.text
    words |= set(re.findall(r"[A-Za-z][a-z]{2,}", t))
words = sorted(words)
sp = os.path.join(os.environ['TEMP'], 'wl.txt')
open(sp, 'w', encoding='utf-8').write('\n'.join(words))
out = os.path.join(os.environ['TEMP'], 'wl_bad.txt')
ps = (f"$w=New-Object -ComObject Word.Application; $d=$w.Documents.Add(); $bad=@(); "
      f"foreach($x in Get-Content -Encoding utf8 '{sp}'){{ if(-not $w.CheckSpelling($x)){{ $bad+=$x }} }}; "
      f"$bad | Out-File -Encoding utf8 '{out}'; $d.Close([ref]0); $w.Quit()")
subprocess.run(['powershell', '-NoProfile', '-Command', ps], check=True)
print(len(words), 'unique words')
print(open(out, encoding='utf-8-sig').read().replace('\n', ', '))
