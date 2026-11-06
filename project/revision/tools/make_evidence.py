"""S15: write results/evidence/<ID>.md for every REVIEWER_MAP row (+ INDEX.md).

Each digest has: the comment (from REVIEWER_MAP / MEMORY section B), a verdict (supported / partially supported / not supported / reframed / not applicable),
the key numbers as short statements, the EXACT CSV rows behind them (queried from results/merged at generation time, so they cannot drift from the
tables), the figure / table files, and the caveats. The prose is written once here; every number in the 'Backing rows' tables is read from the CSVs.
usage: python tools/make_evidence.py
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
RES = os.path.join(REV, 'results')
MERGED, FIGS, EVID = os.path.join(RES, 'merged'), os.path.join(RES, 'figures'), os.path.join(RES, 'evidence')
CTX = os.path.join(os.path.dirname(os.path.dirname(REV)), 'Context', 'revision', 'context')
sys.path.insert(0, HERE)
from evidence_spec import SPEC, OOD_FILES  # noqa: E402


def fmt(v):
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return ''
        return f'{v:.4g}' if abs(v) < 1e5 else f'{v:.3e}'
    return str(v)


def read_csv(name):
    if name == '@ood':
        return pd.concat([pd.read_csv(os.path.join(MERGED, f)) for f in OOD_FILES], ignore_index=True)
    return pd.read_csv(os.path.join(MERGED, name))


def table(csv, query, cols, n=40):
    df = read_csv(csv)
    if query:
        df = df.query(query, engine='python')
    if df.empty:
        raise ValueError(f'{csv}: query {query!r} matched no rows')
    df = df[cols].head(n)
    head = '| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n'
    body = '\n'.join('| ' + ' | '.join(fmt(v) for v in r) + ' |' for r in df.itertuples(index=False))
    return head + body + '\n'


def comments():
    out = {}
    for l in open(os.path.join(CTX, 'REVIEWER_MAP.md'), encoding='utf-8'):
        m = re.match(r'\| (R\d[\w.]*) \| (.*?) \| (.*?) \| (.*?) \| `evidence/(.*?)` \| (.*?) \| (.*?) \|', l)
        if m:
            out[m.group(1)] = {'comment': m.group(2), 'experiments': m.group(3), 'acceptance': m.group(6)}
    for l in open(os.path.join(CTX, 'MEMORY.md'), encoding='utf-8'):
        m = re.match(r'\| (B\d+) \| (.*?) \| (.*?) \| (.*?) \|$', l.strip())
        if m:
            out[m.group(1)] = {'comment': f'{m.group(2)}: {m.group(3)}', 'experiments': m.group(4), 'acceptance': ''}
    return out


def render(key, spec, com):
    ids = spec.get('ids', [key])
    parts = [f'# {", ".join(ids)} — {spec["title"]}\n']
    for i in ids:
        c = com.get(i, {})
        parts.append(f'**Comment ({i}):** {c.get("comment", spec.get("comment", ""))}\n')
        if c.get('experiments'):
            parts.append(f'**Experiments:** {c["experiments"]}\n')
    parts.append(f'**Verdict:** {spec["verdict"]}\n')
    parts.append('## Key numbers\n' + '\n'.join(f'- {b}' for b in spec['numbers']) + '\n')
    if spec.get('rows'):
        parts.append('## Backing rows (read from the CSVs at generation time)\n')
        for csv, query, cols, label in spec['rows']:
            parts.append(f'**{label}** — `results/merged/{csv}`' + (f', filter `{query}`' if query else '') + '\n\n' + table(csv, query, cols))
    parts.append('## Files\n' + '\n'.join(f'- `{f}`' for f in spec['files']) + '\n')
    parts.append('## Caveats\n' + '\n'.join(f'- {c}' for c in spec['caveats']) + '\n')
    return '\n'.join(parts)


def main():
    os.makedirs(EVID, exist_ok=True)
    com = comments()
    index = ['# Evidence index\n', 'One digest per REVIEWER_MAP row (rows R2.0a-e share `R2.0.md`). Verdict vocabulary: supported / partially supported / not supported / reframed / not applicable.\n',
             '| File | Rows | Verdict |', '|---|---|---|']
    for key, spec in SPEC.items():
        text = render(key, spec, com)
        for f in spec['files']:
            if f.startswith('results/figures/') and not glob.glob(os.path.join(REV, f.replace('*', '*'))):
                raise FileNotFoundError(f'{key}: listed figure {f} does not exist')
        open(os.path.join(EVID, f'{key}.md'), 'w', encoding='utf-8', newline='\n').write(text)
        index.append(f'| [{key}.md]({key}.md) | {", ".join(spec.get("ids", [key]))} | {spec["verdict"].split(" — ")[0]} |')
    open(os.path.join(EVID, 'INDEX.md'), 'w', encoding='utf-8', newline='\n').write('\n'.join(index) + '\n')
    print(f'wrote {len(SPEC)} digests + INDEX.md to {EVID}')


if __name__ == '__main__':
    main()
