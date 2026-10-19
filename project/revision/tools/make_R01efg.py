"""Generate jobs/R01e.jsonl, R01f.jsonl, R01g.jsonl: the R01b jobs whose output Kaggle did not keep (the run wrote
~150k PNGs in one output and the listing ended up as one empty archive), split into three notebooks so that no
output is that large. Job ids stay those of R01b so validate/ingest see them as R01b's jobs.
  R01e  ext_tin_split                                     (X6b split, small files)
  R01f  ext_gtsrb + ext_cstyle__gtsrb                     (GTSRB index + 75 folders of 1,000 C-style PNGs, X6a)
  R01g  ext_food  + ext_cstyle__food                      (Food-disjoint index + 75 folders of 1,000 PNGs, X6a)
The C-style jobs read the index written by the job before them, hence one notebook per pair.
usage: python tools/make_R01efg.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)

with open(os.path.join(REV, 'jobs', 'R01b.jsonl'), encoding='utf-8') as f:
    by_id = {j['job_id']: j for j in (json.loads(l) for l in f if l.strip())}
PLAN = {'R01e': ['R01b__ext_tin_split'],
        'R01f': ['R01b__ext_gtsrb', 'R01b__ext_cstyle__gtsrb'],
        'R01g': ['R01b__ext_food', 'R01b__ext_cstyle__food']}
for nb, ids in PLAN.items():
    with open(os.path.join(REV, 'jobs', f'{nb}.jsonl'), 'w', newline='\n', encoding='utf-8') as f:
        for i in ids:
            f.write(json.dumps(by_id[i], sort_keys=True) + '\n')
    print(f'wrote jobs/{nb}.jsonl: {len(ids)} job(s)')
