"""Generate jobs/R01c.jsonl: the one R01b job that failed (the STL-10 style pool) re-run with a labelled
STL-10 copy. The job id stays `R01b__ext_style` so that validate/ingest of R01b see it as the missing job;
its output is merged with R01b's into the `tlcnn-cache-ext` dataset by the publisher notebook.
usage: python tools/make_R01c.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)

with open(os.path.join(REV, 'jobs', 'R01b.jsonl'), encoding='utf-8') as f:
    jobs = [json.loads(line) for line in f if line.strip()]
job = next(j for j in jobs if j.get('cache') == 'ext_style')
job['notes'] = ('R01b job re-run alone with a labelled STL-10 copy (the first copy had no labels); '
                + job['notes'])
with open(os.path.join(REV, 'jobs', 'R01c.jsonl'), 'w', newline='\n', encoding='utf-8') as f:
    f.write(json.dumps(job, sort_keys=True) + '\n')
print('wrote jobs/R01c.jsonl: 1 job')
