"""Generate jobs/R01d.jsonl: the R01b ExDark job (index of the 2,853 Boat/Car/Cat/Dog images with lighting type and
noise sigma-hat, `exdark4_index.csv`) run alone. R01b completed 7/7 but Kaggle did not keep its output files (only an
empty `_output_.zip`; the run wrote ~150k PNGs), and every bank notebook needs this one small file from `tlcnn-cache-ext`.
The job id stays `R01b__ext_exdark`; the publisher merges this output with R01c's into `tlcnn-cache-ext`.
usage: python tools/make_R01d.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)

with open(os.path.join(REV, 'jobs', 'R01b.jsonl'), encoding='utf-8') as f:
    jobs = [json.loads(line) for line in f if line.strip()]
job = next(j for j in jobs if j.get('cache') == 'ext_exdark')
job['notes'] = ('R01b job re-run alone because the R01b output was not kept by Kaggle; '
                + job['notes'])
with open(os.path.join(REV, 'jobs', 'R01d.jsonl'), 'w', newline='\n', encoding='utf-8') as f:
    f.write(json.dumps(job, sort_keys=True) + '\n')
print('wrote jobs/R01d.jsonl: 1 job')
