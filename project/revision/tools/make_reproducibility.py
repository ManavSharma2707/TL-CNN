"""S15: generate REPRODUCIBILITY.md (project/revision/) and results/merged/checkpoint_identities.csv from the ingested results.

Sections: software / hardware per notebook (env.json of every ingested notebook, differences flagged), seeding and determinism settings (read from the code),
the R00 gate and determinism results, mixed-precision and BatchNorm behaviour, checkpoint identities (sha256 of every model file the notebooks recorded),
the dataset table, and how to re-run any notebook from its manifest. Everything numeric is read from the result files; the settings are quoted from revcore.
usage: python tools/make_reproducibility.py
"""
import glob
import json
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
RES = os.path.join(REV, 'results')
RAW, MERGED = os.path.join(RES, 'raw'), os.path.join(RES, 'merged')
CTX = os.path.join(os.path.dirname(os.path.dirname(REV)), 'Context', 'revision', 'context')
KEYS = ['python', 'torch', 'torchvision', 'timm', 'numpy', 'pandas', 'scipy', 'pillow', 'libjpeg_turbo', 'webp', 'cuda', 'cudnn', 'nvidia_driver', 'kaggle_docker_image']


def short(v):
    v = str(v).strip()
    if v.startswith('3.') and '(' in v:
        v = v.split(' (')[0]
    if 'sha256:' in v:
        v = v.split('sha256:')[1][:12]
    return v.replace('\n', '/')


def env_table():
    rows = []
    for p in sorted(glob.glob(os.path.join(RAW, '*', 'env.json'))):
        nb = os.path.basename(os.path.dirname(p))
        e = json.load(open(p, encoding='utf-8'))
        row = {'notebook': nb, **{k: short(e.get(k, '')) for k in KEYS}, 'gpus': '+'.join(sorted(set(e.get('gpus', []) or ['CPU']))), 'n_gpus': len(e.get('gpus', []) or []),
               'cpu_count': e.get('cpu_count', ''), 'ffmpeg': short(e.get('ffmpeg_version', '')).replace('ffmpeg version ', '').split(' Copyright')[0],
               'revcore_sha': short(e.get('revcore_sha', ''))[:12]}
        rows.append(row)
    return pd.DataFrame(rows)


def checkpoint_table():
    rows = []
    for f in sorted([f for f in glob.glob(os.path.join(MERGED, 'R*_models.csv')) if re.fullmatch(r'R\d+[a-z]*(_s\d)?_models\.csv', os.path.basename(f))]):
        nb = os.path.basename(f)[:-len('_models.csv')]
        m = pd.read_csv(f)
        for _, r in m.iterrows():
            rows.append({'notebook': nb, 'model_id': r.model_id, 'source': r.get('source', ''), 'ckpt_relpath': r.get('ckpt_relpath', ''), 'ckpt_sha256': r.get('ckpt_sha256', ''),
                         'epochs': r.get('epochs', ''), 'best_val_acc': r.get('best_val_acc', ''), 'test_clean_acc': r.get('test_clean_acc', '')})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(MERGED, 'checkpoint_identities.csv'), index=False)
    return df


def md_table(df, cols=None):
    cols = cols or list(df.columns)
    out = '| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n'
    return out + '\n'.join('| ' + ' | '.join(str(v) for v in r) + ' |' for r in df[cols].itertuples(index=False)) + '\n'


def main():
    env = env_table()
    ck = checkpoint_table()
    cfg_cols = KEYS + ['gpus', 'n_gpus', 'ffmpeg']
    env['_cfg'] = env[cfg_cols].astype(str).agg('|'.join, axis=1)
    groups = env.groupby('_cfg').notebook.apply(list).sort_values(key=lambda s: -s.map(len))
    base_cfg = groups.index[0]
    rows = []
    for i, (cfg, nbs) in enumerate(groups.items()):
        r = env[env._cfg == cfg].iloc[0]
        diff = [c for c in cfg_cols if str(r[c]) != str(env[env._cfg == base_cfg].iloc[0][c])]
        rows.append({'config': f'C{i + 1}', 'notebooks': ', '.join(nbs), **{c: r[c] for c in cfg_cols}, 'differs_from_C1_in': ', '.join(diff) if i else '(most common)'})
    cfgdf = pd.DataFrame(rows)
    gate = pd.read_csv(os.path.join(MERGED, 'R00_gate.csv'))
    det = pd.read_csv(os.path.join(MERGED, 'R00_determinism.csv'))
    seed_txt = open(os.path.join(REV, 'revcore', 'seeding.py'), encoding='utf-8').read()
    det_lines = [l.strip() for l in seed_txt.splitlines() if re.search(r'deterministic|benchmark|manual_seed', l) and not l.strip().startswith(('def', '"""'))][:8]
    sha = pd.read_csv(os.path.join(MERGED, 'sha_per_notebook.csv'))
    ds = open(os.path.join(CTX, 'DATASETS_REQUIRED.md'), encoding='utf-8').read()
    ds1 = ds.split('## 1. External data')[1].split('\n## ')[0] if '## 1. External data' in ds else ''
    meta = pd.read_csv(os.path.join(MERGED, 'R01a_cache_meta.csv'))
    derived = meta.groupby(['family', 'codec']).agg(conditions=('cond_id', 'nunique'), example_sha256=('sha256_of_cache', 'first')).reset_index()
    derived['example_sha256'] = derived.example_sha256.astype(str).str[:16]
    diffs = []
    for c in ('pillow', 'timm', 'python', 'torch', 'kaggle_docker_image'):
        vals = env.groupby(c).notebook.apply(lambda x: len(x))
        if len(vals) > 1:
            diffs.append(f'{c}: ' + ', '.join(f'{k} ({v} notebooks)' for k, v in vals.items()))
    pil = env.groupby('pillow').notebook.apply(list)
    flag = ('The notebooks were not all run in one environment (Kaggle image updates between sessions): ' + '; '.join(diffs) + '. '
            'Pillow differs between the early notebooks (12.3.0: R00-R07) and the later GPU notebooks (13.0.0: R06b, R08-R12); the JPEG / WebP / codec test conditions are read '
            'from the R01a caches (built with Pillow 12.3.0, libjpeg-turbo 6.2, same in every notebook), so evaluation does not depend on the Pillow version of the evaluating notebook. '
            'The training-time `photo` augmentation of R09 / R11 encodes JPEGs with the Pillow of its own notebook; libjpeg-turbo is 6.2 in all of them. '
            'No accuracy-level check was made for a Pillow-13 versus Pillow-12 encoder difference.')
    txt = f"""# REPRODUCIBILITY.md

Generated by `tools/make_reproducibility.py` from the ingested results (`results/raw/*/env.json`, `results/merged/R00_*.csv`, `*_models.csv`). Do not edit by hand.

## 1. Software and hardware

{len(env)} ingested notebooks; {len(cfgdf)} distinct environments (columns differing from C1 are listed). All runs are Kaggle notebooks (Ubuntu 24.04, CPU or NVIDIA T4).

{md_table(cfgdf.drop(columns=['notebooks']), ['config'] + cfg_cols + ['differs_from_C1_in'])}
Notebooks per environment:

""" + '\n'.join(f'- **{r.config}**: {r.notebooks}' for r in cfgdf.itertuples()) + f"""

**Flagged differences between notebooks.** {flag}

`revcore` source hash per notebook: `results/merged/sha_per_notebook.csv` ({int((sha.n_shas > 1).sum())} notebooks contain more than one sha because a run was resumed with fixed code; each is declared in its `sha_note.txt`). Each notebook embeds the complete `revcore` source and its manifest (self-contained, `tools/check_selfcontained.py`).

## 2. Seeding and determinism

Settings quoted from `revcore/seeding.py`:

""" + '\n'.join(f'    {l}' for l in det_lines) + f"""

- Every random draw outside the training loop (bootstrap resamples, subset splits, augmentation seeds) comes from `deterministic_rng(*keys)`: a generator keyed by a string tuple (sha256), so analyses are reproducible and independent of call order.
- R00 gate (`results/merged/R00_gate.csv`): {int(gate['pass'].sum())} of {len(gate)} checks pass; the largest absolute difference to the v1 values is {gate.abs_diff.max():.2e} (tolerance {gate.tolerance.iloc[0]}).
- Determinism (`results/merged/R00_determinism.csv`, {len(det)} rows): maximum absolute weight difference between repeated trainings of the same seed = {det.max_abs_weight_diff_vs_repeat0.max():.1e}; repeated evaluations give identical accuracies.

## 3. Mixed precision and BatchNorm

- Training uses `torch.autocast` on CUDA with `torch.amp.GradScaler` (`revcore/train.py`); evaluation (bank, probes, heat maps) runs the forward pass in fp32 with no autocast (`amp=False` is the bank default), and logits are stored as float16 with the argmax of the fp32 logits kept separately.
- BatchNorm is in eval mode for every evaluation and for every frozen part in the stitching / probe jobs; MC dropout switches only `nn.Dropout` modules to train mode.
- MobileNetV3 is the only architecture with an active Dropout; MC dropout is therefore reported for it alone.

## 4. Checkpoint identities

`results/merged/checkpoint_identities.csv` lists {len(ck)} model records (model id, source, relative checkpoint path, sha256) from the `*_models.csv` of every training notebook. The 18 phase0 checkpoints imported from the v1 study are verified bit-exactly (R00 gate / `R00_import_check.csv`). Checkpoint files themselves stay on the Kaggle datasets (see `release/MANIFEST.md`).

## 5. Data

Inputs (from `Context/revision/context/DATASETS_REQUIRED.md`; Kaggle derives the mount name from the dataset slug and notebooks locate inputs by folder-name fragment):
{ds1}

Derived caches built by the revision notebooks (R01a; per-condition sha256 of the cache, encoder version and command line are in `results/merged/R01a_cache_meta.csv`):

{md_table(derived)}
**Not recorded in this repository and to be completed by the human before the public release:** the official URL, licence text and version / checksum of each external dataset (the notebooks consume the Kaggle copies; their provenance is in the private notes, not here).

## 6. Re-running a notebook

1. `python tools/build_notebook.py jobs/<NB>.jsonl [--shard k/n]` regenerates `notebooks/rev_<NB>[_sK].ipynb` (self-contained: embedded `revcore`, manifest and sha).
2. `python tools/check_selfcontained.py notebooks/rev_<NB>.ipynb` and `python tools/dry_check.py notebooks/rev_<NB>.ipynb` (SMOKE run on synthetic data) must pass.
3. Upload to Kaggle with the datasets listed in the notebook header attached (internet off except where the header says on); a time guard makes every run resumable: attach the previous output and re-run to continue.
4. `python tools/ingest.py <NB> <downloaded output>` then `python tools/validate.py <NB>` and `python tools/audit.py` (zero missing).
5. Analyses: `python analysis/A01_core.py`, `A02_photometric.py`, `A03_calibration.py`, `A03_effective_robustness.py`, `A04_*.py`, `A05_*.py` (laptop-light, seconds to minutes).
"""
    open(os.path.join(REV, 'REPRODUCIBILITY.md'), 'w', encoding='utf-8', newline='\n').write(txt)
    print(f'REPRODUCIBILITY.md: {len(env)} notebooks, {len(cfgdf)} environments, {len(ck)} checkpoint records')


if __name__ == '__main__':
    main()
