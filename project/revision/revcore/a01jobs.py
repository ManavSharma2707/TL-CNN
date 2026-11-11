"""`a01` job (S10; EXPERIMENTS X1-X3): the image-level part of analysis A01 on the logit bank of ONE architecture (CPU only).

The per-seed numbers of the X2 battery (paired t, Wilcoxon, d_z, BCa, Holm, ...) are computed offline from the small
`metrics.csv` tables of the bank notebooks. What needs the logits themselves is done here, once per architecture:

  what = cells   every core condition x model: the full metric set of RESULTS_SCHEMA `A01_core_metrics.csv`
                 (acc, top5, ece15, adaece15, dece_l2, nll, brier, conf_wrong, conf_right, aurc, acc_cov80)
  what = ood     X3: AUROC / AUPR-in / AUPR-out / FPR@95 for MSP, energy and max-logit of every model against CIFAR-100,
                 SVHN and DTD (ID = clean test), and the hierarchical (seed x image) bootstrap (B = 10,000) of the AUROC difference
  what = hboot   X2 step 5 and 8: hierarchical bootstrap of the pretrained - scratch difference of clean accuracy, JPEG-q5
                 accuracy, the 75 corruption cells, the 15 per-corruption errors, mCE, both relative mCEs and ECE, and the
                 exact McNemar test per seed (combined by Fisher's method) for the same conditions

Inputs: the attached bank dataset (`<...>/bank/<arch>/<cond_id>.npz`, 20 models = 10 core seeds x {pre, scr}).
Outputs per job: a01_cells.csv | a01_ood.csv + a01_ood_hboot.csv | a01_hboot.csv + a01_mcnemar.csv. Every row carries job_id,
model_id, revcore_sha, seed and n_images (rows that summarise a pair of regimes carry model_id `agg__<arch>__pre-scr`).

SMOKE: a small synthetic bank (3 seeds, 160 images, 3 corruptions) is written first and read by the same code.
"""
import os

import numpy as np
import pandas as pd

from . import config, evalbank, metrics, stats
from .conditions import get as get_condition
from .jobs import model_id as make_model_id
from .seeding import deterministic_rng

B_HEADLINE = 10000          # hierarchical bootstrap replicates (EXPERIMENTS X2 step 5: 10,000 for the headline numbers)
B_OOD = 10000               # OOD AUROC is in the headline family of X2 (step 6c)
HEAD_CONDS = ['clean_test', 'jpeg128_pil420_q005']
OOD_SOURCES = ['ood_c100', 'ood_svhn', 'ood_dtd']
OOD_SCORES = ['msp', 'energy', 'maxlogit']
OOD_BOOT_SCORES = ['msp', 'energy']
SEVERITIES = [1, 2, 3, 4, 5]
N_BINS = metrics.N_BINS
SMOKE_N = 160


def corruptions():
    return config.CIFAR10C_CORRUPTIONS[:3] if config.SMOKE else config.CIFAR10C_CORRUPTIONS


def cell_id(corr, sev):
    return f'c10c_{corr}_s{sev}'


def unit_conditions():
    """The conditions of the hierarchical bootstrap: clean, JPEG q5 @128 and the corruption x severity cells."""
    return HEAD_CONDS + [cell_id(c, s) for c in corruptions() for s in SEVERITIES]


def cells_conditions():
    if config.SMOKE:
        return unit_conditions() + ['clean_val']
    return [c for c in evalbank.profile_conditions('core') if get_condition(c).label_space != 'ood']


def short(arch):
    return config.ARCH_SHORT[arch]


def agg_id(arch):
    return f'agg__{short(arch)}__pre-scr'


# ------------------------------------------------------------------------------ the bank
_INPUT_BANKS = {}


def _bank_path(arch, name):
    local = evalbank.bank_file(arch, name)
    if os.path.exists(local):
        return local
    if not _INPUT_BANKS:
        _INPUT_BANKS.update(evalbank.input_bank_files())
    p = _INPUT_BANKS.get((arch, name))
    if p is None:
        raise config.InputNotFound(f'bank file {arch}/{name}.npz not found under the working dir or the attached inputs '
                                   f'(attach the logit-bank dataset of {arch}: the R03 output)')
    return p


class Bank:
    """The 20 models of one architecture with the model axis ordered pre seed 1..S, then scr seed 1..S."""

    def __init__(self, arch, ref='clean_test', seeds=None):
        self.arch = arch
        expected = sorted(config.CORE10 if seeds is None else seeds)
        first = evalbank.read_bank_file(_bank_path(arch, ref))
        parsed = [evalbank.parse_model_id(m) for m in first['model_ids']]
        if any(p['variant'] != 'base' or p['regime'] not in ('pre', 'scr') for p in parsed):
            raise evalbank.BankError(f'{arch}: the bank holds models other than the base pre / scr models: {first["model_ids"]}')
        self.seeds = sorted({p['seed'] for p in parsed})
        key = {(p['regime'], p['seed']): k for k, p in enumerate(parsed)}
        missing = [(r, s) for r in ('pre', 'scr') for s in self.seeds if (r, s) not in key]
        if missing or len(parsed) != 2 * len(self.seeds):
            raise evalbank.BankError(f'{arch}: seeds are not paired pre / scr, missing {missing}')
        if not config.SMOKE and self.seeds != expected:
            raise evalbank.BankError(f'{arch}: expected the seeds {expected}, bank has {self.seeds}')
        self.src_ids = list(first['model_ids'])
        self.order = np.array([key[(r, s)] for r in ('pre', 'scr') for s in self.seeds])
        self.model_ids = [self.src_ids[k] for k in self.order]
        self.S = len(self.seeds)
        self.regimes = ['pre'] * self.S + ['scr'] * self.S
        self.seed_of = self.seeds + self.seeds
        self._labels = None

    def load(self, name):
        d = evalbank.read_bank_file(_bank_path(self.arch, name))
        if d['model_ids'] != self.src_ids:
            raise evalbank.BankError(f'{self.arch}/{name}: model list differs from the reference file')
        if 'logits' not in d:
            raise evalbank.BankError(f'{self.arch}/{name}: no logits (an MC-dropout file?)')
        out = {'logits': d['logits'][self.order].astype(np.float32), 'pred': d['pred'][self.order].astype(np.int64),
               'labels': d['labels'].astype(np.int64)}
        if get_condition(name).label_space == 'c10' and len(out['labels']) == (SMOKE_N if config.SMOKE else 10000):
            if self._labels is None:
                self._labels = out['labels']
            elif not np.array_equal(self._labels, out['labels']):
                raise evalbank.BankError(f'{self.arch}/{name}: labels differ from the other 10,000-image conditions, so the '
                                         f'images are not paired across conditions')
        return out


def _row_base(spec, ctx, bank, k, n):
    return {'job_id': spec['job_id'], 'model_id': bank.model_ids[k], 'revcore_sha': ctx.sha, 'seed': bank.seed_of[k],
            'n_images': n, 'arch': bank.arch, 'regime': bank.regimes[k]}


def _agg_base(spec, ctx, bank, n):
    return {'job_id': spec['job_id'], 'model_id': agg_id(bank.arch), 'revcore_sha': ctx.sha, 'seed': float('nan'),
            'n_images': n, 'arch': bank.arch}


def _write(ctx, name, rows):
    pd.DataFrame(rows).to_csv(os.path.join(ctx.job_dir, name), index=False)
    return name


# ------------------------------------------------------------------------------------ cells
def job_cells(spec, ctx, bank):
    rows = []
    conds = cells_conditions()
    for ci, cid in enumerate(conds):
        d = bank.load(cid)
        cond = get_condition(cid)
        n = len(d['labels'])
        for k in range(len(bank.model_ids)):
            z = d['logits'][k].astype(np.float64)
            cm = metrics.cell_metrics(logits=z, labels=d['labels'], pred=d['pred'][k])
            row = {**_row_base(spec, ctx, bank, k, n), 'cond_id': cid, 'family': cond.family, 'n': n}
            row.update({c: cm[c] for c in ('acc', 'top5', 'ece15', 'adaece15', 'dece_l2', 'nll', 'brier', 'conf_wrong',
                                           'conf_right', 'aurc', 'acc_cov80')})
            if cond.label_space == 'c10_masked4':
                row['acc_masked4'] = metrics.masked_accuracy(z, d['labels'])
            rows.append(row)
        ctx.log(f'  cells [{ci + 1}/{len(conds)}] {cid}')
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ctx.job_dir, 'a01_cells.csv'), index=False)
    return {'arch': bank.arch, 'conditions': len(conds), 'models': len(bank.model_ids), 'rows': len(df)}, ['a01_cells.csv']


# -------------------------------------------------------------------------------------- ood
def auroc_boot(s_id, s_ood, idx_id, idx_ood):
    """AUROC (ID positive, ties count 1/2) of every bootstrap replicate: the replicate draws are index arrays
    `idx_id` [B, n_id] and `idx_ood` [B, n_ood]. Equal to `metrics.auroc` for the identity draw."""
    n_id, n_o = len(s_id), len(s_ood)
    uniq, inv = np.unique(np.concatenate([s_id, s_ood]), return_inverse=True)
    g_id, g_o = inv[:n_id], inv[n_id:]
    n_groups = len(uniq)
    out = np.empty(len(idx_id), dtype=np.float64)
    for b in range(len(idx_id)):
        wi = np.bincount(g_id[idx_id[b]], minlength=n_groups)
        wo = np.bincount(g_o[idx_ood[b]], minlength=n_groups)
        below = np.cumsum(wo) - wo
        out[b] = float((wi * (below + 0.5 * wo)).sum()) / (n_id * n_o)
    return out


def _arms(point_pre, point_scr, reps_pre, reps_scr, scounts):
    """Point estimates and the hierarchical CIs of the pre arm, the scratch arm and their difference.
    `reps_*` [S, B] per-seed replicate statistics; `point_*` [S] the statistic on the real data."""
    pre_b, scr_b = stats.seed_combine(reps_pre, reps_scr, scounts)
    lo, hi = stats.percentile_ci(pre_b - scr_b)
    pl, ph = stats.percentile_ci(pre_b)
    sl, sh = stats.percentile_ci(scr_b)
    return {'mean_pre': float(np.mean(point_pre)), 'mean_scr': float(np.mean(point_scr)),
            'mean_diff': float(np.mean(point_pre) - np.mean(point_scr)), 'hboot_lo': float(lo), 'hboot_hi': float(hi),
            'pre_lo': float(pl), 'pre_hi': float(ph), 'scr_lo': float(sl), 'scr_hi': float(sh)}


def job_ood(spec, ctx, bank):
    B = int(spec.get('B', B_OOD if not config.SMOKE else 40))
    idl = bank.load('clean_test')['logits'].astype(np.float64)
    m_all, n_id = idl.shape[0], idl.shape[1]
    s_id = [metrics.ood_scores(idl[k]) for k in range(m_all)]
    rng = deterministic_rng('a01_ood', bank.arch, B)
    idx_id = rng.integers(0, n_id, size=(B, n_id), dtype=np.int32)
    rows, boot = [], {}                                              # boot[(source, score)] -> [M, B]
    for src in OOD_SOURCES:
        ol = bank.load(src)['logits'].astype(np.float64)
        n_o = ol.shape[1]
        idx_o = rng.integers(0, n_o, size=(B, n_o), dtype=np.int32)
        for k in range(m_all):
            s_o = metrics.ood_scores(ol[k])
            for score in OOD_SCORES:
                sid, sood = s_id[k][score], s_o[score]
                rows.append({**_row_base(spec, ctx, bank, k, n_o), 'source': src[4:], 'score': score,
                             'auroc': metrics.auroc(sid, sood), 'aupr_in': metrics.average_precision(sid, sood),
                             'aupr_out': metrics.average_precision(-sood, -sid), 'fpr95': metrics.fpr_at_tpr(sid, sood),
                             'n_id': n_id, 'n_ood': n_o})
                if score in OOD_BOOT_SCORES:
                    boot.setdefault((src, score), np.empty((m_all, B)))[k] = auroc_boot(sid, sood, idx_id, idx_o)
        ctx.log(f'  ood {src}: {m_all} models x {len(OOD_SCORES)} scores, bootstrap B={B}')
    point = {(r['model_id'], r['source'], r['score']): r['auroc'] for r in rows}
    S = bank.S
    scounts = stats.seed_counts(rng, S, B)
    agg_rows = []
    for score in OOD_BOOT_SCORES:
        per_src = {s: boot[(f'ood_{s}', score)] for s in ('c100', 'svhn', 'dtd')}
        pt = {s: np.array([point[(bank.model_ids[k], s, score)] for k in range(m_all)]) for s in per_src}
        groups = {'c100': ['c100'], 'svhn': ['svhn'], 'dtd': ['dtd'], 'avg3': ['c100', 'svhn', 'dtd'], 'near': ['c100'],
                  'far': ['svhn', 'dtd']}
        for g, srcs in groups.items():
            reps = np.mean([per_src[s] for s in srcs], axis=0)               # [M, B]
            p = np.mean([pt[s] for s in srcs], axis=0)                       # [M]
            agg_rows.append({**_agg_base(spec, ctx, bank, n_id), 'score': score, 'group': g,
                             **_arms(p[:S], p[S:], reps[:S], reps[S:], scounts), 'B': B, 'n_seeds': S})
    return ({'arch': bank.arch, 'models': m_all, 'rows': len(rows), 'B': B},
            [_write(ctx, 'a01_ood.csv', rows), _write(ctx, 'a01_ood_hboot.csv', agg_rows)])


# ------------------------------------------------------------------------------------ hboot
def ece_bin_matrix(conf, hit, n_units=None):
    """Signed per-bin residuals as a matrix: Z[i, u * 15 + bin(conf[u, i])] = conf[u, i] - hit[u, i]. With replicate image
    counts W [B, N] the equal-width ECE of replicate b and unit u is sum_bins |(W Z)[b, u, bin]| / N (the weighted
    n_bin |mean conf - mean hit| of `metrics.ece`; bins [lo, hi), the last one closed)."""
    u, n = conf.shape
    edges = np.linspace(0.0, 1.0, N_BINS + 1)
    bins = np.clip(np.searchsorted(edges, conf, side='right') - 1, 0, N_BINS - 1)
    z = np.zeros((n, u * N_BINS), dtype=np.float32)
    cols = bins + (np.arange(u) * N_BINS)[:, None]
    z[np.broadcast_to(np.arange(n), (u, n)), cols] = (conf - hit).astype(np.float32)
    return z


def ece_boot(conf, hit, counts, chunk=1000):
    """Replicate ECE [U, B] of units (rows of conf / hit [U, N]) for the replicate image counts [B, N]."""
    u, n = conf.shape
    z = ece_bin_matrix(conf, hit)
    out = np.empty((u, counts.shape[0]), dtype=np.float32)
    for lo in range(0, counts.shape[0], chunk):
        r = (counts[lo:lo + chunk] @ z).reshape(-1, u, N_BINS)
        out[:, lo:lo + chunk] = (np.abs(r).sum(-1) / n).T
    return out, np.abs(z.sum(0).reshape(u, N_BINS)).sum(-1) / n


def job_hboot(spec, ctx, bank):
    B = int(spec.get('B', B_HEADLINE if not config.SMOKE else 60))
    units = unit_conditions()
    m_all, S = len(bank.model_ids), bank.S
    first = bank.load(units[0])
    n = len(first['labels'])
    correct = np.empty((m_all, len(units), n), dtype=np.float32)
    conf = np.empty((m_all, len(units), n), dtype=np.float32)
    for u, cid in enumerate(units):
        d = first if u == 0 else bank.load(cid)
        if len(d['labels']) != n or not np.array_equal(d['labels'], first['labels']):
            raise evalbank.BankError(f'{bank.arch}/{cid}: labels differ from {units[0]}')
        correct[:, u] = d['pred'] == d['labels']
        conf[:, u] = metrics.softmax(d['logits'].astype(np.float64)).max(-1)
    ctx.log(f'  hboot: {m_all} models x {len(units)} conditions x {n} images loaded; B={B}')
    rng = deterministic_rng('a01_hboot', bank.arch, B)
    counts = stats.image_counts(rng, n, B)
    scounts = stats.seed_counts(rng, S, B)
    s_acc = stats.image_boot_mean(correct, counts)                              # [M, U, B]
    ctx.log('  hboot: accuracy replicates done')
    s_ece = np.empty_like(s_acc)
    ece_pt = np.empty((m_all, len(units)))
    for k in range(m_all):
        s_ece[k], ece_pt[k] = ece_boot(conf[k], correct[k], counts)
    ctx.log('  hboot: ECE replicates done')
    acc_pt = correct.mean(-1)                                                   # [M, U]
    ix = {c: i for i, c in enumerate(units)}
    corr_ix = [[ix[cell_id(c, s)] for s in SEVERITIES] for c in corruptions()]
    base = _agg_base(spec, ctx, bank, n)
    rows = []

    def add(metric, unit, kind, point_pre, point_scr, reps_pre, reps_scr, est_pt=None, est_reps=None, scale=1.0):
        if kind == 'diff':
            r = _arms(np.asarray(point_pre) * scale, np.asarray(point_scr) * scale, reps_pre * scale, reps_scr * scale, scounts)
            r['estimate'] = r['mean_diff']
            r = {k: v for k, v in r.items() if k != 'mean_diff'}
        else:                                                      # ratio of the two arms, per replicate
            pre_b, scr_b = reps_pre, reps_scr                      # already arm replicates [B] (see below)
            lo, hi = stats.percentile_ci(est_reps)
            r = {'mean_pre': float(point_pre), 'mean_scr': float(point_scr), 'estimate': float(est_pt), 'hboot_lo': float(lo),
                 'hboot_hi': float(hi)}
            for tag, arr in (('pre', pre_b), ('scr', scr_b)):
                l2, h2 = stats.percentile_ci(arr)
                r[f'{tag}_lo'], r[f'{tag}_hi'] = float(l2), float(h2)
        rows.append({**base, 'metric': metric, 'unit': unit, 'kind': kind, **r, 'B': B, 'n_seeds': S})

    pre_i, scr_i = slice(0, S), slice(S, 2 * S)
    # accuracy (percent) of the conditions
    for u, cid in enumerate(units):
        add('acc', cid, 'diff', acc_pt[pre_i, u], acc_pt[scr_i, u], s_acc[pre_i, u], s_acc[scr_i, u], scale=100.0)
    for metric, pt, reps in (('ece15', ece_pt, s_ece),):
        for cid in HEAD_CONDS:
            u = ix[cid]
            add(metric, cid, 'diff', pt[pre_i, u], pt[scr_i, u], reps[pre_i, u], reps[scr_i, u])
        allc = [i for g in corr_ix for i in g]
        add(metric, 'corr_mean', 'diff', pt[pre_i][:, allc].mean(1), pt[scr_i][:, allc].mean(1),
            reps[pre_i][:, allc].mean(1), reps[scr_i][:, allc].mean(1))
    # corruption errors CE_c = 1 - mean over severities of the accuracy (fractions), mCE and the relative mCEs
    ce_pt = np.stack([1.0 - acc_pt[:, g].mean(1) for g in corr_ix], axis=1)                    # [M, C]
    ce_rep = np.stack([1.0 - s_acc[:, g].mean(1) for g in corr_ix], axis=1)                     # [M, C, B]
    for ci, c in enumerate(corruptions()):
        add('ce', c, 'diff', ce_pt[pre_i, ci], ce_pt[scr_i, ci], ce_rep[pre_i, ci], ce_rep[scr_i, ci])
    add('mce', 'all', 'diff', ce_pt[pre_i].mean(1), ce_pt[scr_i].mean(1), ce_rep[pre_i].mean(1), ce_rep[scr_i].mean(1))
    pre_b, scr_b = stats.seed_combine(ce_rep[pre_i], ce_rep[scr_i], scounts)                    # [C, B] arm CE per replicate
    pre_p, scr_p = ce_pt[pre_i].mean(0), ce_pt[scr_i].mean(0)                                   # [C]
    mean_ratio_b = (pre_b / scr_b).mean(0)
    ratio_means_b = pre_b.mean(0) / scr_b.mean(0)
    add('rel_mce_meanratio', 'all', 'ratio', pre_p.mean(), scr_p.mean(), pre_b.mean(0), scr_b.mean(0),
        est_pt=float((pre_p / scr_p).mean()), est_reps=mean_ratio_b)
    add('rel_mce_ratiomeans', 'all', 'ratio', pre_p.mean(), scr_p.mean(), pre_b.mean(0), scr_b.mean(0),
        est_pt=float(pre_p.mean() / scr_p.mean()), est_reps=ratio_means_b)

    # McNemar per seed (pretrained vs scratch, same seed, same images), combined by Fisher's method
    mc = []
    for u, cid in enumerate(units):
        ps = []
        for s_i, seed in enumerate(bank.seeds):
            a, b = correct[s_i, u] > 0.5, correct[S + s_i, u] > 0.5
            n_pre_only, n_scr_only = int((a & ~b).sum()), int((~a & b).sum())
            p = stats.mcnemar_exact(n_pre_only, n_scr_only)
            ps.append(p)
            mc.append({**_row_base(spec, ctx, bank, s_i, n), 'model_id_scr': bank.model_ids[S + s_i], 'regime': 'pre-scr',
                       'cond_id': cid, 'level': 'seed', 'pre_only': n_pre_only, 'scr_only': n_scr_only, 'p': p})
        mc.append({**_agg_base(spec, ctx, bank, n), 'model_id_scr': agg_id(bank.arch), 'regime': 'pre-scr', 'cond_id': cid,
                   'level': 'fisher', 'pre_only': sum(r['pre_only'] for r in mc[-S:]), 'scr_only': sum(r['scr_only'] for r in mc[-S:]),
                   'p': stats.fisher_combine(ps)})
    return ({'arch': bank.arch, 'models': m_all, 'units': len(units), 'B': B, 'rows': len(rows)},
            [_write(ctx, 'a01_hboot.csv', rows), _write(ctx, 'a01_mcnemar.csv', mc)])


# ------------------------------------------------------------------------------------ smoke
def smoke_bank(arch):
    """Synthetic bank (3 core seeds x {pre, scr}, 160 images) in the working dir, same file layout as the real one."""
    seeds = [42, 123, 2026]
    mids = [make_model_id('c10', arch, r, s, 'base') for s in seeds for r in ('pretrained', 'scratch')]
    rng = np.random.default_rng(11)
    labels = rng.integers(0, 10, SMOKE_N)
    conds = sorted(set(cells_conditions()) | set(unit_conditions()) | set(OOD_SOURCES))
    for cid in conds:
        ood = get_condition(cid).label_space == 'ood'
        n = {'ood_c100': 130, 'ood_svhn': 170, 'ood_dtd': 110}.get(cid, SMOKE_N)
        lab = np.zeros(n, dtype=np.int64) if ood else labels
        sev = int(cid.rsplit('_s', 1)[1]) if cid.startswith('c10c_') else 0
        logits = np.empty((len(mids), n, 10), dtype=np.float32)
        for k, m in enumerate(mids):
            margin = (3.0 if '__pre__' in m else 2.0) - 0.35 * sev - (1.5 if 'q005' in cid and '__scr__' not in m else 0.0)
            z = rng.normal(0, 1.0, (n, 10)) + (0.0 if ood else margin * np.eye(10)[lab])
            logits[k] = z * (0.6 if ood and '__pre__' in m else 1.0)
        pred = logits.argmax(-1)
        evalbank.write_bank_file(evalbank.bank_file(arch, cid), logits.astype(np.float16), pred, mids, lab,
                                 np.arange(n), {'cond_id': cid, 'smoke': True})


WHATS = {'cells': job_cells, 'ood': job_ood, 'hboot': job_hboot}


def a01(spec, ctx):
    arch = spec['arch']
    from . import a02jobs, a03jobs, a04jobs
    if spec['what'] in a04jobs.WHATS:                      # hierarchical CIs of paired model contrasts (A04 / A05)
        return a04jobs.run(spec, ctx)
    if spec['what'] in a02jobs.WHATS:                      # S11 parts (X4, X5, X12) build their own banks (core and ext5)
        return a02jobs.run(spec, ctx)
    if spec['what'] in a03jobs.WHATS:                      # S12 (X11): calibration remedies
        return a03jobs.run(spec, ctx)
    if config.SMOKE:
        smoke_bank(arch)
    bank = Bank(arch)
    ctx.log(f'a01 {spec["job_id"]}: {arch} what={spec["what"]} models={len(bank.model_ids)} seeds={bank.seeds}')
    return WHATS[spec['what']](spec, ctx, bank)


HANDLERS = {'a01': a01}
