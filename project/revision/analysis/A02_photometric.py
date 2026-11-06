"""S11 analysis A02 (X4, X5, X12): JPEG crossover with uncertainty, real-codec x bitrate study, low-light and ExDark.

Reads the ingested A02 notebook tables (`results/merged/A02{a,b,c}_s{1..4}_*.csv`, the replicate matrices in `results/raw/`), the
per-condition bpp / PSNR of `R01a_cache_meta.csv`, `A01_core_metrics.csv` and the R03 `metrics.csv` tables (per-seed paired tests),
and writes into results/merged/:
  A02_jpeg_curves.csv       every variant x level: both regimes, difference, hierarchical CIs, relative retention, bpp, PSNR
  A02_crossover.csv         X4 estimator per arch x variant x axis (quality | bpp | psnr), 10,000-resample hierarchical CI
  A02_crossover_method.md   copy-ready facts of the estimator
  A02_codec_curves.csv      X5: accuracy vs bpp per codec, both regimes, mean +- seed SD and hierarchical CI
  A02_matched_bpp.csv       deficit at bpp in {0.1, 0.2, 0.3, 0.5, 1.0} with CI (interpolation of each codec curve)
  A02_v1_e9_explained.md    operating points behind the v1 JPEG / MJPEG contradiction
  A02_lowlight.csv          X12 cells (add, pg) and ExDark strata (light, sigma) with Holm
  A02_exdark_trend.csv      per-seed Spearman trend of the pretrained - scratch difference over sigma-hat quartiles
and figures in results/figures/. Light numpy / pandas / scipy / matplotlib work on small tables.
Run: python analysis/A02_photometric.py
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)
from revcore import config, stats  # noqa: E402

RES = os.path.join(REV, 'results')
MERGED = os.path.join(RES, 'merged')
FIGS = os.path.join(RES, 'figures')
ARCHS = [('mobilenetv3', 'A02a', ['R03a']), ('shufflenetv2', 'A02b', ['R03b']), ('mobilevit', 'A02c', ['R03c_s1', 'R03c_s2'])]
ARCH_LBL = {'mobilenetv3': 'MobileNetV3-S', 'shufflenetv2': 'ShuffleNetV2', 'mobilevit': 'MobileViT-XS'}
JPEG_VARIANTS = ['jpeg128_pil420', 'jpeg32_pil420', 'jpeg128_pil444', 'jpeg128_cv2']
CODEC_OF = {'jpeg128_pil420': ('jpeg_pil_420', 128), 'jpeg32_pil420': ('jpeg_pil_420', 32), 'jpeg128_pil444': ('jpeg_pil_444', 128),
            'jpeg128_cv2': ('jpeg_cv2', 128), 'mjpeg128': ('mjpeg', 128), 'mjpeg32': ('mjpeg', 32), 'webp128': ('webp', 128),
            'webp32': ('webp', 32), 'x264128': ('h264', 128), 'x26432': ('h264', 32), 'x265128': ('h265', 128), 'x26532': ('h265', 32)}
MATCHED_BPP = [0.1, 0.2, 0.3, 0.5, 1.0]
AXES = ('quality', 'bpp', 'psnr')
CHANCE_CI = 2.0                                  # near chance: accuracy <= 10 % + 2 binomial SD
NL = chr(10)
OI = {'pre': '#0072B2', 'scr': '#D55E00'}


def read(name):
    return pd.read_csv(os.path.join(MERGED, name))


def cache_meta():
    m = read('R01a_cache_meta.csv')
    return m.drop_duplicates('cond_id').set_index('cond_id')[['mean_bpp', 'mean_psnr']]


# ------------------------------------------------------------------------------------------------------ curves
def load_curves():
    """{arch: {variant: dict(df, npz)}} from the shard 1-3 outputs."""
    out = {}
    for arch, nb, _ in ARCHS:
        out[arch] = {}
        for k in (1, 2, 3):
            df = read(f'{nb}_s{k}_a02_curves.csv')
            for v, g in df.groupby('variant'):
                f = glob.glob(os.path.join(RES, 'raw', f'{nb}_s{k}', 'out', '*', f'a02_dreps_{v}.npz'))[0]
                z = np.load(f)
                if list(z['cond_ids']) != list(g.sort_values('level').cond_id):
                    raise ValueError(f'{arch}/{v}: replicate matrix and table disagree on the levels')
                out[arch][v] = {'df': g.sort_values('level').reset_index(drop=True), 'z': {k2: z[k2] for k2 in z.files}}
    return out


def clean_acc(core, arch, seeds):
    c = core[(core.arch == arch) & (core.cond_id == 'clean_test') & core.seed.isin(seeds)]
    return c.groupby('regime').acc.mean()


def axis_values(g, meta, axis):
    if axis == 'quality':
        return g.level.to_numpy(float)
    col = 'mean_bpp' if axis == 'bpp' else 'mean_psnr'
    return meta.loc[g.cond_id, col].to_numpy(float)


def crossover_table(curves, meta):
    rows = []
    for arch, per in curves.items():
        for v, c in per.items():
            g, z = c['df'], c['z']
            for axis in AXES:
                if axis == 'quality' and v not in JPEG_VARIANTS:
                    continue                                   # codec levels (qscale / crf) are not comparable across codecs: bpp / PSNR only
                x = axis_values(g, meta, axis)
                order = np.argsort(x, kind='stable')
                xs = x[order]
                d_point = (g.mean_diff.to_numpy() / 100.0)[order]
                star, multi, cens = stats.crossover_many(xs, d_point[:, None])
                seed_d = (z['acc_pre'] - z['acc_scr'])[:, order]                     # [S, U]
                s_star, s_multi, s_cens = stats.crossover_many(xs, seed_d.T)
                r_star, r_multi, r_cens = stats.crossover_many(xs, z['d_reps'][order].astype(np.float64))
                ok = r_cens == 0
                lo, hi = (np.quantile(r_star[ok], [0.025, 0.975]) if ok.sum() >= 20 else (np.nan, np.nan))
                rows.append({'arch': arch, 'variant': v, 'axis': axis, 'qstar_meancurve': float(star[0]),
                             'qstar_median_seeds': float(np.nanmedian(s_star)) if (s_cens == 0).any() else float('nan'),
                             'ci_lo': float(lo), 'ci_hi': float(hi), 'n_seeds': int(z['acc_pre'].shape[0]),
                             'multi_cross_frac': float(r_multi.mean()), 'censored_frac': float((r_cens != 0).mean()),
                             'censor_point': ['', '<min', '>max'][int(cens[0])], 'seed_censored': int((s_cens != 0).sum()),
                             'B': int(z['d_reps'].shape[1]), 'grid': json.dumps([float(t) for t in xs])})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(MERGED, 'A02_crossover.csv'), index=False)
    return df


def curves_table(curves, meta, core):
    rows = []
    for arch, per in curves.items():
        for v, c in per.items():
            g, z = c['df'], c['z']
            seeds = list(z['seeds'])
            clean = clean_acc(core, arch, seeds)
            codec, res = CODEC_OF[v]
            for _, r in g.iterrows():
                rows.append({'arch': arch, 'variant': v, 'codec': codec, 'resolution': res, 'cond_id': r.cond_id, 'level': r.level,
                             'mean_bpp': meta.loc[r.cond_id, 'mean_bpp'], 'mean_psnr': meta.loc[r.cond_id, 'mean_psnr'],
                             'acc_pre': r.mean_pre, 'acc_scr': r.mean_scr, 'diff': r.mean_diff, 'hb_lo': r.hboot_lo, 'hb_hi': r.hboot_hi,
                             'pre_lo': r.pre_lo, 'pre_hi': r.pre_hi, 'scr_lo': r.scr_lo, 'scr_hi': r.scr_hi,
                             'retention_pre': r.mean_pre / clean['pre'], 'retention_scr': r.mean_scr / clean['scr'],
                             'n_seeds': r.n_seeds, 'B': r.B})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(MERGED, 'A02_jpeg_curves.csv'), index=False)
    return df


def codec_tables(curves, meta):
    long, matched = [], []
    for arch, per in curves.items():
        for v, c in per.items():
            g, z = c['df'], c['z']
            codec, res = CODEC_OF[v]
            bpp = meta.loc[g.cond_id, 'mean_bpp'].to_numpy(float)
            psnr = meta.loc[g.cond_id, 'mean_psnr'].to_numpy(float)
            for regime, key, lo, hi in (('pre', 'acc_pre', 'pre_lo', 'pre_hi'), ('scr', 'acc_scr', 'scr_lo', 'scr_hi')):
                a = z[key] * 100
                for i, r in g.iterrows():
                    long.append({'arch': arch, 'regime': regime, 'codec': codec, 'resolution': res, 'variant': v, 'level': r.level,
                                 'mean_bpp': bpp[i], 'mean_psnr': psnr[i], 'acc_mean': a[:, i].mean(), 'acc_sd': a[:, i].std(ddof=1),
                                 'hb_lo': r[lo], 'hb_hi': r[hi], 'n_seeds': r.n_seeds})
            order = np.argsort(bpp, kind='stable')
            xs, D = bpp[order], z['d_reps'][order].astype(np.float64) * 100
            point = g.mean_diff.to_numpy()[order]
            for b in MATCHED_BPP:
                inside = xs[0] <= b <= xs[-1]
                if not inside:
                    matched.append({'arch': arch, 'variant': v, 'codec': codec, 'resolution': res, 'bpp': b, 'in_range': False,
                                    'bpp_min': xs[0], 'bpp_max': xs[-1]})
                    continue
                reps = np.array([np.interp(b, xs, D[:, j]) for j in range(D.shape[1])])
                lo, hi = np.quantile(reps, [0.025, 0.975])
                matched.append({'arch': arch, 'variant': v, 'codec': codec, 'resolution': res, 'bpp': b, 'in_range': True,
                                'bpp_min': xs[0], 'bpp_max': xs[-1], 'diff': float(np.interp(b, xs, point)), 'hb_lo': float(lo),
                                'hb_hi': float(hi), 'deficit_significant': bool(hi < 0)})
    cl, mt = pd.DataFrame(long), pd.DataFrame(matched)
    cl.to_csv(os.path.join(MERGED, 'A02_codec_curves.csv'), index=False)
    mt.to_csv(os.path.join(MERGED, 'A02_matched_bpp.csv'), index=False)
    return cl, mt


def method_files(meta, cross):
    n_rep = int(cross.B.iloc[0])
    txt = f"""# A02 crossover estimator (facts for the methods text)

- Curves: `jpeg128_pil420` (44 qualities Q = 1..30, 35, 40, ..., 100; the 128-px evaluation image is compressed), `jpeg32_pil420`
  (the same grid, compression at the native 32 x 32 pixels, then the evaluation transform), `jpeg128_pil444` and `jpeg128_cv2`
  (11 qualities: 1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 90). Codec study: MJPEG, WebP, H.264 and H.265 all-intra at 128 and at 32 px.
- d(x) = accuracy of the pretrained models minus accuracy of the scratch models (mean over seeds), x ascending on the axis
  (JPEG quality, mean bits per pixel of the encoded image, or mean PSNR against the uint8 source at the encoded resolution).
- q* is the first x at which d changes sign from negative to non-negative, located by linear interpolation between the two bracketing
  grid points. `multi_cross_frac` is the share of resamples with more than one sign change (the first is reported); a curve that is
  non-negative at the first point is censored `<min`, one that never becomes non-negative `>max`; `censored_frac` is their share.
- Point estimates: q* of the seed-mean curve (`qstar_meancurve`) and the median of the per-seed q*_s (`qstar_median_seeds`, seeds without a
  crossing are left out and counted in `seed_censored`).
- Interval: hierarchical bootstrap, B = {n_rep:,} resamples of seeds (with replacement) and, independently, of test-image indices (the same
  indices for both regimes, all seeds and all levels of a resample); the difference curve is recomputed per resample and q* re-estimated;
  95 % percentile interval over the resamples that have a crossing. Intervals are NaN where fewer than 20 resamples have one.
- Bit rates and PSNR are properties of the encoded images (`R01a_cache_meta.csv`), identical for all models, so they are applied after the
  bootstrap: the quality, bpp and PSNR axes use the same replicate curves.
- q* is a property of this dataset (CIFAR-10 test), resolution, encoder and subsampling; it is not a universal deployment threshold.
"""
    open(os.path.join(MERGED, 'A02_crossover_method.md'), 'w', encoding='utf-8', newline='\n').write(txt)
    q5 = meta.loc['jpeg128_pil420_q005']
    mj = {c: meta.loc[c] for c in meta.index if c.startswith('mjpeg128_qv')}
    lines = [f'| {c} | {r.mean_bpp:.3f} | {r.mean_psnr:.2f} |' for c, r in sorted(mj.items(), key=lambda kv: int(kv[0].rsplit('qv', 1)[1]))]
    q31 = meta.loc['mjpeg128_qv31']
    ps = cross[(cross.axis == 'psnr') & cross.variant.isin(['jpeg128_pil420', 'mjpeg128', 'webp128', 'x264128', 'x265128'])]
    tab = ['| arch | codec (128 px) | crossover PSNR (dB) | 95 % CI | note |', '|---|---|---|---|---|']
    for _, r in ps.sort_values(['arch', 'variant']).iterrows():
        note = {'<min': 'pretrained better already at the coarsest level measured', '>max': 'no crossover'}.get(r.censor_point, '')
        tab.append(f'| {r.arch} | {r.variant} | {r.qstar_meancurve:.2f} | {r.ci_lo:.2f} - {r.ci_hi:.2f} | {note} |')
    where = []
    for arch in ('mobilenetv3', 'shufflenetv2', 'mobilevit'):
        r = cross[(cross.arch == arch) & (cross.variant == 'mjpeg128') & (cross.axis == 'psnr')].iloc[0]
        if r.censor_point == '<min':
            where.append(f'- {arch}: pretrained is better than scratch over the whole measured MJPEG range (no crossover): the v1 MJPEG row shows no deficit.')
        else:
            side = 'below' if q31.mean_psnr < r.qstar_meancurve else 'above'
            where.append(f'- {arch}: the MJPEG crossover is at {r.qstar_meancurve:.1f} dB (CI {r.ci_lo:.1f} - {r.ci_hi:.1f}); q:v 31 lies {side} it, i.e. '
                         + ('pretrained is worse than scratch there.' if side == 'below' else 'pretrained is better there.'))
    md = f"""# Why the v1 JPEG and MJPEG results looked contradictory (E9)

Pillow JPEG is a real libjpeg(-turbo) codec; the v1 difference was the operating point, not synthetic versus real compression.

- PIL JPEG q5 at 128 px (the v1 headline condition): {q5.mean_bpp:.3f} bits per pixel, PSNR {q5.mean_psnr:.2f} dB.
- ffmpeg MJPEG q:v 31 (the coarsest v1 setting) at 128 px: {q31.mean_bpp:.3f} bits per pixel, PSNR {q31.mean_psnr:.2f} dB, i.e. a {'lower' if q31.mean_bpp < q5.mean_bpp else 'higher'} bit rate
  than PIL q5 but {q31.mean_psnr - q5.mean_psnr:.1f} dB higher PSNR: the two encoders spend their bits differently, so the bit rate alone does not
  match the operating points (statement per architecture below).
- ffmpeg MJPEG at 128 px, achieved operating points:

| condition | bpp | PSNR (dB) |
|---|---|---|
""" + NL.join(lines) + """

Crossover on the PSNR axis (pretrained = scratch), 128 px, hierarchical 95 % intervals:

""" + NL.join(tab) + f"""

Position of MJPEG q:v 31 (PSNR {q31.mean_psnr:.1f} dB) relative to each architecture's MJPEG crossover:

{NL.join(where)}

The claim 'pretrained models lose to scratch at aggressive compression' therefore holds below the crossover of each codec and architecture and
nowhere else; `A02_matched_bpp.csv` gives the deficit at matched bit rates, which differs between encoders.
"""
    open(os.path.join(MERGED, 'A02_v1_e9_explained.md'), 'w', encoding='utf-8', newline=NL).write(md)


# --------------------------------------------------------------------------------------------------- low light
def lowlight_tables(core):
    rows, trend = [], []
    for arch, nb, bnb in ARCHS:
        ll = read(f'{nb}_s4_a02_lowlight.csv')
        mc = read(f'{nb}_s4_a02_lowlight_mcnemar.csv')
        mc = mc[mc.level == 'fisher'].set_index('cond_id').p
        ref = pd.concat([read(f'{n}_metrics.csv') for n in bnb])
        ref = ref[~ref.job_id.str.contains('mcdrop')]
        per_seed = pd.concat([core[(core.arch == arch) & (core.family == 'll_add')][['regime', 'seed', 'cond_id', 'acc']],
                              ref[ref.cond_id.str.startswith('ll_pg')][['regime', 'seed', 'cond_id', 'acc']]])
        for fam_key, sub in (('add', ll[ll.family == 'll_add']), ('pg', ll[ll.family == 'll_pg'])):
            block = []
            for _, r in sub.iterrows():
                ps = per_seed[per_seed.cond_id == r.cond_id].pivot(index='seed', columns='regime', values='acc')
                t = stats.paired_summary(ps['pre'].to_numpy(), ps['scr'].to_numpy(), B=2000)
                n = int(sub.n_images.iloc[0])
                chance = (0.1 + CHANCE_CI * np.sqrt(0.1 * 0.9 / n)) * 100
                block.append({'arch': arch, 'family': fam_key, 'cell': r.cond_id, 'acc_pre': r.mean_pre, 'acc_scr': r.mean_scr,
                              'diff': r.mean_diff, 'hb_lo': r.hboot_lo, 'hb_hi': r.hboot_hi, 'p_fisher': float(mc[r.cond_id]),
                              'p_t': t['p_t'], 'n_seeds': t['n_seeds'], 'dz': t['dz'],
                              'near_chance': bool(max(r.mean_pre, r.mean_scr) <= chance or min(r.mean_pre, r.mean_scr) <= chance),
                              'near_chance_pre': bool(r.mean_pre <= chance), 'near_chance_scr': bool(r.mean_scr <= chance)})
            b = pd.DataFrame(block)
            b['p_holm'] = stats.holm(b.p_fisher.values)
            b['p_t_holm'] = stats.holm(b.p_t.values)
            b['reversal_significant'] = (b['diff'] < 0) & (b.p_holm < 0.05) & (b.hb_hi < 0)
            rows.append(b)
        ex = read(f'{nb}_s4_a02_exdark.csv')
        pm = read(f'{nb}_s4_a02_exdark_models.csv')
        for gtype, key in (('light', 'exdark_light'), ('sigma_quartile', 'exdark_sigma')):
            b = []
            for _, r in ex[ex.group_type == gtype].iterrows():
                m = pm[(pm.group_type == gtype) & (pm.group == r.group)].pivot(index='seed', columns='regime', values='acc')
                t = stats.paired_summary(m['pre'].to_numpy(), m['scr'].to_numpy(), B=2000)
                b.append({'arch': arch, 'family': key, 'cell': str(r.group), 'n': r.n, 'acc_pre': r.mean_pre, 'acc_scr': r.mean_scr,
                          'diff': r.mean_diff, 'hb_lo': r.hboot_lo, 'hb_hi': r.hboot_hi, 'p_t': t['p_t'], 'n_seeds': t['n_seeds'],
                          'dz': t['dz']})
            b = pd.DataFrame(b)
            b['p_t_holm'] = stats.holm(b.p_t.values)
            rows.append(b)
        # trend of the pretrained - scratch difference over the sigma-hat quartiles, per seed
        sg = pm[pm.group_type == 'sigma_quartile'].pivot_table(index=['seed', 'group'], columns='regime', values='acc').reset_index()
        sg['d'] = sg['pre'] - sg['scr']
        rho = [sps.spearmanr(s.group.astype(int), s.d)[0] for _, s in sg.groupby('seed')]
        rho = np.array(rho)
        t_stat, p = sps.ttest_1samp(rho, 0.0) if len(rho) > 1 and rho.std() > 0 else (np.nan, np.nan)
        trend.append({'arch': arch, 'n_seeds': len(rho), 'mean_spearman': float(np.mean(rho)), 'sd_spearman': float(np.std(rho, ddof=1)),
                      't': float(t_stat), 'p_t': float(p), 'share_negative': float((rho < 0).mean()),
                      'quartile_diffs': json.dumps([round(float(v), 3) for v in sg.groupby('group').d.mean()])})
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(os.path.join(MERGED, 'A02_lowlight.csv'), index=False)
    pd.DataFrame(trend).to_csv(os.path.join(MERGED, 'A02_exdark_trend.csv'), index=False)
    return df, pd.DataFrame(trend)


# ----------------------------------------------------------------------------------------------------- figures
def save(fig, name, data):
    os.makedirs(FIGS, exist_ok=True)
    data.to_csv(os.path.join(FIGS, f'{name}.csv'), index=False)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(FIGS, f'{name}.{ext}'), dpi=200, bbox_inches='tight')


def figures(curves_df, cross, codec_df, ll, trend):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})

    fig, axs = plt.subplots(1, 3, figsize=(9, 3), sharey=True)
    for ax, (arch, _, _) in zip(axs, ARCHS):
        g = curves_df[(curves_df.arch == arch) & (curves_df.variant == 'jpeg128_pil420')]
        for reg in ('pre', 'scr'):
            ax.plot(g.level, g[f'acc_{reg}'], color=OI[reg], label='pretrained' if reg == 'pre' else 'scratch')
            ax.fill_between(g.level, g[f'{reg}_lo'], g[f'{reg}_hi'], color=OI[reg], alpha=.25, lw=0)
        c = cross[(cross.arch == arch) & (cross.variant == 'jpeg128_pil420') & (cross.axis == 'quality')].iloc[0]
        if np.isfinite(c.qstar_meancurve):
            ax.axvline(c.qstar_meancurve, color='k', lw=.8, ls=':')
            ax.axvspan(c.ci_lo, c.ci_hi, color='k', alpha=.12, lw=0)
        ax.set_xscale('log')
        ax.set_xlabel('JPEG quality Q')
        ax.set_title(ARCH_LBL[arch])
    axs[0].set_ylabel('accuracy (%)')
    axs[0].legend(frameon=False, fontsize=8)
    save(fig, 'A02_fig_acc_vs_quality', curves_df[curves_df.variant == 'jpeg128_pil420'])
    plt.close(fig)

    fig, axs = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, sharey=True)
    cols = plt.cm.tab10(np.arange(10))
    for j, (arch, _, _) in enumerate(ARCHS):
        for i, res in enumerate((128, 32)):
            ax = axs[i, j]
            g = codec_df[(codec_df.arch == arch) & (codec_df.resolution == res)]
            for k, (codec, gg) in enumerate(g.groupby('codec')):
                for reg, ls in (('pre', '-'), ('scr', '--')):
                    h = gg[gg.regime == reg].sort_values('mean_bpp')
                    ax.plot(h.mean_bpp, h.acc_mean, ls=ls, color=cols[k], label=codec if reg == 'pre' else None, lw=1.2)
            ax.set_xscale('log')
            ax.set_title(f'{ARCH_LBL[arch]}, {res} px' if True else '')
            if i == 1:
                ax.set_xlabel('bits per pixel')
            if j == 0:
                ax.set_ylabel('accuracy (%)')
    axs[0, 0].legend(frameon=False, fontsize=7, title='solid = pretrained, dashed = scratch', title_fontsize=7)
    save(fig, 'A02_fig_acc_vs_bpp', codec_df)
    plt.close(fig)

    add = ll[ll.family == 'add'].copy()
    add['b'] = add.cell.str.extract(r'_b([\d.]+)_n')[0].astype(float)
    add['n'] = add.cell.str.extract(r'_n([\d.]+)$')[0].astype(float)
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2))
    vmax = np.abs(add['diff']).max()
    for ax, (arch, _, _) in zip(axs, ARCHS):
        g = add[add.arch == arch]
        piv = g.pivot(index='b', columns='n', values='diff').sort_index(ascending=False)
        sig = g.pivot(index='b', columns='n', values='p_holm').reindex(piv.index) < 0.05
        im = ax.imshow(piv.values, cmap='RdBu', vmin=-vmax, vmax=vmax, aspect='auto')
        for (y, x), v in np.ndenumerate(piv.values):
            ax.text(x, y, f'{v:+.0f}' + ('' if sig.values[y, x] else '·'), ha='center', va='center', fontsize=6)
        ax.set_xticks(range(piv.shape[1]), [f'{v:g}' for v in piv.columns])
        ax.set_yticks(range(piv.shape[0]), [f'{v:g}' for v in piv.index])
        ax.set_xlabel('noise sigma')
        ax.set_title(ARCH_LBL[arch])
    axs[0].set_ylabel('brightness')
    fig.colorbar(im, ax=axs, label='accuracy pre - scr (points); · = not Holm-significant', shrink=.8)
    save(fig, 'A02_fig_lowlight_heatmaps', add)
    plt.close(fig)

    ex = ll[ll.family == 'exdark_sigma'].copy()
    ex['q'] = ex.cell.astype(int)
    fig, ax = plt.subplots(figsize=(4.2, 3))
    for k, (arch, _, _) in enumerate(ARCHS):
        g = ex[ex.arch == arch].sort_values('q')
        ax.errorbar(g.q + (k - 1) * 0.08, g['diff'], yerr=[g['diff'] - g.hb_lo, g.hb_hi - g['diff']], fmt='o-', ms=4, capsize=2,
                    lw=1, color=['#0072B2', '#009E73', '#CC79A7'][k], label=ARCH_LBL[arch])
    ax.axhline(0, color='k', lw=.8)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel('estimated noise quartile (1 = cleanest)')
    ax.set_ylabel('accuracy pre - scr (points)')
    ax.legend(frameon=False, fontsize=7)
    save(fig, 'A02_fig_exdark_sigma', ex)
    plt.close(fig)


def main():
    meta = cache_meta()
    core = read('A01_core_metrics.csv')
    curves = load_curves()
    cross = crossover_table(curves, meta)
    curves_df = curves_table(curves, meta, core)
    codec_df, matched = codec_tables(curves, meta)
    method_files(meta, cross)
    ll, trend = lowlight_tables(core)
    figures(curves_df, cross, codec_df, ll, trend)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(cross[cross.variant.isin(JPEG_VARIANTS) & (cross.axis != 'psnr')][
        ['arch', 'variant', 'axis', 'qstar_meancurve', 'qstar_median_seeds', 'ci_lo', 'ci_hi', 'multi_cross_frac', 'censored_frac']].round(3).to_string(index=False))
    print(matched[matched.in_range].groupby(['arch', 'codec', 'resolution']).deficit_significant.mean().round(2).to_string())
    print(trend.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
