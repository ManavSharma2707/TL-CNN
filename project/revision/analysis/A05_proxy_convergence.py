"""S14 gaps: (a) the v1 Eq. 4 texture proxy against the corrected cue-conflict shape bias, and (b) the convergence verdict table of X8.

(a) Eq. 4 proxy (NOTEBOOK_REPORT.md section 5, E3): mean accuracy over {elastic_transform, pixelate} severities 1-5 divided by mean accuracy over
    {defocus_blur, motion_blur} severities 1-5, here from the full 10,000-image cells of A01_core_metrics.csv for the 30 ext5 models (seeds 42, 123, 2026, 0, 1).
    Correlated with the cue-conflict shape bias of R12b (mean over the two alpha values) over the 30 models, within regime and per architecture.
    Pre-registered rule of E3: the proxy is validated only if Pearson r > 0.8 (positive sign).
(b) Convergence verdict (EXPERIMENTS X8d interpretation): do the ladders (X8a/b), the plasticity controls (X8e), stitching (X8c) and the per-layer probes (X8d)
    point at the same stages? One row per architecture and method with the window each points at (normalised depth = stage index / number of stages) and a verdict.
Writes results/merged/A05_proxy_correlation.csv, A05_proxy_values.csv, A05_convergence_verdict.csv and results/figures/A05_fig_proxy.{png,pdf,csv}.
Run: python analysis/A05_proxy_convergence.py
"""
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _a04common as C  # noqa: E402

EXT5 = [42, 123, 2026, 0, 1]
TEXTURE = ['elastic_transform', 'pixelate']
SHAPE_DISRUPT = ['defocus_blur', 'motion_blur']
N_STAGES = {'mnv3': 13, 'shuf': 5, 'mvit': 7}
SHORT = {'mobilenetv3': 'mnv3', 'shufflenetv2': 'shuf', 'mobilevit': 'mvit'}


# ------------------------------------------------------------------------------------------------ (a)
def proxy():
    core = C.read('A01_core_metrics')
    core = core[core.seed.isin(EXT5)]
    acc = core.pivot_table(index=['arch', 'regime', 'seed', 'model_id'], columns='cond_id', values='acc')

    def mean_acc(names, r):
        return np.mean([r[f'c10c_{c}_s{s}'] for c in names for s in range(1, 6)])
    rows = [{'arch': a, 'regime': reg, 'seed': s, 'model_id': mid, 'proxy_eq4': mean_acc(TEXTURE, r) / mean_acc(SHAPE_DISRUPT, r)} for (a, reg, s, mid), r in acc.iterrows()]
    px = pd.DataFrame(rows)
    cue = C.read('R12b_cue_conflict')
    sb = cue.groupby('model_id').shape_bias.mean().rename('shape_bias')
    px = px.merge(sb, left_on='model_id', right_index=True)
    px.to_csv(os.path.join(C.MERGED, 'A05_proxy_values.csv'), index=False)
    out = []
    for scope, g in [('all_30_models', px)] + [(a, px[px.arch == a]) for a in sorted(px.arch.unique())] + [(f'regime_{r}', px[px.regime == r]) for r in ('pre', 'scr')]:
        r, p = sps.pearsonr(g.proxy_eq4, g.shape_bias)
        rho, pr = sps.spearmanr(g.proxy_eq4, g.shape_bias)
        out.append({'scope': scope, 'n_models': len(g), 'pearson_r': float(r), 'pearson_p': float(p), 'spearman_rho': float(rho), 'spearman_p': float(pr),
                    'validated_rule_r_gt_0.8': bool(r > 0.8)})
    cor = pd.DataFrame(out)
    cor.to_csv(os.path.join(C.MERGED, 'A05_proxy_correlation.csv'), index=False)
    return px, cor


# ------------------------------------------------------------------------------------------------ (b)
def ladder_window(lad, st, arch):
    """smallest k of the 're-init first k' ladder that recovers >= 50 % of the JPEG deficit with Holm p < 0.05 against the k = 0 control; and the k of the maximum."""
    s = lad[(lad.model_id == 'summary') & (lad.arch == arch) & lad.intervention.str.match(r'reinitF\d+$')].copy()
    s['k'] = s.intervention.str.extract(r'(\d+)')[0].astype(int)
    p = st[(st.arch == {'mnv3': 'mobilenetv3', 'shuf': 'shufflenetv2', 'mvit': 'mobilevit'}[arch]) & (st.metric == 'jpeg5') & st.contrast.str.match(r'reinitF\d+-reinitF0$')].copy()
    p['k'] = p.contrast.str.extract(r'reinitF(\d+)-')[0].astype(int)
    s = s.merge(p[['k', 'p_t_holm']], on='k', how='left').sort_values('k')
    ok = s[(s.recovery_of_jpeg_deficit >= 0.5) & (s.p_t_holm < 0.05)]
    kmin = int(ok.k.iloc[0]) if len(ok) else None
    kmax = int(s.loc[s.recovery_of_jpeg_deficit.idxmax(), 'k'])
    return kmin, kmax, float(s.recovery_of_jpeg_deficit.max()), s


def main():
    px, cor = proxy()
    lad = C.read('A05_ladder')
    lst = C.read('stats_A05_ladder')
    stitch = C.read('stats_A05_stitching')
    fd = C.read('A05_first_divergence')
    lay = C.read('A05_layer_pre_scr')
    rows = []
    for arch, n in N_STAGES.items():
        long = {'mnv3': 'mobilenetv3', 'shuf': 'shufflenetv2', 'mvit': 'mobilevit'}[arch]
        kmin, kmax, rmax, s = ladder_window(lad, lst, arch)
        # X8a ladder
        rows.append({'arch': arch, 'method': 'X8a ladder (re-init first k stages)', 'n_stages': n, 'window_stages': f'first {kmin}' if kmin else 'none reaches 50 % with Holm p < 0.05',
                     'window_norm_depth_hi': kmin / n if kmin else np.nan, 'detail': f'max recovery {rmax:.2f} at k = {kmax}; recoveries ' + ', '.join(f'k{int(k)}:{v:.2f}' for k, v in zip(s.k, s.recovery_of_jpeg_deficit))})
        # X8b single stage (mnv3 only)
        if arch == 'mnv3':
            o = lad[(lad.model_id == 'summary') & lad.intervention.str.match(r'reinitO\d+$')].copy()
            o['i'] = o.intervention.str.extract(r'(\d+)')[0].astype(int)
            o = o.sort_values('i')
            hi = o[o.recovery_of_jpeg_deficit >= 0.5]
            rows.append({'arch': arch, 'method': 'X8b single-stage re-init', 'n_stages': n, 'window_stages': ','.join(map(str, hi.i)) if len(hi) else 'none',
                         'window_norm_depth_hi': (hi.i.max() + 1) / n if len(hi) else np.nan,
                         'detail': f'stages with >= 50 % recovery (2 seeds, unadjusted): {list(hi.i)}; max at stage {int(o.loc[o.recovery_of_jpeg_deficit.idxmax(), "i"])} ({o.recovery_of_jpeg_deficit.max():.2f})'})
            # X8e plasticity vs re-init of the same 5 stages
            pl = lad[(lad.model_id == 'summary') & lad.intervention.isin(['lrx10', 'shrink', 'transplant', 'reinitF5']) & (lad.arch == arch)].set_index('intervention').recovery_of_jpeg_deficit
            rows.append({'arch': arch, 'method': 'X8e plasticity controls (first 5 stages)', 'n_stages': n, 'window_stages': 'first 5',
                         'window_norm_depth_hi': 5 / n, 'detail': f'recovery lr x10 {pl["lrx10"]:.2f}, shrink-and-perturb {pl["shrink"]:.2f}, transplant {pl["transplant"]:.2f} vs re-init {pl["reinitF5"]:.2f}'})
        # X8c stitching: cuts where a scratch front gives higher JPEG retention (paired t p < 0.05, either back receiver)
        t = stitch[(stitch.arch == arch) & (stitch.metric == 'retention')]
        pos = t[(t.mean_diff > 0) & (t.p_t < 0.05)]
        cuts = sorted(set(pos.cut.astype(int)))
        allc = sorted(set(t.cut.astype(int)))
        rows.append({'arch': arch, 'method': 'X8c stitching (front-donor effect on JPEG retention)', 'n_stages': n, 'window_stages': ('cuts ' + ','.join(map(str, cuts))) if cuts else 'no cut significant',
                     'window_norm_depth_hi': (min(cuts) / n) if cuts else np.nan,
                     'detail': f'positive in {int((t.mean_diff > 0).sum())} of {len(t)} comparisons, {len(pos)} with unadjusted p < 0.05; cuts tested {allc}'})
        # X8d per-layer RDelta under JPEG q5
        f = fd[(fd.arch == long) & (fd.metric == 'rdelta') & (fd.variant == 'jpeg_q5')].iloc[0]
        L = lay[(lay.arch == long) & (lay.metric == 'rdelta') & (lay.variant == 'jpeg_q5')]
        peak = L.loc[L.dz.abs().replace([np.inf], np.nan).idxmax(), 'depth'] if L.dz.abs().replace([np.inf], np.nan).notna().any() else np.nan
        rows.append({'arch': arch, 'method': 'X8d per-layer RDelta (JPEG q5)', 'n_stages': n, 'window_stages': f'first diverging layer {f.first_diverging_layer} (depth {f.first_diverging_depth:.2f})',
                     'window_norm_depth_hi': np.nan,
                     'detail': f'{int(f.n_sig_layers)} of {int(f.n_layers)} layers differ (Holm); largest |d_z| at depth {peak:.2f}; {f.share_sig_in_first_half:.2f} of the significant layers lie in the first half'})
    df = pd.DataFrame(rows)
    verdicts = []
    for arch, g in df.groupby('arch'):
        lad_d = g[g.method.str.startswith('X8a')].window_norm_depth_hi.iloc[0]
        st_d = g[g.method.str.startswith('X8c')].window_norm_depth_hi.iloc[0]
        long = {'mnv3': 'mobilenetv3', 'shuf': 'shufflenetv2', 'mvit': 'mobilevit'}[arch]
        f = fd[(fd.arch == long) & (fd.metric == 'rdelta') & (fd.variant == 'jpeg_q5')].iloc[0]
        frac_sig = f.n_sig_layers / f.n_layers
        early = (pd.notna(lad_d) and lad_d <= 0.5) and (pd.notna(st_d) and st_d <= 0.7)
        layer_local = frac_sig < 0.5
        if early and layer_local:
            v, why = 'converge', 'ladder, stitching and per-layer divergence all point at the early stages'
        elif early:
            v, why = 'partly', (f'ladder (first {lad_d * N_STAGES[arch]:.0f} of {N_STAGES[arch]} stages) and stitching (cuts from {st_d * N_STAGES[arch]:.0f}) point at early / middle stages, '
                                f'but the per-layer probes show divergence at {frac_sig:.0%} of all layers, from the first layer on: early stages are sufficient, not the only place')
        else:
            v, why = 'do not converge', 'the ladders and the stitching do not point at the same window'
        verdicts.append({'arch': arch, 'method': 'OVERALL', 'n_stages': N_STAGES[arch], 'window_stages': '', 'window_norm_depth_hi': np.nan, 'detail': why, 'verdict': v})
    df['verdict'] = ''
    df = pd.concat([df, pd.DataFrame(verdicts)], ignore_index=True).sort_values(['arch', 'method'], key=lambda s: s if s.name == 'arch' else s.str.replace('OVERALL', 'Z'))
    df.to_csv(os.path.join(C.MERGED, 'A05_convergence_verdict.csv'), index=False)
    figure(px)
    pd.set_option('display.width', 250, 'display.max_columns', 30, 'display.max_colwidth', 200)
    print(cor.round(4).to_string(index=False))
    print(df[['arch', 'method', 'window_stages', 'window_norm_depth_hi', 'verdict']].to_string(index=False))
    print(df[df.method == 'OVERALL'][['arch', 'verdict', 'detail']].to_string(index=False))


def figure(px):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    for arch, mk in zip(('mobilenetv3', 'shufflenetv2', 'mobilevit'), ('o', 's', '^')):
        for reg, col in (('pre', '#0072B2'), ('scr', '#D55E00')):
            g = px[(px.arch == arch) & (px.regime == reg)]
            ax.scatter(g.proxy_eq4, g.shape_bias, marker=mk, color=col, s=16, label=f'{arch} {reg}')
    ax.set_xlabel('Eq. 4 proxy (texture-disrupting / shape-disrupting accuracy)')
    ax.set_ylabel('cue-conflict shape bias')
    ax.legend(frameon=False, fontsize=6)
    C.save_fig(fig, 'A05_fig_proxy', px)
    plt.close(fig)


if __name__ == '__main__':
    main()
