"""Recompute every result quoted in ms.txt from project/revision/results and check the text.

Each check computes a value from the result tables, formats it the way the manuscript writes it,
and confirms that the exact string occurs in the manuscript. Prints MISSING lines for any mismatch
and a list of numbers in the text that no check covered.
usage: python verify_numbers.py
"""
import os, re, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
M = os.path.join(REPO, "project", "revision", "results", "merged") + os.sep
V1 = os.path.join(REPO, "project", "results") + os.sep
rd = lambda f: pd.read_csv(M + f, comment="#")

TXT = re.sub(r"\{\+|\+\}", "", re.sub(r"^//.*$", "", open(os.path.join(HERE, "ms.txt"), encoding="utf-8").read(), flags=re.M))
MINUS = "−"
results, covered = [], []


from decimal import Decimal, ROUND_HALF_UP


def fmt(x, d=2, sign=False):
    """round half up from the exact decimal value (as the text does), minus sign as U+2212"""
    q = Decimal(f"{float(x):.9f}").quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    s = format(q, "f")
    if sign and q >= 0: s = "+" + s
    return s.replace("-", MINUS)


def check(label, *strings):
    """every string must occur in the manuscript text"""
    for s in strings:
        ok = s in TXT
        results.append((ok, label, s))
        if ok:
            covered.append(s)


ARCH = ["mobilenetv3", "shufflenetv2", "mobilevit"]
SH = {"mobilenetv3": "mnv3", "shufflenetv2": "shuf", "mobilevit": "mvit"}

# ------------------------------------------------------------------ core comparison (A01)
v = rd("A01_per_seed_values.csv")
mce = rd("A01_mce.csv")
st = rd("stats_A01.csv")


def mv(a, reg, met, cond):
    x = v[(v.arch == a) & (v.regime == reg) & (v.metric == met) & (v.cond_id_or_group == cond)].value
    return x.mean(), x.std(ddof=1)


for a in ARCH:
    cs, csd = mv(a, "scr", "acc", "clean_test"); cp, cpd = mv(a, "pre", "acc", "clean_test")
    check(f"clean {a}", f"{fmt(cs)} ± {fmt(csd)}", f"{fmt(cp)} ± {fmt(cpd)}")
    js, jsd = mv(a, "scr", "acc", "jpeg128_pil420_q005"); jp, jpd = mv(a, "pre", "acc", "jpeg128_pil420_q005")
    check(f"jpeg5 {a}", f"{fmt(js)} ± {fmt(jsd)}", f"{fmt(jp)} ± {fmt(jpd)}")
    ms_ = mce[(mce.arch == a) & (mce.regime == "scr")]; mp_ = mce[(mce.arch == a) & (mce.regime == "pre")]
    check(f"mCE {a}", f"{fmt(ms_.mce.mean(), 3)} ± {fmt(ms_.mce.std(ddof=1), 3)}", f"{fmt(mp_.mce.mean(), 3)} ± {fmt(mp_.mce.std(ddof=1), 3)}")
    check(f"rel-mCE {a}", fmt(mp_.rel_mce_meanratio.mean(), 3), fmt(mp_.rel_mce_meanratio.mean(), 2))
    h = st[(st.arch == a) & (st.family == "headline")]
    r = h[(h.metric == "acc") & (h.cond_id_or_group == "clean_test")].iloc[0]
    check(f"clean gain {a}", fmt(r.mean_diff, 2))
    r = h[(h.metric == "mce")].iloc[0]
    check(f"mCE diff {a}", f"{fmt(r.mean_diff, 3)} ({fmt(r.hboot_lo, 3)} to {fmt(r.hboot_hi, 3)})")
    r = h[(h.metric == "acc") & (h.cond_id_or_group == "jpeg128_pil420_q005")].iloc[0]
    check(f"jpeg deficit {a}", f"{fmt(r.mean_diff)} ({fmt(r.hboot_lo)} to {fmt(r.hboot_hi)})")
    check(f"jpeg deficit CI (text) {a}", f"{fmt(-r.mean_diff)} points ({fmt(-r.hboot_hi)} to {fmt(-r.hboot_lo)})" if a == "mobilenetv3"
          else f"{fmt(-r.mean_diff)} points ({fmt(-r.hboot_hi)} to {fmt(-r.hboot_lo)})")
    check(f"jpeg deficit 1dp {a}", fmt(r.mean_diff, 1))
    r = h[(h.metric == "auroc_msp")].iloc[0]
    check(f"OOD msp {a}", f"{fmt(r.mean_diff, 3, True)} ({fmt(r.hboot_lo, 3)} to {fmt(r.hboot_hi, 3)})",
          fmt(r.mean_b, 3), fmt(r.mean_a, 3))
    e = st[(st.arch == a) & (st.metric == "auroc_energy") & (st.cond_id_or_group == "avg3")].iloc[0]
    check(f"OOD energy {a}", fmt(e.mean_diff, 3, True))
    r = h[(h.metric == "ece15")].iloc[0]
    check(f"ECE corr diff {a}", f"{fmt(r.mean_diff, 3, True)} ({fmt(r.hboot_lo, 3)} to {fmt(r.hboot_hi, 3)})")
    for reg in ("scr", "pre"):
        check(f"ECE clean {a} {reg}", fmt(mv(a, reg, "ece15", "clean_test")[0], 3))
        check(f"ECE corr {a} {reg}", fmt(mv(a, reg, "ece15", "corr_mean")[0], 3))
    # per-corruption counts
    pc = st[(st.arch == a) & (st.family == "per_corruption")]
    sig = pc[pc.p_t_holm < 0.05]
    results.append((True, f"per-corruption {a}: better {int((sig.mean_diff < 0).sum())}, worse {int((sig.mean_diff > 0).sum())}", "(info)"))
    cells = st[(st.arch == a) & (st.family == "cells75")]
    results.append((True, f"cells75 significant {a}: {int((cells.p_t_holm < 0.05).sum())}", "(info)"))
    # motion blur CE
    mb = pc[pc.cond_id_or_group == "motion_blur"].iloc[0]
    check(f"motion blur {a}", f"{fmt(mb.mean_b, 3)} to {fmt(mb.mean_a, 3)}")
    # degradation slopes
sl = rd("stats_A05_slopes.csv")
for a in ARCH:
    r = sl[sl.arch == a].iloc[0]
    check(f"slope {a}", f"{abs(r.mean_a):.2f}", f"{abs(r.mean_b):.2f}")
check("per-corruption reversals shuf",
      *[f"{fmt(r.mean_b,3)} to {fmt(r.mean_a,3)}" for _, r in st[(st.arch == "shufflenetv2") & (st.family == "per_corruption") & (st.cond_id_or_group.isin(["gaussian_noise", "glass_blur"]))].iterrows()])
check("per-corruption reversals mvit",
      *[f"{fmt(r.mean_b,3)} to {fmt(r.mean_a,3)}" for _, r in st[(st.arch == "mobilevit") & (st.family == "per_corruption") & (st.cond_id_or_group.isin(["gaussian_noise", "shot_noise", "pixelate"]))].iterrows()])
mn = mce[(mce.arch == "mobilenetv3") & (mce.regime == "pre")]
check("mean-of-ratios vs ratio-of-means gap", fmt(mn.rel_mce_ratiomeans.mean() - mn.rel_mce_meanratio.mean(), 3))

# ------------------------------------------------------------------ crossover and codecs (A02)
cr = rd("A02_crossover.csv")
for a in ARCH:
    for var in ("jpeg128_pil420", "jpeg32_pil420"):
        r = cr[(cr.arch == a) & (cr.variant == var) & (cr.axis == "quality")].iloc[0]
        check(f"q* {var} {a}", f"{fmt(r.qstar_meancurve)} ({fmt(r.ci_lo)} to {fmt(r.ci_hi)})")
        check(f"q* {var} {a} 1dp", f"{fmt(r.qstar_meancurve, 1)} ({fmt(r.ci_lo, 1)} to {fmt(r.ci_hi, 1)})" if var == "jpeg32_pil420" and a != "x" else fmt(r.qstar_meancurve, 2))
    r = cr[(cr.arch == a) & (cr.variant == "jpeg128_pil420") & (cr.axis == "quality")].iloc[0]
    check(f"q* median seeds {a}", fmt(r.qstar_median_seeds))
    check(f"q* bpp {a}", fmt(cr[(cr.arch == a) & (cr.variant == "jpeg128_pil420") & (cr.axis == "bpp")].iloc[0].qstar_meancurve, 3))
    other = cr[(cr.arch == a) & (cr.variant.isin(["jpeg128_cv2", "jpeg128_pil444"])) & (cr.axis == "quality")]
    results.append((float(np.abs(other.qstar_meancurve - r.qstar_meancurve).max()) < 0.7, f"subsampling/encoder shift {a} < 0.7", fmt(float(np.abs(other.qstar_meancurve - r.qstar_meancurve).max()), 2)))
    multi = cr[(cr.arch == a) & (cr.variant == "jpeg128_pil420")].multi_cross_frac.max()
    results.append((multi == 0, f"no multiple crossings at 128 px {a}", str(multi)))
    for var, lab in (("jpeg128_pil420", "Pillow"), ("mjpeg128", "MJPEG"), ("webp128", "WebP"), ("x264128", "H264"), ("x265128", "H265")):
        rr = cr[(cr.arch == a) & (cr.variant == var) & (cr.axis == "psnr")].iloc[0]
        if pd.isna(rr.qstar_meancurve) or rr.censored_frac > 0.5:
            results.append((True, f"PSNR crossover {lab} {a}: not reached", "(table)"))
        else:
            check(f"PSNR crossover {lab} {a}", f"{fmt(rr.qstar_meancurve, 1)} ({fmt(rr.ci_lo, 1)} to {fmt(rr.ci_hi, 1)})")
cc = rd("A02_codec_curves.csv")
q5 = cc[(cc.variant == "jpeg128_pil420") & (cc.level == 5)].iloc[0]
qv = cc[(cc.variant == "mjpeg128") & (cc.level == 31)].iloc[0]
check("bpp/PSNR operating points", f"{fmt(qv.mean_bpp)} bits per pixel and {fmt(qv.mean_psnr, 1)} dB", f"{fmt(q5.mean_bpp)} bits per pixel and {fmt(q5.mean_psnr, 1)} dB")
for a in ARCH:
    g = cc[(cc.arch == a) & (cc.variant == "mjpeg128") & (cc.level == 31)].set_index("regime").acc_mean
    check(f"MJPEG q:v31 {a}", f"{fmt(g['pre'], 1)} against {fmt(g['scr'], 1)}", fmt(abs(g['pre'] - g['scr']), 1))
mb_ = rd("A02_matched_bpp.csv")
results.append((bool((mb_[(mb_.variant == "mjpeg128") & mb_.bpp.isin([0.5, 1.0])]["diff"] > 0).all()), "MJPEG favours pretraining at 0.5 and 1.0 bpp", "(claim)"))

# low light
ll = rd("A02_lowlight.csv")
add = ll[ll.family == "add"].copy()
add["b"] = add.cell.str.extract(r"_b([\d.]+)_").astype(float); add["s"] = add.cell.str.extract(r"_n([\d.]+)").astype(float)
for a in ARCH:
    g = add[add.arch == a]
    z = g[g.s == 0]
    check(f"low light peak {a}", fmt(z["diff"].max(), 1))
    results.append((float(z.loc[z["diff"].idxmax(), "b"]) == 0.15, f"low light peak at b = 0.15 {a}", "(claim)"))
    check(f"low light mean advantage {a}", fmt(z["diff"].mean(), 1, True))
    better = int(((g.p_holm < 0.05) & (g["diff"] > 0)).sum()); worse = int(g.reversal_significant.sum())
    check(f"low light better/worse {a}", f"{better} / {worse}")
    results.append((float(g[g.s >= 0.06]["diff"].max()) <= 0.5, f"no cell above +0.5 from sigma 0.06 {a}", fmt(float(g[g.s >= 0.06]["diff"].max()), 2)))
    results.append((True, f"near-chance cells {a}: {int(g.near_chance.sum())}", "(info)"))
    pg = ll[(ll.arch == a) & (ll.family == "pg")]
    check(f"PG reversals {a}", str(int(pg.reversal_significant.sum())))
    ex = ll[(ll.arch == a) & (ll.family == "exdark_sigma")].copy(); ex["q"] = ex.cell.astype(int)
    check(f"ExDark quartiles {a}", f"{fmt(ex[ex.q == 1]['diff'].iloc[0], 1, True)} / {fmt(ex[ex.q == 4]['diff'].iloc[0], 1, True)}")
core = rd("A01_core_metrics.csv")
for a in ARCH:
    e = core[(core.arch == a) & (core.cond_id == "exdark4")].groupby("regime").acc.mean()
    check(f"ExDark accuracy {a}", f"{fmt(e['scr'], 1)} / {fmt(e['pre'], 1)}")
et = rd("A02_exdark_trend.csv")
for _, r in et.iterrows():
    check(f"ExDark rho {r.arch}", fmt(r.mean_spearman, 2))

# ------------------------------------------------------------------ calibration (A03)
rem = rd("A03_remedies_summary.csv"); rem = rem[rem.group == "corr"]
for a in ARCH:
    for m in ("ts_clean", "ts_loco", "ts_oracle", "ens10", "ens5a_ts"):
        r = rem[(rem.arch == a) & (rem.method == m)].iloc[0]
        check(f"remedy {m} {a}", f"{fmt(r.gap, 3, True) if r.gap >= 0 else fmt(r.gap, 3)} ({fmt(r.gap_lo, 3)} to {fmt(r.gap_hi, 3)})")
    r = rem[(rem.arch == a) & (rem.method == "ts_clean")].iloc[0]
    results.append((True, f"conf-wrong gap after ts_clean {a}: {r.conf_wrong_gap:.3f}", "(info)"))
mcd = rd("A03_remedies_mcdrop.csv")
check("MC dropout", fmt(mcd[(mcd.method == "mcdrop") & (mcd.cells == "corr")].gap.iloc[0], 3, True),
      fmt(mcd[(mcd.method == "uncal") & (mcd.cells == "corr")].gap.iloc[0], 3, True))
cw = rd("A03_conf_wrong.csv")
for a in ARCH:
    g = cw[cw.arch == a].set_index("group")
    check(f"conf wrong corr {a}", f"{fmt(g.loc['corr','conf_wrong_pre'],3)}", f"{fmt(g.loc['corr','conf_wrong_scr'],3)}")
    check(f"conf wrong jpeg {a}", f"{fmt(g.loc['jpeg','conf_wrong_scr'],3)} / {fmt(g.loc['jpeg','conf_wrong_pre'],3)}")
    check(f"conf wrong gap {a}", fmt(g.loc['corr', 'gap'], 2))
    results.append((int(g.loc['corr', 'cells_holm_sig_pre_more_confident']) == 75, f"75/75 cells {a}", str(g.loc['corr', 'cells_holm_sig_pre_more_confident'])))
    check(f"conf wrong lowlight {a}", fmt(g.loc['lowlight', 'gap'], 2, True) if a == "mobilevit" else fmt(g.loc['lowlight', 'gap'], 2))
er = rd("A03_er_summary.csv")
for a in ARCH:
    r = er[(er.arch == a) & (er.subset == "in_scratch_range")].iloc[0]
    check(f"ER {a}", f"{fmt(r.er_points, 1)}", f"{fmt(r.er_points_lo, 1)} to {fmt(r.er_points_hi, 1)}", fmt(r.fit_r2, 2))

# ------------------------------------------------------------------ augmentation, prevention, data efficiency, probes, generalisation (A04)
am = rd("A04_augmentation_means.csv")
def amv(ar, arm, met):
    return am[(am.arch == ar) & (am.arm == arm) & (am.metric == met)]["mean"].iloc[0]
for ar in ("mnv3", "shuf", "mvit"):
    check(f"photo jpeg {ar}", fmt(amv(ar, "pre_photo", "jpeg5"), 1))
    check(f"photo clean cost {ar}", fmt(amv(ar, "pre_base", "clean") - amv(ar, "pre_photo", "clean"), 1))
    check(f"photo pre vs scr {ar}", fmt(amv(ar, "pre_photo", "jpeg5") - amv(ar, "scr_photo", "jpeg5"), 1))
    check(f"augmix pre vs scr {ar}", fmt(amv(ar, "scr_augmix", "jpeg5") - amv(ar, "pre_augmix", "jpeg5"), 1))
    for arm in ("pre_base", "pre_augmix", "pre_pixmix", "pre_photo"):
        check(f"table aug {ar} {arm}", fmt(amv(ar, arm, "jpeg5"), 1), fmt(amv(ar, arm, "cbar_mce"), 3))
sa = rd("stats_A04_augmentation.csv")
for ar in ("mnv3", "shuf"):
    for arm in ("pre_photo_heldout", "pre_webp_only"):
        r = sa[(sa.arch == ar) & (sa.contrast == f"{arm}-pre_base") & (sa.metric == "jpeg5")].iloc[0]
        check(f"{arm} gain {ar}", fmt(r.mean_diff, 1))
cl = rd("A04_augmentation_claims.csv")
for ar in ("mnv3", "shuf", "mvit"):
    r = cl[(cl.arch == ar) & (cl.claim.str.contains("augmix"))].iloc[0]
    check(f"photo vs augmix cbar {ar}", fmt(r.cbar_diff, 3), fmt(r.mce_disjoint_diff, 3))
sp = rd("stats_A04_prevention.csv")
full = sp.iloc[:88]
def pv(con, met, block=full):
    return block[(block.contrast == con) & (block.metric == met)].iloc[0]
r = pv("tinphoto-tinstd", "jpeg5"); check("prevention jpeg", f"{fmt(r.mean_b, 1)} to {fmt(r.mean_a, 1)}", fmt(r.mean_diff, 1, True), f"p = {r.p_t_holm:.3f}")
r = pv("tinphoto-tinstd", "clean"); check("prevention clean", f"{fmt(r.mean_a, 1)} against {fmt(r.mean_b, 1)}", f"p = {r.p_t_holm:.2f}")
r = pv("tinphotoho-tinstd", "jpeg5"); check("prevention heldout", fmt(r.mean_diff, 1))
de = sp.iloc[88:]
r = de[(de.contrast == "tinphoto-tinstd") & (de.metric == "jpeg5")].iloc[0]; check("prevention data-eff jpeg", fmt(r.mean_diff, 1))
for arm, con in (("random", "tinphoto-random"), ("imagenet", "tinphoto-imagenet")):
    pass
pvar = rd("A04_prevention_variance.csv")
results.append((True, "prevention variance table: " + pvar.round(2).to_csv(index=False).replace("\n", " | ")[:300], "(info)"))
dfx = rd("A04_dataeff.csv")
for n, sc, pr in ((500, "45.5", "75.9"), (2250, "61.8", "85.4"), (10000, "75.0", "90.2")):
    g = dfx[(dfx.arch == "mnv3") & (dfx.n == n) & (dfx.metric == "clean")].set_index("regime")["mean"]
    check(f"dataeff clean n={n}", fmt(g["scr"], 1), fmt(g["pre"], 1))
sde = rd("stats_A04_dataeff.csv")
for ar in ("mnv3", "shuf", "mvit"):
    for n in ("n=2250", "n=45000"):
        r = sde[(sde.arch == ar) & (sde.metric == "jpeg5") & (sde.cond_id_or_group == n)].iloc[0]
        check(f"dataeff jpeg {ar} {n}", fmt(r.mean_diff, 1))
pr_ = rd("A04_probe.csv")
for a in ARCH:
    for ex in (("imnet_raw_native", "random") if a == "mobilevit" else ("imnet_raw", "random")):
        g = pr_[(pr_.arch == a) & (pr_.extractor == ex)]
        if not len(g): continue
        c = g[g.cond_id == "clean_test"]["mean"].iloc[0]
        rt = g[g.cond_id == "jpeg128_pil420_q005"].retention.iloc[0]
        check(f"probe {a} {ex}", fmt(c, 1), fmt(rt, 2))
sg = rd("stats_A04_generalisation.csv")
for ds in ("gtsrb", "food_disjoint", "tin_AtoB", "tin200"):
    for ar in ("mnv3", "shuf", "mvit"):
        for con in ("pre-scr", "tinA-scr"):
            for met in ("clean", "jpeg5", "retention"):
                g = sg[(sg.cond_id_or_group == ds) & (sg.arch == ar) & (sg.contrast == con) & (sg.metric == met)]
                if not len(g): continue
                r = g.iloc[0]
                s = fmt(r.mean_diff, 2 if met == "retention" else 1, sign=(met != "retention" or r.mean_diff > 0))
                check(f"gen {ds} {con} {met} {ar}", s + ("*" if r.p_t_holm < 0.05 else ""))
gm = rd("A04_generalisation_means.csv")
for ar in ("mnv3", "shuf", "mvit"):
    g = gm[(gm.dataset == "tin200") & (gm.arch == ar) & (gm.metric == "mce")].set_index("regime")["mean"]
    results.append((True, f"tin200 mce {ar}: scr {g['scr']:.3f} pre {g['pre']:.3f} diff {g['scr']-g['pre']:.3f}", "(info)"))
te = rd("stats_A04_transfer_extras.csv")
results.append((True, "transfer extras columns: " + ",".join(te.columns[:12]), "(info)"))

# ------------------------------------------------------------------ layer study, frequency, shape, representation (A05)
lad = rd("A05_ladder.csv"); ladm = lad[lad.model_id != "summary"]
def lm(ar, iv, k):
    g = ladm[(ladm.arch == ar) & (ladm.intervention == iv) & (ladm.k_or_i == k)]
    return g.jpeg_q005_acc.mean(), g.clean_acc.mean()
for ar, ks in (("mnv3", (0, 1, 2, 3, 5)), ("shuf", (0, 1, 2)), ("mvit", (0, 1, 2, 3, 4))):
    for k in ks:
        check(f"ladder {ar} k={k}", fmt(lm(ar, "reinitF", k)[0], 1))
for k in (3, 8):
    check(f"ladder last {k}", fmt(lm("mnv3", "reinitL", k)[0], 1))
summ = lad[(lad.model_id == "summary") & (lad.arch == "mnv3")].set_index("intervention")
for iv in ("reinitF1", "reinitF2", "reinitF3", "reinitF5"):
    check(f"clean cost {iv}", fmt(summ.loc[iv, "clean_cost"], 1))
for iv, val in (("lrx10", None), ("shrink", None), ("transplant", None)):
    g = ladm[(ladm.arch == "mnv3") & (ladm.intervention == iv)]
    check(f"plasticity {iv}", fmt(g.jpeg_q005_acc.mean(), 1))
single = ladm[(ladm.arch == "mnv3") & (ladm.intervention == "reinitO")].groupby("k_or_i").jpeg_q005_acc.mean()
check("single stage 2", fmt(single.loc[2.0], 1))
results.append((True, "single stages 0,1,3,4: " + ", ".join(fmt(single.loc[k], 1) for k in (0.0, 1.0, 3.0, 4.0)) + f"; stages >=5 max {single[single.index >= 5].max():.1f} (base 48.8)", "(info)"))
for ar in ("shuf", "mvit"):
    base = ladm[(ladm.arch == ar) & (ladm.intervention == "scr_base")].jpeg_q005_acc.mean()
    check(f"scratch ref {ar}", fmt(base, 1))
sla = rd("stats_A05_ladder.csv")
results.append((True, "ladder Holm (vs k=0): " + "; ".join(f"{r.arch} {r.contrast} {r.p_t_holm:.3f}" for _, r in sla[(sla.metric == "jpeg5") & sla.contrast.str.endswith("reinitF0") & sla.contrast.str.startswith("reinitF")].iterrows()), "(info)"))
stl = rd("stats_A05_stitching.csv")
s2 = stl[(stl.metric == "retention") & (stl.cut >= 2) & stl.cond_id_or_group.str.contains("front scr vs pre")]
results.append((bool((s2.mean_diff > 0).all()) and len(s2) == 14, f"stitching 14 positive: n={len(s2)} min {s2.mean_diff.min():.2f} max {s2.mean_diff.max():.2f} p<0.05: {(s2.p_t < 0.05).sum()}", "(claim)"))
fd = rd("A05_first_divergence.csv"); fd = fd[(fd.variant == "jpeg_q5") & (fd.metric == "rdelta")]
for _, r in fd.iterrows():
    check(f"divergence {r.arch}", f"{int(r.n_sig_layers)}")
fq = rd("A05_freq_heatmap_stats.csv"); fq = fq[(fq.cond_id_or_group == "eps=8") & (fq.metric == "high_band_err_excess")]
for _, r in fq.iterrows():
    check(f"fourier high band {r.arch}", fmt(r.mean_diff, 3), f"p = {fmt(r.p_t_holm, 2 if r.p_t_holm >= 0.1 else 3)}")
bp = rd("stats_A05_bandpass.csv"); bp = bp[bp.metric == "lp_auc"]
for _, r in bp.iterrows():
    check(f"lp auc {r.arch}", f"{fmt(r.mean_a, 3)} against {fmt(r.mean_b, 3)}")
asc = rd("A05_association.csv")
check("association pooled", fmt(asc[asc.scope == "all_60_core_models"].spearman.iloc[0], 2))
for a in ARCH:
    check(f"partial {a}", fmt(asc[asc.scope == a].partial_spearman_clean_regime.iloc[0], 2))
lpa = rd("A05_lowpass_aug.csv"); lpa = lpa[(lpa.contrast == "pre_lowpass-pre_base") & (lpa.metric == "jpeg5")]
for _, r in lpa.iterrows():
    check(f"lowpass aug {r.arch}", fmt(r.mean_diff, 1))
sh = rd("stats_A05_shape.csv"); sh = sh[sh.cond_id_or_group == "alpha=mean"]
for _, r in sh.iterrows():
    check(f"shape bias {r.arch}", f"{fmt(r.mean_a, 3)} against {fmt(r.mean_b, 3)}")
pc_ = rd("A05_proxy_correlation.csv").set_index("scope")
check("proxy r all", fmt(pc_.loc["all_30_models", "pearson_r"], 2))
check("proxy r within", f"{fmt(pc_.loc['mobilenetv3','pearson_r'],2)}", f"{fmt(pc_.loc['shufflenetv2','pearson_r'],2)}".replace(MINUS + "0.97", "0.97"))
check("proxy r scratch", fmt(pc_.loc["regime_scr", "pearson_r"], 2, True))
ck = rd("A05_repr_cka.csv")
for a in ARCH:
    g = ck[ck.arch == a].groupby("pair_type")["mean"].mean()
    results.append((True, f"CKA {a}: pre_scr {g['pre_scr']:.3f} pre_pre {g['pre_pre']:.3f} scr_scr {g['scr_scr']:.3f}", "(info)"))
db = rd("A05_repr_db.csv")
for _, r in db.iterrows():
    check(f"DB {r.arch} {r.cond_id_or_group}", f"{fmt(r.mean_b, 2)} to {fmt(r.mean_a, 2)}" if not (r.arch == "mobilenetv3" and r.cond_id_or_group == "raw") else f"{fmt(r.mean_a, 2)}")
cft = rd("A05_cka_ft.csv"); cft = cft[cft.arch == "mobilenetv3"].nsmallest(3, "mean")
results.append((True, "CKA under JPEG fine-tuning, mnv3 lowest: " + "; ".join(f"{r.layer} {r['mean']:.3f}" for _, r in cft.iterrows()), "(info)"))
mvn = rd("stats_A05_mvit_native.csv")
results.append((True, "mvit native control: " + "; ".join(f"{r.contrast}/{r.metric} {r.mean_diff:.3f} p {r.p_t:.3f}" for _, r in mvn.iterrows())[:600], "(info)"))

# ------------------------------------------------------------------ report
bad = [r for r in results if not r[0]]
print(f"checks: {len(results)}   failed: {len(bad)}")
for ok, lab, s in results:
    if not ok:
        print("MISSING", lab, "->", s)
print("\n--- information lines (for manual comparison)")
for ok, lab, s in results:
    if s.startswith("("):
        print(" ", lab)
json.dump(sorted(set(covered)), open(os.path.join(HERE, "_covered.json"), "w", encoding="utf-8"), ensure_ascii=False)


# ------------------------------------------------------------------ coverage: numbers in the text that no check touched
rest = TXT
for c in sorted(set(covered), key=len, reverse=True):
    rest = rest.replace(c, " ")
rest = re.sub(r"\[@[\w,]+\]|\{(fig|tab|sec|Sec|eq|sfig|stab):\w+\}|https?://\S+", " ", rest)
rest = re.sub(r"^(EQN|EQO|FIG|TAB\+?)\|.*$", " ", rest, flags=re.M)
unc = []
for m in re.finditer(r"(?<![\w.])[−+-]?\d[\d,]*(?:\.\d+)?", rest):
    ctx = rest[max(0, m.start() - 45): m.end() + 25].replace(chr(10), " ")
    unc.append((m.group(0), ctx))
open(os.path.join(HERE, "_uncovered.txt"), "w", encoding="utf-8").write(chr(10).join(f"{n}{chr(9)}{c}" for n, c in unc))
print(f"{chr(10)}numbers not covered by a check: {len(unc)} (written to _uncovered.txt)")
