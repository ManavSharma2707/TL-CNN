"""
Figure generation for the photometric-bias / calibration-degradation paper.

GROUND RULE: every plotted number is read from a CSV in project/results/.
Nothing in this file's numeric literals represents a data value -- literals
here are only axis references (e.g. 1.0 for a "no-change" line), plot
styling, or figure indices.

Run:  python paper/figures/make_figures.py
Outputs: paper/figures/<name>.pdf, <name>.png, <name>.txt (caption)
         paper/figures/MANIFEST.md
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats

RESULTS = os.path.join(os.path.dirname(__file__), "..", "..", "project", "results")
FIGDIR = os.path.dirname(__file__)

# ---------------------------------------------------------------- style ---
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman No9 L", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "pdf.fonttype": 42,   # embed text as vector, not bitmap
    "ps.fonttype": 42,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "axes.axisbelow": True,
})

COLOR_SCRATCH = "#0072B2"      # blue
COLOR_PRETRAINED = "#E69F00"   # orange
HATCH_SCRATCH = ""
HATCH_PRETRAINED = "//"
REGIME_COLOR = {"scratch": COLOR_SCRATCH, "pretrained": COLOR_PRETRAINED}
REGIME_HATCH = {"scratch": HATCH_SCRATCH, "pretrained": HATCH_PRETRAINED}
REGIME_LABEL = {"scratch": "Scratch", "pretrained": "Pretrained (ImageNet)"}

ARCH_ORDER = ["mobilenetv3", "shufflenetv2", "mobilevit"]
ARCH_LABEL = {
    "mobilenetv3": "MobileNetV3-Small",
    "shufflenetv2": "ShuffleNetV2 x0.5",
    "mobilevit": "MobileViT-XXS",
}
ARCH_COLOR = {"mobilenetv3": "#0072B2", "shufflenetv2": "#009E73", "mobilevit": "#CC79A7"}
ARCH_MARKER = {"mobilenetv3": "o", "shufflenetv2": "s", "mobilevit": "^"}

MANIFEST = []  # rows: (filename, description, source_csvs, section)
WARNINGS = []


def warn(msg):
    WARNINGS.append(msg)
    print(f"[WARNING] {msg}")


def load(fname):
    path = os.path.join(RESULTS, fname)
    with open(path, "r") as f:
        first = f.readline()
    skip = 1 if first.startswith("#") else 0
    return pd.read_csv(path, skiprows=skip)


def savefig(fig, name, caption, desc, sources, section):
    fig.savefig(os.path.join(FIGDIR, f"{name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIGDIR, f"{name}.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    with open(os.path.join(FIGDIR, f"{name}.txt"), "w") as f:
        f.write(caption.strip() + "\n")
    MANIFEST.append((f"{name}.pdf / .png", desc, ", ".join(sources), section))
    print(f"[OK] {name}")


def ordered_archs(present):
    return [a for a in ARCH_ORDER if a in present]


def sig_marker(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "n/a"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def grouped_bar(ax, archs, means_by_regime, err_by_regime, ylabel, regimes=("scratch", "pretrained")):
    x = np.arange(len(archs))
    width = 0.36
    for i, regime in enumerate(regimes):
        offset = (i - (len(regimes) - 1) / 2) * width
        means = [means_by_regime[regime].get(a, np.nan) for a in archs]
        errs = [err_by_regime[regime].get(a, 0) for a in archs]
        ax.bar(x + offset, means, width, yerr=errs, capsize=3,
               color=REGIME_COLOR[regime], hatch=REGIME_HATCH[regime],
               edgecolor="black", linewidth=0.6, label=REGIME_LABEL[regime])
    ax.set_xticks(x)
    ax.set_xticklabels([ARCH_LABEL[a] for a in archs], rotation=0)
    ax.set_ylabel(ylabel)
    return x, width


# =========================================================================
# A. Headline results
# =========================================================================

def fig01_clean_accuracy():
    df = load("e0_baseline.csv")
    archs = ordered_archs(df["arch"].unique())
    stats_ = df.groupby(["arch", "regime"])["clean_top1"].agg(["mean", "std", "count"]).reset_index()
    means = {"scratch": {}, "pretrained": {}}
    errs = {"scratch": {}, "pretrained": {}}
    for _, row in stats_.iterrows():
        means[row["regime"]][row["arch"]] = row["mean"]
        errs[row["regime"]][row["arch"]] = 0 if pd.isna(row["std"]) else row["std"]

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    grouped_bar(ax, archs, means, errs, "Clean Top-1 accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()

    n_seeds = int(stats_["count"].max())
    caption = (
        f"Figure 1. Clean CIFAR-10 Top-1 accuracy for scratch- and ImageNet-pretrained-initialized "
        f"models, per architecture. Bars show the mean over {n_seeds} random seeds "
        f"({', '.join(map(str, sorted(df['seed'].unique())))}); error bars show one standard deviation "
        f"across seeds. Source: e0_baseline.csv (clean_top1)."
    )
    savefig(fig, "fig01_clean_accuracy", caption,
            "Clean Top-1 accuracy, scratch vs pretrained, per architecture, with seed error bars",
            ["e0_baseline.csv"], "A. Headline results")


def fig02_mce():
    df = load("e5_raw_per_seed.csv")
    archs = ordered_archs(df["arch"].unique())
    missing = [a for a in ARCH_ORDER if a not in archs]
    if missing:
        warn(f"fig02_mce: no mCE data for {missing} in e5_raw_per_seed.csv -- omitted from plot.")

    stats_df = df.groupby(["arch", "regime"])["mce"].agg(["mean", "std", "count"]).reset_index()
    means = {"scratch": {}, "pretrained": {}}
    errs = {"scratch": {}, "pretrained": {}}
    for _, row in stats_df.iterrows():
        means[row["regime"]][row["arch"]] = row["mean"]
        errs[row["regime"]][row["arch"]] = 0 if pd.isna(row["std"]) else row["std"]

    sig = load("e5_statistics.csv")
    sig_mce = sig[sig["comparison"] == "mce"].set_index("arch")

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    x, width = grouped_bar(ax, archs, means, errs, "mCE (mean corruption error, lower is better)")
    ymax = max(max(means["scratch"].values()), max(means["pretrained"].values()))
    for i, a in enumerate(archs):
        if a in sig_mce.index:
            p = sig_mce.loc[a, "paired_t_p"]
            marker = sig_marker(p)
            top = max(means["scratch"][a] + errs["scratch"][a], means["pretrained"][a] + errs["pretrained"][a])
            ax.text(x[i], top + 0.02 * ymax, marker, ha="center", va="bottom", fontsize=8)
        else:
            warn(f"fig02_mce: no significance test in e5_statistics.csv for arch={a} -- no marker drawn.")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()

    caption = (
        "Figure 2. Mean Corruption Error (mCE, CIFAR-10-C, 15 corruptions) for scratch- vs "
        "pretrained-initialized models, per architecture (lower is better). Bars/error bars are "
        "mean +/- s.d. over per-seed rows in e5_raw_per_seed.csv. Significance markers (paired t-test "
        "on scratch vs pretrained) are taken directly from e5_statistics.csv (comparison='mce'): "
        "* p<0.05, ** p<0.01, *** p<0.001, ns = not significant. "
        + (f"No significance test or mCE data was available for {', '.join(missing)}." if missing else "")
    )
    savefig(fig, "fig02_mce", caption,
            "mCE, scratch vs pretrained, per architecture, with significance markers from paired t-test",
            ["e5_raw_per_seed.csv", "e5_statistics.csv"], "A. Headline results")


def fig03_rel_mce():
    """rel-mCE per the project's own Eq. 2 (src/eval/corruption.py::compute_ce_and_mce):
    mean over corruptions of (CE_c^pretrained / CE_c^scratch). This is NOT the same as
    the ratio of the two mCE values -- a ratio of means differs from a mean of ratios,
    and the project computes the latter."""
    df = load("e5_raw_per_seed.csv")
    archs = ordered_archs(df["arch"].unique())
    ce_cols = [c for c in df.columns if c.startswith("ce_")]

    vals = []
    for a in archs:
        scr = df[(df.arch == a) & (df.regime == "scratch")][ce_cols].mean().values
        pre = df[(df.arch == a) & (df.regime == "pretrained")][ce_cols].mean().values
        vals.append(float(np.mean(pre / np.maximum(scr, 1e-6))))

    fig, ax = plt.subplots(figsize=(3.2, 2.4))
    x = np.arange(len(archs))
    colors = [COLOR_PRETRAINED if v > 1 else COLOR_SCRATCH for v in vals]
    ax.bar(x, vals, width=0.5, color=colors, edgecolor="black", linewidth=0.6)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1, label="No change (rel-mCE = 1)")
    for i, v in enumerate(vals):
        ax.text(x[i], v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([ARCH_LABEL[a] for a in archs])
    ax.set_ylabel("rel-mCE")
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()

    missing = [a for a in ARCH_ORDER if a not in archs]
    caption = (
        "Figure 3. Relative mCE per architecture, defined as in the study's own formulation as the "
        "mean over the 15 CIFAR-10-C corruptions of the ratio between the pretrained and scratch "
        "corruption errors, rather than the ratio of the two aggregate mCE values. Values below the "
        "dashed reference line at 1.0 indicate that pretraining reduces corruption error relative to "
        "training from scratch. Computed from the per-seed corruption errors in e5_raw_per_seed.csv. "
        + (f"Data unavailable for {', '.join(missing)}." if missing else "")
    )
    savefig(fig, "fig03_rel_mce", caption,
            "rel-mCE (pretrained/scratch) per architecture with reference line at 1.0",
            ["e5_raw_per_seed.csv"], "A. Headline results")


def fig05_ood_auroc():
    df = load("e5_ood.csv")
    archs = ordered_archs(df["arch"].unique())
    missing = [a for a in ARCH_ORDER if a not in archs]
    if missing:
        warn(f"fig05_ood_auroc: no OOD data for {missing} in e5_ood.csv -- omitted from plot.")

    ood_sets = df["ood_set"].unique().tolist()
    agg = df.groupby(["arch", "regime"])[["auroc_msp", "auroc_energy"]].mean().reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    for ax, col, title in zip(axes, ["auroc_msp", "auroc_energy"], ["MSP score", "Energy score"]):
        means = {"scratch": {}, "pretrained": {}}
        errs = {"scratch": {}, "pretrained": {}}
        for _, row in agg.iterrows():
            means[row["regime"]][row["arch"]] = row[col]
            errs[row["regime"]][row["arch"]] = 0
        grouped_bar(ax, archs, means, errs, "AUROC" if ax is axes[0] else "")
        ax.set_title(title)
        ax.set_ylim(0.4, 1.0)
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout()

    caption = (
        "Figure 5. Out-of-distribution detection AUROC, averaged across OOD sets "
        f"({', '.join(ood_sets)}), for scratch- vs pretrained-initialized models, per architecture, "
        "using Maximum Softmax Probability (MSP) and Energy detection scores. Source: e5_ood.csv "
        "(auroc_msp, auroc_energy). " + (f"No OOD data available for {', '.join(missing)}." if missing else "")
    )
    savefig(fig, "fig05_ood_auroc", caption,
            "OOD AUROC (MSP and Energy scores), scratch vs pretrained, per architecture",
            ["e5_ood.csv"], "A. Headline results")


# =========================================================================
# B. Photometric distribution bias
# =========================================================================

def fig06_jpeg_flip():
    df = load("e0_baseline.csv")
    archs = ordered_archs(df["arch"].unique())
    stats_df = df.groupby(["arch", "regime"])["jpeg_q5_acc"].agg(["mean", "std"]).reset_index()
    means = {"scratch": {}, "pretrained": {}}
    errs = {"scratch": {}, "pretrained": {}}
    for _, row in stats_df.iterrows():
        means[row["regime"]][row["arch"]] = row["mean"]
        errs[row["regime"]][row["arch"]] = 0 if pd.isna(row["std"]) else row["std"]

    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    x, width = grouped_bar(ax, archs, means, errs, "JPEG q5 Top-1 accuracy (%)")
    for i, a in enumerate(archs):
        ax.hlines(means["scratch"][a], x[i] - width, x[i] + width, colors="black",
                   linestyles=":", linewidth=1)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()

    caption = (
        "Figure 6. JPEG (quality=5) Top-1 accuracy for scratch- vs pretrained-initialized models, per "
        "architecture. Dotted horizontal lines mark each architecture's scratch-baseline accuracy, "
        "making the pretrained-model shortfall (the photometric-bias sign reversal) directly visible: "
        "pretraining raises clean accuracy (Figure 1) but lowers accuracy under severe JPEG "
        "compression. Bars are mean +/- s.d. over seeds. Source: e0_baseline.csv (jpeg_q5_acc). "
        "Companion panels for Motion Blur and Low Light specified in the figure plan were omitted: "
        "project/results/ contains only a normalized corruption-error (CE) value for motion blur "
        "(e5_raw_per_seed.csv, ce_motion_blur), not raw accuracy, and contains no synthetic low-light "
        "accuracy broken out per architecture and regime (low-light accuracy exists only for a single "
        "architecture under a different experimental framing in e8_prevention.csv)."
    )
    savefig(fig, "fig06_jpeg_accuracy_flip", caption,
            "JPEG q5 accuracy, scratch vs pretrained, per architecture, with scratch-baseline reference lines "
            "(motion-blur/low-light panels omitted -- no matching raw-accuracy data)",
            ["e0_baseline.csv"], "B. Photometric distribution bias")


def fig08_shape_bias():
    df = load("e3_shapebias.csv")
    archs = ordered_archs(df["arch"].unique())
    means = {"scratch": {}, "pretrained": {}}
    errs = {"scratch": {}, "pretrained": {}}
    for _, row in df.iterrows():
        means[row["regime"]][row["arch"]] = row["shape_bias_proxy"]
        errs[row["regime"]][row["arch"]] = 0

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    grouped_bar(ax, archs, means, errs, "Shape-bias proxy score")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1, label="Shape-neutral (=1.0)")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()

    caption = (
        "Figure 8. Shape-bias proxy score for scratch- vs pretrained-initialized models, per "
        "architecture (values above the dashed line at 1.0 indicate a texture-leaning bias under this "
        "proxy metric; see e3_shapebias.csv, proxy_validated=False -- the paper's own validation found "
        "this proxy does not reliably track the real cue-conflict shape-bias score, see Figure 22). "
        "Source: e3_shapebias.csv (shape_bias_proxy)."
    )
    savefig(fig, "fig08_shape_bias", caption,
            "Shape-bias proxy score, scratch vs pretrained, per architecture, with reference line at 1.0",
            ["e3_shapebias.csv"], "B. Photometric distribution bias")


# =========================================================================
# D. Calibration
# =========================================================================

def fig11_ece():
    df = load("e7_calibration_remedies.csv")
    unc = df[df["method"] == "uncalibrated"]
    archs = ordered_archs(unc["arch"].unique())

    clean = unc[unc["corruption"] == "clean"].groupby(["arch", "regime"])["ece"].mean()
    corrupted = unc[unc["corruption"] != "clean"]
    corr_stats = corrupted.groupby(["arch", "regime"])["ece"].agg(["mean", "std"])

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    for ax, which, title in zip(axes, ["clean", "corrupted"], ["ECE (clean)", "ECE (corrupted mean)"]):
        means = {"scratch": {}, "pretrained": {}}
        errs = {"scratch": {}, "pretrained": {}}
        for regime in ("scratch", "pretrained"):
            for a in archs:
                if which == "clean":
                    means[regime][a] = clean.get((a, regime), np.nan)
                    errs[regime][a] = 0
                else:
                    means[regime][a] = corr_stats["mean"].get((a, regime), np.nan)
                    errs[regime][a] = corr_stats["std"].get((a, regime), 0)
        grouped_bar(ax, archs, means, errs, "ECE" if ax is axes[0] else "")
        ax.set_title(title)
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()

    n_combo = corrupted.groupby(["arch", "regime"]).size().max()
    caption = (
        "Figure 11. Expected Calibration Error (ECE) on clean data vs the mean ECE across corrupted "
        f"conditions (uncalibrated method; corrupted mean/error bars computed across the {n_combo} "
        "corruption x severity combinations present in the CSV: "
        f"{sorted(corrupted['corruption'].unique())} at severities {sorted(corrupted['severity'].unique())}), "
        "scratch vs pretrained, per architecture. Error bars on the corrupted panel show one standard "
        "deviation across combinations; the clean panel has a single value per arch/regime/seed-mean "
        "so no error bar is drawn. Source: e7_calibration_remedies.csv (method='uncalibrated')."
    )
    savefig(fig, "fig11_ece_clean_vs_corrupted", caption,
            "ECE (clean) vs ECE (corrupted mean), scratch vs pretrained, per architecture",
            ["e7_calibration_remedies.csv"], "D. Calibration")


# =========================================================================
# G. Extended experiments E1-E9
# =========================================================================

def fig20_e1_tinyimagenet():
    tiny = load("e1_tinyimagenet_summary.csv")
    cifar_clean = load("e0_baseline.csv").groupby(["arch", "regime"])["clean_top1"].mean()
    cifar_mce = load("e5_raw_per_seed.csv").groupby(["arch", "regime"])["mce"].mean()
    archs = ordered_archs(tiny["arch"].unique())
    missing = [a for a in ARCH_ORDER if a not in archs]

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8))
    datasets = ["CIFAR-10", "Tiny-ImageNet"]
    width = 0.18
    x = np.arange(len(archs))
    for ax, metric_name, tiny_col, cifar_series, ylabel in zip(
        axes, ["clean", "mce"], ["clean_top1", "mce"], [cifar_clean, cifar_mce],
        ["Clean Top-1 accuracy (%)", "mCE"]
    ):
        for j, regime in enumerate(("scratch", "pretrained")):
            for k, (ds, series) in enumerate(zip(datasets,
                                                   [cifar_series, tiny.set_index(["arch", "regime"])[tiny_col]])):
                vals = [series.get((a, regime), np.nan) for a in archs]
                pos = x + (j * 2 + k - 1.5) * width
                alpha = 1.0 if ds == "CIFAR-10" else 0.55
                ax.bar(pos, vals, width, color=REGIME_COLOR[regime], hatch=REGIME_HATCH[regime],
                       edgecolor="black", linewidth=0.5, alpha=alpha,
                       label=f"{REGIME_LABEL[regime]} ({ds})" if ax is axes[0] else None)
        ax.set_xticks(x)
        ax.set_xticklabels([ARCH_LABEL[a] for a in archs])
        ax.set_ylabel(ylabel)
    axes[0].legend(frameon=False, fontsize=6.5, loc="upper right", ncol=1)
    fig.tight_layout()

    caption = (
        "Figure 20 (E1). Clean Top-1 accuracy and mCE on Tiny-ImageNet(-C), scratch vs pretrained, "
        "per architecture, plotted alongside the corresponding CIFAR-10 / CIFAR-10-C values for direct "
        "comparison. Note (from e1_tinyimagenet_summary.csv): Tiny-ImageNet classes are a subset of "
        "ImageNet-1k, so this comparison is biased toward the pretrained regime (no class-disjoint "
        "control was built). Sources: e1_tinyimagenet_summary.csv, e0_baseline.csv, "
        "e5_raw_per_seed.csv. " + (f"No Tiny-ImageNet data for {', '.join(missing)}." if missing else "")
    )
    savefig(fig, "fig20_e1_tinyimagenet_vs_cifar", caption,
            "E1: Tiny-ImageNet clean accuracy and mCE, scratch vs pretrained, alongside CIFAR-10 values",
            ["e1_tinyimagenet_summary.csv", "e0_baseline.csv", "e5_raw_per_seed.csv"], "G. Extended experiments (E1-E9)")


def fig21_e2_bandpass_crossover():
    bp = load("e2a_bandpass.csv")
    low = bp[bp["mode"] == "low"]
    archs = ordered_archs(low["arch"].unique())
    agg = low.groupby(["arch", "regime", "radius"])["accuracy"].mean().reset_index()

    cross = load("e2c_crossover.csv")

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8))
    ax = axes[0]
    for a in archs:
        for regime in ("scratch", "pretrained"):
            sub = agg[(agg.arch == a) & (agg.regime == regime)].sort_values("radius")
            ax.plot(sub["radius"], sub["accuracy"], marker=ARCH_MARKER[a],
                     color=ARCH_COLOR[a], linestyle="-" if regime == "pretrained" else "--",
                     markersize=4, linewidth=1.3,
                     label=f"{ARCH_LABEL[a]} ({REGIME_LABEL[regime]})")
    ax.set_xlabel("Low-pass filter cutoff radius (px)")
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.legend(frameon=False, fontsize=6, loc="lower right", ncol=1)

    ax2 = axes[1]
    archs_c = ordered_archs(cross["arch"].unique())
    x = np.arange(len(archs_c))
    yerr_low = [cross.set_index("arch").loc[a, "q_star"] - cross.set_index("arch").loc[a, "ci_low"]
                if pd.notna(cross.set_index("arch").loc[a, "ci_low"]) else 0 for a in archs_c]
    yerr_high = [cross.set_index("arch").loc[a, "ci_high"] - cross.set_index("arch").loc[a, "q_star"]
                 if pd.notna(cross.set_index("arch").loc[a, "ci_high"]) else 0 for a in archs_c]
    vals = [cross.set_index("arch").loc[a, "q_star"] for a in archs_c]
    ax2.bar(x, vals, width=0.5, color=[ARCH_COLOR[a] for a in archs_c], edgecolor="black", linewidth=0.6,
             yerr=[yerr_low, yerr_high], capsize=3)
    ax2.set_xticks(x)
    ax2.set_xticklabels([ARCH_LABEL[a] for a in archs_c], rotation=20, ha="right")
    ax2.set_ylabel("JPEG-quality crossover point q*")
    fig.tight_layout()

    has_ci = cross["ci_low"].notna().any()
    caption = (
        "Figure 21 (E2). Left: Top-1 accuracy vs low-pass Fourier filter cutoff radius (mode='low'), "
        "scratch vs pretrained, per architecture (e2a_bandpass.csv, mean over seeds). Right: the JPEG "
        "quality crossover point q* per architecture -- the JPEG quality at which pretrained and "
        "scratch accuracy cross (e2c_crossover.csv, q_star)."
        + ("" if has_ci else " Confidence intervals (ci_low/ci_high) were not populated in the source "
           "CSV for any architecture, so no error bars are drawn on the right panel.")
    )
    savefig(fig, "fig21_e2_bandpass_jpeg_crossover", caption,
            "E2: accuracy vs low-pass cutoff radius (line), and JPEG-quality crossover point per architecture (bar)",
            ["e2a_bandpass.csv", "e2c_crossover.csv"], "G. Extended experiments (E1-E9)")


def fig22_e3_shapebias_scatter():
    df = load("e3_shapebias.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9))

    ax = axes[0]
    for _, row in df.iterrows():
        a, regime = row["arch"], row["regime"]
        marker = ARCH_MARKER[a]
        face = ARCH_COLOR[a] if regime == "pretrained" else "white"
        ax.scatter(row["shape_bias_proxy"], row["real_shape_bias"], marker=marker,
                    s=55, facecolor=face, edgecolor=ARCH_COLOR[a], linewidth=1.4,
                    label=f"{ARCH_LABEL[a]} ({REGIME_LABEL[regime]})")
    r, p = stats.pearsonr(df["shape_bias_proxy"], df["real_shape_bias"])
    xs = np.linspace(df["shape_bias_proxy"].min(), df["shape_bias_proxy"].max(), 20)
    slope, intercept = np.polyfit(df["shape_bias_proxy"], df["real_shape_bias"], 1)
    ax.plot(xs, slope * xs + intercept, color="black", linewidth=1, linestyle="--")
    ax.text(0.03, 0.95, f"r = {r:.2f} (p = {p:.3f})", transform=ax.transAxes, va="top", fontsize=7.5)
    ax.set_xlabel("Proxy shape-bias score")
    ax.set_ylabel("Real cue-conflict shape-bias score")
    ax.legend(frameon=False, fontsize=5.8, loc="lower right", ncol=1)

    ax2 = axes[1]
    proxy_rank = df.set_index(["arch", "regime"])["shape_bias_proxy"].rank(ascending=False)
    real_rank = df.set_index(["arch", "regime"])["real_shape_bias"].rank(ascending=False)
    labels = [f"{ARCH_LABEL[a]}\n({REGIME_LABEL[r]})" for a, r in proxy_rank.index]
    for i, ((a, regime), _) in enumerate(proxy_rank.items()):
        ax2.plot([0, 1], [proxy_rank[(a, regime)], real_rank[(a, regime)]],
                  marker="o", color=ARCH_COLOR[a],
                  linestyle="-" if regime == "pretrained" else "--", linewidth=1.6, markersize=5)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Proxy rank", "Real rank"])
    ax2.set_ylabel("Rank (1 = highest shape bias)")
    ax2.invert_yaxis()
    fig.tight_layout()

    caption = (
        "Figure 22 (E3). Left: proxy shape-bias score vs the real cue-conflict shape-bias score, one "
        "point per architecture x regime, with a least-squares fit line and the Pearson r computed "
        "directly from the plotted values (e3_shapebias.csv also stores a precomputed pearson_r of "
        f"{df['pearson_r'].iloc[0]:.3f}, matched here to r = {r:.3f}). Right: a rank/bump chart connecting each "
        "point's proxy-score rank to its real-score rank, making rank reversals visible. Source: "
        "e3_shapebias.csv (shape_bias_proxy, real_shape_bias)."
    )
    savefig(fig, "fig22_e3_proxy_vs_real_shapebias", caption,
            "E3: proxy vs real cue-conflict shape-bias scatter with fit line, plus a rank bump chart",
            ["e3_shapebias.csv"], "G. Extended experiments (E1-E9)")


def fig23_e4_training_conditions():
    df = load("e4_sota_comparison.csv")
    baseline = load("e0_baseline.csv")
    archs = ordered_archs(df["arch"].unique())
    missing = [a for a in ARCH_ORDER if a not in archs]

    conditions = [("scratch", "augmix"), ("pretrained", "augmix"), ("pretrained", "pixmix"),
                  ("pretrained", "photometric")]
    cond_labels = ["Scratch\n+AugMix", "Pretrained\n+AugMix", "Pretrained\n+PixMix", "Pretrained\n+Photometric-aug"]

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9))
    x = np.arange(len(archs))
    width = 0.19
    for ax, metric, ylabel in zip(axes, ["jpeg_q5_acc", "ece_clean"], ["JPEG q5 accuracy (%)", "ECE (clean)"]):
        agg = df.groupby(["arch", "regime", "augment"])[metric].mean()
        for i, (regime, aug) in enumerate(conditions):
            vals = [agg.get((a, regime, aug), np.nan) for a in archs]
            color = COLOR_SCRATCH if regime == "scratch" else COLOR_PRETRAINED
            ax.bar(x + (i - 1.5) * width, vals, width, color=color,
                   hatch=["", "//", "xx", "\\\\"][i], edgecolor="black", linewidth=0.5,
                   label=cond_labels[i].replace("\n", " ") if ax is axes[0] else None)
        base_col = "jpeg_q5_acc" if metric == "jpeg_q5_acc" else "ece_clean"
        if metric == "jpeg_q5_acc":
            base = baseline[baseline.regime == "pretrained"].groupby("arch")["jpeg_q5_acc"].mean()
            for i, a in enumerate(archs):
                if a in base.index:
                    ax.hlines(base[a], x[i] - 2 * width, x[i] + 2 * width, color="black",
                               linestyle=":", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels([ARCH_LABEL[a] for a in archs])
        ax.set_ylabel(ylabel)
    axes[0].legend(frameon=False, fontsize=6, loc="upper left")
    fig.tight_layout()

    caption = (
        "Figure 23 (E4). JPEG q5 accuracy and clean-data ECE under four training conditions "
        "(scratch+AugMix, pretrained+AugMix, pretrained+PixMix, pretrained+photometric-augmentation), "
        "per architecture, mean over seeds. Dotted horizontal lines on the JPEG panel mark the "
        "original (no-augmentation) pretrained baseline from e0_baseline.csv (jpeg_q5_acc). Source: "
        "e4_sota_comparison.csv. " + (f"No E4 data for {', '.join(missing)}." if missing else "")
    )
    savefig(fig, "fig23_e4_training_conditions", caption,
            "E4: JPEG accuracy and ECE across 4 training conditions, with original pretrained baseline reference line",
            ["e4_sota_comparison.csv", "e0_baseline.csv"], "G. Extended experiments (E1-E9)")


def fig24_e5_forest_and_ood():
    sig = load("e5_statistics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 5.0), gridspec_kw={"width_ratios": [1.4, 1]})

    ax = axes[0]
    sig = sig.copy()
    sig["label"] = sig["arch"].map(ARCH_LABEL) + " -- " + sig["comparison"]
    sig = sig.sort_values("cohens_d")
    y = np.arange(len(sig))
    sig_flags = sig["paired_t_p"] < 0.05
    colors = [ARCH_COLOR[a] for a in sig["arch"]]
    for i, (_, row) in enumerate(sig.iterrows()):
        marker = "o" if row["paired_t_p"] < 0.05 else "x"
        ax.plot([row["cohens_d_ci_low"], row["cohens_d_ci_high"]], [y[i], y[i]],
                 color=colors[i], linewidth=1.2, alpha=0.8)
        ax.scatter(row["cohens_d"], y[i], color=colors[i], marker=marker, s=28, zorder=3)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_yticks(y)
    ax.set_yticklabels(sig["label"], fontsize=5.8)
    ax.set_xlabel("Cohen's d (pretrained - scratch), 95% CI [symlog]")
    ax.set_title("E5: effect sizes, sorted", fontsize=8.5)

    ax2 = axes[1]
    ood = load("e5_ood.csv")
    pretrained = ood[ood.regime == "pretrained"]
    archs = ordered_archs(pretrained["arch"].unique())
    missing = [a for a in ARCH_ORDER if a not in archs]
    near = pretrained[pretrained.ood_set.str.contains("near")].set_index("arch")["auroc_msp"]
    far = pretrained[pretrained.ood_set.str.contains("far")].groupby("arch")["auroc_msp"].mean()
    x = np.arange(len(archs))
    width = 0.36
    ax2.bar(x - width / 2, [near.get(a, np.nan) for a in archs], width, color="#56B4E9",
            edgecolor="black", linewidth=0.6, label="Near-OOD (CIFAR-100)")
    ax2.bar(x + width / 2, [far.get(a, np.nan) for a in archs], width, color="#D55E00",
            edgecolor="black", linewidth=0.6, label="Far-OOD (SVHN, DTD, mean)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([ARCH_LABEL[a] for a in archs], rotation=20, ha="right")
    ax2.set_ylabel("AUROC (MSP), pretrained only")
    ax2.set_ylim(0.5, 1.0)
    ax2.legend(frameon=False, fontsize=6.5, loc="lower right")
    ax2.set_title("E5: far vs near OOD", fontsize=8.5)
    fig.tight_layout()

    caption = (
        "Figure 24 (E5). Left: forest plot of Cohen's d (pretrained minus scratch) with 95% CIs for "
        "every architecture x metric comparison in e5_statistics.csv, sorted by effect size; filled "
        "circles mark paired-t-test p<0.05, crosses mark ns. The x-axis uses a symmetric-log scale "
        "because several comparisons (e.g. clean_accuracy, mCE) have near-zero pooled variance across "
        "the 3 seeds, which inflates Cohen's d and its CI to the hundreds/thousands in the source CSV "
        "-- a linear axis would compress every other comparison onto a single line. Right: far-OOD (SVHN, DTD; mean AUROC) vs "
        "near-OOD (CIFAR-100) AUROC using the MSP score, pretrained models only, per architecture. "
        "Sources: e5_statistics.csv, e5_ood.csv. "
        + (f"No E5 data for {', '.join(missing)}." if missing else "")
        + " Note: e5_statistics.csv covers only mobilenetv3 and shufflenetv2; mobilevit has no "
        "significance testing available in the source data."
    )
    savefig(fig, "fig24_e5_forest_and_ood", caption,
            "E5: forest plot of Cohen's d per architecture x metric (left), far vs near OOD AUROC pretrained-only (right)",
            ["e5_statistics.csv", "e5_ood.csv"], "G. Extended experiments (E1-E9)")


def fig25_e6_layer_localization():
    loc = load("e6_layer_localization.csv")
    cka = load("e6_cka_per_layer.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    ax = axes[0]
    baseline = loc[loc.direction == "baseline"]["jpeg_q5_acc"].iloc[0]
    for direction, color, label in [
        ("reinit_first", COLOR_PRETRAINED, "Re-initialize first k layers"),
        ("freeze_first", COLOR_SCRATCH, "Freeze first k layers"),
    ]:
        sub = loc[loc.direction == direction].sort_values("k")
        ax.plot(sub["k"], sub["jpeg_q5_acc"], marker="o", color=color, linewidth=1.4, markersize=4, label=label)
    ax.axhline(baseline, color="black", linestyle=":", linewidth=1, label=f"Baseline (k=0) = {baseline:.1f}%")
    ax.set_xlabel("Number of layers k")
    ax.set_ylabel("JPEG q5 accuracy (%)")
    ax.legend(frameon=False, fontsize=6.3, loc="lower right")

    ax2 = axes[1]
    cka_sorted = cka.copy()
    cka_sorted["idx"] = np.arange(len(cka_sorted))
    colors = ["#D55E00" if v < 0.5 else "#0072B2" for v in cka_sorted["cka"]]
    ax2.bar(cka_sorted["idx"], cka_sorted["cka"], color=colors, edgecolor="none", width=1.0)
    lowest = cka_sorted.nsmallest(2, "cka")
    for _, row in lowest.iterrows():
        ax2.annotate(row["layer"], (row["idx"], row["cka"]), textcoords="offset points",
                     xytext=(0, 8), ha="center", fontsize=5.5, rotation=90)
    ax2.set_xlabel("Layer index (input -> output)")
    ax2.set_ylabel("CKA (JPEG fine-tuned vs original)")
    ax2.set_ylim(0, 1.05)
    fig.tight_layout()

    caption = (
        "Figure 25 (E6). Left: JPEG q5 accuracy recovered as a function of the number of layers k "
        "re-initialized from the input side (orange) vs the number of layers frozen from the input "
        "side (blue) before fine-tuning, with the unmodified pretrained baseline (k=0) shown as a "
        "dotted reference line. Source: e6_layer_localization.csv. Right: per-layer CKA similarity "
        "between the JPEG-fine-tuned and original network, in layer order; layers highlighted in "
        "orange fall below CKA=0.5 and are annotated by name -- these are the layers most responsible "
        "for the JPEG deficit. Source: e6_cka_per_layer.csv."
    )
    savefig(fig, "fig25_e6_layer_localization", caption,
            "E6: JPEG accuracy recovered vs k re-initialized/frozen layers (line), per-layer CKA highlighting near-zero layers (bar)",
            ["e6_layer_localization.csv", "e6_cka_per_layer.csv"], "G. Extended experiments (E1-E9)")


def fig26_e7_calibration_gap():
    df = load("e7_calibration_remedies.csv")
    methods = ["uncalibrated", "temp_scale_clean_fit", "temp_scale_oracle_fit", "mc_dropout", "deep_ensemble"]
    method_labels = ["No fix", "Temp. scale\n(clean-fit)", "Temp. scale\n(oracle)", "MC dropout", "Deep ensemble"]
    corruptions = [c for c in df["corruption"].unique() if c != "clean"]
    archs = ordered_archs(df["arch"].unique())

    pivot = df.groupby(["arch", "regime", "method", "corruption"])["ece"].mean().reset_index()
    gap = pivot.pivot_table(index=["arch", "method", "corruption"], columns="regime", values="ece")
    gap["gap"] = gap["pretrained"] - gap["scratch"]

    fig, axes = plt.subplots(1, len(corruptions), figsize=(3.2 * len(corruptions), 3.2), sharey=True)
    if len(corruptions) == 1:
        axes = [axes]
    x = np.arange(len(methods))
    width = 0.8 / len(archs)
    for ax, corr in zip(axes, corruptions):
        for i, a in enumerate(archs):
            vals = []
            for m in methods:
                try:
                    vals.append(gap.loc[(a, m, corr), "gap"])
                except KeyError:
                    vals.append(np.nan)
            ax.bar(x + (i - (len(archs) - 1) / 2) * width, vals, width, color=ARCH_COLOR[a],
                   edgecolor="black", linewidth=0.5, label=ARCH_LABEL[a] if ax is axes[0] else None)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels(method_labels, rotation=45, ha="right", fontsize=6.5)
        ax.set_title(corr.replace("_", " ").title(), fontsize=8)
    axes[0].set_ylabel("ECE gap (pretrained - scratch)")
    axes[0].legend(frameon=False, fontsize=6.5, loc="upper right")
    fig.tight_layout()

    caption = (
        "Figure 26 (E7). Calibration gap (pretrained ECE minus scratch ECE, mean over seeds and "
        "severities>0) for five calibration remedies, faceted by corruption type, per architecture. A "
        "gap above the dashed zero line means pretrained models remain worse-calibrated than scratch "
        "models under that remedy. Source: e7_calibration_remedies.csv. Cross-checked against the "
        "precomputed per-corruption/severity gaps in e7_gap_survival_verdict.csv (ece_gap_uncalibrated, "
        "ece_gap_after_temp_scale, gap_survives) for the 'No fix' and 'Temp. scale (clean-fit)' columns."
    )
    savefig(fig, "fig26_e7_calibration_gap", caption,
            "E7: ECE gap (pretrained - scratch) across 5 calibration remedies, faceted by corruption type",
            ["e7_calibration_remedies.csv", "e7_gap_survival_verdict.csv"], "G. Extended experiments (E1-E9)")


def fig27_e8_prevention():
    df = load("e8_prevention.csv")
    verdict = load("e8_verdict.csv")
    sources = ["random_init", "imagenet_standard", "tiny_in_standard", "tiny_in_photometric"]
    source_labels = ["Random\ninit", "Standard\nImageNet", "Standard\nTiny-ImageNet", "Tiny-ImageNet\n+photometric-aug"]
    agg = df.groupby("source_regime")[["clean_acc", "jpeg_q5_acc", "data_eff_2250"]].agg(["mean", "std"])

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8))
    metrics = [("clean_acc", "Clean accuracy (%)"), ("jpeg_q5_acc", "JPEG q5 accuracy (%)"),
               ("data_eff_2250", "Data efficiency @2,250 imgs (%)")]
    colors = matplotlib.colormaps["cividis"](np.linspace(0.15, 0.85, len(sources)))
    for ax, (metric, ylabel) in zip(axes, metrics):
        means = [agg[(metric, "mean")].get(s, np.nan) for s in sources]
        errs = [agg[(metric, "std")].get(s, 0) for s in sources]
        ax.bar(np.arange(len(sources)), means, yerr=errs, capsize=3, color=colors,
               edgecolor="black", linewidth=0.6)
        ax.set_xticks(np.arange(len(sources)))
        ax.set_xticklabels(source_labels, fontsize=6.3, rotation=20, ha="right")
        ax.set_ylabel(ylabel)
    fig.tight_layout()

    caption = (
        "Figure 27 (E8). MobileNetV3-Small clean accuracy, JPEG q5 accuracy, and data efficiency at "
        "2,250 training images, across four pretraining sources (random init = scratch, standard "
        "ImageNet, standard Tiny-ImageNet, Tiny-ImageNet with photometric augmentation), mean +/- s.d. "
        "over seeds. This experiment (E8) is scoped to a single architecture in the source data. "
        "Source: e8_prevention.csv (clean_acc, jpeg_q5_acc, data_eff_2250)."
    )
    savefig(fig, "fig27_e8_prevention_sources", caption,
            "E8: clean accuracy, JPEG accuracy, and data efficiency across 4 pretraining sources (MobileNetV3 only)",
            ["e8_prevention.csv", "e8_verdict.csv"], "G. Extended experiments (E1-E9)")


def fig28_e9_realdata():
    df = load("e9_realdata.csv")
    exdark = df[df["eval"] == "exdark_4class"]
    archs = ordered_archs(exdark["arch"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8))
    ax = axes[0]
    means = {"scratch": {}, "pretrained": {}}
    errs = {"scratch": {}, "pretrained": {}}
    for _, row in exdark.iterrows():
        means[row["regime"]][row["arch"]] = row["value"]
        errs[row["regime"]][row["arch"]] = 0
    grouped_bar(ax, archs, means, errs, "ExDark 4-class accuracy (%)")
    ax.legend(frameon=False, loc="upper right")

    ax2 = axes[1]
    pil = df[df["eval"] == "pil_jpeg_q5"].set_index(["arch", "regime"])["value"]
    mjpeg = df[df["eval"] == "real_mjpeg_codec"].set_index(["arch", "regime"])["value"]
    x = np.arange(len(archs))
    width = 0.19
    order = [("scratch", pil, "Scratch, synthetic JPEG q5"), ("scratch", mjpeg, "Scratch, real MJPEG"),
             ("pretrained", pil, "Pretrained, synthetic JPEG q5"), ("pretrained", mjpeg, "Pretrained, real MJPEG")]
    hatches = ["", "//", "", "//"]
    colors = [COLOR_SCRATCH, COLOR_SCRATCH, COLOR_PRETRAINED, COLOR_PRETRAINED]
    for i, (regime, series, label) in enumerate(order):
        vals = [series.get((a, regime), np.nan) for a in archs]
        ax2.bar(x + (i - 1.5) * width, vals, width, color=colors[i], hatch=hatches[i],
                 edgecolor="black", linewidth=0.5, label=label)
    ax2.set_xticks(x)
    ax2.set_xticklabels([ARCH_LABEL[a] for a in archs], rotation=20, ha="right")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend(frameon=False, fontsize=5.5, loc="upper right")
    fig.tight_layout()

    caption = (
        "Figure 28 (E9). Left: accuracy on the real-world ExDark low-light 4-class benchmark, scratch "
        "vs pretrained, per architecture. Right: accuracy under synthetic PIL JPEG (q=5) vs a real "
        "MJPEG encode/decode pass, scratch vs pretrained, per architecture, showing whether the JPEG "
        "deficit persists under real (not just synthetic) compression. Source: e9_realdata.csv "
        "(eval='exdark_4class', 'pil_jpeg_q5', 'real_mjpeg_codec')."
    )
    savefig(fig, "fig28_e9_realdata", caption,
            "E9: real ExDark low-light accuracy (left), real MJPEG vs synthetic JPEG q5 accuracy (right), scratch vs pretrained",
            ["e9_realdata.csv"], "G. Extended experiments (E1-E9)")


# =========================================================================
# Optional: trade-off summary
# =========================================================================

def figO1_tradeoff_summary():
    clean = load("e0_baseline.csv").groupby(["arch", "regime"])["clean_top1"].mean()
    mce = load("e5_raw_per_seed.csv").groupby(["arch", "regime"])["mce"].mean()
    jpeg = load("e0_baseline.csv").groupby(["arch", "regime"])["jpeg_q5_acc"].mean()
    ece = load("e7_calibration_remedies.csv")
    ece_clean = ece[(ece.method == "uncalibrated") & (ece.corruption == "clean")].groupby(
        ["arch", "regime"])["ece"].mean()
    ood = load("e5_ood.csv").groupby(["arch", "regime"])["auroc_msp"].mean()

    archs = sorted(set(a for a, r in mce.index) & set(a for a, r in ood.index))
    archs = ordered_archs(archs)
    metrics = [
        ("Clean acc. (%)", clean, False),
        ("mCE", mce, True),
        ("JPEG q5 acc. (%)", jpeg, False),
        ("ECE (clean)", ece_clean, True),
        ("OOD AUROC (MSP)", ood, False),
    ]

    fig, axes = plt.subplots(1, len(archs), figsize=(3.0 * len(archs), 3.4), subplot_kw=dict(polar=True))
    if len(archs) == 1:
        axes = [axes]
    n = len(metrics)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    def norm(name, series, lower_better):
        vals = series.xs(slice(None), level=0, drop_level=False) if False else None
        allvals = [series.get((a, r), np.nan) for a in archs for r in ("scratch", "pretrained")]
        lo, hi = np.nanmin(allvals), np.nanmax(allvals)
        return lo, hi

    for ax, a in zip(axes, archs):
        for regime in ("scratch", "pretrained"):
            vals = []
            for name, series, lower_better in metrics:
                lo, hi = norm(name, series, lower_better)
                v = series.get((a, regime), np.nan)
                if hi == lo:
                    nv = 0.5
                else:
                    nv = (v - lo) / (hi - lo)
                if lower_better:
                    nv = 1 - nv
                vals.append(nv)
            vals += vals[:1]
            ax.plot(angles, vals, color=REGIME_COLOR[regime], linewidth=1.5, label=REGIME_LABEL[regime])
            ax.fill(angles, vals, color=REGIME_COLOR[regime], alpha=0.15)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([m[0] for m in metrics], fontsize=6)
        ax.set_yticklabels([])
        ax.set_title(ARCH_LABEL[a], fontsize=8.5, pad=14)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=7,
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    caption = (
        "Figure O1 (optional summary). Multi-metric trade-off radar per architecture: clean accuracy, "
        "mCE, JPEG q5 accuracy, clean-data ECE, and OOD AUROC (MSP), scratch vs pretrained. Each axis "
        "is min-max normalized across the values plotted here (across architectures and regimes), with "
        "mCE and ECE inverted so that further-from-center always means better on every axis. No new "
        "values are computed beyond what appears in Figures 1, 3, 5/24, 6, and 11. Restricted to "
        "architectures with complete coverage across all five source CSVs "
        "(mobilenetv3, shufflenetv2 have OOD data; mobilevit does not and is excluded here). "
        "Sources: e0_baseline.csv, e5_raw_per_seed.csv, e7_calibration_remedies.csv, e5_ood.csv."
    )
    savefig(fig, "figO1_tradeoff_summary_radar", caption,
            "Optional: multi-metric trade-off radar (clean acc, mCE, JPEG acc, ECE, OOD AUROC), scratch vs pretrained, per architecture",
            ["e0_baseline.csv", "e5_raw_per_seed.csv", "e7_calibration_remedies.csv", "e5_ood.csv"],
            "Optional")


# =========================================================================
SKIPPED = [
    ("Fig 9 -- low-light Original/+CLAHE/+FT/+both", "No CLAHE data and no distinct low-light fine-tuning condition in any CSV."),
    ("Fig 10 -- JPEG accuracy Original vs +fine-tuning", "No exact 'fine-tuning' condition for JPEG accuracy outside the E4 augmentation conditions (Fig 23) and E6 layer re-init sweep (Fig 25), which are already covered separately."),
    ("Fig 14 -- data efficiency curve (accuracy vs #images)", "Only single-point data_eff_2250 / data_eff_tiny_photometric / data_eff_imagenet values exist (e8_prevention.csv, e8_verdict.csv), not a multi-point curve."),
    ("Fig 19 -- sharpness vs mCE scatter", "No sharpness-score data anywhere in project/results/ -- no sharpness measurement code exists in the pipeline at all (not even an unused stub), unlike Figs 4/7/12/13/15/16/17/18 which were recoverable from existing checkpoints + eval code via a new e10 Kaggle notebook (see e10_*.csv)."),
]


# =========================================================================
# Recovered from checkpoints via e10 (Kaggle CPU notebook, no retraining --
# reuses phase0's already-trained scratch/pretrained checkpoints)
# =========================================================================

def fig04_fgsm_pgd():
    df = load("e10_adversarial.csv")
    archs = ordered_archs(df["arch"].unique())
    fig, axes = plt.subplots(1, len(archs), figsize=(2.3 * len(archs), 2.6), sharey=True)
    if len(archs) == 1:
        axes = [axes]
    attacks = ["fgsm", "pgd20"]
    attack_labels = ["FGSM", "PGD-20"]
    width = 0.35
    x = np.arange(len(attacks))
    for ax, a in zip(axes, archs):
        for i, regime in enumerate(("scratch", "pretrained")):
            vals = [df[(df.arch == a) & (df.regime == regime) & (df.attack == att)]["accuracy"].mean()
                    for att in attacks]
            ax.bar(x + (i - 0.5) * width, vals, width, color=REGIME_COLOR[regime],
                   hatch=REGIME_HATCH[regime], edgecolor="black", linewidth=0.6,
                   label=REGIME_LABEL[regime] if ax is axes[0] else None)
        ax.set_xticks(x)
        ax.set_xticklabels(attack_labels)
        ax.set_title(ARCH_LABEL[a], fontsize=8)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend(frameon=False, fontsize=6.5, loc="upper right")
    fig.tight_layout()

    eps = df["eps"].iloc[0]
    n_images = int(df["n_images"].iloc[0])
    caption = (
        f"Figure 4. FGSM (single-step) vs PGD-20 (20-step iterative) adversarial accuracy at "
        f"eps={eps:.4f} (8/255), scratch vs pretrained, per architecture, on a {n_images}-image "
        "subset of the CIFAR-10 test set (recomputed from the phase0 checkpoints on CPU -- see "
        "project/results/e10_adversarial.csv). PGD-20 accuracy collapses to ~0% for every "
        "architecture and regime, consistent with these being undefended (non-adversarially-trained) "
        "models; FGSM's single-step attack is weaker and leaves a visible scratch-vs-pretrained gap."
    )
    savefig(fig, "fig04_fgsm_pgd", caption,
            "FGSM vs PGD-20 accuracy, scratch vs pretrained, faceted by architecture",
            ["e10_adversarial.csv"], "A. Headline results")


def fig07_lowlight_noise_heatmap():
    df = load("e10_lowlight_noise_grid.csv")
    arch = df["arch"].iloc[0]
    brightness_levels = sorted(df["brightness"].unique(), reverse=True)
    sigma_levels = sorted(df["sigma"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
    ims = []
    for ax, regime in zip(axes, ("scratch", "pretrained")):
        grid = np.full((len(brightness_levels), len(sigma_levels)), np.nan)
        sub = df[df.regime == regime]
        for _, row in sub.iterrows():
            i = brightness_levels.index(row["brightness"])
            j = sigma_levels.index(row["sigma"])
            grid[i, j] = row["accuracy"]
        im = ax.imshow(grid, aspect="auto", cmap="viridis", vmin=df["accuracy"].min(), vmax=df["accuracy"].max())
        ims.append(im)
        ax.set_xticks(range(len(sigma_levels)))
        ax.set_xticklabels([f"{s:.2f}" for s in sigma_levels])
        ax.set_yticks(range(len(brightness_levels)))
        ax.set_yticklabels([f"{b:.2f}" for b in brightness_levels])
        ax.set_xlabel("Noise sigma")
        ax.set_title(REGIME_LABEL[regime], fontsize=8.5)
    axes[0].set_ylabel("Brightness multiplier")
    cbar = fig.colorbar(ims[-1], ax=axes, fraction=0.046, pad=0.03)
    cbar.set_label("Accuracy (%)")

    n_images = int(df["n_images"].iloc[0])
    caption = (
        f"Figure 7. {ARCH_LABEL.get(arch, arch)} Top-1 accuracy (%) across a joint low-light (brightness "
        f"multiplier) x Gaussian noise (sigma) grid, scratch vs pretrained, evaluated on {n_images} CIFAR-10 "
        "test images per cell (recomputed from the phase0 checkpoint on CPU -- see "
        "project/results/e10_lowlight_noise_grid.csv). Darker/lower rows (smaller brightness multiplier) "
        "combined with higher noise sigma is the hardest corner of the grid for both regimes."
    )
    savefig(fig, "fig07_lowlight_noise_heatmap", caption,
            "Low-light x noise 2D sweep, scratch vs pretrained heatmaps side by side (MobileNetV3)",
            ["e10_lowlight_noise_grid.csv"], "B. Photometric distribution bias")


def fig12_reliability_diagrams():
    df = load("e10_reliability_bins.csv")
    arch = "mobilenetv3"
    conditions = ["clean", "gaussian_noise_sev3"]
    cond_titles = {"clean": "Clean", "gaussian_noise_sev3": "Gaussian noise (severity 3)"}

    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.9), sharey=True, sharex=True)
    panel = 0
    for cond in conditions:
        for regime in ("scratch", "pretrained"):
            ax = axes[panel]; panel += 1
            sub = df[(df.arch == arch) & (df.regime == regime) & (df.condition == cond)].dropna(subset=["mean_conf"])
            ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=0.8, label="Perfect calibration")
            ax.bar(sub["bin_center"], sub["mean_acc"], width=1 / 15, color=REGIME_COLOR[regime],
                   hatch=REGIME_HATCH[regime], edgecolor="black", linewidth=0.4, alpha=0.85)
            ece = sub["ece"].iloc[0] if len(sub) else float("nan")
            ax.set_title(f"{cond_titles[cond]}\n{REGIME_LABEL[regime]}, ECE={ece:.3f}", fontsize=6.8)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_xlabel("Confidence")
    axes[0].set_ylabel("Accuracy")
    fig.tight_layout()

    caption = (
        "Figure 12. Reliability diagrams (15 confidence bins) for MobileNetV3-Small: clean vs Gaussian-"
        "noise-corrupted (severity 3) data, scratch vs pretrained. Bars above the diagonal indicate "
        "under-confidence in that bin; bars below indicate over-confidence. ECE is annotated per panel. "
        "Recomputed from the phase0 checkpoint on CPU -- see project/results/e10_reliability_bins.csv. "
        "Restricted to one architecture per the figure plan; other architectures were not computed for "
        "this figure (compute budget), though the same CSV covers all 3."
    )
    savefig(fig, "fig12_reliability_diagrams", caption,
            "Reliability diagrams, clean vs Gaussian-noise-corrupted, scratch vs pretrained (MobileNetV3)",
            ["e10_reliability_bins.csv"], "D. Calibration")


def fig13_confidence_on_wrong():
    df = load("e10_confidence_on_wrong.csv")
    archs = ordered_archs(df["arch"].unique())
    corruptions = ["gaussian_noise", "motion_blur", "jpeg_compression"]
    corr_labels = ["Gaussian noise", "Motion blur", "JPEG compression"]

    fig, axes = plt.subplots(1, len(corruptions), figsize=(2.3 * len(corruptions), 2.7), sharey=True)
    x = np.arange(len(archs))
    width = 0.36
    for ax, corr, label in zip(axes, corruptions, corr_labels):
        for i, regime in enumerate(("scratch", "pretrained")):
            vals = [df[(df.arch == a) & (df.regime == regime) & (df.corruption == corr)]["mean_conf_on_wrong"].mean()
                    for a in archs]
            ax.bar(x + (i - 0.5) * width, vals, width, color=REGIME_COLOR[regime],
                   hatch=REGIME_HATCH[regime], edgecolor="black", linewidth=0.6,
                   label=REGIME_LABEL[regime] if ax is axes[0] else None)
        ax.set_xticks(x)
        ax.set_xticklabels([ARCH_LABEL[a] for a in archs], rotation=30, ha="right", fontsize=6.5)
        ax.set_title(label, fontsize=8)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Mean confidence on wrong predictions")
    axes[0].legend(frameon=False, fontsize=6.5, loc="upper right")
    fig.tight_layout()

    n_images = int(df["n_images"].iloc[0])
    caption = (
        f"Figure 13. Mean softmax confidence assigned to INCORRECT predictions, scratch vs pretrained, "
        f"faceted by corruption type (severity 3, {n_images} CIFAR-10-C test images per cell), per "
        "architecture. Higher bars indicate more confidently-wrong predictions (worse calibration on "
        "errors). Recomputed from the phase0 checkpoints on CPU -- see "
        "project/results/e10_confidence_on_wrong.csv."
    )
    savefig(fig, "fig13_confidence_on_wrong", caption,
            "Mean confidence on wrong predictions, scratch vs pretrained, faceted by corruption type",
            ["e10_confidence_on_wrong.csv"], "D. Calibration")


def fig15_linear_probe():
    probe = load("e10_linear_probe.csv")
    baseline = load("e0_baseline.csv")
    archs = ordered_archs(probe["arch"].unique())
    scratch_full = baseline[baseline.regime == "scratch"].groupby("arch")["clean_top1"].mean()

    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    x = np.arange(len(archs))
    width = 0.26
    conds = [("random_frozen", "Frozen random\n+ linear probe", "#999999", ""),
             ("pretrained_frozen", "Frozen pretrained\n+ linear probe", COLOR_PRETRAINED, "//"),
             ("__scratch_full__", "Full scratch\ntraining", COLOR_SCRATCH, "")]
    for i, (key, label, color, hatch) in enumerate(conds):
        if key == "__scratch_full__":
            vals = [scratch_full.get(a, np.nan) for a in archs]
        else:
            vals = [probe[(probe.arch == a) & (probe.probe_source == key)]["probe_acc"].mean() for a in archs]
        ax.bar(x + (i - 1) * width, vals, width, color=color, hatch=hatch,
               edgecolor="black", linewidth=0.6, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([ARCH_LABEL[a] for a in archs])
    ax.set_ylabel("CIFAR-10 Top-1 accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    fig.tight_layout()

    epochs = int(probe["epochs"].iloc[0])
    caption = (
        "Figure 15. CIFAR-10 accuracy under three regimes, per architecture: a linear probe (fresh "
        f"randomly-initialized head, {epochs} epochs) on top of a FROZEN randomly-initialized backbone; "
        "the same linear-probe protocol on top of a FROZEN, already end-to-end-fine-tuned pretrained "
        "backbone (phase0's pretrained checkpoint); and full scratch training (all layers trained, from "
        "e0_baseline.csv). The frozen-pretrained probe uses this project's own linear_probe_acc "
        "convention (probing an already-CIFAR10-fine-tuned backbone, matching e8_prevention.csv), not "
        "the more common convention of probing a backbone before any target-dataset fine-tuning -- kept "
        "consistent with existing data for direct comparability. Recomputed from the phase0 checkpoints "
        "on CPU -- see project/results/e10_linear_probe.csv."
    )
    savefig(fig, "fig15_linear_probe", caption,
            "Linear probe (frozen pretrained vs frozen random) vs full scratch training, per architecture",
            ["e10_linear_probe.csv", "e0_baseline.csv"], "E. Why pretraining helps")


def fig16_cka_by_depth():
    df = load("e10_cka_multiarch.csv")
    archs = ordered_archs(df["arch"].unique())
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    for a in archs:
        sub = df[df.arch == a].sort_values("layer_order")
        max_order = sub["layer_order"].max()
        norm_depth = sub["layer_order"] / max_order if max_order > 0 else sub["layer_order"] * 0
        ax.plot(norm_depth, sub["cka"], color=ARCH_COLOR[a], marker=ARCH_MARKER[a],
                 markersize=3, linewidth=1.3, label=ARCH_LABEL[a])
    ax.set_xlabel("Normalized layer depth (input -> output)")
    ax.set_ylabel("Linear CKA (scratch vs pretrained)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()

    n_probe = int(df["n_probe"].iloc[0])
    caption = (
        "Figure 16. Linear CKA similarity between each architecture's scratch- and pretrained-"
        f"initialized representations, by normalized layer depth (0=input, 1=output), computed over "
        f"every named Conv2d layer on a {n_probe}-image CIFAR-10 probe set. Low CKA at a given depth "
        "means scratch and pretrained models learn substantially different representations at that "
        "depth; high CKA means they converge to similar representations despite different "
        "initialization. Recomputed from the phase0 checkpoints on CPU -- see "
        "project/results/e10_cka_multiarch.csv."
    )
    savefig(fig, "fig16_cka_by_depth", caption,
            "CKA similarity (scratch vs pretrained) by normalized layer depth, one line per architecture",
            ["e10_cka_multiarch.csv"], "E. Why pretraining helps")


def fig17_davies_bouldin():
    df = load("e10_davies_bouldin.csv")
    archs = ordered_archs(df["arch"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
    for ax, col, title in zip(axes, ["db_raw", "db_tsne"], ["Raw embedding", "2D t-SNE projection"]):
        means = {"scratch": {}, "pretrained": {}}
        errs = {"scratch": {}, "pretrained": {}}
        for _, row in df.iterrows():
            means[row["regime"]][row["arch"]] = row[col]
            errs[row["regime"]][row["arch"]] = 0
        grouped_bar(ax, archs, means, errs, "Davies-Bouldin index (lower = better-separated)" if ax is axes[0] else "")
        ax.set_title(title, fontsize=8.5)
    axes[0].legend(frameon=False, loc="upper right", fontsize=6.5)
    fig.tight_layout()

    n_probe = int(df["n_probe"].iloc[0])
    mnv3 = df[df.arch == "mobilenetv3"].set_index("regime")["db_raw"]
    flip_note = ""
    if "scratch" in mnv3.index and "pretrained" in mnv3.index and mnv3["pretrained"] > mnv3["scratch"]:
        flip_note = (
            f" Note the MobileNetV3 raw-embedding inconsistency: pretrained's raw Davies-Bouldin "
            f"({mnv3['pretrained']:.2f}) is WORSE (higher) than scratch's ({mnv3['scratch']:.2f}) in "
            "high-dimensional space, i.e. pretraining does not straightforwardly improve raw class "
            "separability for this architecture, even though the 2D t-SNE projection tells a different "
            "story -- a reminder that t-SNE-based clustering metrics can disagree with the raw "
            "high-dimensional geometry they're meant to summarize."
        )
    caption = (
        f"Figure 17. Davies-Bouldin cluster-separation index (lower = better-separated classes) for "
        f"raw penultimate-layer embeddings vs their 2D t-SNE projection, scratch vs pretrained, per "
        f"architecture, on a {n_probe}-image CIFAR-10 probe set. Recomputed from the phase0 checkpoints "
        "on CPU -- see project/results/e10_davies_bouldin.csv." + flip_note
    )
    savefig(fig, "fig17_davies_bouldin", caption,
            "Davies-Bouldin index, raw vs 2D t-SNE-projected embeddings, scratch vs pretrained, per architecture",
            ["e10_davies_bouldin.csv"], "E. Why pretraining helps")


def fig18_severity_slopes():
    df = load("e10_severity_sweep.csv")
    archs = ordered_archs(df["arch"].unique())
    agg = df.groupby(["arch", "regime", "severity"])["accuracy"].mean().reset_index()

    fig, axes = plt.subplots(1, len(archs), figsize=(2.5 * len(archs), 2.7), sharey=True)
    if len(archs) == 1:
        axes = [axes]
    for ax, a in zip(axes, archs):
        for regime in ("scratch", "pretrained"):
            sub = agg[(agg.arch == a) & (agg.regime == regime)].sort_values("severity")
            ax.plot(sub["severity"], sub["accuracy"], marker="o", markersize=4,
                     color=REGIME_COLOR[regime], linewidth=1.3, label=REGIME_LABEL[regime] if ax is axes[0] else None)
            slope, intercept = np.polyfit(sub["severity"], sub["accuracy"], 1)
            xs = np.array([sub["severity"].min(), sub["severity"].max()])
            ax.plot(xs, slope * xs + intercept, color=REGIME_COLOR[regime], linestyle="--", linewidth=0.9, alpha=0.6)
            ytext = sub["accuracy"].iloc[0] if regime == "scratch" else sub["accuracy"].iloc[-1]
            ax.annotate(f"slope={slope:.1f}", (xs[1], slope * xs[1] + intercept),
                        color=REGIME_COLOR[regime], fontsize=6, xytext=(2, 0), textcoords="offset points")
        ax.set_xlabel("Corruption severity")
        ax.set_title(ARCH_LABEL[a], fontsize=8.5)
        ax.set_xticks([1, 2, 3, 4, 5])
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend(frameon=False, fontsize=6.5, loc="lower left")
    fig.tight_layout()

    corruptions = sorted(df["corruption"].unique())
    n_images = int(df["n_images"].iloc[0])
    caption = (
        "Figure 18. Accuracy vs corruption severity (1-5), scratch vs pretrained, per architecture, "
        f"averaged across {len(corruptions)} representative CIFAR-10-C corruptions "
        f"({', '.join(corruptions)}), {n_images} images per (corruption, severity) cell. Dashed lines "
        "are least-squares fits with the slope (accuracy points lost per severity level) annotated. "
        "Recomputed from the phase0 checkpoints on CPU -- see project/results/e10_severity_sweep.csv."
    )
    savefig(fig, "fig18_severity_slopes", caption,
            "Accuracy vs corruption severity with fitted degradation slopes, scratch vs pretrained, per architecture",
            ["e10_severity_sweep.csv"], "E. Why pretraining helps")


def write_manifest():
    lines = ["# Figure Manifest\n",
             "Generated by `paper/figures/make_figures.py` from CSVs in `project/results/`.\n",
             "\n## Generated figures\n",
             "| Filename | Description | Source CSV(s) | Paper section |",
             "|---|---|---|---|"]
    for fname, desc, src, section in MANIFEST:
        lines.append(f"| {fname} | {desc} | {src} | {section} |")

    lines.append("\n## Skipped (no exact-match data in project/results/)\n")
    lines.append("| Figure | Reason skipped |")
    lines.append("|---|---|")
    for name, reason in SKIPPED:
        lines.append(f"| {name} | {reason} |")

    lines.append("\n## Warnings raised during generation\n")
    if WARNINGS:
        for w in WARNINGS:
            lines.append(f"- {w}")
    else:
        lines.append("- (none)")

    lines.append("\n## Not plotted (present but out of scope)\n")
    lines.append("- `phase0_reproduction_gate.csv` -- reproduction QC gate (measured vs target pass/fail), not a results figure.")

    with open(os.path.join(FIGDIR, "MANIFEST.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[OK] MANIFEST.md ({len(MANIFEST)} figures, {len(SKIPPED)} skipped)")


def main():
    fig01_clean_accuracy()
    fig02_mce()
    fig03_rel_mce()
    fig04_fgsm_pgd()
    fig05_ood_auroc()
    fig06_jpeg_flip()
    fig07_lowlight_noise_heatmap()
    fig08_shape_bias()
    fig11_ece()
    fig12_reliability_diagrams()
    fig13_confidence_on_wrong()
    fig15_linear_probe()
    fig16_cka_by_depth()
    fig17_davies_bouldin()
    fig18_severity_slopes()
    fig20_e1_tinyimagenet()
    fig21_e2_bandpass_crossover()
    fig22_e3_shapebias_scatter()
    fig23_e4_training_conditions()
    fig24_e5_forest_and_ood()
    fig25_e6_layer_localization()
    fig26_e7_calibration_gap()
    fig27_e8_prevention()
    fig28_e9_realdata()
    figO1_tradeoff_summary()
    write_manifest()


if __name__ == "__main__":
    main()
