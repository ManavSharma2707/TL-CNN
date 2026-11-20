"""Draw every main and supporting figure of the revised manuscript from the merged result tables.

Inputs: project/revision/results/{merged,figures}/*.csv (read only).
Outputs: build/figs/<name>.png (300 dpi).
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import norm

R = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "project", "revision", "results")).replace(os.sep, "/")
M, F = R + "/merged/", R + "/figures/"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 300, "figure.dpi": 100,
})
SCR, PRE = "#0072B2", "#E69F00"
GREY = "#555555"
ARCH = {"mobilenetv3": "MobileNetV3-Small", "shufflenetv2": "ShuffleNetV2 ×0.5", "mobilevit": "MobileViT-XXS",
        "mnv3": "MobileNetV3-Small", "shuf": "ShuffleNetV2 ×0.5", "mvit": "MobileViT-XXS"}
LONG = ["mobilenetv3", "shufflenetv2", "mobilevit"]
SHORT = ["mnv3", "shuf", "mvit"]


def rd(path):
    return pd.read_csv(path, comment="#")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def letter(ax, s):
    ax.text(-0.13, 1.06, s, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="bottom")


# ----------------------------------------------------------------------------------------------------------
# schematics
def box(ax, x, y, w, h, text, fc="#DCE9F5", ec="black", lw=1.2, fs=8.5, bold=False, color="black", ls="-"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.008,rounding_size=0.01",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal",
            color=color, wrap=False, linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=1.1, color="black", ls=ls, mutation_scale=10))


def fig_design():
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, 0.5, 0.94, 0.46, 0.075, "CIFAR-10\n45,000 train / 5,000 validation / 10,000 test", bold=True)
    box(ax, 0.2, 0.80, 0.34, 0.07, "Regime A: random initialisation\n(\u201cscratch\u201d)", fc=SCR, color="white", bold=True)
    box(ax, 0.8, 0.80, 0.34, 0.07, "Regime B: ImageNet-1k weights\n(\u201cpretrained\u201d)", fc=PRE, bold=True)
    box(ax, 0.5, 0.80, 0.16, 0.055, "the only factor\nthat differs", fc="white", ec="#D55E00", color="#D55E00", fs=8)
    arrow(ax, 0.42, 0.90, 0.25, 0.835); arrow(ax, 0.58, 0.90, 0.75, 0.835)
    box(ax, 0.5, 0.63, 0.98, 0.15,
        "Identical training recipe for both regimes\n"
        "12 epochs, 128 \u00d7 128 px, batch 256, AdamW (weight decay 1e-4), one-cycle schedule (peak 1e-3, warm-up 0.30)\n"
        "mixed precision, RandomResizedCrop [0.8, 1.0], horizontal flip, colour jitter\n"
        "ImageNet channel statistics normalise both regimes; best-validation checkpoint is kept",
        fc="#FFF5E6", ec="#D55E00", fs=8)
    arrow(ax, 0.2, 0.765, 0.3, 0.705); arrow(ax, 0.8, 0.765, 0.7, 0.705)
    box(ax, 0.5, 0.475, 0.62, 0.07, "Ten training seeds per architecture and regime\n"
        "{42, 123, 2026, 0, 1, 2, 3, 4, 5, 6}; three architectures; 60 core models", fs=8.2)
    arrow(ax, 0.5, 0.555, 0.5, 0.51)
    box(ax, 0.5, 0.36, 0.62, 0.065, "Fixed evaluation: logits of every model stored for every condition\n"
        "(statistics are recomputed offline from the stored logits)", fc="#EDEDED", fs=8.2)
    arrow(ax, 0.5, 0.44, 0.5, 0.393)
    labels = ["Clean accuracy\nTop-1 / Top-5", "CIFAR-10-C\n15 corruptions\n\u00d7 5 severities",
              "JPEG quality sweep\nreal codecs\nlow light \u00d7 noise", "Calibration\nECE, confidence\non errors",
              "OOD detection\nrepresentation\nanalysis"]
    xs = np.linspace(0.1, 0.9, 5)
    for x, t in zip(xs, labels):
        box(ax, x, 0.20, 0.17, 0.11, t, fc="#E3F1EA", fs=8)
        arrow(ax, 0.5, 0.327, x, 0.257)
    box(ax, 0.5, 0.06, 0.78, 0.065, "Any difference in outcome is attributable to the initialisation,\n"
        "because every other factor is held constant by construction", fc="#F3F3F3", ec="#009E73", fs=8.2)
    save(fig, "fig_design")


def fig_layer_design():
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, 0.5, 0.93, 0.86, 0.08, "CIFAR-fine-tuned pretrained model of the same seed (seeds 42, 123, 2026)\n"
        "MobileNetV3-Small 13 stages, ShuffleNetV2 5 stages, MobileViT-XXS 7 units", fc=PRE, bold=False, fs=8.2)
    cols = [(0.125, "Re-initialise FIRST k\nstages, then re-fine-tune", "#009E73",
             "k = 0 control:\nre-fine-tune only"),
            (0.375, "Single stage i\nre-initialised alone", "#56B4E9", "MobileNetV3,\nstages 0 to 12"),
            (0.625, "Freeze first k / re-init\nLAST k stages", GREY, "controls for depth\nand for plasticity"),
            (0.87, "Stitching: front of one\nmodel, back of another", "#CC79A7", "only a 1\u00d71 stitch\nlayer is trained")]
    for x, t, c, sub in cols:
        box(ax, x, 0.72, 0.225, 0.09, t, fc=c, color="white", bold=True, fs=8)
        box(ax, x, 0.59, 0.225, 0.08, sub, fc="#F6F6F6", fs=8)
        arrow(ax, 0.5, 0.885, x, 0.77)
        arrow(ax, x, 0.55, 0.5, 0.465)
    box(ax, 0.5, 0.42, 0.66, 0.08, "Plasticity controls on the first five MobileNetV3 stages: learning rate \u00d7 10,\n"
        "shrink-and-perturb, transplant of the scratch model's stages", fc="#FFF5E6", ec="#D55E00", fs=8)
    box(ax, 0.5, 0.27, 0.74, 0.09, "Every variant is evaluated with the same logit bank: clean accuracy (cost),\n"
        "JPEG q = 3, 5, 8, 10, 20, 50, CIFAR-10-C severity 3, low light, calibration", fc="#DCE9F5", fs=8)
    arrow(ax, 0.5, 0.38, 0.5, 0.315)
    box(ax, 0.5, 0.11, 0.86, 0.1, "Per-layer measurements on 2,000 test images (five seeds): representation change under JPEG,\n"
        "representation similarity under JPEG fine-tuning. Together they test whether early stages are\n"
        "sufficient for the deficit and whether they are the only place it lives", fc="#F3F3F3", ec="#009E73", fs=8)
    arrow(ax, 0.5, 0.225, 0.5, 0.16)
    save(fig, "fig_layer_design")


def fig_prevention_design():
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, 0.5, 0.93, 0.86, 0.075, "Tiny-ImageNet-200, all 200 classes (pretraining corpus, MobileNetV3-Small)", bold=True, fs=8.5)
    br = [(0.18, "Standard\n(base recipe only)", "#BBBBBB", "black", "pretraining seeds 42, 123"),
          (0.5, "Standard + photometric\n(JPEG q 5\u201395, dimming + noise)", "#009E73", "white", "pretraining seeds 42, 123"),
          (0.82, "Standard + held-out photometric\n(JPEG q \u2265 30, mild noise only)", "#56B4E9", "white", "pretraining seed 42")]
    for x, t, c, tc, sub in br:
        box(ax, x, 0.76, 0.28, 0.09, t, fc=c, color=tc, bold=True, fs=8)
        box(ax, x, 0.645, 0.28, 0.05, sub, fc="white", fs=8)
        arrow(ax, 0.5, 0.89, x, 0.81)
        arrow(ax, x, 0.62, 0.5, 0.53)
    box(ax, 0.5, 0.47, 0.8, 0.09, "Identical 30-epoch budget and pipeline apart from the added policy; every backbone is\n"
        "transferred to CIFAR-10 with the unchanged base recipe (three fine-tuning seeds each,\n"
        "plus step-matched training on 2,250 images)", fc="#FFF5E6", ec="#D55E00", fs=8)
    box(ax, 0.12, 0.35, 0.2, 0.065, "Reference 1\nrandom init", fc="#F2F2F2", fs=8)
    box(ax, 0.88, 0.35, 0.2, 0.065, "Reference 2\nImageNet-pretrained", fc="#F2F2F2", fs=8)
    box(ax, 0.5, 0.33, 0.5, 0.07, "Primary contrast: photometric minus standard\n(same corpus, same pipeline)", fc="#DCE9F5", fs=8)
    arrow(ax, 0.5, 0.425, 0.5, 0.367)
    arrow(ax, 0.22, 0.35, 0.25, 0.335, ls="--"); arrow(ax, 0.78, 0.35, 0.75, 0.335, ls="--")
    labels = ["JPEG q = 5\nand q \u2264 10", "Clean\naccuracy", "mCE, mCE-disjoint\nCIFAR-10-C\u0305",
              "Low light\nwith noise", "Calibration"]
    for x, t in zip(np.linspace(0.12, 0.88, 5), labels):
        box(ax, x, 0.15, 0.16, 0.085, t, fc="#E3F1EA", fs=8)
        arrow(ax, 0.5, 0.295, x, 0.193)
    save(fig, "fig_prevention_design")


# ----------------------------------------------------------------------------------------------------------
def fig_clean_mce():
    c = pd.read_csv(F + "A01_fig_clean.csv"); m = pd.read_csv(F + "A01_fig_mce.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
    rng = np.random.default_rng(0)
    for ax, df, yl, lab in [(axs[0], c, "Clean top-1 accuracy (%)", "A"), (axs[1], m, "mean Corruption Error", "B")]:
        for i, a in enumerate(LONG):
            for j, (reg, col) in enumerate([("scr", SCR), ("pre", PRE)]):
                v = df[(df.arch == a) & (df.regime == reg)].value.values
                x = i + (j - 0.5) * 0.36
                ax.bar(x, v.mean(), 0.34, color=col, alpha=0.85, edgecolor="black", lw=0.6,
                       hatch="//" if reg == "pre" else None, label=("Scratch" if reg == "scr" else "Pretrained") if i == 0 else None)
                ax.errorbar(x, v.mean(), v.std(ddof=1), color="black", capsize=3, lw=1)
                ax.scatter(x + rng.uniform(-0.09, 0.09, len(v)), v, s=7, color="black", zorder=3, lw=0)
        ax.set_xticks(range(3)); ax.set_xticklabels(["MobileNetV3-Small", "ShuffleNetV2\n×0.5", "MobileViT-XXS"], fontsize=8)
        ax.set_ylabel(yl); letter(ax, lab)
    axs[0].set_ylim(0, 100)
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    save(fig, "fig_clean_mce")


def fig_forest():
    d = pd.read_csv(F + "A01_fig_per_corruption_forest.csv")
    order = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
             "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
    nice = {o: o.replace("_", " ").replace("transform", "") .strip().capitalize() for o in order}
    nice["jpeg_compression"] = "JPEG (CIFAR-10-C)"
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.6), sharey=True)
    for ax, a in zip(axs, LONG):
        g = d[d.arch == a].set_index("cond_id_or_group").loc[order]
        y = np.arange(len(order))[::-1]
        for yy, (_, r) in zip(y, g.iterrows()):
            sig = r.p_t_holm < 0.05
            col = "#D55E00" if (sig and r.mean_diff > 0) else ("black" if sig else "#999999")
            ax.plot([r.hboot_lo, r.hboot_hi], [yy, yy], color=col, lw=1.2)
            ax.scatter(r.mean_diff, yy, s=18, color=col if sig else "white", edgecolor=col, zorder=3)
        ax.axvline(0, color=GREY, lw=0.8, ls="--")
        ax.set_title(ARCH[a]); ax.set_xlabel("\u0394 CE, pretrained \u2212 scratch")
        ax.set_yticks(y); ax.set_yticklabels([nice[o] for o in order])
    axs[0].text(0.02, -0.2, "Filled: Holm-adjusted p < 0.05; orange: pretrained significantly worse; bars: 95% "
                "hierarchical bootstrap intervals (10 seeds \u00d7 10,000 images)", transform=axs[0].transAxes, fontsize=8)
    save(fig, "fig_forest")


def fig_jpeg_curves():
    q = pd.read_csv(F + "A02_fig_acc_vs_quality.csv")
    cc = rd(M + "A02_codec_curves.csv"); cr = rd(M + "A02_crossover.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    for ax, a in zip(axs, LONG):
        g = q[q.arch == a].sort_values("level")
        for reg, col, lo, hi in [("scr", SCR, "scr_lo", "scr_hi"), ("pre", PRE, "pre_lo", "pre_hi")]:
            ax.plot(g.level, g["acc_" + reg], color=col, lw=1.5, label=("Scratch" if reg == "scr" else "Pretrained") + ", 128 px")
            ax.fill_between(g.level, g[lo], g[hi], color=col, alpha=0.25, lw=0)
        n = cc[(cc.arch == a) & (cc.variant == "jpeg32_pil420")]
        for reg, col in [("scr", SCR), ("pre", PRE)]:
            h = n[n.regime == reg].sort_values("level")
            ax.plot(h.level, h.acc_mean, color=col, lw=1.0, ls="--",
                    label=("Scratch" if reg == "scr" else "Pretrained") + ", native 32 px")
        for var, ls in [("jpeg128_pil420", "-"), ("jpeg32_pil420", "--")]:
            r = cr[(cr.arch == a) & (cr.variant == var) & (cr.axis == "quality")].iloc[0]
            ax.axvspan(r.ci_lo, r.ci_hi, color="#888888", alpha=0.25, lw=0)
            ax.axvline(r.qstar_meancurve, color="black", lw=0.8, ls=ls)
        ax.set_xscale("log"); ax.set_xlabel("JPEG quality factor"); ax.set_title(ARCH[a])
    axs[0].set_ylabel("Top-1 accuracy (%)")
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.2))
    save(fig, "fig_jpeg_curves")


def fig_codecs():
    cc = rd(M + "A02_codec_curves.csv")
    variants = [("jpeg128_pil420", "JPEG (Pillow)", "black", "o"), ("mjpeg128", "MJPEG (ffmpeg)", "#D55E00", "s"),
                ("webp128", "WebP", "#009E73", "^"), ("x264128", "H.264 intra", "#CC79A7", "D"),
                ("x265128", "H.265 intra", "#56B4E9", "v")]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True)
    for ax, a in zip(axs, LONG):
        for v, lab, col, mk in variants:
            g = cc[(cc.arch == a) & (cc.variant == v)]
            if v == "jpeg128_pil420":
                g = g[g.level.isin([1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 90])]
            p = g[g.regime == "pre"].set_index("level"); s = g[g.regime == "scr"].set_index("level")
            dd = (p.acc_mean - s.acc_mean).dropna(); x = p.loc[dd.index, "mean_bpp"]
            o = np.argsort(x.values)
            ax.plot(x.values[o], dd.values[o], color=col, marker=mk, ms=3, lw=1.1, label=lab)
        ax.axhline(0, color=GREY, lw=0.8, ls="--")
        for v, mk in [("jpeg128_pil420", 5), ("mjpeg128", 31)]:
            g = cc[(cc.arch == a) & (cc.variant == v) & (cc.level == mk)]
            if len(g) == 2:
                d = g[g.regime == "pre"].acc_mean.values[0] - g[g.regime == "scr"].acc_mean.values[0]
                ax.scatter(g.mean_bpp.values[0], d, s=60, facecolor="none", edgecolor="black", lw=1, zorder=4)
        ax.set_xscale("log"); ax.set_xlabel("bits per pixel (128 px image)"); ax.set_title(ARCH[a])
    axs[0].set_ylabel("Accuracy, pretrained \u2212 scratch (points)")
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.2))
    save(fig, "fig_codecs")


def fig_lowlight():
    d = pd.read_csv(F + "A02_fig_lowlight_heatmaps.csv"); d = d[d.family == "add"].copy()
    d["s"] = d.cell.str.extract(r"_n([\d.]+)").astype(float)
    fig, axs = plt.subplots(3, 1, figsize=(6.6, 7.4))
    vmax = 50
    for ax, a in zip(axs, LONG):
        g = d[d.arch == a]
        piv = g.pivot(index="s", columns="b", values="diff").sort_index(axis=1)
        sig = g.pivot(index="s", columns="b", values="p_holm").sort_index(axis=1)
        im = ax.imshow(piv.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]; s = sig.values[i, j] < 0.05
                ax.text(j, i, f"{v:+.1f}".replace("-", "\u2212") + ("*" if s else ""), ha="center", va="center", fontsize=8,
                        color="white" if abs(v) > 30 else "black")
        ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([f"{b:g}" for b in piv.columns])
        ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels([f"{s:g}" for s in piv.index])
        ax.set_xlabel("brightness b"); ax.set_title(ARCH[a]); ax.set_ylabel("noise \u03c3")
        for sp in ax.spines.values(): sp.set_visible(False)
    fig.subplots_adjust(hspace=0.6)
    cb = fig.colorbar(im, ax=axs, fraction=0.03, pad=0.03); cb.set_label("pretrained \u2212 scratch (points)")
    save(fig, "fig_lowlight")


def fig_frequency():
    b = pd.read_csv(F + "A05_fig_bandpass_vs_jpeg.csv")
    la = rd(M + "A05_lowpass_aug.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    ax = axs[0]
    for i, a in enumerate(LONG):
        for j, (reg, col) in enumerate([("scr", SCR), ("pre", PRE)]):
            v = b[(b.arch == a) & (b.regime == reg)].lp_auc.values
            x = i + (j - 0.5) * 0.3
            ax.scatter(np.full(len(v), x) + np.linspace(-0.06, 0.06, len(v)), v, s=8, color=col,
                       label=("Scratch" if reg == "scr" else "Pretrained") if i == 0 else None)
            ax.plot([x - 0.12, x + 0.12], [v.mean()] * 2, color="black", lw=1.2)
    ax.set_xticks(range(3)); ax.set_xticklabels(["MNv3", "Shuf", "MViT"], fontsize=8)
    ax.set_ylabel("low-pass retention AUC"); ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.13), fontsize=8); letter(ax, "A")
    ax = axs[1]
    mk = {"mobilenetv3": "o", "shufflenetv2": "s", "mobilevit": "^"}
    for a in LONG:
        for reg, col in [("scr", SCR), ("pre", PRE)]:
            g = b[(b.arch == a) & (b.regime == reg)]
            ax.scatter(g.lp_sensitivity, g.jpeg_rel_drop, s=12, marker=mk[a], color=col, edgecolor="black", lw=0.3)
    ax.set_xlabel("low-pass sensitivity (1 \u2212 AUC)"); ax.set_ylabel("relative accuracy drop at JPEG q = 5")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker=m, ls="", color="white", markeredgecolor="black", label=l)
          for m, l in [("o", "MNv3-S"), ("s", "ShuffleNetV2"), ("^", "MobileViT")]]
    ax.legend(handles=hs, frameon=False, fontsize=8, loc="upper left")
    letter(ax, "B")
    ax = axs[2]
    g = la[(la.metric == "jpeg5")]
    pre_base = g[g.contrast == "pre_lowpass-pre_base"].set_index("arch")
    labs = []
    for i, a in enumerate(SHORT):
        r = pre_base.loc[a]
        ax.bar(i - 0.2, r.mean_b, 0.38, color=PRE, edgecolor="black", lw=0.6, hatch="//", label="Pretrained" if i == 0 else None)
        ax.bar(i + 0.2, r.mean_a, 0.38, color="#F5D58A", edgecolor="black", lw=0.6, label="Pretrained + low-pass aug." if i == 0 else None)
    scr = {"mnv3": 66.64, "shuf": 56.65, "mvit": 64.39}
    for i, a in enumerate(SHORT):
        ax.plot([i - 0.42, i + 0.42], [scr[a]] * 2, color=SCR, ls=":", lw=1.3, label="Scratch" if i == 0 else None)
    ax.set_xticks(range(3)); ax.set_xticklabels(["MNv3", "Shuf", "MViT"], fontsize=8)
    ax.set_ylabel("JPEG q = 5 accuracy (%)"); ax.set_ylim(0, 80); ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=1, bbox_to_anchor=(0.5, -0.12))
    letter(ax, "C")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_frequency")


def fig_proxy():
    p = pd.read_csv(F + "A05_fig_proxy.csv")
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    mk = {"mobilenetv3": "o", "shufflenetv2": "s", "mobilevit": "^"}
    for a in LONG:
        for reg, col in [("scr", SCR), ("pre", PRE)]:
            g = p[(p.arch == a) & (p.regime == reg)]
            ax.scatter(g.proxy_eq4, g.shape_bias, s=22, marker=mk[a], color=col, edgecolor="black", lw=0.4,
                       label=f"{ARCH[a]}, {'scratch' if reg == 'scr' else 'pretrained'}")
    r = np.corrcoef(p.proxy_eq4, p.shape_bias)[0, 1]
    ax.set_xlabel("texture proxy SB$_{proxy}$ (Eq 16)"); ax.set_ylabel("cue-conflict shape bias (Eq 17)")
    ax.set_title(f"30 models, Pearson r = {r:.2f}".replace("-", "\u2212"), fontsize=8.5)
    ax.legend(frameon=False, fontsize=8, loc="lower left", ncol=1)
    save(fig, "fig_proxy")


def fig_er():
    e = pd.read_csv(F + "A03_fig_effective_robustness.csv"); e = e[e.metric == "jpeg_q5"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    tick = [10, 30, 50, 70, 90, 95]
    t = lambda v: norm.ppf(np.clip(np.asarray(v) / 100.0, 1e-4, 1 - 1e-4))
    for ax, a in zip(axs, LONG):
        g = e[e.arch == a]
        s = g[g.regime == "scr"]; p = g[g.regime == "pre"]
        ax.scatter(t(s.clean_acc), t(s.jpeg_q5_acc), s=6, color=SCR, alpha=0.6, label="Scratch checkpoints")
        ax.scatter(t(p.clean_acc), t(p.jpeg_q5_acc), s=6, color=PRE, alpha=0.6, label="Pretrained checkpoints")
        sl, ic = g.fit_slope.iloc[0], g.fit_intercept.iloc[0]
        xx = np.linspace(t(20), t(96), 50); ax.plot(xx, ic + sl * xx, color=SCR, lw=1.2, label="Scratch trend")
        ax.set_xticks(t(tick)); ax.set_xticklabels(tick); ax.set_yticks(t(tick)); ax.set_yticklabels(tick)
        ax.set_xlabel("clean accuracy (%, probit scale)"); ax.set_title(ARCH[a])
    axs[0].set_ylabel("JPEG q = 5 accuracy (%)"); axs[0].legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "fig_er")


def fig_ladder():
    l = pd.read_csv(F + "A05_fig_ladder.csv"); l = l[l.model_id != "summary"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7))
    for ax, a in zip(axs, SHORT):
        g = l[l.arch == a]
        f = g[g.intervention == "reinitF"].groupby("k_or_i")
        m, sd, cl = f.jpeg_q005_acc.mean(), f.jpeg_q005_acc.std(), f.clean_acc.mean()
        ax.errorbar(m.index, m.values, sd.values, color="#009E73", marker="o", ms=4, capsize=2.5, lw=1.4,
                    label="Re-init first k (k = 0: re-fine-tune only)")
        fr = g[g.intervention == "freezeF"].groupby("k_or_i").jpeg_q005_acc.mean()
        ax.scatter(fr.index, fr.values, marker="s", color=SCR, s=22, zorder=3, label="Freeze first k")
        if a == "mnv3":
            la = g[g.intervention == "reinitL"].groupby("k_or_i").jpeg_q005_acc.mean()
            ax.scatter(la.index, la.values, marker="v", color=GREY, s=24, zorder=3, label="Re-init last k")
        base = g[g.intervention.isin(["scr_base", "pre_base"])].groupby("intervention").jpeg_q005_acc.mean()
        ax.axhline(base["scr_base"], color=SCR, ls=":", lw=1.2, label="Scratch")
        ax.axhline(base["pre_base"], color=PRE, ls=":", lw=1.2, label="Pretrained")
        ax2 = ax.twinx(); ax2.plot(cl.index, cl.values, color="black", lw=0.8, ls="--", marker=".", ms=3)
        ax2.set_ylim(40, 100); ax2.spines["right"].set_visible(True); ax2.tick_params(labelsize=8)
        if a == "mvit": ax2.set_ylabel("clean accuracy (%, dashed)", fontsize=8)
        ax.set_xlabel("k (stages)"); ax.set_title(ARCH[a]); ax.set_xticks(sorted(set(m.index) | set(fr.index)))
    axs[0].set_ylabel("JPEG q = 5 accuracy (%)")
    fig.tight_layout(w_pad=0.8)
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.09))
    save(fig, "fig_ladder")


def fig_aug():
    a = pd.read_csv(F + "A04_fig_augmentation.csv")
    full = rd(M + "A04_augmentation_means.csv")
    arms = [("pre_base", "none"), ("pre_pixmix", "PixMix"), ("pre_augmix", "AugMix"),
            ("pre_photo_heldout", "photometric,\nheld out"), ("pre_webp_only", "WebP only"),
            ("pre_augmix_photo", "AugMix +\nphotometric ops"), ("pre_photo", "photometric")]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(width_ratios=[1.6, 1]))
    ax = axs[0]; w = 0.12
    cols = ["#999999", "#CC79A7", "#56B4E9", "#9AD3B9", "#B5E1F7", "#0B6E9E", "#009E73"]
    for i, ar in enumerate(SHORT):
        for j, (arm, lab) in enumerate(arms):
            r = full[(full.arch == ar) & (full.arm == arm) & (full.metric == "jpeg5")]
            if len(r):
                ax.bar(i + (j - 3) * w, r["mean"].values[0], w, yerr=r.sd.values[0], color=cols[j], edgecolor="black",
                       lw=0.4, capsize=1.5, error_kw=dict(lw=0.6), label=lab if i == 0 else None)
        s = full[(full.arch == ar) & (full.arm == "scr_base") & (full.metric == "jpeg5")]["mean"].values[0]
        ax.plot([i - 0.45, i + 0.45], [s, s], color=SCR, ls=":", lw=1.3, label="scratch, no policy" if i == 0 else None)
    ax.set_xticks(range(3)); ax.set_xticklabels([ARCH[x] for x in SHORT], fontsize=8)
    ax.set_ylabel("JPEG q = 5 accuracy (%)"); ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12)); letter(ax, "A")
    ax = axs[1]
    arms2 = [("pre_base", "none", "#999999"), ("pre_pixmix", "PixMix", "#CC79A7"), ("pre_augmix", "AugMix", "#56B4E9"),
             ("pre_photo", "photometric", "#009E73")]
    for i, ar in enumerate(SHORT):
        for j, (arm, lab, col) in enumerate(arms2):
            r = full[(full.arch == ar) & (full.arm == arm) & (full.metric == "cbar_mce")]
            ax.bar(i + (j - 1.5) * 0.2, r["mean"].values[0], 0.2, yerr=r.sd.values[0], color=col, edgecolor="black", lw=0.4,
                   capsize=1.5, error_kw=dict(lw=0.6), label=lab if i == 0 else None)
    ax.set_xticks(range(3)); ax.set_xticklabels(["MNv3", "Shuf", "MViT"], fontsize=8)
    ax.set_ylabel("mCE on CIFAR-10-C\u0305"); ax.set_ylim(0.1, 0.38)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2); letter(ax, "B")
    fig.tight_layout()
    save(fig, "fig_aug")


def fig_prevention():
    s = rd(M + "stats_A04_prevention.csv")
    arms = [("random", "random init", SCR), ("tinstd", "Tiny-IN standard", "#BBBBBB"),
            ("tinphoto", "Tiny-IN photometric", "#009E73"), ("tinphotoho", "Tiny-IN held-out", "#56B4E9"),
            ("imagenet", "ImageNet", PRE)]
    full = pd.read_csv(F + "A04_fig_prevention.csv")
    de = s[(s.n_seeds == 3)].iloc[88:]  # step-matched block (rows after the full-protocol block)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for ax, met, yl in [(axs[0], "clean", "clean accuracy (%)"), (axs[1], "jpeg5", "JPEG q = 5 accuracy (%)"),
                        (axs[2], "mce_disjoint", "mCE-disjoint (9 corruptions)")]:
        for i, (arm, lab, col) in enumerate(arms):
            r = full[(full.arm == arm) & (full.metric == met)]
            ax.bar(i, r["mean"].values[0], 0.7, yerr=r.sd_finetune_seeds.values[0], color=col, edgecolor="black", lw=0.5,
                   capsize=2, label=lab)
        ax.set_xticks([]); ax.set_ylabel(yl)
        if met == "clean": ax.set_ylim(70, 100)
        if met == "jpeg5": ax.set_ylim(30, 80)
        if met == "mce_disjoint": ax.set_ylim(0.1, 0.35)
    axs[0].legend(frameon=False, fontsize=8, loc="upper left", ncol=1)
    fig.tight_layout()
    save(fig, "fig_prevention")


def fig_calib():
    g = pd.read_csv(F + "A03_fig_gap_by_method.csv"); g = g[g.group == "corr"] if "group" in g else g
    meths = [("uncal", "uncalibrated"), ("ts_clean", "TS, clean fit"), ("ts_loco", "TS, leave one\ncorruption out"),
             ("ts_oracle", "TS, oracle\n(held-out half)"), ("ens10", "10-seed\nensemble"), ("ens5a_ts", "5-seed ensemble\n+ TS")]
    full = rd(M + "A03_remedies_summary.csv"); full = full[full.group == "corr"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    for ax, a in zip(axs, LONG):
        for i, (mth, lab) in enumerate(meths):
            r = full[(full.arch == a) & (full.method == mth)].iloc[0]
            col = "#D55E00" if r.gap_lo > 0 else "#009E73"
            ax.plot([i, i], [r.gap_lo, r.gap_hi], color=col, lw=1.5)
            ax.scatter(i, r.gap, color=col, s=18, zorder=3)
        ax.axhline(0, color=GREY, ls="--", lw=0.8)
        ax.set_xticks(range(len(meths))); ax.set_xticklabels([m[1] for m in meths], rotation=55, ha="right", fontsize=8)
        ax.set_title(ARCH[a])
    axs[0].set_ylabel("ECE gap, pretrained \u2212 scratch\n(mean over 75 corrupted cells)")
    save(fig, "fig_calib")


def fig_generalisation():
    g = pd.read_csv(F + "A04_fig_generalisation.csv")
    st = rd(M + "stats_A04_generalisation.csv")
    c10 = {"mnv3": (-18.73, 0.5001 / 0.9394 - 0.6874 / 0.8073), "shuf": (-38.03, 0.1831 / 0.8934 - 0.5634 / 0.6255),
           "mvit": (-34.39, 0.3159 / 0.9474 - 0.6598 / 0.8008)}
    sets = [("c10", "CIFAR-10"), ("gtsrb", "GTSRB"), ("food_disjoint", "Food-\ndisjoint"),
            ("tin_AtoB", "TIN\nA\u2192B\n(IN)"), ("tin_AtoB_A", "TIN\nA\u2192B\n(A)"),
            ("tin200", "TIN-200")]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    w = 0.26; colors = {"mnv3": "#222222", "shuf": "#E69F00", "mvit": "#56B4E9"}
    for ax, met, yl in [(axs[0], "jpeg5", "JPEG q = 5, pretrained \u2212 scratch (points)"),
                        (axs[1], "retention", "relative retention, pretrained \u2212 scratch")]:
        for i, (ds, lab) in enumerate(sets):
            for j, ar in enumerate(SHORT):
                if ds == "c10":
                    v, sig = (c10[ar][0] if met == "jpeg5" else c10[ar][1]), True
                else:
                    con = "tinA-scr" if ds == "tin_AtoB_A" else "pre-scr"
                    dsn = "tin_AtoB" if ds == "tin_AtoB_A" else ds
                    r = st[(st.cond_id_or_group == dsn) & (st.arch == ar) & (st.metric == met) & (st.contrast == con)].iloc[0]
                    v, sig = r.mean_diff, r.p_t_holm < 0.05
                ax.bar(i + (j - 1) * w, v, w, color=colors[ar] if sig else "white",
                       edgecolor="black" if sig else colors[ar], lw=0.5 if sig else 1.1,
                       label=ARCH[ar] if i == 0 else None)
        ax.axhline(0, color="black", lw=0.7)
        ax.set_xticks(range(len(sets))); ax.set_xticklabels([s[1] for s in sets], fontsize=8)
        ax.set_ylabel(yl)
    axs[0].legend(frameon=False, fontsize=8, loc="lower right"); letter(axs[0], "A"); letter(axs[1], "B")
    fig.tight_layout()
    save(fig, "fig_generalisation")


# ---------------------------------------------------------------- supporting figures
def sfig_ood():
    o = pd.read_csv(F + "A01_fig_ood_auroc.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, sc in zip(axs, ["msp", "energy"]):
        g = o[o.score == sc]
        for i, a in enumerate(LONG):
            for j, src in enumerate(["c100", "svhn", "dtd", "avg3"]):
                r = g[(g.arch == a) & (g.group == src)]
                if not len(r): continue
                r = r.iloc[0]; x = i + (j - 1.5) * 0.2
                ax.bar(x - 0.045, r.mean_scr, 0.09, color=SCR, edgecolor="black", lw=0.3, label="Scratch" if (i, j) == (0, 0) else None)
                ax.bar(x + 0.045, r.mean_pre, 0.09, color=PRE, edgecolor="black", lw=0.3, label="Pretrained" if (i, j) == (0, 0) else None)
                ax.text(x, 0.405, {"c100": "C100", "svhn": "SVHN", "dtd": "DTD", "avg3": "avg"}[src], rotation=90, fontsize=8, ha="center", va="bottom")
        ax.set_ylim(0.4, 1.0); ax.set_xticks(range(3)); ax.set_xticklabels([ARCH[a] for a in LONG], fontsize=8)
        ax.set_title("MSP score" if sc == "msp" else "Energy score")
    axs[0].set_ylabel("AUROC (in-distribution = positive)"); axs[0].legend(frameon=False, loc="upper right", fontsize=8)
    save(fig, "sfig_ood")


def sfig_reliability():
    r = pd.read_csv(F + "A03_fig_reliability.csv")
    conds = [("clean_test", "clean"), ("c10c_gaussian_noise_s3", "Gaussian noise, severity 3"), ("jpeg128_pil420_q005", "JPEG q = 5")]
    fig, axs = plt.subplots(3, 3, figsize=(7.2, 6.6), sharex=True, sharey=True)
    for i, a in enumerate(LONG):
        for j, (c, lab) in enumerate(conds):
            ax = axs[i, j]
            for reg, col in [("scr", SCR), ("pre", PRE)]:
                g = r[(r.arch == a) & (r.regime == reg) & (r.cond_id == c)].dropna(subset=["acc"])
                ax.plot(g.mean_conf, g.acc, marker="o", ms=2.5, color=col, lw=1, label="Scratch" if reg == "scr" else "Pretrained")
            ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=0.7)
            if i == 0: ax.set_title(lab)
            if j == 0: ax.set_ylabel(f"{ARCH[a]}\naccuracy")
            if i == 2: ax.set_xlabel("confidence")
    axs[0, 0].legend(frameon=False, fontsize=8)
    save(fig, "sfig_reliability")


def sfig_layer():
    d = pd.read_csv(F + "A05_fig_layer_rdelta.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=False)
    for ax, a in zip(axs, LONG):
        g = d[(d.arch == a) & (d.variant == "jpeg_q5")].sort_values("depth")
        ax.plot(g.depth, g.scr, color=SCR, marker=".", lw=1, label="Scratch")
        ax.plot(g.depth, g.pre, color=PRE, marker=".", lw=1, label="Pretrained")
        s = g[g.p_t_holm < 0.05]; ax.scatter(s.depth, s.pre, facecolor="none", edgecolor="black", s=22, lw=0.6, label="Holm p < 0.05")
        ax.set_yscale("log"); ax.set_xlabel("normalised depth"); ax.set_title(ARCH[a])
    axs[0].set_ylabel("relative change under JPEG q = 5"); axs[0].legend(frameon=False, fontsize=8)
    save(fig, "sfig_layer")


def sfig_fourier():
    d = pd.read_csv(F + "A05_fig_fourier_radial.csv"); d = d[d.eps == 8]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True)
    for ax, a in zip(axs, LONG):
        for reg, col in [("scr", SCR), ("pre", PRE)]:
            g = d[(d.arch == a) & (d.regime == reg)].sort_values("r_lo")
            ax.plot((g.r_lo + g.r_hi) / 2, g["mean"], color=col, marker="o", ms=3, lw=1.2, label="Scratch" if reg == "scr" else "Pretrained")
        ax.set_xlabel("radial frequency (cycles per image)"); ax.set_title(ARCH[a])
    axs[0].set_ylabel("error rate under a Fourier-basis\nperturbation (\u03b5 = 8)"); axs[0].legend(frameon=False, fontsize=8)
    save(fig, "sfig_fourier")


def sfig_dataeff():
    d = pd.read_csv(F + "A04_fig_dataeff.csv"); d = d[d.n > 0]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    for ax, a in zip(axs, SHORT):
        for reg, col in [("scr", SCR), ("pre", PRE)]:
            for met, ls in [("clean", "-"), ("jpeg5", "--")]:
                g = d[(d.arch == a) & (d.regime == reg) & (d.metric == met)].sort_values("n")
                ax.errorbar(g.n, g["mean"], g.sd, color=col, ls=ls, marker="o", ms=3, capsize=2, lw=1.1,
                            label=f"{'Scratch' if reg == 'scr' else 'Pretrained'}, {'clean' if met == 'clean' else 'JPEG q = 5'}")
        ax.set_xscale("log"); ax.set_xlabel("training images (2,112 optimiser steps)"); ax.set_title(ARCH[a])
    axs[0].set_ylabel("accuracy (%)"); axs[0].legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, "sfig_dataeff")


def sfig_cka():
    c = rd(M + "A05_repr_cka.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True)
    for ax, a in zip(axs, LONG):
        for pt, col, lab in [("pre_pre", PRE, "pretrained vs pretrained"), ("scr_scr", SCR, "scratch vs scratch"),
                             ("pre_scr", "black", "pretrained vs scratch")]:
            g = c[(c.arch == a) & (c.pair_type == pt)].sort_values("depth")
            ax.plot(g.depth, g["mean"], color=col, lw=1, label=lab)
        ax.set_xlabel("normalised depth"); ax.set_title(ARCH[a]); ax.set_ylim(0, 1.02)
    axs[0].set_ylabel("debiased linear CKA"); axs[0].legend(frameon=False, fontsize=8, loc="lower left")
    save(fig, "sfig_cka")


def sfig_exdark():
    d = pd.read_csv(F + "A02_fig_exdark_sigma.csv")
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    for a, mk in zip(LONG, ["o", "s", "^"]):
        g = d[d.arch == a].sort_values("q")
        ax.errorbar(g.q, g["diff"], [g["diff"] - g.hb_lo, g.hb_hi - g["diff"]], marker=mk, capsize=2, lw=1, label=ARCH[a])
    ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel("estimated noise quartile (1 = least noisy)")
    ax.set_ylabel("ExDark accuracy,\npretrained \u2212 scratch (points)"); ax.legend(frameon=False, fontsize=8)
    save(fig, "sfig_exdark")


def sfig_stitch():
    s = rd(M + "A05_stitching.csv")
    names = {"1_scrF_preB": "scratch front, pretrained back", "2_preF_scrB": "pretrained front, scratch back",
             "3_preF_preB_ctrl": "pretrained front, pretrained back (control)", "4_scrF_scrB_ctrl": "scratch front, scratch back (control)",
             "5_rawF_scrB": "raw ImageNet front, scratch back"}
    cols = {"1_scrF_preB": SCR, "2_preF_scrB": PRE, "3_preF_preB_ctrl": "#F5D58A", "4_scrF_scrB_ctrl": "#9CC8E8", "5_rawF_scrB": "#D55E00"}
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, a in zip(axs, SHORT):
        g = s[s.arch == a]
        cuts = sorted(g.cut.unique()); w = 0.16
        for j, pt in enumerate(names):
            h = g[g.ptype == pt].set_index("cut")
            xs = [i + (j - 2) * w for i, c in enumerate(cuts) if c in h.index]
            ys = [h.loc[c, "retention_mean"] for c in cuts if c in h.index]
            es = [h.loc[c, "retention_std"] for c in cuts if c in h.index]
            ax.bar(xs, ys, w, yerr=es, color=cols[pt], edgecolor="black", lw=0.3, capsize=1.2, error_kw=dict(lw=0.5),
                   label=names[pt] if a == "mnv3" else None)
        ax.set_xticks(range(len(cuts))); ax.set_xticklabels([f"cut {c}" for c in cuts]); ax.set_title(ARCH[a])
    axs[0].set_ylabel("JPEG q = 5 retention (q5 / clean)")
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.12))
    save(fig, "sfig_stitch")


def sfig_transfer_extras():
    d = pd.read_csv(F + "A04_fig_transfer_extras.csv")
    mets = [m for m in ["ece_corr", "conf_wrong_corr"] if m in d.metric.unique()]
    fig, axs = plt.subplots(1, len(mets), figsize=(7.2, 2.6))
    sets = list(dict.fromkeys(d.dataset))
    for ax, met in zip(np.atleast_1d(axs), mets):
        for i, ds in enumerate(sets):
            for j, a in enumerate(SHORT):
                for k, (reg, col) in enumerate([("scr", SCR), ("pre", PRE)]):
                    r = d[(d.dataset == ds) & (d.arch == a) & (d.regime == reg) & (d.metric == met)]
                    if len(r):
                        ax.bar(i + (j - 1) * 0.28 + (k - 0.5) * 0.13, r["mean"].values[0], 0.13, color=col, edgecolor="black", lw=0.3,
                               label=("Scratch" if reg == "scr" else "Pretrained") if (i, j) == (0, 0) else None)
        ax.set_xticks(range(len(sets))); ax.set_xticklabels([s.replace("_", " ") for s in sets], fontsize=8)
        ax.set_ylabel("mean ECE over corruptions" if met == "ece_corr" else "confidence on wrong predictions")
    np.atleast_1d(axs)[0].legend(frameon=False, fontsize=8)
    fig.text(0.5, -0.02, "Bars in each group: MobileNetV3-Small, ShuffleNetV2 \u00d70.5, MobileViT-XXS", ha="center", fontsize=8)
    save(fig, "sfig_transfer_extras")


def sfig_single_stage():
    l = pd.read_csv(F + "A05_fig_ladder.csv"); l = l[(l.model_id != "summary") & (l.arch == "mnv3")]
    g = l[l.intervention == "reinitO"].groupby("k_or_i")
    m, cl = g.jpeg_q005_acc.mean(), g.clean_acc.mean()
    base = l[l.intervention.isin(["scr_base", "pre_base"])].groupby("intervention").jpeg_q005_acc.mean()
    fig, ax = plt.subplots(figsize=(4.2, 2.5))
    ax.bar(m.index, m.values, color="#56B4E9", edgecolor="black", lw=0.4, label="JPEG q = 5 after re-initialising stage i alone")
    ax.axhline(base["pre_base"], color=PRE, ls=":", lw=1.2, label="Pretrained"); ax.axhline(base["scr_base"], color=SCR, ls=":", lw=1.2, label="Scratch")
    ax.set_xlabel("MobileNetV3-Small stage i"); ax.set_ylabel("accuracy (%)"); ax.set_xticks(m.index)
    ax.legend(frameon=False, fontsize=8, loc="upper right"); ax.set_ylim(0, 95)
    save(fig, "sfig_single_stage")


if __name__ == "__main__":
    which = sys.argv[1:] or [k for k in dir() if k.startswith(("fig_", "sfig_"))]
    for k in which:
        globals()[k]()
