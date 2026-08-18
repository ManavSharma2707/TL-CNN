"""
Schematic flowcharts for the paper's three major experimental designs.

These are METHODOLOGY DIAGRAMS, not data plots: they carry no measured quantities
except a small number of anchor results quoted directly from project/results/ CSVs
(each annotated inline with its source file). Style is matched to make_figures.py so
the paper reads as one visual system.

Run:  python paper/figures/make_flowcharts.py
Outputs: paper/figures/figF*.pdf  +  .png (300 dpi)  +  .txt (caption)
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIGDIR = os.path.dirname(__file__)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman No9 L", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 150,
})

# Same colourblind-safe palette as make_figures.py
C_SCRATCH = "#0072B2"
C_PRETRAINED = "#E69F00"
C_NEUTRAL = "#F2F2F2"
C_STAGE = "#D9E7F2"
C_EVAL = "#DCEEE6"
C_ACCENT = "#009E73"
C_WARN = "#D55E00"


def box(ax, x, y, w, h, text, fc=C_NEUTRAL, ec="black", fs=7.4, weight="normal",
        style="round,pad=0.018", lw=0.9, tc="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style,
                                 facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight=weight, zorder=3, linespacing=1.35, color=tc)


def arrow(ax, x1, y1, x2, y2, style="-|>", lw=1.0, color="black", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                  mutation_scale=9, linewidth=lw, color=color,
                                  linestyle=ls, zorder=1,
                                  connectionstyle=f"arc3,rad={rad}"))


def finish(fig, ax, name, caption, xlim=(0, 10), ylim=(0, 10)):
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.axis("off")
    fig.savefig(os.path.join(FIGDIR, f"{name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIGDIR, f"{name}.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    with open(os.path.join(FIGDIR, f"{name}.txt"), "w", encoding="utf-8") as f:
        f.write(caption.strip() + "\n")
    print(f"[OK] {name}")


# ---------------------------------------------------------------------------
# F1: the controlled scratch-vs-pretrained comparison pipeline
# ---------------------------------------------------------------------------
def figF1_controlled_pipeline():
    fig, ax = plt.subplots(figsize=(6.9, 4.9))

    box(ax, 3.1, 9.05, 3.8, 0.72,
        "CIFAR-10\n45,000 train / 5,000 val / 10,000 test", fc=C_STAGE, fs=7.8, weight="bold")

    # the single manipulated variable
    box(ax, 0.55, 7.55, 3.6, 0.78,
        "Regime A: random initialisation\n(“scratch”)", fc=C_SCRATCH, fs=7.8,
        weight="bold", tc="white")
    box(ax, 5.85, 7.55, 3.6, 0.78,
        "Regime B: ImageNet-pretrained\nweights (“pretrained”)", fc=C_PRETRAINED,
        fs=7.8, weight="bold")

    arrow(ax, 4.4, 9.05, 2.35, 8.33)
    arrow(ax, 5.6, 9.05, 7.65, 8.33)

    ax.text(5.0, 8.02, "ONLY variable\nthat differs", ha="center", va="center",
            fontsize=6.8, style="italic", color=C_WARN,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_WARN, lw=0.8))

    # identical everything else
    box(ax, 1.15, 5.55, 7.7, 1.62,
        "IDENTICAL TRAINING RECIPE (held fixed for both regimes)\n"
        "12 epochs  ·  128×128  ·  batch 256  ·  AdamW (weight decay 1e-4)\n"
        "one-cycle schedule, peak LR 1e-3, warm-up fraction 0.30  ·  mixed precision\n"
        "RandomResizedCrop [0.8, 1.0] · horizontal flip · ColourJitter\n"
        "ImageNet channel statistics normalise BOTH regimes",
        fc="#FFF6E5", ec=C_WARN, fs=7.3, lw=1.15)

    arrow(ax, 2.35, 7.55, 3.4, 7.17)
    arrow(ax, 7.65, 7.55, 6.6, 7.17)

    box(ax, 2.95, 4.42, 4.1, 0.72,
        "Repeat independently for seeds 42, 123, 2026\nselect best-validation-accuracy checkpoint",
        fc=C_STAGE, fs=7.4)
    arrow(ax, 5.0, 5.55, 5.0, 5.14)

    # evaluation fan-out
    box(ax, 2.95, 3.42, 4.1, 0.6, "Frozen evaluation protocol", fc="#EDEDED", fs=7.6, weight="bold")
    arrow(ax, 5.0, 4.42, 5.0, 4.02)

    evals = [
        (0.15, "Clean accuracy\nTop-1 / Top-5"),
        (2.13, "CIFAR-10-C\n15 corruptions\n× 5 severities"),
        (4.11, "Parametric\nJPEG q · low light\n× noise"),
        (6.09, "Calibration\nECE · reliability\nconf. on errors"),
        (8.07, "OOD / adversarial\nrepresentation\nanalysis"),
    ]
    for x0, label in evals:
        box(ax, x0, 1.75, 1.78, 1.22, label, fc=C_EVAL, fs=6.9)
        arrow(ax, 5.0, 3.42, x0 + 0.89, 2.97, rad=0.0, lw=0.8)

    box(ax, 1.6, 0.42, 6.8, 0.78,
        "Any difference in outcome is attributable to initialisation alone,\n"
        "because every other factor was held constant by construction",
        fc="#F4F4F4", ec=C_ACCENT, fs=7.4, lw=1.1)
    arrow(ax, 5.0, 1.75, 5.0, 1.2, lw=0.9)

    caption = (
        "The controlled comparison design. A single factor, weight initialisation, "
        "separates the two regimes; the training recipe, data pipeline, augmentation, optimiser, "
        "schedule, epoch budget, batch size and evaluation protocol are held identical between them. "
        "ImageNet channel statistics normalise both regimes, including the randomly initialised one, "
        "so that the measured robustness gap cannot be an artefact of differing input preprocessing. "
        "Each configuration is trained independently under three random seeds and the "
        "best-validation-accuracy checkpoint is carried forward into a frozen evaluation protocol "
        "covering clean accuracy, the CIFAR-10-C corruption benchmark, parametric photometric "
        "corruptions, calibration, out-of-distribution detection, adversarial perturbation and "
        "representation-level analysis."
    )
    finish(fig, ax, "figF1_controlled_pipeline", caption)


# ---------------------------------------------------------------------------
# F2: E6 layer-wise localisation ladder
# ---------------------------------------------------------------------------
def figF2_localisation_ladder():
    fig, ax = plt.subplots(figsize=(6.9, 4.2))

    box(ax, 2.85, 8.75, 4.3, 0.82,
        "Pretrained MobileNetV3-Small checkpoint\nbaseline JPEG (q=5) accuracy = 46.04%",
        fc=C_PRETRAINED, fs=7.8, weight="bold")

    box(ax, 3.35, 7.55, 3.3, 0.62,
        "Partition backbone into 12 sequential stages", fc=C_STAGE, fs=7.4)
    arrow(ax, 5.0, 8.75, 5.0, 8.17)

    treatments = [
        (0.25, C_ACCENT, "Re-initialise\nFIRST k stages",
         "Discards early pretrained\nfilters, keeps later ones"),
        (3.5, "#7F7F7F", "Re-initialise\nLAST k stages",
         "Control: discards late\nsemantic layers instead"),
        (6.75, C_SCRATCH, "FREEZE\nfirst k stages",
         "Control: keeps early\nfilters, forbids adaptation"),
    ]
    for x0, col, title, sub in treatments:
        box(ax, x0, 5.75, 3.0, 0.82, title, fc=col, fs=7.6, weight="bold",
            tc="white" if col != "#7F7F7F" else "white")
        box(ax, x0, 4.75, 3.0, 0.82, sub, fc="#F7F7F7", fs=6.9)
        arrow(ax, 5.0, 7.55, x0 + 1.5, 6.57, lw=0.85)
        arrow(ax, x0 + 1.5, 5.75, x0 + 1.5, 5.57, lw=0.85)

    box(ax, 2.6, 3.5, 4.8, 0.72,
        "Re-train under the identical base recipe,\nre-measure JPEG (q=5) accuracy for every k",
        fc=C_STAGE, fs=7.4)
    for x0, *_ in treatments:
        arrow(ax, x0 + 1.5, 4.75, 5.0, 4.22, lw=0.85)

    outcomes = [
        (0.25, C_ACCENT, "Recovers to 78.52%\nat k = 5\n(+32.5 points)"),
        (3.5, "#7F7F7F", "Falls to 33.04%\nat k = 8\n(no recovery)"),
        (6.75, C_SCRATCH, "Stays near 45–48%\nfor every k\n(no recovery)"),
    ]
    for x0, col, txt in outcomes:
        box(ax, x0, 1.95, 3.0, 1.0, txt, fc="white", ec=col, fs=7.2, lw=1.4)
        arrow(ax, 5.0, 3.5, x0 + 1.5, 2.95, lw=0.85)

    box(ax, 1.35, 0.5, 7.3, 0.92,
        "The deficit is carried by a small number of EARLY pretrained layers and is removed only by\n"
        "replacing them. Freezing them, or replacing late layers instead, does not help.\n"
        "The failure is therefore learned and localised, not a property of the architecture.",
        fc="#F4F4F4", ec=C_ACCENT, fs=7.3, lw=1.1)

    caption = (
        "Layer-wise localisation design. The pretrained backbone is divided into twelve "
        "sequential stages and three interventions are applied independently for every depth k: "
        "re-initialising the first k stages, re-initialising the last k stages, and freezing the first "
        "k stages. Each variant is retrained under the identical base recipe and re-evaluated under "
        "JPEG compression at quality 5. Only re-initialisation of early stages recovers accuracy, "
        "which separates a learned and spatially localised cause from an architectural one. Anchor "
        "values quoted in the diagram are taken from e6_layer_localization.csv."
    )
    finish(fig, ax, "figF2_localisation_ladder", caption)


# ---------------------------------------------------------------------------
# F3: E8 prevention-at-source
# ---------------------------------------------------------------------------
def figF3_prevention_at_source():
    fig, ax = plt.subplots(figsize=(6.9, 4.5))

    box(ax, 2.4, 9.0, 5.2, 0.72,
        "Tiny-ImageNet-200 (source pretraining corpus)", fc=C_STAGE, fs=7.8, weight="bold")

    box(ax, 0.7, 7.35, 3.7, 0.95,
        "Source regime (A)\nstandard augmentation", fc="#BBBBBB", fs=7.6, weight="bold")
    box(ax, 5.6, 7.35, 3.7, 0.95,
        "Source regime (B)\nstandard + PHOTOMETRIC\naugmentation", fc=C_ACCENT, fs=7.6,
        weight="bold", tc="white")
    arrow(ax, 4.4, 9.0, 2.55, 8.3)
    arrow(ax, 5.6, 9.0, 7.45, 8.3)

    ax.text(5.0, 6.83, "identical 30-epoch pretraining budget, identical architecture",
            ha="center", va="center", fontsize=6.9, style="italic", color="#444444")

    box(ax, 2.3, 5.35, 5.4, 0.92,
        "Transfer BOTH to CIFAR-10 under the identical base recipe\n"
        "(head rebuilt for 10 classes; recipe otherwise unchanged)",
        fc="#FFF6E5", ec=C_WARN, fs=7.4, lw=1.1)
    arrow(ax, 2.55, 7.35, 4.2, 6.27)
    arrow(ax, 7.45, 7.35, 5.8, 6.27)

    box(ax, 0.35, 3.9, 2.0, 0.78, "Control 1\nrandom init", fc="#F2F2F2", fs=7.2)
    box(ax, 7.65, 3.9, 2.0, 0.78, "Control 2\nstandard ImageNet", fc="#F2F2F2", fs=7.2)
    arrow(ax, 1.35, 3.9, 3.4, 3.42, lw=0.85, ls=(0, (3, 2)))
    arrow(ax, 8.65, 3.9, 6.6, 3.42, lw=0.85, ls=(0, (3, 2)))

    box(ax, 3.1, 2.62, 3.8, 0.78,
        "Four source conditions, one evaluation\nprotocol, three seeds each", fc=C_STAGE, fs=7.4)
    arrow(ax, 5.0, 5.35, 5.0, 3.4)

    metrics = [
        (0.6, "JPEG q=5\nrobustness"),
        (2.85, "Clean\naccuracy"),
        (5.1, "Data efficiency\n@ 2,250 images"),
        (7.35, "Calibration\nECE"),
    ]
    for x0, label in metrics:
        box(ax, x0, 1.32, 2.05, 0.78, label, fc=C_EVAL, fs=7.0)
        arrow(ax, 5.0, 2.62, x0 + 1.03, 2.1, lw=0.8)

    box(ax, 1.15, 0.22, 7.7, 0.78,
        "Tests whether the photometric blind spot can be PREVENTED at the pretraining stage,\n"
        "and what is given up in clean accuracy and data efficiency in exchange",
        fc="#F4F4F4", ec=C_ACCENT, fs=7.4, lw=1.1)

    caption = (
        "Prevention-at-source design. Two backbones are pretrained from random "
        "initialisation on Tiny-ImageNet-200 under an identical budget, differing only in whether "
        "photometric augmentation is applied during pretraining, and both are then transferred to "
        "CIFAR-10 under the identical base recipe. A randomly initialised model and a standard "
        "ImageNet-pretrained model serve as controls, giving four source conditions evaluated under a "
        "single protocol. The design isolates whether the compression blind spot originates in the "
        "pretraining distribution itself, and quantifies the clean-accuracy and data-efficiency cost "
        "of removing it."
    )
    finish(fig, ax, "figF3_prevention_at_source", caption)


def main():
    figF1_controlled_pipeline()
    figF2_localisation_ladder()
    figF3_prevention_at_source()
    print("[done] 3 flowcharts written")


if __name__ == "__main__":
    main()
