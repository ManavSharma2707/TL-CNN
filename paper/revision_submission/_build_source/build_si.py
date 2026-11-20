"""S1 File: supporting tables A-H and figures A-J. usage: python build_si.py <out.docx>"""
import os, re, sys
import pandas as pd
import docx
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from refs import R as REFS, fmt_plos
import build as B

REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
RES = os.path.join(REPO, "project", "revision", "results").replace(os.sep, "/")
M_, F_ = RES + "/merged/", RES + "/figures/"
ARCH = {"mobilenetv3": "MobileNetV3-Small", "shufflenetv2": "ShuffleNetV2 ×0.5", "mobilevit": "MobileViT-XXS"}
LONG = ["mobilenetv3", "shufflenetv2", "mobilevit"]
rd = lambda p: pd.read_csv(p, comment="#")

doc = docx.Document()
st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.space_after = Pt(4)
sec = doc.sections[0]
for a in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, a, Inches(1))


def para(text, bold=False, size=11, align=None, italic=False):
    p = doc.add_paragraph(); r = p.add_run(text); r.bold = bold; r.italic = italic; r.font.size = Pt(size)
    if align: p.alignment = align
    return p


def caption(label, title, legend=""):
    p = doc.add_paragraph(); r = p.add_run(label + " "); r.bold = True
    r2 = p.add_run(title.rstrip(".") + ". "); r2.bold = True
    if legend: p.add_run(legend)
    p.paragraph_format.keep_with_next = True


def table(rows, widths=None, total=9360):
    ctx = dict(cite={}, fig={}, tab={}, sec={}, sec_title={}, sec_lvl={}, eq={})
    t = B.build_table(rows, False, ctx, "plos", False, 18, "Times New Roman", widths=widths, single=True, total=total)
    doc.element.body.insert(len(doc.element.body) - 1, t)
    doc.add_paragraph()


def f(x, d=2):
    return f"{x:.{d}f}"


para("S1 File. Supporting information", bold=True, size=16)
para("Uncovering photometric bias and calibration degradation in ImageNet-pretrained lightweight vision models under distribution shifts", italic=True)
para("This file contains Tables A to H and Figs A to J cited in the main text. All values are computed from the stored logits "
     "of every model, and the tables behind every figure are available in the code repository.")

# ---------------------------------------------------------------- Table A
caption("Table A.", "Seeds and number of models in every experimental block")
table([["Block", "Seeds and models"],
       ["Core comparison, 3 architectures × 2 regimes", "10 seeds: 42, 123, 2026 (pilot stage) and 0 to 6; 60 models"],
       ["Extended evaluation conditions (codecs, native-resolution JPEG, Poisson-Gaussian noise, cue conflict, CKA, Davies-Bouldin)", "5 seeds: 42, 123, 2026, 0, 1"],
       ["60-epoch scratch runs (accuracy-matched control)", "MobileNetV3-Small and ShuffleNetV2: 42, 123, 2026; MobileViT-XXS: 42, 123"],
       ["GTSRB and Food-disjoint", "3 seeds per architecture and regime"],
       ["Tiny-ImageNet-200", "3 seeds per architecture and regime"],
       ["Tiny-ImageNet A to B", "Pretraining on A: MobileNetV3-Small seeds 42 and 123, other architectures seed 42; transfer: 5 seeds (MobileNetV3-Small, ShuffleNetV2), 3 (MobileViT-XXS)"],
       ["Augmentation policies, including low-pass augmentation", "3 seeds (42, 123, 2026) per policy and architecture"],
       ["Layer ladders, freezing, late re-initialisation, plasticity controls", "3 seeds (42, 123, 2026)"],
       ["Single-stage re-initialisation (MobileNetV3-Small)", "2 seeds (42, 123)"],
       ["Model stitching", "3 seed pairs, (42, 123), (123, 2026), (2026, 42); one stitched model per pair, cut point and type"],
       ["Per-layer response to compression", "5 seeds"],
       ["Fourier-basis sensitivity", "3 seeds"],
       ["Linear probes", "Random backbones: 3 seeds; raw ImageNet backbone: one (deterministic)"],
       ["Step-matched data efficiency", "3 seeds per training-set size"],
       ["Prevention at source", "Pretraining seeds 42 and 123 (standard, photometric) and 42 (held-out photometric); 3 fine-tuning seeds per backbone"],
       ["MobileViT-XXS native-input control", "3 seeds (42, 123, 2026)"]], widths=[0.42, 0.58])
para("All seeds were declared before results were seen. Blocks with fewer than ten seeds use the paired t-test as the primary statement "
     "and report the hierarchical interval beside it.", size=10)

# ---------------------------------------------------------------- Table B
caption("Table B.", "Software environments and the runs that used each")
table([["Environment", "Python", "PyTorch / torchvision", "timm", "Pillow", "CUDA / cuDNN", "Hardware", "Used for"],
       ["E1", "3.13.18", "2.11.0 / 0.26.0 (CPU)", "1.0.30", "13.0.0", "none", "CPU", "Statistical analyses of stored logits (bootstrap intervals, calibration remedies, contrasts)"],
       ["E2", "3.13.15", "2.11.0 / 0.26.0", "1.0.29", "13.0.0", "12.8 / 9.19", "Tesla T4", "Layer interventions, augmentation policies, probes and data efficiency, prevention, frequency and shape experiments, one Tiny-ImageNet run"],
       ["E3", "3.13.15", "2.11.0 / 0.26.0", "1.0.29", "12.3.0", "12.8 / 9.19", "Tesla T4", "Reproduction gate, core trainings and logit banks, transfer studies, 60-epoch runs"],
       ["E4", "3.13.16", "2.11.0 / 0.26.0", "1.0.30", "13.0.0", "13.0 / 9.27", "Tesla T4", "MobileViT-XXS native-input control and re-evaluations"],
       ["E5", "3.13.15", "2.11.0 / 0.26.0 (CPU)", "1.0.29", "12.3.0", "none", "CPU", "Building the cached corrupted and compressed test sets"]],
      widths=[0.09, 0.08, 0.15, 0.07, 0.08, 0.1, 0.09, 0.34])
para("All environments use NumPy 2.1.3, SciPy 1.16.3, pandas 2.3.3, libjpeg-turbo 6.2, libwebp 1.6.0 and FFmpeg 6.1.1 under Ubuntu 24.04. "
     "Every notebook records its environment and the hash of the code it embeds; the per-notebook record is in the repository.", size=10)

# ---------------------------------------------------------------- Table C
v = rd(M_ + "A01_per_seed_values.csv"); mce = rd(M_ + "A01_mce.csv")
def val(a, reg, seed, met, cond):
    x = v[(v.arch == a) & (v.regime == reg) & (v.seed == seed) & (v.metric == met) & (v.cond_id_or_group == cond)].value
    return x.values[0]
rows = [["Architecture", "Seed", "Clean, scratch", "Clean, pretrained", "JPEG q = 5, scratch", "JPEG q = 5, pretrained", "mCE, scratch", "mCE, pretrained"]]
for a in LONG:
    for sd in [42, 123, 2026, 0, 1, 2, 3, 4, 5, 6]:
        ms = mce[(mce.arch == a) & (mce.seed == sd)].set_index("regime").mce
        rows.append([ARCH[a] if sd == 42 else "", str(sd), f(val(a, "scr", sd, "acc", "clean_test")), f(val(a, "pre", sd, "acc", "clean_test")),
                     f(val(a, "scr", sd, "acc", "jpeg128_pil420_q005")), f(val(a, "pre", sd, "acc", "jpeg128_pil420_q005")),
                     f(ms["scr"], 3), f(ms["pre"], 3)])
caption("Table C.", "Per-seed results of the core comparison", "Accuracy in percent on the 10,000 CIFAR-10 test images; mCE over the 15 CIFAR-10-C corruptions.")
table(rows, widths=[0.2, 0.07, 0.12, 0.12, 0.13, 0.13, 0.11, 0.12])

# ---------------------------------------------------------------- Table D
s = rd(M_ + "stats_A01.csv"); pc = s[s.family == "per_corruption"]
rows = [["Architecture", "Corruption", "CE, scratch", "CE, pretrained", "Difference (95% CI)", "Holm-adjusted p"]]
for a in LONG:
    g = pc[pc.arch == a]
    for i, (_, r) in enumerate(g.iterrows()):
        p = r.p_t_holm
        rows.append([ARCH[a] if i == 0 else "", r.cond_id_or_group.replace("_", " "), f(r.mean_b, 3), f(r.mean_a, 3),
                     f"{r.mean_diff:+.3f} ({r.hboot_lo:+.3f} to {r.hboot_hi:+.3f})".replace("-", "\u2212"),
                     ("< 0.001" if p < 0.001 else f"{p:.3f}")])
caption("Table D.", "Per-corruption comparison", "Corruption error averaged over five severities, ten seeds; difference is pretrained minus scratch with a 95 percent hierarchical bootstrap interval; Holm correction across the 15 corruptions of each architecture.")
table(rows, widths=[0.2, 0.2, 0.12, 0.13, 0.23, 0.12])

# ---------------------------------------------------------------- Table E
adv = rd(os.path.join(REPO, "project", "results", "e10_adversarial.csv"))
rows = [["Architecture", "FGSM, scratch", "FGSM, pretrained", "PGD-20, scratch", "PGD-20, pretrained"]]
for a in LONG:
    g = adv[adv.arch == a].set_index(["regime", "attack"]).accuracy
    rows.append([ARCH[a], f(g["scratch", "fgsm"]), f(g["pretrained", "fgsm"]), f(g["scratch", "pgd20"]), f(g["pretrained", "pgd20"])])
caption("Table E.", "Adversarial reference measurement",
        "Accuracy in percent under the single-step FGSM attack [1] and the 20-step PGD attack [2] at an L-infinity budget of 8/255, on 512 test images, "
        "one checkpoint per configuration (seed 42). Neither regime was adversarially trained, so every model falls to zero under the iterative attack. "
        "This measurement was made once, at the pilot stage of the study, and supports no robustness claim; adversarial robustness is outside the scope of the paper.")
table(rows, widths=[0.28, 0.18, 0.18, 0.18, 0.18])

# ---------------------------------------------------------------- Table F
cr = rd(M_ + "A02_crossover.csv")
def cx(a, var, axis, d=2):
    r = cr[(cr.arch == a) & (cr.variant == var) & (cr.axis == axis)]
    if not len(r): return "not measured"
    r = r.iloc[0]
    if pd.isna(r.qstar_meancurve) or (r.censored_frac > 0.5):
        return "not reached"
    return f"{r.qstar_meancurve:.{d}f} ({r.ci_lo:.{d}f} to {r.ci_hi:.{d}f})"
names = [("jpeg128_pil420", "Pillow JPEG, 128 px"), ("mjpeg128", "MJPEG, 128 px"), ("webp128", "WebP, 128 px"), ("x264128", "H.264 intra, 128 px"),
         ("x265128", "H.265 intra, 128 px"), ("jpeg32_pil420", "Pillow JPEG, native 32 px"), ("mjpeg32", "MJPEG, native 32 px"),
         ("webp32", "WebP, native 32 px"), ("x26432", "H.264 intra, native 32 px"), ("x26532", "H.265 intra, native 32 px")]
rows = [["Encoder and resolution"] + [ARCH[a] for a in LONG]]
for var, lab in names:
    rows.append([lab] + [cx(a, var, "bpp", 3) for a in LONG])
caption("Table F.", "Crossover on the bit-rate axis for every encoder and resolution",
        "Bits per pixel at the encoded resolution below which scratch training is more accurate, with 95 percent hierarchical intervals. "
        "\u201cNot reached\u201d means the pretrained model is more accurate at every level the encoder produced. Five seeds, except Pillow JPEG at 128 pixels (ten).")
table(rows, widths=[0.31, 0.23, 0.23, 0.23])

# ---------------------------------------------------------------- Tables G and H (moved from the main text)
moved = open(os.path.join(HERE, "si_tables_moved.txt"), encoding="utf-8").read()
blocks = [b for b in moved.split("\n\n") if b.strip()] if "\n\n" in moved else [moved]
txt = re.sub(r"\{\+|\+\}", "", moved)
tabs = re.split(r"\n(?=TAB)", txt.strip())
for label, tb in zip(["Table G.", "Table H."], tabs):
    lines = [l for l in tb.split("\n") if l.strip()]
    title = lines[0].split("|")[2]
    widths = [float(x) for x in lines[0].split("|")[3].split(",")] if len(lines[0].split("|")) > 3 else None
    rows = [l[2:].split("|") for l in lines if l.startswith("R|")]
    note = [l[3:] for l in lines if l.startswith("TN ")]
    title = "Effect of each intervention on accuracy under compression and on clean accuracy" if label == "Table G." else title
    caption(label, title, note[0] if note else "")
    table(rows, widths=widths)

# ---------------------------------------------------------------- figures
FIGS = [("A", "sfig_ood", "Out-of-distribution detection for each source",
         "AUROC with in-distribution images as positives for CIFAR-100 (near), SVHN and DTD (far) and their average, with the maximum softmax probability and energy scores; ten seeds."),
        ("B", "sfig_exdark", "ExDark advantage against estimated sensor noise",
         "Accuracy of pretrained minus scratch models on ExDark photographs grouped by quartiles of noise estimated from each image; 95 percent hierarchical intervals over ten seeds."),
        ("C", "sfig_fourier", "Fourier-basis sensitivity by radial frequency",
         "Error rate when a single Fourier basis image of magnitude 8 is added, averaged within radial frequency bands; three seeds."),
        ("D", "sfig_single_stage", "Re-initialising single stages of MobileNetV3-Small",
         "Accuracy at JPEG quality 5 after re-initialising stage i alone and re-fine-tuning; two seeds."),
        ("E", "sfig_stitch", "Model stitching",
         "Retention under JPEG quality 5 (accuracy divided by clean accuracy) of stitched models for each cut point and donor combination; mean and standard deviation over three seed pairs."),
        ("F", "sfig_layer", "Per-layer response to compression",
         "Relative change of each layer's representation under JPEG quality 5 for pretrained and scratch models (five seeds); circles mark layers where the two differ after Holm correction across layers."),
        ("G", "sfig_reliability", "Reliability diagrams",
         "Accuracy against confidence in fifteen bins, pooled over ten seeds, for clean images, Gaussian noise at severity 3 and JPEG quality 5. Points below the diagonal are overconfident."),
        ("H", "sfig_dataeff", "Step-matched data efficiency",
         "Clean and JPEG quality 5 accuracy after training on 500, 2,250, 10,000 and 45,000 images with 2,112 optimiser steps; three seeds."),
        ("I", "sfig_cka", "Representation similarity by depth",
         "Debiased linear CKA between pretrained and scratch models and, as controls, between models of the same regime with different seeds; five seeds."),
        ("J", "sfig_transfer_extras", "Calibration on the transfer targets",
         "Mean calibration error and mean confidence on wrong predictions over the corruptions of each target; three seeds (five for the Tiny-ImageNet A to B transfer of two architectures).")]
for lab, fn, title, legend in FIGS:
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    w = 6.3 if fn not in ("sfig_exdark", "sfig_single_stage") else 4.0
    p.add_run().add_picture(os.path.join(HERE, "figs", fn + ".png"), width=Inches(w))
    p.paragraph_format.keep_with_next = True
    caption(f"Fig {lab}.", title, legend)
    doc.add_paragraph()

para("References", bold=True, size=13)
para("1. " + fmt_plos(REFS["goodfellow2015"]))
para("2. " + fmt_plos(REFS["madry2018"]))
doc.save(sys.argv[1])
print("saved", sys.argv[1])
