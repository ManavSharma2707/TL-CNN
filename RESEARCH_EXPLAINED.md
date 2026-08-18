# Photometric Distribution Bias and Calibration Degradation in ImageNet-Pretrained Lightweight Vision Models
## A Beginner-Friendly, Detailed Walkthrough of the Actual Final Research (`project/` + `paper/`)

> This document explains the **real, final** research project — the structured `project/` codebase (experiments `e0` through `e9`) and the paper draft in `paper/paper.tex`, targeted at **ICVGIP 2026** (with an upgrade path toward the journal *Pattern Recognition Letters*). This is a different, far more rigorous piece of work than the exploratory Kaggle notebook (`tl-cnn-v1 (5).ipynb`) sitting in the parent folder — that notebook was the *first draft/prototype*; everything below is the *refactored, validated, extended* version that the actual paper is built on.

---

## 1. The Big Idea, in Plain English

Lightweight CNNs (small neural networks meant to run on phones, drones, dashcams, inspection cameras — devices with limited compute) are almost always initialized with **ImageNet-pretrained weights** rather than trained from random weights ("from scratch"). This is standard practice because it's known to make training faster and more accurate, and prior research says it also makes models **more robust** to real-world image problems like noise, blur, and lighting changes.

But there's a subtlety this project chases down: that "more robust" claim is almost always based on a **single averaged number** — mean Corruption Error (mCE), averaged across 15 different types of corruption. Averaging can hide a lot. If pretraining makes a model much better on 14 corruption types but much *worse* on 1, the average still looks great — but a practitioner deploying that model in a scenario dominated by that 1 bad corruption type would be making the wrong choice.

**The core finding of this research:** that's exactly what happens. Averaged across all corruptions, ImageNet pretraining does help (~35% relative reduction in corruption error). But hidden inside that average are two specific, serious problems:

1. **A JPEG compression blind spot.** Under heavy JPEG compression, the pretrained model is *worse* than the same architecture trained from scratch — by 23 to 40 percentage points — and this holds for every architecture tested.
2. **A low-light/noise interaction blind spot.** Pretraining gives a huge advantage in pure darkness, but that advantage **completely disappears** — and even reverses slightly — the moment sensor noise (grain) is added on top of the darkness.

On top of that, the research finds that pretrained models are **more confidently wrong** under corruption than scratch models — a calibration/trustworthiness problem that gets much worse exactly where pretraining's accuracy advantage is largest.

The good news: both blind spots turn out to be **fixable with a small amount of targeted fine-tuning** (just 3 extra epochs), rather than being permanent flaws baked into the architecture.

---

## 2. Why Trust This Study? — The Experimental Design

### 2.1 Isolating one variable

The study compares exactly **two initialization regimes**, keeping absolutely everything else identical:

| Regime | Meaning |
|---|---|
| **Scratch** | Random weight initialization, trained only on the target dataset (e.g. CIFAR-10). |
| **Pretrained** | Starts from ImageNet-1k weights, then is fully fine-tuned (every weight updated, nothing frozen) on the target dataset. |

Both regimes use the **same code path, same data pipeline, same augmentation, same optimizer, same learning-rate schedule, same epoch count, same batch size, and same evaluation protocol.** Even more subtly: **both regimes normalize their input images using ImageNet's color statistics**, even the scratch model — a deliberate choice, because if you normalized them differently, any robustness difference you measured might just be an artifact of that preprocessing choice rather than a true effect of pretraining. This is the kind of careful control that makes the resulting comparisons trustworthy.

### 2.2 Three architectures, to separate "the data" from "the design"

| Architecture | Parameters (with 10-way head) | Embedding size | Design family |
|---|---|---|---|
| **MobileNetV3-Small** | 1,528,106 | 576 | Pure CNN (uses squeeze-and-excitation, a channel re-weighting mechanism) |
| **ShuffleNetV2 x0.5** | 352,042 | 1024 | Pure CNN, extremely small (~4× smaller than MobileNetV3) |
| **MobileViT-XXS** | 954,234 | 320 | Hybrid: CNN "stem" + Transformer-style global attention blocks |

Testing three architectures lets the researchers ask: is any observed effect a general property of "pretraining" itself, or is it specific to one network design? MobileViT is especially useful here because Transformer-style attention has a fundamentally different "assumption" about images than a CNN's convolutions do (CNNs assume nearby pixels matter most; attention doesn't build in that assumption).

### 2.3 What "pretrained" weights actually come from

- MobileNetV3-Small and ShuffleNetV2: standard `torchvision` ImageNet-1K checkpoints (`IMAGENET1K_V1`).
- MobileViT-XXS: loaded via the `timm` library, ImageNet-pretrained weights from HuggingFace Hub.

Every model's parameter count is **automatically checked (asserted) at build time** against the expected values in the table above — a small but important engineering safeguard that catches silent bugs if a library update changes a model's architecture underneath you.

---

## 3. Seeds — Full Detail

Randomness shows up throughout training (random weight initialization for scratch models, random data shuffling, random augmentation choices, etc.). Training a model only once can't tell you whether a result is a genuine effect or a lucky/unlucky roll of the dice, so this study repeats every core comparison across multiple **seeds** — fixed starting points for all the random number generators, which make a "random" run fully reproducible if you use the same seed again.

### 3.1 The base seed set

```
SEEDS = [42, 123, 2026]
```

These 3 seeds are used for the **core headline comparisons** in the paper (Table `master`, the main clean-accuracy/mCE/adversarial/OOD numbers) — every architecture × regime combination is trained 3 times, once per seed, and results are reported as **mean ± standard deviation** across those 3 runs.

- `42` — a well-known "arbitrary" seed used across the ML community.
- `123` — a simple sequential seed.
- `2026` — appears to reference the target publication year.

The **validation split seed is always fixed at 42**, regardless of which training seed is being used — this ensures every run trains/validates on the exact same 45,000/5,000 CIFAR-10 split, so seed-to-seed differences reflect only training randomness, not different data splits.

### 3.2 The expanded seed set (Experiment 5 — statistical power repair)

Because 3 seeds only gives limited statistical power (the ability to detect a real effect via a significance test), one specific experiment — **E5** — was designed specifically to fix this weakness by expanding to **10 seeds**:

```
SEEDS_E5 = [42, 123, 2026, 7, 1337, 2718, 31415, 8, 99, 555]
```

This was prioritized for **MobileNetV3 and ShuffleNetV2** only (MobileViT was deprioritized to manage compute budget). Note: based on the actual result files produced (`e5_raw_per_seed.csv`, `e5_statistics.csv`), only **3 of the 10 planned seeds** (42, 123, 2026) appear to have completed and been pulled back from Kaggle by the time these results were generated — so this statistical-power-repair goal is **only partially realized** in the current numbers. This is worth knowing if you look closely at the E5 result files.

### 3.3 What `seed_everything()` actually sets

A single reproducibility function seeds:
- Python's built-in `random` module
- NumPy's random generator
- PyTorch's CPU random generator
- PyTorch's CUDA (GPU) random generator
- Forces deterministic behavior in cuDNN (the low-level GPU math library), and turns on PyTorch's "deterministic algorithms" mode (with a warn-only fallback for the rare operations that don't have a deterministic GPU implementation)
- DataLoader worker processes are separately seeded (`seed_worker`) so that parallel data-loading workers don't all draw from the same random stream

### 3.4 A subtle, fixed reproducibility bug worth knowing about

An earlier version of the corruption code (in the low-light corruption function) used Python's built-in `hash()` function to derive per-image random noise. The problem: Python randomizes `hash()` output per *process* by default (via `PYTHONHASHSEED`), so the "same" corrupted image would come out slightly different between two separate runs — defeating the entire point of having a seed. This was found and fixed by switching to a `hashlib.sha256`-based deterministic random generator (`deterministic_rng`), so corruptions are now genuinely bit-for-bit reproducible across process restarts.

*(This kind of detail — a subtle reproducibility bug caught and fixed — is a good sign about the rigor of this research. It's documented explicitly in the project's own internal notes, `Context/progress.md`, rather than being hidden.)*

---

## 4. Datasets

| Dataset | Role |
|---|---|
| **CIFAR-10** | Main training/evaluation dataset. 60,000 32×32 color images, 10 classes. Split: 45,000 train / 5,000 validation / 10,000 test. |
| **CIFAR-10-C** | The standard corruption-robustness benchmark (Hendrycks & Dietterich, 2019): CIFAR-10 test images corrupted with 15 distinct corruption types (e.g. noise, blur, fog, JPEG), each at 5 severity levels. Evaluated on a subsample of 1,000 images per corruption/severity in the main study (later expanded to the **full 10,000 images** in Experiment 5, for stronger statistics). |
| **CIFAR-100 (near-OOD subset)** | 5 semantically-close-but-distinct classes (wolf→dog, rocket→airplane, tiger→cat, pickup_truck→truck, caterpillar→frog), used to test whether a model correctly signals uncertainty on unfamiliar-but-related categories. |
| **SVHN and DTD (far-OOD)** | Added in Experiment 5 as "far" out-of-distribution sets — street-view house numbers and describable textures, respectively, which are much more different from CIFAR-10 than the near-OOD CIFAR-100 subset. |
| **Tiny-ImageNet-200 / Tiny-ImageNet-C** | Used in Experiment 1 (a bigger, harder version of the same study) and Experiment 8 (as an alternative, smaller pretraining source). |
| **Custom parametric corruptions** | Three hand-built corruption functions applied directly to raw pixels, letting severity be swept continuously rather than only at 5 fixed levels: **Motion blur** (horizontal-line blur kernel, size 9), **Low light** (multiply pixel values by a brightness factor, then add Gaussian sensor noise of a chosen standard deviation), **JPEG compression** (encode/decode at a chosen quality factor). Default settings used in most tables: low-light = brightness 0.2, noise σ = 0.1; JPEG = quality factor 5 (very aggressive compression). |
| **ExDark** (Experiment 9) | A dataset of **real** (not synthetic) low-light photographs, used to sanity-check whether the low-light findings generalize beyond synthetic corruption. Evaluated on 4 overlapping classes (Boat→ship, Car→automobile, Cat→cat, Dog→dog), ~2,853 images. |
| **Real MJPEG video compression** (Experiment 9) | Real compression via `ffmpeg` (not just Python's PIL JPEG encoder), to check the JPEG deficit isn't just an artifact of one specific software encoder. |

---

## 5. Training Recipe (identical for scratch and pretrained, by design)

| Setting | Value |
|---|---|
| Epochs | 12 |
| Image resolution | 128 × 128 |
| Batch size | 256 |
| Optimizer | AdamW, weight decay 1e-4 |
| LR schedule | One-Cycle, peak learning rate 1e-3, 30% warm-up fraction |
| Precision | Mixed precision (AMP) |
| Training augmentation | Resize to 128 → RandomResizedCrop (scale 0.8–1.0) → random horizontal flip → color jitter (brightness/contrast/saturation 0.4, hue 0.1) |
| Evaluation preprocessing | Resize to 146 → center-crop to 128 |
| Normalization | ImageNet channel statistics, for **both** regimes |
| Checkpoint kept | The epoch with the best validation accuracy |
| Hardware | Single NVIDIA T4 GPU (Kaggle) |

This exact recipe is treated as a **frozen, "do-not-modify" invariant** throughout the project — every new experiment is required to reuse it rather than silently tweak it, specifically so that later results stay comparable to the original headline numbers.

---

## 6. How to Read the Key Metrics (Explained Simply)

Before diving into results, here's what the recurring metrics actually mean:

- **Top-1 / Top-5 accuracy**: standard accuracy — Top-1 is "was the single best guess correct," Top-5 is "was the correct answer among the model's top 5 guesses."
- **CE (Corruption Error)**: for one corruption type, the average *error rate* (1 − accuracy) across all 5 severity levels.
- **mCE (mean Corruption Error)**: the average CE across all 15 corruption types. **Lower is better.** An mCE of 0.25 means, on average, 1 in 4 corrupted images is misclassified.
- **relative mCE (rel-mCE)**: how much smaller the pretrained model's error is compared to the scratch model of the *same* architecture. A value of 0.64 means the pretrained model makes only about 64% as many corruption errors as its scratch counterpart (i.e., roughly 36% fewer errors).
- **ECE (Expected Calibration Error)**: measures whether a model's stated confidence matches its actual accuracy. If a model says "90% confident" and it's actually right 90% of the time in that confidence range, ECE is low (trustworthy). If a model says "90% confident" but is only right 60% of the time, ECE is high (overconfident, untrustworthy). **Lower is better; near 0 means confidence can be taken at face value.**
- **AUROC (for OOD detection)**: how well a model's confidence score can separate "familiar" images from "novel/unfamiliar" images — 1.0 is perfect separation, 0.5 is no better than a coin flip.
- **FPR95**: when you tune your novelty-detection threshold so that 95% of familiar images pass through correctly, what fraction of *unfamiliar* images incorrectly slip through too? **Lower is better.**
- **Davies-Bouldin Index**: measures how well-separated and compact different classes' clusters are in a model's internal feature space. **Lower is better** (more compact, more separated clusters).
- **CKA (Centered Kernel Alignment)**: a score (0 to 1) for how *similar* two networks' internal representations are, layer by layer. Near 1 = very similar internal computations; near 0 = very different internal computations, even if final accuracy is similar.
- **Shape-bias score**: a ratio testing whether a model relies more on object *shape* or on surface *texture* to classify — computed here as accuracy on texture-disrupting corruptions (elastic transform, pixelation) divided by accuracy on shape-disrupting corruptions (blur types). Above 1 = more shape-reliant; below 1 = more texture-reliant.
- **p-value / statistical significance**: the probability you'd see a difference this large purely by chance if there were actually no real effect. Below 0.05 is conventionally called "statistically significant" (marked `*`); below 0.01 is marked `**`; "ns" means "not significant" — the difference could plausibly be random noise.
- **Cohen's d**: a standardized measure of *how large* an effect is (not just whether it's statistically detectable) — larger absolute values mean a bigger, more practically meaningful difference between groups.

---

## 7. The Paper's Main Results, Explained One by One

### 7.1 Headline Table — Clean Accuracy, Corruption, Adversarial, and OOD

| Architecture | Regime | Clean Top-1 | mCE | rel-mCE | FGSM acc (ε=0.01) | PGD-20 acc (ε=0.01) | OOD AUROC (MSP / Energy) |
|---|---|---|---|---|---|---|---|
| MobileNetV3-Small | scratch | 80.87% ± 0.71 | 0.3417 | — | 30.2% | 3.9% | 0.724 / 0.666 |
| MobileNetV3-Small | pretrained | 93.89% ± 0.07 | 0.2259 | 0.640 | 45.2% | 3.8% | 0.804 / 0.796 |
| ShuffleNetV2 x0.5 | scratch | 62.30% ± 0.18 | 0.4566 | — | 24.4% | 0.6% | 0.630 / 0.585 |
| ShuffleNetV2 x0.5 | pretrained | 89.16% ± 0.05 | 0.3007 | 0.659 | 37.1% | 4.3% | 0.789 / 0.786 |
| MobileViT-XXS | scratch | 80.25% ± 0.46 | 0.3739 | — | 25.6% | 5.6% | 0.721 / 0.672 |
| MobileViT-XXS | pretrained | 94.86% ± 0.10 | 0.2487 | 0.625 | 54.4% | 8.6% | 0.887 / 0.886 |

**What this means, piece by piece:**

- **Clean accuracy**: pretraining improves accuracy for every architecture — by 13.02 points (MobileNetV3), 26.86 points (ShuffleNetV2), and 14.61 points (MobileViT). All statistically significant at p < 0.01. Notice ShuffleNetV2 — the smallest model — gets the *biggest* boost. This recurring pattern (smaller/weaker models benefit disproportionately from pretraining) shows up throughout the study.
- **Run-to-run stability**: the standard deviation across seeds shrinks dramatically with pretraining (e.g. MobileNetV3: 0.71 → 0.07). Pretrained runs are far more *reproducible* at this training budget — scratch training is more sensitive to the random luck of initialization.
- **mCE**: pretraining cuts corruption error by roughly 35% (relative) across all three architectures, remarkably consistently — despite a 4× range in parameter count and two different architectural families. This is a strong, robust signal. However, the significance test tells a more careful story: the mCE improvement is statistically significant for MobileNetV3 (p=0.0077) and ShuffleNetV2 (p=0.0213), but **not** for MobileViT (p=0.1294) — even though the mean improvement is similar in size. The paper is careful to attribute this to limited statistical power from only 3 seeds (MobileViT's scratch runs happened to vary more between seeds), not to claiming "no effect" for MobileViT.
- **Adversarial robustness (FGSM vs PGD-20)**: This needs careful reading. Against the weaker, one-step FGSM attack, pretrained models look much more robust (e.g. MobileViT: 25.6% → 54.4%). But against the much stronger, 20-step iterative PGD attack, **every single model — pretrained or not — collapses to near-zero accuracy** (0.6% to 8.6%, and even lower at higher attack strength). The paper explicitly says this is *expected*, not a bug: none of these models were specifically trained to resist adversarial attacks, so an undefended model should collapse under a strong iterative attack. The big FGSM improvement combined with total PGD collapse is a well-known signature meaning **FGSM robustness here reflects "smoother" local gradients, not genuine adversarial defense** — a useful distinction for a beginner to understand: passing an easy test doesn't mean you'd pass a hard one.
- **OOD detection**: pretraining clearly and significantly improves a model's ability to detect "I've never seen anything like this" on both scoring methods (MSP and Energy), for all three architectures. MobileViT-pretrained is the standout, reaching 0.887 AUROC (up from 0.721 scratch).

---

### 7.2 The Photometric Distribution Bias — the Paper's Central, Novel Finding

This is the heart of the paper. Zooming into three specific, real-world-relevant corruptions:

| Architecture | Regime | Motion Blur | Low Light | JPEG (quality 5) |
|---|---|---|---|---|
| MobileNetV3 | scratch | 74.87% | 11.85% | 69.27% |
| MobileNetV3 | pretrained | **89.19%** | 9.38% | 46.22% |
| ShuffleNetV2 | scratch | 60.81% | 11.72% | 58.33% |
| ShuffleNetV2 | pretrained | **82.94%** | 11.72% | 18.36% |
| MobileViT | scratch | 71.88% | 11.72% | 64.45% |
| MobileViT | pretrained | **89.19%** | 10.03% | 34.90% |

**Motion blur** behaves as everyone would expect: pretraining clearly helps (+14 to +22 points). Nothing surprising here.

**JPEG compression at quality 5** is where things flip: the pretrained model is **worse** than scratch, by a large margin, for every single architecture — 23.05 points worse (MobileNetV3), 39.97 points worse (ShuffleNetV2), 29.55 points worse (MobileViT). ShuffleNetV2-pretrained is the extreme case: it drops to just 18.36% (barely above random guessing among 10 classes, which would be ~10%) on heavily compressed images, even though it's a *far* more accurate model than scratch on clean images.

**Why does this happen?** The paper's explanation: ImageNet is made of clean, high-quality photographs. Networks trained on it learn early filters tuned to detect **fine, high-frequency texture detail**, rather than broad shape (this is a documented phenomenon in prior vision research). JPEG compression at quality 5 specifically destroys that fine detail, replacing it with blocky 8×8 compression artifacts. So a pretrained model's early layers are essentially "listening for" a signal that JPEG has erased — while a scratch model, having never developed that specific dependency, degrades more gracefully. This is backed up by the **shape-bias measurement**: every pretrained model scores lower (more texture-reliant: 0.943, 0.958, 0.878) than its scratch counterpart (1.058, 1.027, 1.053, more shape/texture-neutral).

**The low-light story is more subtle** — and this is presented as a genuinely nuanced finding, not a simple "pretraining is bad in the dark" claim. A detailed sweep (varying both darkness level and noise level for MobileNetV3) shows:

- **Pure dimming, no added noise**: pretraining is a *decisive win* — 63.0% vs 14.3% at moderate darkness, up to a **48.7-percentage-point lead** at one setting. ImageNet apparently spans a wide enough range of natural exposures that pretrained filters handle simple darkening well.
- **Add sensor noise on top of the darkness**: that entire advantage vanishes. At a specific noise level, the pretrained model scores between 8.5% and 10.2% at every darkness level tested — essentially at the 10% "random guessing" floor — and actually sits **1.6 to 4.9 percentage points *below*** the scratch model.

**The precise, careful conclusion the paper draws**: it is *not* true that "pretrained models are worse in low light." It is that **pretraining's low-light advantage is brittle** — it survives simple dimming alone, but collapses (and becomes a small net liability) the instant a second photometric perturbation (noise) is layered on top. Both models fail badly in that combined regime, so this is described as a fragility warning rather than a huge absolute performance gap.

---

### 7.3 Fixing Both Failure Modes with Targeted Fine-Tuning

Since both failures are hypothesized to be *learned* (a property of what the weights have seen), not *structural* (a permanent limit of the architecture), the researchers tested whether a small amount of extra, targeted training could fix them.

| Condition | Pretrained Accuracy | Scratch Accuracy |
|---|---|---|
| **Low light** (brightness 0.2, noise σ=0.1) — Original | 8.46% | 11.85% |
| + CLAHE (contrast enhancement) applied only at inference | 10.03% | 11.46% |
| + Low-light fine-tuning (3 epochs, LR 1e-4) | **64.45%** | — |
| + Both CLAHE and fine-tuning combined | 50.91% | — |
| **JPEG (quality 5)** — Original | 46.22% | 69.27% |
| + JPEG fine-tuning (3 epochs, LR 5e-5) | **78.13%** | — |

**What this means:**
- Just **3 extra epochs** of fine-tuning on low-light-corrupted training images boosts the pretrained model from 8.46% to **64.45%** — not merely recovering the original scratch baseline (11.85%), but going more than **5× beyond it**.
- Similarly, 3 epochs of JPEG-augmented fine-tuning boosts JPEG accuracy from 46.22% to **78.13%** — closing the entire 23-point deficit and *overtaking* the scratch model by nearly 9 points.
- CLAHE alone (a classic, cheap image-processing trick — no retraining needed) barely helps (+1.57 points) and is **not a substitute** for fine-tuning.
- Interestingly, **combining CLAHE with fine-tuning is actively worse** than fine-tuning alone (50.91% vs 64.45%) — the fine-tuned model has learned to correctly interpret genuinely dark pixel values, and then CLAHE hands it a differently-processed image it wasn't tuned for. This is a nice, concrete lesson: more preprocessing isn't automatically better; it can conflict with what a model has specifically learned to expect.

**Practical takeaway:** these are cheap, learnable fixes. You don't need to redo the (expensive) ImageNet pretraining — a small, targeted fine-tune on the specific corruption you expect to encounter closes the gap or does better.

---

### 7.4 Calibration Under Corruption — Pretrained Models Are More Confidently Wrong

| Architecture | Regime | ECE (Clean) | ECE (Corrupted mean, 8 combos) |
|---|---|---|---|
| MobileNetV3 | scratch | 0.0161 | 0.1172 ± 0.1139 |
| MobileNetV3 | pretrained | 0.0312 | 0.1546 ± 0.1277 |
| ShuffleNetV2 | scratch | 0.0147 | 0.0622 ± 0.0215 |
| ShuffleNetV2 | pretrained | 0.0195 | 0.1391 ± 0.1011 |
| MobileViT | scratch | 0.0101 | 0.1404 ± 0.1595 |
| MobileViT | pretrained | 0.0194 | 0.1691 ± 0.1433 |

**What this means:** Even on **clean** test data (data very similar to what it was fine-tuned on), the pretrained model is already **1.3× to 1.9× more miscalibrated** than the scratch model — despite being 13 to 27 percentage points more accurate. That's already a bit surprising: more accurate does not mean more trustworthy about its own confidence.

Under corruption, the gap widens sharply: the *extra* calibration error caused by pretraining (versus scratch, same architecture) grows by a factor of **2.5× (MobileNetV3), 16× (ShuffleNetV2), and 3.1× (MobileViT)**. This pattern isn't from one outlier corruption — across 12 architecture/corruption-category combinations tested, pretrained models were worse-calibrated in 11 of them (the lone near-exception was fog).

This is confirmed directly by looking at **confidence on wrong answers**: when the pretrained MobileNetV3 model gets a corrupted image *wrong*, it still reports being roughly **76-78% confident** it's right (across Gaussian noise, motion blur, and JPEG corruptions). The scratch model, when wrong, is only about **60-65% confident**.

**Why this matters practically:** imagine a real system that uses a confidence threshold to decide "trust the model's answer" versus "flag for human review" or "fall back to a slower, more careful model." If that threshold is tuned using clean validation data (very common in practice), it will let through far more confidently-wrong predictions from the pretrained model once it meets real-world corrupted images in the field — meaning **part of the pretrained model's accuracy advantage is effectively purchased with confidence it hasn't actually earned.**

---

### 7.5 Why Does Pretraining Help At All? (Representation-Level Analysis)

Having established where pretraining fails, the paper also investigates *why* it helps everywhere else, using three angles:

**(a) Data efficiency.** Training MobileNetV3 on smaller and smaller fractions of CIFAR-10 (using a shorter, 8-epoch budget):

| Training images used | Scratch | Pretrained |
|---|---|---|
| 2,250 (5%) | 10.00% (= random guessing) | **75.32%** |
| 4,500 (10%) | 10.00% | 84.98% |
| 9,000 (20%) | 10.00% | 89.92% |
| 18,000 (40%) | 38.96% | 91.96% |
| 31,500 (70%) | 74.68% | 93.30% |
| 45,000 (100%, full dataset) | 78.54% | 94.10% |

The scratch model is completely stuck at chance-level accuracy until it's given at least 18,000 images — it simply cannot bootstrap useful features from a small amount of data alone. The pretrained model reaches **75.32% using just 2,250 images (5% of the data)** — already within about 3 points of what the scratch model achieves using the *entire* 45,000-image dataset. This is arguably the single strongest, most practically useful finding in the whole study, and it's completely independent of any robustness claim: **if you have limited labeled data, pretraining isn't just nice-to-have — it's close to mandatory.**

**(b) Linear probing** (freeze all the pretrained weights, train *only* a new final layer on top): frozen ImageNet features alone already reach **72.8-74.9%** accuracy on CIFAR-10 — remarkably close to what a scratch model achieves after *fully* training every weight (62-81%). Frozen random (untrained) weights, by contrast, only reach 18-25% — barely better than random guessing. This shows just how much genuinely useful, transferable structure is already baked into ImageNet features before any adaptation happens at all.

**(c) CKA layer-by-layer similarity.** Comparing a scratch-trained model against its pretrained-then-fine-tuned counterpart (same architecture), layer by layer: mean similarity is very low throughout — 0.076 (MobileNetV3, 52 layers), 0.096 (ShuffleNetV2, 56 layers), 0.096 (MobileViT, 35 layers). This means the two training regimes **never converge to similar internal representations at any depth** — they're solving the same classification task using genuinely different internal "machinery," not just superficially different weights.

**(d) Feature-space clustering (Davies-Bouldin index on t-SNE projections).** In a 2D visualization of the learned features, pretrained models generally form tighter, better-separated class clusters than scratch models (e.g. 0.849 vs 1.387 for MobileNetV3). Interestingly, this pattern is **not** consistent when measured on the *raw*, high-dimensional (not projected-to-2D) embeddings — for MobileNetV3 specifically, pretraining actually makes the raw-embedding clustering score *worse* (2.361 vs 1.531). The paper honestly reports this inconsistency rather than only showing the result that supports its narrative — a mark of good scientific practice.

**(e) A caveat — degradation slopes.** Fitting a line to "accuracy vs. corruption severity" for each model: pretrained models degrade at *least as fast* as scratch models as severity increases (and on ShuffleNetV2, more than twice as fast — slope -0.0595 vs -0.0274). So pretraining's advantage comes entirely from **starting from a much higher accuracy**, not from a gentler decline — which matters especially at the highest severities, where the two curves tend to converge.

---

### 7.6 A Surprising Result the Paper Reports Honestly (Not Hidden)

There's a popular idea in deep learning that models sitting in "flatter" regions of their loss landscape (where small nudges to the weights don't change the loss much) tend to generalize and hold up better under distribution shift. The researchers tested this directly using filter-normalized loss landscape visualization and a bounded "sharpness" score.

**Result: exactly the opposite.** Pretrained models — which we already know are the *more* robust ones — actually sit in **sharper**, not flatter, regions (sharpness scores 6.86–8.78 for pretrained vs 4.16–4.94 for scratch). The measured correlation between sharpness and mCE across all 6 model variants is **r = −0.891** — a strong negative correlation, meaning sharper models had *lower* (better) corruption error in this study.

The paper explicitly does **not** claim this refutes the flat-minima hypothesis in general — it notes that this kind of sharpness measurement is known to be sensitive to exactly which random directions you sample and which evaluation batch you use, so the absolute numbers aren't directly comparable across different studies. It's reported specifically **because** it contradicted the researchers' own initial expectation, and they judged that omitting an inconvenient result would be worse science than reporting it with appropriate caveats.

---

## 8. Beyond the Paper: The Extended Experiment Suite (E0–E9)

The `paper/paper.tex` draft covers the core story above, largely built on the outputs of Experiment 0 (baseline). But the `project/` codebase contains a much larger suite of experiments (E1 through E9), clearly built to strengthen the paper for a harder journal review (targeting *Pattern Recognition Letters*). Here's what each one investigates and what it found:

### E0 — Baseline
Trains all 6 architecture×regime combinations under the frozen recipe (this produces the headline numbers used throughout the paper, e.g. Table 1 above). Also includes a **"Phase 0 Reproduction Gate"** — an automated check that re-ran the training from scratch and verified the resulting numbers matched the original targets within a small tolerance (all 4 checks passed, e.g. clean scratch accuracy target 80.87% ± 0.3 tolerance, measured 80.877% — pass). This is a form of the study literally validating its own reproducibility before building further experiments on top.

### E1 — Does it hold up on a bigger, harder dataset? (Tiny-ImageNet)
Repeats the same scratch-vs-pretrained comparison on **Tiny-ImageNet-200** (a larger, 200-class, higher-resolution dataset) instead of just CIFAR-10, to answer the natural objection "maybe this is just a CIFAR-10 quirk." Sample results (seed 42): MobileNetV3 clean accuracy 38.68% (scratch) → 60.09% (pretrained); mCE 0.838 → 0.693. The general direction of the finding holds. One honestly-documented limitation: Tiny-ImageNet's 200 classes overlap with ImageNet's 1000 classes (since Tiny-ImageNet is literally built from a subset of ImageNet), which likely biases the comparison somewhat in favor of the pretrained model — the researchers note they didn't have time to build a fully class-disjoint control for this.

### E2 — Testing the "high-frequency texture" explanation directly
This experiment doesn't train anything new — it re-examines the 6 existing baseline models through the lens of frequency analysis, specifically to check (before spending more compute) whether the "pretrained models rely on high-frequency texture info" explanation actually holds up:
- **Band-pass filtering sweep**: filtering out different frequency ranges and re-measuring accuracy. Found that at very heavy low-pass filtering (removing most fine detail, keeping only coarse structure), pretrained models can actually score *lower* than scratch models — directly consistent with the "pretrained models depend on fine detail" theory.
- **JPEG quality crossover point**: found the exact JPEG quality level where pretrained accuracy first exceeds scratch accuracy again — roughly quality 8 for MobileNetV3, quality 17 for ShuffleNetV2, quality 12 for MobileViT. Below these thresholds, pretraining is a liability; above them, it's an advantage.
- **Decision-point check**: confirmed for all three architectures that pretrained models' accuracy drops faster than scratch models' as more high-frequency information is filtered out — the core mechanism claim held up under direct testing, giving the researchers confidence to proceed with the rest of the study.

### E3 — Validating the Shape-Bias Proxy Against the "Real" Measurement
The main paper's shape-bias score (texture-disrupting accuracy ÷ shape-disrupting accuracy) is a cheap proxy, not the gold-standard measurement from prior vision research (which requires generating "cue-conflict" images — e.g. a cat's shape rendered with an elephant's texture — via neural style transfer). This experiment ran the real, more expensive measurement to check whether the cheap proxy actually agrees with it.

**Result: it does not agree well** — the correlation between the proxy and the real measurement was actually **negative** (Pearson r = −0.76), and the proxy failed its own validation threshold (it needed r > 0.8 to be considered validated). More strikingly, the *real* shape-bias measurement's ranking is the **opposite** of the proxy's ranking: the proxy said pretrained models are more texture-reliant, but the real cue-conflict measurement says pretrained models are actually *more shape-reliant*. This is an important, honestly-reported negative result — it means the earlier "texture bias explains everything" story from the main paper needs to be treated as a plausible but *not definitively confirmed* mechanism, since the more rigorous measurement doesn't clearly support it in the same direction.

### E4 — Comparing Against Established "State of the Art" Robustness Techniques
A reviewer might reasonably ask: "how does simply using ImageNet pretraining compare against dedicated robustness-boosting training techniques?" This experiment trains models under 4 conditions: scratch+AugMix, pretrained+AugMix, pretrained+PixMix, and pretrained+photometric-augmentation (a custom augmentation that randomly applies JPEG compression and brightness/noise changes during training).

Key result: **pretrained + photometric augmentation essentially eliminates the JPEG deficit** (MobileNetV3 JPEG accuracy jumps from the baseline pretrained's 46.04% to **84.28%** — even beating the scratch baseline handily — while also substantially improving calibration, ECE dropping from roughly 0.15 down to 0.038). AugMix and PixMix (general-purpose robustness techniques not specifically targeting JPEG/lighting) help somewhat with overall mCE but don't fix the JPEG deficit nearly as well as directly training on the relevant corruption.

### E5 — Strengthening the Statistics
Expands seeds (to a partial 3-of-planned-10, as noted in Section 3.2), expands CIFAR-10-C evaluation from the 1,000-image subsample to the **full 10,000-image test set** across all 15 corruptions, and expands OOD evaluation from 50 images to 2,000+ images including a "far-OOD" comparison (SVHN, DTD) in addition to the original near-OOD CIFAR-100 subset. Also runs a fuller statistical battery per comparison: paired t-test, Wilcoxon signed-rank test, Cohen's d with bootstrap confidence intervals, and Holm-Bonferroni correction (a standard adjustment that makes significance tests stricter when you're running many of them at once, to avoid false positives from multiple comparisons). Far-OOD detection (SVHN/DTD) came out very strong for pretrained models (AUROC around 0.94–0.98), even better than near-OOD detection — makes sense, since SVHN and DTD are much more visually distinct from CIFAR-10 than the CIFAR-100 near-OOD subset is.

### E6 — Pinpointing *Where Inside the Network* the JPEG Weakness Lives
This is a mechanistic, "which layers matter" investigation, done only on MobileNetV3 (seed 42):
- **Re-initializing the first k layers** (replacing them with fresh random weights, then fine-tuning): recovering JPEG accuracy from 46.04% up to a peak of **78.52%** around k=5 layers re-initialized — nearly matching the full JPEG-fine-tuning result from Section 7.3, but by *discarding* the affected early layers rather than retraining them on JPEG data.
- **Freezing the first k layers** during fine-tuning: has almost no effect either way (stays around 43-48% no matter how many layers are frozen).
- **Per-layer CKA** comparing a JPEG-fine-tuned model against the original: most of the 52 convolutional layers stay almost identical (CKA near 1.0), but two specific layers change dramatically — one squeeze-excitation layer's representation is essentially **completely rewritten** (CKA of 0.0000064, i.e. almost total change) by JPEG fine-tuning.

**What this tells us:** the JPEG vulnerability isn't spread evenly throughout the whole network — it's concentrated in a specific, identifiable set of early-to-mid layers (particularly certain squeeze-and-excitation components), which is a much more precise, mechanistic finding than just "the model is worse at JPEG."

### E7 — Can the Calibration Gap Be Fixed With Standard Techniques?
Tests whether the pretrained-vs-scratch calibration gap (Section 7.4) survives standard calibration-fixing techniques: temperature scaling (a simple post-hoc rescaling of confidence, fit either on clean validation data — the realistic scenario — or "oracle" fit directly on the corrupted data, an upper-bound best case), Monte Carlo dropout (20 randomized forward passes averaged), and deep ensembles (averaging predictions across the 3 differently-seeded models).

**Verdict, precisely stated**: the calibration gap essentially **disappears on clean data** once you apply temperature scaling (as expected/predicted by prior calibration research). But under most corruptions — especially Gaussian noise and JPEG compression — the gap **survives** even after applying temperature scaling fit on clean data. Fog and mild motion blur are exceptions where the gap doesn't clearly survive. This refines the paper's calibration story: standard, cheap calibration fixes help but do **not** fully solve the problem under the exact corruption conditions where it matters most.

### E8 — Can the Bias Be Prevented at the Source, Rather Than Patched Afterward?
This is described internally as the most interesting lever for a stronger publication. Instead of fixing the JPEG/low-light weaknesses *after* pretraining (as in Section 7.3), this experiment asks: what if the pretraining data itself already included compressed and low-light images, so the "blind spot" never gets baked in to begin with? It pretrains MobileNetV3 from scratch on **Tiny-ImageNet-200** (a smaller, more controllable pretraining source than full ImageNet) under two conditions — standard augmentation, versus standard augmentation *plus* random JPEG-quality and brightness/noise augmentation during pretraining — then transfers both to CIFAR-10 using the normal recipe.

**Key results (comparing four different pretraining "sources"):**

| Pretraining Source | Clean Accuracy | JPEG (q5) Accuracy | Data Efficiency @ 2,250 images |
|---|---|---|---|
| Random init (no pretraining) | 80.9% | 66.6% | 10.1% |
| Standard ImageNet pretraining | 94.0% | 48.8% | 77.9% |
| Standard Tiny-ImageNet pretraining | 87.7% | 62.5% | 63.4% |
| **Tiny-ImageNet + photometric augmentation** | 85.0% | **66.8%** | 55.3% |

**What this means:** pretraining with photometric augmentation (the last row) **fully closes the JPEG deficit** — its JPEG accuracy (66.8%) actually slightly *exceeds* even the random-init baseline (66.6%), and is much better than standard ImageNet pretraining's 48.8%. It also substantially improves calibration under corruption. **But this comes at a real cost**: clean accuracy (85.0%) and data efficiency (55.3% at 2,250 images) both fall noticeably short of what full ImageNet pretraining achieves (94.0% / 77.9%). The "standard Tiny-ImageNet" control row is important here too — it proves this isn't simply about using a *smaller* pretraining dataset (that alone gives some but not most of the JPEG-robustness benefit); the *photometric diversity* specifically is what closes the gap. **Bottom line: prevention at the source works, but it's a genuine trade-off, not a free upgrade** — you give up some clean-data performance and data-efficiency to gain the robustness.

### E9 — Sanity-Checking Everything Against Real (Not Synthetic) Data
All of the corruptions used elsewhere in the study (low-light, JPEG, etc.) are synthetically generated. This experiment checks whether the findings hold up on genuinely real photographs and real compression:
- **ExDark** (real low-light photographs, 4 overlapping classes): here, pretrained models actually **win** over scratch models (e.g. MobileNetV3: 52.4% vs 39.9%) — the opposite direction from the synthetic low-light-plus-noise "sign-flip" finding in Section 7.2. This makes sense: real low-light photos don't necessarily combine darkness with the specific *added Gaussian sensor noise* pattern that caused the synthetic reversal — so the fragility described in Section 7.2 is specifically about that noise-plus-darkness combination, not "low light" in general.
- **Real MJPEG video compression** (via `ffmpeg`) versus the synthetic PIL-based JPEG quality-5 corruption used elsewhere: real compression turns out to be milder overall (higher accuracy for everyone), but importantly, the **pretrained-worse-than-scratch pattern still holds** under real compression too (e.g. ShuffleNetV2: pretrained 33.4% vs scratch 57.0% under real MJPEG) — confirming the JPEG deficit is a genuine effect, not just an artifact of one particular Python JPEG-encoding library.

---

## 9. Under-the-Hood Engineering Notes (Why This Study Is More Trustworthy Than a Typical Notebook)

A few details from the project's internal documentation are worth knowing because they explain *why* these numbers can be trusted more than a quick one-off script:

- **The whole pipeline was refactored** from an original single Jupyter notebook (all logic inline in cells — hard to test, easy to silently break) into a proper Python package (`src/`, `experiments/`) with unit tests, explicit configuration files, and checkpointing that survives Kaggle's ~9-hour session limits.
- **Several real bugs were found and fixed during this refactor**, and are documented rather than swept under the rug — for example:
  - The CKA similarity calculation was originally implemented with the wrong matrix orientation, which would have produced meaningless similarity scores (it returned ~0.87 similarity even for two totally unrelated random matrices, when it should have returned close to 0). This was caught and fixed before being relied on for the "representations never converge" finding.
  - The training resume logic originally had no safety check — resuming training with a different epoch count would silently corrupt the learning-rate schedule. A hard error was added to prevent this from happening unnoticed.
  - Result-saving code for one experiment originally overwrote its output file on every write, meaning only the *last* of several results would survive — fixed by merging/upserting results instead of overwriting.
- **A set of "hard invariants" were established and enforced** throughout the project (e.g., "only weight initialization may vary between the two regimes," "raw per-seed values must always be saved, not just averages," "results that contradict the paper's hypothesis must always be reported prominently") — these read like a self-imposed checklist against the common failure modes of ML research (p-hacking, cherry-picking, hidden preprocessing differences).

---

## 10. The Paper's Bottom-Line Recommendation

Putting it all together, the paper's discussion section gives a **conditional recommendation**, not a blanket "always use pretraining" or "never use pretraining" answer:

- **If labeled data is scarce**: pretraining is close to mandatory — the 2,250-vs-45,000-image data efficiency gap (Section 7.5a) is too large for any other trick to realistically close.
- **If the deployment environment is well-lit and the image pipeline is lossless or only lightly compressed**: pretraining is also the clear winner on robustness (~35% relative error reduction).
- **If the pipeline compresses images aggressively (e.g. low-bandwidth video)**: the recommendation flips — *unless* the practitioner is willing to spend a cheap, 3-epoch fine-tune on compressed data, which is enough to overtake the scratch baseline outright.
- **If the deployed system uses model confidence to make decisions** (e.g., "defer to a human if uncertain," "trigger a re-capture," "fall back to a slower, more careful model"): be aware that pretraining's accuracy advantage is partly paid for with excess, unearned confidence under corruption — a confidence threshold tuned on clean data will let through more confidently-wrong predictions from the pretrained model than from the scratch model.

One additional architecture-specific note: MobileViT trained from scratch actually performs *worse* on corruption robustness (mCE 0.374) than pretrained MobileNetV3 (mCE 0.226), even though MobileViT's Transformer-based attention blocks have theoretically "weaker" built-in convolutional assumptions. This suggests **what data the weights have seen matters more than what the architecture assumes** — pretrained MobileViT, however, ends up being the single best model overall on clean accuracy, OOD detection, and feature clustering, so this isn't a knock against the hybrid architecture itself — it just has more to gain from (and lose without) pretraining than the pure CNNs do.

---

## 11. Limitations the Paper Itself Acknowledges

Reported honestly in the paper's own "Limitations and Future Work" section:

- **Scale**: everything is at CIFAR-10 scale (32×32-native images, trained at 128×128) rather than full ImageNet scale (224×224), due to a single-GPU, under-5-hour compute budget. Whether the JPEG deficit persists at larger scale is untested by this study alone (though Experiment 1's Tiny-ImageNet results are a partial check in this direction).
- **Adversarial evaluation**: only FGSM and PGD-20 were run; the stronger, more comprehensive AutoAttack suite was skipped (30-60 minutes per model — too expensive for this budget). Since PGD-20 already drives everything to near-zero, the researchers don't expect the qualitative conclusion to change, but they flag this as the natural next experiment given more compute.
- **Loss landscape geometry is explicitly labeled exploratory**, not a confirmed refutation of the flat-minima hypothesis (see Section 7.6) — the measurement technique is known to be sensitive to methodology choices.
- **The shape-bias proxy is a cheap correlate, not the real measurement** — and Experiment 3's direct validation found it does **not** reliably agree with the real cue-conflict measurement (see Section 8, "E3"). The paper's texture-bias mechanistic story should be read as a plausible hypothesis, further tested but not fully confirmed by the more rigorous check.
- **Seed count**: 3 seeds detects the large clean-accuracy effect decisively, but gives limited power for smaller effects — most notably, MobileViT's mCE improvement came back statistically non-significant despite a similarly-sized average effect to the other two architectures, which the paper attributes to limited statistical power rather than to a real absence of effect.
- **OOD evaluation in the main paper used only 50 near-OOD images** (later meaningfully expanded to 2,000+ in Experiment 5, including far-OOD sets).

---

## 12. Where Everything Lives (File Map)

| Location | What's in it |
|---|---|
| `paper/paper.tex`, `paper/paper.pdf`, `paper/paper.docx` | The actual paper draft (ICVGIP2026 template), containing the abstract, all headline tables, and the writing summarized above. |
| `project/configs/*.yaml` | Exact hyperparameters/seeds/settings for each experiment (`base.yaml` is the frozen core recipe; `e1_*.yaml` through `e9_*.yaml` configure each extended experiment). |
| `project/experiments/e0_baseline.py` … `e9_realdata.py` | The actual experiment scripts. |
| `project/src/` | The reusable engineering core: model building (`models/`), data loading and corruption functions (`data/`), training loop (`train/`), evaluation metrics (`eval/`), and statistical tests (`stats/`). |
| `project/results/*.csv` | Every raw numeric result referenced in this document — ground truth, one row per configuration tested. |
| `project/notebooks/*.ipynb` | Thin Kaggle-execution notebooks — no experiment logic lives here, just calls out to the scripts in `experiments/`. |
| `project/kaggle_orch/` | Infrastructure for distributing experiment runs across multiple Kaggle accounts (to work around per-account weekly GPU-hour quotas) and pulling results back into `project/results/`. |
| `Context/arcitecture.md`, `Context/progress.md`, `Context/Claude.md` | Internal design notes, decision log, and bug-fix history for the project. |

---

*This document was generated as a detailed, beginner-oriented explanation of the actual final research project (the `project/` engineering pipeline and the `paper/paper.tex` draft), superseding an earlier, incorrect version of this file that was based on the preliminary exploratory notebook instead.*
