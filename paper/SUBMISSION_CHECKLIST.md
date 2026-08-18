# ICVGIP 2026 Submission Checklist

**Title:** Photometric Distribution Bias and Calibration Degradation in ImageNet-Pretrained Lightweight Vision Models: A Controlled Three-Architecture, Three-Seed Study on CIFAR-10-C

**Files in this folder**

| File | What it is |
|---|---|
| `paper.tex` | Source, ACM `acmart` `[sigconf, review=true]`, per the supplied ICVGIP template |
| `refs.bib` | 31 BibTeX entries |
| `paper.pdf` | Compiled submission PDF, 9 pages (8 body + 1 references) |
| `paper.docx` | Word conversion for editing and review |
| `figs/` | The three figures used in the paper |
| `numeric.csl` | Citation style used only for the Word conversion |

**To rebuild:** `tectonic -X compile paper.tex` (or upload to Overleaf and compile with pdfLaTeX, `acmart` is preinstalled there).
**To regenerate Word:** `pandoc paper.tex -o paper.docx --bibliography=refs.bib --citeproc --csl=numeric.csl --resource-path=.`

---

## 1. Page limit

- **Requirement (from icvgip.in/2026):** "The main manuscript is limited to 8 pages, including text, figures, and tables." "References may extend beyond the 8-page limit."
- **Status: COMPLIANT.** Body (Sections 1 to 7, all figures, all tables) ends on **page 8**. Page 9 contains **only** the references. Verified programmatically: page 9 contains zero body characters before the `REFERENCES` heading.
- Abstract is 241 words (target 200 to 250). Conclusion is 198 words (target 150 to 200).

## 2. Template compliance

- Uses `\documentclass[sigconf, review=true]{acmart}` exactly as the supplied template specifies, with the `review=true` option retained (this is what produces the line numbers in the margins).
- Bibliography style `ACM-Reference-Format` via BibTeX, as in the template.
- `\acmConference`, `\acmYear`, `\copyrightyear`, `\setcopyright{rightsretained}` carried over from the template unchanged.
- **Two actions left for you:**
  1. Replace `Submission Id XYZW` and the three `XYZ` affiliation fields with your actual OpenReview submission ID once you have it.
  2. The CCS concept block is currently three plain `\ccsdesc` lines. Regenerate the full `CCSXML` block at http://dl.acm.org/ccs.cfm and paste it in before camera-ready. I did not invent concept ID numbers.

## 3. Double-blind anonymisation

- **Status: COMPLIANT.** No author names, no institution names, no acknowledgements section, no funding statement.
- No repository URL, no dataset-host URL, no Kaggle or GitHub reference anywhere in the text.
- Supplementary material is referred to generically ("available in the supplementary material") with no link.
- The only URL in the file is inside a LaTeX comment (`% http://dl.acm.org/ccs.cfm`), which does not render and is not identifying.
- Self-citations: none present, so no anonymisation issue there.

## 4. References

- **31 entries. Every entry is cited at least once in the body; every in-text citation resolves to an entry. Verified programmatically, zero orphans in either direction.**
- **All 20 papers from your literature review document are cited**, each in the Related Work subsection matching its section tag:

| # | Citation key | From lit review section |
|---|---|---|
| 1 | Hendrycks, Lee, Mazeika 2019 | Aggregate Robustness |
| 2 | Salman et al. 2020 | Adversarial Transfer |
| 3 | Vishniakov, Shen, Liu 2024 | Aggregate Robustness |
| 4 | Hendrycks & Dietterich 2019 | Corruption Benchmarks |
| 5 | Hendrycks et al. 2020 (AugMix) | Corruption Benchmarks |
| 6 | Guo et al. 2017 | Calibration |
| 7 | Ovadia et al. 2019 | Calibration |
| 8 | Hendrycks & Gimpel 2017 (MSP) | OOD Detection |
| 9 | Liu et al. 2020 (Energy) | OOD Detection |
| 10 | Mehta & Rastegari 2022 (MobileViT) | Lightweight Architectures |
| 11 | Alsaaran & Soudani 2025 | Lightweight Architectures |
| 12 | Zhang, Ding, Liu 2025 | Lightweight Architectures |
| 13 | Kornblith, Norouzi, Lee, Hinton 2019 (CKA) | Representation Analysis |
| 14 | Kornblith, Shlens, Le 2019 | Representation Analysis |
| 15 | Geirhos et al. 2019 | Shape-Texture Bias |
| 16 | Hermann, Chen, Kornblith 2020 | Shape-Texture Bias |
| 17 | Ehrlich et al. 2021 | Photometric Robustness |
| 18 | Zhou et al. 2024 (Spike-RetinexFormer) | Photometric Robustness |
| 19 | Li et al. 2024 (FoCo) | Photometric Robustness |
| 20 | Li, Xu, Taylor, Studer, Goldstein 2018 | Loss Landscape |

- **Explicit differentiation sentences** written for the two closest-overlapping papers, Alsaaran & Soudani and Zhang, Ding & Liu, in Section 2.4, plus a third for Hendrycks, Lee & Mazeika in Section 2.1.

### 11 references I added (flagged, as requested)

These are not in your literature review document. I added them because the paper cites the corresponding dataset, architecture, attack or metric by name and would otherwise have uncited claims. All are standard, real, well-known publications:

Howard et al. 2019 (MobileNetV3), Ma et al. 2018 (ShuffleNetV2), Deng et al. 2009 (ImageNet), Krizhevsky 2009 (CIFAR-10), Goodfellow et al. 2015 (FGSM), Madry et al. 2018 (PGD), Davies & Bouldin 1979 (DB index), Loshchilov & Hutter 2019 (AdamW), Smith & Topin 2019 (one-cycle schedule), Croce & Hein 2020 (AutoAttack, cited in Limitations), Pizer et al. 1987 (CLAHE).

**One thing for you to verify before submission:** your literature review document gives Zhou et al. (Spike-RetinexFormer) as NeurIPS **2024** and Li et al. (FoCo) as CVPR **2024**, but the links you supplied point to NeurIPS/CVPR **2025** virtual pages. I used the years as written in your citation lines. Please confirm which is correct.

## 5. Number provenance

**Every number in the paper was checked programmatically against its source file. 140 checks, zero mismatches.**

| Paper element | Source file |
|---|---|
| Table 1 parameter counts, embedding dims | Kaggle log lines 38 to 59, 408 to 413 |
| Table 2 clean acc, std, top-5, mCE, rel-mCE, FGSM, PGD-20, AUROC | `master_results_all_metrics.csv`, `cifar10c_mce.json`, `fgsm_pgd_results.json`, `ood_metrics.json` |
| Table 2 significance markers | `significance_tests.json` |
| Table 3 motion blur / low light / JPEG | `original_corruption_results.json` |
| Table 4 recovery ablation | `lowlight_ablation.json`, `jpeg_ablation.json` |
| Table 5 ECE clean, per-category, corrupted mean and sd | `ece_results.json` |
| Figure 1 heatmap cell values quoted in text | `figures/fig06_lowlight_anomaly_heatmap.jpg` |
| Data efficiency numbers | `data_efficiency.json` |
| Linear probe, gaps | `linear_probe.json` |
| CKA means and layer counts | `cka_results.json` |
| Davies-Bouldin raw and 2D | `davies_bouldin.json`; UMAP value from log line 421 to 422 |
| Shape-bias proxy scores | `shape_bias_scores.json` |
| Degradation slopes | `degradation_slopes.json` |
| Sharpness values, sharpness-mCE correlation of $-0.891$ | `loss_landscape_sharpness.json`, log line 633 |
| Wrong-prediction confidences | `overconfidence.json` |
| Training recipe, seeds, resolution, batch size, epochs | notebook cells 6, 12, 27 |

### Three judgement calls you should know about

1. **JPEG fine-tuning is written as 78.13%.** The source value is exactly `0.78125`. Your log printed `78.12%` because Python's formatter rounds half to even. I used the conventional round-half-up. Change to 78.12 if you prefer matching the log verbatim.

2. **Low-light accuracy appears with two different values in your own data**, and the paper uses each in the right place. `original_corruption_results.json` (brightness **0.3**, noise 0.1) gives pretrained 9.38%, and that value is in Table 3. `lowlight_ablation.json` (brightness **0.2**, noise 0.1) gives 8.46%, and that value is in Table 4 and the abstract. The paper states the brightness setting explicitly in both captions so the two are not confusable. The heatmap shows slightly different values again because `apply_low_light_corruption` resamples Gaussian noise on every call and is never re-seeded; this is stated as a limitation.

3. **The scratch linear probe is a frozen *randomly initialised* backbone, not the trained scratch model.** The notebook's `linear_probe()` builds a fresh model, so the 24.58 / 18.44 / 23.08 percent figures measure random-feature quality. The paper says "frozen random features" rather than "the scratch model", which is what the code actually does.

## 6. Corrections made to the brief you gave me

Both are cases where your instructions did not match what the data shows. I followed the data.

1. **You wrote:** "pretrained models are somewhat better calibrated than scratch models on clean data."
   **`ece_results.json` shows the opposite** in all three architectures: scratch clean ECE is 0.0161 / 0.0147 / 0.0101 against pretrained 0.0312 / 0.0195 / 0.0194. The paper reports pretrained as *worse* calibrated on clean data, with the penalty then widening by a factor of 2.5 to 16 under corruption. This is still a clean trade-off finding, and it is defensible under review.

2. **You wrote:** low-light accuracy is "around 8 to 9 percent for pretrained versus around 12 percent for scratch", framed as pretrained being worse in low light.
   **The heatmap shows this holds only when sensor noise is present.** Under pure dimming the pretrained model is ahead by up to **48.7 points** (63.0% vs 14.3% at brightness 0.1). The deficit appears only in the noisy columns and is 1.6 to 4.9 points, with both models near the 10% chance floor. You approved the two-regime framing. The paper leads the photometric finding with JPEG, where the deficit is large (23 to 40 points) and consistent across all three architectures, and presents low light as a brittleness result.

## 7. Honest reporting of negative and null results

- MobileViT mCE improvement reported as **non-significant** ($p = 0.1294$, marked `ns` in Table 2 and discussed in both Results 4.1 and Limitations), not worded around.
- Noted that the per-seed significance tests use a **five-corruption subset**, so they do not test exactly the 15-corruption mCE in Table 2.
- Loss-landscape sharpness correlates with mCE at $-0.891$, the **opposite sign to the flat-minima hypothesis**. Reported, labelled exploratory, with the reason given.
- Davies-Bouldin on **raw** embeddings favours scratch for MobileNetV3 (1.531 vs 2.361) while the t-SNE projection favours pretrained. Both reported; the inconsistency is stated rather than hidden.
- Pretrained models **degrade faster** per severity step than scratch models on all three architectures. Reported as a caveat to the robustness claim.
- Near-zero PGD-20 accuracy explicitly explained as expected for undefended models, not an error.
- OOD evaluation's 50-image sample size and the resulting coarseness of FPR95 stated in both Results and Limitations.

## 8. Writing constraints

Verified programmatically over the full source:

- Em dashes: **0** (`---`, U+2014, U+2013 all absent).
- Arrows (`->` or U+2192): **0**.
- Banned transition and hedging phrases ("Moreover", "Furthermore", "Additionally", "Notably,", "Importantly", "It is worth noting", "it can be observed", "it is interesting to note", "one might argue", "In conclusion"): **0 occurrences**.
- Sentence lengths vary throughout; no templated paragraph openings; all prose written from the underlying numbers rather than paraphrased from the literature review document.

## 9. Figures and tables

**3 figures** (down from a planned 6, to hold the 8-page limit), each referenced in the body by number, each with a caption stating what is shown, what the axes are, and what to notice:

- Figure 1 (page 5, full width): low-light severity heatmap.
- Figure 2 (page 7, full width): unified photometric bias and recovery ablation.
- Figure 3 (page 8, single column): data efficiency curve.

**5 tables**, all referenced by number: architectures (T1), master results (T2), photometric per-corruption (T3), recovery ablation (T4), ECE (T5).

**Figures cut for space**, all noted in the paper as supplementary: ECE-by-corruption-type bar chart (its data is in Table 5 in more precise form), linear probing bars (numbers are in the text), reliability diagrams, radar chart, CKA curves, loss landscape slices, Grad-CAM, t-SNE and UMAP grids, per-class accuracy, adversarial curves.

## 10. Equations

Five numbered equations, each followed immediately by a plain-language explanation: mCE (Eq. 1), relative mCE (Eq. 2), ECE (Eq. 3), shape-bias proxy (Eq. 4), Davies-Bouldin index (Eq. 5).

## 11. Assumptions I made

1. **No appendix in the main PDF.** ICVGIP states supplementary material "will not appear directly in the proceedings and can only be accessed via the public repository link", so I did not add an appendix after the references. If you learn that an in-PDF appendix is permitted, the cut figures can be moved back in.
2. **CFP details** were read from icvgip.in/2026 on the date of writing. The page limit, the reference exemption, the anonymisation rule and the OpenReview portal are quoted verbatim in Section 1 above. The LaTeX template in your `format/` folder is named `icvgip2025-latex-template` but its `.tex` declares ICVGIP2026 and December 21-25 2026, so I treated it as the current template.
3. **Word citation numbering** is generated independently by pandoc and may not match the PDF's numbering entry for entry, although both sort alphabetically by author. The PDF is the authoritative artefact.
