# Revised submission, PLOS ONE PONE-D-26-41109

Major revision of "Uncovering Photometric Bias and Calibration Degradation in ImageNet-Pretrained Lightweight Vision Models under Distribution Shifts".

## Files

| File | What it is |
|---|---|
| `1_Revised_Manuscript_original_format_HIGHLIGHTED.docx` | Revised manuscript in the format of the first submission; new or changed text highlighted in yellow |
| `2_Revised_Manuscript_original_format_CLEAN.docx` | Same, without highlighting |
| `3_Revised_Manuscript_PLOS_template_HIGHLIGHTED.docx` | Revised manuscript in the PLOS ONE layout (double spacing, line numbers, captions only, Word equations); changes highlighted |
| `4_Revised_Manuscript_PLOS_template_CLEAN.docx` | Same, without highlighting |
| `S1_File.docx` | Supporting information: Tables A to H, Figs A to J |
| `Rebuttal_PONE-D-26-41109.docx` | Point-by-point response to both reviewers |
| `Submission_form_statements.docx` | Data availability, funding, competing interests and author contributions, which PLOS ONE collects in the submission form instead of the manuscript file |
| `PLOS_figures/Fig1.tif` to `Fig16.tif` | Main figures as separate files for upload (TIFF, 300 dpi, at most 7.5 in wide) |
| `PDF_previews/` | PDF renderings of the documents above, for reading only |
| `_build_source/` | Everything needed to regenerate the documents |

## Regenerating

All manuscript text lives in `_build_source/ms.txt`. Markup: `{+ ... +}` marks new or changed text (yellow), `[@key]` is a citation from `refs.py`, and `{fig:key}`, `{tab:key}`, `{sec:key}` are cross references that are numbered automatically.

```
cd paper/revision_submission/_build_source
python make_figs.py                 # figures from project/revision/results (writes figs/)
python build.py <outdir>            # both manuscript layouts, highlighted and clean
python build_si.py <outdir>/S1_File.docx
python build_rebuttal.py <outdir>/Rebuttal.docx
python build_statements.py <outdir>/Submission_form_statements.docx
python topdf.py <outdir>/*.docx     # page counts (needs Microsoft Word on Windows)
```

`build.py` edits `src/orig.docx`, a copy of the manuscript as first submitted, so the original-format version keeps the submitted front matter and paragraph styles. The PLOS version needs `pandoc` on the path to produce Word equations. Every number in the text comes from the tables in `project/revision/results/merged/`.

## Before submission

Make the GitHub repository public, with this folder and the result tables merged into `main`, because the manuscript and the Data Availability Statement link to https://github.com/ManavSharma2707/TL-CNN.
