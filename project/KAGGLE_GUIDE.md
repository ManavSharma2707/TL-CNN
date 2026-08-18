# KAGGLE_GUIDE.md

Which notebook to run in which order, what to attach, expected runtime, and how to
chain outputs between sessions. Read alongside `Context/CLAUDE.md` (invariants +
ground-truth numbers) and `Context/PROGRESS.md` (live tracker).

---

## 1. Run order (hard dependency chain)

```
kaggle_phase0_audit.ipynb   <- MUST pass its reproduction gate before anything else
        |
        v
kaggle_e2.ipynb             <- cheap, validates/kills the central mechanism claim
        |            (DECISION POINT -- see Context/PROGRESS.md)
        v
kaggle_e5.ipynb             <- expensive, long-running; do this before E1/E4 so the
        |                      10-seed checkpoints are available for E7's free ensemble
        v
kaggle_e1.ipynb
        |
        v
kaggle_e4.ipynb
        |
        v
kaggle_e7.ipynb             <- reuses E5's seeds (free deep ensemble)
        |
        v
kaggle_e6.ipynb             <- MobileNetV3 only, needs phase0's pretrained checkpoint
        |
        v
kaggle_e8.ipynb             <- the Q1 lever; needs Tiny-ImageNet (same as E1)
        |
        v
kaggle_e3.ipynb + kaggle_e9.ipynb   <- can run in either order, both closing arguments
```

E2, E3, E6, E7, E9 can each individually run before E1/E5/E8 finish IF you only need
the base phase0 checkpoints (they call `get_or_train_model`, which trains its own copy
on demand if no matching checkpoint is attached — slower, but never wrong). The chain
above is the QUOTA-EFFICIENT order, not a hard technical requirement beyond phase0.

---

## 2. Per-notebook dataset attachments

| Notebook | Attach | Mount path (after attach) |
|---|---|---|
| `kaggle_phase0_audit.ipynb` | `ibrahimalobaid/the-cifar-10-dataset`, `harshadakhatu/cifar-10-c`, `fedesoriano/cifar100` | `/kaggle/input/datasets/...` (see `configs/base.yaml`) |
| `kaggle_e1.ipynb` | CIFAR-10 (above) + `akash2sharma/tiny-imagenet` + Tiny-ImageNet-C (private upload — see §4) | `/kaggle/input/tiny-imagenet/tiny-imagenet-200/`, `/kaggle/input/tiny-imagenet-c/` |
| `kaggle_e2.ipynb` | CIFAR-10 + phase0 checkpoint Dataset | — |
| `kaggle_e3.ipynb` | CIFAR-10 + CIFAR-10-C + (optional) a painting corpus for canonical AdaIN | — |
| `kaggle_e4.ipynb` | CIFAR-10 + CIFAR-10-C | — |
| `kaggle_e5.ipynb` | CIFAR-10 + CIFAR-10-C + CIFAR-100 + SVHN + DTD | `/kaggle/input/svhn-dataset/`, `/kaggle/input/dtd-dataset/` |
| `kaggle_e6.ipynb` | CIFAR-10 + phase0 checkpoint Dataset (needs MobileNetV3-pretrained) | — |
| `kaggle_e7.ipynb` | CIFAR-10 + CIFAR-10-C + E5 checkpoint Dataset (10 seeds, for the free ensemble) | — |
| `kaggle_e8.ipynb` | Tiny-ImageNet + CIFAR-10 + CIFAR-10-C | — |
| `kaggle_e9.ipynb` | `washingtongold/exdark-dataset` + CIFAR-10; `ffmpeg` must be present (Kaggle's base image ships it — verify with `!which ffmpeg`) | `/kaggle/input/exdark-dataset/` |

**Always verify mount paths at session start** (every notebook's second cell runs the
`os.walk('/kaggle/input')` snippet from `Context/CLAUDE.md` §6) — Kaggle derives the
directory name from the dataset *title*, not the slug, so a renamed dataset breaks the
hardcoded paths in `configs/base.yaml` / `src/config.py::PathConfig`.

---

## 3. Chaining outputs between notebooks (Kaggle Datasets)

Kaggle has no shared filesystem between notebook sessions. To pass trained checkpoints
and result CSVs forward:

1. Finish and commit the producing notebook (e.g. `kaggle_phase0_audit.ipynb`).
2. From the committed version's Output tab, **New Dataset** from
   `/kaggle/working/ckpt/` + `/kaggle/working/results/`.
3. Attach that new Dataset as an input to the next notebook in the chain.
4. In the consuming notebook, either symlink or point `PathConfig.checkpoint_dir` at
   the attached copy so `get_or_train_model` finds it under the expected
   `base_{arch}_{regime}_{seed}.pt` name.

This is manual by design (task spec) — there is no automatic Kaggle-API push in this
repo. If you want to automate it, `kaggle datasets version` via the Kaggle CLI can
run inside a notebook cell with an API token, but that is out of scope here.

---

## 4. Datasets that need manual preparation

- **Tiny-ImageNet-C**: not reliably mirrored on Kaggle at time of writing. Download
  from `github.com/hendrycks/robustness` (or the Zenodo release it points to) and
  upload as a private Kaggle Dataset once; reuse across sessions.
- **SVHN / DTD**: verify a Kaggle mirror exists and matches `torchvision.datasets.SVHN`
  / `.DTD`'s expected file layout; `src/data/datasets.py::load_svhn/load_dtd` assume
  the standard torchvision layout under the mount path.
- **Painting corpus for E3** (optional): WikiArt / Painter-by-Numbers. Without it,
  `src/data/stylize.py` falls back to using CIFAR-10 itself as the "style" source —
  documented in the E3 output, not a silent substitution.
- **ffmpeg for E9**: Kaggle's base Docker image ships `ffmpeg`. If a custom image
  doesn't, `src/data/corruptions.py`-adjacent `experiments/e9_realdata.py::mjpeg_compress`
  falls back to PIL JPEG with a logged warning rather than failing the whole notebook.

---

## 5. Expected runtime per phase (single T4/P100, per Context/CLAUDE.md §5)

| Notebook | Est. GPU-h | Fits in one 9h session? |
|---|---|---|
| `kaggle_phase0_audit.ipynb` | ~1 (6 models x seed 42; x3 for full 3-seed) | Yes |
| `kaggle_e2.ipynb` | ~3 | Yes |
| `kaggle_e5.ipynb` | ~18 | **No** — spans 2-3 sessions; every training call checkpoints per-epoch and auto-resumes, so re-running the notebook cell picks up where it left off |
| `kaggle_e1.ipynb` | ~10 | Borderline — plan for 2 sessions |
| `kaggle_e4.ipynb` | ~10 | Borderline — plan for 2 sessions |
| `kaggle_e7.ipynb` | ~2 | Yes |
| `kaggle_e6.ipynb` | ~4 | Yes |
| `kaggle_e8.ipynb` | ~6 | Yes, tight |
| `kaggle_e3.ipynb` + `kaggle_e9.ipynb` | ~2 | Yes |
| **Total** | **~56** | **~2-3 weeks at the ~30 GPU-h/week quota** |

**If a session dies mid-notebook:** just re-run the notebook from the top. Every
`experiments/run.py --exp ... --resume` call auto-detects the latest matching
checkpoint (via `src/utils/checkpoint.py`) and continues from the next epoch;
finished (exp, arch, regime, seed) tuples are skipped via `results/manifest.json`
(`src/utils/registry.py`). Nothing needs to be re-run by hand.

---

## 6. GPU-hour budget tracking

Log actual usage in `Context/PROGRESS.md`'s "Budget tracker" table at the end of every
session — GPU-hours don't roll over, so under-using one week's ~30h quota doesn't
carry forward.
