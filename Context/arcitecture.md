# ARCHITECTURE.md — Codebase Reference

> Structure, module contracts, and design decisions. Read alongside `CLAUDE.md`
> (context and invariants) and `PROGRESS.md` (current state).

---

## 1. Layout

```
project/
├── CLAUDE.md                    # project memory — read first
├── ARCHITECTURE.md              # this file
├── PROGRESS.md                  # experiment tracker
├── AUDIT.md                     # Phase 0 output: original notebook audit
├── KAGGLE_GUIDE.md              # notebook run order, dataset attach, budgets
├── requirements.txt             # pinned versions
│
├── src/
│   ├── config.py                # dataclass configs, YAML-loadable
│   │
│   ├── data/
│   │   ├── datasets.py          # CIFAR-10/100, TinyImageNet, ExDark, SVHN, DTD
│   │   ├── corruptions.py       # ALL corruption fns — deterministic
│   │   ├── cifar10c.py          # CIFAR-10-C / Tiny-ImageNet-C .npy loaders
│   │   └── stylize.py           # E3 AdaIN stylization + cue-conflict generation
│   │
│   ├── models/
│   │   ├── builder.py           # build_model(arch, pretrained, num_classes)
│   │   └── surgery.py           # E6 stage re-init / freeze utilities
│   │
│   ├── train/
│   │   ├── trainer.py           # train loop, AMP, one-cycle, checkpoint/resume
│   │   └── augment.py           # standard / AugMix / PixMix / photometric
│   │
│   ├── eval/
│   │   ├── accuracy.py
│   │   ├── corruption.py        # CE, mCE, rel-mCE (Eq. 1–2)
│   │   ├── calibration.py       # ECE (Eq. 3), temp scaling, reliability diagrams
│   │   ├── ood.py               # MSP, energy, AUROC, FPR95
│   │   ├── adversarial.py       # FGSM, PGD-20
│   │   ├── frequency.py         # E2 band-pass, Fourier heat maps
│   │   ├── representation.py    # linear CKA, linear probe, Davies-Bouldin (Eq. 5)
│   │   └── shapebias.py         # E3 cue-conflict scoring + Eq. 4 proxy
│   │
│   ├── stats/
│   │   └── tests.py             # paired t, Wilcoxon, Cohen's d, BCa bootstrap, Holm
│   │
│   └── utils/
│       ├── seeding.py           # full determinism
│       ├── checkpoint.py        # save/resume, session-aware
│       └── registry.py          # experiment registry, results manifest
│
├── experiments/
│   ├── run.py                   # single CLI entry point
│   ├── e1_scale.py              # Tiny-ImageNet + Tiny-ImageNet-C
│   ├── e2_frequency.py          # band-pass, Fourier maps, JPEG crossover
│   ├── e3_shapebias.py          # stylized cue-conflict + proxy validation
│   ├── e4_sota.py               # AugMix / PixMix / photometric baselines
│   ├── e5_statistics.py         # 10 seeds, full corruption set, expanded OOD
│   ├── e6_localization.py       # re-init ladder, freeze ladder, fine-tune CKA
│   ├── e7_calibration.py        # temp scaling, ensembles, MC dropout
│   ├── e8_prevention.py         # photometric-aware pretraining
│   └── e9_realdata.py           # ExDark, real codec compression
│
├── configs/
│   ├── base.yaml                # the frozen original recipe
│   ├── e1_tinyimagenet.yaml
│   └── ... one per experiment
│
├── tests/
│   ├── test_determinism.py      # corruption bit-identity — REQUIRED
│   ├── test_reproduction.py     # ground-truth numbers from CLAUDE.md §3
│   └── test_metrics.py          # CE/mCE/ECE/CKA against hand-computed cases
│
├── notebooks/
│   ├── kaggle_phase0_audit.ipynb
│   ├── kaggle_e1_scale.ipynb
│   └── ... thin drivers, one per phase
│
└── results/
    ├── manifest.json            # completed (exp, arch, regime, seed) tuples
    ├── README.md                # auto-generated: file → paper table/figure map
    ├── *.csv                    # raw per-seed values
    ├── figs/                    # PDF + 300dpi PNG
    ├── latex/                   # booktabs fragments
    └── logs/
```

**The notebook is a thin driver.** No logic in cells — cells import from `src/` and call
into `experiments/`. This is what makes the work resumable across Kaggle sessions and
reviewable as a code artifact.

---

## 2. Module contracts

### `config.py`

Single source of truth. Nested dataclasses, YAML-loadable, immutable after construction.

```python
@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 12
    resolution: int = 128
    batch_size: int = 256
    optimizer: str = "adamw"
    weight_decay: float = 1e-4
    schedule: str = "onecycle"
    peak_lr: float = 1e-3
    warmup_frac: float = 0.30
    amp: bool = True

@dataclass(frozen=True)
class DataConfig:
    dataset: str = "cifar10"
    train_split: int = 45_000
    val_split: int = 5_000
    test_split: int = 10_000
    normalize: str = "imagenet"   # BOTH regimes — see CLAUDE.md invariant 2
    augment: str = "standard"     # standard | augmix | pixmix | photometric

@dataclass(frozen=True)
class ExperimentConfig:
    exp_id: str
    arch: str
    regime: str                   # scratch | pretrained
    seed: int
    train: TrainConfig
    data: DataConfig
```

`base.yaml` encodes the frozen original recipe. Experiment configs inherit and override
only what they must — an override that touches the training recipe on a comparison that
should hold it fixed is a bug.

### `data/corruptions.py`

Every corruption is a pure function with an explicit seed. **This is the module where the
original code's nondeterminism lived.**

```python
def low_light(x: Tensor, brightness: float, sigma: float,
              image_idx: int, seed: int) -> Tensor:
    """Deterministic. Noise is a function of (image_idx, brightness, sigma, seed),
    NOT of global RNG state. Repeated calls with identical args return
    bit-identical output. See tests/test_determinism.py."""

def jpeg(x: Tensor, quality: int) -> Tensor:
    """PIL encode/decode on uint8 [0,255], applied BEFORE normalisation."""

def motion_blur(x: Tensor, kernel_size: int = 9) -> Tensor:
    """Horizontal line kernel."""
```

Contract for all corruption functions:
- input: float tensor in `[0, 1]`, shape `(B, 3, H, W)`, **pre-normalisation**
- output: same shape and range
- deterministic given identical arguments
- no reliance on global RNG

### `models/builder.py`

```python
def build_model(arch: str, pretrained: bool, num_classes: int = 10) -> nn.Module:
    """arch in {mobilenetv3_small, shufflenetv2_x0_5, mobilevit_xxs}.
    Replaces the 1000-way ImageNet head with a num_classes head.
    Param counts after head replacement (CIFAR-10, 10-way):
      mobilenetv3_small  1,528,106   embed dim  576
      shufflenetv2_x0_5    352,042   embed dim 1024
      mobilevit_xxs        954,234   embed dim  320
    Assert these at construction — a mismatch means a torchvision/timm version drift."""
```

`embed_dim` is exposed as an attribute; probing, CKA, and Davies-Bouldin all read the
penultimate feature vector through a single documented hook.

### `models/surgery.py` (E6)

```python
def get_stages(model) -> list[nn.Module]:
    """Ordered top-level stages. Architecture-specific mapping — document the
    mapping per arch in a comment, since 'stage' is not uniform across the three."""

def reinit_stages(model, indices: list[int]) -> nn.Module:
    """Re-initialise listed stages with the architecture's default init."""

def freeze_stages(model, indices: list[int]) -> nn.Module:
    """requires_grad = False on listed stages."""
```

### `train/trainer.py`

```python
def train(cfg: ExperimentConfig, resume: bool = True) -> TrainResult:
    """Checkpoints every epoch. On start, auto-detects and resumes the latest
    matching checkpoint. Safe to kill at any point."""
```

Checkpoint payload (all of it, every epoch):
```python
{
  "model", "optimizer", "scheduler", "scaler",
  "epoch", "best_val_acc",
  "rng_state": {"python", "numpy", "torch", "cuda"},
  "metrics_history", "config",
}
```
→ `/kaggle/working/ckpt/{exp}_{arch}_{regime}_{seed}.pt`

### `eval/frequency.py` (E2)

```python
def fft_filter(x: Tensor, radius: int, mode: str) -> Tensor:
    """mode in {'low','high'}. fft2 → fftshift → ideal circular mask →
    ifftshift → ifft2 → real → clamp."""

def fourier_basis(u: int, v: int, size: int) -> Tensor:
    """Real-valued 2D Fourier basis image, unit L2 norm."""

def fourier_heatmap(model, loader, eps: float, grid: int = 32) -> np.ndarray:
    """Error rate per (u,v). Random sign per image. Returns (grid, grid).
    eps calibrated per-arch so clean accuracy drops 5–10 points at the most
    sensitive frequency — record the chosen eps in the output."""
```

### `stats/tests.py`

Every headline comparison reports the full battery:
```python
def compare(a: np.ndarray, b: np.ndarray) -> dict:
    """Returns: paired t (t, p), Wilcoxon (W, p), Cohen's d + 95% CI,
    BCa bootstrap 95% CI on mean difference (10,000 resamples), n."""

def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Correction across the 15 per-corruption tests."""
```

### `utils/seeding.py`

```python
def seed_everything(seed: int) -> torch.Generator:
    """Seeds python/numpy/torch/cuda. Sets cudnn.deterministic=True,
    cudnn.benchmark=False, torch.use_deterministic_algorithms(True, warn_only=True).
    Returns a generator for DataLoader; use with worker_init_fn."""
```

---

## 3. Design decisions and their rationale

| Decision | Rationale |
|---|---|
| Package + thin notebook, not notebook-only | Kaggle sessions die at 9h; logic in cells cannot be resumed, tested, or reviewed |
| Frozen dataclass configs | Prevents accidental mid-run mutation, which silently breaks the one-variable design |
| Deterministic corruptions keyed on `image_idx` | Original resampled noise per call; repeated evals drifted a few tenths of a point |
| Checkpoint every epoch incl. RNG state | A run killed at hour 8 with no checkpoint costs a week of quota |
| `manifest.json` of completed tuples | Re-running a phase must skip finished work, not redo 18 runs |
| Raw per-seed CSV, never aggregates only | Reviewers ask for re-analysis; re-running is not an option at 56 GPU-hours |
| ImageNet normalisation for both regimes | Deliberate; see CLAUDE.md invariant 2 |
| AugMix op set excludes JPEG/brightness | Otherwise E4 is circular |
| Separate notebook per phase, chained via Kaggle Datasets | Session cap makes one monolithic notebook impossible |
| Assert param counts at model construction | Catches torchvision/timm version drift that would silently change the study |

---

## 4. Data flow

```
/kaggle/input/  (read-only)
      │
      ├── raw datasets
      ↓
src/data/datasets.py ──→ DataLoader (seeded generator + worker_init_fn)
      │
      ↓
src/data/corruptions.py  (deterministic, pre-normalisation, [0,1] float)
      │
      ↓
normalisation (ImageNet stats, BOTH regimes)
      │
      ↓
src/models/builder.py ──→ model
      │
      ├──→ src/train/trainer.py ──→ /kaggle/working/ckpt/*.pt
      │                                    │
      │                                    ↓
      └──→ src/eval/* ──────────────→ results/*.csv  (raw per-seed)
                                             │
                                             ├──→ results/figs/*.pdf|png
                                             ├──→ results/latex/*.tex
                                             └──→ results/manifest.json
```

**Cross-notebook chaining:** commit notebook → save `/kaggle/working/` output as a Kaggle
Dataset → attach to the next phase's notebook as an input. Checkpoints and result CSVs
travel this way; nothing else persists.

---

## 5. Adding a new experiment

1. `configs/eN_name.yaml` — inherit from `base.yaml`, override only what the experiment
   requires. If it touches the training recipe on a comparison that should hold it
   fixed, that is a bug.
2. `experiments/eN_name.py` — implements `run(cfg) -> None`; writes raw per-seed CSV to
   `results/`; registers completion in `manifest.json`.
3. Register in `src/utils/registry.py` so `run.py --exp eN` dispatches.
4. `notebooks/kaggle_eN_name.ipynb` — thin driver: attach datasets, verify mounts,
   call `run.py`, commit outputs.
5. Add the file → paper table/figure mapping to `results/README.md`.
6. Update `PROGRESS.md`.

---

## 6. Testing requirements

`tests/test_determinism.py` is **not optional**. It must assert bit-identity across
repeated calls for every corruption function, especially `low_light`:

```python
def test_low_light_deterministic():
    x = torch.rand(4, 3, 128, 128)
    a = low_light(x, brightness=0.2, sigma=0.1, image_idx=0, seed=42)
    b = low_light(x, brightness=0.2, sigma=0.1, image_idx=0, seed=42)
    assert torch.equal(a, b)          # bit-identical, not allclose
```

`tests/test_reproduction.py` checks the Phase 0 gate: MobileNetV3 at seed 42 must
reproduce clean accuracy 80.87 / 93.89 (±0.3) and JPEG q=5 accuracy 69.27 / 46.22 (±1.0).
**Do not proceed past Phase 0 until this passes.**

`tests/test_metrics.py` validates CE/mCE (Eq. 1–2), ECE (Eq. 3), Davies-Bouldin (Eq. 5),
and linear CKA against small hand-computed cases.