"""Training-time augmentation policies of X10 (S06; EXPERIMENTS X10, X9d).

A policy is applied to the PIL image that the base recipe leaves after Resize -> RandomResizedCrop -> HFlip -> ColorJitter,
i.e. ON TOP of the base recipe (CLAUDE.md section 2), and before ImageNet normalisation. Everything runs inside the
DataLoader workers (PIL / numpy / small torch ops, no GPU) and draws its randomness from numpy's global generator, which
`seeding.seed_worker` seeds per worker (the same stream the base transforms' python / torch RNG follow, D-051).

    augmix         AugMix (Hendrycks et al. 2020): width 3, depth 1-3, severity 3, Dirichlet(1) / Beta(1), op set without
                   colour / brightness / contrast / sharpness / JPEG ops, canonical op magnitudes; three views (clean, two
                   augmented) and the Jensen-Shannon consistency loss (weight 12, `train._run_epoch_train_jsd`)
    pixmix         PixMix (Hendrycks et al. 2022): k = 4, beta = 3, add / multiply mixing with IFS fractals (D-011)
    photo          p = 0.5 JPEG q ~ U{5..95}; p = 0.5 brightness b ~ U[0.1, 1] plus Gaussian sigma ~ U[0, 0.2] (v1 definition)
    photo_heldout  p = 0.5 JPEG q ~ U{30..95}; p = 0.5 b ~ U[0.3, 1] plus sigma ~ U[0, 0.05] (no test regime of X4 / X12)
    webp_only      p = 0.5 WebP q ~ U{0..95}
    bright_only    p = 0.5 brightness b ~ U[0.1, 1], no noise
    augmix_photo   AugMix whose op pool also holds jpeg (q ~ U{5..95}), brightness (b ~ U[0.1, 1]) and Gaussian noise
                   (sigma ~ U[0, 0.2]): the AugMix counterpart that contains the test perturbation
    lowpass        p = 0.5 FFT low-pass, radius ~ U{8..48} (X10f = X9d)

The photometric operations are the evaluation functions themselves (`corruptions.jpeg`, `corruptions.fft_filter`, the
`codecs` WebP encoder with the cache's method), so a policy cannot drift away from the condition it is tested against.
"""
import os

import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import Dataset, Subset

from . import codecs, config
from .config import BATCH_SIZE, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE
from .corruptions import fft_filter, jpeg

POLICIES = ('augmix', 'pixmix', 'photo', 'photo_heldout', 'webp_only', 'bright_only', 'augmix_photo', 'lowpass')
N_VIEWS = {p: 1 for p in POLICIES}
N_VIEWS.update({'augmix': 3, 'augmix_photo': 3})

JSD_WEIGHT = 12.0
AUGMIX_SEVERITY, AUGMIX_WIDTH, AUGMIX_DEPTH, AUGMIX_ALPHA = 3, 3, (1, 3), 1.0
PIXMIX_K, PIXMIX_BETA = 4, 3
LOWPASS_RADII = (8, 48)
WEBP_METHOD = 4                      # the method of the R01a WebP caches (conditions.py)
P_APPLY = 0.5
FRACTAL_FILE = 'fractals_ifs128'     # R01a cache entry (cachebuild.fractals)

# (jpeg quality range, webp quality range, brightness range, noise sigma range) of the photometric policies
PHOTO_SPECS = {
    'photo': {'jpeg': (5, 95), 'webp': None, 'bright': (0.1, 1.0), 'sigma': (0.0, 0.2)},
    'photo_heldout': {'jpeg': (30, 95), 'webp': None, 'bright': (0.3, 1.0), 'sigma': (0.0, 0.05)},
    'webp_only': {'jpeg': None, 'webp': (0, 95), 'bright': None, 'sigma': None},
    'bright_only': {'jpeg': None, 'webp': None, 'bright': (0.1, 1.0), 'sigma': None},
}


def _rng(rng):
    return np.random if rng is None else rng


# ------------------------------------------------------------------------------ base recipe
def base_pil_transform(img_size=IMG_SIZE):
    """The geometric / jitter part of the base train transform, exactly the first four operations of
    `transforms.build_transforms` (tested): the policy is applied to this output."""
    return T.Compose([
        T.Resize(img_size),
        T.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
    ])


# ------------------------------------------------------------------ AugMix operations (canonical magnitudes)
def sample_level(severity, rng=None):
    return _rng(rng).uniform(0.1, severity)


def _int_parameter(level, maxval):
    return int(level * maxval / 10)


def _float_parameter(level, maxval):
    return float(level) * maxval / 10.0


def _signed(value, rng):
    return -value if _rng(rng).uniform() > 0.5 else value


def param_rotate(severity, rng=None):
    return _signed(_int_parameter(sample_level(severity, rng), 30), rng)


def param_shear(severity, rng=None):
    return _signed(_float_parameter(sample_level(severity, rng), 0.3), rng)


def param_translate(severity, size, rng=None):
    return _signed(_int_parameter(sample_level(severity, rng), size / 3), rng)


def param_posterize_bits(severity, rng=None):
    return 4 - _int_parameter(sample_level(severity, rng), 4)


def param_solarize_threshold(severity, rng=None):
    return 256 - _int_parameter(sample_level(severity, rng), 256)


def op_autocontrast(img, severity, rng=None):
    return ImageOps.autocontrast(img)


def op_equalize(img, severity, rng=None):
    return ImageOps.equalize(img)


def op_posterize(img, severity, rng=None):
    return ImageOps.posterize(img, param_posterize_bits(severity, rng))


def op_rotate(img, severity, rng=None):
    return img.rotate(param_rotate(severity, rng), resample=Image.Resampling.BILINEAR)


def op_solarize(img, severity, rng=None):
    return ImageOps.solarize(img, param_solarize_threshold(severity, rng))


def op_shear_x(img, severity, rng=None):
    return img.transform(img.size, Image.Transform.AFFINE, (1, param_shear(severity, rng), 0, 0, 1, 0),
                         resample=Image.Resampling.BILINEAR)


def op_shear_y(img, severity, rng=None):
    return img.transform(img.size, Image.Transform.AFFINE, (1, 0, 0, param_shear(severity, rng), 1, 0),
                         resample=Image.Resampling.BILINEAR)


# Translations are by whole pixels, where nearest-neighbour sampling returns exactly what the canonical bilinear sampling
# returns (tested) at a thirtieth of the cost: this matters because training is bound by the loader's CPU time.
def op_translate_x(img, severity, rng=None):
    return img.transform(img.size, Image.Transform.AFFINE, (1, 0, param_translate(severity, img.size[0], rng), 0, 1, 0),
                         resample=Image.Resampling.NEAREST)


def op_translate_y(img, severity, rng=None):
    return img.transform(img.size, Image.Transform.AFFINE, (1, 0, 0, 0, 1, param_translate(severity, img.size[1], rng)),
                         resample=Image.Resampling.NEAREST)


# the AugMix op set of v1 (no colour / brightness / contrast / sharpness / JPEG-like ops)
AUGMIX_OPS = (op_autocontrast, op_equalize, op_posterize, op_rotate, op_solarize,
              op_shear_x, op_shear_y, op_translate_x, op_translate_y)


# ------------------------------------------------------- photometric operations (shared with the evaluation code)
def _to_float(img):
    return TF.to_tensor(img)                                   # the ToTensor of the base recipe: k / 255, float32


def _from_float(x):
    """float [3,H,W] on the k / 255 grid (jpeg() output is exactly k / 255) or within [0,1] -> PIL RGB (rounded)."""
    a = (x.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(a)


def jpeg_tensor(x, quality):
    """revcore.corruptions.jpeg on one [3,H,W] tensor (the v1 byte pipeline of the evaluation)."""
    return jpeg(x.unsqueeze(0), quality=int(quality))[0]


def webp_tensor(x, quality):
    """WebP round trip of one [3,H,W] tensor through the encoder / decoder of the R01a caches."""
    blob = codecs.encode_webp(codecs.tensor_to_uint8(x), int(quality), WEBP_METHOD)
    return codecs.uint8_to_tensor(codecs.decode_image(blob)).contiguous()


def lowpass_tensor(x, radius):
    return fft_filter(x.unsqueeze(0), int(radius), 'low')[0]


def brightness_noise_tensor(x, brightness, sigma, rng=None):
    """x * b + N(0, sigma^2), clamped (the v1 photometric_aug definition). The noise comes from torch's generator, which
    PyTorch seeds per DataLoader worker (as in v1; numpy's normal() is 3.5x slower on a 128 x 128 x 3 image). `rng` is
    unused and kept so that every operation has the same signature."""
    out = x * float(brightness)
    if sigma:
        out = out + torch.randn(out.shape) * float(sigma)
    return out.clamp(0, 1)


def op_jpeg(img, severity, rng=None):
    return _from_float(jpeg_tensor(_to_float(img), _rng(rng).randint(PHOTO_SPECS['photo']['jpeg'][0],
                                                                      PHOTO_SPECS['photo']['jpeg'][1] + 1)))


def op_brightness(img, severity, rng=None):
    lo, hi = PHOTO_SPECS['photo']['bright']
    return ImageEnhance.Brightness(img).enhance(float(_rng(rng).uniform(lo, hi)))


def op_gaussian_noise(img, severity, rng=None):
    lo, hi = PHOTO_SPECS['photo']['sigma']
    return _from_float(brightness_noise_tensor(_to_float(img), 1.0, _rng(rng).uniform(lo, hi), rng))


PHOTO_OPS = (op_jpeg, op_brightness, op_gaussian_noise)


# ------------------------------------------------------------------------------------------- policies
class Photometric:
    """photo / photo_heldout / webp_only / bright_only: independent coin flips (p = 0.5) for the compression and for the
    brightness-plus-noise operation. `draw` returns the parameters of one call (None = operation not applied), so the
    ranges can be tested without images."""
    n_views = 1

    def __init__(self, name, p=P_APPLY):
        self.name, self.p, self.spec = name, p, PHOTO_SPECS[name]

    def draw(self, rng=None):
        r = _rng(rng)
        d = {'jpeg_q': None, 'webp_q': None, 'brightness': None, 'sigma': None}
        s = self.spec
        if s['jpeg'] and r.uniform() < self.p:
            d['jpeg_q'] = int(r.randint(s['jpeg'][0], s['jpeg'][1] + 1))
        if s['webp'] and r.uniform() < self.p:
            d['webp_q'] = int(r.randint(s['webp'][0], s['webp'][1] + 1))
        if s['bright'] and r.uniform() < self.p:
            d['brightness'] = float(r.uniform(*s['bright']))
            d['sigma'] = float(r.uniform(*s['sigma'])) if s['sigma'] else None
        return d

    def apply(self, x, d, rng=None):
        if d['jpeg_q'] is not None:
            x = jpeg_tensor(x, d['jpeg_q'])
        if d['webp_q'] is not None:
            x = webp_tensor(x, d['webp_q'])
        if d['brightness'] is not None:
            x = brightness_noise_tensor(x, d['brightness'], d['sigma'], rng)
        return x

    def __call__(self, img, rng=None):
        x = _to_float(img)
        return (self.apply(x, self.draw(rng), rng),)


class LowPass:
    """p = 0.5 FFT low-pass with an integer radius ~ U{8..48} (the `lp_r*` evaluation filter)."""
    n_views = 1

    def __init__(self, p=P_APPLY, radii=LOWPASS_RADII):
        self.p, self.radii = p, radii

    def draw(self, rng=None):
        r = _rng(rng)
        return int(r.randint(self.radii[0], self.radii[1] + 1)) if r.uniform() < self.p else None

    def __call__(self, img, rng=None):
        x = _to_float(img)
        radius = self.draw(rng)
        return (x if radius is None else lowpass_tensor(x, radius),)


class AugMix:
    """Three views of one base image: the clean image and two AugMix views (`augmix_photo` adds the photometric ops to
    the pool). The chains mix in [0, 255] pixel space (a convex combination, so the result stays in range)."""
    n_views = 3

    def __init__(self, photo=False, severity=AUGMIX_SEVERITY, width=AUGMIX_WIDTH, depth=AUGMIX_DEPTH, alpha=AUGMIX_ALPHA):
        self.ops = AUGMIX_OPS + (PHOTO_OPS if photo else ())
        self.severity, self.width, self.depth, self.alpha = severity, width, depth, alpha

    def view(self, img, rng=None):
        r = _rng(rng)
        ws = r.dirichlet([self.alpha] * self.width).astype(np.float32)
        m = np.float32(r.beta(self.alpha, self.alpha))
        base = np.asarray(img, dtype=np.float32)
        mix = np.zeros_like(base)
        for i in range(self.width):
            aug = img
            for _ in range(int(r.randint(self.depth[0], self.depth[1] + 1))):
                aug = self.ops[int(r.randint(len(self.ops)))](aug, self.severity, rng)
            mix += ws[i] * np.asarray(aug, dtype=np.float32)
        out = np.clip((1.0 - m) * base + m * mix, 0.0, 255.0) / 255.0
        return torch.from_numpy(np.ascontiguousarray(out.transpose(2, 0, 1)))

    def __call__(self, img, rng=None):
        return (_to_float(img), self.view(img, rng), self.view(img, rng))


def _get_ab(beta, rng):
    r = _rng(rng)
    if r.uniform() < 0.5:
        return np.float32(r.beta(beta, 1)), np.float32(r.beta(1, beta))
    return 1 + np.float32(r.beta(1, beta)), -np.float32(r.beta(1, beta))


def _mix_add(x1, x2, beta, rng):
    a, b = _get_ab(beta, rng)
    return ((a * (x1 * 2 - 1) + b * (x2 * 2 - 1)) + 1) / 2


def _mix_multiply(x1, x2, beta, rng):
    a, b = _get_ab(beta, rng)
    return (np.power(x1 * 2, a) * np.power(np.clip(x2 * 2, 1e-37, None), b)) / 2


PIXMIX_MIXINGS = (_mix_add, _mix_multiply)


class PixMix:
    """PixMix with the official procedure: start from the image or one AugMix-op view of it, then apply a random number
    (0..k) of add / multiply mixing rounds, each with either an op view of the image or a mixing picture (an IFS fractal,
    D-011). Mixing pictures get a random dihedral transform (the official code's random crop has no counterpart on
    128 px fractals)."""
    n_views = 1

    def __init__(self, mixing_set, k=PIXMIX_K, beta=PIXMIX_BETA, severity=AUGMIX_SEVERITY):
        if mixing_set is None or len(mixing_set) == 0:
            raise ValueError('PixMix needs a mixing set (the R01a fractal images)')
        self.mixing_set, self.k, self.beta, self.severity = mixing_set, k, beta, severity

    def _op_view(self, img, rng):
        return np.asarray(AUGMIX_OPS[int(_rng(rng).randint(len(AUGMIX_OPS)))](img, self.severity, rng), dtype=np.float32) / 255.0

    def _mixing_pic(self, size, rng):
        r = _rng(rng)
        pic = self.mixing_set[int(r.randint(len(self.mixing_set)))]
        pic = np.rot90(pic, int(r.randint(4)))
        if r.randint(2):
            pic = pic[:, ::-1]
        if pic.shape[0] != size[1] or pic.shape[1] != size[0]:
            pic = np.asarray(Image.fromarray(np.ascontiguousarray(pic)).resize(size, Image.Resampling.BILINEAR))
        return np.asarray(pic, dtype=np.float32) / 255.0

    def __call__(self, img, rng=None):
        r = _rng(rng)
        mixed = self._op_view(img, rng) if r.uniform() < 0.5 else np.asarray(img, dtype=np.float32) / 255.0
        for _ in range(int(r.randint(self.k + 1))):
            other = self._op_view(img, rng) if r.uniform() < 0.5 else self._mixing_pic(img.size, rng)
            mixed = np.clip(PIXMIX_MIXINGS[int(r.randint(len(PIXMIX_MIXINGS)))](mixed, other, self.beta, rng), 0.0, 1.0)
        return (torch.from_numpy(np.ascontiguousarray(mixed.astype(np.float32).transpose(2, 0, 1))),)


def make_policy(name, mixing_set=None):
    if name not in POLICIES:
        raise ValueError(f'unknown augmentation policy {name!r}; one of {POLICIES}')
    if name == 'augmix':
        return AugMix()
    if name == 'augmix_photo':
        return AugMix(photo=True)
    if name == 'pixmix':
        return PixMix(mixing_set)
    if name == 'lowpass':
        return LowPass()
    return Photometric(name)


# --------------------------------------------------------------------------------------------- data
def load_mixing_set():
    """The R01a fractal images, uint8 [N,128,128,3]. SMOKE runs without the cache use a few freshly generated fractals
    (announced); a real run without the cache fails (the preflight checks it in the first minute)."""
    from . import fractals
    try:
        root = config.find_cache('c10')
        path = os.path.join(root, f'{FRACTAL_FILE}.npz')
        if not os.path.exists(path):
            raise config.InputNotFound(f'{path} not found')
    except config.InputNotFound:
        if not config.SMOKE:
            raise
        print('[SMOKE] fractal cache absent: generating 8 stand-in fractals (never valid for real runs)', flush=True)
        return fractals.generate(8, seed=0)
    imgs = np.load(path)['images']
    if imgs.ndim != 4 or imgs.shape[1:] != (fractals.SIZE, fractals.SIZE, 3) or imgs.dtype != np.uint8:
        raise ValueError(f'{path}: unexpected fractal array {imgs.shape} {imgs.dtype}')
    if not config.SMOKE and len(imgs) < 1000:
        raise ValueError(f'{path}: only {len(imgs)} fractal images (R01a builds 10,000)')
    return imgs


class PolicyDataset(Dataset):
    """Base-recipe PIL image -> policy -> ImageNet-normalised view(s) + label. Returns (view_1, ..., view_n, label)."""

    def __init__(self, base, policy):
        self.base, self.policy = base, policy
        self.norm = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, y = self.base[i]
        return (*[self.norm(v) for v in self.policy(img)], y)


def policy_train_loader(name, seed, train_indices, root, num_workers):
    """The training loader of a policy run: the same 45,000 training indices, batch size, shuffling generator and
    drop_last as the base loader, with the base transform followed by the policy."""
    from .data import CIFAR10, make_dataloader
    mixing = load_mixing_set() if name == 'pixmix' else None
    full = CIFAR10(root=root, train=True, download=False, transform=base_pil_transform(IMG_SIZE))
    ds = PolicyDataset(Subset(full, list(train_indices)), make_policy(name, mixing))
    return make_dataloader(ds, BATCH_SIZE, True, num_workers, seed, drop_last=True)
