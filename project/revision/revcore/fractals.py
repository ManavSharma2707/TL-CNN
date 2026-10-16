"""Procedural IFS fractal images for PixMix (D-011).

PixMix mixes training images with "mixing pictures" (fractals). The original fractal files
are not redistributable here, so R01a generates 10,000 images from random iterated function
systems: 2-4 random contractive affine maps, a chaos-game orbit rendered as a density map,
coloured with a random two-colour ramp on a random dark background. Every image is a pure
function of (index, seed) through `deterministic_rng`, so the set is reproducible.
"""
import numpy as np

from .seeding import deterministic_rng

SIZE = 128


def _random_system(rng):
    """2-4 affine maps (a b c d e f) with spectral norm < 1 (contractive) and non-degenerate."""
    k = int(rng.integers(2, 5))
    maps = []
    for _ in range(k):
        while True:
            m = rng.uniform(-1.0, 1.0, size=(2, 2))
            s = np.linalg.svd(m, compute_uv=False)
            if 0.25 < s[0] < 0.95 and s[1] > 0.1:
                break
        t = rng.uniform(-1.0, 1.0, size=2)
        maps.append((m, t))
    return maps


def ifs_image(idx, seed=0, size=SIZE, n_points=60000):
    """One uint8 [size,size,3] fractal image."""
    rng = deterministic_rng('fractal', int(idx), int(seed))
    for _attempt in range(20):
        maps = _random_system(rng)
        dets = np.array([abs(np.linalg.det(m)) for m, _ in maps]) + 0.05
        probs = dets / dets.sum()
        A = np.stack([m for m, _ in maps])               # [k,2,2]
        T = np.stack([t for _, t in maps])               # [k,2]
        # chaos game, vectorised over n_orbits independent orbits
        n_orbits, steps = 200, n_points // 200
        p = np.zeros((n_orbits, 2))
        pts = np.empty((steps, n_orbits, 2))
        choice = rng.choice(len(maps), size=(steps, n_orbits), p=probs)
        for i in range(steps):
            c = choice[i]
            p = np.einsum('nij,nj->ni', A[c], p) + T[c]
            pts[i] = p
        pts = pts[10:].reshape(-1, 2)
        if not np.all(np.isfinite(pts)):
            continue
        lo, hi = np.percentile(pts, 0.5, axis=0), np.percentile(pts, 99.5, axis=0)
        span = hi - lo
        if np.all(span > 1e-3):
            break
    else:
        raise RuntimeError(f'could not draw a usable IFS for image {idx}')
    uv = np.clip((pts - lo) / span, 0, 0.9999)
    ij = (uv * size).astype(int)
    dens = np.zeros((size, size))
    np.add.at(dens, (ij[:, 1], ij[:, 0]), 1.0)
    from scipy.ndimage import gaussian_filter
    dens = gaussian_filter(np.log1p(dens), 0.9)
    dens = dens / max(dens.max(), 1e-9)
    bg = rng.uniform(0.0, 0.25, size=3)
    c0, c1 = rng.uniform(0.2, 1.0, size=3), rng.uniform(0.2, 1.0, size=3)
    t = dens[..., None]
    img = bg * (1 - np.minimum(1, 3 * t)) + (c0 * (1 - t) + c1 * t) * np.minimum(1, 3 * t)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def generate(n, seed=0, size=SIZE):
    return np.stack([ifs_image(i, seed, size) for i in range(n)])
