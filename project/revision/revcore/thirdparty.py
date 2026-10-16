"""Pinned third-party assets fetched at run time by the internet-on cache notebooks.

Only *data and reference code that is not ours* is fetched, always from a fixed commit / release
URL and always verified against a sha256 recorded here. A mismatch raises. In SMOKE mode the
network is blocked, so callers use `config.allow_download()` and skip loudly.

  CBAR     Mintun et al. 2021 (facebookresearch/augmentation-corruption, MIT) -- the official
           CIFAR-10-C-bar corruption code and its severity table, commit CBAR_COMMIT.
  ADAIN    pytorch-AdaIN release v0.0.0 weights (vgg_normalised.pth, decoder.pth).
  C101     CIFAR-10.1 v6 arrays (modestyachts/CIFAR-10.1), commit C101_COMMIT.
"""
import hashlib
import os
import urllib.request

from . import config

CBAR_COMMIT = 'ba4d5a5e9132fe98fcd4be1ac90abedbbb188794'
_CBAR_RAW = 'https://raw.githubusercontent.com/facebookresearch/augmentation-corruption/%s/imagenet_c_bar/%s'
CBAR_FILES = {
    'corrupt.py': '72cb4adb8343888386789a525192902a5eacd1d0c1d1459875855248ae936b3e',
    'base.py': 'f0ca2328ff0698c0ecf5ef48aa831b5aaf37fb5ea810cc39ca7b082e0762352f',
    'transform_finder.py': 'd72cc0091280341b2b84a02c7decf5aa13e1bda6b7403b6e43550f6d48e861a4',
    'utils/converters.py': '66564a94e3e8e84f12ea7534f741c609c037b56c4f6a6253560be3c5a773798b',
    'utils/image.py': '20d7c9603fd6a7ab8350022fac6b19cfdbcc0c774533b955e17b4614c4b90129',
    'utils/perlin_noise.py': '63dc9c0357b484f1c56148bf94172ab4a19e072c667b9779868c504ccdde5519',
    'cifar10_c_bar.csv': 'b8bc01b1f19d967882e9f344b5a5805ad95351864ca481befce2b7ef256bd3f9',
}

ADAIN_FILES = {
    'vgg_normalised.pth': ('https://github.com/naoto0804/pytorch-AdaIN/releases/download/v0.0.0/vgg_normalised.pth',
                           '804ca2835ecf7539f0cd2a7ac3c18ce81e6f8468969ae7117ac0c148d286bb4a'),
    'decoder.pth': ('https://github.com/naoto0804/pytorch-AdaIN/releases/download/v0.0.0/decoder.pth',
                    '379ca41d59f3a37eed3599bbbc2560c19da5c458870a5ffd3a9dd41aa88f9472'),
}

C101_COMMIT = 'd9982abb0bfc4846b8d13a11e66b887d946205d0'
_C101_RAW = 'https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/%s/datasets/%s'
C101_FILES = {
    'cifar10.1_v6_data.npy': '2997188e5816f5bd545dc77771b6227828c28146049fcecf3fa10775474cacc6',
    'cifar10.1_v6_labels.npy': 'ae40beda001693674edc94d925ee8268cfe68905f8f9aff800c8dcdfcd6c9448',
}


class DownloadBlocked(RuntimeError):
    pass


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def fetch(url, sha256, dest, timeout=300):
    """Download `url` to `dest` (skipped when dest already has the right hash) and verify."""
    if os.path.exists(dest) and _sha256(dest) == sha256:
        return dest
    if not config.allow_download():
        raise DownloadBlocked(f'network use is not allowed here (SMOKE); cannot fetch {url}')
    os.makedirs(os.path.dirname(dest) or '.', exist_ok=True)
    tmp = dest + '.part'
    with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, 'wb') as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    got = _sha256(tmp)
    if got != sha256:
        os.remove(tmp)
        raise RuntimeError(f'sha256 mismatch for {url}: expected {sha256}, got {got}')
    os.replace(tmp, dest)
    return dest


def fetch_cbar(dest_dir):
    """The official CIFAR-10-C-bar code and severity table at the pinned commit."""
    for rel, sha in CBAR_FILES.items():
        fetch(_CBAR_RAW % (CBAR_COMMIT, rel), sha, os.path.join(dest_dir, *rel.split('/')))
    return dest_dir


def fetch_adain(dest_dir):
    return {name: fetch(url, sha, os.path.join(dest_dir, name)) for name, (url, sha) in ADAIN_FILES.items()}


def fetch_c101(dest_dir):
    for name, sha in C101_FILES.items():
        fetch(_C101_RAW % (C101_COMMIT, name), sha, os.path.join(dest_dir, name))
    return dest_dir
