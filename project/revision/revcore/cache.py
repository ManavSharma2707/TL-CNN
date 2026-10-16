"""Readers / writers for the cached evaluation inputs (D-004).

Layout of one cache group (a folder `cache/<group>/`, published as a dataset):
    <cond_id>.npz   payload   (bitstream: `payload` uint8 + `offsets` int64[N+1];
                               container: `stream` uint8 + `frame_sizes` int64[N];
                               array:     `images` uint8 [N,H,W,3] (+ `labels`))
    <cond_id>.json  metadata  (cond_id, family, storage, n, mean_bytes, mean_bpp, ...)
    cache_meta.csv  one row per condition (RESULTS_SCHEMA)

Uncompressed npz is used on purpose: JPEG / video payloads do not compress further and a
plain npz can be memory-mapped by readers that only need a few images.
"""
import hashlib
import json
import os

import numpy as np

from . import codecs


def file_sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def _paths(root, cond_id):
    return os.path.join(root, f'{cond_id}.npz'), os.path.join(root, f'{cond_id}.json')


def exists(root, cond_id):
    npz, js = _paths(root, cond_id)
    return os.path.exists(npz) and os.path.exists(js)


def _finish(root, cond_id, meta):
    npz, js = _paths(root, cond_id)
    meta = dict(meta, cond_id=cond_id, sha256_of_cache=file_sha256(npz))
    tmp = js + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(meta, f, indent=1, default=str)
    os.replace(tmp, js)             # the json is written last: json present => cache complete
    return meta


class BitstreamCache:
    """One image bitstream (JPEG / WebP) per test image."""

    @staticmethod
    def write(root, cond_id, blobs, meta):
        os.makedirs(root, exist_ok=True)
        sizes = np.fromiter((len(b) for b in blobs), dtype=np.int64, count=len(blobs))
        offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        payload = np.frombuffer(b''.join(blobs), dtype=np.uint8)
        npz, _ = _paths(root, cond_id)
        np.savez(npz, payload=payload, offsets=offsets)
        return _finish(root, cond_id, dict(meta, storage='bitstream', n=len(blobs)))

    def __init__(self, root, cond_id):
        npz, js = _paths(root, cond_id)
        if not (os.path.exists(npz) and os.path.exists(js)):
            raise FileNotFoundError(f'cache {cond_id} is missing or incomplete under {root}')
        self.meta = json.load(open(js))
        if self.meta.get('storage') != 'bitstream':
            raise ValueError(f'{cond_id} is not a bitstream cache ({self.meta.get("storage")})')
        z = np.load(npz)
        self.payload, self.offsets = z['payload'], z['offsets']

    def __len__(self):
        return len(self.offsets) - 1

    def blob(self, i):
        return self.payload[self.offsets[i]:self.offsets[i + 1]].tobytes()

    def decode(self, i):
        """uint8 HxWx3 of image i (decoder chosen from the metadata)."""
        b = self.blob(i)
        return codecs.decode_cv2(b) if self.meta.get('decoder') == 'cv2' else codecs.decode_image(b)

    def decode_all(self):
        return np.stack([self.decode(i) for i in range(len(self))])


class ContainerCache:
    """All frames of a condition as one all-intra elementary stream (ffmpeg)."""

    @staticmethod
    def write(root, cond_id, stream, frame_sizes, meta):
        os.makedirs(root, exist_ok=True)
        npz, _ = _paths(root, cond_id)
        np.savez(npz, stream=np.frombuffer(stream, dtype=np.uint8), frame_sizes=np.asarray(frame_sizes, np.int64))
        return _finish(root, cond_id, dict(meta, storage='container', n=int(len(frame_sizes))))

    def __init__(self, root, cond_id):
        npz, js = _paths(root, cond_id)
        if not (os.path.exists(npz) and os.path.exists(js)):
            raise FileNotFoundError(f'cache {cond_id} is missing or incomplete under {root}')
        self.meta = json.load(open(js))
        if self.meta.get('storage') != 'container':
            raise ValueError(f'{cond_id} is not a container cache ({self.meta.get("storage")})')
        z = np.load(npz)
        self.stream, self.frame_sizes = z['stream'].tobytes(), z['frame_sizes']

    def __len__(self):
        return len(self.frame_sizes)

    def decode_all(self):
        m = self.meta
        return codecs.ffmpeg_decode_stream(self.stream, m['stream_format'], m['height'], m['width'], len(self))


class ArrayCache:
    """uint8 image arrays (and optional labels / extra arrays) with metadata."""

    @staticmethod
    def write(root, cond_id, images, meta, **extra):
        os.makedirs(root, exist_ok=True)
        npz, _ = _paths(root, cond_id)
        np.savez(npz, images=np.ascontiguousarray(images), **extra)
        return _finish(root, cond_id, dict(meta, storage='array', n=int(len(images))))

    def __init__(self, root, cond_id):
        npz, js = _paths(root, cond_id)
        if not (os.path.exists(npz) and os.path.exists(js)):
            raise FileNotFoundError(f'cache {cond_id} is missing or incomplete under {root}')
        self.meta = json.load(open(js))
        self._z = np.load(npz)
        self.images = self._z['images']

    def __len__(self):
        return len(self.images)

    def __getitem__(self, key):
        return self._z[key]


def open_cache(root, cond_id):
    """Open any cache by reading its storage type from the metadata."""
    _, js = _paths(root, cond_id)
    if not os.path.exists(js):
        raise FileNotFoundError(f'cache {cond_id} is missing or incomplete under {root}')
    st = json.load(open(js)).get('storage')
    return {'bitstream': BitstreamCache, 'container': ContainerCache, 'array': ArrayCache}[st](root, cond_id)


def decode_all(root, cond_id):
    """uint8 [N,H,W,3] of a cached condition, whatever its storage."""
    c = open_cache(root, cond_id)
    return c.images if isinstance(c, ArrayCache) else c.decode_all()


def append_cache_meta(path, rows):
    """Append rows (dicts) to cache_meta.csv, replacing rows of the same cond_id (re-runs)."""
    import pandas as pd
    new = pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_csv(path)
        old = old[~old.cond_id.isin(new.cond_id)]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return new
