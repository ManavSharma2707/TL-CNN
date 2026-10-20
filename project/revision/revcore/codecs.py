"""Image / video codecs used to build the bitstream caches (D-004).

Everything here is deterministic and loud: a missing encoder or a wrong frame count raises
(CLAUDE.md section 2, "fail loudly"); there is no fallback from one codec to another.

The Pillow JPEG path is exactly the v1 `jpeg()` byte pipeline: a float [0,1] tensor is
converted to uint8 by *truncation* (`(x * 255).clip(0, 255).astype(np.uint8)`), encoded with
Pillow at quality q (default subsampling = 4:2:0) and decoded back. Do not "improve" the
rounding -- the cache must reproduce v1 byte for byte.
"""
import io
import os
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, JpegImagePlugin

SAMPLING_NAME = {0: '4:4:4', 1: '4:2:2', 2: '4:2:0'}


class CodecError(RuntimeError):
    pass


# ----------------------------------------------------------------------- uint8 helpers
def tensor_to_uint8(x):
    """v1 conversion of a [C,H,W] or [B,C,H,W] float tensor in [0,1] to uint8 HWC / BHWC
    (truncation, not rounding)."""
    a = x.detach().cpu().numpy() if hasattr(x, 'detach') else np.asarray(x)
    a = (a * 255).clip(0, 255).astype(np.uint8)
    return a.transpose(1, 2, 0) if a.ndim == 3 else a.transpose(0, 2, 3, 1)


def uint8_to_tensor(a):
    """Inverse used when decoding a cache: uint8 HWC -> float32 CHW in [0,1] (v1 jpeg())."""
    import torch
    return torch.from_numpy(a.astype(np.float32) / 255.0).permute(2, 0, 1)


# ------------------------------------------------------------------------------ PIL JPEG
def encode_jpeg_pil(arr, quality, subsampling=None):
    """arr uint8 HxWx3 -> JPEG bytes. subsampling None = Pillow default (4:2:0), 0 = 4:4:4."""
    buf = io.BytesIO()
    kw = {} if subsampling is None else {'subsampling': int(subsampling)}
    Image.fromarray(arr).save(buf, format='JPEG', quality=int(quality), **kw)
    return buf.getvalue()


def jpeg_sampling(blob):
    """Chroma subsampling code read from the JPEG header (0 = 4:4:4, 1 = 4:2:2, 2 = 4:2:0)."""
    with Image.open(io.BytesIO(blob)) as im:
        return JpegImagePlugin.get_sampling(im)


def decode_image(blob):
    """JPEG / WebP / PNG bytes -> uint8 HxWx3 RGB (the v1 decode: Image.open().convert('RGB'))."""
    with Image.open(io.BytesIO(blob)) as im:
        return np.array(im.convert('RGB'))


# --------------------------------------------------------------------------- OpenCV JPEG
def encode_jpeg_cv2(arr, quality):
    import cv2
    ok, enc = cv2.imencode('.jpg', np.ascontiguousarray(arr[:, :, ::-1]),
                           [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise CodecError(f'cv2.imencode failed at quality {quality}')
    return enc.tobytes()


def decode_cv2(blob):
    import cv2
    bgr = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise CodecError('cv2.imdecode failed')
    return np.ascontiguousarray(bgr[:, :, ::-1])


# -------------------------------------------------------------------------------- WebP
def encode_webp(arr, quality, method=4):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format='WEBP', quality=int(quality), method=int(method))
    return buf.getvalue()


# ------------------------------------------------------------------------ quality metrics
def psnr_uint8(a, b):
    """PSNR (dB) between two uint8 images; identical images are capped at 100 dB."""
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 100.0 if mse <= 1e-10 else min(100.0, 10.0 * np.log10(255.0 ** 2 / mse))


def ssim_uint8(a, b):
    """Mean SSIM over RGB channels (Wang et al. 2004, 7x7 uniform window, K1=.01, K2=.03),
    same defaults as skimage.metrics.structural_similarity(channel_axis=-1, data_range=255).
    Self-contained (scipy only) so it works in every notebook."""
    from scipy.ndimage import uniform_filter
    x, y = a.astype(np.float64), b.astype(np.float64)
    win, c1, c2 = 7, (0.01 * 255) ** 2, (0.03 * 255) ** 2
    npx = win * win
    cov_norm = npx / (npx - 1.0)
    vals = []
    for c in range(x.shape[2]):
        xc, yc = x[:, :, c], y[:, :, c]
        ux, uy = uniform_filter(xc, win), uniform_filter(yc, win)
        uxx, uyy, uxy = uniform_filter(xc * xc, win), uniform_filter(yc * yc, win), uniform_filter(xc * yc, win)
        vx, vy, vxy = cov_norm * (uxx - ux * ux), cov_norm * (uyy - uy * uy), cov_norm * (uxy - ux * uy)
        s = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux ** 2 + uy ** 2 + c1) * (vx + vy + c2))
        pad = (win - 1) // 2
        vals.append(s[pad:-pad, pad:-pad].mean())
    return float(np.mean(vals))


# ------------------------------------------------------------------------------ ffmpeg
def find_ffmpeg():
    """Path of the ffmpeg binary: $FFMPEG_BIN if set (explicit), else ffmpeg on PATH. No
    other lookup and no fallback to a different tool."""
    explicit = os.environ.get('FFMPEG_BIN')
    if explicit:
        if not os.path.isfile(explicit):
            raise CodecError(f'FFMPEG_BIN={explicit!r} does not exist')
        return explicit
    path = shutil.which('ffmpeg')
    if not path:
        raise CodecError('ffmpeg is required for the video-codec caches but was not found on '
                         'PATH (set FFMPEG_BIN to its location). There is no fallback codec.')
    return path


def _run(cmd, **kw):
    p = subprocess.run(cmd, capture_output=True, **kw)
    if p.returncode != 0:
        raise CodecError(f'command failed ({p.returncode}): {" ".join(map(str, cmd))}\n'
                         + p.stderr.decode('utf-8', 'replace')[-1500:])
    return p


def ffmpeg_version():
    out = subprocess.run([find_ffmpeg(), '-version'], capture_output=True, text=True).stdout
    return out.splitlines()[0] if out else 'unknown'


def ffmpeg_encoders():
    out = subprocess.run([find_ffmpeg(), '-hide_banner', '-encoders'], capture_output=True, text=True).stdout
    names = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and line.startswith(' V'):
            names.add(parts[1])
    return names


def assert_ffmpeg(encoders=()):
    """Raise CodecError unless ffmpeg exists and offers every named encoder."""
    ver = ffmpeg_version()
    have = ffmpeg_encoders()
    missing = [e for e in encoders if e not in have]
    if missing:
        raise CodecError(f'ffmpeg ({ver}) lacks required encoder(s): {missing}')
    return ver


# codec name -> (encoder args, elementary-stream format for -f)
VIDEO_CODECS = {
    'mjpeg': ('mjpeg', 'mjpeg'),
    'x264': ('libx264', 'h264'),
    'x265': ('libx265', 'hevc'),
}


def codec_args(codec, level, wide_qlimits=False):
    """ffmpeg output arguments of CONDITIONS section 3 for one codec level, and the
    elementary-stream format. `level` is qscale for mjpeg and the CRF for x264 / x265."""
    if codec == 'mjpeg':
        qv = int(level)
        a = ['-c:v', 'mjpeg', '-pix_fmt', 'yuvj420p', '-q:v', str(qv)]
        if qv > 31 or wide_qlimits:
            a += ['-qmin', '1', '-qmax', '255']      # F2: qscale above the usual 31 ceiling
        return a, 'mjpeg'
    if codec == 'x264':
        return ['-c:v', 'libx264', '-preset', 'medium', '-x264-params', 'keyint=1:scenecut=0',
                '-pix_fmt', 'yuv420p', '-crf', str(int(level))], 'h264'
    if codec == 'x265':
        # no-info=1: without it libx265 repeats its ~2.3 KB version/options SEI in every
        # all-intra frame, which would dominate the bitrate of 32x32 and 128x128 frames (S01).
        return ['-c:v', 'libx265', '-preset', 'medium', '-x265-params', 'keyint=1:log-level=error:no-info=1',
                '-pix_fmt', 'yuv420p', '-crf', str(int(level))], 'hevc'
    raise CodecError(f'unknown video codec {codec!r}')


def ffmpeg_encode_stream(frames, codec, level, workdir=None, wide_qlimits=False):
    """Encode uint8 frames [N,H,W,3] as ONE all-intra elementary stream.

    Returns (stream_bytes, per_frame_sizes[int64 N], command_string). Per-frame sizes come
    from the demuxed packets (`-c copy -f framecrc`, ffmpeg only) and must add up to the
    stream size and equal N, else CodecError."""
    ff = find_ffmpeg()
    frames = np.ascontiguousarray(frames)
    n, h, w, _ = frames.shape
    args, fmt = codec_args(codec, level, wide_qlimits)
    with tempfile.TemporaryDirectory(dir=workdir) as td:
        raw, out = os.path.join(td, 'in.rgb'), os.path.join(td, 'out.bin')
        with open(raw, 'wb') as f:
            f.write(frames.tobytes())
        cmd = [ff, '-y', '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
               '-s', f'{w}x{h}', '-r', '25', '-i', raw, *args, '-f', fmt, out]
        _run(cmd)
        stream = open(out, 'rb').read()
        sizes = packet_sizes(stream, fmt)
    if len(sizes) != n:
        raise CodecError(f'{codec} level {level}: encoder produced {len(sizes)} packets for {n} frames')
    if int(sizes.sum()) != len(stream):
        raise CodecError(f'{codec} level {level}: packet sizes ({int(sizes.sum())}) != stream bytes ({len(stream)})')
    return stream, sizes, ' '.join(cmd[:1] + [a if os.sep not in a else '<tmp>' for a in cmd[1:]])


def packet_sizes(stream, fmt):
    """Per-packet byte sizes of an elementary stream via `ffmpeg -c copy -f framecrc`."""
    ff = find_ffmpeg()
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, 's.bin')
        with open(p, 'wb') as f:
            f.write(stream)
        out = _run([ff, '-hide_banner', '-loglevel', 'error', '-f', fmt, '-i', p, '-c', 'copy',
                    '-f', 'framecrc', '-']).stdout.decode()
    sizes = []
    for line in out.splitlines():
        if line.startswith('#') or not line.strip():
            continue
        # stream, dts, pts, duration, size, crc
        sizes.append(int(line.split(',')[4]))
    return np.asarray(sizes, dtype=np.int64)


def ffmpeg_decode_stream(stream, fmt, h, w, expected_frames):
    """Decode an elementary stream to uint8 [N,H,W,3] (rgb24). Asserts the frame count."""
    ff = find_ffmpeg()
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, 's.bin')
        with open(p, 'wb') as f:
            f.write(stream)
        raw = _run([ff, '-hide_banner', '-loglevel', 'error', '-f', fmt, '-i', p,
                    '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']).stdout
    per = h * w * 3
    if len(raw) % per != 0 or len(raw) // per != expected_frames:
        raise CodecError(f'decoded {len(raw) / per:.2f} frames, expected {expected_frames}')
    return np.frombuffer(raw, np.uint8).reshape(expected_frames, h, w, 3)


# ------------------------------------------------- single-image round trips (native-resolution conditions, X6)
def jpeg_roundtrip(arr, quality):
    """uint8 HxWx3 -> Pillow JPEG at `quality` (default 4:2:0) -> uint8 HxWx3."""
    return decode_image(encode_jpeg_pil(arr, quality))


def webp_roundtrip(arr, quality, method=4):
    return decode_image(encode_webp(arr, quality, method))


def mjpeg_roundtrip(arr, qscale):
    """One frame through ffmpeg's MJPEG encoder (`-q:v qscale`, yuvj420p) and back. Odd sizes are padded by
    ffmpeg's encoder; the decoded frame has the input size. No fallback: ffmpeg must exist."""
    ff = find_ffmpeg()
    h, w, _ = arr.shape
    args, _fmt = codec_args('mjpeg', qscale)
    enc = subprocess.run([ff, '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                          '-s', f'{w}x{h}', '-i', 'pipe:0', *args, '-frames:v', '1', '-f', 'mjpeg', 'pipe:1'],
                         input=np.ascontiguousarray(arr).tobytes(), capture_output=True)
    if enc.returncode != 0 or not enc.stdout:
        raise CodecError(f'ffmpeg mjpeg encode failed ({enc.returncode}): ' + enc.stderr.decode('utf-8', 'replace')[-500:])
    return decode_image(enc.stdout)


def ffmpeg_decode_stream_to_memmap(stream, fmt, h, w, expected_frames, path):
    """Decode an elementary stream through ffmpeg's stdout straight into a file and return it as a
    read-only uint8 memmap [N,H,W,3] (the bank decodes a container condition once; DataLoader
    workers then index the memmap). Asserts the frame count."""
    ff = find_ffmpeg()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, 's.bin')
        with open(p, 'wb') as f:
            f.write(stream)
        with open(path, 'wb') as out:
            r = subprocess.run([ff, '-hide_banner', '-loglevel', 'error', '-f', fmt, '-i', p,
                                '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=out, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise CodecError(f'ffmpeg decode failed ({r.returncode}): ' + r.stderr.decode('utf-8', 'replace')[-1500:])
    per = h * w * 3
    size = os.path.getsize(path)
    if size % per != 0 or size // per != expected_frames:
        raise CodecError(f'decoded {size / per:.2f} frames, expected {expected_frames}')
    return np.memmap(path, dtype=np.uint8, mode='r', shape=(expected_frames, h, w, 3))


def bpp(total_bytes_per_image, h, w):
    return 8.0 * float(total_bytes_per_image) / (h * w)
