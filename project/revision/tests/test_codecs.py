"""ffmpeg-backed codecs: per-frame sizes, frame counts, F2 / F3 machinery, and loud failure
when ffmpeg or an encoder is missing (no fallbacks, CLAUDE.md section 2)."""
import numpy as np
import pytest
from PIL import Image

from revcore import codecs


def _have_ffmpeg():
    try:
        codecs.find_ffmpeg()
        return True
    except codecs.CodecError:
        return False


needs_ffmpeg = pytest.mark.skipif(not _have_ffmpeg(), reason='ffmpeg not available (set FFMPEG_BIN)')


@pytest.fixture(scope='module')
def frames():
    rng = np.random.RandomState(1)
    base = rng.randint(0, 255, (40, 8, 8, 3)).astype(np.uint8)
    return {r: np.stack([np.array(Image.fromarray(b).resize((r, r), Image.BICUBIC)) for b in base]) for r in (128, 32)}


def test_missing_ffmpeg_raises(monkeypatch):
    monkeypatch.delenv('FFMPEG_BIN', raising=False)
    monkeypatch.setenv('PATH', '')
    with pytest.raises(codecs.CodecError, match='ffmpeg is required'):
        codecs.find_ffmpeg()
    with pytest.raises(codecs.CodecError):
        codecs.assert_ffmpeg(['mjpeg'])


def test_bad_ffmpeg_bin_raises(monkeypatch, tmp_path):
    monkeypatch.setenv('FFMPEG_BIN', str(tmp_path / 'nope'))
    with pytest.raises(codecs.CodecError, match='does not exist'):
        codecs.find_ffmpeg()


@needs_ffmpeg
def test_missing_encoder_raises():
    with pytest.raises(codecs.CodecError, match='lacks required encoder'):
        codecs.assert_ffmpeg(['definitely_not_an_encoder'])
    assert 'mjpeg' in codecs.ffmpeg_encoders()


@needs_ffmpeg
@pytest.mark.parametrize('codec,level', [('mjpeg', 12), ('x264', 30)])
@pytest.mark.parametrize('res', [128, 32])
def test_stream_roundtrip_and_sizes(frames, codec, level, res):
    fr = frames[res]
    stream, sizes, cmd = codecs.ffmpeg_encode_stream(fr, codec, level)
    fmt = codecs.codec_args(codec, level)[1]
    assert len(sizes) == len(fr) and int(sizes.sum()) == len(stream) and (sizes > 0).all()
    dec = codecs.ffmpeg_decode_stream(stream, fmt, res, res, len(fr))
    assert dec.shape == fr.shape and dec.dtype == np.uint8
    assert np.mean([codecs.psnr_uint8(a, b) for a, b in zip(fr, dec)]) > 15
    assert codec in cmd or 'libx264' in cmd or 'mjpeg' in cmd
    # a wrong expected frame count must raise, not truncate
    with pytest.raises(codecs.CodecError, match='expected'):
        codecs.ffmpeg_decode_stream(stream, fmt, res, res, len(fr) + 1)


@needs_ffmpeg
def test_x265_has_no_per_frame_sei_overhead(frames):
    """Without no-info=1 libx265 repeats a ~2.3 KB SEI in every all-intra frame; the sizes of a
    32x32 stream must be far below that."""
    if 'libx265' not in codecs.ffmpeg_encoders():
        pytest.skip('libx265 not available')
    _s, sizes, _c = codecs.ffmpeg_encode_stream(frames[32], 'x265', 30)
    assert sizes.mean() < 1000


@needs_ffmpeg
def test_mjpeg_levels_order_and_wide_limits(frames):
    fr = frames[128]
    bpps = []
    for qv in (2, 8, 31):
        _s, sz, _c = codecs.ffmpeg_encode_stream(fr, 'mjpeg', qv)
        bpps.append(codecs.bpp(sz.mean(), 128, 128))
    assert bpps[0] > bpps[1] > bpps[2]
    assert '-qmax' in codecs.codec_args('mjpeg', 60)[0] and '-qmax' not in codecs.codec_args('mjpeg', 31)[0]
    assert '-qmax' in codecs.codec_args('mjpeg', 31, wide_qlimits=True)[0]
