"""Dataset layout resolution: nested duplicate folders (seen in the Tiny-ImageNet mirror) resolve to
the outermost one; unrelated duplicates stay an error."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from revcore import config, data  # noqa: E402


def _touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, 'w').write('x')


def test_nested_duplicate_resolves_to_outermost(tmp_path):
    _touch(str(tmp_path / 'tiny-imagenet-200' / 'wnids.txt'))
    _touch(str(tmp_path / 'tiny-imagenet-200' / 'tiny-imagenet-200' / 'wnids.txt'))
    assert data.tin_layout(str(tmp_path)) == str(tmp_path / 'tiny-imagenet-200')


def test_unrelated_duplicates_still_fail(tmp_path):
    _touch(str(tmp_path / 'a' / 'wnids.txt'))
    _touch(str(tmp_path / 'b' / 'wnids.txt'))
    with pytest.raises(config.InputNotFound):
        data.tin_layout(str(tmp_path))


def test_imagecorruptions_all_common_corruptions_run():
    """glass_blur and fog broke on numpy 2 / scikit-image 0.2x (R01b run); the shim fixes both."""
    pytest.importorskip('imagecorruptions')
    import numpy as np
    from revcore import extbuild
    extbuild.patch_imagecorruptions()
    extbuild.patch_imagecorruptions()                       # idempotent
    from imagecorruptions import corrupt, get_corruption_names
    img = np.random.RandomState(0).randint(0, 255, (96, 96, 3)).astype(np.uint8)
    names = list(get_corruption_names('common'))
    assert len(names) == 15
    for c in names:
        for sev in (1, 5):
            out = np.asarray(corrupt(img, corruption_name=c, severity=sev))
            assert out.shape[:2] == img.shape[:2], (c, sev)


def _stl_png_dir(tmp_path, n=20, with_labels=True, one_based=True):
    import numpy as np
    from PIL import Image
    d = tmp_path / 'stl10' / 'test_images'
    d.mkdir(parents=True)
    rng = np.random.RandomState(0)
    for i in range(1, n + 1):
        Image.fromarray(rng.randint(0, 255, (96, 96, 3)).astype('uint8')).save(d / f'test_image_png_{i}.png')
    if with_labels:
        y = (np.arange(n) % 10) + (1 if one_based else 0)
        (tmp_path / 'stl10' / 'test_y.csv').write_text(chr(10).join(str(v) for v in y))
    return str(tmp_path / 'stl10')


def test_stl10_flat_png_layout_with_label_csv(tmp_path):
    root = _stl_png_dir(tmp_path)
    x, y, names = data.stl10_test(root)
    assert x.shape == (20, 96, 96, 3) and list(y[:3]) == [0, 1, 2] and len(names) == 10
    # numeric (not lexicographic) image order: image 10 comes after image 9
    assert y[9] == 9


def test_stl10_flat_png_without_labels_fails_loudly(tmp_path):
    root = _stl_png_dir(tmp_path, with_labels=False)
    with pytest.raises(config.InputNotFound, match='label file'):
        data.stl10_test(root)


def test_preflight_stl10_requires_labels(tmp_path, monkeypatch):
    from revcore import preflight
    monkeypatch.setenv('REVCORE_INPUT', str(tmp_path))
    unl = tmp_path / 'stl10' / 'test_images'                      # the first public copy: images only
    unl.mkdir(parents=True)
    (unl / 'test_image_png_1.png').write_bytes(b'x')
    with pytest.raises(config.InputNotFound, match='no test labels'):
        preflight._stl10()
    b = tmp_path / 'stl10labeled' / 'stl10_binary'                  # a labelled binary release
    b.mkdir(parents=True)
    (b / 'test_X.bin').write_bytes(b'x')
    (b / 'test_y.bin').write_bytes(b'x')
    monkeypatch.setenv('REVCORE_INPUT', str(tmp_path / 'stl10labeled'))
    assert 'binary release with labels' in preflight._stl10()
