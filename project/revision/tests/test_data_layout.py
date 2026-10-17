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
