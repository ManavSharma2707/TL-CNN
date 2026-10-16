"""Print the sha256 over revcore/**/*.py (sorted, newline-normalised).

Standalone on purpose: this is an independent re-implementation of
revcore.env.compute_sha so that the notebook-embedded copy can be cross-checked.
usage: python tools/bundle_sha.py [package_dir]
"""
import hashlib
import os
import sys


def bundle_sha(pkg_dir):
    entries = []
    for root, dirs, files in os.walk(pkg_dir):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        for f in files:
            if f.endswith('.py'):
                full = os.path.join(root, f)
                entries.append((os.path.relpath(full, pkg_dir).replace(os.sep, '/'), full))
    h = hashlib.sha256()
    for rel, full in sorted(entries):
        data = open(full, 'rb').read().replace(b'\r\n', b'\n').rstrip(b'\n') + b'\n'
        h.update(rel.encode('utf-8') + b'\0' + data + b'\0')
    return h.hexdigest()


if __name__ == '__main__':
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pkg = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, 'revcore')
    print(bundle_sha(pkg))
