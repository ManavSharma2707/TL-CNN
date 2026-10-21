"""Environment capture (X15) and the revcore source hash."""
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys

PKG_DIR = os.path.dirname(os.path.abspath(__file__))


def compute_sha(pkg_dir=None):
    """sha256 over every `*.py` below the package directory: files sorted by posix relative
    path; each contributes relpath, NUL, newline-normalised bytes, NUL. Must stay identical
    to tools/bundle_sha.py."""
    pkg_dir = pkg_dir or PKG_DIR
    entries = []
    for root, dirs, files in os.walk(pkg_dir):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        for f in files:
            if f.endswith('.py'):
                full = os.path.join(root, f)
                rel = os.path.relpath(full, pkg_dir).replace(os.sep, '/')
                entries.append((rel, full))
    h = hashlib.sha256()
    for rel, full in sorted(entries):
        data = open(full, 'rb').read().replace(b'\r\n', b'\n').rstrip(b'\n') + b'\n'
        h.update(rel.encode('utf-8') + b'\0' + data + b'\0')
    return h.hexdigest()


def revcore_sha():
    return compute_sha(PKG_DIR)


def _ver(modname):
    try:
        m = __import__(modname)
        return getattr(m, '__version__', 'unknown')
    except Exception as e:  # noqa: BLE001 - report, don't hide
        return f'MISSING ({type(e).__name__})'


def _cmd(args, timeout=20):
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or r.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return f'unavailable ({type(e).__name__}: {e})'


def capture_env():
    import torch
    info = {
        'python': sys.version.replace('\n', ' '),
        'platform': platform.platform(),
        'cpu_count': os.cpu_count(),
        'torch': torch.__version__,
        'torchvision': _ver('torchvision'),
        'timm': _ver('timm'),
        'numpy': _ver('numpy'),
        'pandas': _ver('pandas'),
        'scipy': _ver('scipy'),
        'sklearn': _ver('sklearn'),
        'opencv': _ver('cv2'),
        'cuda_available': torch.cuda.is_available(),
        'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(),
        'gpus': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        'kaggle_docker_image': os.environ.get('KAGGLE_DOCKER_IMAGE'),
        'revcore_sha': revcore_sha(),
        'smoke': os.environ.get('REVCORE_SMOKE', '0'),
    }
    try:
        import PIL
        from PIL import features
        info['pillow'] = PIL.__version__
        info['libjpeg_turbo'] = features.version('jpg')
        info['libjpeg_turbo_flag'] = bool(features.check_feature('libjpeg_turbo'))
        info['webp'] = features.version('webp')
    except Exception as e:  # noqa: BLE001
        info['pillow'] = f'MISSING ({type(e).__name__})'
    if os.path.exists('/etc/os-release'):
        info['os_release'] = open('/etc/os-release').read().replace('\n', '; ')
    ff = shutil.which('ffmpeg')
    info['ffmpeg_path'] = ff
    if ff:
        out = _cmd([ff, '-version']).splitlines()
        info['ffmpeg_version'] = out[0] if out else ''
        info['ffmpeg_configuration'] = next((l for l in out if l.startswith('configuration:')), '')
    else:
        info['ffmpeg_version'] = None
    if torch.cuda.is_available():
        smi = _cmd(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'])
        info['nvidia_driver'] = smi
    info['compute_env'] = os.environ.get('REVCORE_COMPUTE_ENV', 'kaggle')          # kaggle | aws
    info['instance_type'] = os.environ.get('REVCORE_INSTANCE_TYPE', '')
    info['num_workers'] = int(os.environ.get('REVCORE_NUM_WORKERS', '2'))
    info['env_id'] = env_id(software_table())
    return info


ENV_ID_KEYS = ('python', 'torch', 'torchvision', 'timm', 'numpy', 'pandas', 'scipy', 'sklearn', 'opencv', 'pillow',
               'cuda', 'cudnn', 'libjpeg_turbo', 'webp')


def software_table():
    """The version table the environment id is hashed from (same values as in env.json, cheaper to collect)."""
    import torch
    t = {'python': sys.version.replace(chr(10), ' '), 'torch': torch.__version__}
    for mod, key in (('torchvision', 'torchvision'), ('timm', 'timm'), ('numpy', 'numpy'), ('pandas', 'pandas'),
                     ('scipy', 'scipy'), ('sklearn', 'sklearn'), ('cv2', 'opencv')):
        t[key] = _ver(mod)
    t['cuda'], t['cudnn'] = torch.version.cuda, torch.backends.cudnn.version()
    try:
        import PIL
        from PIL import features
        t['pillow'], t['libjpeg_turbo'], t['webp'] = PIL.__version__, features.version('jpg'), features.version('webp')
    except Exception as e:  # noqa: BLE001
        t['pillow'] = f'MISSING ({type(e).__name__})'
    return t


def env_id(info):
    """Short hash of the library / CUDA version table: equal ids = same software environment (X15)."""
    import hashlib
    blob = '|'.join(f'{k}={info.get(k)}' for k in ENV_ID_KEYS)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def write_env_json(path):
    info = capture_env()
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as f:
        json.dump(info, f, indent=2, default=str)
    return info
