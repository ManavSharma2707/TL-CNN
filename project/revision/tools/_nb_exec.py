"""Minimal notebook executor used by check_selfcontained.py (run with `python -I`).

Executes the code cells of ONE notebook file in a single namespace. Supports the only magic
the generated notebooks use, `%%writefile <path>`; paths under /kaggle/working are mapped
to --work. Network access is blocked before any cell runs, and the executor verifies that
`revcore` cannot be imported from anywhere (so the notebook has to provide it itself).

usage: python -I _nb_exec.py <notebook.ipynb> --work <dir>
"""
import argparse
import json
import os
import socket
import sys
import traceback


def block_network():
    def refuse(*a, **k):
        raise OSError('network access blocked by check_selfcontained')
    socket.socket.connect = refuse
    socket.socket.connect_ex = refuse
    socket.getaddrinfo = refuse
    socket.create_connection = refuse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('notebook')
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    work = os.path.abspath(a.work)
    os.makedirs(work, exist_ok=True)

    try:
        import revcore  # noqa: F401
    except ImportError:
        pass
    else:
        print('EXEC-ERROR: revcore is importable before the notebook ran', file=sys.stderr)
        return 3
    block_network()

    def mp(path):
        return path.replace('/kaggle/working', work.replace('\\', '/'))

    nb = json.load(open(a.notebook, encoding='utf-8'))
    ns = {'__name__': '__main__'}
    src_root = mp('/kaggle/working/revcore_src')
    for idx, cell in enumerate(nb['cells']):
        if cell['cell_type'] != 'code':
            continue
        src = ''.join(cell['source'])
        if src.startswith('%%writefile '):
            first, _, body = src.partition('\n')
            path = mp(first[len('%%writefile '):].strip())
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'w', encoding='utf-8', newline='\n') as f:
                f.write(body)
            continue
        if src.lstrip().startswith(('%', '!')):
            print(f'EXEC-ERROR: unsupported magic in cell {idx}', file=sys.stderr)
            return 4
        src = src.replace('/kaggle/working', work.replace('\\', '/'))
        try:
            exec(compile(src, f'<cell {idx}>', 'exec'), ns)
        except SystemExit:
            raise
        except BaseException:  # noqa: BLE001
            traceback.print_exc()
            print(f'EXEC-ERROR: cell {idx} raised', file=sys.stderr)
            return 1
    ok = os.path.abspath(sys.modules['revcore'].__file__).startswith(os.path.abspath(src_root))
    print('EXEC-OK revcore-from-notebook' if ok else 'EXEC-ERROR: revcore not from notebook sources')
    return 0 if ok else 5


if __name__ == '__main__':
    sys.exit(main())
