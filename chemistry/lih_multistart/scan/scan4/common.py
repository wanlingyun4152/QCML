"""Small I/O and provenance helpers. No calculation dependency imported here."""
from pathlib import Path
import datetime
import hashlib
import importlib
import json
import os
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'qcml_uccsd_scan_stage4_v1'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    # Separate temporary name also makes simultaneous monitoring safe.
    fd, tmp = tempfile.mkstemp(prefix='.' + p.name + '.', dir=str(p.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def checked(path, expected=None, cap=64*1024**2):
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError('Missing/nonregular/symlink input: ' + str(p))
    if p.stat().st_size > cap:
        raise ValueError('Input file size limit: ' + str(p))
    actual = sha(p)
    if expected is not None and actual != expected:
        raise ValueError('Input hash mismatch: ' + str(p))
    return actual

def safe_parent(path, protected):
    p = Path(path).expanduser().resolve()
    for r in protected:
        r = Path(r).expanduser().resolve()
        if p == r or r in p.parents:
            raise ValueError('Output is inside protected tree: ' + str(r))
    p.mkdir(parents=True, exist_ok=True)
    return p

def own_hashes():
    paths = [ROOT/'scan_stage4.py', ROOT/'backend_lock.json', ROOT/'reference_lock.json']
    paths += list((ROOT/'scan4').glob('*.py'))
    paths += list((ROOT/'tests').glob('*.py'))
    paths += list((ROOT/'scripts').glob('*'))
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths) if p.is_file()}

def check_backend(package):
    p = Path(package).expanduser().resolve()
    for rel, h in read(ROOT/'backend_lock.json').items():
        checked(p/rel, h)
    return p

def load_backend(package):
    p = check_backend(package)
    sys.dont_write_bytecode = True
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
    for name in ('qsector', 'qsector.algebra', 'qsector.sector', 'qsector.ansatz'):
        m = importlib.import_module(name)
        if p not in Path(m.__file__).resolve().parents:
            raise RuntimeError('Another qsector module was already imported: ' + str(m.__file__))
    return p

def locked_plan(suite):
    p = Path(suite).expanduser().resolve()
    plan = read(p/'plan.json')
    if plan['code_sha256'] != own_hashes():
        raise RuntimeError('Scan code changed after prepare; do not bypass hashes')
    check_backend(plan['backend_package'])
    checked(Path(plan['reference_suite'])/'plan.json', plan['reference_plan_sha256'])
    return plan

def bounded_npz(path, cap=128*1024**2):
    import numpy as np
    with zipfile.ZipFile(path) as z:
        if sum(m.file_size for m in z.infolist()) > cap:
            raise ValueError('NPZ expanded-size limit')
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}

def environment():
    import platform
    data = {'python': sys.version, 'executable': sys.executable,
            'platform': platform.platform(), 'modules': {}}
    for name in ('numpy', 'scipy', 'pyscf'):
        try:
            m = importlib.import_module(name)
            data['modules'][name] = {'ok': True, 'version': str(m.__version__)}
        except Exception as exc:
            data['modules'][name] = {'ok': False, 'error': repr(exc)}
    data['ready'] = all(v['ok'] for v in data['modules'].values())
    return data

def set_threads(n):
    if not 1 <= n <= 16:
        raise ValueError('threads must be 1..16')
    from pyscf import lib
    lib.num_threads(n)
