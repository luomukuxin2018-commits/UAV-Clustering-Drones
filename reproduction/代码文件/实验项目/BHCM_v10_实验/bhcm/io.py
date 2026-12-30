"""Strict JSON, append-only records, environment and provenance helpers."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TZ = datetime.timezone(datetime.timedelta(hours=8))

def now():
    return datetime.datetime.now(TZ).isoformat(timespec='seconds')

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')

def append(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())

def read_jsonl(path):
    path = Path(path)
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()] if path.exists() else []

def log(folder, message):
    with (Path(folder) / 'run_log.md').open('a', encoding='utf-8') as f:
        f.write(f'{now()}  {message}\n\n')

def read_config(folder):
    folder = Path(folder)
    if sha(folder / 'config.json') != (folder / 'config.sha256').read_text().strip():
        raise RuntimeError('Frozen configuration SHA-256 mismatch')
    return json.loads((folder / 'config.json').read_text(encoding='utf-8'))

def freeze(folder, config):
    folder = Path(folder)
    for sub in ['raw', 'summary', 'figures']:
        (folder / sub).mkdir(parents=True, exist_ok=True)
    if (folder / 'config.json').exists():
        if read_config(folder) != config:
            raise RuntimeError('Refusing to change frozen configuration')
        return
    dump(folder / 'config.json', config)
    (folder / 'config.sha256').write_text(sha(folder / 'config.json') + '\n', encoding='ascii')
    log(folder, '冻结 config.json；SHA-256=' + sha(folder / 'config.json'))

def environment(workers):
    import numpy, scipy, matplotlib, psutil
    cpu = subprocess.check_output(['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_Processor).Name'], text=True).strip()
    return {'recorded': now(), 'host': platform.node(), 'cpu': cpu, 'physical_cores': psutil.cpu_count(logical=False),
            'logical_cores': psutil.cpu_count(), 'memory_bytes': psutil.virtual_memory().total,
            'os': platform.platform(), 'python': sys.version, 'executable': sys.executable,
            'processes': workers, 'thread_env': {k: os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']},
            'numpy': numpy.__version__, 'scipy': scipy.__version__, 'matplotlib': matplotlib.__version__,
            'pip_freeze': subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True).splitlines()}
