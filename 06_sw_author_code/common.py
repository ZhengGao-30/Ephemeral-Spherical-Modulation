"""Local source/runtime and artifact identities for archived-author validation."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import platform
import time

HERE = Path(__file__).resolve().parent
AUTHOR_PINS = {'diffusers': '0.21.4', 'huggingface-hub': '0.24.2',
               'transformers': '4.37.2', 'accelerate': '0.34.2',
               'galois': '0.4.1', 'safetensors': '0.4.5',
               'scipy': '1.13.1', 'tokenizers': '0.15.2'}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    def reject(value):
        raise ValueError('Nonfinite JSON literal: ' + value)
    return json.loads(Path(path).read_text(encoding='utf-8'), parse_constant=reject)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def inventory(root=HERE):
    root = Path(root)
    excluded = {'local-env', 'runs', 'staged', '__pycache__', '.pytest_cache'}
    candidates = list(root.glob('*')) + list((root / 'vendor').rglob('*'))
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(candidates)
            if p.is_file() and not (set(p.relative_to(root).parts) & excluded)
            and p.suffix in {'.py', '.json', '.md', '.txt', '.yaml', '.pbs', '.sh'}}


def source_digest():
    return digest(inventory())


def check_vendor():
    for name, item in read(HERE / 'author-provenance.json')['members'].items():
        if sha(HERE / name) != item['sha256']:
            raise ValueError('Changed author source: ' + name)


def runtime(require_author=False):
    names = sorted(set(AUTHOR_PINS) | {'torch', 'numpy', 'Pillow', 'numba', 'llvmlite'})
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    import torch
    from PIL import features
    result = {'python': platform.python_version(), 'packages': versions,
              'numerics': {'torch_cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
                           'pillow_jpeg': features.version('jpg')}}
    if require_author:
        wrong = {n: {'required': v, 'actual': versions[n]} for n, v in AUTHOR_PINS.items() if versions[n] != v}
        if wrong:
            raise ValueError('Author core environment differs: ' + canonical(wrong))
    return result


def seed(domain, *indices):
    return int.from_bytes(hashlib.sha256(canonical(['sw-author-validation-20260921', domain, *indices]).encode()).digest()[:8], 'little') & ((1 << 63) - 1)


def files(root):
    root = Path(root)
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob('*'))
            if p.is_file() and p != root / 'complete.json'}


def peak_rss():
    if os.name != 'nt':
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if platform.system() == 'Darwin' else 1024))
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
            'PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage',
            'QuotaPeakNonPagedPoolUsage', 'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
    c = Counters(); c.cb = ctypes.sizeof(c)
    get_process = ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype = wintypes.HANDLE
    measure = ctypes.windll.psapi.GetProcessMemoryInfo
    measure.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    measure.restype = wintypes.BOOL
    if not measure(get_process(), ctypes.byref(c), c.cb):
        raise OSError('GetProcessMemoryInfo failed')
    return int(c.PeakWorkingSetSize)


class Attempt:
    def __init__(self, output, identity_sha256=None):
        self.output = Path(output)
        self.identity_sha256 = identity_sha256
    def __enter__(self):
        self.started = time.perf_counter()
        self.data = {'status': 'running', 'runtime': runtime(), 'source_digest': source_digest(),
                     'hostname': platform.node(), 'pbs_job_id': os.environ.get('PBS_JOBID'),
                     'identity_sha256': self.identity_sha256}
        write(self.output / 'attempt.json', self.data)
        return self
    def __exit__(self, kind, error, traceback):
        self.data.update(status='failed' if kind else 'completed', elapsed_seconds=time.perf_counter()-self.started,
                         peak_rss_bytes=peak_rss())
        if kind:
            self.data['error'] = {'type': kind.__name__, 'message': str(error)}
        write(self.output / 'attempt.json', self.data)
        return False


def configure_cache(output):
    cache = Path(output).resolve() / 'library-cache'
    cache.mkdir(parents=True, exist_ok=True)
    os.environ['HF_HOME'] = str(cache)
    os.environ['TRANSFORMERS_CACHE'] = str(cache / 'hub')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
