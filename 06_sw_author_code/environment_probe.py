"""Pinned, isolated runtime and F32 assets: used before and after every PBS attempt."""
import argparse,sys,sysconfig
from pathlib import Path
import common,capture,environment_setup

def probe(prefix,model):
    prefix=Path(prefix).resolve()
    if Path(sys.prefix).resolve()!=prefix or prefix==Path(sys.base_prefix).resolve():raise ValueError('Require dedicated author overlay venv')
    if not str(prefix).startswith('/path/to/scratch/venvs/sw-author-'):raise ValueError('Refuse common ESM environment')
    link=Path(sysconfig.get_paths()['purelib'])/'esm-common-runtime.pth'
    inherited=environment_setup.verify(prefix,link,installed=True)
    runtime=common.runtime(require_author=True)
    expected={'torch':'2.5.1+cu124','numpy':'1.26.4','Pillow':'10.4.0','numba':'0.60.0','llvmlite':'0.43.0'}
    if not runtime['python'].startswith('3.11.') or runtime['numerics']['torch_cuda']!='12.4':raise ValueError('Wrong declared CUDA Python/Torch choice')
    if any(runtime['packages'].get(k)!=v for k,v in expected.items()):raise ValueError('Wrong declared supplementary numerical package choice')
    return {'schema':'sw-isolated-author-environment-v1','source_digest':common.source_digest(),'python':str(Path(sys.executable).absolute()),
        'prefix':str(prefix),'base_prefix':str(Path(sys.base_prefix).resolve()),'runtime':runtime,'model':capture.model_identity(model),
        'package_origins':inherited,
        'requirements_sha256':common.sha(common.HERE/'requirements-author-core.txt')}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prefix',type=Path,required=True);p.add_argument('--model',type=Path,required=True);a=p.parse_args()
    print(common.canonical(probe(a.prefix,a.model)))
