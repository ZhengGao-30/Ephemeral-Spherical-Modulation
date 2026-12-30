"""Guard the isolated archived-author overlay against a second Torch install."""
import argparse
import importlib
import importlib.metadata as metadata
import json
from pathlib import Path
import sys
import sysconfig


BASE_PREFIX = Path('/path/to/scratch/venvs/iclr-gpu-py311-torch251-cu124')
SW_PREFIX_ROOT = Path('/path/to/scratch/venvs')
MODULES = {'Pillow': 'PIL', 'huggingface-hub': 'huggingface_hub'}
EXTRA_PINS = {'torch': '2.5.1+cu124', 'numpy': '1.26.4', 'Pillow': '10.4.0',
              'numba': '0.60.0', 'llvmlite': '0.43.0'}


def checked_paths(prefix, base_site_file):
    prefix = Path(prefix).resolve()
    if prefix != Path(sys.prefix).resolve() or prefix == Path(sys.base_prefix).resolve():
        raise ValueError('Expected the dedicated active SW virtual environment')
    if prefix.parent != SW_PREFIX_ROOT or not prefix.name.startswith('sw-author-'):
        raise ValueError('Refuse any shared or unrelated virtual environment')
    base_site = Path(Path(base_site_file).read_text(encoding='utf-8').strip()).resolve()
    if not base_site.is_relative_to(BASE_PREFIX) or base_site.name != 'site-packages' or not base_site.is_dir():
        raise ValueError('Expected the exact read-only common CUDA virtualenv site')
    overlay_site = Path(sysconfig.get_paths()['purelib']).resolve()
    if not overlay_site.is_relative_to(prefix) or overlay_site == base_site:
        raise ValueError('Overlay site escapes the dedicated virtual environment')
    return prefix, overlay_site, base_site


def link_base(prefix, base_site_file):
    _, overlay_site, base_site = checked_paths(prefix, base_site_file)
    link = overlay_site / 'esm-common-runtime.pth'
    expected = str(base_site) + '\n'
    if link.exists():
        if link.read_text(encoding='utf-8') != expected:
            raise ValueError('Shared-runtime link differs from exact frozen target')
    else:
        link.write_text(expected, encoding='utf-8')
    return link


def verify(prefix, base_site_file, installed=False):
    _, overlay_site, base_site = checked_paths(prefix, base_site_file)
    link = overlay_site / 'esm-common-runtime.pth'
    if link.read_text(encoding='utf-8') != str(base_site) + '\n':
        raise ValueError('Incorrect shared-runtime link')
    local_paths = [str(Path(p).resolve()) for p in sys.path if p]
    if str(overlay_site) not in local_paths or str(base_site) not in local_paths:
        raise ValueError('Runtime paths do not include both isolated and common sites')
    if local_paths.index(str(overlay_site)) >= local_paths.index(str(base_site)):
        raise ValueError('Archived-author overlay must take precedence over common packages')
    if (overlay_site / 'torch').exists() or list(overlay_site.glob('torch-*.dist-info')):
        raise ValueError('A second Torch installation appeared in the SW overlay')
    import torch
    torch_origin = Path(torch.__file__).resolve()
    if not torch_origin.is_relative_to(base_site):
        raise ValueError('Torch must import from the verified common CUDA environment')
    torch_dist = metadata.distribution('torch')
    torch_metadata_site = Path(torch_dist.locate_file('')).resolve()
    if torch_metadata_site != base_site or torch_dist.version != '2.5.1+cu124':
        raise ValueError('Torch metadata must come from the same verified common CUDA environment')
    if metadata.version('torch') != '2.5.1+cu124' or torch.version.cuda != '12.4':
        raise ValueError('Wrong Torch/CUDA runtime')
    result = {'overlay_site': str(overlay_site), 'base_site': str(base_site),
              'torch_origin': str(torch_origin), 'torch': torch.__version__,
              'torch_metadata_site': str(torch_metadata_site), 'cuda': torch.version.cuda}
    if installed:
        import common
        pins = dict(common.AUTHOR_PINS, **EXTRA_PINS)
        for name, expected in pins.items():
            actual = metadata.version(name)
            dist = metadata.distribution(name)
            metadata_site = Path(dist.locate_file('')).resolve()
            if actual != expected or dist.version != expected:
                raise ValueError(f'{name}: expected {expected}; imported metadata has {actual}')
            module = importlib.import_module(MODULES.get(name, name.replace('-', '_')))
            origin = getattr(module, '__file__', None)
            if not origin:
                raise ValueError(f'{name} did not import from an installed package')
            module_origin = Path(origin).resolve()
            if name == 'torch':
                if metadata_site != base_site or not module_origin.is_relative_to(base_site):
                    raise ValueError('Torch module and metadata must both reside in the common site')
            elif metadata_site not in (overlay_site, base_site) or not module_origin.is_relative_to(metadata_site):
                raise ValueError(f'{name} module and distribution metadata have mismatched or unapproved origins')
            result[name + '_origin'] = str(module_origin)
            result[name + '_metadata_site'] = str(metadata_site)
    return result


def verify_pip_report(path):
    import common
    allowed = {name.lower().replace('_', '-'): version for name, version in
               dict(common.AUTHOR_PINS, **{k: v for k, v in EXTRA_PINS.items() if k != 'torch'}).items()}
    report = json.loads(Path(path).read_text(encoding='utf-8'))
    installed = report.get('install')
    if not isinstance(installed, list):
        raise ValueError('Missing pip install report inventory')
    for item in installed:
        data = item['metadata']
        name = data['name'].lower().replace('_', '-')
        if name not in allowed or data['version'] != allowed[name]:
            raise ValueError(f'Pip installed an unexpected package: {name} {data["version"]}')
    return {'installed_packages': {item['metadata']['name']: item['metadata']['version'] for item in installed}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prefix', type=Path, required=True)
    parser.add_argument('--base-site-file', type=Path, required=True)
    parser.add_argument('--verify-inheritance', action='store_true')
    parser.add_argument('--verify-installed', action='store_true')
    parser.add_argument('--pip-report', type=Path)
    args = parser.parse_args()
    if args.pip_report:
        answer = verify_pip_report(args.pip_report)
    elif args.verify_inheritance or args.verify_installed:
        answer = verify(args.prefix, args.base_site_file, installed=args.verify_installed)
    else:
        answer = {'link': str(link_base(args.prefix, args.base_site_file))}
    print(json.dumps(answer, sort_keys=True))
