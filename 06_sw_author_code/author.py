"""Import unchanged author files; instantiate new signatures, never load pickles."""
import importlib.util
import random
from pathlib import Path
import numpy as np
import torch
import common


def load(name):
    common.check_vendor()
    spec = importlib.util.spec_from_file_location('archived_sw_' + name, common.HERE / 'vendor' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def signature(index, output, device='cpu', dimensions=None):
    if type(index) is not int or index not in (0, 1, 9001):
        raise ValueError('Unknown fixed signature index')
    dims = dimensions or dict(N=31, lm=512, lr=512, t=1, K_len=128, latent_shape=(4, 64, 64))
    python_seed = common.seed('signature-python', index)
    numpy_seed = common.seed('signature-numpy', index) % (2**32)
    old_python, old_numpy = random.getstate(), np.random.get_state()
    try:
        random.seed(python_seed); np.random.seed(numpy_seed)
        obj = load('spherical_watermark').SphericalCodes(from_file='', keys_path=str(Path(output) / 'fresh-signature'),
                    batch_size=1, device=device, P=None, **dims)
    finally:
        random.setstate(old_python); np.random.set_state(old_numpy)
    return obj, {'signature_index': index, 'python_seed': python_seed, 'numpy_seed': numpy_seed,
                 'dimensions': dims, 'device': device, 'constructor': 'unchanged archived SphericalCodes.__init__',
                 'loaded_pickle': False, 'generated_pickle': obj.from_file + '.pkl'}


def torch_seed(value, device):
    devices = [torch.cuda.current_device()] if str(device).startswith('cuda') else []
    context = torch.random.fork_rng(devices=devices)
    class Seeded:
        def __enter__(self):
            context.__enter__(); torch.manual_seed(value)
        def __exit__(self, *args):
            return context.__exit__(*args)
    return Seeded()


def message(signature_index, caption_index, device):
    generator = torch.Generator(device='cpu').manual_seed(common.seed('message', signature_index, caption_index))
    return torch.randint(0, 2, (1, 512), generator=generator).to(device)


def snapshot(scheduler):
    def convert(value):
        if isinstance(value, torch.Tensor):
            return convert(value.detach().cpu().tolist())
        if isinstance(value, np.ndarray):
            return convert(value.tolist())
        if isinstance(value, (tuple, list)):
            return [convert(x) for x in value]
        if isinstance(value, dict):
            return {str(k): sorted(v) if k == '_use_default_values' else convert(v) for k, v in value.items()}
        if isinstance(value, np.generic):
            return convert(value.item())
        if isinstance(value, float) and not np.isfinite(value):
            return {'nonfinite_float': str(value)}
        return value
    fields = ('timesteps', 'sigmas', 'betas', 'alphas', 'alphas_cumprod', 'init_noise_sigma',
              'initial_alpha_cumprod', 'final_alpha_cumprod', 'num_inference_steps')
    return {'class': type(scheduler).__name__, 'config': convert(dict(scheduler.config)),
            'state': {n: convert(getattr(scheduler, n)) if hasattr(scheduler, n) else None for n in fields}}


def roundtrip(output, index=0, device='cpu'):
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    common.runtime(require_author=True)
    torch.set_num_threads(2)
    with common.Attempt(output) as attempt:
        obj, identity = signature(index, output, device)
        truth = message(index, 0, device)
        with torch_seed(common.seed('roundtrip-padding-radii', index), device):
            source = obj.embed_watermark(truth)
        recovered = obj.extract_watermark(source)
        if source.shape != (1, 4, 64, 64) or source.dtype != torch.float32 or not torch.isfinite(source).all():
            raise ValueError('Malformed full-size author source')
        if not torch.equal(recovered, truth.to(recovered)):
            raise ValueError('Full-size actual author roundtrip failed')
        np.savez_compressed(output / 'roundtrip.npz', source=source.detach().cpu().numpy(),
                            message=truth.cpu().numpy(), prediction=recovered.cpu().numpy(), K=obj.K.cpu().numpy())
        common.write(output / 'signature.json', identity)
        common.write(output / 'result.json', {'status': 'pass', 'payload_bits': 512, 'latent_coordinates': 16384,
                     'bit_accuracy': 1.0, 'exact': True, 'T_shape': list(obj.T.shape), 'T_inv_shape': list(obj.T_inv.shape),
                     'author_constructor_and_methods': True, 'device': device})
    common.write(output / 'complete.json', {'status': 'complete', 'files': common.files(output)})


def tensor_sha(value):
    import hashlib
    value = value.detach().reshape(-1)
    digest = hashlib.sha256()
    for offset in range(0, value.numel(), 1024 * 1024):
        block = value[offset:offset + 1024 * 1024].cpu().contiguous().numpy()
        digest.update(block.tobytes())
    return digest.hexdigest()


def signature_binding(obj, record):
    return {'schema': 'sw-actual-signature-v1', 'record': record,
            'matrix_sha256': {name: tensor_sha(getattr(obj, name)) for name in ('T', 'T_inv', 'K', 'K_inv')},
            'shapes': {name: list(getattr(obj, name).shape) for name in ('T', 'T_inv', 'K', 'K_inv')}}
