"""Record archived author calls without replacing their numerical methods."""
from pathlib import Path
from unittest.mock import patch
import time
import numpy as np
import torch
from PIL import Image
import author
import common


def save_tensor(path, value):
    a = value.detach().cpu().numpy()
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite tensor: ' + str(path))
    np.save(path, a, allow_pickle=False)


class PosteriorRecorder:
    def __init__(self, distribution, output):
        self.distribution, self.output = distribution, output
        save_tensor(self.output / 'posterior-parameters.npy', distribution.parameters)
    def __getattr__(self, name):
        return getattr(self.distribution, name)
    def sample(self, *args, **kwargs):
        value = self.distribution.sample(*args, **kwargs)
        save_tensor(self.output / 'posterior-sample.npy', value)
        return value


class VaeRecorder:
    def __init__(self, vae, recorder):
        self.vae, self.recorder = vae, recorder
    def __getattr__(self, name):
        return getattr(self.vae, name)
    def encode(self, value, *args, **kwargs):
        save_tensor(self.recorder.output / 'vae-input.npy', value)
        result = self.vae.encode(value, *args, **kwargs)
        result.latent_dist = PosteriorRecorder(result.latent_dist, self.recorder.output)
        return result


class PipeRecorder:
    def __init__(self, pipe):
        object.__setattr__(self, '_pipe', pipe)
        object.__setattr__(self, 'output', None)
        object.__setattr__(self, 'mode', None)
        object.__setattr__(self, 'flag', None)
    def __getattr__(self, name):
        if name == 'vae':
            return VaeRecorder(self._pipe.vae, self)
        return getattr(self._pipe, name)
    def __setattr__(self, name, value):
        if name in ('output', 'mode', 'flag'):
            object.__setattr__(self, name, value)
        else:
            setattr(self._pipe, name, value)
    def __call__(self, *args, **kwargs):
        save_tensor(self.output / ('model-input.npy' if self.mode == 'generation' else 'scaled-posterior.npy'), kwargs['latents'])
        result = self._pipe(*args, **kwargs)
        common.write(self.output / 'scheduler.json', author.snapshot(self._pipe.scheduler))
        if self.mode == 'generation':
            flags = result.nsfw_content_detected
            if flags is None or len(flags) != 1 or not isinstance(flags[0], (bool, np.bool_)):
                raise ValueError('No trustworthy safety decision')
            self.flag = bool(flags[0])
        return result


def model_identity(path):
    path = Path(path).resolve(); pin = common.read(path / 'model-pin.json')
    expected = common.read(common.HERE / 'model-pin-reference.json')
    if pin != expected:
        raise ValueError('Require exact pinned original float32 SD1.5 model manifest')
    from safetensors import safe_open
    for name, digest in pin['files'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts or '\\' in name or ':' in name:
            raise ValueError('Unsafe model path')
        if common.sha(path / name) != digest:
            raise ValueError('Wrong model file: ' + name)
        if name.endswith('.safetensors'):
            with safe_open(path / name, framework='pt', device='cpu') as f:
                for key in f.keys():
                    if f.get_slice(key).get_dtype() not in ('F32', 'I64', 'I32', 'BOOL'):
                        raise ValueError('Non-float32 checkpoint tensor: ' + name + ':' + key)
    return {'manifest_sha256': common.sha(path/'model-pin.json'), 'content_sha256': common.digest(pin['files']), 'pin': pin}


def restore_checker(checker, device):
    checker = checker.to(device=device, dtype=torch.float32)
    parameters, buffers = list(checker.parameters()), list(checker.buffers())
    if not parameters or any(t.device != torch.device(device) for t in parameters + buffers):
        raise ValueError('Restored safety checker device differs from assigned pipeline device')
    if any(t.is_floating_point() and t.dtype != torch.float32 for t in parameters + buffers):
        raise ValueError('Restored safety checker must use float32')
    return checker


def backend(model_path, device):
    module = author.load('SD_Unet')
    loader = module.StableDiffusionPipeline.from_pretrained
    saved = {}
    def local_loader(path, **kwargs):
        pipe = loader(path, local_files_only=True, use_safetensors=True, **kwargs)
        saved['safety_checker'], saved['feature_extractor'] = pipe.safety_checker, pipe.feature_extractor
        return pipe
    with patch.object(module.StableDiffusionPipeline, 'from_pretrained', side_effect=local_loader):
        model = module.SD_Unet(str(model_path), device, gen_guidance_scale=7.5, inv_guidance_scale=1., gen_steps=50, inv_steps=50)
    if saved['safety_checker'] is None or saved['feature_extractor'] is None:
        raise ValueError('Pinned model requires a packaged safety checker and feature extractor')
    checker = restore_checker(saved['safety_checker'], device)
    parameters = list(checker.parameters())
    model.pipe.safety_checker = checker
    model.pipe.feature_extractor = saved['feature_extractor']
    model.pipe.set_progress_bar_config(disable=True)
    model.capture_metadata = {'safety_checker': type(checker).__name__, 'safety_checker_device': str(torch.device(device)),
        'safety_checker_dtype': 'float32', 'safety_checker_parameters': sum(t.numel() for t in parameters),
        'vae_class': type(model.pipe.vae).__name__, 'vae_scaling_factor': float(model.pipe.vae.config.scaling_factor),
        'generation_guidance_scale': model.gen_guidance_scale, 'inversion_guidance_scale': model.inv_guidance_scale,
        'generation_steps': model.gen_steps, 'inversion_steps': model.inv_steps}
    model.pipe = PipeRecorder(model.pipe)
    return model


def channel(original, name, output):
    output = Path(output)
    if name == 'clean':
        image = original.copy()
    elif name in ('jpeg70', 'jpeg50'):
        original.save(output / 'channel.jpg', quality=int(name[4:]), subsampling=2)
        with Image.open(output / 'channel.jpg') as loaded:
            image = loaded.convert('RGB')
    else:
        raise ValueError('Unknown fixed channel')
    image.save(output / 'channel.png')
    return output / 'channel.png'


def timed_call(operation, device):
    if str(device).startswith('cuda'): torch.cuda.synchronize()
    started = time.perf_counter(); result = operation()
    if str(device).startswith('cuda'): torch.cuda.synchronize()
    return result, time.perf_counter()-started
