"""Original common GPU path with its actual pre-pipeline tensor captured."""
import time
import numpy as np
from deps import base_runtime as base


def quantized_input(latent):
    base.require_latent(latent)
    # PyTorch's float64-to-Half path converts via float32. This is a
    # separately checked recipe, never a replacement for the live tensor.
    with np.errstate(over='raise',invalid='raise'):
        result=np.asarray(latent,dtype=np.float64).astype(np.float32).astype(np.float16).reshape(1,4,64,64)
    if not np.isfinite(result).all():raise ValueError('Nonfinite quantized input')
    return result


def same_half_bits(a,b):
    a=np.asarray(a);b=np.asarray(b)
    return (a.shape==b.shape and a.dtype==b.dtype==np.float16
            and np.array_equal(a.view(np.uint16),b.view(np.uint16)))


class EccBackend(base.DiffusionBackend):
    def generate(self, latent, prompt, seed):
        torch = self.torch
        generator = torch.Generator(device="cuda").manual_seed(seed)
        tensor = torch.as_tensor(latent.reshape(1, 4, 64, 64), device="cuda", dtype=torch.float16)
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError("Encoded source overflows float16")
        # BEGIN actual-input instrumentation; leaves the live tensor unchanged.
        actual_input = tensor.detach().cpu().numpy().copy()
        if not same_half_bits(actual_input,quantized_input(latent)):
            raise ValueError('Torch actual input differs from the frozen two-stage quantization recipe')
        self.last_generation_input = actual_input
        # END actual-input instrumentation.
        self.pipe.scheduler = self.forward_scheduler.from_config(self.scheduler_config)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            result = self.pipe(prompt, num_inference_steps=50, guidance_scale=7.5,
                               latents=tensor, generator=generator)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        flags = result.nsfw_content_detected
        if flags is None or len(flags) != 1 or not isinstance(flags[0], (bool, np.bool_)):
            raise RuntimeError("Generation returned no trustworthy safety decision; failing closed")
        return result.images[0], bool(flags[0]), seconds
