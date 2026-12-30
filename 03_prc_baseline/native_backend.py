"""Official native numerical path, with parameters frozen for PRC and ESM alike."""
import importlib.metadata
import math
import os
from pathlib import Path
import sys
import time
import types
import numpy as np
import base_runtime as base

HERE = Path(__file__).resolve().parent


def scheduler_metadata(value):
    """Copy scheduler metadata into strict JSON without changing its config."""
    if isinstance(value, dict):
        return {key: scheduler_metadata(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [scheduler_metadata(item) for item in value]
    if isinstance(value, np.generic):
        return scheduler_metadata(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "+Infinity" if value > 0 else "-Infinity"
    return value


def decode_without_parameter_gradients(self, latents):
    # The original clones the same float32 VAE on each of 100 steps. Frozen
    # parameters yield the same latent gradient without the per-step clone.
    return self.vae.decode(1 / 0.18215 * latents).sample


class NativeBackend:
    def __init__(self, model_path, safety_path, telemetry):
        import torch
        from diffusers import DPMSolverMultistepScheduler
        if importlib.metadata.version("diffusers") != "0.21.4":
            raise RuntimeError("Native PRC must use its isolated diffusers 0.21.4 environment")
        if not torch.cuda.is_available():
            raise RuntimeError("GPU experiments run only on Katana")
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        telemetry.attach_cuda(torch)
        sys.path.insert(0, str(HERE / "vendor"))
        from src.inverse_stable_diffusion import InversableStableDiffusionPipeline
        self.torch = torch
        self.scheduler_class = DPMSolverMultistepScheduler
        self.scheduler_options = dict(beta_end=0.012,beta_schedule="scaled_linear",beta_start=0.00085,
            num_train_timesteps=1000,prediction_type="epsilon",steps_offset=1,trained_betas=None,solver_order=1)
        self.pipe = InversableStableDiffusionPipeline.from_pretrained(str(model_path),
            scheduler=self.scheduler_class(**self.scheduler_options),torch_dtype=torch.float32,
            local_files_only=True,use_safetensors=True,low_cpu_mem_usage=True)
        if self.pipe.safety_checker is None:
            from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
            from transformers import CLIPImageProcessor
            self.pipe.safety_checker = StableDiffusionSafetyChecker.from_pretrained(
                str(Path(safety_path)/"safety_checker"),torch_dtype=torch.float32,
                local_files_only=True,use_safetensors=True,low_cpu_mem_usage=True)
            self.pipe.feature_extractor = CLIPImageProcessor.from_pretrained(
                str(Path(safety_path)/"feature_extractor"),local_files_only=True)
        if self.pipe.safety_checker is None or self.pipe.feature_extractor is None:
            raise RuntimeError("Safety checker is required")
        self.pipe.to("cuda")
        self.pipe.set_progress_bar_config(disable=True)
        for model in (self.pipe.vae,self.pipe.unet,self.pipe.text_encoder):
            model.requires_grad_(False)
            if any(p.dtype != torch.float32 for p in model.parameters()):
                raise RuntimeError("Expected float32 native model")
        self.pipe.decode_image_for_gradient_float = types.MethodType(decode_without_parameter_gradients, self.pipe)
        telemetry.backend_ready({"backend":"prc-official-native", "dtype":"float32",
            "generation_guidance":3.0,"inversion_guidance":3.0,"inversion_order":0,
            "decoder_inversion_steps":100,"vae_posterior":"sample",
            "scheduler_config":scheduler_metadata(dict(self.pipe.scheduler.config)),"torch":torch.__version__,
            "cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name()})

    def generate(self, latent, prompt, seed):
        torch = self.torch
        self.pipe.scheduler = self.scheduler_class(**self.scheduler_options)
        tensor = torch.as_tensor(np.asarray(latent).reshape(1,4,64,64),device="cuda",dtype=torch.float32)
        generator = torch.Generator(device="cuda").manual_seed(seed)
        torch.cuda.synchronize()
        begin = time.perf_counter()
        with torch.no_grad():
            result, _ = self.pipe([prompt],latents=tensor,guidance_scale=3.0,
                num_inference_steps=50,height=512,width=512,generator=generator)
        torch.cuda.synchronize()
        flags = result.nsfw_content_detected
        if flags is None or len(flags)!=1 or not isinstance(flags[0],(bool,np.bool_)):
            raise RuntimeError("Missing safety decision")
        return result.images[0].convert("RGB"),bool(flags[0]),time.perf_counter()-begin

    def invert(self, image, seed):
        torch = self.torch
        self.pipe.scheduler = self.scheduler_class(**self.scheduler_options)
        torch.cuda.synchronize()
        begin = time.perf_counter()
        # Generator isolation includes sampled VAE initialization. Method is
        # excluded from the stream, so matched methods receive matched draws.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            embeddings = self.pipe.encode_prompt("","cuda",1,True,None)
            embeddings = torch.cat([embeddings[1],embeddings[0]])
            pixels = torch.from_numpy(np.asarray(image).astype(np.float32)/255).permute(2,0,1).unsqueeze(0).to("cuda")
            # All study transformations deliver 512x512 RGB, making the
            # upstream Resize(512), CenterCrop(512) identities.
            x0 = self.pipe.decoder_inv(2*pixels-1)
            recovered = self.pipe.forward_diffusion(latents=x0,text_embeddings=embeddings,
                guidance_scale=3.0,num_inference_steps=50,inverse_opt=False,inv_order=0)
            result = recovered.detach().float().cpu().numpy().reshape(128,128).astype(np.float64)
        torch.cuda.synchronize()
        base.require_latent(result)
        return result,time.perf_counter()-begin
