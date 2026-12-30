"""Pinned, resumable Katana image campaign. Heavy GPU imports are deliberately lazy.

One output directory represents one model/split/case-range shard. Its manifest and
committed checkpoints are immutable. Decoder inputs never include message truth.
Safety erasures stay in the denominator through delivered_* metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import re
import shutil
import socket
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image


MAIN_METHODS = ("half_normal", "esm", "gaussian_shading", "spherical_watermark")
CHANNELS = ("clean", "jpeg50", "jpeg30", "resize256", "crop410")
CHANNEL_SPEC = {
    "clean": {"kind": "clean"},
    "jpeg50": {"kind": "jpeg", "quality": 50},
    "jpeg30": {"kind": "jpeg", "quality": 30},
    "resize256": {"kind": "resize", "size": 256},
    "crop410": {"kind": "crop", "box": [51, 51, 461, 461]},
}
METRIC_KINDS = ("native", "hard", "soft")
PROTOCOL_VERSION = "esm-revision-v1"


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest_json(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def atomic_write(path, data):
    """Replace only a mutable index, or publish a previously absent manifest."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def publish_directory(path, build):
    """An incomplete temporary directory is never interpreted as a checkpoint."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to replace immutable checkpoint: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{path.name}.pending-", dir=path.parent))
    try:
        build(temporary)
        # All writers in a shard are serialized by ShardLock.
        for attempt in range(6):
            try:
                temporary.rename(path)
                break
            except PermissionError:
                # Windows antivirus may briefly hold a newly closed image/NPZ.
                if os.name != "nt" or attempt == 5:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


class ShardLock:
    """OS advisory lock is released after a killed process without stale-lock guesses."""
    def __init__(self, output):
        self.path = Path(output) / ".runner.lock"
        self.handle = None

    def __enter__(self):
        self.handle = self.path.open("a+b")
        self.handle.seek(0)
        if self.handle.read(1) == b"":
            self.handle.write(b"0")
            self.handle.flush()
        self.handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, BlockingIOError) as exc:
            self.handle.close()
            raise RuntimeError(f"Another process owns output shard {self.path.parent}") from exc
        return self

    def __exit__(self, *args):
        if self.handle is not None:
            if os.name == "nt":
                import msvcrt
                self.handle.seek(0)
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle, fcntl.LOCK_UN)
            self.handle.close()


def peak_rss_bytes():
    """Process-lifetime resident-set high-water mark; this is not a sampled RSS."""
    if os.name != "nt":
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == "darwin" else value * 1024)
    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                "PagefileUsage", "PeakPagefileUsage",
            )]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(counters.PeakWorkingSetSize)


class AttemptTelemetry:
    """Best-effort memory measurements survive backend construction and GPU errors."""
    def __init__(self, output, identity_sha256):
        self.output = Path(output)
        self.identity_sha256 = identity_sha256
        self.path = None
        self.torch = None
        self.device = None
        self.reset_succeeded = False
        self.errors = []
        self.data = {}
        self.started = None

    def __enter__(self):
        return self

    def start(self):
        if self.path is not None:
            return
        self.started = time.perf_counter()
        self.path = self.output / "attempts" / f"{time.time_ns()}-{os.getpid()}.json"
        self.data = {"started_at": datetime.now(timezone.utc).isoformat(),
                     "hostname": socket.gethostname(), "pbs_job_id": os.environ.get("PBS_JOBID"),
                     "python": platform.python_version(), "run_identity_sha256": self.identity_sha256,
                     "status": "loading"}
        self._write()

    def attach_cuda(self, torch):
        # Retain the module before touching CUDA so even constructor failure can
        # report statistics. Reset before loading/moving any model weights.
        self.torch = torch
        try:
            self.device = int(torch.cuda.current_device())
            torch.cuda.reset_peak_memory_stats(self.device)
            self.reset_succeeded = True
        except Exception as exc:
            self.errors.append(f"cuda_peak_reset: {type(exc).__name__}: {exc}")
        for key, operation in (
            ("cuda_device_index", lambda: self.device),
            ("gpu", lambda: torch.cuda.get_device_name(self.device)),
            ("cuda_device_total_memory_bytes", lambda: int(torch.cuda.get_device_properties(self.device).total_memory)),
        ):
            try:
                self.data[key] = operation()
            except Exception as exc:
                self.errors.append(f"{key}: {type(exc).__name__}: {exc}")

    def backend_ready(self, environment):
        self.data.update(environment)
        self.data["status"] = "running"
        self._write()

    def _write(self):
        atomic_write(self.path, (canonical_json(self.data) + "\n").encode())

    def __exit__(self, exc_type, exc, traceback):
        if self.path is None:
            return False  # A completely cached resume never loaded a backend.
        measurements = {"peak_rss_bytes": None, "peak_rss_scope": "process_lifetime",
                        "cuda_peak_allocated_bytes": None, "cuda_peak_reserved_bytes": None,
                        "cuda_peak_stats_reset": self.reset_succeeded,
                        "cuda_peak_scope": "since_before_model_load" if self.reset_succeeded else "unavailable_or_not_reset"}
        try:
            measurements["peak_rss_bytes"] = peak_rss_bytes()
        except Exception as measurement_error:
            self.errors.append(f"peak_rss: {type(measurement_error).__name__}: {measurement_error}")
        if self.torch is not None:
            for key, operation in (
                ("cuda_peak_allocated_bytes", lambda device: self.torch.cuda.max_memory_allocated(device)),
                ("cuda_peak_reserved_bytes", lambda device: self.torch.cuda.max_memory_reserved(device)),
            ):
                try:
                    # No synchronize here: an OOM or device failure must retain
                    # its original error even when CUDA can no longer execute.
                    measurements[key] = int(operation(self.device))
                except Exception as measurement_error:
                    self.errors.append(f"{key}: {type(measurement_error).__name__}: {measurement_error}")
        self.data.update(status="failed" if exc_type is not None else "completed",
                         finished_at=datetime.now(timezone.utc).isoformat(),
                         elapsed_seconds=time.perf_counter() - self.started,
                         telemetry=measurements, telemetry_errors=self.errors)
        if exc_type is not None:
            self.data["error"] = {"type": exc_type.__name__, "message": str(exc)}
        try:
            self._write()
        except Exception as write_error:
            # Telemetry is diagnostic: never replace the scientific failure or
            # turn a completed, verified result into a failed result.
            print(f"Could not finalize attempt telemetry: {write_error}", file=sys.stderr, flush=True)
        return False


def _safe_component(value):
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9_-]+", value) is None:
        raise ValueError(f"Unsafe identifier: {value!r}")
    return value


def _selected_indices(spec, name, limit):
    values = spec.get(name)
    if not isinstance(values, list) or not values or len(set(values)) != len(values):
        raise ValueError(f"{name} must be a nonempty unique list")
    if any(type(value) is not int or value < 0 or value >= limit for value in values):
        raise ValueError(f"{name} contains an out-of-range index")
    return values


def validate_config(config, model_label, split):
    if config.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError(f"protocol_version must be {PROTOCOL_VERSION}")
    if config.get("payload_bits") != 512 or config.get("height") != 512 or config.get("width") != 512:
        raise ValueError("This frozen campaign requires 512-bit payloads and 512x512 images")
    if config.get("generation") != {"steps": 50, "guidance_scale": 7.5}:
        raise ValueError("Generation must use 50 DPM steps and guidance 7.5")
    if config.get("inversion") != {"steps": 50, "guidance_scale": 1.0, "prompt": ""}:
        raise ValueError("Inversion must use 50 DDIM inverse steps and empty prompt, guidance 1")
    if config.get("channels") != CHANNEL_SPEC:
        raise ValueError("Channels differ from the frozen five-channel protocol")
    methods = config.get("methods")
    if not isinstance(methods, list) or len(set(methods)) != len(methods) or set(methods) != set(MAIN_METHODS):
        raise ValueError("The main campaign requires exactly the four prespecified methods")
    if config.get("safety", {}).get("require_checker", True) is not True:
        raise ValueError("Disabling the safety checker is not supported")
    if type(config.get("seed")) is not int or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    keys = config.get("keys")
    if not isinstance(keys, list) or not keys or len(set(keys)) != len(keys):
        raise ValueError("keys must be a nonempty unique list")
    for key in keys:
        if not isinstance(key, str) or not key:
            raise ValueError("Each key is either a 64-character hex key or a public test-key label")
    prompts = config.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        raise ValueError("prompts must be a nonempty list")
    for prompt in prompts:
        _safe_component(prompt["id"])
        if not isinstance(prompt["text"], str) or not prompt["text"].strip():
            raise ValueError("Prompts must have nonempty text")
    if len({prompt["id"] for prompt in prompts}) != len(prompts):
        raise ValueError("Prompt identifiers must be unique")
    _safe_component(model_label)
    if model_label not in config.get("models", {}):
        raise ValueError(f"Unknown model: {model_label}")
    for model in config["models"].values():
        if not model.get("model_id") or not re.fullmatch(r"[0-9a-f]{40}", model.get("revision", "")):
            raise ValueError("All model revisions must be fixed 40-character commit hashes")
    if split not in ("smoke", "dev", "test") or split not in config.get("splits", {}):
        raise ValueError(f"Unknown split: {split}")
    spec = config["splits"][split]
    key_indices = _selected_indices(spec, "key_indices", len(keys))
    prompt_indices = _selected_indices(spec, "prompt_indices", len(prompts))
    return key_indices, prompt_indices


def verify_model(model_path, expected):
    """Validate supplied pinned artifacts, never query a hub or infer a revision."""
    model_path = Path(model_path).resolve()
    pin_path = model_path / "model-pin.json"
    if not pin_path.is_file():
        raise ValueError(f"Missing required local model-pin.json: {model_path}")
    pin = read_json(pin_path)
    for key in ("model_id", "revision"):
        if pin.get(key) != expected[key]:
            raise ValueError(f"Model pin {key} mismatch: {model_path}")
    files = pin.get("files")
    if not isinstance(files, dict) or not files or "model_index.json" not in files:
        raise ValueError("Model pin must list model_index.json and the staged model files")
    candidates = {
        path.relative_to(model_path).as_posix()
        for path in model_path.rglob("*")
        if path.is_file() and path.name != "model-pin.json"
        and path.suffix.lower() in (".safetensors", ".bin", ".json", ".txt", ".model")
    }
    if not candidates.issubset(files):
        raise ValueError(f"Model pin omits runtime files: {sorted(candidates - set(files))}")
    verified = {}
    for name, digest in sorted(files.items()):
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or ":" in name or "\\" in name:
            raise ValueError(f"Unsafe model file path: {name}")
        if not re.fullmatch(r"[0-9a-f]{64}", str(digest)):
            raise ValueError(f"Invalid file digest: {name}")
        path = model_path / relative
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"Model file hash mismatch: {name}")
        verified[name] = digest
    return {"model_id": pin["model_id"], "revision": pin["revision"],
            "files": verified, "pin_sha256": sha256_file(pin_path),
            "content_sha256": digest_json(verified)}


def source_hashes():
    source_root = Path(__file__).resolve().parent
    # Freeze executed runtime, not independently evolving post-processing or
    # model preparation scripts. The upload bundle separately hashes all files.
    return {name: sha256_file(source_root / name)
            for name in ("modulation.py", "run_revision.py")}


def _domain_digest(config, model_label, split, case_id, domain):
    return hashlib.sha256(canonical_json([PROTOCOL_VERSION, config["seed"], model_label,
                                          split, case_id, domain]).encode()).digest()


def case_inputs(config, model_label, split, key_index, prompt_index):
    case_id = f"k{key_index:02d}-p{prompt_index:03d}"
    key_label = config["keys"][key_index]
    key = (bytes.fromhex(key_label) if re.fullmatch(r"[0-9a-fA-F]{64}", key_label)
           else hashlib.sha256(f"{PROTOCOL_VERSION}/public-test-key/{key_label}".encode()).digest())
    seed = lambda domain: int.from_bytes(_domain_digest(config, model_label, split, case_id, domain)[:8], "little") & ((1 << 63) - 1)
    nonce = _domain_digest(config, model_label, split, case_id, "nonce")[:12]
    message = np.random.default_rng(seed("payload")).integers(0, 2, 512, dtype=np.int8).astype(bool)
    descriptor = {
        "case_id": case_id, "key_index": key_index, "prompt_index": prompt_index,
        "prompt_id": config["prompts"][prompt_index]["id"],
        "prompt": config["prompts"][prompt_index]["text"],
        "key_sha256": hashlib.sha256(key).hexdigest(), "nonce_hex": nonce.hex(),
        "amplitude_seed": seed("amplitude"), "generation_seed": seed("generation"),
        "payload_sha256": hashlib.sha256(message.astype(np.uint8).tobytes()).hexdigest(),
    }
    return descriptor, key, nonce, message


def transform(image, channel):
    if image.size != (512, 512):
        raise ValueError(f"Expected a 512x512 image, got {image.size}")
    image = image.convert("RGB")
    if channel == "clean":
        return image.copy()
    if channel in ("jpeg50", "jpeg30"):
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=CHANNEL_SPEC[channel]["quality"], subsampling=2)
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            return compressed.convert("RGB")
    if channel == "resize256":
        return image.resize((256, 256), Image.Resampling.LANCZOS).resize((512, 512), Image.Resampling.LANCZOS)
    if channel == "crop410":
        return image.crop((51, 51, 461, 461)).resize((512, 512), Image.Resampling.LANCZOS)
    raise ValueError(f"Unknown channel: {channel}")


class DiffusionBackend:
    """Production backend; decoding and metric evaluation live outside this class."""
    def __init__(self, model_path, safety_model_path=None, model_settings=None, safety_model_settings=None, telemetry=None):
        # Import only when a real, incomplete GPU workload is ready to execute.
        import torch
        from diffusers import StableDiffusionPipeline, DDIMInverseScheduler, DPMSolverMultistepScheduler
        if not torch.cuda.is_available():
            raise RuntimeError("This experiment must run on a CUDA GPU on Katana")
        self.torch = torch
        if telemetry is not None:
            telemetry.attach_cuda(torch)
        self.inverse_scheduler = DDIMInverseScheduler
        self.forward_scheduler = DPMSolverMultistepScheduler
        torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "2"))))
        torch.set_num_interop_threads(1)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        load_options = {}
        if (model_settings or {}).get("variant") is not None:
            load_options["variant"] = model_settings["variant"]
        self.pipe = StableDiffusionPipeline.from_pretrained(
            str(model_path), torch_dtype=torch.float16, local_files_only=True,
            use_safetensors=True, low_cpu_mem_usage=True, **load_options,
        )
        if self.pipe.safety_checker is None:
            if safety_model_path is None:
                raise RuntimeError("Model has no packaged safety checker; provide pinned --safety-model-path")
            from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
            from transformers import CLIPImageProcessor
            safety_options = {}
            if (safety_model_settings or {}).get("variant") is not None:
                safety_options["variant"] = safety_model_settings["variant"]
            self.pipe.safety_checker = StableDiffusionSafetyChecker.from_pretrained(
                str(Path(safety_model_path) / "safety_checker"),
                torch_dtype=torch.float16, local_files_only=True, use_safetensors=True,
                low_cpu_mem_usage=True, **safety_options,
            )
            self.pipe.feature_extractor = CLIPImageProcessor.from_pretrained(
                str(Path(safety_model_path) / "feature_extractor"), local_files_only=True,
            )
        if self.pipe.safety_checker is None or self.pipe.feature_extractor is None:
            raise RuntimeError("Safety checker and feature extractor are required")
        self.pipe = self.pipe.to("cuda")
        self.pipe.set_progress_bar_config(disable=True)
        self.scheduler_config = dict(self.pipe.scheduler.config)
        self.environment = {"backend": "diffusers-cuda", "gpu": torch.cuda.get_device_name(),
                            "torch": torch.__version__, "cuda": torch.version.cuda,
                            "cudnn": torch.backends.cudnn.version(),
                            "generation_scheduler": "DPMSolverMultistepScheduler",
                            "inversion_scheduler": "DDIMInverseScheduler", "vae_posterior": "mode",
                            "dtype": "float16", "safety_checker": type(self.pipe.safety_checker).__name__,
                            "scheduler_config": self.scheduler_config}

    def generate(self, latent, prompt, seed):
        torch = self.torch
        generator = torch.Generator(device="cuda").manual_seed(seed)
        tensor = torch.as_tensor(latent.reshape(1, 4, 64, 64), device="cuda", dtype=torch.float16)
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError("Encoded source overflows float16")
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

    def invert(self, image):
        torch = self.torch
        self.pipe.scheduler = self.inverse_scheduler.from_config(self.scheduler_config)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            pixels = self.pipe.image_processor.preprocess(image).to("cuda", dtype=torch.float16)
            x0 = self.pipe.vae.encode(pixels).latent_dist.mode() * self.pipe.vae.config.scaling_factor
            if not bool(torch.isfinite(x0).all()):
                raise ValueError("Nonfinite VAE posterior mode")
            result = self.pipe("", num_inference_steps=50, guidance_scale=1.0,
                               latents=x0, output_type="latent").images
            recovered = result.float().cpu().numpy().reshape(128, 128).astype(np.float64)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        require_latent(recovered)
        return recovered, seconds


def require_latent(latent):
    latent = np.asarray(latent)
    if latent.shape != (128, 128) or not np.issubdtype(latent.dtype, np.floating) or not np.isfinite(latent).all():
        raise ValueError("Latent must be a finite floating point 128x128 array")


def require_seconds(value):
    if not np.isfinite(value) or value < 0:
        raise ValueError("Timing must be finite and nonnegative")


def check_decoder_state(state):
    """Guard the public adapter boundary against accidental oracle inputs."""
    forbidden = {"message", "payload", "original", "original_latent", "truth", "amplitude_seed"}
    def visit(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key.lower() in forbidden:
                    raise ValueError(f"Decoder state contains forbidden oracle input: {key}")
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
    visit(state)
    canonical_json(state)


def evaluate_predictions(predictions, message):
    """The only function that compares decoder outputs with evaluation truth."""
    metrics = {}
    for name in METRIC_KINDS:
        prediction = np.asarray(predictions[name])
        if prediction.shape != (512,) or prediction.dtype != np.bool_:
            raise ValueError(f"{name} decoder must return 512 Boolean predictions")
        correct = prediction == message
        metrics[f"{name}_bit_accuracy"] = float(np.mean(correct))
        metrics[f"{name}_exact"] = bool(np.all(correct))
        metrics[f"delivered_{name}_bit_accuracy"] = metrics[f"{name}_bit_accuracy"]
        metrics[f"delivered_{name}_exact"] = metrics[f"{name}_exact"]
    return metrics


def erasure_metrics():
    metrics = {}
    for name in METRIC_KINDS:
        metrics.update({f"{name}_bit_accuracy": None, f"{name}_exact": False,
                        f"delivered_{name}_bit_accuracy": 0.0, f"delivered_{name}_exact": False})
    return metrics


def verify_checkpoint(path, expected_input):
    meta = read_json(path / "metadata.json")
    if meta.get("input_sha256") != expected_input:
        raise ValueError(f"Checkpoint input hash mismatch: {path}")
    for name, expected in meta["files"].items():
        if sha256_file(path / name) != expected:
            raise ValueError(f"Checkpoint artifact hash mismatch: {path / name}")
    return meta


def commit_checkpoint(path, expected_input, metadata, save):
    def build(temporary):
        save(temporary)
        files = {file.name: sha256_file(file) for file in sorted(temporary.iterdir()) if file.is_file()}
        write_json(temporary / "metadata.json", {**metadata, "input_sha256": expected_input, "files": files})
    publish_directory(path, build)
    return verify_checkpoint(path, expected_input)


def package_versions():
    versions = {}
    for name in ("numpy", "Pillow", "scipy", "torch", "diffusers", "transformers", "accelerate", "safetensors", "pycryptodome"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def run_campaign(config_path, model_label, model_path, output, split="test",
                 case_start=0, case_count=None, safety_model_path=None,
                 backend_factory=None, encoder=None, decoder=None, decoder_labels=None):
    config_path, output = Path(config_path), Path(output)
    config = read_json(config_path)
    key_indices, prompt_indices = validate_config(config, model_label, split)
    all_cases = [(key, prompt) for key in key_indices for prompt in prompt_indices]
    if type(case_start) is not int or case_start < 0 or case_start >= len(all_cases):
        raise ValueError("case-start must identify a case in the selected split")
    if case_count is not None and (type(case_count) is not int or case_count < 1 or case_start + case_count > len(all_cases)):
        raise ValueError("case-count must be positive and remain within the split")
    selected = all_cases[case_start:case_start + case_count if case_count is not None else None]
    model_identity = verify_model(model_path, config["models"][model_label])
    safety_identity = None
    safety_model_settings = None
    if safety_model_path is not None:
        safety_pin = read_json(Path(safety_model_path) / "model-pin.json")
        matches = [entry for entry in config["models"].values()
                   if entry["model_id"] == safety_pin.get("model_id") and entry["revision"] == safety_pin.get("revision")]
        if not matches:
            raise ValueError("Safety model pin does not match a model revision in the frozen config")
        safety_identity = verify_model(safety_model_path, matches[0])
        safety_model_settings = matches[0]
    if encoder is None or decoder is None:
        if __package__:
            from .modulation import encode, decode, DECODER_LABELS
        else:
            from modulation import encode, decode, DECODER_LABELS
        encoder = encoder or encode
        decoder = decoder or decode
        decoder_labels = decoder_labels or DECODER_LABELS
    decoder_labels = decoder_labels or {method: {kind: kind for kind in METRIC_KINDS} for method in MAIN_METHODS}
    inputs = [case_inputs(config, model_label, split, key, prompt) for key, prompt in selected]
    protocol_identity = {
        "protocol_version": PROTOCOL_VERSION, "config_sha256": sha256_file(config_path),
        "config_semantic_sha256": digest_json(config), "source_sha256": source_hashes(),
        "model_label": model_label, "model": model_identity, "safety_model": safety_identity,
        "split": split, "case_start": case_start, "case_count": len(selected),
        "cases": [entry[0] for entry in inputs], "decoder_labels": decoder_labels,
        "runtime_packages": package_versions(), "python": platform.python_version(),
        "metric_semantics": {"primary": "delivered_native_bit_accuracy / delivered_native_exact",
                             "safety_flagged": "zero delivered accuracy and exact recovery, no replacement",
                             "native": "method-specific official decoder, identified by decoder_labels",
                             "truth": "message stored for evaluator only, never passed to decoder"},
    }
    identity_hash = digest_json(protocol_identity)
    expected_rows = len(selected) * len(config["methods"]) * len(CHANNELS)
    output.mkdir(parents=True, exist_ok=True)
    backend = None
    telemetry = AttemptTelemetry(output, identity_hash)
    def get_backend():
        nonlocal backend
        if backend is None:
            telemetry.start()
            backend = (backend_factory(model_path, safety_model_path) if backend_factory is not None
                       else DiffusionBackend(model_path, safety_model_path, config["models"][model_label],
                                             safety_model_settings, telemetry=telemetry))
            telemetry.backend_ready(getattr(backend, "environment", {}))
        return backend

    rows = []
    with ShardLock(output), telemetry:
        manifest_path = output / "run_manifest.json"
        if manifest_path.exists():
            manifest = read_json(manifest_path)
            if manifest.get("identity_sha256") != identity_hash or manifest.get("identity") != protocol_identity:
                raise ValueError("Resume manifest mismatch: code, config, inputs, models, selection, or environment changed")
        else:
            manifest = {"identity_sha256": identity_hash, "identity": protocol_identity,
                        "created_at": datetime.now(timezone.utc).isoformat(), "expected_rows": expected_rows}
            atomic_write(manifest_path, (canonical_json(manifest) + "\n").encode())
        # This marker only records a completely verified final traversal.
        if (output / "complete.json").exists():
            complete = read_json(output / "complete.json")
            if complete.get("identity_sha256") != identity_hash:
                raise ValueError("Completion identity mismatch")
        for descriptor, key, nonce, message in inputs:
            for method in config["methods"]:
                stem = output / "cases" / descriptor["case_id"] / method
                source_path = stem / "source"
                source_input = digest_json({"run": identity_hash, "case": descriptor, "method": method})
                if not source_path.exists():
                    start = time.perf_counter()
                    latent, state = encoder(method, message.copy(), key, nonce, descriptor["amplitude_seed"])
                    encode_seconds = time.perf_counter() - start
                    require_latent(latent)
                    check_decoder_state(state)
                    # A source self-check uses the same truth-free decoder boundary.
                    initial = evaluate_predictions(decoder(method, latent, state), message)
                    if not all(initial[f"{kind}_exact"] for kind in METRIC_KINDS):
                        raise ValueError(f"Source decode self-check failed for {method}")
                    def save_source(temporary):
                        np.savez_compressed(temporary / "source.npz", original=latent, message=message)
                        write_json(temporary / "decoder-state.json", state)
                    commit_checkpoint(source_path, source_input, {"encode_seconds": encode_seconds,
                                      "source_roundtrip": initial}, save_source)
                source_meta = verify_checkpoint(source_path, source_input)
                with np.load(source_path / "source.npz", allow_pickle=False) as data:
                    latent, saved_message = data["original"], data["message"]
                require_latent(latent)
                if not np.array_equal(saved_message, message):
                    raise ValueError("Saved evaluation payload differs from deterministic case input")
                state = read_json(source_path / "decoder-state.json")
                check_decoder_state(state)
                generation_path = stem / "generation"
                generation_input = digest_json({"source": sha256_file(source_path / "metadata.json"),
                                               "prompt": descriptor["prompt"], "seed": descriptor["generation_seed"]})
                if not generation_path.exists():
                    image, flag, seconds = get_backend().generate(latent, descriptor["prompt"], descriptor["generation_seed"])
                    if not isinstance(flag, (bool, np.bool_)):
                        raise RuntimeError("Missing trustworthy safety decision; source image not committed")
                    if not isinstance(image, Image.Image) or image.size != (512, 512):
                        raise ValueError("Generation must return one 512x512 PIL image")
                    require_seconds(seconds)
                    commit_checkpoint(generation_path, generation_input,
                                      {"safety_flag": bool(flag), "generation_seconds": float(seconds)},
                                      lambda temporary: image.convert("RGB").save(temporary / "original.png"))
                generation_meta = verify_checkpoint(generation_path, generation_input)
                if type(generation_meta.get("safety_flag")) is not bool:
                    raise ValueError("Generation checkpoint lacks a Boolean safety decision")
                with Image.open(generation_path / "original.png") as image_file:
                    original = image_file.convert("RGB")
                for channel in CHANNELS:
                    channel_path = stem / "channels" / channel
                    image_path = channel_path / "input"
                    image_input = digest_json({"generation": sha256_file(generation_path / "metadata.json"),
                                              "channel": channel, "transform": config["channels"][channel]})
                    if not image_path.exists():
                        transformed = transform(original, channel)
                        commit_checkpoint(image_path, image_input, {},
                                          lambda temporary: transformed.save(temporary / "channel.png"))
                    verify_checkpoint(image_path, image_input)
                    with Image.open(image_path / "channel.png") as image_file:
                        transformed = image_file.convert("RGB")
                    recovery_path = channel_path / "recovery"
                    recovery_input = digest_json({"image": sha256_file(image_path / "metadata.json"), "run": identity_hash})
                    if not generation_meta["safety_flag"]:
                        if not recovery_path.exists():
                            recovered, seconds = get_backend().invert(transformed)
                            require_latent(recovered)
                            require_seconds(seconds)
                            commit_checkpoint(recovery_path, recovery_input, {"inversion_seconds": float(seconds)},
                                              lambda temporary: np.savez_compressed(temporary / "recovered.npz", recovered=recovered))
                        recovery_meta = verify_checkpoint(recovery_path, recovery_input)
                    elif recovery_path.exists():
                        raise ValueError("Safety-flagged source must not have an inversion checkpoint")
                    result_path = channel_path / "result"
                    result_input = digest_json({"source": sha256_file(source_path / "metadata.json"),
                                               "generation": sha256_file(generation_path / "metadata.json"),
                                               "image": sha256_file(image_path / "metadata.json"),
                                               "recovery": None if generation_meta["safety_flag"] else sha256_file(recovery_path / "metadata.json"),
                                               "decoder": decoder_labels[method]})
                    if not result_path.exists():
                        row = {"cell_id": f"{model_label}/{split}/{descriptor['case_id']}/{method}/{channel}",
                               "model": model_label, "split": split, "case_id": descriptor["case_id"],
                               "key_index": descriptor["key_index"], "prompt_index": descriptor["prompt_index"],
                               "prompt_id": descriptor["prompt_id"], "method": method, "channel": channel,
                               "payload_bits": 512, "decoder_labels": decoder_labels[method],
                               "safety_flag": generation_meta["safety_flag"],
                               "encode_seconds": source_meta["encode_seconds"],
                               "generation_seconds": generation_meta["generation_seconds"],
                               "input_sha256": result_input, "run_identity_sha256": identity_hash}
                        if row["safety_flag"]:
                            row.update(status="safety_flagged", decode_seconds=None, inversion_seconds=None,
                                       inversion_rmse=None, **erasure_metrics())
                        else:
                            with np.load(recovery_path / "recovered.npz", allow_pickle=False) as data:
                                recovered = data["recovered"]
                            require_latent(recovered)
                            start = time.perf_counter()
                            predictions = decoder(method, recovered, state)
                            seconds = time.perf_counter() - start
                            metrics = evaluate_predictions(predictions, message)
                            row.update(status="decoded", decode_seconds=seconds,
                                       inversion_seconds=recovery_meta["inversion_seconds"],
                                       inversion_rmse=float(np.sqrt(np.mean((latent - recovered) ** 2))), **metrics)
                        commit_checkpoint(result_path, result_input, {},
                                          lambda temporary: write_json(temporary / "record.json", row))
                    verify_checkpoint(result_path, result_input)
                    row = read_json(result_path / "record.json")
                    if row["input_sha256"] != result_input or row["run_identity_sha256"] != identity_hash:
                        raise ValueError("Result identity mismatch")
                    rows.append(row)
                    atomic_write(output / "records.jsonl", ("".join(canonical_json(item) + "\n" for item in rows)).encode())
                    print(canonical_json({"completed": len(rows), "expected": expected_rows,
                                          "cell_id": row["cell_id"], "status": row["status"]}), flush=True)
        if len(rows) != expected_rows or len({row["cell_id"] for row in rows}) != expected_rows:
            raise RuntimeError("Logical cell coverage is incomplete or duplicated")
        completion = {"status": "completed", "identity_sha256": identity_hash,
                      "rows": len(rows), "safety_flagged_rows": sum(row["safety_flag"] for row in rows),
                      "records_sha256": sha256_file(output / "records.jsonl")}
        complete_path = output / "complete.json"
        if complete_path.exists():
            if read_json(complete_path) != completion:
                raise ValueError("Completion hash mismatch")
        else:
            atomic_write(complete_path, (canonical_json(completion) + "\n").encode())
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--safety-model-path")
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=("smoke", "dev", "test"), default="test")
    parser.add_argument("--case-start", type=int, default=0)
    parser.add_argument("--case-count", type=int)
    args = parser.parse_args(argv)
    run_campaign(args.config, args.model_label, args.model_path, args.output,
                 args.split, args.case_start, args.case_count, args.safety_model_path)


if __name__ == "__main__":
    main()
