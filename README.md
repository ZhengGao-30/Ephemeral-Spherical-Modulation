<div align="center">
  <h1>Ephemeral Spherical Modulation</h1>
  <p><strong>Watermarking Where the Diffusion Channel Cannot Look</strong></p>
  <p>
    <img alt="Accepted at ICLR 2027" src="https://img.shields.io/badge/ICLR_2027-Accepted-8B6BD6?style=for-the-badge" />
    <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-35B7A7?style=for-the-badge" />
    <img alt="PyTorch 2.5.1" src="https://img.shields.io/badge/PyTorch-2.5.1-F08A72?style=for-the-badge" />
    <a href="#try-it"><img alt="Try it on a CPU" src="https://img.shields.io/badge/Try_it-on_a_CPU-4C8BF5?style=for-the-badge" /></a>
  </p>
  <img src="assets/overview.png" alt="How a message travels through ESM: encoding into the latent noise, image generation, image processing, inversion and decoding" width="100%" />
</div>

<br />

ESM hides 512 bits in the noise a diffusion model starts from. Every block of that noise gets its own secret rotation, made from your key and a nonce you use once. With the key and nonce, you can invert the image, undo the rotations and read the message back.

This is the code for our ICLR 2027 paper, *Ephemeral Spherical Modulation: Watermarking Where the Diffusion Channel Cannot Look*.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/jpeg50-dark.svg" />
  <img src="assets/jpeg50-light.svg" alt="Complete messages recovered after JPEG 50, out of 128. SD 1.5: ESM 114, half-normal 69, Gaussian Shading 46, Spherical Watermark 35. SD 2.1-base: ESM 110, half-normal 74, Gaussian Shading 45, Spherical Watermark 35." width="820" />
</picture>

A message counts only if all 512 bits are right. Gaussian Shading and Spherical Watermark are our adaptations to the same 512-bit setup.

<details>
<summary>All image changes (Table 3)</summary>

| Model | Method | Clean | JPEG 50 | JPEG 30 | Resize | Crop |
|:--|:--|--:|--:|--:|--:|--:|
| SD 1.5 | Half-normal | 124 | 69 | 49 | 106 | 0 |
| | Gaussian Shading | 117 | 46 | 34 | 85 | 0 |
| | Spherical Watermark | 111 | 35 | 19 | 64 | 0 |
| | **ESM** | **128** | **114** | **97** | **125** | 0 |
| SD 2.1-base | Half-normal | 125 | 74 | 50 | 109 | 0 |
| | Gaussian Shading | 119 | 45 | 33 | 85 | 0 |
| | Spherical Watermark | 115 | 35 | 22 | 68 | 0 |
| | **ESM** | **128** | **110** | **98** | **128** | 0 |

Cropping breaks every method here, ESM included.

</details>

## Try it

No GPU or model download needed for this part.

```bash
git clone https://github.com/ZhengGao-30/Ephemeral-Spherical-Modulation.git
cd Ephemeral-Spherical-Modulation/01_main_study
pip install numpy==1.26.4 pycryptodome==3.23.0
```

```python
import os, numpy as np
from modulation import encode, decode

message = np.random.default_rng(0).integers(0, 2, 512, dtype=np.uint8)
key, nonce = os.urandom(32), os.urandom(12)   # new nonce for every image

latent, state = encode("esm", message, key, nonce, amplitude_seed=0)
noisy = latent + np.random.default_rng(1).standard_normal(latent.shape)

bits = decode("esm", noisy, state)["native"]
print((bits == message).mean())   # 1.0
```

## Run it on images

You need a CUDA GPU and local copies of the Stable Diffusion models. The exact versions are in `01_main_study/protocol.json`.

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124

cd 01_main_study
python run_revision.py --config protocol.json --model-label sd15 \
  --model-path /path/to/models/sd15 --safety-model-path /path/to/models/sd15 \
  --split test --case-start 0 --case-count 16 --output /path/to/output
```

The other folders build on these outputs. Change `/path/to/scratch` in their scripts to wherever you keep them.

## Code map

| Folder | What's in it | Paper |
|:--|:--|:--|
| `01_main_study` | ESM, the baselines and the main experiment | Table 3, App. A |
| `02_embedded_rs_code` | Adding a Reed–Solomon code | App. J.3 |
| `03_prc_baseline` | PRC, alone and with ESM | App. J.4 |
| `04_regeneration_attack` | Attack by image regeneration | App. C.10 |
| `05_latent_detector` | Can a detector spot the noise? | App. C.8 |
| `06_sw_author_code` | Running the Spherical Watermark authors' code | App. J.8 |
| `07_discussion_gpu` | More distortions and the crop study | App. J.4–J.8 |
| `08_clip_control` | CLIP classifier control | App. C.9 |
| `09_discussion_offline` | Nonce checks and error analysis | App. C.2, J.1, J.3, J.7 |

<details>
<summary>What isn't here</summary>

- **Some of the paper's analyses:** channel transplant (Sec. 5.1, App. C.1), the rotated half-normal ablation (Table 2), App. C.3, C.5, C.6, C.11 and C.15–C.17, FID / KID / CLIP alignment in C.9, App. D and E, most of App. F, and the figure scripts.
- **The Spherical Watermark source.** It isn't ours to share. Put the authors' files in `06_sw_author_code/vendor/`; `author-provenance.json` lists the names and hashes.
- **Model weights and generated images.**

</details>

## Credits

We build on [Gaussian Shading](https://github.com/bsmhmmlf/Gaussian-Shading) (MIT), [PRC-Watermark](https://github.com/XuandongZhao/PRC-Watermark) (MIT) and [reedsolo](https://github.com/tomerfiliba-org/reedsolomon) (Unlicense / MIT-0). Their licences are in the `vendor` folders.

## Citation

> *Ephemeral Spherical Modulation: Watermarking Where the Diffusion Channel Cannot Look.* ICLR 2027.
