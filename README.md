# Ephemeral Spherical Modulation: Watermarking Where the Diffusion Channel Cannot Look

**Accepted at ICLR 2027**

Official code for the ICLR 2027 paper *Ephemeral Spherical Modulation: Watermarking Where the Diffusion Channel Cannot Look*.

Ephemeral spherical modulation (ESM) writes a 512-bit message into the initial noise of a latent diffusion model. Every 128-dimensional block of every image gets its own secret rotation, regenerated from a key and a per-image nonce. The noise stays standard Gaussian, and the message is read back after generation, image processing and DDIM inversion.

## Main result

Complete 512-bit messages recovered out of 128, using repetition coding only (Table 3 of the paper):

| Model | Method | Clean | JPEG 50 | JPEG 30 | Resize | Crop |
|---|---|---:|---:|---:|---:|---:|
| SD 1.5 | Half-normal (HN) | 124 | 69 | 49 | 106 | 0 |
| SD 1.5 | Gaussian Shading adapter | 117 | 46 | 34 | 85 | 0 |
| SD 1.5 | Spherical Watermark adapter | 111 | 35 | 19 | 64 | 0 |
| SD 1.5 | **ESM** | **128** | **114** | **97** | **125** | 0 |
| SD 2.1-base | Half-normal (HN) | 125 | 74 | 50 | 109 | 0 |
| SD 2.1-base | Gaussian Shading adapter | 119 | 45 | 33 | 85 | 0 |
| SD 2.1-base | Spherical Watermark adapter | 115 | 35 | 22 | 68 | 0 |
| SD 2.1-base | **ESM** | **128** | **110** | **98** | **128** | 0 |

Decoding uses the key and the nonce. No method recovers a complete message after the tested crop.

## Quick start

The modulation code runs on a CPU and needs only `numpy` and `pycryptodome`:

```bash
pip install numpy==1.26.4 pycryptodome==3.23.0
cd 01_main_study
python modulation.py        # noiseless round trip for every method
```

```python
import os, numpy as np
from modulation import encode, decode

message = np.random.default_rng(0).integers(0, 2, 512, dtype=np.uint8)
key, nonce = os.urandom(32), os.urandom(12)          # use a fresh nonce for every image
latent, state = encode("esm", message, key, nonce, amplitude_seed=0)   # (128, 128) = 4 x 64 x 64
noisy = latent + 1.5 * np.random.default_rng(1).standard_normal(latent.shape)
bits = decode("esm", noisy, state)["native"]
print((bits == message).mean())
```

## Image experiments

Python 3.11 and a CUDA GPU are needed:

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
```

`01_main_study/protocol.json` pins the model repositories and revisions. After downloading them:

```bash
cd 01_main_study
python run_revision.py --config protocol.json --model-label sd15 \
  --model-path /path/to/models/sd15 --safety-model-path /path/to/models/sd15 \
  --split test --case-start 0 --case-count 16 --output /path/to/output
```

The other studies expect the main-study models and outputs. Replace `/path/to/scratch` in their scripts with your own location.

## Repository layout

| Folder | Contents | Paper |
|---|---|---|
| `01_main_study` | ESM, HN, rotated HN and the two adapters; the main image study | Table 3, Appendix A |
| `02_embedded_rs_code` | Reed–Solomon code inside the payload | Appendix J.3 |
| `03_prc_baseline` | PRC baseline, and PRC combined with ESM | Appendix J.4 |
| `04_regeneration_attack` | Diffusion regeneration attack | Appendix C.10 |
| `05_latent_detector` | Detectors on the source noise | Appendix C.8, Table 18 |
| `06_sw_author_code` | Wrapper around the Spherical Watermark authors' code | Appendix J.8 |
| `07_discussion_gpu` | Further distortions, crop control, per-block Spherical Watermark, summary tables | Appendix J.4–J.8 |
| `08_clip_control` | Interleaved CLIP classifier control | Appendix C.9 |
| `09_discussion_offline` | Nonce verification, outer-code re-analysis, error dependence | Appendices C.2, J.1, J.3, J.7 |
| `environment` | Environment setup and version lock | |

Each study folder is self-contained, so `modulation.py` and the runtime file appear more than once. Most folders have unit tests, for example `python -m unittest test_codec` in `02_embedded_rs_code`.

`03_prc_baseline/reinvert_prc.py` also needs `07_discussion_gpu` on `PYTHONPATH`.

## Not included

- Code for these analyses in the paper: channel transplant (Section 5.1, Appendix C.1), the separate HN / rotated HN / ESM ablation (Table 2), interleaving (C.3), LAW and LAW-M (C.5), the runs with Spherical Watermark's numerical settings (C.6), FID / KID / CLIP alignment (C.9), the modulation and regeneration timing benchmarks (C.11, C.17), likelihood calibration and geometric diagnostics (C.15, C.16), the historical studies in Appendices D and E, most of Appendix F, and figure generation.
- Model weights and generated images.
- The Spherical Watermark authors' source. `06_sw_author_code` needs it in `06_sw_author_code/vendor/`. The expected files and SHA-256 hashes are in `author-provenance.json`.

## Third-party code

- [Gaussian Shading](https://github.com/bsmhmmlf/Gaussian-Shading), MIT licence, in `01_main_study/vendor`
- [PRC-Watermark](https://github.com/XuandongZhao/PRC-Watermark), MIT licence, in `03_prc_baseline/vendor`
- [reedsolo](https://github.com/tomerfiliba-org/reedsolomon) 1.7.0, Unlicense or MIT-0, in the `vendor` folders of `02_embedded_rs_code` and `09_discussion_offline/ecc`

## Citation

If you use this code, please cite:

> *Ephemeral Spherical Modulation: Watermarking Where the Diffusion Channel Cannot Look.* International Conference on Learning Representations (ICLR), 2027.
