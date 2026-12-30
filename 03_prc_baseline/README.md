# PRC baseline: official codec and paired native-settings sensitivity

Primary sources: [ICLR 2025 paper](https://arxiv.org/abs/2410.07369),
[official repository](https://github.com/XuandongZhao/PRC-Watermark).
The preserved MIT source is pinned at commit
`3f372c1d9cafcd0732331c0d00f0430ee822a389`; all selected original files,
their original license, and a provenance manifest live in `vendor/`.

## Scientific design

The SD2.1 common arm adds PRC to the original 128 TEST descriptors and five
channels. Its diffusion, precision, safety checker, and image transformations
are the existing common pipeline. Label it **official PRC codec + common
diffusion pipeline**, not an official end-to-end reproduction.

The native arm regenerates PRC and ESM on 32 paired descriptors, fixed as all
eight TEST keys and the first four TEST prompts before outcomes are observed.
Both methods receive the same native settings and all five channels. This is
a native-settings sensitivity comparison on study prompts, not reproduction
of the authors' aggregate dataset. One disjoint smoke descriptor per pipeline
is key 10, prompt 20. There is no tuning on TEST outcomes.

The original paper and runner use 512 message bits, a 16384-coordinate latent,
parity sparsity 3, and posterior variance 1.5. We set the runner's FPR input to
1e-5, giving 17 test bits, 39 random bits, 568 generator columns, 15777 checks,
and eight BP iterations. Encoding noise is 1-2**(-1/39). The FPR input governs
the coding setup; this experiment measures payload recovery, not calibrated
detection. Sparsity 3 is the paper's robustness setting and is not represented
as a universal cryptographic guarantee. See paper Section 4.1 and Appendix B/C.

`codec.py` calls the unchanged official KeyGen/Encode/Decode and posterior
functions. It passes actual 512-bit payloads to Encode and checks returned bits
against truth only after Decode. It never uses Detect or the original runner's
`Detect OR Decode-is-not-None` as message recovery. Decode None is a decoder
erasure: exact=false, delivered BA=0, and conditional BA undefined for that
image. Aggregate reports include return counts, erasure counts and conditional
BA with its denominator. Thus a successful-output-only BA cannot conceal
frequent decoder failures.

The official galois GF.Random defaults to OS-seeded randomness. A small
wrapper supplies an explicit independent RNG to those calls and isolates
legacy NumPy state. Study-key seeds are deterministic and fixed across images;
encoding randomness changes per image. The underlying algebra and decoding
rules are unchanged. No private keys or pickle files are loaded.

## Native numerical path and environments

The paper's native setup uses float32, DPM generation order 1, guidance 3, 50
steps, and empty-prompt inversion guidance 3 with inversion order 0. The official
decoder inversion performs 100 Adam updates from a sampled VAE latent.
`native_backend.py` directly uses the preserved official pipeline classes
under isolated diffusers 0.21.4 and huggingface-hub 0.25.0. It keeps all 100
decoder updates. The sole performance adaptation reuses the unchanged frozen
float32 VAE in place of cloning it at every update; a CPU gradient-equivalence
fixture checks the same forward values and latent gradients. All model
parameters are frozen, while gradients with respect to the inverted latent
remain enabled. Native model and safety weights must be actual float32 files.
Scheduler telemetry represents nonfinite configuration values as the explicit
strings `-Infinity`, `+Infinity`, or `NaN`, including nested metadata. This copy
is only for strict JSON logging; the live scheduler configuration is unchanged.
CPU regressions exercise nested values and the real scheduler configuration in
both isolated dependency environments.

The common arm retains diffusers 0.31.0. Both arms require the original coding
dependencies galois 0.4.1 and ldpc 0.1.51, with numpy 1.26.4, numba 0.60.0 and
llvmlite 0.43.0. Separate scratch target directories precede the shared
environment only for this campaign. No shared package environment is modified.
The pinned SD2.1 weights come from the already declared mirrored source in the
parent protocol. Results from these pipelines are not silently pooled.

## Compute and validation

The formal experiment has 192 generations and 960 inversions before erasures:
128 generations/640 inversions for common PRC; 64 generations/320 inversions
for paired native PRC/ESM. Common shards contain four descriptors; native
shards contain one pair. Jobs request two CPUs, 12 GB host memory, and one GPU
with only the known incompatible RP6000 excluded. Native smoke measures the
100-update decoder overhead before formal submission. Walltime is bounded at
two hours; no GPU-time estimate is claimed before measured smoke timing.

`stage_bundle.py` freezes only enumerated source/config/vendor files. The local
virtual environment, bytecode, outputs, and model weights are excluded. Two
fresh independent scientific/systems reviews are required after the full CPU
test suite passes against the frozen bundle. The experiment lead is the only
GPU submitter and enforces the shared eight-job cap.

Windows has no MSVC compiler for the original ldpc release, so full official
codec CPU checks run in the same isolated Linux coding environment on Katana.
Local parameter, metric, pairing and native-gradient fixtures are additional
checks, not substitutes. A CPU round trip must recover all 512 bits before GPU
smoke. Failures are retained; nothing switches to a newer decoder after seeing
results. The result verifier reconstructs source latents, calls Decode again
on each stored recovery, and verifies every count, erasure, image transform,
descriptor and file. Analysis refuses partial grids or mixed runtimes.

Commands (inside a frozen bundle with the appropriate isolated dependencies):

```
python -m unittest -v test_codec test_design
python run_prc.py --arm common --mode smoke --start 0 --model-path MODEL --safety-path SAFETY --output OUT
python verify_result.py --arm common --mode smoke --run OUT --output VERIFICATION.json
```

The launcher supplies WM_BUNDLE_DIGEST. Formal execution additionally requires
`--smoke VERIFIED_SMOKE_DIRECTORY` with matching source, model and environment.
No manuscript files are edited by this campaign.
