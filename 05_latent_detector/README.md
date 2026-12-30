# Finite-sampler/source-latent detector diagnostic

This is a new, CPU-only reviewer-response experiment.  It tests whether a
fixed set of image-level diagnostics can distinguish the implemented finite
ESM source latent from a representation-matched Gaussian reference.  It does
not edit or consume any old result artifact, run diffusion, or submit a remote
job.

## Exact comparison

For each deterministic `(key, image)` descriptor, the canonical revision
implementation receives a fresh unique 12-byte nonce and a 512-bit payload
that is fixed within that key.  Its amplitude seed produces a float64 NumPy
PCG64 matrix `G`.  The two primary paired arms are:

- **Gaussian:** `G` itself.
- **Finite ESM:** the unmodified
  `experiments/revision/modulation.py::encode("esm", ...)` output.  Thus the
  ESM block radii and the Gaussian block radii are exactly paired.

A third, positive-control arm uses the same constant-modulus blocks and radii
but broadcasts one frame across all blocks and images for a key.  Its frame is
generated and applied through the canonical module's `_factors` and
`_apply_factors`; it is a controlled SW-like frame-reuse construction, not a
claim to reproduce the complete Spherical Watermark system.

The runner refuses to import a canonical modulation source whose SHA-256 does
not equal the value frozen in `protocol.json`.  It records all source hashes,
seeds, protocol, runtime information, descriptor hashes, image-level features,
and results in a fresh output directory.  Existing output directories are never
overwritten.

## Statistics and leakage controls

One whole 128-by-128 source latent is one statistical observation.  Coordinates
and blocks only construct features: grouped coordinate/radius moments, normalized
Gram/grid summaries, and 32 fixed public random projections.  They are never
treated as independent samples.

The formal protocol has 16 independently derived keys, with keys 0--7 used only
to fit a diagonal linear C2ST and choose the RBF bandwidth, and keys 8--15 used
only for evaluation.  Held-out AUC uncertainty resamples whole keys.  MMD's null
distribution enumerates all whole-key arm/reference swaps over the eight test
keys.  The shared-frame arm is a positive control for the grid and C2ST paths.

Because that cross-key diagnostic is not the learned detector used in Appendix F,
the formal run also contains a separate, complementary rerun of the exact frozen
quartic implementation.  The runner hash-pins and imports
`experiments/riemann_fit.py::fit` and `experiments/ica_pilot.py::features` rather
than reimplementing them.  For each of three new keys, it fits separate ESM and
shared-frame detectors on 128 positive source latents, then evaluates each on 32
new positive and 32 paired-Gaussian images.  Training and test image indices are
disjoint, one fresh payload is used per image, and the row-block ESM matrices are
only transposed into the column-block layout expected by the frozen code.  The
shared-frame results are predeclared power checks.  Formal interpretation
requires cross-key held-out AUC and the transparent Gram-grid AUC to be at least
0.9, grouped MMD p-value to be at most 0.05, and Appendix-F AUC to reach 0.9 on
every key.  If any gate fails, computation is retained but the attempt is marked
`complete_uninterpretable` and exits nonzero.  The reduced smoke run exercises
the pipeline only and does not enforce statistical-power thresholds.

The reference is representation-matched float64 Gaussian output, not a sample
from an ideal real-valued continuum.  In particular, this experiment cannot
estimate total variation to a continuous Gaussian: any finite floating-point
law and a continuous law are mutually singular at exact precision.  A
near-chance AUC or non-small grouped-permutation p-value means only that these
predeclared diagnostics did not detect a difference.  It is not an equivalence
test, a Haar certificate, a finite-key hiding result, or a cryptographic claim.
The Appendix-F rerun is likewise limited to source latents; it does not test the
post-generation inversions used by the historical image experiment.

## Local checks

From the repository root:

```text
python -m unittest discover -s experiments/reviewer_response_detector/tests -v
python experiments/reviewer_response_detector/run_detector.py --dry-run
```

An integration smoke run also needs the canonical revision dependency stack
(notably PyCryptodome):

```text
python experiments/reviewer_response_detector/run_detector.py \
  --smoke --output /fresh/path/finite-detector-smoke
```

The formal command is identical without `--smoke`.  This directory deliberately
does not submit anything automatically.  `stage_bundle.py` creates a fresh
content-addressed bundle and pending review record; `katana_detector.pbs` is a
CPU-only wrapper for a later, separately authorized Katana smoke/formal run.  It
requires the exact reviewed 64-hex digest in `WM_BUNDLE_DIGEST`, verifies every
staged source with `sha256sum`, recomputes the full content-only digest remotely,
rejects extra bundle files, and uses the protocol's fixed remote root, Python,
dependency directory, and package versions.  Those values are not submission
overrides.  Each digest has exactly one `smoke-primary` and one `formal-primary`
attempt; a retained failed attempt cannot be replaced or retried under the same
digest.

Remote publication is exclusive and leaves a retained lock plus a read-only
bundle.  Each job copies that bundle to a read-only per-attempt source snapshot,
verifies the snapshot before and after computation, and records a runtime
fingerprint including module versions and origins.  Formal mode derives the
canonical smoke path rather than accepting a supplied manifest: it verifies the
smoke's complete evidence inventory and hashes, source snapshot, result
provenance, and exact runtime-fingerprint equality.  Staging and two independent
post-freeze reviews must complete before any upload or submission.  No package
is installed and this directory never submits automatically.
