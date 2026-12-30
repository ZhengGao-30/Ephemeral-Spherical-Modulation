# Baseline source snapshots

These files are source-text audit snapshots, never dynamically imported.
`manifest.json` records original-byte SHA-256 hashes, upstream paths, and the
Gaussian Shading commit. Its MIT license is included. No pickle was read or
deserialized from the Spherical supplement.

Gaussian Shading official source: https://github.com/bsmhmmlf/Gaussian-Shading
at commit `09c678fadc7545acf7be12647ddf2a5e66f6a9dc`.

Spherical Watermark source: the existing local author supplement
`sources/spherical-supplement.zip`, archive SHA-256
`0664f6fc81c67456154ede64046a09cd77e65e8d64c699f29936c949a7562078`.
The supplement has no repository commit identifier; this is an archival hash,
not a claim that an executable official release was run.
Associated official paper record:
https://proceedings.iclr.cc/paper_files/paper/2026/hash/bb97e9a7c811904c9b01f51fde66edcf-Abstract-Conference.html .
The local submission archive has not been byte-matched against a freshly
downloaded proceedings supplement.

The portable CPU algorithm translations live in `../modulation.py`. Detailed
adaptation boundaries and decoding rules are in
`kb/revision-baseline-adapters.md` at the repository root.
