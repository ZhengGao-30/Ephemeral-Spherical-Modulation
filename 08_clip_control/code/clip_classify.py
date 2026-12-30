"""G8: CLIP-feature classifier following App. C.9 (as specified there) on interleaved SD2.1 arms.

Features: CLIP ViT-B/32 (openai/clip-vit-base-patch32, pinned revision) image projections
(get_image_features, 512-d), standardized with StandardScaler fitted on the training set, then
LogisticRegression(C=1). Fit on four key groups, evaluate on the remaining four (64 images per arm).
C.9 does not state which keys train; primary split = train keys 0-3 / test 4-7, reverse split reported too.
AUC CI: 5000 crossed bootstrap draws resampling the 4 held-out keys and 16 prompts independently
(each sampled request contributes both arms' images), fitted model fixed. Also a key-only bootstrap.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import CLIPModel, CLIPProcessor

MAIN_RUNS = Path("/path/to/scratch/esm-iclr2027-revision-20260917/runs/4963f099f243b838")
SEED, DRAWS = 2026110802, 5000


def embed(paths, model, proc, device):
    feats = []
    for i in range(0, len(paths), 32):
        ims = [Image.open(p).convert("RGB") for p in paths[i:i + 32]]
        with torch.inference_mode():
            x = proc(images=ims, return_tensors="pt").to(device)
            feats.append(model.get_image_features(**x).float().cpu().numpy())
    return np.concatenate(feats)


def auc_ci(y, s, keys, prompts, test_keys):
    rng = np.random.default_rng(SEED)
    tk = np.array(sorted(test_keys))
    res_c, res_k = [], []
    for _ in range(DRAWS):
        kk = rng.choice(tk, len(tk))
        pp = rng.integers(0, 16, 16)
        wk = np.array([np.sum(kk == k) for k in keys])
        wp = np.array([np.sum(pp == p) for p in prompts])
        w = wk * wp
        if w.sum() > 0 and len(set(y[w > 0])) == 2:
            res_c.append(roc_auc_score(y, s, sample_weight=w))
        if wk.sum() > 0:
            res_k.append(roc_auc_score(y, s, sample_weight=wk))
    q = lambda r: [float(np.quantile(r, .025)), float(np.quantile(r, .975))]
    return q(res_c), q(res_k)


def contrast(F, arm0, arm1, train_keys):
    """F: dict arm -> (feats[128], keys[128], prompts[128]) aligned by request."""
    test_keys = [k for k in range(8) if k not in train_keys]
    f0, k0, p0 = F[arm0]
    f1, k1, p1 = F[arm1]
    tr0, tr1 = np.isin(k0, train_keys), np.isin(k1, train_keys)
    Xtr = np.concatenate([f0[tr0], f1[tr1]])
    ytr = np.r_[np.zeros(tr0.sum()), np.ones(tr1.sum())]
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=1.0, max_iter=10000).fit(sc.transform(Xtr), ytr)
    te0, te1 = ~tr0, ~tr1
    Xte = np.concatenate([f0[te0], f1[te1]])
    yte = np.r_[np.zeros(te0.sum()), np.ones(te1.sum())]
    s = clf.decision_function(sc.transform(Xte))
    keys = np.r_[k0[te0], k1[te1]]
    prompts = np.r_[p0[te0], p1[te1]]
    auc = roc_auc_score(yte, s)
    ci_c, ci_k = auc_ci(yte, s, keys, prompts, test_keys)
    return {"contrast": f"{arm1} vs {arm0}", "train_keys": list(train_keys), "n_test_per_arm": int(te0.sum()),
            "auc": float(auc), "ci_crossed_key_prompt": ci_c, "ci_key_only": ci_k}


def main(a):
    run = Path(a.run)
    rows = [json.loads(l) for l in open(run / "records.jsonl")]
    cases = sorted({(r["key_index"], r["prompt_index"], r["case_id"]) for r in rows})
    assert len(cases) == 128 and not any(r["safety_flag"] for r in rows)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(a.clip, local_files_only=True).to(device).eval()
    proc = CLIPProcessor.from_pretrained(a.clip, local_files_only=True)
    keys = np.array([c[0] for c in cases])
    prompts = np.array([c[1] for c in cases])
    F = {}
    for arm in ("esm", "gaussA", "gaussB"):
        F[arm] = (embed([run / c[2] / f"{arm}.png" for c in cases], model, proc, device), keys, prompts)
    old = [MAIN_RUNS / f"sd21-test-{((k * 16 + p) // 8) * 8}-8-a1" / "cases" / cid / "esm/generation/original.png" for k, p, cid in cases]
    F["esm_mainrun"] = (embed(old, model, proc, device), keys, prompts)
    np.savez_compressed(Path(a.output) / "clip_features.npz", **{k: v[0] for k, v in F.items()}, keys=keys, prompts=prompts)
    results = []
    for arm0, arm1 in (("gaussA", "esm"), ("gaussA", "gaussB"), ("gaussB", "esm"), ("gaussA", "esm_mainrun"), ("esm", "esm_mainrun")):
        for tk in ((0, 1, 2, 3), (4, 5, 6, 7)):
            results.append(contrast(F, arm0, arm1, tk))
            print(json.dumps(results[-1]), flush=True)
    json.dump({"clip": a.clip, "device": device, "results": results}, open(Path(a.output) / "classifier.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--output", required=True)
    main(ap.parse_args())
