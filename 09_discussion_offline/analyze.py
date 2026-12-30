"""Aggregate O1/O2/O3 outputs into out/analysis/results.md (+ results.json).

Bootstrap: crossed key x prompt resampling (8 x 16), 5000 draws, method pairing
retained (paired differences use the same weights), percentile 95% intervals.
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.special import betainc

import common as C

OUT = C.WORK / "out"
AN = OUT / "analysis"
B = 5000
W = C.crossed_weights(B, 20261108)
LINES = []
JS = {}
SHORT = {"esm": "ESM", "half_normal": "HN", "gaussian_shading": "GS", "spherical_watermark": "SW"}
CH3 = ("jpeg50", "jpeg30", "resize256")


def P(s=""):
    LINES.append(s)


def pct(x):
    return f"{100*x:.1f}"


def ci(lo, hi):
    return f"[{100*lo:.1f}, {100*hi:.1f}]"


def load_correct():
    d = {}
    for m in C.MODELS:
        for me in C.METHODS:
            f = OUT / "correct" / f"{m}-{me}.npz"
            if f.exists():
                z = np.load(f)
                d[(m, me)] = {k: z[k] for k in z.files}
                d[(m, me)]["copies"] = np.unpackbits(z["copies"], axis=-1, count=512).astype(bool)
    return d


def tau(N, alpha):
    s = np.arange(0, 514)
    sf = stats.binom.sf(s - 1, 512, 0.5)  # P(X >= s)
    ok = np.nonzero(N * sf <= alpha)[0]
    return int(ok[0])


# ======================================================================= O1
def o1(corr):
    P("## O1. Nonce (key) calibration and detection at fixed FPR"); P()
    files = sorted((OUT / "o1_null").glob("*.npz"))
    taus = {(N, a): tau(N, a) for a in (1e-2, 1e-3) for N in (1, 1e3, 1e6, 1e9)}
    JS["tau"] = {f"N={N:g},alpha={a:g}": t for (N, a), t in taus.items()}
    if files:
        P(f"### O1(a) Empirical null: wrong nonces (ESM/HN/GS) or wrong keys (SW)"); P()
        nimg = {m: sum(1 for f in files if f.name.startswith(m)) for m in C.MODELS}
        first = np.load(files[0]); Mw = first["esm__agree"].shape[0]
        P(f"Images: sd15 {nimg['sd15']}, sd21 {nimg['sd21']}; M = {Mw} wrong nonces/keys per image, all 5 channels each. "
          "Score = number of native decoded bits agreeing with the logged message. Reference: Binomial(512, 1/2) "
          "(mean 256, variance 128). chi2 = Pearson goodness-of-fit against Binomial(512,1/2) with tail bins merged "
          "(expected >= 20); KS D = max |F_emp - F_Bin| over integers. z_sym = sum_j (2m_j-1)s_j / ||s|| (N(0,1) if the "
          "soft scores are sign-symmetric given |s|). FPR columns: empirical fraction of null scores >= tau(N=1, alpha).")
        P()
        P("| model | method | channel | n null | mean | var | max | KS D | chi2 p | FPR@tau(1,1e-2)=" + str(taus[(1, 1e-2)]) +
          " | FPR@tau(1,1e-3)=" + str(taus[(1, 1e-3)]) + " | z_sym mean | z_sym sd | frac(a_j>0) |")
        P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        pooled = {}
        for m in C.MODELS:
            fs = [np.load(f) for f in files if f.name.startswith(m)]
            if not fs:
                continue
            for me in C.METHODS:
                ag = np.stack([f[f"{me}__agree"] for f in fs]).astype(np.int64)  # (nimg, M, 5)
                zs = np.stack([f[f"{me}__zsym"] for f in fs]); fp = np.stack([f[f"{me}__fpos"] for f in fs])
                for c, ch in enumerate(list(C.CHANNELS) + ["all"]):
                    a = ag.reshape(-1) if ch == "all" else ag[:, :, c].reshape(-1)
                    z = zs.reshape(-1) if ch == "all" else zs[:, :, c].reshape(-1)
                    f_ = fp.reshape(-1) if ch == "all" else fp[:, :, c].reshape(-1)
                    n = a.size
                    xs = np.arange(513)
                    cnt = np.bincount(a, minlength=513)
                    exp = stats.binom.pmf(xs, 512, .5) * n
                    # merge tails to expected >= 20
                    lo_i = np.searchsorted(np.cumsum(exp), 20); hi_i = 512 - np.searchsorted(np.cumsum(exp[::-1]), 20)
                    o_ = np.concatenate(([cnt[:lo_i + 1].sum()], cnt[lo_i + 1:hi_i], [cnt[hi_i:].sum()]))
                    e_ = np.concatenate(([exp[:lo_i + 1].sum()], exp[lo_i + 1:hi_i], [exp[hi_i:].sum()]))
                    chi2 = float(((o_ - e_) ** 2 / e_).sum()); dof = len(o_) - 1
                    pchi = float(stats.chi2.sf(chi2, dof))
                    D = float(np.max(np.abs(np.cumsum(cnt) / n - stats.binom.cdf(xs, 512, .5))))
                    fpr2 = float(np.mean(a >= taus[(1, 1e-2)])); fpr3 = float(np.mean(a >= taus[(1, 1e-3)]))
                    row = dict(n=int(n), mean=float(a.mean()), var=float(a.var()), max=int(a.max()), KS_D=D,
                               chi2=chi2, dof=dof, chi2_p=pchi, fpr_1e2=fpr2, fpr_1e3=fpr3,
                               zsym_mean=float(z.mean()), zsym_sd=float(z.std()), fpos=float(f_.mean() / 512))
                    JS.setdefault("o1_null", {})[f"{m}/{me}/{ch}"] = row
                    if ch in ("clean", "jpeg50", "crop410", "all"):
                        P(f"| {m} | {SHORT[me]} | {ch} | {n} | {row['mean']:.2f} | {row['var']:.1f} | {row['max']} | {D:.4f} | "
                          f"{pchi:.3g} | {fpr2:.2e} | {fpr3:.2e} | {row['zsym_mean']:+.4f} | {row['zsym_sd']:.4f} | {row['fpos']:.4f} |")
        P(); P("(All five channels are in results.json; the table shows clean, jpeg50, crop410 and all channels pooled.)"); P()
        # timing of material regeneration inside the null job (contended, 32 procs)
        t = {me: np.concatenate([np.load(f)[f"{me}__tmat"] for f in files]) for me in C.METHODS}
        JS["null_job_material_ms_median"] = {me: float(np.median(v) * 1e3) for me, v in t.items()}

    # ---------------- O1(b)
    P("### O1(b) Provider-side nonce search: TPR at aggregate FPR alpha with N logged candidates"); P()
    P("tau(N, alpha) = smallest s with N * P(Bin(512,1/2) >= s) <= alpha (union bound over N candidates; exact per-candidate "
      "null under ideal frames). Thresholds: " + ", ".join(f"N={N:g}, alpha={a:g}: {t}" for (N, a), t in taus.items()) + ". "
      "TPR = fraction of the 128 watermarked images whose correct-nonce (correct-key for SW) native agreement >= tau. "
      "Cells: TPR % with crossed-bootstrap 95% CI.")
    P()
    for m in C.MODELS:
        P(f"**{m}**"); P()
        hdr = "| method | channel | min agree | " + " | ".join(f"a={a:g}, N={N:g}" for a in (1e-2, 1e-3) for N in (1, 1e3, 1e6, 1e9)) + " |"
        P(hdr); P("|" + "---|" * (3 + 8))
        for me in C.METHODS:
            if (m, me) not in corr:
                continue
            d = corr[(m, me)]
            agree = (d["native"] == d["msgs"][:, None, :]).sum(-1)  # (128, 5)
            for c, ch in enumerate(C.CHANNELS):
                cells = []
                for a in (1e-2, 1e-3):
                    for N in (1, 1e3, 1e6, 1e9):
                        hit = (agree[:, c] >= taus[(N, a)]).astype(float)
                        pt, lo, hi = C.boot_mean_ci(hit, W)
                        JS.setdefault("o1_tpr", {})[f"{m}/{me}/{ch}/a={a:g}/N={N:g}"] = [float(pt), float(lo), float(hi), int(hit.sum())]
                        cells.append(f"{pct(pt)} {ci(lo, hi)}")
                P(f"| {SHORT[me]} | {ch} | {int(agree[:, c].min())} | " + " | ".join(cells) + " |")
        P()
    # partial-decode prescreen for ESM
    P("**ESM partial decode (first b of 128 blocks = b/4 of the 32 repetitions), correct nonce.** "
      "Under a wrong nonce the partial agreement is also exactly Bin(512,1/2). TPR % at single-candidate and searched thresholds:")
    P()
    P("| model | channel | b blocks | mean agree | TPR a=1e-2,N=1 | TPR a=1e-3,N=1e3 | TPR a=1e-3,N=1e6 | TPR a=1e-3,N=1e9 |")
    P("|---|---|---|---|---|---|---|---|")
    for m in C.MODELS:
        if (m, "esm") not in corr:
            continue
        al = corr[(m, "esm")]["analog_aligned"]  # (128,5,16384)
        for c, ch in enumerate(C.CHANNELS):
            if ch == "crop410" and m == "sd21":
                pass
            for b in (4, 8, 16, 128):
                r = b // 4
                s = al[:, c, :].reshape(128, 32, 512)[:, :r, :].sum(1)
                ag = (s > 0).sum(-1)
                vals = [float(np.mean(ag >= taus[k])) for k in ((1, 1e-2), (1e3, 1e-3), (1e6, 1e-3), (1e9, 1e-3))]
                JS.setdefault("o1_partial", {})[f"{m}/{ch}/b={b}"] = dict(mean_agree=float(ag.mean()), tpr=vals)
                if ch in ("clean", "jpeg50", "jpeg30", "resize256"):
                    P(f"| {m} | {ch} | {b} | {ag.mean():.1f} | " + " | ".join(pct(v) for v in vals) + " |")
    P()
    tf = OUT / "timing.json"
    if tf.exists():
        t = json.loads(tf.read_text()); JS["timing"] = t
        P("### O1(c) Cost of one candidate decode (CPU, 2 BLAS threads, medians of " + str(t["reps"]) + " reps; [p10, p90] ms)"); P()
        P("| operation | median ms | p10 | p90 |"); P("|---|---|---|---|")
        for k, v in t.items():
            if isinstance(v, list):
                P(f"| {k} | {v[0]:.3f} | {v[1]:.3f} | {v[2]:.3f} |")
        P()


# ======================================================================= O2
def cap_p(a, h, k=128):
    with np.errstate(divide="ignore", invalid="ignore"):
        cot = np.where(h > 0, a / h, np.sign(a) * np.inf)
    x = np.clip((1 - cot / np.sqrt(k - 1)) / 2, 0, 1)
    return betainc((k - 2) / 2, (k - 2) / 2, x)


def disp_stats(err, units_rows, rng):
    """err: (C,512) bool. Returns dict of (num, den) for variants A/B and shuffle baselines, rho num/den."""
    Cn = err.shape[0]
    c = err.sum(0).astype(float)
    out = {}
    # A: per-copy rates
    pA = err.mean(1)
    muA = pA.sum(); vA = (pA * (1 - pA)).sum()
    out["A"] = (((c - muA) ** 2).sum(), 512 * vA)
    # B: per (copy, group of 128 bits)
    g = np.arange(512) // 128
    pB = np.stack([err[:, g == q].mean(1) for q in range(4)], 1)  # (C,4)
    pBj = pB[:, g]  # (C,512)
    muB = pBj.sum(0); vB = (pBj * (1 - pBj)).sum(0)
    out["B"] = (((c - muB) ** 2).sum(), vB.sum())
    # correlations (residual products across copies of the same bit)
    for name, pj in (("A", np.broadcast_to(pA[:, None], err.shape)), ("B", pBj)):
        r = err - pj
        sr = r.sum(0); v = pj * (1 - pj); sv = np.sqrt(v)
        num = (sr ** 2 - (r ** 2).sum(0)).sum()
        den = (sv.sum(0) ** 2 - v.sum(0)).sum()
        out["rho" + name] = (num, den)
    # shuffle baseline: permute bits within each (copy, group) unit independently
    sh = err.copy()
    for l in range(Cn):
        for q in range(4):
            idx = np.nonzero(g == q)[0]
            sh[l, idx] = sh[l, rng.permutation(idx)]
    cs = sh.sum(0).astype(float)
    out["A_shuf"] = (((cs - muA) ** 2).sum(), 512 * vA)
    out["B_shuf"] = (((cs - muB) ** 2).sum(), vB.sum())
    return out


def o2(corr):
    P("## O2. Dependence of errors across the repetitions of a bit"); P()
    P("Per image and bit j: c_j = number of erroneous copies (ESM/HN/GS 32 copies, SW 31). Variance ratio = "
      "sum_j (c_j - mu_j)^2 / sum_j Var_j, where mu_j, Var_j are the Poisson-binomial mean/variance from the image's "
      "per-copy error rates. Variant A: rate of copy l over all 512 bits (one rate per copy). Variant B: rate per "
      "(copy l, 128-bit group), i.e. per block for ESM/HN. 'shuffled' = same statistic after permuting bits within each "
      "(copy, group) unit (destroys cross-copy alignment, keeps rates): the independence baseline including estimation "
      "effects. rho = mean pairwise correlation of copy-error residuals across copies of the same bit. "
      "ESM theory: Var/mean from the cap law p_b = F_127(-cot psi_b / sqrt(127)) computed from (X, Y) of each block "
      "(Theorem 3), no estimation. Pooled over the 128 images (ratio of sums); crossed-bootstrap 95% CI.")
    P()
    P("Where the copies of a bit sit: ESM copy l of bit j is in block 4l + floor(j/128) (32 distinct blocks, independent "
      "frames); HN copies are coordinates j + 512 l, all in latent column j mod 64; GS copies are a 2 (channel) x 4 x 4 "
      "spatial tiling; SW copies of bit j are all in the same column block (j mod 128) of the shared frame.")
    P()
    P("| model | method | channel | copy err % | ratio A [CI] | A shuffled | rho A [CI] | ratio B [CI] | B shuffled | rho B | ESM theory ratio [CI] | ESM obs/pred mean errors |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|")
    rng = np.random.default_rng(7)
    for m in C.MODELS:
        for me in C.METHODS:
            if (m, me) not in corr:
                continue
            d = corr[(m, me)]
            for ch in CH3:
                c = C.CHANNELS.index(ch)
                acc = {k: ([], []) for k in ("A", "B", "rhoA", "rhoB", "A_shuf", "B_shuf", "T")}
                errrate = []; tobs = []; tpred = []
                for i in range(128):
                    err = d["copies"][i, c] != d["msgs"][i][None, :]
                    errrate.append(err.mean())
                    st = disp_stats(err, None, rng)
                    for k, v in st.items():
                        acc[k][0].append(v[0]); acc[k][1].append(v[1])
                    if me == "esm":
                        pb = cap_p(d["geo_a"][i, c], d["geo_h"][i, c])  # (128 blocks)
                        blk = 4 * np.arange(32)[:, None] + (np.arange(512) // 128)[None, :]
                        pj = pb[blk]
                        mu = pj.sum(0); v = (pj * (1 - pj)).sum(0)
                        cc = err.sum(0)
                        acc["T"][0].append(((cc - mu) ** 2).sum()); acc["T"][1].append(v.sum())
                        tobs.append(cc.sum()); tpred.append(mu.sum())
                res = {}
                for k, (nu, de) in acc.items():
                    if nu:
                        res[k] = C.boot_ratio_ci(np.array(nu), np.array(de), W)
                JS.setdefault("o2", {})[f"{m}/{me}/{ch}"] = {k: list(v) for k, v in res.items()} | {"copy_err": float(np.mean(errrate))}
                f = lambda k: f"{res[k][0]:.3f} [{res[k][1]:.3f}, {res[k][2]:.3f}]"
                th = f("T") if "T" in res else "–"
                mo = f"{np.sum(tobs):.0f}/{np.sum(tpred):.1f}" if tobs else "–"
                P(f"| {m} | {SHORT[me]} | {ch} | {100*np.mean(errrate):.2f} | {f('A')} | {res['A_shuf'][0]:.3f} | {f('rhoA')} | "
                  f"{f('B')} | {res['B_shuf'][0]:.3f} | {res['rhoB'][0]:+.4f} | {th} | {mo} |")
    P()


# ======================================================================= O3
TS = (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 31)


def byte_err(dec, msg):
    return (dec != msg).reshape(*dec.shape[:-1], 64, 8).any(-1)


def gmd_success(dec, msg, score, t):
    """Idealized GMD: exists f in [0, 2t] with 2 e_f + f <= 2t, erasing the f least reliable bytes."""
    be = byte_err(dec, msg)  # (64,)
    rel = np.abs(score).reshape(64, 8).min(-1)
    w = be[np.argsort(rel, kind="stable")]
    e = w.sum() - np.concatenate(([0], np.cumsum(w)))  # e_f, f=0..64
    f = np.arange(65)
    return bool(np.any((2 * e + f <= 2 * t) & (f <= 2 * t)))


def o3(corr):
    P("## O3. Outer-code analyses on measured error patterns"); P()
    P("### O3(a) Bounded-distance RS over GF(2^8) on the 64 payload bytes (as App. C.2); net bits = 512 - 16t"); P()
    P("Decisions = each method's native decoder (ESM/HN soft sum; GS/SW author hard majority). Success iff #byte errors <= t. "
      "Rates in %; t=0 equals logged exact recovery.")
    P()
    res = {}
    for m in C.MODELS:
        for me in C.METHODS:
            if (m, me) not in corr:
                continue
            d = corr[(m, me)]
            for ch in CH3 + ("clean",):
                c = C.CHANNELS.index(ch)
                nb = byte_err(d["native"][:, c], d["msgs"]).sum(-1)  # (128,)
                nbs = byte_err(d["softdec"][:, c], d["msgs"]).sum(-1)
                g = {t: np.array([gmd_success(d["softdec"][i, c], d["msgs"][i], d["score"][i, c], t) for i in range(128)]) for t in TS}
                res[(m, me, ch)] = dict(bd={t: (nb <= t) for t in TS}, bds={t: (nbs <= t) for t in TS}, gmd=g)
    P("| model | channel | method | " + " | ".join(f"t={t} ({512-16*t})" for t in TS) + " | max net bits >=99% | >=95% |")
    P("|---|---|---|" + "---|" * (len(TS) + 2))

    def maxnet(series, thr):
        for t in TS:
            if series[t].mean() >= thr:
                return 512 - 16 * t
        return "none"

    for m in C.MODELS:
        for ch in CH3:
            for me in C.METHODS:
                if (m, me, ch) not in res:
                    continue
                s = res[(m, me, ch)]["bd"]
                P(f"| {m} | {ch} | {SHORT[me]} | " + " | ".join(pct(s[t].mean()) for t in TS) + f" | {maxnet(s, .99)} | {maxnet(s, .95)} |")
    P()
    P("Paired differences ESM minus comparator (BD, native decisions), points [crossed-bootstrap 95% CI]:"); P()
    P("| model | channel | comparator | t=2 | t=4 | t=8 | t=16 |"); P("|---|---|---|---|---|---|---|")
    for m in C.MODELS:
        for ch in CH3:
            for me in ("half_normal", "gaussian_shading", "spherical_watermark"):
                if (m, me, ch) not in res or (m, "esm", ch) not in res:
                    continue
                cells = []
                for t in (2, 4, 8, 16):
                    diff = res[(m, "esm", ch)]["bd"][t].astype(float) - res[(m, me, ch)]["bd"][t].astype(float)
                    pt, lo, hi = C.boot_mean_ci(diff, W)
                    cells.append(f"{100*pt:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]")
                    JS.setdefault("o3a_diff", {})[f"{m}/{ch}/{me}/t={t}"] = [float(pt), float(lo), float(hi)]
                P(f"| {m} | {ch} | {SHORT[me]} | " + " | ".join(cells) + " |")
    P()
    P("### O3(b) Soft-assisted RS: idealized GMD (errors-and-erasures) on the soft-decision bits"); P()
    P("Decisions = soft-sum decisions (ESM/HN native; GS/SW auxiliary soft decoder). Byte reliability = min |soft score| over its 8 bits. "
      "Success iff some f in [0, 2t] satisfies 2 e_f + f <= 2t after erasing the f least reliable bytes (Forney GMD criterion; "
      "idealized: assumes the decoder picks the correct candidate when one exists - O3(c) checks this on real codewords). "
      "'BD-soft' = bounded-distance on the same soft decisions without erasures. Rates %.")
    P()
    P("| model | channel | method | BD-native t=2/4/8 | BD-soft t=2/4/8 | GMD t=2/4/8 | GMD max net >=99% | >=95% | BD-native max net >=99% | >=95% |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for m in C.MODELS:
        for ch in CH3:
            for me in C.METHODS:
                if (m, me, ch) not in res:
                    continue
                r = res[(m, me, ch)]
                f3 = lambda s: "/".join(pct(s[t].mean()) for t in (2, 4, 8))
                P(f"| {m} | {ch} | {SHORT[me]} | {f3(r['bd'])} | {f3(r['bds'])} | {f3(r['gmd'])} | {maxnet(r['gmd'], .99)} | "
                  f"{maxnet(r['gmd'], .95)} | {maxnet(r['bd'], .99)} | {maxnet(r['bd'], .95)} |")
                JS.setdefault("o3", {})[f"{m}/{me}/{ch}"] = {k: {t: float(v[t].mean()) for t in TS} for k, v in r.items()}
    P()
    P("Paired differences, GMD, ESM minus comparator (points [95% CI]):"); P()
    P("| model | channel | comparator | t=2 | t=4 | t=8 |"); P("|---|---|---|---|---|---|")
    for m in C.MODELS:
        for ch in CH3:
            for me in ("half_normal", "gaussian_shading", "spherical_watermark"):
                if (m, me, ch) not in res or (m, "esm", ch) not in res:
                    continue
                cells = []
                for t in (2, 4, 8):
                    diff = res[(m, "esm", ch)]["gmd"][t].astype(float) - res[(m, me, ch)]["gmd"][t].astype(float)
                    pt, lo, hi = C.boot_mean_ci(diff, W)
                    cells.append(f"{100*pt:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]")
                P(f"| {m} | {ch} | {SHORT[me]} | " + " | ".join(cells) + " |")
    P()

    # ---------------- O3(c)
    P("### O3(c) Validation on the embedded RS(128,64) x16 run (SD1.5, esm-iclr2027-ecc-20260921)"); P()
    f = OUT / "ecc_validate" / "ecc_validate_rows.json"
    if f.exists():
        rows = json.loads(f.read_text())
        P("Per arm/channel over 128 requests: logged exact (from record.json); rerun of the real hard RS decoder on re-demapped bits; "
          "idealized prediction (codeword symbol errors <= 32); agreement of prediction with logged outcome per image; real GMD "
          "(reedsolo errors-and-erasures, f = 0..64 least reliable bytes erased, candidate chosen by max soft correlation, no oracle); "
          "'GMD any' = some candidate equals the truth; idealized GMD criterion.")
        P()
        P("| arm | channel | n | safety | demap bit-exact | logged exact | rerun exact | ideal BD | ideal==logged | real GMD | GMD any | ideal GMD |")
        P("|---|---|---|---|---|---|---|---|---|---|---|---|")
        arms = ("esm_rs", "rotated_half_normal_rs", "half_normal_rs")
        tab = {}
        for arm in arms:
            for ch in C.CHANNELS:
                rr = [r for r in rows if r["arm"] == arm and r["channel"] == ch]
                ok = [r for r in rr if not r["safety"]]
                g = lambda k: sum(1 for r in ok if r[k])
                gm = "–" if ch not in CH3 else str(g("gmd_selected")); ga = "–" if ch not in CH3 else str(g("gmd_any"))
                P(f"| {arm} | {ch} | {len(rr)} | {len(rr)-len(ok)} | {g('demap_ok')} | {g('logged_exact')} | {g('rerun_exact')} | "
                  f"{g('ideal_bd')} | {sum(1 for r in ok if r['ideal_bd']==r['logged_exact'])} | {gm} | {ga} | {g('ideal_gmd')} |")
                tab[(arm, ch)] = {(r["key"], r["prompt"]): r for r in rr}
        P()
        P("Paired differences on the embedded run (points [crossed-bootstrap CI]):"); P()
        P("| channel | contrast | logged exact (hard RS) | real GMD |"); P("|---|---|---|---|")
        for ch in CH3:
            for a1, a2 in (("esm_rs", "half_normal_rs"), ("esm_rs", "rotated_half_normal_rs")):
                cells = []
                for key in ("logged_exact", "gmd_selected"):
                    v1 = np.array([float(tab[(a1, ch)][(k, p)].get(key) or 0) for k in range(8) for p in range(16)])
                    v2 = np.array([float(tab[(a2, ch)][(k, p)].get(key) or 0) for k in range(8) for p in range(16)])
                    pt, lo, hi = C.boot_mean_ci(v1 - v2, W)
                    cells.append(f"{100*pt:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]")
                P(f"| {ch} | {a1} - {a2} | " + " | ".join(cells) + " |")
        P()
    # prediction of the embedded configuration from the main run's channel samples
    P("**Prediction of the RS(128,64) x16 configuration from the main run's channel samples (no new generation).** "
      "Under the symmetric ideal model only the aligned per-coordinate values matter, so coded bit i is read as the sum of "
      "the main run's aligned values at coordinates i + 1024 l (l = 0..15) - the exact coordinates the embedded layout uses. "
      "Success iff <= 32 of 128 codeword bytes are wrong (hard BD), or the idealized GMD criterion. Main-run images are a "
      "different execution with different payloads/seeds than the embedded run.")
    P()
    P("| model | method | channel | predicted BD exact % [CI] (count) | predicted GMD % | embedded observed (SD1.5 only) |")
    P("|---|---|---|---|---|---|")
    obs = {}
    if f.exists():
        for arm, me in (("esm_rs", "esm"), ("half_normal_rs", "half_normal")):
            for ch in C.CHANNELS:
                obs[(me, ch)] = sum(1 for r in rows if r["arm"] == arm and r["channel"] == ch and not r["safety"] and r["logged_exact"])
    for m in C.MODELS:
        for me in ("esm", "half_normal"):
            if (m, me) not in corr:
                continue
            al = corr[(m, me)]["analog_aligned"]
            for ch in ("clean",) + CH3 + ("crop410",):
                c = C.CHANNELS.index(ch)
                sc = al[:, c, :].reshape(128, 16, 1024).sum(1)  # (128, 1024)
                wrong = sc <= 0
                bw = wrong.reshape(128, 128, 8).any(-1)
                bd = (bw.sum(-1) <= 32).astype(float)
                rel = np.abs(sc).reshape(128, 128, 8).min(-1)
                gm = []
                for i in range(128):
                    w_ = bw[i][np.argsort(rel[i], kind="stable")]
                    e = w_.sum() - np.concatenate(([0], np.cumsum(w_)))
                    fr = np.arange(129)
                    gm.append(bool(np.any((2 * e + fr <= 64) & (fr <= 64))))
                pt, lo, hi = C.boot_mean_ci(bd, W)
                o = f"{obs[(me, ch)]}/128" if (m == "sd15" and (me, ch) in obs) else "–"
                JS.setdefault("o3c_pred", {})[f"{m}/{me}/{ch}"] = dict(bd=[float(pt), float(lo), float(hi)], gmd=float(np.mean(gm)))
                P(f"| {m} | {SHORT[me]} | {ch} | {pct(pt)} {ci(lo, hi)} ({int(bd.sum())}) | {pct(np.mean(gm))} | {o} |")
    P()


if __name__ == "__main__":
    AN.mkdir(parents=True, exist_ok=True)
    corr = load_correct()
    mm = {f"{m}/{me}": int(v["mismatches"]) for (m, me), v in corr.items()}
    P("# Offline re-decoding results (auto-generated by analyze.py)"); P()
    P("Correct-key re-decode vs logged record.json (native exact and native BA), mismatching cells out of 640 per model/method: " + json.dumps(mm)); P()
    JS["mismatches"] = mm
    o1(corr); o2(corr); o3(corr)
    (AN / "results.md").write_text("\n".join(LINES))
    (AN / "results.json").write_text(json.dumps(JS, indent=1, default=str))
    print("\n".join(LINES))
