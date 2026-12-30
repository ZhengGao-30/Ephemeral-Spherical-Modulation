"""Exploratory diagnostics; no image-space or cryptographic-security claims."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
import numpy as np
from scipy.stats import rankdata


class Spherical:
    def __init__(self, seed=0, n=31, message=512, padding=512, block=128):
        self.n, self.message, self.padding, self.block = n, message, padding, block
        self.d = n * message + padding
        assert self.d % block == 0 and padding >= n
        rng = np.random.default_rng(seed)
        self.indices = np.stack([rng.permutation(padding)[:n] for _ in range(message)], axis=1)
        self.c = np.linalg.qr(rng.standard_normal((block, block)))[0]

    def sample(self, count, rng, fixed=False):
        m = rng.integers(0, 2, (1 if fixed else count, self.message), dtype=np.int8)
        m = np.broadcast_to(m, (count, self.message))
        p = rng.integers(0, 2, (count, self.padding), dtype=np.int8)
        mixed = np.bitwise_xor(m[:, None, :], p[:, self.indices]).reshape(count, -1)
        signs = 2 * np.concatenate([mixed, p], axis=1).astype(float) - 1
        signs = signs.reshape(count, self.block, -1)
        radial = np.sqrt(rng.chisquare(self.block, (count, 1, signs.shape[-1])) / self.block)
        z = np.einsum('ij,bjk->bik', self.c, signs) * radial
        return z, m

    def decode(self, z):
        s = np.einsum('ji,bjk->bik', self.c, z).reshape(len(z), -1) > 0
        p = s[:, -self.padding:]
        mixed = s[:, :self.n*self.message].reshape(-1, self.n, self.message)
        return np.bitwise_xor(mixed, p[:, self.indices]).mean(axis=1) > 0.5


def grid_score(z):
    k = z.shape[1]
    u = z / np.linalg.norm(z, axis=1, keepdims=True)
    g = np.einsum('bik,bil->bkl', u, u)
    ii, jj = np.triu_indices(g.shape[1], 1)
    t = (1-g[:, ii, jj]) * k / 2
    return -np.mean(np.abs(t - np.rint(t)), axis=1)


def axis_score(z, c):
    # Coordinate kurtosis after unmixing; oracle C only, not a keyless attack.
    u = z / np.linalg.norm(z, axis=1, keepdims=True)
    v = np.einsum('ji,bjk->bik', c, u)
    return -np.mean(v**4, axis=(1, 2)) * z.shape[1]**2


def auc(pos, neg):
    ranks = rankdata(np.concatenate([pos, neg]))
    n, m = len(pos), len(neg)
    return float((ranks[:n].sum()-n*(n+1)/2)/(n*m))


def main(output, count=128):
    started = time.time()
    rows=[]
    for seed in range(3):
        wm = Spherical(seed)
        rng = np.random.default_rng(1000+seed)
        z, m = wm.sample(count, rng)
        clean = rng.standard_normal(z.shape)
        assert np.array_equal(wm.decode(z), m)
        for noise in [0., .001, .005, .01, .03, .1, .3, .5, 1.]:
            a=z+noise*rng.standard_normal(z.shape)
            b=clean+noise*rng.standard_normal(clean.shape)
            rows.append(dict(seed=seed,noise=noise,grid_auc=auc(grid_score(a),grid_score(b)),
                oracle_axis_auc=auc(axis_score(a,wm.c),axis_score(b,wm.c)),
                bit_accuracy=float(np.mean(wm.decode(a)==m)),
                grid_watermarked=float(grid_score(a).mean()),grid_null=float(grid_score(b).mean())))
    result=dict(status='exploratory',count_per_arm_seed=count,rows=rows,seconds=time.time()-started,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),python=platform.python_version(),numpy=np.__version__)
    path=Path(output)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f: json.dump(result,f,indent=2)
    for noise in sorted(set(r['noise'] for r in rows)):
        group=[r for r in rows if r['noise']==noise]
        print(noise,{k:round(np.mean([r[k] for r in group]),5) for k in ['grid_auc','oracle_axis_auc','bit_accuracy']})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--count',type=int,default=128)
    a=p.parse_args();main(a.output,a.count)
