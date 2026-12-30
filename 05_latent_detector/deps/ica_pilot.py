"""Learn a rotation from watermarked training latents; test on disjoint latents."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from synthetic_pilot import Spherical, auc, grid_score


def train_ica(x, seed=0, iterations=150, device='cpu'):
    torch.set_num_threads(4)
    x=torch.as_tensor(x,dtype=torch.float64,device=device)
    mu=x.mean(0);x=x-mu
    cov=x.T@x/len(x)
    val,vec=torch.linalg.eigh(cov)
    white=(vec*val.clamp_min(1e-5).rsqrt())@vec.T
    x=x@white
    gen=torch.Generator(device=device);gen.manual_seed(seed)
    w=torch.linalg.qr(torch.randn(x.shape[1],x.shape[1],generator=gen,device=device,dtype=x.dtype))[0]
    history=[]
    for i in range(iterations):
        y=x@w.T
        wn=(y**3).T@x/len(x)-3*w
        left,_,right=torch.linalg.svd(wn,full_matrices=False)
        wn=left@right
        if not torch.isfinite(wn).all(): raise FloatingPointError('nonfinite ICA iterate')
        delta=(1-(wn*w).sum(1).abs()).abs().max().item()
        w=wn
        if i%10==0: history.append([i,delta])
        if delta<1e-5: break
    return (white@w.T).detach().cpu().numpy(),mu.cpu().numpy(),history


def features(z,unmix):
    u=z/np.linalg.norm(z,axis=1,keepdims=True)*np.sqrt(z.shape[1])
    x=np.einsum('bkn,kl->bnl',u,unmix)
    return -np.mean(x**4,axis=(1,2))


def main(output,train_images=256,test_images=128):
    start=time.time();rows=[];histories=[]
    for seed in range(3):
        wm=Spherical(seed);rng=np.random.default_rng(10000+seed)
        train,_=wm.sample(train_images,rng)
        test,m=wm.sample(test_images,rng)
        null=rng.standard_normal(test.shape)
        for train_noise in [0.,.5]:
            train_n=train+train_noise*rng.standard_normal(train.shape)
            x=train_n.transpose(0,2,1).reshape(-1,wm.block)
            unmix,mu,hist=train_ica(x,seed)
            # Key used only after fitting to quantify recovery, never by fitting or score.
            normalized=unmix/np.linalg.norm(unmix,axis=0,keepdims=True)
            alignment=float(np.max(np.abs(wm.c.T@normalized),axis=0).mean())
            histories.append(dict(seed=seed,train_noise=train_noise,history=hist,alignment=alignment))
            for noise in [0.,.1,.3,.5,1.,1.5]:
                a=test+noise*rng.standard_normal(test.shape)
                b=null+noise*rng.standard_normal(null.shape)
                rows.append(dict(seed=seed,train_noise=train_noise,test_noise=noise,
                    learned_auc=auc(features(a,unmix),features(b,unmix)),alignment=alignment,
                    bit_accuracy=float(np.mean(wm.decode(a)==m))))
            print('finished',seed,train_noise,alignment,flush=True)
    result=dict(status='exploratory',train_images=train_images,test_images=test_images,rows=rows,histories=histories,
        seconds=time.time()-start,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path=Path(output);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    for train_noise in [0.,.5]:
        for noise in [0.,.1,.3,.5,1.,1.5]:
            rr=[r['learned_auc'] for r in rows if r['train_noise']==train_noise and r['test_noise']==noise]
            print(train_noise,noise,np.mean(rr))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--train-images',type=int,default=256);p.add_argument('--test-images',type=int,default=128)
    a=p.parse_args();main(a.output,a.train_images,a.test_images)
