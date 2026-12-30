"""Frozen v2 estimator: normalized-block whitening + monotone quartic minimization."""
import numpy as np
import torch

def fit(train,seed=201,iterations=400):
    torch.set_num_threads(4);k=train.shape[1]
    u=train/np.linalg.norm(train,axis=1,keepdims=True)*np.sqrt(k)
    x=torch.tensor(u.transpose(0,2,1).reshape(-1,k),dtype=torch.float64)
    mu=x.mean(0);x=x-mu
    val,vec=torch.linalg.eigh(x.T@x/len(x))
    white=(vec*val.clamp_min(1e-5).rsqrt())@vec.T;x=x@white
    def polar(w):a,_,b=torch.linalg.svd(w,full_matrices=False);return a@b
    gen=torch.Generator();gen.manual_seed(seed)
    w=polar(torch.randn(k,k,generator=gen,dtype=x.dtype));history=[];step=.5
    for it in range(iterations):
        y=x@w;obj=(y**4).sum(1).mean()/4;g=x.T@(y**3)/len(x)
        tangent=g-w@((w.T@g+g.T@w)/2);t=step
        for _ in range(15):
            new=polar(w-t*tangent);newobj=((x@new)**4).sum(1).mean()/4
            if newobj<=obj-1e-4*t*(tangent**2).sum():break
            t*=.5
        if newobj>obj:break
        w=new;step=min(t*1.2,2.)
        if it%25==0:history.append([it,float(newobj),t])
        if (tangent**2).sum()<1e-9:break
    m=(white@w).numpy()
    if not np.isfinite(m).all():raise FloatingPointError('nonfinite learned matrix')
    return m,dict(seed=seed,train_objective=float(newobj),iterations=it+1,history=history)
