"""Full-grid, paired crossed-bootstrap analysis; no partial-grid inference."""
import argparse,json
from pathlib import Path
import numpy as np
from deps import base_runtime as base
import design,integrity,modulation


def weights(draws,seed):
    rng=np.random.default_rng(seed)
    keys=rng.integers(0,8,size=(draws,8));prompts=rng.integers(0,16,size=(draws,16))
    kw=np.stack([(keys==i).sum(1) for i in range(8)],axis=1)
    pw=np.stack([(prompts==i).sum(1) for i in range(16)],axis=1)
    return kw,pw


def estimate(matrix,kw,pw):
    matrix=np.asarray(matrix,dtype=np.float64)
    if matrix.shape!=(8,16) or not np.isfinite(matrix).all():raise ValueError('Invalid paired matrix')
    sampled=np.einsum('dk,dp,kp->d',kw,pw,matrix,optimize=True)/128
    return {'mean':float(matrix.mean()),'ci95':[float(x) for x in np.quantile(sampled,[.025,.975])]}


def validate_rows(rows):
    expected={(k,p,m,c) for k in range(8) for p in range(16) for m in modulation.METHODS for c in design.CHANNELS}
    seen=set()
    if len(rows)!=1920:raise ValueError('Require all 128 paired descriptors and 1920 cells')
    for row in rows:
        ix=(row['key_index'],row['prompt_index'],row['method'],row['channel'])
        if ix not in expected or ix in seen:raise ValueError('Duplicate or wrong full-grid cell')
        seen.add(ix)
        for field in ('decoder_returned','decoder_erasure','safety_erasure','delivered_exact'):
            if type(row[field]) is not bool:raise ValueError('Boolean outcome required')
        returned=row['decoder_returned'];erased=row['decoder_erasure'];safety=row['safety_erasure']
        correct=row['correct_bits']
        if (sum((returned,erased,safety))!=1 or type(correct) is not int or not 0<=correct<=512
            or row['delivered_bit_accuracy']!=correct/512 or row['delivered_exact']!=(returned and correct==512)
            or row['conditional_bit_accuracy']!=(correct/512 if returned else None)
            or (not returned and correct!=0)):
            raise ValueError('Inconsistent erasure/payload accounting')
    return seen


def summarize(rows):
    validate_rows(rows)
    spec=design.protocol()['analysis'];kw,pw=weights(spec['bootstrap_draws'],spec['bootstrap_seed'])
    indexed={(r['key_index'],r['prompt_index'],r['method'],r['channel']):r for r in rows}
    matrices={};cells=[]
    for method in modulation.METHODS:
        for channel in design.CHANNELS:
            ordered=[indexed[k,p,method,channel] for k in range(8) for p in range(16)]
            cell={'method':method,'channel':channel,'n':128,
                  'exact_count':sum(r['delivered_exact'] for r in ordered),
                  'decoder_returned':sum(r['decoder_returned'] for r in ordered),
                  'decoder_erasure':sum(r['decoder_erasure'] for r in ordered),
                  'safety_erasure':sum(r['safety_erasure'] for r in ordered)}
            returned=[r['conditional_bit_accuracy'] for r in ordered if r['decoder_returned']]
            cell['conditional_return_count']=len(returned)
            cell['conditional_bit_accuracy']=float(np.mean(returned)) if returned else None
            for metric in ('delivered_bit_accuracy','delivered_exact'):
                matrix=np.array([r[metric] for r in ordered],dtype=float).reshape(8,16)
                matrices[method,channel,metric]=matrix;cell[metric]=estimate(matrix,kw,pw)
            cells.append(cell)
    contrasts=[]
    for first,second in spec['all_contrasts']:
        for channel in design.CHANNELS:
            cell={'first':first,'second':second,'channel':channel,'n_pairs':128,
                  'primary':first=='esm_rs' and second=='half_normal_rs' and channel=='jpeg50'}
            for metric in ('delivered_bit_accuracy','delivered_exact'):
                matrix=matrices[first,channel,metric]-matrices[second,channel,metric]
                cell[metric]=estimate(matrix,kw,pw)
                cell[metric]['per_key']=[float(x) for x in matrix.mean(1)]
            contrasts.append(cell)
    return {'schema':'esm-same-rs-summary-v1','analysis':spec,'cells':cells,'contrasts':contrasts,
            'records':len(rows),'paired_descriptors':128}


def analyze(paths,output):
    from verify_result import verify_run
    paths=[Path(x) for x in paths]
    if len(paths)!=32 or len({p.resolve() for p in paths})!=32:raise ValueError('Require exactly 32 unique formal shards')
    verified=[verify_run(p,'formal') for p in paths]
    if {r['start'] for r in verified}!=set(range(0,128,4)):raise ValueError('Require each fixed shard exactly once')
    reference=verified[0]
    for r in verified:
        if any(r[k]!=reference[k] for k in ('source_digest','model','runtime')):raise ValueError('Mixed source/model/runtime')
    summary=summarize([row for r in verified for row in r['rows']])
    summary.update(source_digest=reference['source_digest'],model=reference['model'],runtime=reference['runtime'],
                   source_runs=[r['run'] for r in sorted(verified,key=lambda x:x['start'])])
    for p,r in zip(paths,verified):
        if r['artifact_sha256']!={n:base.sha256_file(p/n) for n in r['artifact_sha256']}:raise ValueError('Input changed during analysis')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    base.write_json(output/'summary.json',summary)
    base.write_json(output/'verification.json',{'source_digest':integrity.bundle_digest(),'runs':[
        {k:v for k,v in r.items() if k!='rows'} for r in verified]})
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs',nargs='+',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);a=p.parse_args();analyze(a.runs,a.output)
