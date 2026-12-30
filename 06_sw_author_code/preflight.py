"""Local CPU preflight, preserving a truthful distinction between full/reduced size."""
import argparse
import ctypes
from pathlib import Path
import os
import time
import numpy as np
import torch
import author
import common


def memory_budget():
    if os.name!='nt':
        return {'platform':'not-Windows','automatic_full_size_admission':False}
    class M(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in
            ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
    m=M();m.length=ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):raise OSError('Cannot measure host memory')
    required=6*1024**3
    return {'platform':'Windows','physical_available_bytes':m.available,'commit_available_bytes':m.page_available,
            'constructor_live_array_bytes':5*1024**3,'admission_headroom_bytes':required,
            'automatic_full_size_admission':m.available>=required and m.page_available>=required}


def reduced(output,index):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    with common.Attempt(output):
        dims=dict(N=31,lm=128,lr=128,t=1,K_len=128,latent_shape=(4,32,32))
        obj,record=author.signature(index,output,'cpu',dims)
        generator=torch.Generator().manual_seed(common.seed('reduced-roundtrip-message',index))
        message=torch.randint(0,2,(1,128),generator=generator)
        with author.torch_seed(common.seed('reduced-roundtrip-embedding',index),'cpu'):source=obj.embed_watermark(message)
        prediction=obj.extract_watermark(source)
        if not torch.equal(prediction,message.to(prediction)):raise ValueError('Reduced actual-author roundtrip failed')
        np.savez_compressed(output/'roundtrip.npz',message=message.numpy(),source=source.numpy(),prediction=prediction.numpy(),K=obj.K.numpy())
        common.write(output/'signature.json',record)
        common.write(output/'result.json',{'status':'pass','full_size':False,'payload_bits':128,'latent_coordinates':4096,
            'N':31,'K_len':128,'exact':True,'actual_author_constructor_and_methods':True,
            'limitation':'Does not fulfill required512-bit/16384-coordinate full-size validation'})
    common.write(output/'complete.json',{'status':'complete','files':common.files(output)})


def run(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False);common.configure_cache(output)
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    common.runtime(require_author=True)
    budget=memory_budget();common.write(output/'memory-gate.json',budget)
    began=time.perf_counter();results=[]
    for index in (0,1):
        # Recheck the real memory boundary before each independent constructor.
        current=memory_budget()
        target=output/('signature'+str(index))
        if budget['automatic_full_size_admission'] and current['automatic_full_size_admission']:
            author.roundtrip(target,index,'cpu');kind='full'
        else:
            reduced(target,index);kind='reduced'
        results.append({'signature':index,'kind':kind,'path':str(target.resolve()),'memory_before':current})
    summary={'status':'full_size_pass' if all(r['kind']=='full' for r in results) else 'full_size_blocked_reduced_pass',
             'source_digest':common.source_digest(),'runtime':common.runtime(),'elapsed_seconds':time.perf_counter()-began,
             'results':results,'full_size_requirement_satisfied':all(r['kind']=='full' for r in results),
             'remote_execution':False,'scientific_image_results':False}
    common.write(output/'summary.json',summary)
    print(common.canonical(summary))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
