"""Full read-only author-source, stage, decoder and completeness audit."""
import argparse
import hashlib
import inspect
import io
import os
import platform
import re
import tempfile
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import author,common,design


def need(condition,message):
    if not condition:raise ValueError(message)


def array(path,shape,dtype):
    value=np.load(path,allow_pickle=False)
    need(isinstance(value,np.ndarray) and value.shape==shape and value.dtype==np.dtype(dtype) and np.isfinite(value).all(),'Wrong array shape/dtype/finiteness: '+str(path))
    return value


def equal(a,b,message):
    a=np.asarray(a);b=np.asarray(b)
    need(a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes(),message)


def seconds(value):
    need(type(value) in (int,float) and np.isfinite(value) and value>=0,'Invalid timing')


def image(path):
    with Image.open(path) as im:
        need(im.format=='PNG' and im.mode=='RGB' and im.size==(512,512),'Wrong PNG image')
        return im.copy()


def expected_schedules():
    from diffusers import DPMSolverMultistepScheduler,DDIMInverseScheduler,PNDMScheduler
    config=common.read(common.HERE/'scheduler_config.json');result={}
    need(config['_class_name']=='PNDMScheduler','Unexpected packaged original scheduler')
    config=PNDMScheduler.from_config(config).config
    for name,cls in [('generation',DPMSolverMultistepScheduler),('inversion',DDIMInverseScheduler)]:
        s=cls.from_config(config);s.set_timesteps(50,device='cpu');result[name]=author.snapshot(s)
    return result


def vae_scale():
    from diffusers import AutoencoderKL
    config=common.read(common.HERE/'vae_config.json')
    pin=common.read(common.HERE/'model-pin-reference.json')
    need(common.sha(common.HERE/'vae_config.json')==pin['files']['vae/config.json'],'Wrong pinned VAE config')
    return float(config.get('scaling_factor',inspect.signature(AutoencoderKL.__init__).parameters['scaling_factor'].default))


def metadata(path,expected_mode=None):
    path=Path(path);common.check_vendor()
    manifest=common.read(path/'manifest.json');identity=manifest['identity'];complete=common.read(path/'complete.json')
    identity_sha=common.digest(identity)
    need(identity['schema']=='sw-author-validation-run-v2' and manifest['identity_sha256']==complete['identity_sha256']==identity_sha,'Wrong run identity')
    need(identity['source_digest']==common.source_digest(),'Wrong scientific source')
    need(identity['protocol']==common.read(common.HERE/'protocol.json'),'Wrong frozen protocol')
    need(identity['runtime']==common.runtime(require_author=True),'Wrong numerical runtime')
    mode,sig,start=identity['mode'],identity['signature_index'],identity['start']
    need(expected_mode is None or mode==expected_mode,'Wrong mode')
    cases=design.selection(mode,sig,start)
    need(identity['cases']==[design.descriptor(mode,sig,i) for i in cases],'Wrong case descriptors')
    model=identity['model'];pin=common.read(common.HERE/'model-pin-reference.json')
    need(model['pin']==pin and model['content_sha256']==common.digest(pin['files']) and re.fullmatch('[0-9a-f]{64}',model['manifest_sha256']),'Wrong model binding')
    need(complete['status']=='complete' and complete['files']==common.files(path),'Incomplete or changed artifact file inventory')
    attempt=common.read(path/'attempt.json')
    need(attempt['status']=='completed' and attempt['identity_sha256']==identity_sha and attempt['source_digest']==identity['source_digest'] and attempt['runtime']==identity['runtime'],'Wrong completed hardware attempt')
    hardware=attempt['hardware'];device=identity['execution_device']
    need(device in ('cpu','cuda:0') and hardware['execution_device']==device,'Wrong execution device')
    need(hardware['intraop_threads']==2 and hardware['interop_threads']==1 and hardware['matmul_tf32'] is False and hardware['cudnn_tf32'] is False and hardware['cudnn_deterministic'] is True and hardware['cudnn_benchmark'] is False,'Wrong numerical controls')
    if device=='cuda:0':
        need(hardware['cublas_workspace_config']==':4096:8','Wrong deterministic CUBLAS workspace')
        need(isinstance(attempt['pbs_job_id'],str) and re.fullmatch(r'\d+\.[A-Za-z0-9.-]+',attempt['pbs_job_id']) and hardware['pbs_job_id']==attempt['pbs_job_id'],'Missing original PBS job identity')
        need(type(hardware['total_gpu_bytes']) is int and hardware['total_gpu_bytes']>0 and bool(hardware['gpu']),'Missing GPU identity')
        for field in ('gpu_peak_allocated_bytes','gpu_peak_reserved_bytes'):
            need(type(attempt[field]) is int and 0<attempt[field]<=hardware['total_gpu_bytes'],'Missing measured GPU memory')
    seconds(attempt['elapsed_seconds']);need(type(attempt['peak_rss_bytes']) is int and attempt['peak_rss_bytes']>0,'Missing host RSS')
    if mode=='smoke':need(identity['smoke_binding'] is None,'Smoke cannot depend on itself')
    else:
        binding=identity['smoke_binding'];need(set(binding)=={'identity_sha256','complete_sha256'} and all(re.fullmatch('[0-9a-f]{64}',str(v)) for v in binding.values()),'Missing exact smoke binding')
    signature=common.read(path/'signature.json');need(common.digest(signature)==identity['signature_sha256'],'Wrong signature binding')
    record=signature['record'];need(record['signature_index']==sig and record['python_seed']==common.seed('signature-python',sig) and record['numpy_seed']==common.seed('signature-numpy',sig)%(2**32) and record['device']==device and record['loaded_pickle'] is False,'Wrong author signature provenance')
    need(record['dimensions']==dict(N=31,lm=512,lr=512,t=1,K_len=128,latent_shape=[4,64,64]),'Wrong author dimensions')
    need(signature['shapes']=={'T':[1,16384,16384],'T_inv':[1,16384,16384],'K':[1,128,128],'K_inv':[1,128,128]},'Wrong signature shapes')
    for name in ('K','K_inv'):
        a=array(path/(name+'.npy'),(1,128,128),'float32')
        need(hashlib.sha256(a.tobytes()).hexdigest()==signature['matrix_sha256'][name],'Wrong saved frame bytes')
    equal(array(path/'K_inv.npy',(1,128,128),'float32'),array(path/'K.npy',(1,128,128),'float32').transpose(0,2,1),'Wrong inverse frame')
    backend=common.read(path/'backend.json')
    need(backend['safety_checker']=='StableDiffusionSafetyChecker' and backend['safety_checker_device']==device and backend['safety_checker_dtype']=='float32' and type(backend['safety_checker_parameters']) is int and backend['safety_checker_parameters']>0,'Wrong restored safety checker')
    need(backend['vae_class']=='AutoencoderKL' and backend['vae_scaling_factor']==vae_scale(),'Wrong VAE metadata')
    need(backend['generation_guidance_scale']==7.5 and backend['inversion_guidance_scale']==1.0 and backend['generation_steps']==backend['inversion_steps']==50,'Wrong pipeline settings')
    rows=common.read(path/'records.json');expected={(c,h) for c in cases for h in design.CHANNELS}
    need(len(rows)==complete['records']==len(expected),'Wrong record count')
    seen=set()
    for row in rows:
        ix=(row['caption_index'],row['channel'])
        need(ix in expected and ix not in seen,'Missing, repeated or wrong cell');seen.add(ix)
        need(row['signature_index']==sig and row['identity_sha256']==identity_sha and row['signature_sha256']==identity['signature_sha256'],'Mixed signature or cell identity')
    return identity,identity_sha,signature,attempt,rows


def verify_run(path,expected_mode=None,device=None,replay=True):
    started=time.perf_counter()
    path=Path(path)
    identity,identity_sha,signature,attempt,rows=metadata(path,expected_mode)
    sig=identity['signature_index'];device=torch.device(device or identity['execution_device'])
    if replay:
        need(str(device)==identity['execution_device'],'Full replay must use recorded device class')
        design.configure(device)
        if device.type=='cuda':
            need(os.environ.get('PBS_JOBID')==attempt['pbs_job_id'] and platform.node()==attempt['hostname'], 'CUDA replay must run in the original PBS job on the original host')
            need(design.hardware(device)==attempt['hardware'], 'CUDA replay device or numerical controls changed')
            torch.cuda.reset_peak_memory_stats()
    schedules=expected_schedules();scale=vae_scale();obj=None
    with tempfile.TemporaryDirectory(prefix='sw-author-verifier-') as temporary:
        if replay:
            obj,record=author.signature(sig,Path(temporary),str(device))
            need(common.digest(author.signature_binding(obj,record))==identity['signature_sha256'],'Author signature/frame replay differs')
        rt=common.read(path/'full-size-roundtrip.json')
        need(rt=={'exact':True,'payload_bits':512,'coordinates':16384,'signature_sha256':identity['signature_sha256']},'Missing full-size roundtrip')
        with np.load(path/'full-size-roundtrip.npz',allow_pickle=False) as saved:
            need(set(saved.files)=={'message','source','prediction'},'Wrong roundtrip arrays')
            truth=author.message(sig,-1,device if replay else 'cpu').cpu().numpy()
            equal(saved['message'],truth,'Wrong roundtrip message')
            need(saved['source'].shape==(1,4,64,64) and saved['source'].dtype==np.float32 and np.isfinite(saved['source']).all(),'Malformed roundtrip source')
            equal(saved['prediction'],truth.astype(np.float32),'Roundtrip prediction differs')
            if replay:
                with author.torch_seed(common.seed('signature-roundtrip',sig),device):source=obj.embed_watermark(torch.from_numpy(truth).to(device))
                equal(saved['source'],source.cpu().numpy(),'Roundtrip source replay differs')
                equal(saved['prediction'],obj.extract_watermark(source).cpu().numpy(),'Roundtrip decoder replay differs')
        cache={}
        for row in rows:
            index,channel=row['caption_index'],row['channel'];case=path/'cases'/str(index);cell=case/channel
            need(common.read(cell/'record.json')==row,'Cell and aggregate rows differ')
            if index not in cache:
                descriptor=design.descriptor(identity['mode'],sig,index)
                need(common.read(case/'descriptor.json')==descriptor,'Wrong descriptor')
                truth=author.message(sig,index,'cpu').numpy();equal(array(case/'message.npy',(1,512),'int64'),truth,'Payload replay differs')
                source=array(case/'source.npy',(1,4,64,64),'float32');equal(array(case/'model-input.npy',(1,4,64,64),'float32'),source,'Actual model input differs from source')
                if replay:
                    with author.torch_seed(descriptor['seeds']['embedding'],device):expected=obj.embed_watermark(torch.from_numpy(truth).to(device))
                    equal(source,expected.cpu().numpy(),'Author source replay differs')
                generation=common.read(case/'generation.json')
                need(type(generation['safety_flag']) is bool and generation['prompt']==descriptor['prompt'] and generation['identity_sha256']==identity_sha and generation['signature_sha256']==identity['signature_sha256'],'Wrong generation metadata')
                seconds(generation['seconds']);seconds(generation['encoding_seconds'])
                need(common.read(case/'scheduler.json')==schedules['generation'],'Generation scheduler differs')
                cache[index]=(descriptor,truth,generation,image(case/'original.png'))
            descriptor,truth,generation,original=cache[index]
            buffer=io.BytesIO()
            if channel=='clean':
                need(not (cell/'channel.jpg').exists(),'Clean channel has unexpected JPEG');transformed=original.copy()
            else:
                original.save(buffer,format='JPEG',quality=int(channel[4:]),subsampling=2)
                need((cell/'channel.jpg').read_bytes()==buffer.getvalue(),'JPEG bytes differ from frozen channel')
                with Image.open(io.BytesIO(buffer.getvalue())) as jpg:transformed=jpg.convert('RGB')
            png=io.BytesIO();transformed.save(png,format='PNG')
            need((cell/'channel.png').read_bytes()==png.getvalue(),'Channel PNG differs')
            actual_image=image(cell/'channel.png')
            need(type(row['safety_erasure']) is bool and row['safety_erasure']==generation['safety_flag'],'Wrong safety-erasure flag')
            need(type(row['delivered_exact']) is bool and type(row['delivered_bit_accuracy']) in (int,float),'Wrong metric types')
            if row['safety_erasure']:
                need(set(p.name for p in cell.iterdir())=={'record.json','channel.png'}|({'channel.jpg'} if channel!='clean' else set()),'Safety-erased image has inversion artifacts')
                need(row['delivered_bit_accuracy']==0 and row['delivered_exact'] is False and row['inversion_seconds'] is None and row['decoding_seconds'] is None,'Safety erasure left denominator or gained timing')
                continue
            seconds(row['inversion_seconds']);seconds(row['decoding_seconds'])
            pixels=(np.asarray(actual_image).astype(np.float32)/np.float32(255)).transpose(2,0,1)[None]
            equal(array(cell/'preprocessed.npy',(1,3,512,512),'float32'),pixels,'Author image preprocessing differs')
            equal(array(cell/'vae-input.npy',(1,3,512,512),'float32'),2*pixels-1,'VAE input differs')
            parameters=array(cell/'posterior-parameters.npy',(1,8,64,64),'float32')
            sample=array(cell/'posterior-sample.npy',(1,4,64,64),'float32')
            scaled=array(cell/'scaled-posterior.npy',(1,4,64,64),'float32')
            if replay:
                from diffusers.models.vae import DiagonalGaussianDistribution
                with author.torch_seed(descriptor['posterior_seeds'][channel],device):draw=DiagonalGaussianDistribution(torch.from_numpy(parameters).to(device)).sample()
                equal(sample,draw.cpu().numpy(),'Actual posterior random draw differs')
                expected_scaled=(draw*scale).cpu().numpy()
            else:expected_scaled=sample*np.float32(scale)
            equal(scaled,expected_scaled,'VAE posterior scaling differs')
            recovered=array(cell/'recovered.npy',(1,4,64,64),'float32');prediction=array(cell/'prediction.npy',(1,512),'float32')
            need(np.isin(prediction,(0,1)).all(),'Nonbinary decoded message')
            if replay:equal(prediction,obj.extract_watermark(torch.from_numpy(recovered).to(device)).cpu().numpy(),'Actual author hard decoder replay differs')
            need(common.read(cell/'scheduler.json')==schedules['inversion'],'Inversion scheduler differs')
            need(row['delivered_bit_accuracy']==float((prediction==truth).mean()) and row['delivered_exact']==bool(np.array_equal(prediction,truth)),'Wrong useful-payload metric')
    need(common.read(path/'complete.json')['files']==common.files(path),'Artifacts changed during verification')
    return {'status':('raw_verified' if identity['execution_device']=='cuda:0' else 'cpu_raw_verified') if replay else 'artifact_verified',
        'source_digest':identity['source_digest'],'mode':identity['mode'],'signature_index':sig,'start':identity['start'],
        'run':str(path.resolve()),'records':len(rows),'safe_inversions':sum(not r['safety_erasure'] for r in rows),
        'identity_sha256':identity_sha,'signature_sha256':identity['signature_sha256'],'execution_device':identity['execution_device'],
        'original_pbs_job_id':attempt['pbs_job_id'],'same_device_author_replay':replay,'runtime':identity['runtime'],'model':identity['model'],
        'verification_resources':{'elapsed_seconds':time.perf_counter()-started,'peak_rss_bytes':common.peak_rss(),
            'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated() if replay and device.type=='cuda' else None,
            'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved() if replay and device.type=='cuda' else None},
        'artifact_sha256':{name:common.sha(path/name) for name in ('manifest.json','complete.json','records.json')}}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--mode',choices=('smoke','formal'),required=True)
    p.add_argument('--device',choices=('cpu','cuda:0'),default='cuda:0');a=p.parse_args()
    print(common.canonical(verify_run(a.run,a.mode,a.device)),flush=True)
