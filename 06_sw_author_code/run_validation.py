"""One actual author signature per complete group; immutable attempts only."""
import argparse
import gc
import os
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import author,capture,common,design

selection=design.selection


def verified(path):
    from verify_raw import verify_run
    report=verify_run(path,replay=False)
    return common.read(Path(path)/'manifest.json')['identity'],common.read(Path(path)/'records.json'),report['artifact_sha256']['complete.json']


def run(args, backend_factory=None, device=None):
    device=torch.device(device or 'cuda:0')
    design.configure(device)
    common.check_vendor();runtime=common.runtime(require_author=True)
    digest=common.source_digest()
    if os.environ.get('SW_BUNDLE_DIGEST')!=digest:raise ValueError('Launch source digest differs')
    cases=selection(args.mode,args.signature,args.start)
    p=common.read(common.HERE/'protocol.json');model_id=capture.model_identity(args.model_path)
    smoke_binding=None
    if args.mode=='formal':
        if args.smoke is None:raise ValueError('Complete verified disjoint smoke required')
        smoke,rows,binding=verified(args.smoke)
        if smoke['mode']!='smoke' or len(rows)!=3 or any(r['safety_erasure'] for r in rows):raise ValueError('All three actual smoke inversions required')
        if any(smoke[k]!=v for k,v in [('source_digest',digest),('runtime',runtime),('model',model_id)]):raise ValueError('Smoke source/runtime/model differs')
        smoke_binding={'identity_sha256':common.digest(smoke),'complete_sha256':binding}
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False);common.configure_cache(output)
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
    rows=[]
    with common.Attempt(output) as attempt:
        attempt.data['hardware']=design.hardware(device)
        obj,record=author.signature(args.signature,output,str(device))
        signature=author.signature_binding(obj,record);signature_sha=common.digest(signature)
        common.write(output/'signature.json',signature)
        for name in ('K','K_inv'):capture.save_tensor(output/(name+'.npy'),getattr(obj,name))
        identity={'schema':'sw-author-validation-run-v2','source_digest':digest,'runtime':runtime,'model':model_id,
            'mode':args.mode,'signature_index':args.signature,'start':args.start,'cases':[design.descriptor(args.mode,args.signature,i) for i in cases],
            'protocol':p,'smoke_binding':smoke_binding,'signature_sha256':signature_sha,'execution_device':str(device)}
        identity_sha=common.digest(identity);attempt.data['identity_sha256']=identity_sha
        common.write(output/'manifest.json',{'identity':identity,'identity_sha256':identity_sha})
        truth=author.message(args.signature,-1,device)
        with author.torch_seed(common.seed('signature-roundtrip',args.signature),device):latent=obj.embed_watermark(truth)
        prediction=obj.extract_watermark(latent)
        if not torch.equal(prediction,truth.to(prediction)):raise ValueError('Actual author full-size roundtrip failed')
        np.savez_compressed(output/'full-size-roundtrip.npz',message=truth.cpu().numpy(),source=latent.cpu().numpy(),prediction=prediction.cpu().numpy())
        common.write(output/'full-size-roundtrip.json',{'exact':True,'payload_bits':512,'coordinates':16384,'signature_sha256':signature_sha})
        model=backend_factory() if backend_factory else capture.backend(args.model_path,str(device))
        common.write(output/'backend.json',model.capture_metadata)
        preprocesser=author.load('ImagePreprocesser').ImagePreprocesser()
        for index in cases:
            case=output/'cases'/str(index);case.mkdir(parents=True)
            descriptor=design.descriptor(args.mode,args.signature,index);common.write(case/'descriptor.json',descriptor)
            message=author.message(args.signature,index,device);capture.save_tensor(case/'message.npy',message)
            with author.torch_seed(descriptor['seeds']['embedding'],device):source,encoding_seconds=capture.timed_call(lambda:obj.embed_watermark(message),device)
            if source.dtype!=torch.float32 or source.shape!=(1,4,64,64):raise ValueError('Wrong source shape/dtype')
            capture.save_tensor(case/'source.npy',source)
            model.set_gen_scheduler();model.pipe.output=case;model.pipe.mode='generation'
            with author.torch_seed(descriptor['seeds']['generation'],device):image,generation_seconds=capture.timed_call(lambda:model.generate(source,descriptor['prompt']),device)
            if not isinstance(image,Image.Image) or image.size!=(512,512):raise ValueError('Invalid generated image')
            image.convert('RGB').save(case/'original.png');flag=model.pipe.flag
            if type(flag) is not bool:raise ValueError('Missing Boolean safety decision')
            common.write(case/'generation.json',{'prompt':descriptor['prompt'],'safety_flag':flag,'seconds':generation_seconds,'encoding_seconds':encoding_seconds,
                'identity_sha256':identity_sha,'signature_sha256':signature_sha})
            with Image.open(case/'original.png') as loaded:original=loaded.convert('RGB')
            for channel in design.CHANNELS:
                cell=case/channel;cell.mkdir();image_path=capture.channel(original,channel,cell)
                row={'signature_index':args.signature,'caption_index':index,'channel':channel,'identity_sha256':identity_sha,'signature_sha256':signature_sha,
                    'safety_erasure':flag,'delivered_bit_accuracy':0.,'delivered_exact':False,'inversion_seconds':None,'decoding_seconds':None}
                if not flag:
                    pixels=preprocesser.load_image(str(image_path),512,device);capture.save_tensor(cell/'preprocessed.npy',pixels)
                    model.set_inv_scheduler();model.pipe.output=cell;model.pipe.mode='inversion'
                    with author.torch_seed(descriptor['posterior_seeds'][channel],device):recovered,seconds=capture.timed_call(lambda:model.invert(pixels),device)
                    capture.save_tensor(cell/'recovered.npy',recovered)
                    prediction,decoding_seconds=capture.timed_call(lambda:obj.extract_watermark(recovered),device)
                    capture.save_tensor(cell/'prediction.npy',prediction)
                    row.update(inversion_seconds=seconds,decoding_seconds=decoding_seconds,delivered_bit_accuracy=float((prediction==message).float().mean().item()),
                               delivered_exact=bool(torch.equal(prediction,message.to(prediction))))
                common.write(cell/'record.json',row);rows.append(row);common.write(output/'records.json',rows)
                print(common.canonical({'completed':len(rows),'expected':len(cases)*3,'signature':args.signature,'caption':index,'channel':channel}),flush=True)
        if common.digest(author.signature_binding(obj,record))!=signature_sha:raise ValueError('Signature matrices changed during group')
        if capture.model_identity(args.model_path)!=model_id:raise ValueError('Model files changed during attempt')
        if common.source_digest()!=digest:raise ValueError('Scientific source changed during attempt')
        if device.type=='cuda':
            attempt.data['gpu_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
            attempt.data['gpu_peak_reserved_bytes']=torch.cuda.max_memory_reserved()
        del model,obj;gc.collect()
    common.write(output/'complete.json',{'status':'complete','identity_sha256':identity_sha,'records':len(rows),'files':common.files(output)})
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='command',required=True)
    rt=sub.add_parser('roundtrip');rt.add_argument('--output',type=Path,required=True);rt.add_argument('--signature',type=int,choices=(0,1),default=0)
    im=sub.add_parser('images');im.add_argument('--mode',choices=('smoke','formal'),required=True);im.add_argument('--signature',type=int,required=True)
    im.add_argument('--start',type=int,required=True);im.add_argument('--model-path',type=Path,required=True);im.add_argument('--output',type=Path,required=True);im.add_argument('--smoke',type=Path)
    a=parser.parse_args()
    if a.command=='roundtrip':author.roundtrip(a.output,a.signature)
    else:run(a)
