"""Matched same-RS image study; decoder never receives evaluation truth."""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
from PIL import Image
from deps import base_runtime as base
import codec
import design
import integrity
import modulation
from backend import EccBackend,quantized_input,same_half_bits

HERE=Path(__file__).resolve().parent


def evaluation(prediction,message,safety):
    return codec.metrics(prediction,message,safety)


def run(args,backend_factory=None):
    integrity.verify_dependencies()
    cases=design.selection(args.mode,args.start)
    p=design.protocol();digest=integrity.bundle_digest()
    if os.environ.get('WM_BUNDLE_DIGEST')!=digest:
        raise ValueError('Launch source digest mismatch')
    model_pin=base.read_json(HERE/'parent_protocol.json')['models']['sd15']
    model=base.verify_model(args.model_path,model_pin)
    runtime=integrity.runtime();integrity.validate_runtime(runtime)
    smoke_binding=None
    if args.mode=='formal':
        from verify_result import verify_run
        if args.smoke is None:raise ValueError('Formal images require a completed verified smoke')
        smoke=verify_run(args.smoke,expected_mode='smoke')
        if any(smoke[k]!=v for k,v in (('source_digest',digest),('model',model),('runtime',runtime))):
            raise ValueError('Smoke and formal identity differ')
        if smoke['safe_inversions']!=15:raise ValueError('Smoke did not exercise every channel/method')
        smoke_binding={'identity_sha256':smoke['identity_sha256'],'artifact_sha256':smoke['artifact_sha256']}
    identity={'schema':'esm-same-rs-run-v1','protocol':p,'source_digest':digest,'model':model,'runtime':runtime,
              'mode':args.mode,'start':args.start,'cases':[design.inputs(args.mode,k,q)[0] for k,q in cases],
              'smoke_binding':smoke_binding}
    identity_sha=base.digest_json(identity)
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    base.write_json(output/'manifest.json',{'identity':identity,'identity_sha256':identity_sha,
                                           'runtime_provenance':integrity.provenance()})
    rows=[]
    with base.AttemptTelemetry(output,identity_sha) as telemetry:
        telemetry.start()
        backend=(backend_factory() if backend_factory else EccBackend(args.model_path,args.model_path,
                    model_pin,model_pin,telemetry=telemetry))
        telemetry.backend_ready(backend.environment)
        for key_index,prompt_index in cases:
            descriptor,key,nonce,message=design.inputs(args.mode,key_index,prompt_index)
            for method in modulation.METHODS:
                stem=output/'cases'/descriptor['case_id']/method;stem.mkdir(parents=True)
                t=time.perf_counter()
                latent,state,coded=modulation.encode(method,message,key,nonce,descriptor['amplitude_seed'])
                encoding_seconds=time.perf_counter()-t
                base.require_latent(latent);base.check_decoder_state(state)
                np.savez_compressed(stem/'source.npz',latent=latent,message=message,code_bits=coded)
                base.write_json(stem/'decoder-state.json',state)
                image,flag,generation_seconds=backend.generate(latent,descriptor['prompt'],descriptor['generation_seed'])
                if not isinstance(flag,(bool,np.bool_)) or not isinstance(image,Image.Image) or image.size!=(512,512):
                    raise ValueError('Malformed generated image or safety decision')
                actual_input=np.asarray(backend.last_generation_input)
                if not same_half_bits(actual_input,quantized_input(latent)):
                    raise ValueError('Missing or changed actual generation tensor')
                np.save(stem/'model-input.npy',actual_input,allow_pickle=False)
                flag=bool(flag);base.require_seconds(generation_seconds)
                image=image.convert('RGB');image.save(stem/'original.png')
                base.write_json(stem/'generation.json',{'safety_flag':flag,'seconds':generation_seconds,'encoding_seconds':encoding_seconds})
                # Read the actual saved PNG before channel transformation.
                with Image.open(stem/'original.png') as loaded: original=loaded.convert('RGB')
                for channel in design.CHANNELS:
                    cell=stem/'channels'/channel;cell.mkdir(parents=True)
                    changed=base.transform(original,channel);changed.save(cell/'channel.png')
                    prediction=None;inversion_seconds=decoding_seconds=None
                    detail={'status':'safety_erasure','corrected_symbols':None}
                    if not flag:
                        with Image.open(cell/'channel.png') as loaded:
                            recovered,inversion_seconds=backend.invert(loaded.convert('RGB'))
                        base.require_latent(recovered);base.require_seconds(inversion_seconds)
                        np.savez_compressed(cell/'recovered.npz',recovered=recovered)
                        t=time.perf_counter();prediction,decoded=modulation.decode(method,recovered,state)
                        decoding_seconds=time.perf_counter()-t
                        detail={k:decoded[k] for k in ('status','corrected_symbols')}
                        np.savez_compressed(cell/'demapped.npz',coded_bits=decoded['coded_bits'],scores=decoded['scores'])
                        if prediction is not None:np.save(cell/'prediction.npy',prediction,allow_pickle=False)
                    row={'case_id':descriptor['case_id'],'key_index':key_index,'prompt_index':prompt_index,
                         'method':method,'channel':channel,'identity_sha256':identity_sha,'safety_flag':flag,
                         'encoding_seconds':encoding_seconds,'generation_seconds':generation_seconds,
                         'inversion_seconds':inversion_seconds,'decoding_seconds':decoding_seconds,
                         'decoder_status':detail['status'],'corrected_symbols':detail['corrected_symbols'],
                         **evaluation(prediction,message,flag)}
                    base.write_json(cell/'record.json',row);rows.append(row)
                    base.atomic_write(output/'records.jsonl',(''.join(base.canonical_json(r)+'\n' for r in rows)).encode())
                    print(base.canonical_json({'completed':len(rows),'expected':len(cases)*15,
                                              'case':descriptor['case_id'],'method':method,'channel':channel}),flush=True)
    base.write_json(output/'complete.json',{'status':'complete','identity_sha256':identity_sha,
                                           'records':len(rows),'files':integrity.files(output)})
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('smoke','formal'),required=True);p.add_argument('--start',type=int,required=True)
    p.add_argument('--model-path',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--smoke',type=Path)
    run(p.parse_args())
