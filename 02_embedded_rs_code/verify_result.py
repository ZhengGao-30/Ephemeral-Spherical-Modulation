"""Full raw, source, channel, hard-decision RS and erasure accounting audit."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from deps import base_runtime as base
import codec,design,integrity,modulation
from backend import quantized_input,same_half_bits


def need(condition,message):
    if not condition:raise ValueError(message)


def verify_run(path,expected_mode=None):
    integrity.verify_dependencies();path=Path(path)
    manifest=base.read_json(path/'manifest.json');identity=manifest['identity']
    complete=base.read_json(path/'complete.json');identity_sha=base.digest_json(identity)
    need(manifest['identity_sha256']==complete['identity_sha256']==identity_sha,'Identity differs')
    need(identity['source_digest']==integrity.bundle_digest(),'Wrong source')
    need(identity['protocol']==design.protocol(),'Wrong protocol')
    integrity.validate_runtime(identity['runtime'])
    mode,start=identity['mode'],identity['start']
    need(expected_mode is None or mode==expected_mode,'Wrong execution mode')
    cases=design.selection(mode,start)
    need(identity['cases']==[design.inputs(mode,k,p)[0] for k,p in cases],'Wrong descriptors')
    model=identity['model'];pin=base.read_json(design.HERE/'parent_protocol.json')['models']['sd15']
    need(all(model[k]==pin[k] for k in ('model_id','revision')),'Wrong SD1.5 model')
    need(bool(model['files']) and model['content_sha256']==base.digest_json(model['files']),'Wrong model content binding')
    need(complete['files']==integrity.files(path),'Changed or incomplete artifact file set')
    rows=[json.loads(line) for line in (path/'records.jsonl').read_text().splitlines()]
    expected={(k,p,m,c) for k,p in cases for m in modulation.METHODS for c in design.CHANNELS}
    need(complete['status']=='complete' and complete['records']==len(rows)==len(expected),'Wrong record count')
    if mode=='formal':
        binding=identity['smoke_binding']
        need(set(binding)=={'identity_sha256','artifact_sha256'} and len(binding['identity_sha256'])==64,'Missing smoke binding')
        need(set(binding['artifact_sha256'])=={'manifest.json','complete.json','records.jsonl'},'Incomplete smoke artifact binding')
    else:need(identity['smoke_binding'] is None,'Smoke cannot depend on itself')
    seen=set();cache={}
    for row in rows:
        ix=(row['key_index'],row['prompt_index'],row['method'],row['channel'])
        need(ix in expected and ix not in seen,'Wrong or duplicated cell');seen.add(ix)
        k,p,method,channel=ix;d,key,nonce,message=design.inputs(mode,k,p)
        need(row['identity_sha256']==identity_sha and row['case_id']==d['case_id'],'Wrong result identity')
        stem=path/'cases'/d['case_id']/method
        if ix[:3] not in cache:
            z,state,coded=modulation.encode(method,message,key,nonce,d['amplitude_seed'])
            with np.load(stem/'source.npz',allow_pickle=False) as data:
                need(set(data.files)=={'latent','message','code_bits'},'Wrong source arrays')
                stored=data['latent'];base.require_latent(stored)
                need(stored.dtype==np.float64 and np.allclose(stored,z,rtol=1e-12,atol=1e-12),'Source replay differs')
                actual_input=np.load(stem/'model-input.npy',allow_pickle=False)
                need(same_half_bits(actual_input,quantized_input(stored)) and same_half_bits(actual_input,quantized_input(z)),
                     'Actual model input differs from the source replay')
                need(np.array_equal(data['message'],message) and np.array_equal(data['code_bits'],coded),'Wrong payload/codeword')
            need(base.read_json(stem/'decoder-state.json')==state,'Wrong decoder state')
            gen=base.read_json(stem/'generation.json');need(type(gen['safety_flag']) is bool,'Wrong safety decision')
            base.require_seconds(gen['seconds']);base.require_seconds(gen['encoding_seconds'])
            with Image.open(stem/'original.png') as im:
                need(im.mode=='RGB' and im.size==(512,512) and im.format=='PNG','Wrong original PNG');image=im.copy()
            cache[ix[:3]]=(state,gen,image)
        state,gen,image=cache[ix[:3]];cell=stem/'channels'/channel
        need(base.read_json(cell/'record.json')==row,'Cell and aggregate rows differ')
        with Image.open(cell/'channel.png') as im:
            need(im.mode=='RGB' and im.size==(512,512) and im.format=='PNG','Wrong transformed PNG')
            need(np.array_equal(np.asarray(im),np.asarray(base.transform(image,channel))),'Wrong channel transform')
        need(type(row['safety_flag']) is bool and row['safety_flag']==gen['safety_flag'],'Inconsistent safety flag')
        need(row['generation_seconds']==gen['seconds'] and row['encoding_seconds']==gen['encoding_seconds'],'Inconsistent times')
        prediction=None;detail={'status':'safety_erasure','corrected_symbols':None}
        if gen['safety_flag']:
            need(not any((cell/n).exists() for n in ('recovered.npz','demapped.npz','prediction.npy')),'Safety erasure has recovery')
            need(row['inversion_seconds'] is None and row['decoding_seconds'] is None,'Safety erasure has timing')
        else:
            with np.load(cell/'recovered.npz',allow_pickle=False) as data:
                need(set(data.files)=={'recovered'},'Wrong recovered arrays');recovered=data['recovered']
            base.require_latent(recovered);base.require_seconds(row['inversion_seconds']);base.require_seconds(row['decoding_seconds'])
            prediction,decoded=modulation.decode(method,recovered,state)
            detail={k:decoded[k] for k in ('status','corrected_symbols')}
            with np.load(cell/'demapped.npz',allow_pickle=False) as saved:
                need(set(saved.files)=={'coded_bits','scores'} and saved['coded_bits'].dtype==np.bool_,'Wrong demapped arrays')
                need(np.array_equal(saved['coded_bits'],decoded['coded_bits'])
                     and np.array_equal(saved['scores'],decoded['scores']),'Changed pre-RS decision or sum')
            if prediction is None:need(not (cell/'prediction.npy').exists(),'Decoder erasure has invented payload')
            else:
                saved=np.load(cell/'prediction.npy',allow_pickle=False)
                need(saved.dtype==np.bool_ and np.array_equal(saved,prediction),'Saved RS prediction differs')
        need(row['decoder_status']==detail['status'] and row['corrected_symbols']==detail['corrected_symbols'],'Wrong decoder status')
        expected_metrics=codec.metrics(prediction,message,gen['safety_flag'])
        need(all(row.get(k)==v for k,v in expected_metrics.items()),'Payload or erasure metrics differ')
    attempts=[base.read_json(p) for p in (path/'attempts').glob('*.json')]
    need(len(attempts)==1 and attempts[0]['status']=='completed' and attempts[0]['run_identity_sha256']==identity_sha,'Not one complete hardware attempt')
    return {'status':'raw_verified','mode':mode,'start':start,'source_digest':identity['source_digest'],
            'model':model,'runtime':identity['runtime'],'rows':rows,'identity_sha256':identity_sha,'run':str(path.resolve()),
            'safe_inversions':sum(not r['safety_flag'] for r in rows),
            'artifact_sha256':{n:base.sha256_file(path/n) for n in ('manifest.json','complete.json','records.jsonl')}}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--mode',choices=('smoke','formal'),required=True)
    a=p.parse_args();r=verify_run(a.run,a.mode);r['records']=len(r.pop('rows'))
    print(base.canonical_json(r))
