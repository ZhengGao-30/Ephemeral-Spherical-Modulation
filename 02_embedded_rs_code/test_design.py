"""CPU image-boundary fixtures and independent bootstrap arithmetic."""
import argparse,contextlib,copy,io,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
import analyze,codec,design,integrity,modulation,run_ecc,verify_result
from backend import quantized_input
from deps import base_runtime as base


def mock_runtime():
    return {'python':'cpu-fixture','reedsolo':'vendored1.7.0-pure-python','packages':dict.fromkeys(
        ('numpy','Pillow','scipy','torch','diffusers','transformers','accelerate','safetensors','pycryptodome'),'fixture')}


def mock_model():
    pin=base.read_json(design.HERE/'parent_protocol.json')['models']['sd15']
    files={'model_index.json':'f'*64}
    return dict(model_id=pin['model_id'],revision=pin['revision'],files=files,pin_sha256='e'*64,content_sha256=base.digest_json(files))


class FakeBackend:
    environment={'backend':'cpu-fixture'}
    def __init__(self,safety=False):self.safety=safety
    def generate(self,latent,prompt,seed):
        self.z=latent.copy();self.last_generation_input=quantized_input(latent)
        y,x=np.indices((512,512));a=np.stack(((x+y)%256,x%256,y%256),axis=2).astype(np.uint8)
        return Image.fromarray(a),self.safety,.001
    def invert(self,image):return self.z.copy(),.002


def synthetic_rows():
    rows=[]
    for k in range(8):
        for p in range(16):
            for mi,m in enumerate(modulation.METHODS):
                for ci,c in enumerate(design.CHANNELS):
                    erased=(k+p+mi+ci)%19==0;safety=(k+p+mi+ci)%23==0 and not erased
                    returned=not (erased or safety)
                    correct=512 if returned and (k+2*p+mi+ci)%3 else 500
                    if not returned:correct=0
                    rows.append(dict(key_index=k,prompt_index=p,method=m,channel=c,correct_bits=correct,
                        decoder_returned=returned,decoder_erasure=erased,safety_erasure=safety,
                        delivered_exact=returned and correct==512,delivered_bit_accuracy=correct/512,
                        conditional_bit_accuracy=correct/512 if returned else None))
    return rows


class DesignTests(unittest.TestCase):
    def test_grid_fresh_paired_randomness(self):
        cases=[case for start in range(0,128,4) for case in design.selection('formal',start)]
        self.assertEqual(len(cases),128);self.assertEqual(len(set(cases)),128)
        old=base.read_json(design.HERE/'parent_protocol.json')
        for k,p in ((0,0),(7,15)):
            d,key,nonce,message=design.inputs('formal',k,p)
            prior=base.case_inputs(old,'sd15','test',k,p)
            self.assertNotEqual(d['amplitude_seed'],prior[0]['amplitude_seed'])
            self.assertNotEqual(d['generation_seed'],prior[0]['generation_seed'])
            self.assertNotEqual(nonce,prior[2]);self.assertFalse(np.array_equal(message,prior[3]))
        for mode,start in (('formal',1),('formal',128),('smoke',4),('bad',0),('formal',False)):
            with self.assertRaises(ValueError):design.selection(mode,start)

    def make_smoke(self,path,safety=False):
        args=argparse.Namespace(mode='smoke',start=0,model_path=Path('unused'),output=path,smoke=None)
        with patch.object(base,'verify_model',return_value=mock_model()),patch.object(integrity,'runtime',return_value=mock_runtime()),patch.dict(os.environ,{'WM_BUNDLE_DIGEST':integrity.bundle_digest()}),contextlib.redirect_stdout(io.StringIO()):
            rows=run_ecc.run(args,lambda:FakeBackend(safety))
        return rows

    def test_complete_raw_smoke_and_tamper(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'smoke';rows=self.make_smoke(path)
            report=verify_result.verify_run(path,'smoke')
            self.assertEqual(len(rows),15);self.assertEqual(report['safe_inversions'],15)
            self.assertTrue(all(r['delivered_exact'] for r in rows))
            # Even a self-consistently rehashed incorrect score is rejected by raw decoding.
            changed=copy.deepcopy(rows);changed[0]['correct_bits']=511;changed[0]['delivered_bit_accuracy']=511/512
            changed[0]['conditional_bit_accuracy']=511/512;changed[0]['delivered_exact']=False
            base.atomic_write(path/'records.jsonl',(''.join(base.canonical_json(r)+'\n' for r in changed)).encode())
            r=changed[0];cell=path/'cases'/r['case_id']/r['method']/'channels'/r['channel']
            base.write_json(cell/'record.json',r)
            complete=base.read_json(path/'complete.json');complete['files']=integrity.files(path);base.write_json(path/'complete.json',complete)
            with self.assertRaisesRegex(ValueError,'Payload or erasure metrics'):verify_result.verify_run(path,'smoke')

    def test_raw_actual_input_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'smoke';rows=self.make_smoke(path)
            r=rows[0];input_path=path/'cases'/r['case_id']/r['method']/'model-input.npy'
            actual=np.load(input_path,allow_pickle=False);actual.view(np.uint16).flat[0]^=1
            np.save(input_path,actual,allow_pickle=False)
            complete=base.read_json(path/'complete.json');complete['files']=integrity.files(path);base.write_json(path/'complete.json',complete)
            with self.assertRaisesRegex(ValueError,'Actual model input differs'):verify_result.verify_run(path,'smoke')

    def test_safety_retained_and_formal_gate(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'smoke';rows=self.make_smoke(path,True)
            report=verify_result.verify_run(path,'smoke')
            self.assertEqual(report['safe_inversions'],0)
            self.assertTrue(all(r['safety_erasure'] and not r['decoder_erasure'] for r in rows))
            args=argparse.Namespace(mode='formal',start=0,model_path=Path('unused'),output=Path(t)/'formal',smoke=path)
            with patch.object(base,'verify_model',return_value=mock_model()),patch.object(integrity,'runtime',return_value=mock_runtime()),patch.dict(os.environ,{'WM_BUNDLE_DIGEST':integrity.bundle_digest()}):
                with self.assertRaisesRegex(ValueError,'Smoke did not exercise'):run_ecc.run(args,lambda:FakeBackend())
            self.assertFalse(args.output.exists())

    def test_formal_binding_and_existing_attempt(self):
        with tempfile.TemporaryDirectory() as t:
            smoke=Path(t)/'smoke';self.make_smoke(smoke)
            args=argparse.Namespace(mode='formal',start=0,model_path=Path('unused'),output=Path(t)/'formal',smoke=smoke)
            with patch.object(base,'verify_model',return_value=mock_model()),patch.object(integrity,'runtime',return_value=mock_runtime()),patch.dict(os.environ,{'WM_BUNDLE_DIGEST':integrity.bundle_digest()}),contextlib.redirect_stdout(io.StringIO()):
                rows=run_ecc.run(args,lambda:FakeBackend())
                with self.assertRaises(FileExistsError):run_ecc.run(args,lambda:FakeBackend())
            report=verify_result.verify_run(args.output,'formal')
            self.assertEqual(len(rows),60);self.assertEqual(len(report['rows']),60)
            binding=base.read_json(args.output/'manifest.json')['identity']['smoke_binding']
            self.assertEqual(binding['artifact_sha256'],verify_result.verify_run(smoke,'smoke')['artifact_sha256'])
            wrong=mock_runtime();wrong['packages']['numpy']='different'
            args.output=Path(t)/'wrong-runtime'
            with patch.object(base,'verify_model',return_value=mock_model()),patch.object(integrity,'runtime',return_value=wrong),patch.dict(os.environ,{'WM_BUNDLE_DIGEST':integrity.bundle_digest()}):
                with self.assertRaisesRegex(ValueError,'Smoke and formal identity differ'):run_ecc.run(args,lambda:FakeBackend())
            self.assertFalse(args.output.exists())

    def test_wrong_source_blocks_before_output(self):
        with tempfile.TemporaryDirectory() as t:
            args=argparse.Namespace(mode='smoke',start=0,model_path=Path('unused'),output=Path(t)/'smoke',smoke=None)
            with patch.dict(os.environ,{'WM_BUNDLE_DIGEST':'f'*64}):
                with self.assertRaisesRegex(ValueError,'source digest'):run_ecc.run(args,lambda:FakeBackend())
            self.assertFalse(args.output.exists())

    def test_bootstrap_independent_direct_index(self):
        draws=5000;seed=2026092108
        kw,pw=analyze.weights(draws,seed)
        rng=np.random.default_rng(seed);ks=rng.integers(0,8,size=(draws,8));ps=rng.integers(0,16,size=(draws,16))
        for matrix in (np.zeros((8,16)),np.arange(128).reshape(8,16)/512,np.random.default_rng(44).integers(-1,2,size=(8,16))):
            direct=np.array([matrix[k[:,None],p[None,:]].mean() for k,p in zip(ks,ps)])
            estimate=analyze.estimate(matrix,kw,pw)
            np.testing.assert_array_equal(estimate['ci95'],np.quantile(direct,[.025,.975]))
            self.assertEqual(estimate['mean'],matrix.mean())

    def test_summary_full_grid_accounting_and_contrasts(self):
        rows=synthetic_rows();s=analyze.summarize(rows)
        self.assertEqual(len(s['cells']),15);self.assertEqual(len(s['contrasts']),15)
        self.assertEqual(sum(c['primary'] for c in s['contrasts']),1)
        for cell in s['cells']:
            r=[r for r in rows if (r['method'],r['channel'])==(cell['method'],cell['channel'])]
            self.assertEqual(cell['decoder_returned']+cell['decoder_erasure']+cell['safety_erasure'],128)
            self.assertEqual(cell['exact_count'],sum(x['correct_bits']==512 for x in r))
            self.assertEqual(cell['delivered_bit_accuracy']['mean'],sum(x['correct_bits'] for x in r)/(128*512))
        for contrast in s['contrasts']:
            cells=[next(c for c in s['cells'] if c['method']==m and c['channel']==contrast['channel']) for m in (contrast['first'],contrast['second'])]
            for metric in ('delivered_bit_accuracy','delivered_exact'):
                self.assertAlmostEqual(contrast[metric]['mean'],cells[0][metric]['mean']-cells[1][metric]['mean'])

    def test_partial_duplicate_or_false_erasures_rejected(self):
        rows=synthetic_rows()
        for changed in (rows[:-1],rows[:-1]+[rows[0]]):
            with self.assertRaises(ValueError):analyze.summarize(changed)
        changed=copy.deepcopy(rows);changed[0]['correct_bits']=512
        with self.assertRaises(ValueError):analyze.summarize(changed)
        with tempfile.TemporaryDirectory() as t:
            output=Path(t)/'analysis'
            with self.assertRaises(ValueError):analyze.analyze([],output)
            self.assertFalse(output.exists())


if __name__=='__main__':unittest.main()
