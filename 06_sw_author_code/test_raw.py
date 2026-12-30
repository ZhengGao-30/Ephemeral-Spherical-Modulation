"""Semantic tamper tests; diffusion and signature factories are explicit test doubles.
Actual full-size archived-author roundtrips are separate mandatory preflight evidence.
"""
from contextlib import ExitStack
import argparse,copy,hashlib,os,shutil,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image
import author,capture,common,design,run_validation,verify_raw

class FakeSignature:
    def __init__(self):
        self.K=torch.eye(128)[None];self.K_inv=self.K.transpose(1,2)
    def embed_watermark(self,message):return message.float().repeat(1,32).reshape(1,4,64,64)
    def extract_watermark(self,source):return (source.reshape(1,-1)[:,:512]>.5).float()

def signature(index,output,device='cpu'):
    return FakeSignature(),{'signature_index':index,'python_seed':common.seed('signature-python',index),
        'numpy_seed':common.seed('signature-numpy',index)%(2**32),'device':device,'loaded_pickle':False,
        'dimensions':dict(N=31,lm=512,lr=512,t=1,K_len=128,latent_shape=[4,64,64])}

def binding(obj,record):
    return {'schema':'sw-actual-signature-v1','record':record,'matrix_sha256':{
        'T':'a'*64,'T_inv':'b'*64,'K':author.tensor_sha(obj.K),'K_inv':author.tensor_sha(obj.K_inv)},
        'shapes':{'T':[1,16384,16384],'T_inv':[1,16384,16384],'K':[1,128,128],'K_inv':[1,128,128]}}

class StableDiffusionSafetyChecker(torch.nn.Linear):
    def __init__(self):super().__init__(1,1)
class AutoencoderKL:
    config=types.SimpleNamespace(scaling_factor=.18215)
    def encode(self,pixels):
        from diffusers.models.vae import DiagonalGaussianDistribution
        return types.SimpleNamespace(latent_dist=DiagonalGaussianDistribution(torch.zeros((1,8,64,64))))
class Pipe:
    def __init__(self):
        from diffusers import PNDMScheduler
        self.scheduler=PNDMScheduler.from_config(common.read(common.HERE/'scheduler_config.json'))
        self.safety_checker=StableDiffusionSafetyChecker();self.feature_extractor=object();self.vae=AutoencoderKL()
    def to(self,device):return self
    def set_progress_bar_config(self,**kwargs):pass
    def __call__(self,*args,**kwargs):
        self.scheduler.set_timesteps(kwargs['num_inference_steps'])
        if kwargs.get('output_type')=='latent':return self.source,None
        self.source=kwargs['latents'].clone()
        y,x=np.indices((512,512));im=Image.fromarray(np.stack((x%256,y%256,(x+y)%256),axis=-1).astype(np.uint8))
        return types.SimpleNamespace(images=[im],nsfw_content_detected=[False])

def model_id():
    pin=common.read(common.HERE/'model-pin-reference.json')
    return {'pin':pin,'content_sha256':common.digest(pin['files']),'manifest_sha256':'d'*64}

class RawTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        design.configure('cpu');cls.temp=tempfile.TemporaryDirectory();cls.base=Path(cls.temp.name)/'original'
        from diffusers import StableDiffusionPipeline
        args=argparse.Namespace(mode='smoke',signature=9001,start=0,model_path=Path('fixture'),output=cls.base,smoke=None)
        with patch.object(author,'signature',side_effect=signature),patch.object(author,'signature_binding',side_effect=binding),patch.object(capture,'model_identity',return_value=model_id()),patch.object(StableDiffusionPipeline,'from_pretrained',side_effect=lambda *a,**k:Pipe()),patch.dict(os.environ,SW_BUNDLE_DIGEST=common.source_digest()):
            run_validation.run(args,device='cpu')
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def setUp(self):
        self.path=Path(self.temp.name)/self.id().split('.')[-1];shutil.copytree(self.base,self.path)
        self.stack=ExitStack();self.stack.enter_context(patch.object(author,'signature',side_effect=signature));self.stack.enter_context(patch.object(author,'signature_binding',side_effect=binding))
        self.addCleanup(self.stack.close)
    def seal(self):
        complete=common.read(self.path/'complete.json');complete['files']=common.files(self.path);common.write(self.path/'complete.json',complete)
    def verify(self):return verify_raw.verify_run(self.path,'smoke','cpu')
    def cell(self,name):return self.path/'cases'/'9001'/'jpeg70'/name
    def mutate_array(self,path,operation):
        value=np.load(path,allow_pickle=False);value=operation(value);np.save(path,value,allow_pickle=False);self.seal()
    def test_valid_full_replay_and_artifact_distinction(self):
        self.assertEqual(self.verify()['status'],'cpu_raw_verified')
        self.assertEqual(verify_raw.verify_run(self.path,replay=False)['status'],'artifact_verified')
    def test_rehashed_source_and_model_input_still_rejected(self):
        for name in ('source.npy','model-input.npy'):
            p=self.path/'cases'/'9001'/name
            value=np.load(p);value.flat[0]=.25;np.save(p,value)
        self.seal()
        with self.assertRaisesRegex(ValueError,'source replay'):self.verify()
    def test_rehashed_nan_dtype_and_shape_rejected(self):
        for value in (np.full((1,4,64,64),np.nan,dtype=np.float32),np.zeros((1,4,64,64),dtype=np.float64),np.zeros((16384,),dtype=np.float32)):
            np.save(self.cell('recovered.npy'),value);self.seal()
            with self.assertRaisesRegex(ValueError,'shape/dtype/finiteness'):self.verify()
    def test_rehashed_posterior_draw_rejected(self):
        self.mutate_array(self.cell('posterior-sample.npy'),lambda x:x+.01)
        with self.assertRaisesRegex(ValueError,'posterior random draw'):self.verify()
    def test_rehashed_scaling_rejected(self):
        self.mutate_array(self.cell('scaled-posterior.npy'),lambda x:x*.99)
        with self.assertRaisesRegex(ValueError,'scaling'):self.verify()
    def test_rehashed_preprocess_rejected(self):
        self.mutate_array(self.cell('preprocessed.npy'),lambda x:x+.01)
        with self.assertRaisesRegex(ValueError,'preprocessing'):self.verify()
    def test_rehashed_decode_and_metrics_rejected(self):
        self.mutate_array(self.cell('prediction.npy'),lambda x:1-x)
        rows=common.read(self.path/'records.json')
        for row in rows:
            if row['channel']=='jpeg70':
                row.update(delivered_bit_accuracy=0.,delivered_exact=False);common.write(self.cell('record.json'),row)
        common.write(self.path/'records.json',rows);self.seal()
        with self.assertRaisesRegex(ValueError,'hard decoder'):self.verify()
    def test_rehashed_scheduler_rejected(self):
        value=common.read(self.cell('scheduler.json'));value['state']['timesteps'][0]+=1;common.write(self.cell('scheduler.json'),value);self.seal()
        with self.assertRaisesRegex(ValueError,'scheduler'):self.verify()
    def test_rehashed_jpeg_bytes_rejected(self):
        p=self.cell('channel.jpg');p.write_bytes(p.read_bytes()+b'wrong');self.seal()
        with self.assertRaisesRegex(ValueError,'JPEG bytes'):self.verify()
    def test_rehashed_duplicate_cells_rejected(self):
        rows=common.read(self.path/'records.json');rows[-1]=copy.deepcopy(rows[0]);common.write(self.path/'records.json',rows);self.seal()
        with self.assertRaisesRegex(ValueError,'repeated'):self.verify()
    def test_rehashed_failed_attempt_rejected(self):
        value=common.read(self.path/'attempt.json');value['status']='failed';common.write(self.path/'attempt.json',value);self.seal()
        with self.assertRaisesRegex(ValueError,'hardware attempt'):self.verify()
    def test_rehashed_safety_device_rejected(self):
        value=common.read(self.path/'backend.json');value['safety_checker_device']='cuda:0';common.write(self.path/'backend.json',value);self.seal()
        with self.assertRaisesRegex(ValueError,'safety checker'):self.verify()
    def test_existing_attempt_never_reused(self):
        args=argparse.Namespace(mode='smoke',signature=9001,start=0,model_path=Path('fixture'),output=self.path,smoke=None)
        with patch.object(capture,'model_identity',return_value=model_id()),patch.dict(os.environ,SW_BUNDLE_DIGEST=common.source_digest()),self.assertRaises(FileExistsError):run_validation.run(args,device='cpu')

if __name__=='__main__':unittest.main()
