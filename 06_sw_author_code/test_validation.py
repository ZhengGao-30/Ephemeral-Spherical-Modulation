"""Actual-author CPU boundaries, protocol coverage, capture, and source provenance."""
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image
import author
import capture
import common
import run_validation


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
    def test_archive_bytes_and_no_pickle_loading(self):
        common.check_vendor()
        self.assertEqual(common.read(common.HERE/'author-provenance.json')['archive_sha256'],
                         '0664f6fc81c67456154ede64046a09cd77e65e8d64c699f29936c949a7562078')
        self.assertFalse(any(p.suffix=='.pkl' for p in (common.HERE/'vendor').iterdir()))
    def test_fixed_grid_and_independent_streams(self):
        cases=[(s,c) for s in (0,1) for c in run_validation.selection('formal',s,0)]
        self.assertEqual(len(cases),32);self.assertEqual(len(set(cases)),32)
        self.assertEqual(run_validation.selection('smoke',9001,0),[9001])
        for mode,s,start in [('formal',0,1),('formal',0,4),('formal',9001,0),('smoke',0,0),('formal',False,0)]:
            with self.assertRaises(ValueError):run_validation.selection(mode,s,start)
        streams=[common.seed(d,s,c) for d in ('message','embedding','generation','posterior') for s,c in cases]
        self.assertEqual(len(set(streams)),len(streams))
        captions=common.read(common.HERE/'captions.json')['captions']
        self.assertEqual(len(captions),16);self.assertEqual(len({c['text'] for c in captions}),16)
    def test_actual_author_constructor_embedding_extraction(self):
        dims=dict(N=3,lm=8,lr=8,t=1,K_len=8,latent_shape=(4,2,4))
        with tempfile.TemporaryDirectory() as tmp:
            first,record=author.signature(0,Path(tmp)/'one','cpu',dims)
            second,_=author.signature(0,Path(tmp)/'two','cpu',dims)
            self.assertTrue(torch.equal(first.T,second.T));self.assertTrue(torch.equal(first.K,second.K))
            message=torch.tensor([[0,1,1,0,0,1,0,1]],dtype=torch.float32)
            with author.torch_seed(999,'cpu'): source=first.embed_watermark(message)
            self.assertTrue(torch.equal(first.extract_watermark(source),message))
            self.assertEqual(list(first.T.shape),[1,32,32]);self.assertFalse(record['loaded_pickle'])
            self.assertEqual(len(list((Path(tmp)/'one'/'fresh-signature').glob('*.pkl'))),1)
    def test_actual_author_preprocess(self):
        prep=author.load('ImagePreprocesser').ImagePreprocesser()
        data=np.zeros((512,512,3),dtype=np.uint8);data[...,0]=255;data[...,1]=127
        result=prep.load_image(Image.fromarray(data),512,'cpu')
        self.assertEqual(result.dtype,torch.float32);self.assertEqual(list(result.shape),[1,3,512,512])
        np.testing.assert_array_equal(result.numpy()[0,1],np.full((512,512),127/255,dtype=np.float32))
    def test_actual_author_wrapper_stage_capture(self):
        from diffusers import StableDiffusionPipeline,DPMSolverMultistepScheduler
        class Vae:
            config=types.SimpleNamespace(scaling_factor=.18215)
            def encode(self,pixels):
                self.pixels=pixels.clone()
                return types.SimpleNamespace(latent_dist=types.SimpleNamespace(parameters=torch.zeros((1,8,64,64)),sample=lambda:torch.full((1,4,64,64),2.,dtype=torch.float32)))
        class Pipe:
            def __init__(self):
                self.scheduler=DPMSolverMultistepScheduler.from_config(common.read(common.HERE/'scheduler_config.json'))
                self.safety_checker=torch.nn.Linear(2,2);self.feature_extractor=object();self.vae=Vae()
            def to(self,device):return self
            def set_progress_bar_config(self,**kwargs):pass
            def __call__(self,*args,**kwargs):
                self.scheduler.set_timesteps(kwargs['num_inference_steps'])
                if kwargs.get('output_type')=='latent':return kwargs['latents'],None
                return types.SimpleNamespace(images=[Image.new('RGB',(512,512))],nsfw_content_detected=[False])
        pipe=Pipe()
        with tempfile.TemporaryDirectory() as tmp, patch.object(StableDiffusionPipeline,'from_pretrained',return_value=pipe):
            model=capture.backend('fixture','cpu')
            self.assertIsNotNone(model.pipe.safety_checker)
            path=Path(tmp);model.pipe.output=path;model.pipe.mode='generation';model.set_gen_scheduler()
            source=torch.ones((1,4,64,64));model.generate(source,'fixture')
            np.testing.assert_array_equal(np.load(path/'model-input.npy'),source.numpy())
            model.pipe.mode='inversion';model.set_inv_scheduler()
            result=model.invert(torch.full((1,3,512,512),.75))
            np.testing.assert_array_equal(np.load(path/'vae-input.npy'),np.full((1,3,512,512),.5,dtype=np.float32))
            np.testing.assert_array_equal(np.load(path/'posterior-sample.npy'),np.full((1,4,64,64),2.,dtype=np.float32))
            np.testing.assert_array_equal(np.load(path/'scaled-posterior.npy'),result.numpy())
            schedule=common.read(path/'scheduler.json')
            self.assertEqual(schedule['class'],'DDIMInverseScheduler');self.assertEqual(len(schedule['state']['timesteps']),50)
    def test_channel_actual_bytes(self):
        y,x=np.indices((512,512));source=Image.fromarray(np.stack((x%256,y%256,(x+y)%256),axis=-1).astype(np.uint8))
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('clean','jpeg70','jpeg50'):
                output=Path(tmp)/name;output.mkdir();path=capture.channel(source,name,output)
                with Image.open(path) as actual:self.assertEqual(actual.size,(512,512));self.assertEqual(actual.mode,'RGB')
                self.assertEqual((output/'channel.jpg').exists(),name!='clean')
    def test_safety_restoration_moves_parameters_and_buffers(self):
        checker=torch.nn.Linear(2,2,dtype=torch.float64)
        checker.register_buffer('calibration',torch.ones(1,dtype=torch.float64))
        moved=capture.restore_checker(checker,'meta')
        self.assertTrue(all(x.device.type=='meta' and x.dtype==torch.float32 for x in list(moved.parameters())+list(moved.buffers())))
        broken=torch.nn.Linear(2,2)
        with patch.object(broken,'to',return_value=broken), self.assertRaisesRegex(ValueError,'device'):
            capture.restore_checker(broken,'meta')
    def test_scheduler_core_pins_and_arrays(self):
        import scheduler_probe
        with tempfile.TemporaryDirectory() as tmp:
            result=scheduler_probe.probe(common.HERE/'scheduler_config.json',Path(tmp)/'schedules.json')
        for stage in ('generation','inversion'):
            state=result['schedules'][stage]['state']
            self.assertEqual(len(state['timesteps']),50);self.assertEqual(len(state['alphas_cumprod']),1000)
            self.assertTrue(np.isfinite(state['timesteps']).all())
        self.assertEqual(result['schedules']['generation']['config']['lambda_min_clipped'], {'nonfinite_float':'-inf'})
    def test_failure_does_not_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            with self.assertRaises(RuntimeError):
                with common.Attempt(path):raise RuntimeError('fixture failure')
            self.assertEqual(common.read(path/'attempt.json')['status'],'failed')
            self.assertFalse((path/'complete.json').exists())


if __name__=='__main__':unittest.main()
