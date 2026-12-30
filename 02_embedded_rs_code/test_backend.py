"""Actual Torch input-casting and unchanged numerical generation-path checks."""
import ast,inspect,types,unittest
import numpy as np
import torch
from PIL import Image
from deps import base_runtime as base
from backend import EccBackend,quantized_input,same_half_bits
import design,modulation


class TorchFacade:
    float16=torch.float16
    cuda=types.SimpleNamespace(synchronize=lambda:None)
    isfinite=staticmethod(torch.isfinite)
    inference_mode=staticmethod(torch.inference_mode)
    def Generator(self,device):
        if device!='cuda':raise ValueError(device)
        return torch.Generator(device='cpu')
    def as_tensor(self,value,device,dtype):
        if device!='cuda':raise ValueError(device)
        self.actual=torch.as_tensor(value,device='cpu',dtype=dtype)
        return self.actual


class Pipe:
    def __call__(self,prompt,**kwargs):
        self.kwargs=kwargs
        return types.SimpleNamespace(images=[Image.new('RGB',(512,512))],nsfw_content_detected=[False])


class Tests(unittest.TestCase):
    def test_known_one_stage_rounding_difference_is_preserved(self):
        z=np.ones((128,128),dtype=np.float64);z.flat[5680]=.3204345847504178
        expected=quantized_input(z)
        actual=torch.as_tensor(z.reshape(1,4,64,64),dtype=torch.float16).numpy()
        self.assertTrue(same_half_bits(actual,expected))
        self.assertFalse(same_half_bits(actual,z.astype(np.float16).reshape(1,4,64,64)))
        self.assertEqual(float(actual.flat[5680]),.3203125)
        b=EccBackend.__new__(EccBackend);b.torch=TorchFacade();b.pipe=Pipe()
        b.forward_scheduler=types.SimpleNamespace(from_config=lambda x:x);b.scheduler_config={}
        b.generate(z,'fixture',23)
        self.assertIs(b.pipe.kwargs['latents'],b.torch.actual)
        self.assertTrue(same_half_bits(b.last_generation_input,expected))
        self.assertTrue(same_half_bits(b.pipe.kwargs['latents'].numpy(),expected))
        self.assertEqual(b.pipe.kwargs['num_inference_steps'],50)
        self.assertEqual(b.pipe.kwargs['guidance_scale'],7.5)

    def test_three_arms_real_torch_casts_match_recipe(self):
        for mode,k,p in (('smoke',10,20),('formal',0,0),('formal',7,15)):
            d,key,nonce,message=design.inputs(mode,k,p)
            for method in modulation.METHODS:
                z,_,_=modulation.encode(method,message,key,nonce,d['amplitude_seed'])
                actual=torch.as_tensor(z.reshape(1,4,64,64),dtype=torch.float16).numpy()
                self.assertTrue(same_half_bits(actual,quantized_input(z)))

    def test_original_generation_ast_unchanged_outside_capture(self):
        import textwrap
        old=ast.parse(textwrap.dedent(inspect.getsource(base.DiffusionBackend.generate))).body[0]
        new=ast.parse(textwrap.dedent(inspect.getsource(EccBackend.generate))).body[0]
        # The three new statements occur between the original finite check and scheduler assignment.
        self.assertEqual(len(new.body),len(old.body)+3)
        del new.body[4:7]
        self.assertEqual(ast.dump(new,include_attributes=False),ast.dump(old,include_attributes=False))

    def test_capture_rejects_unknown_live_conversion_before_pipeline(self):
        b=EccBackend.__new__(EccBackend);b.torch=TorchFacade();b.pipe=Pipe()
        b.forward_scheduler=types.SimpleNamespace(from_config=lambda x:x);b.scheduler_config={}
        as_tensor=b.torch.as_tensor
        def damaged(*args,**kwargs):
            result=as_tensor(*args,**kwargs);result.flatten()[0]=2
            return result
        b.torch.as_tensor=damaged
        with self.assertRaisesRegex(ValueError,'actual input differs'):b.generate(np.ones((128,128)),'fixture',1)
        self.assertFalse(hasattr(b.pipe,'kwargs'))


if __name__=='__main__':unittest.main()
