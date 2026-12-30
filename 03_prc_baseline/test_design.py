import ast
import copy
import math
from pathlib import Path
import tempfile
import types
import unittest
import numpy as np
import base_runtime as base
import codec
import run_prc
from analyze import crossed


class DesignTests(unittest.TestCase):
    def test_exact_grid_and_disjoint_smoke(self):
        for arm,total,count in (("common",128,4),("native",32,1)):
            cells=[case for start in range(0,total,count) for case in run_prc.selection(arm,"formal",start)]
            self.assertEqual(len(cells),len(set(cells)))
            self.assertEqual(len(cells),total)
            self.assertFalse(set(cells)&set(run_prc.selection(arm,"smoke",0)))
            with self.assertRaises(ValueError):run_prc.selection(arm,"formal",total)

    def test_pairing_reuses_parent_test_payload(self):
        p=base.read_json(Path(__file__).parent/"parent_protocol.json")
        a=run_prc.inputs("formal",3,2)
        b=base.case_inputs(p,"sd21","test",3,2)
        self.assertEqual(a[:3],b[:3])
        np.testing.assert_array_equal(a[3],b[3])

    def test_delivered_and_conditional_are_distinct(self):
        message=np.zeros(512,dtype=bool)
        rows=[codec.metrics(message,message),codec.metrics(None,message)]
        self.assertEqual(np.mean([r["delivered_bit_accuracy"] for r in rows]),.5)
        self.assertEqual(np.mean([r["bit_accuracy"] for r in rows if r["decoder_returned"]]),1)

    def test_crossed_ci(self):
        self.assertEqual(crossed(np.full((8,4),.25),44,500),[.25,.25])

    def test_scheduler_metadata_nonfinite_nested(self):
        from native_backend import scheduler_metadata
        values={"lambda_min_clipped":float("-inf"),
                "nested":({"positive":float("inf"),"nan":float("nan")},
                          [np.float64(.125),np.float32(float("-inf")),None,True,"+Infinity"])}
        with self.assertRaises(ValueError):base.canonical_json(values)
        result=scheduler_metadata(values)
        self.assertEqual(result,{"lambda_min_clipped":"-Infinity",
            "nested":[{"positive":"+Infinity","nan":"NaN"},[.125,"-Infinity",None,True,"+Infinity"]]})
        self.assertEqual(base.canonical_json(result),base.canonical_json(scheduler_metadata(values)))
        self.assertIsInstance(values["nested"],tuple)
        self.assertEqual(values["lambda_min_clipped"],float("-inf"))
        self.assertEqual(values["nested"][0]["positive"],float("inf"))
        self.assertTrue(math.isnan(values["nested"][0]["nan"]))
        self.assertIsInstance(values["nested"][1][0],np.float64)
        self.assertIsNot(result["nested"][1],values["nested"][1])

    def test_real_native_scheduler_telemetry_preserves_config(self):
        from diffusers import DPMSolverMultistepScheduler
        from native_backend import scheduler_metadata
        # Exercise the exact constructor options used by NativeBackend, without
        # importing its pipeline or allocating any model/GPU resources.
        tree=ast.parse((Path(__file__).parent/"native_backend.py").read_text())
        cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=="NativeBackend")
        init=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=="__init__")
        options_node=next(x.value for x in init.body if isinstance(x,ast.Assign)
                         and any(isinstance(t,ast.Attribute) and t.attr=="scheduler_options" for t in x.targets))
        options=eval(compile(ast.Expression(options_node),"native_scheduler_options","eval"),{"dict":dict})
        scheduler=DPMSolverMultistepScheduler(**options)
        original=copy.deepcopy(dict(scheduler.config))
        self.assertEqual(original["lambda_min_clipped"],float("-inf"))
        with self.assertRaises(ValueError):base.canonical_json(original)
        encoded=scheduler_metadata(dict(scheduler.config))
        with tempfile.TemporaryDirectory() as folder:
            with base.AttemptTelemetry(folder,"cpu-regression") as telemetry:
                telemetry.start()
                telemetry.backend_ready({"scheduler_config":encoded})
                self.assertEqual(base.read_json(telemetry.path)["scheduler_config"],encoded)
            self.assertEqual(base.read_json(telemetry.path)["scheduler_config"],encoded)
        self.assertEqual(encoded["lambda_min_clipped"],"-Infinity")
        self.assertEqual(dict(scheduler.config),original)
        for key,value in options.items():self.assertEqual(scheduler.config[key],value)

    def test_native_gradient_memory_optimization_equivalent(self):
        import torch
        from native_backend import decode_without_parameter_gradients
        source=Path(__file__).parent/"vendor/src/inverse_stable_diffusion.py"
        tree=ast.parse(source.read_text())
        cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=="InversableStableDiffusionPipeline")
        method=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=="decode_image_for_gradient_float")
        scope={"torch":torch,"copy":copy}
        exec(compile(ast.Module(body=[method],type_ignores=[]),str(source),"exec"),scope)
        class TinyVAE(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale=torch.nn.Parameter(torch.tensor(.71))
            def decode(self,z):return types.SimpleNamespace(sample=torch.sin(self.scale*z))
        original=types.SimpleNamespace(vae=TinyVAE())
        optimized=types.SimpleNamespace(vae=copy.deepcopy(original.vae).requires_grad_(False))
        z1=torch.linspace(-1,1,64).reshape(1,1,8,8).requires_grad_(True)
        z2=z1.detach().clone().requires_grad_(True)
        a=scope["decode_image_for_gradient_float"](original,z1)
        b=decode_without_parameter_gradients(optimized,z2)
        a.square().sum().backward()
        b.square().sum().backward()
        torch.testing.assert_close(a,b,atol=0,rtol=0)
        torch.testing.assert_close(z1.grad,z2.grad,atol=0,rtol=0)


if __name__=="__main__":unittest.main()
