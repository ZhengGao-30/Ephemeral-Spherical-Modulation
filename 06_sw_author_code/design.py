"""Immutable two-signature, whole-group design and deterministic numerical settings."""
import os
import torch
import common

CHANNELS=('clean','jpeg70','jpeg50')

def selection(mode, signature_index, start):
    if type(signature_index) is not int or type(start) is not int:
        raise ValueError('Integer signature and start required')
    if mode=='smoke' and signature_index==9001 and start==0:return [9001]
    if mode=='formal' and signature_index in (0,1) and start==0:return list(range(16))
    raise ValueError('Require one complete16-caption signature group or disjoint smoke')


def descriptor(mode, signature_index, caption_index):
    if caption_index not in selection(mode,signature_index,0):raise ValueError('Descriptor outside fixed design')
    p=common.read(common.HERE/'protocol.json')
    captions=common.read(common.HERE/'captions.json')['captions']
    return {'signature_index':signature_index,'caption_index':caption_index,
            'caption_id': 'smoke-9001' if mode=='smoke' else captions[caption_index]['caption_id'],
            'prompt':p['smoke']['caption'] if mode=='smoke' else captions[caption_index]['text'],
            'seeds':{d:common.seed(d,signature_index,caption_index) for d in ('message','embedding','generation')},
            'posterior_seeds':{c:common.seed('posterior',signature_index,caption_index,c) for c in CHANNELS}}


def configure(device):
    torch.set_num_threads(2)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if str(device).startswith('cuda'):
        if os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':raise RuntimeError('Require declared deterministic CUBLAS workspace')
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise RuntimeError('Exactly one assigned visible CUDA GPU required')
        torch.cuda.set_device(0)


def hardware(device):
    result={'execution_device':str(device),'hostname':__import__('platform').node(),
        'pbs_job_id':os.environ.get('PBS_JOBID'),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'cublas_workspace_config':os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        'matmul_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_tf32':torch.backends.cudnn.allow_tf32,
        'cudnn_deterministic':torch.backends.cudnn.deterministic,'cudnn_benchmark':torch.backends.cudnn.benchmark,
        'intraop_threads':torch.get_num_threads(),'interop_threads':torch.get_num_interop_threads()}
    if str(device).startswith('cuda'):
        result.update(gpu=torch.cuda.get_device_name(0),total_gpu_bytes=torch.cuda.get_device_properties(0).total_memory,
                      cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version())
    return result
