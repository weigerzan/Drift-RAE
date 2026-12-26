"""Single-process and torchrun setup shared by the two public entry points."""
from datetime import timedelta
import os
import random
import numpy as np
import torch
import torch.distributed as dist


def setup(seed, tf32=True):
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    if not torch.cuda.is_available():
        raise RuntimeError('The public training and sampling commands require a CUDA GPU.')
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0)))
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high' if tf32 else 'highest')
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    if world > 1:
        dist.init_process_group('nccl', device_id=device, timeout=timedelta(minutes=60))
    random.seed(seed + rank)
    np.random.seed((seed + rank) % 2**32)
    torch.manual_seed(seed + rank)
    return rank, world, device


def barrier():
    if dist.is_initialized():
        dist.barrier()


def cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()


def rng_state():
    state = np.random.get_state()
    return {'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state(),
            'python': random.getstate(),
            'numpy': (state[0], state[1].tolist(), *state[2:])}


def restore_rng(state):
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state(state['cuda'])
    random.setstate(state['python'])
    value = state['numpy']
    np.random.set_state((value[0], np.asarray(value[1], dtype=np.uint32), *value[2:]))
