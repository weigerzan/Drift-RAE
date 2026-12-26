"""Full-state checkpoints with optimizer, data position, replay metadata and RNG."""
import os
from pathlib import Path
import torch
import torch.distributed as dist
from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP, StateDictType,
                                    FullStateDictConfig, FullOptimStateDictConfig)
from utils.runtime import rng_state, restore_rng


def save(filename, generator, optimizer, iteration, config, replay, data_state, rank, world, best):
    local = dict(rng=rng_state(), replay=replay.state_dict(), data=data_state)
    ranks = [None]*world if rank == 0 else None
    if world > 1:
        dist.gather_object(local, ranks, dst=0)
    else:
        ranks = [local]
    if isinstance(generator, FSDP):
        with FSDP.state_dict_type(generator, StateDictType.FULL_STATE_DICT,
                                  FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
                                  FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)):
            weights = generator.state_dict()
            optim = FSDP.optim_state_dict(generator, optimizer)
    else:
        weights = {k: v.detach().cpu() for k, v in generator.state_dict().items()}
        optim = optimizer.state_dict()
    if rank == 0:
        value = dict(format_version=1, G=weights, optimizer=optim, iteration=iteration,
                     config=config, ranks=ranks, world_size=world, best_fid=best)
        filename = Path(filename)
        filename.parent.mkdir(parents=True, exist_ok=True)
        temporary = filename.with_name(filename.name+'.tmp')
        torch.save(value, temporary)
        os.replace(temporary, filename)
    if world > 1:
        dist.barrier()


def load(filename, generator, optimizer, config, replay, rank, world):
    checkpoint = torch.load(filename, map_location='cpu', weights_only=True, mmap=True)
    if checkpoint.get('format_version') != 1:
        raise ValueError('Resume needs a train.py checkpoint, not a sampling/flow checkpoint.')
    previous = checkpoint['config']
    # Output/evaluation intervals can change; the optimization/data stream cannot.
    if checkpoint['world_size'] != world:
        raise ValueError('Exact resume requires the original world size.')
    for key in ['model', 'training', 'data', 'seed', 'tf32', 'paths']:
        before, after = previous[key], config[key]
        if key == 'training':
            # Older snapshots always used cosine decay.
            before = {'lr_schedule': 'cosine', **before}
            after = {'lr_schedule': 'cosine', **after}
        ignored = {'data': {'index'}, 'training': {'save_every'}}.get(key, set())
        if ignored:
            before = {k: v for k, v in before.items() if k not in ignored}
            after = {k: v for k, v in after.items() if k not in ignored}
        if before != after:
            raise ValueError(f'Resume configuration differs in {key}.')
    if isinstance(generator, FSDP):
        with FSDP.state_dict_type(generator, StateDictType.FULL_STATE_DICT,
                                  FullStateDictConfig(offload_to_cpu=True, rank0_only=False)):
            generator.load_state_dict(checkpoint['G'], strict=True)
            optim = FSDP.optim_state_dict_to_load(generator, optimizer, checkpoint['optimizer'])
    else:
        generator.load_state_dict(checkpoint['G'], strict=True)
        optim = checkpoint['optimizer']
    optimizer.load_state_dict(optim)
    local = checkpoint['ranks'][rank]
    replay.load_state_dict(local['replay'])
    restore_rng(local['rng'])
    return checkpoint['iteration'], local['data'], checkpoint['best_fid']
