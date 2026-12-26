"""Train Drift-RAE with detached-backbone IDG targets and no EMA."""
import argparse
from functools import partial
import json
import math
import time
import torch
from torch.utils.data import DataLoader, DistributedSampler
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from models.generator import Generator, load_weights, LightningDDTBlock
from models.codec import Codec
from models.drifting import forward_losses
from utils.config import load_config, path, write_json
from utils.runtime import setup, cleanup, barrier
from utils.data import ImageNet, ReplayCache
from utils import checkpoint


def learning_rate(step, config):
    schedule = config.get('lr_schedule', 'cosine')
    if schedule not in ('linear', 'cosine'):
        raise ValueError(f'Unknown learning rate schedule: {schedule}')
    warmup = config['warmup_steps']
    if step < warmup:
        return config['learning_rate']*((step+1)/warmup)
    if schedule == 'linear':
        # Match LambdaLR's zero-based indexing in the original training loop.
        progress = min(1., (step-warmup)/max(1, config['steps']-warmup))
        base = config['learning_rate']
        return base * (1 - (1 - config['final_learning_rate']/base) * progress)
    progress = min(1., (step-warmup)/max(1, config['steps']-warmup-1))
    return config['final_learning_rate']+(config['learning_rate']-config['final_learning_rate'])*.5*(1+math.cos(math.pi*progress))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config/train.yaml')
    parser.add_argument('--set', action='append', default=[], metavar='KEY=VALUE')
    parser.add_argument('--resume', help='Resume a complete training checkpoint.')
    parser.add_argument('--stop-after', type=int, help='Save and stop at this iteration without changing the LR schedule.')
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    train, data = config['training'], config['data']
    end_step = min(train['steps'], args.stop_after) if args.stop_after is not None else train['steps']
    if end_step < 1:
        raise ValueError('The stopping iteration must be positive.')
    if min(train['gradient_samples'], train['positive_samples'], train['classes_per_rank']) < 1 or train['detached_samples'] < 0:
        raise ValueError('Invalid per-class sample counts.')
    if train['gradient_samples']+train['detached_samples'] < 2:
        raise ValueError('A drifting field needs at least two generated samples.')
    if data['incoming_batch'] < train['classes_per_rank'] or train['save_every'] < 1:
        raise ValueError('Invalid incoming batch or checkpoint interval.')
    rank, world, device = setup(config['seed'], config['tf32'])
    try:
        output = path(config['output'])
        output.mkdir(parents=True, exist_ok=True)
        if rank == 0:
            write_json(output/'config.json', config)
            print(f'Global gradient batch: {world*train["classes_per_rank"]*train["gradient_samples"]}; {world} ranks', flush=True)
        generator = Generator(config['model'])
        if not args.resume:
            load_weights(generator, path(config['paths']['flow_checkpoint']), initialization=True)
        generator = generator.train()
        if world > 1:
            policy = partial(transformer_auto_wrap_policy, transformer_layer_cls={LightningDDTBlock})
            generator = FSDP(generator, auto_wrap_policy=policy, device_id=device,
                             use_orig_params=True, sync_module_states=True, limit_all_gathers=True)
        else:
            generator = generator.to(device)
        optimizer = torch.optim.AdamW(generator.parameters(), lr=train['learning_rate'],
                                     betas=tuple(train['betas']), weight_decay=train['weight_decay'], foreach=False)
        codec = Codec(config['paths'], device, data['encode_batch_size'])
        if rank == 0:
            print('Preparing ImageNet index (the first directory scan can be slow on network storage).', flush=True)
            dataset = ImageNet(path(config['paths']['imagenet']), seed=config['seed'], index=path(data['index']))
        barrier()
        if rank != 0:
            dataset = ImageNet(path(config['paths']['imagenet']), seed=config['seed'], index=path(data['index']))
        if rank == 0:
            print(f'Indexed {len(dataset)} training images.', flush=True)
        replay = ReplayCache(dataset, path(data['replay_directory']), train['positive_samples'], config['seed'])
        sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, seed=config['seed'], drop_last=True)
        loader = DataLoader(dataset, batch_size=data['incoming_batch'], sampler=sampler, drop_last=True,
                            num_workers=data['workers'], pin_memory=True,
                            generator=torch.Generator().manual_seed(config['seed']+rank))
        iteration, position, best = 0, dict(epoch=0, batch=0), float('inf')
        if args.resume:
            iteration, position, best = checkpoint.load(path(args.resume), generator, optimizer,
                                                        config, replay, rank, world)
            if rank == 0:
                print(f'Restored model, optimizer, replay and RNG at step {iteration}.', flush=True)
        if len(loader) == 0:
            raise ValueError('No complete training batches.')
        barrier()
        while iteration < end_step:
            epoch, offset = position['epoch'], position['batch']
            dataset.epoch = epoch
            sampler.set_epoch(epoch)
            for batch_index, incoming in enumerate(loader):
                if batch_index < offset:
                    continue
                started = time.monotonic()
                labels = incoming['label'][:train['classes_per_rank']].to(device)
                positives = replay.get(labels.cpu().tolist())
                optimizer.zero_grad(set_to_none=True)
                lr = learning_rate(iteration, train)
                for group in optimizer.param_groups:
                    group['lr'] = lr
                torch.cuda.reset_peak_memory_stats(device)
                main_loss, idg_loss = forward_losses(generator, codec, positives, labels, train)
                (main_loss+idg_loss).backward()
                norm = generator.clip_grad_norm_(train['gradient_clip']) if isinstance(generator, FSDP) else torch.nn.utils.clip_grad_norm_(generator.parameters(), train['gradient_clip'])
                if not torch.isfinite(norm):
                    raise FloatingPointError('Non-finite gradient norm; checkpoint was not overwritten.')
                optimizer.step()
                replay.update(incoming)
                iteration += 1
                position = dict(epoch=epoch, batch=batch_index+1)
                record = dict(step=iteration, main_loss=float(main_loss.detach()), idg_loss=float(idg_loss.detach()),
                              grad_norm=float(norm), lr=lr,
                              peak_allocated_gib=torch.cuda.max_memory_allocated(device)/2**30,
                              seconds=time.monotonic()-started)
                if rank == 0:
                    with (output/'train.jsonl').open('a') as log:
                        log.write(json.dumps(record, allow_nan=False)+'\n')
                    print(record, flush=True)
                improved = False
                evaluation = config['evaluation']
                if evaluation['every'] > 0 and iteration % evaluation['every'] == 0:
                    from utils.evaluation import evaluate
                    eval_config = dict(evaluation, paths=config['paths'], tf32=config['tf32'],
                                       output=str(output/f'eval_{iteration:06d}'))
                    if codec.encoder is not None:
                        codec.encoder.cpu()
                    result = evaluate(generator, codec, eval_config, rank, world, device)
                    if rank == 0 and 'FID' in result['metrics']:
                        improved = result['metrics']['FID'] < best
                        best = min(best, result['metrics']['FID'])
                    if world > 1:
                        values = [improved, best]
                        torch.distributed.broadcast_object_list(values, src=0)
                        improved, best = values
                    if improved:
                        checkpoint.save(output/'best.pt', generator, optimizer, iteration, config,
                                        replay, position, rank, world, best)
                if iteration % train['save_every'] == 0 or iteration == end_step:
                    checkpoint.save(output/'last.pt', generator, optimizer, iteration, config,
                                    replay, position, rank, world, best)
                    if rank == 0:
                        print(f'Saved last.pt at step {iteration}', flush=True)
                if iteration == end_step:
                    break
            if position['batch'] >= len(loader):
                position = dict(epoch=epoch+1, batch=0)
    finally:
        cleanup()


if __name__ == '__main__':
    main()
