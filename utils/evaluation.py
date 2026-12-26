"""Shared one-step sampling and evaluation; no training data is needed."""
import math
import time
import torch
from PIL import Image
from torchvision.utils import make_grid
from metrics.features import Features
from metrics.frechet import Moments, distance
from utils.config import path, write_json
from utils.runtime import barrier


@torch.no_grad()
def generate(generator, labels, cfg):
    net = generator.module if hasattr(generator, 'module') else generator
    template = torch.randn(len(labels), net.tokens, net.channels, device=labels.device)
    noise = torch.randn_like(template)
    patches, _, projected = generator(labels, noise, head=(cfg != 1.))
    return patches if cfg == 1. else patches+(cfg-1.)*(patches-projected)


@torch.no_grad()
def evaluate(generator, codec, config, rank, world, device):
    count, batch = config['num_samples'], config['batch_size']
    if count < 1 or batch < 1 or (config['metrics'] and count < 2):
        raise ValueError('Positive sample/batch counts are required; metrics need >=2 samples.')
    if len(set(config['metrics'])) != len(config['metrics']):
        raise ValueError('Duplicate metric names.')
    output = path(config['output'])
    output.mkdir(parents=True, exist_ok=True)
    low_memory = config.get('low_memory', False)
    if low_memory and hasattr(generator, 'module'):
        raise ValueError('Per-batch CPU offloading is only available in sample.py, not FSDP training.')
    previous_training = generator.training
    generator.eval()
    extractors, moments = {}, {name: Moments() for name in config['metrics']}
    stats = torch.load(path(config['paths']['real_stats']), map_location='cpu', weights_only=True) if moments else {}
    for name in moments:
        if name not in stats:
            raise ValueError(f'Real statistics do not include {name}.')
    # Seeded evaluation must not change the subsequent training RNG stream.
    with torch.random.fork_rng(devices=[device.index]):
        torch.manual_seed(config['seed']+rank)
        started = time.monotonic()
        for step in range(math.ceil(count/(batch*world))):
            start = (step*world+rank)*batch
            indices = torch.arange(start, start+batch, device=device)
            valid = min(batch, max(0, count-start))
            # All ranks execute the same number/shape of forwards (including FSDP).
            if low_memory:
                generator.to(device)
            latent = generate(generator, indices.remainder(1000), config['cfg'])
            if low_memory:
                generator.cpu()
                torch.cuda.empty_cache()
            images = codec.decode(latent)[:valid]
            del latent
            if low_memory:
                codec.offload_decoder()
            if valid:
                if rank == 0 and step == 0:
                    grid = make_grid(images[:32].permute(0, 3, 1, 2), nrow=8, padding=2)
                    Image.fromarray(grid.permute(1, 2, 0).cpu().numpy()).save(output/'preview.png')
                if config.get('save_images', False):
                    folder = output/'images'
                    folder.mkdir(exist_ok=True)
                    for index, image in zip(range(start, start+valid), images.cpu().numpy()):
                        Image.fromarray(image).save(folder/f'{index:06d}.png')
                for name in moments:
                    if name not in extractors:
                        extractors[name] = Features(name, config['paths']).to(device)
                    extractor = extractors[name].to(device)
                    moments[name].add(extractor(images))
                    if low_memory:
                        extractor.cpu()
            if rank == 0 and (step % 20 == 0 or step+1 == math.ceil(count/(batch*world))):
                print(f'sampling {min(count, (step+1)*batch*world)}/{count}, elapsed={time.monotonic()-started:.1f}s', flush=True)
    del extractors
    if low_memory:
        generator.to(device)
    codec.offload_decoder()
    torch.cuda.empty_cache()
    result = dict(num_samples=count, batch_size_per_rank=batch, world_size=world,
                  cfg=config['cfg'], seed=config['seed'], tf32=config['tf32'],
                  moment_precision='CPU FP64', feature_precision='FP32',
                  metrics={}, elapsed_seconds=time.monotonic()-started)
    for name, state in moments.items():
        merged = state.gather(rank, world)
        if rank == 0:
            if merged.count != count:
                raise RuntimeError(f'Metric sample count is {merged.count}, expected {count}.')
            torch.save(merged.state_dict(), output/f'{name}_moments.pt')
            result['metrics'][name] = distance(merged, Moments(**stats[name]))
    if rank == 0:
        write_json(output/'metrics.json', result)
        print(result, flush=True)
    generator.train(previous_training)
    barrier()
    return result
