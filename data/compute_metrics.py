"""Build ImageNet-256 reference statistics for FID and FD_DINOv2."""
import argparse
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics.features import Features
from metrics.frechet import Moments
from utils.config import load_config, path
from utils.data import preprocess


@torch.no_grad()
def compute(loader, extractors, device):
    moments = {name: Moments() for name in extractors}
    for step, (images, _) in enumerate(loader, 1):
        images = images.to(device, non_blocking=True)
        for name, network in extractors.items():
            moments[name].add(network(images))
        if step % 100 == 0 or step == len(loader):
            print(f'Batch {step}/{len(loader)}', flush=True)

    result = {}
    for name, stats in moments.items():
        if stats.count < 2 or stats.count != len(loader.dataset):
            raise ValueError(f'Invalid image count for {name}: {stats.count}')
        result[name] = dict(count=torch.tensor(stats.count, dtype=torch.int32),
                            mean=stats.mean.float(), M2=stats.M2.float())
    return result


def main():
    paths = load_config('config/sample.yaml')['paths']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=paths['imagenet'])
    parser.add_argument('--output', default=paths['real_stats'])
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    output = path(args.output)
    if output.exists() or output.is_symlink():
        parser.error(f'{output} already exists. Choose another --output.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = ImageFolder(path(args.data), loader=preprocess)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                        pin_memory=device.type == 'cuda')
    print(f'Processing {len(dataset)} images on {device}', flush=True)
    networks = {name: Features(name, paths).eval().to(device) for name in ('FID', 'FD_DINOv2')}
    result = compute(loader, networks, device)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as stream:
        torch.save(result, stream)
    print(f'Saved {output}')


if __name__ == '__main__':
    main()
