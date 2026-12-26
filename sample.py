"""Generate images and optionally evaluate FID and FD_DINOv2."""
import argparse
from models.generator import Generator, load_weights
from models.codec import Codec
from utils.config import load_config, path, write_json
from utils.runtime import setup, cleanup
from utils.evaluation import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config/sample.yaml')
    parser.add_argument('--set', action='append', default=[], metavar='KEY=VALUE')
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    rank, world, device = setup(config['seed'], config['tf32'])
    try:
        if rank == 0:
            write_json(path(config['output'])/'config.json', config)
        generator = Generator(config['model'])
        keys = load_weights(generator, path(config['checkpoint']))
        generator = generator.eval().requires_grad_(False).to(device)
        if rank == 0:
            print(f'Strictly loaded {keys} tensors from {config["checkpoint"]}', flush=True)
        latent_size = config['model'].get('architecture', {}).get('input_size', 16)
        codec = Codec(config['paths'], device, image_size=latent_size*16)
        evaluate(generator, codec, config, rank, world, device)
    finally:
        cleanup()


if __name__ == '__main__':
    main()
