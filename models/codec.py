"""Frozen RAE encoding and decoding; each network is loaded only when needed."""
import json
import torch
from torch import nn
from transformers import Dinov2WithRegistersModel
from utils.config import ROOT, path
from .rae.src.stage1.decoders import GeneralDecoder
from .rae.src.stage1.decoders.utils import ViTMAEConfig


class Codec:
    def __init__(self, paths, device, encode_batch_size=32, image_size=256):
        self.paths, self.device = paths, torch.device(device)
        self.encode_batch_size = encode_batch_size
        if image_size not in (256, 512):
            raise ValueError('Invalid image size for the RAE codec.')
        self.image_size = image_size
        self.latent_size = image_size//16
        self.encoder_input_size = self.latent_size*14
        metadata = json.loads((path(paths['encoder']) / 'preprocessor_config.json').read_text())
        self.mean = torch.tensor(metadata['image_mean']).view(1, 3, 1, 1).to(device)
        self.std = torch.tensor(metadata['image_std']).view(1, 3, 1, 1).to(device)
        stats = torch.load(path(paths['latent_stats']), map_location='cpu', weights_only=True)
        self.latent_mean = None if stats.get('mean') is None else stats['mean'].to(device)
        self.latent_std = torch.sqrt(stats['var'] + 1e-5).to(device)
        expected = (1, 768, self.latent_size, self.latent_size)
        for value in [self.latent_mean, self.latent_std]:
            if value is not None:
                try:
                    compatible = torch.broadcast_shapes(value.shape, expected) == expected
                except RuntimeError:
                    compatible = False
                if not compatible:
                    raise ValueError(f'Latent statistics {tuple(value.shape)} do not match {image_size}px.')
        self.encoder = self.decoder = None

    def _encoder(self):
        if self.encoder is None:
            # Frozen model constructors may draw CPU randomness even when every
            # parameter is loaded. Lazy loading must not alter resumed RNG streams.
            with torch.random.fork_rng(devices=[]):
                net = Dinov2WithRegistersModel.from_pretrained(path(self.paths['encoder']), local_files_only=True)
            net.layernorm.elementwise_affine = False
            net.layernorm.weight = net.layernorm.bias = None
            self.encoder = net.eval().requires_grad_(False).to(self.device)
        return self.encoder

    def _decoder(self):
        if self.decoder is None:
            config = ViTMAEConfig.from_json_file(str(ROOT / 'models/rae/configs/decoder/ViTXL/config.json'))
            config.hidden_size, config.patch_size, config.image_size = 768, 16, self.image_size
            with torch.device('meta'):
                net = GeneralDecoder(config, num_patches=self.latent_size**2)
            weights = torch.load(path(self.paths['decoder']), map_location='cpu', weights_only=True, mmap=True)
            net.load_state_dict(weights, strict=True, assign=True)
            self.decoder = net.eval().requires_grad_(False).to(self.device)
        return self.decoder.to(self.device)

    @torch.no_grad()
    def encode(self, images):
        if images.dtype != torch.uint8 or images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError('RAE input must be NHWC uint8 RGB images.')
        patches, cls = [], []
        encoder = self._encoder().to(self.device)
        for batch in images.split(self.encode_batch_size):
            x = batch.to(self.device).permute(0, 3, 1, 2).float() / 255.
            x = nn.functional.interpolate(x, (self.encoder_input_size, self.encoder_input_size),
                                          mode='bicubic', align_corners=False)
            hidden = encoder((x-self.mean)/self.std).last_hidden_state
            z = hidden[:, 5:].transpose(1, 2).reshape(len(x), 768, self.latent_size, self.latent_size)
            mean = 0 if self.latent_mean is None else self.latent_mean.to(z)
            z = (z-mean)/self.latent_std.to(z)
            patches.append(z.flatten(2).transpose(1, 2))
            cls.append(hidden[:, [0]])
        return torch.cat(patches), torch.cat(cls)

    @torch.no_grad()
    def decode(self, tokens):
        if tokens.ndim != 3 or tuple(tokens.shape[1:]) != (self.latent_size**2, 768):
            raise ValueError(f'Expected [batch, {self.latent_size**2}, 768] latent tokens for {self.image_size}px.')
        z = tokens.transpose(1, 2).reshape(len(tokens), 768, self.latent_size, self.latent_size)
        mean = 0 if self.latent_mean is None else self.latent_mean.to(z)
        z = z*self.latent_std.to(z)+mean
        decoder = self._decoder()
        output = decoder(z.flatten(2).transpose(1, 2), drop_cls_token=False).logits
        image = decoder.unpatchify(output)*self.std + self.mean
        return (image.permute(0, 2, 3, 1)*255).round().clamp(0, 255).to(torch.uint8)

    def offload_decoder(self):
        if self.decoder is not None:
            self.decoder.cpu()
