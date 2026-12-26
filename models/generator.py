"""DiT-DH generator with an optional IDG head."""
import torch
from torch import nn
from .rae.src.stage2.models.DDT_with_registers import DiTwDDTHead, LightningDDTBlock

DEFAULT_ARCH = dict(input_size=16, patch_size=1, in_channels=768,
                    hidden_size=[1152, 2048], depth=[28, 2], num_heads=[16, 16],
                    mlp_ratio=4., class_dropout_prob=.1, num_classes=1000,
                    use_qknorm=False, use_swiglu=True, use_rope=True,
                    use_rmsnorm=True, wo_shift=False, use_pos_embed=True)


class Generator(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.repa_layers = list(config.get('repa_layers', [8, 14]))
        arch = dict(DEFAULT_ARCH, **config.get('architecture', {}))
        self.model = DiTwDDTHead(**arch)
        self.model.set_repa_projector(len(self.repa_layers), config.get('projector_dim', 2048))
        self.cls_token = bool(config.get('cls_token', True))
        registers = int(config.get('registers', 4))
        if registers < 0:
            raise ValueError('Register count must be nonnegative.')
        self.extra_tokens = int(self.cls_token) + registers
        self.model.set_extra_tokens(self.extra_tokens)
        self.tokens = arch['input_size']**2
        self.channels = arch['in_channels']
        for block in self.model.modules():
            if isinstance(block, LightningDDTBlock):
                block.activation_checkpointing = config.get('activation_checkpointing', False)

    def forward(self, labels, noise, head=True):
        # Preserve the original wrapper's RNG draws, including its zero-weight
        # reconstruction coefficient. This allows paired legacy comparisons.
        torch.rand((len(noise), 1, 1), device='cpu').to(noise.device)
        if self.extra_tokens:
            prefix = torch.randn(len(noise), self.extra_tokens, self.channels,
                                 device=noise.device, dtype=noise.dtype)
            x = torch.cat([prefix, noise], dim=1)
        else:
            side = self.model.s_embedder.grid_size[0]
            x = noise.transpose(1, 2).reshape(len(noise), self.channels, side, side)
        t = torch.ones(len(x), device=x.device, dtype=x.dtype)
        alpha = torch.ones_like(t)
        result = self.model(x, t=t, y=labels, alpha=alpha,
                            force_drop_ids=torch.zeros_like(labels),
                            enable_repa_output=head, repa_layer=self.repa_layers)
        velocity, projected = result if head else (result, None)
        output = x - velocity
        if self.extra_tokens:
            patches = output[:, self.extra_tokens:]
            cls = output[:, [0]] if self.cls_token else output[:, :0]
        else:
            patches = output.flatten(2).transpose(1, 2)
            cls = patches[:, :0]
        if projected is not None:
            projected = projected.flatten(2).transpose(1, 2)
        return patches, cls, projected

def load_weights(generator, filename, initialization=False):
    checkpoint = torch.load(filename, map_location='cpu', weights_only=True, mmap=True)
    weights = checkpoint.get('G', checkpoint)
    if initialization:
        if 'G' in checkpoint or any(k.startswith('model.') for k in weights):
            raise ValueError('Training initialization must use the original flow checkpoint; use --resume for a student.')
        weights = dict(weights)
        for prefix in ['enc_feat_rope', 'dec_feat_rope']:
            for suffix in ['freqs_cos', 'freqs_sin']:
                old = f'{prefix}.{suffix}'
                if old in weights:
                    weights[f'{prefix}.rope.{suffix}'] = weights.pop(old)
        result = generator.model.load_state_dict(weights, strict=False)
        allowed = ('alpha_embedder.', 'repa_projector.')
        invalid = [k for k in result.missing_keys if not k.startswith(allowed)]
        if invalid or result.unexpected_keys:
            raise RuntimeError(f'Flow checkpoint mismatch: {invalid}, {result.unexpected_keys}')
    else:
        generator.load_state_dict(weights, strict=True)
    return len(weights)
