"""Image preprocessing and frozen feature networks for evaluation."""
import torch
from torch import nn
from torchvision.models import inception_v3
from torchvision.transforms.functional import resize, InterpolationMode
from utils.config import path


class Features(nn.Module):
    def __init__(self, name, paths):
        super().__init__()
        self.name = name
        if name == 'FID':
            net = inception_v3(weights=None, init_weights=False, aux_logits=True, transform_input=False)
            net.load_state_dict(torch.load(path(paths['inception']), map_location='cpu', weights_only=True), strict=True)
            net.aux_logits, net.fc = False, nn.Identity()
        elif name == 'FD_DINOv2':
            net = torch.hub.load(str(path(paths['dinov2_repo'])), 'dinov2_vitl14', source='local',
                                 pretrained=False, verbose=False)
            net.load_state_dict(torch.load(path(paths['dinov2_weights']), map_location='cpu', weights_only=True), strict=True)
        else:
            raise ValueError(f'Unknown metric: {name}')
        self.net = net.eval().requires_grad_(False).to(memory_format=torch.channels_last)

    @torch.no_grad()
    def forward(self, images):
        if images.dtype != torch.uint8 or images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError('Metric input must be NHWC uint8 RGB images.')
        x = images.permute(0, 3, 1, 2).float()
        if self.name == 'FID':
            x = resize(x/127.5-1, [299, 299], InterpolationMode.BICUBIC, antialias=True)
        else:
            x = resize(x/255., [224, 224], InterpolationMode.BICUBIC, antialias=True)
            mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
            std = x.new_tensor([.229, .224, .225])[None, :, None, None]
            x = (x-mean)/std
        return self.net(x)
