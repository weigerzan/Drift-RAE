"""The main drifting objective and detached-backbone IDG objective."""
import torch
from torch.nn import functional as F


def drifting_loss(fake, positive, temperature, perturb=True):
    # [classes, samples, tokens, channels] -> independent token/class fields.
    x = fake.permute(2, 0, 1, 3)
    y = positive.detach().permute(2, 0, 1, 3)
    scale = y.norm(dim=-1, keepdim=True).mean(dim=-2, keepdim=True)
    if (scale <= 0).any():
        raise FloatingPointError('A drifting-field positive reference has zero norm.')
    x, y = x/scale, y/scale
    query = x
    if perturb:
        noise = torch.randn_like(x)
        noise = noise/noise.norm(dim=-1, keepdim=True)
        radius = -temperature*torch.log(1-torch.rand_like(noise[..., :1]))
        query = x+noise*radius
    # The field is a stop-gradient target. Keep the original global field
    # normalization across all classes/tokens; do not split a class field.
    with torch.no_grad():
        pos = torch.softmax(-torch.cdist(query.detach(), y)/temperature, dim=-1)
        distances = torch.cdist(query.detach(), x.detach())
        mask = torch.eye(x.shape[-2], device=x.device)*1e6
        neg = torch.softmax(-(distances+mask)/temperature, dim=-1)
        field = pos@y - neg@x.detach()
        normalizer = field.norm(dim=-1).mean()
        if not torch.isfinite(normalizer) or normalizer <= 0:
            raise FloatingPointError('Non-finite or degenerate drifting field.')
        field = field/normalizer
        target = x.detach()+field
    return F.mse_loss(x, target)


def losses(backbone, head, generated_cls, real, real_cls, gradient_samples,
           temperatures=(.02, .05, .2), perturb=True):
    """IDG uses the generated patch distribution as detached positives.

    `head` must already be computed from detached intermediate features.
    Prefix CLS supervision belongs only to the main backbone objective.
    """
    fake = torch.cat([generated_cls, backbone], dim=2)
    positive = torch.cat([real_cls, real], dim=2)
    main = sum(drifting_loss(fake, positive, t, perturb) for t in temperatures)/len(temperatures)
    idg = sum(drifting_loss(head, backbone.detach(), t, perturb) for t in temperatures)/len(temperatures)
    ratio = backbone.shape[1]/gradient_samples
    return main*ratio, idg*ratio


def forward_losses(generator, codec, positive_images, labels, config):
    classes, positives = positive_images.shape[:2]
    real, real_cls = codec.encode(positive_images.flatten(0, 1))
    real = real.reshape(classes, positives, *real.shape[1:])
    real_cls = real_cls.reshape(classes, positives, *real_cls.shape[1:])
    net = generator.module if hasattr(generator, 'module') else generator
    n, extra = config['gradient_samples'], config['detached_samples']
    if extra:
        with torch.no_grad():
            extra_noise = torch.randn(classes*extra, net.tokens, net.channels, device=labels.device)
            extra_fake, extra_cls, extra_head = generator(labels.repeat_interleave(extra), extra_noise)
    shape = (classes, n, net.tokens, net.channels)
    noise = torch.randn(shape, device=labels.device).flatten(0, 1)
    fake, cls, head = generator(labels.repeat_interleave(n), noise)
    fake = fake.reshape(classes, n, net.tokens, net.channels)
    cls = cls.reshape(classes, n, 1, net.channels)
    head = head.reshape(classes, n, net.tokens, net.channels)
    if extra:
        fake = torch.cat([fake, extra_fake.reshape(classes, extra, net.tokens, net.channels)], dim=1)
        cls = torch.cat([cls, extra_cls.reshape(classes, extra, 1, net.channels)], dim=1)
        head = torch.cat([head, extra_head.reshape(classes, extra, net.tokens, net.channels)], dim=1)
    return losses(fake, head, cls, real, real_cls, n, config['temperatures'], config['perturb_queries'])
