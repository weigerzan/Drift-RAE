"""CPU checks for the mathematical changes and checkpoint-compatible wrapper."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F
from models.generator import Generator, load_weights
from models.drifting import drifting_loss, losses
from models.ops import SiLUMultiply
from models.rae.src.stage2.models.DDT_with_registers import DDTModulate, DDTGate
from metrics.frechet import Moments, distance
from utils.data import ReplayCache
from models.codec import Codec


def tiny_config(checkpointing=False):
    return dict(repa_layers=[1, 2], projector_dim=32, activation_checkpointing=checkpointing,
                architecture=dict(input_size=2, in_channels=8, hidden_size=[32, 32],
                                  depth=[2, 1], num_heads=[4, 4]))


def reference_loss(fake, real, temperature):
    # Kept independent of the compact implementation, matching compute_drift.
    fake, real = fake.permute(2, 0, 1, 3), real.permute(2, 0, 1, 3)
    norm = real.norm(dim=-1, keepdim=True).mean(dim=-2, keepdim=True)
    fake, real = fake/norm, real/norm
    noise = torch.randn_like(fake)
    noise /= noise.norm(dim=-1, keepdim=True)
    radius = -temperature*torch.log(1-torch.rand_like(noise[..., [0]]))
    noisy = fake+noise*radius
    pos = torch.cdist(noisy, real.detach())
    neg = torch.cdist(noisy, fake.detach())
    pw = torch.softmax(-pos.detach()/temperature, dim=-1)
    nw = torch.softmax(-(neg.detach()+torch.eye(fake.shape[-2])*1e6)/temperature, dim=-1)
    drift = pw@real - nw@fake.detach()
    drift = drift/drift.norm(dim=-1).mean()
    return F.mse_loss(fake, (fake+drift).detach())


class Core(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(31)

    def test_compact_swiglu_forward_and_gradient(self):
        x = torch.randn(2, 3, 12, dtype=torch.float64, requires_grad=True)
        expected = F.silu(x[..., :6])*x[..., 6:]
        torch.testing.assert_close(SiLUMultiply.apply(x), expected)
        a = torch.autograd.grad(expected.square().sum(), x)[0]
        b = torch.autograd.grad(SiLUMultiply.apply(x).square().sum(), x)[0]
        torch.testing.assert_close(a, b)
        self.assertTrue(torch.autograd.gradcheck(SiLUMultiply.apply, (x,)))

    def test_drifting_reference_forward_and_gradient(self):
        x = torch.randn(2, 5, 4, 8, requires_grad=True)
        y = torch.randn(2, 7, 4, 8)
        state = torch.get_rng_state()
        expected = reference_loss(x, y, .2)
        grad = torch.autograd.grad(expected, x)[0]
        torch.set_rng_state(state)
        actual = drifting_loss(x, y, .2)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, x)[0], grad)

    def test_broadcast_modulation_matches_repeated_conditioning(self):
        for segments in [1, 3, 6]:
            x = torch.randn(2, 6, 8, dtype=torch.float64, requires_grad=True)
            shift = torch.randn(2, segments, 8, dtype=torch.float64, requires_grad=True)
            scale = torch.randn_like(shift, requires_grad=True)
            gate = torch.randn_like(shift, requires_grad=True)
            repeat = 6//segments
            expected = (x*(1+scale.repeat_interleave(repeat, 1))+shift.repeat_interleave(repeat, 1))*gate.repeat_interleave(repeat, 1)
            actual = DDTGate(DDTModulate(x, shift, scale), gate)
            torch.testing.assert_close(actual, expected)
            for a, b in zip(torch.autograd.grad(actual.square().sum(), [x, shift, scale, gate]),
                            torch.autograd.grad(expected.square().sum(), [x, shift, scale, gate])):
                torch.testing.assert_close(a, b)

    def test_head_gradient_isolation(self):
        g = Generator(tiny_config()).train()
        x, cls, head = g(torch.tensor([1, 2, 3]), torch.randn(3, 4, 8))
        # Use the actual drifting IDG objective with generated references.
        _, idg = losses(x[None], head[None], cls[None], torch.randn(1, 5, 4, 8),
                        torch.randn(1, 5, 1, 8), 3, [.2], False)
        idg.backward()
        head_grad = sum(float(p.grad.abs().sum()) for n, p in g.named_parameters()
                        if 'repa_projector' in n and p.grad is not None)
        self.assertGreater(head_grad, 0)
        for name, parameter in g.named_parameters():
            if 'repa_projector' not in name:
                self.assertTrue(parameter.grad is None or not parameter.grad.any(), name)

    def test_checkpointing_and_compact_mlp_match_reference(self):
        a = Generator(tiny_config()).train()
        b = copy.deepcopy(a)
        for module in b.modules():
            if hasattr(module, '_forward'):
                module.activation_checkpointing = True
        labels, noise = torch.tensor([0, 1]), torch.randn(2, 4, 8)
        state = torch.get_rng_state()
        # Independent standard SiLU operation is the unoptimized reference.
        standard = lambda x: F.silu(x.chunk(2, -1)[0])*x.chunk(2, -1)[1]
        with patch.object(SiLUMultiply, 'apply', side_effect=standard):
            out_a = a(labels, noise)
            sum(v.square().mean() for v in out_a).backward()
        torch.set_rng_state(state)
        out_b = b(labels, noise)
        sum(v.square().mean() for v in out_b).backward()
        for x, y in zip(out_a, out_b):
            torch.testing.assert_close(x, y)
        for (n, x), (_, y) in zip(a.named_parameters(), b.named_parameters()):
            if x.grad is not None:
                torch.testing.assert_close(x.grad, y.grad, atol=2e-6, rtol=2e-5, msg=n)

    def test_strict_checkpoint_loading(self):
        g = Generator(tiny_config())
        with tempfile.TemporaryDirectory() as directory:
            filename = Path(directory)/'student.pt'
            torch.save(g.state_dict(), filename)
            load_weights(Generator(tiny_config()), filename)
            wrong = Generator(dict(tiny_config(), registers=2))
            # Register count has no learned shape: cannot be inferred from weights.
            self.assertEqual(wrong.extra_tokens, 3)
            bad = g.state_dict()
            del bad[next(iter(bad))]
            torch.save(bad, filename)
            with self.assertRaises(RuntimeError):
                load_weights(g, filename)

    def test_no_prefix_matches_native_nchw_forward(self):
        cfg = dict(tiny_config(), cls_token=False, registers=0)
        g = Generator(cfg).eval()
        self.assertEqual(g.extra_tokens, 0)
        labels, noise = torch.tensor([1, 2]), torch.randn(2, 4, 8)
        with torch.no_grad():
            observed, cls, head = g(labels, noise)
            x = noise.transpose(1, 2).reshape(2, 8, 2, 2)
            t = torch.ones(2)
            velocity, reference_head = g.model(x, t=t, y=labels, alpha=t,
                force_drop_ids=torch.zeros_like(labels), enable_repa_output=True, repa_layer=[1, 2])
        torch.testing.assert_close(observed, (x-velocity).flatten(2).transpose(1, 2), atol=0, rtol=0)
        torch.testing.assert_close(head, reference_head.flatten(2).transpose(1, 2), atol=0, rtol=0)
        self.assertEqual(tuple(cls.shape), (2, 0, 8))

    def test_online_covariance_and_distance(self):
        x = torch.randn(71, 8, dtype=torch.float64)
        a, b = Moments(), Moments()
        for chunk in x.split(7):
            a.add(chunk)
        b.add(x[:29]); c = Moments(); c.add(x[29:]); b.merge(c)
        torch.testing.assert_close(a.mean, x.mean(0))
        torch.testing.assert_close(a.covariance, torch.cov(x.T))
        torch.testing.assert_close(b.M2, a.M2)
        self.assertLess(distance(a, b), 1e-10)
        shifted = Moments(); shifted.add(x+1)
        self.assertAlmostEqual(distance(a, shifted), 8., places=8)

    def test_replay_resume_reconstructs_pixels(self):
        class Dataset:
            per_class = [list(range(i*10, (i+1)*10)) for i in range(1000)]
            def image(self, index, flip=False):
                value = np.full((256, 256, 3), index % 255, dtype=np.uint8)
                value[:, 0] = 3 if flip else 7
                return value
        with tempfile.TemporaryDirectory() as directory:
            a = ReplayCache(Dataset(), directory, count=2)
            a.get([4])
            a.update(dict(image=torch.from_numpy(Dataset().image(44, True)[None]),
                          label=torch.tensor([4]), index=torch.tensor([44]), flip=torch.tensor([True])))
            b = ReplayCache(Dataset(), directory, count=2)
            b.load_state_dict(a.state_dict())
            torch.testing.assert_close(a.get([4]), b.get([4]))

    def test_lazy_frozen_encoder_preserves_rng(self):
        codec = Codec.__new__(Codec)
        codec.encoder, codec.paths, codec.device = None, {'encoder': 'unused'}, torch.device('cpu')
        def constructor(*args, **kwargs):
            net = torch.nn.Module()
            net.layernorm = torch.nn.LayerNorm(8)
            net.dummy = torch.nn.Linear(8, 8)
            torch.rand(13)
            return net
        state = torch.get_rng_state()
        with patch('models.codec.Dinov2WithRegistersModel.from_pretrained', side_effect=constructor):
            codec._encoder()
        self.assertTrue(torch.equal(state, torch.get_rng_state()))


if __name__ == '__main__':
    unittest.main()
