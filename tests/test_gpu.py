"""Optional full-size GPU checks: DRIFT_FULL_GPU_TEST=1 python -m unittest tests.test_gpu -v."""
import json
import os
import unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F
from models.generator import Generator, load_weights, LightningDDTBlock
from models.ops import SiLUMultiply
from utils.config import load_config, path, write_json
from utils.runtime import setup


@unittest.skipUnless(os.environ.get('DRIFT_FULL_GPU_TEST') == '1', 'Full GPU checks are opt-in.')
class FullGPU(unittest.TestCase):
    def test_legacy_wrapper_and_memory_equivalence(self):
        config = load_config('config/sample.yaml')
        tf32 = os.environ.get('DRIFT_TEST_TF32') == '1'
        _, _, device = setup(2026, tf32)
        g = Generator(config['model'])
        load_weights(g, path(config['checkpoint']))
        g.to(device).train()
        labels = torch.tensor([0, 1], device=device)
        noise = torch.randn(2, 256, 768, device=device)
        cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        with torch.no_grad():
            actual = g(labels, noise)
            torch.set_rng_state(cpu_rng); torch.cuda.set_rng_state(gpu_rng)
            # Compute the reference output using the same model weights.
            reconstruction = torch.rand((2, 1, 1)).to(device)
            x = noise+torch.zeros_like(noise)*0.*reconstruction
            prefix = torch.randn(2, 5, 768, device=device)
            x = torch.cat([prefix, x], dim=1)
            velocity, head = g.model(x, torch.ones(2, device=device), labels,
                                     torch.ones(2, device=device), force_drop_ids=torch.zeros_like(labels),
                                     enable_repa_output=True, repa_layer=[8, 14])
            expected = ((x-velocity)[:, 5:], (x-velocity)[:, [0]], head.flatten(2).transpose(1, 2))
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
        del actual, expected, x, velocity, head, prefix
        standard = lambda x: F.silu(x.chunk(2, -1)[0])*x.chunk(2, -1)[1]
        def modulate(x, shift, scale):
            n = x.shape[1]//shift.shape[1]
            return x*(1+scale.repeat_interleave(n, 1))+shift.repeat_interleave(n, 1)
        def gate(x, scale):
            return x*scale.repeat_interleave(x.shape[1]//scale.shape[1], 1)
        module = 'models.rae.src.stage2.models.DDT_with_registers'
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.set_rng_state(cpu_rng); torch.cuda.set_rng_state(gpu_rng)
        with patch.object(SiLUMultiply, 'apply', side_effect=standard), \
             patch(module+'.DDTModulate', side_effect=modulate), \
             patch(module+'.DDTGate', side_effect=gate):
            output = g(labels, noise)
            sum(v.square().mean() for v in output).backward()
        baseline_peak = torch.cuda.max_memory_allocated(device)/2**30
        baseline_outputs = [v.detach().cpu() for v in output]
        baseline_grads = {n: p.grad.cpu() for n, p in g.named_parameters() if p.grad is not None}
        del output
        g.zero_grad(set_to_none=True)
        for block in g.modules():
            if isinstance(block, LightningDDTBlock):
                block.activation_checkpointing = True
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.set_rng_state(cpu_rng); torch.cuda.set_rng_state(gpu_rng)
        output = g(labels, noise)
        sum(v.square().mean() for v in output).backward()
        compact_peak = torch.cuda.max_memory_allocated(device)/2**30
        for a, b in zip(output, baseline_outputs):
            torch.testing.assert_close(a.cpu(), b, atol=2e-6, rtol=2e-5)
        maximum, squared_error, squared_reference, failures = 0., 0., 0., []
        for name, parameter in g.named_parameters():
            if name in baseline_grads:
                gradient = parameter.grad.cpu()
                maximum = max(maximum, float((gradient-baseline_grads[name]).abs().max()))
                squared_error += float((gradient-baseline_grads[name]).square().sum())
                squared_reference += float(baseline_grads[name].square().sum())
                if not torch.allclose(gradient, baseline_grads[name], atol=2e-6, rtol=2e-4):
                    failures.append(name)
        result = dict(batch=2, tf32=tf32, precision='FP32', include_encoder=False,
                      include_optimizer=False, baseline_peak_allocated_gib=baseline_peak,
                      optimized_peak_allocated_gib=compact_peak, max_gradient_abs_difference=maximum,
                      relative_gradient_l2=(squared_error/squared_reference)**.5,
                      tensor_tolerance_failures=failures, legacy_wrapper_exact=True)
        write_json(path(f'outputs/tests/memory_equivalence_tf32_{int(tf32)}.json'), result)
        print(json.dumps(result), flush=True)
        self.assertEqual(failures, [])
        self.assertLess(compact_peak, baseline_peak)


if __name__ == '__main__':
    unittest.main()
