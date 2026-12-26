"""Allocation-efficient operations with the original forward and backward math."""
import torch
from torch.nn import functional as F


class SiLUMultiply(torch.autograd.Function):
    @staticmethod
    def forward(ctx, joined):
        ctx.save_for_backward(joined)
        gate, value = joined.chunk(2, dim=-1)
        return F.silu(gate) * value

    @staticmethod
    def backward(ctx, grad):
        (joined,) = ctx.saved_tensors
        gate, value = joined.chunk(2, dim=-1)
        return torch.cat((torch.ops.aten.silu_backward(grad * value, gate),
                          grad * F.silu(gate)), dim=-1)
