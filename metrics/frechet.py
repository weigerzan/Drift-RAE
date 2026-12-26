"""Mergeable CPU-FP64 moments and Fréchet distance."""
import numpy as np
import scipy.linalg
import torch
import torch.distributed as dist


class Moments:
    def __init__(self, count=0, mean=None, M2=None):
        self.count = int(count)
        self.mean = None if mean is None else mean.detach().cpu().double()
        self.M2 = None if M2 is None else M2.detach().cpu().double()

    def add(self, features):
        if len(features) == 0:
            return
        x = features.detach().cpu().double()
        mean = x.mean(0)
        centered = x-mean
        self.merge(Moments(len(x), mean, centered.T@centered))

    def merge(self, other):
        if not other.count:
            return
        if not self.count:
            self.count, self.mean, self.M2 = other.count, other.mean.clone(), other.M2.clone()
            return
        total = self.count+other.count
        delta = other.mean-self.mean
        self.M2 += other.M2+torch.outer(delta, delta)*(self.count*other.count/total)
        self.mean += delta*(other.count/total)
        self.count = total

    def state_dict(self):
        return dict(count=self.count, mean=self.mean, M2=self.M2)

    @property
    def covariance(self):
        if self.count < 2:
            raise ValueError('Fréchet distance requires at least two samples.')
        return self.M2/(self.count-1)

    def gather(self, rank, world):
        states = [None]*world if rank == 0 else None
        if world == 1:
            return self
        dist.gather_object(self.state_dict(), states, dst=0)
        if rank == 0:
            merged = Moments()
            for state in states:
                merged.merge(Moments(**state))
            return merged
        return None


def distance(a, b):
    sigma1, sigma2 = a.covariance, b.covariance
    # Cast/move before the product: CUDA/TF32 covariance products bias small FIDs.
    product = (sigma1@sigma2).numpy()
    root = scipy.linalg.sqrtm(product, disp=False)[0]
    if not np.isfinite(root).all():
        offset = torch.eye(len(sigma1), dtype=torch.float64)*1e-6
        root = scipy.linalg.sqrtm(((sigma1+offset)@(sigma2+offset)).numpy(), disp=False)[0]
    if np.iscomplexobj(root):
        if np.max(np.abs(root.diagonal().imag)) > 1e-3:
            raise FloatingPointError('Fréchet covariance square root has a significant imaginary component.')
        root = root.real
    value = (a.mean-b.mean).square().sum()+torch.trace(sigma1)+torch.trace(sigma2)-2*np.trace(root)
    return max(0., float(value))
