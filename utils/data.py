"""ImageNet preprocessing and a lazy, memory-mapped per-class FIFO replay cache."""
import fcntl
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torchvision.datasets import ImageFolder


def preprocess(filename):
    with Image.open(filename) as image:
        image = image.convert('RGB')
        while min(image.size) >= 512:
            image = image.resize(tuple(v//2 for v in image.size), Image.Resampling.BOX)
        scale = 256/min(image.size)
        image = image.resize(tuple(round(v*scale) for v in image.size), Image.Resampling.BICUBIC)
        left, top = (image.width-256)//2, (image.height-256)//2
        return np.array(image.crop((left, top, left+256, top+256)), dtype=np.uint8)


class ImageNet(torch.utils.data.Dataset):
    def __init__(self, root, seed=2026, index=None):
        root = Path(root).resolve()
        self.root = str(root)
        index = None if index is None else Path(index)
        if index is not None and index.exists():
            saved = json.loads(index.read_text())
            if saved['root'] != str(root):
                raise ValueError('ImageNet index belongs to another dataset; use a new index path.')
            self.classes = saved['classes']
            self.samples = [(str(root/filename), int(label)) for filename, label in saved['samples']]
        else:
            scanned = ImageFolder(root)
            self.classes, self.samples = scanned.classes, scanned.samples
            if index is not None:
                from utils.config import write_json
                write_json(index, dict(root=str(root), classes=self.classes,
                                       samples=[(str(Path(f).relative_to(root)), y) for f, y in self.samples]))
        self.seed, self.epoch = seed, 0
        if len(self.classes) != 1000:
            raise ValueError('Training requires the complete 1000-class ImageNet directory.')
        self.per_class = [[] for _ in self.classes]
        for i, (_, label) in enumerate(self.samples):
            self.per_class[label].append(i)

    def __len__(self):
        return len(self.samples)

    def image(self, index, flip=False):
        x = preprocess(self.samples[index][0])
        return x[:, ::-1].copy() if flip else x

    def __getitem__(self, index):
        flip = bool(np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index])).integers(2))
        return {'image': torch.from_numpy(self.image(index, flip)),
                'label': self.samples[index][1], 'index': index, 'flip': flip}


class ReplayCache:
    def __init__(self, dataset, directory, count=256, seed=2026):
        self.dataset, self.directory, self.count, self.seed = dataset, Path(directory), count, seed
        self.directory.mkdir(parents=True, exist_ok=True)
        metadata = dict(seed=seed, count=count, root=getattr(dataset, 'root', None),
                        classes=getattr(dataset, 'classes', None))
        with (self.directory/'metadata.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            target = self.directory/'metadata.json'
            if target.exists() and json.loads(target.read_text()) != metadata:
                raise ValueError('Replay cache belongs to another dataset/seed/count; use a new directory.')
            if not target.exists():
                from utils.config import write_json
                write_json(target, metadata)
        self.maps = {}
        self.ids = np.full((1000, count), -1, dtype=np.int64)
        self.flips = np.zeros((1000, count), dtype=bool)
        self.cursors = np.zeros(1000, dtype=np.int64)

    def _map(self, label):
        if label not in self.maps:
            target = self.directory/f'{label:04d}.npy'
            with (self.directory/f'{label:04d}.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not target.exists():
                    indices = np.random.default_rng(self.seed+label).choice(
                        self.dataset.per_class[label], self.count, replace=False)
                    temp = target.with_name(f'{label:04d}.{os.getpid()}.partial.npy')
                    array = np.lib.format.open_memmap(temp, mode='w+', dtype=np.uint8,
                                                     shape=(self.count, 256, 256, 3))
                    for slot, index in enumerate(indices):
                        array[slot] = self.dataset.image(int(index))
                    array.flush()
                    del array
                    temp.replace(target)
                array = np.load(target, mmap_mode='c')
            if array.shape != (self.count, 256, 256, 3):
                raise ValueError(f'Replay cache shape mismatch: {target}; use a separate cache directory.')
            for slot in np.flatnonzero(self.ids[label] >= 0):
                array[slot] = self.dataset.image(int(self.ids[label, slot]), bool(self.flips[label, slot]))
            self.maps[label] = array
        return self.maps[label]

    def get(self, labels):
        return torch.stack([torch.from_numpy(np.array(self._map(int(label)), copy=True)) for label in labels])

    def update(self, batch):
        for image, label, index, flip in zip(batch['image'], batch['label'], batch['index'], batch['flip']):
            label = int(label)
            slot = int(self.cursors[label])
            self.ids[label, slot], self.flips[label, slot] = int(index), bool(flip)
            if label in self.maps:
                self.maps[label][slot] = image.numpy()
            self.cursors[label] = (slot+1) % self.count

    def state_dict(self):
        return {k: torch.from_numpy(getattr(self, k).copy()) for k in ['ids', 'flips', 'cursors']}

    def load_state_dict(self, state):
        self.maps.clear()
        for k in ['ids', 'flips', 'cursors']:
            value = state[k].numpy().copy()
            if value.shape != getattr(self, k).shape:
                raise ValueError('Checkpoint replay-cache dimensions differ from this run.')
            setattr(self, k, value)
