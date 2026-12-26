Place ImageNet-1k training images at `data/imagenet_train/<synset>/*.JPEG`.
If you change datasets, use new index and replay paths in [train.yaml](../config/train.yaml).

## Reference statistics

With the [metric networks](../assets/README.md#evaluation) installed, compute FID and FD_DINOv2 reference statistics from the ImageNet training split.

```bash
python data/compute_metrics.py
```

The script writes `assets/metrics/imagenet256.pt`. Use `--output` to choose another path.
