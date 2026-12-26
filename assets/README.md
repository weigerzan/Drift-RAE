# Assets

Paths are relative to the repository root. To change them, edit [paths.yaml](../config/paths.yaml).

## Sampling

Download the sampling weights from [Hugging Face](https://huggingface.co/weigerzan/Drift-RAE).

```bash
hf download weigerzan/Drift-RAE XL-256/weights.pt --local-dir assets/checkpoints
```

Download these files from [RAE-collections](https://huggingface.co/nyu-visionx/RAE-collections/tree/main).

| Source | Destination |
| --- | --- |
| `decoders/dinov2/wReg_base/ViTXL_n08/model.pt` | `assets/rae/decoder.pt` |
| `stats/dinov2/wReg_base/imagenet1k/stat.pt` | `assets/rae/stats.pt` |

Download the image normalization metadata.

```bash
hf download facebook/dinov2-with-registers-base preprocessor_config.json --local-dir assets/rae/encoder
```

## Evaluation

Follow the [DINOv2 checkout instructions](../third_party/README.md) and download the metric weights.

```bash
mkdir -p assets/metrics
curl -fL https://download.pytorch.org/models/inception_v3_google-0cc3c7bd.pth -o assets/metrics/inception.pt
curl -fL https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth -o assets/metrics/dinov2_vitl14.pt
```

Download the reference statistics or [compute them from ImageNet](../data/README.md#reference-statistics).

```bash
hf download weigerzan/Drift-RAE metrics/imagenet256.pt --local-dir assets
```

## Training

Download `DiTs/Dinov2/wReg_base/ImageNet256/DiTDH-XL/stage2_model.pt` from RAE-collections as `assets/checkpoints/flow_rae_256.pt`. Use the 256 latent statistics, [ImageNet training data](../data/README.md) and the full encoder.

```bash
hf download facebook/dinov2-with-registers-base --local-dir assets/rae/encoder
```

Training with evaluation enabled also needs the 256 decoder and evaluation files. No student checkpoint is required for training.

[SHA-256 checksums](manifest.json)
