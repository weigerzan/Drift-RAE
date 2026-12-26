# Drift-RAE

PyTorch implementation of [**Distilling Drifting Transformers with Representation Autoencoders**](https://arxiv.org/abs/2606.15553)

Jiawei Zhang, Mengfei Xia, Gen Li, Yuantao Gu

![One-step ImageNet samples from Drift-RAE XL at 256 pixels](assets/preview.png)

## Setup

Use Python 3.12 and a CUDA GPU on Linux.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

See [asset setup](assets/README.md) for the [XL-256 checkpoint and reference statistics](https://huggingface.co/weigerzan/Drift-RAE).

## Sampling and evaluation

```bash
# Preview 32 images in outputs/sample/preview.png
python sample.py --set num_samples=32 --set 'metrics=[]'

# Evaluate on 50,000 samples
python sample.py
```

## Training on ImageNet 256×256

Prepare [ImageNet](data/README.md) and the [training assets](assets/README.md#training).
Run this [configuration](config/train.yaml) on four nodes with shared storage.

```bash
# On each node, set NODE_RANK (0–3) and MASTER_ADDR
torchrun --nnodes=4 --nproc_per_node=8 --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" --master_port=29500 train.py
```

To train without [evaluation assets](assets/README.md#evaluation), append `--set evaluation.every=0`.

## Citation

```bibtex
@article{zhang2026driftrae,
  title={Distilling Drifting Transformers with Representation Autoencoders},
  author={Zhang, Jiawei and Xia, Mengfei and Li, Gen and Gu, Yuantao},
  journal={arXiv preprint arXiv:2606.15553},
  year={2026}
}
```

We build on [RAE](https://github.com/bytetriper/RAE), Hammer and GenForce. See [NOTICE.md](NOTICE.md) for credits and licenses.
