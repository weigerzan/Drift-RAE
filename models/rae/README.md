# RAE model components

Drift-RAE uses the DiT-DH model and decoder from
[Diffusion Transformers with Representation Autoencoders](https://arxiv.org/abs/2510.11690)
by Boyang Zheng, Nanye Ma, Shengbang Tong and Saining Xie.

See the [Drift-RAE setup](../../README.md#setup) for installation, the
[upstream repository](https://github.com/bytetriper/RAE) for the full RAE code,
and [NOTICE.md](NOTICE.md) for attribution and local changes.

## Acknowledgement

This code is built upon the following repositories:

* [SiT](https://github.com/willisma/sit) - for diffusion implementation and training codebase.
* [DDT](https://github.com/MCG-NJU/DDT) - for some of the DiT<sup>DH</sup> implementation.
* [LightningDiT](https://github.com/hustvl/LightningDiT/) - for the PyTorch Lightning based DiT implementation.
* [MAE](https://github.com/facebookresearch/mae) - for the ViT decoder architecture.
