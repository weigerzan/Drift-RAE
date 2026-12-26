# Upstream RAE Notice

This directory vendors code from the official PyTorch implementation of
**Diffusion Transformers with Representation Autoencoders (RAE)**.

- Upstream source: https://github.com/bytetriper/RAE
- Project page: https://rae-dit.github.io/
- Paper: https://arxiv.org/abs/2510.11690
- Upstream authors: Boyang Zheng, Nanye Ma, Shengbang Tong, and Saining Xie
- Upstream license: MIT; copyright (c) 2025 Boyang Zheng

Reference commit: `d13c4be55d8c49609707fd5a855af558d62ff5cb` (deprecated-gpu).

Drift-RAE adapts the model and decoder for register tokens, detached IDG
features, conditioning broadcasts, activation checkpointing and a compact
SiLU product. See the [MIT](LICENSE) and [Apache 2.0](LICENSE-APACHE) licenses.
