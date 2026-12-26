# DINOv2 metric source

`FD_DINOv2` requires a local checkout of the official DINOv2 repository:

```bash
git clone https://github.com/facebookresearch/dinov2.git third_party/dinov2
git -C third_party/dinov2 checkout 7764ea0f912e53c92e82eb78a2a1631e92725fc8
```

Place the ViT-L/14 weights at `assets/metrics/dinov2_vitl14.pt`.
xFormers is optional. The DINOv2 source and weights retain their upstream license.
