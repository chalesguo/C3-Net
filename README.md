# C3-Net

This folder contains a compact research-style release of the core C3-Net implementation.

It retains only the architectural components central to the method:
- Context Recentering
- Confusion-Aware Dual-Group Router
- Grouped Expert Reconstruction Head
- ViT-Based Encoder and Decoder Blocks
- DINOv2 Backbone Loader

It intentionally does not include:
- dataset loaders
- training scripts
- inference / benchmarking scripts
- plotting / analysis scripts
- experiment logs or checkpoints

## Structure

```text
C3-Net/
  README.md
  LICENSE
  requirements.txt
  backbones/
    weights/
  models/
    __init__.py
    ced_stage1.py
    uad_stage1.py
    vision_transformer.py
    vit_encoder.py
  dinov2/
    __init__.py
    models/
    layers/
```

## Dependencies

This compact release intentionally keeps dependencies minimal.

- Required:
  `torch`
- Optional:
  `xformers` for memory-efficient attention kernels

Notes:
- `xformers` is not mandatory. The included DINOv2 layers fall back to standard attention when it is unavailable.
- `torchvision`, `timm`, `numpy`, and `scipy` are not required by the current compact architecture-only release.
- If you later add training, evaluation, or dataset utilities, you will likely need a broader dependency set.

## Included Components

- `models/uad_stage1.py`
  Main C3-Net architecture with Context Recentering.
- `models/ced_stage1.py`
  Confusion-Aware Router and Grouped Expert Output Head.
- `models/vision_transformer.py`
  Transformer blocks used by the reconstruction branch.
- `models/vit_encoder.py`
  Simplified DINOv2-only backbone loader.

## Supported Backbones

The simplified loader currently supports:
- `dinov2reg_vit_small_14`
- `dinov2reg_vit_base_14`
- `dinov2reg_vit_large_14`
- `dinov2_vit_small_14`
- `dinov2_vit_base_14`
- `dinov2_vit_large_14`

Weights are cached under `backbones/weights/`.

## Training Objective

In the released method description, C3-Net is optimized with three core terms:

\[
\mathcal{L} = \mathcal{L}_{rec} + \lambda_{cluster}\mathcal{L}_{cluster} + \lambda_{div}\mathcal{L}_{div}
\]

- `L_rec`
  Reconstruction loss between encoder features and reconstructed decoder features.
  This term drives the main anomaly-sensitive reconstruction behavior.
- `L_cluster`
  Cluster-aware routing supervision for the dual-group router.
  This term encourages semantically coherent expert assignment under the learned routing space.
- `L_div`
  Expert diversity regularization.
  This term discourages different experts from collapsing into highly similar transformations.

The current compact release focuses on the architectural components of C3-Net.
Detailed training scripts and full optimization code are intentionally not included in this folder.

## Notes

- This folder is intended for method release and code inspection.
- In the implementation, `g1` and `g2` consistently refer to `Group-1` and `Group-2`.
- These names are intentionally preserved to keep state-dict naming stable.
- If you later want a runnable public repo, you can add your own training and evaluation entrypoints on top of these modules.
- `xformers` is optional. The included DINOv2 layers fall back to standard attention when it is unavailable.
