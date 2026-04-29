import logging
from pathlib import Path

import torch
from torch.hub import HASH_REGEX, download_url_to_file, urlparse

from dinov2.models import vision_transformer as vision_transformer_dinov2


_LOGGER = logging.getLogger(__name__)
_WEIGHTS_DIR = Path(__file__).resolve().parents[1] / "backbones" / "weights"
_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)


def _download_cached_file(url, check_hash=True, progress=True):
    """Download a backbone checkpoint once and reuse the cached copy."""
    parts = urlparse(url)
    filename = Path(parts.path).name
    cached_file = _WEIGHTS_DIR / filename
    if not cached_file.exists():
        _LOGGER.info('Downloading: "%s" to %s', url, cached_file)
        hash_prefix = None
        if check_hash:
            match = HASH_REGEX.search(filename)
            hash_prefix = match.group(1) if match else None
        download_url_to_file(url, str(cached_file), hash_prefix, progress=progress)
    return str(cached_file)


def _parse_name(name):
    """Parse the simplified DINOv2 backbone naming convention."""
    tokens = name.split("_")
    if len(tokens) < 4 or "dinov2" not in tokens[0]:
        raise ValueError(
            f"Unsupported backbone name: {name}. "
            "Expected formats like dinov2reg_vit_base_14 or dinov2_vit_base_14."
        )

    use_register_tokens = "reg" in tokens[0]
    arch = tokens[-2]
    patch_size = int(tokens[-1])

    if arch not in {"small", "base", "large"}:
        raise ValueError(f"Unsupported DINOv2 architecture: {arch}")
    if patch_size != 14:
        raise ValueError(f"Unsupported DINOv2 patch size: {patch_size}")

    return arch, patch_size, use_register_tokens


def _build_dinov2_model(arch, patch_size, use_register_tokens):
    """Instantiate a DINOv2 vision transformer with optional register tokens."""
    kwargs = dict(
        patch_size=patch_size,
        img_size=518,
        block_chunks=0,
        init_values=1e-8,
        interpolate_antialias=False,
        interpolate_offset=0.1,
    )
    if use_register_tokens:
        kwargs["num_register_tokens"] = 4
    return vision_transformer_dinov2.__dict__[f"vit_{arch}"](**kwargs)


def _dinov2_url(arch, patch_size, use_register_tokens):
    """Resolve the official DINOv2 checkpoint URL."""
    tag = {"small": "s", "base": "b", "large": "l"}[arch]
    suffix = "_reg4_pretrain.pth" if use_register_tokens else "_pretrain.pth"
    return (
        f"https://dl.fbaipublicfiles.com/dinov2/"
        f"dinov2_vit{tag}{patch_size}/dinov2_vit{tag}{patch_size}{suffix}"
    )


def load(name):
    """Load a DINOv2 backbone and populate it with the official checkpoint."""
    arch, patch_size, use_register_tokens = _parse_name(name)
    model = _build_dinov2_model(arch, patch_size, use_register_tokens)
    ckpt_path = _download_cached_file(_dinov2_url(arch, patch_size, use_register_tokens))
    state_dict = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=False)
    return model
