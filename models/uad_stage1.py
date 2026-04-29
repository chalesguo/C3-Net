import math

import torch
import torch.nn as nn


class ContextRecentering(nn.Module):
    """
    Context recentering for transformer token features.

    For each selected layer, patch tokens are recentered with respect to the
    class token:

        p_tilde = p - alpha * cls

    Notes:
    - Only patch tokens are modified.
    - Class and register tokens are preserved.
    - Different layers may use different recentering strengths.
    - Fixed and learnable recentering schedules are both supported.
    """

    def __init__(
        self,
        dim,
        num_layers,
        num_register_tokens=0,
        alpha=0.5,
        apply_indices=None,
        learnable_alpha=False,
        **kwargs,
    ):
        super().__init__()
        self.dim = dim
        self.num_layers = int(num_layers)
        self.num_register_tokens = int(num_register_tokens)
        self.apply_indices = list(range(num_layers)) if apply_indices is None else list(apply_indices)
        self.apply_set = set(self.apply_indices)
        self.learnable_alpha = bool(learnable_alpha)

        if isinstance(alpha, (list, tuple)):
            assert len(alpha) == self.num_layers, (
                f"alpha list length {len(alpha)} != num_layers {self.num_layers}"
            )
            init = torch.tensor(alpha, dtype=torch.float32)
        else:
            init = torch.full((self.num_layers,), float(alpha), dtype=torch.float32)

        if self.learnable_alpha:
            self.alpha = nn.Parameter(init)
        else:
            self.register_buffer("alpha", init)

    def current_scales(self):
        scales = self.alpha
        if self.learnable_alpha:
            scales = scales.clamp(min=0.0)
        full = torch.zeros(self.num_layers, device=scales.device, dtype=scales.dtype)
        for i in self.apply_indices:
            full[i] = scales[i]
        return full

    def reg_loss(self):
        """Placeholder for optional regularization on learnable recentering scales."""
        ref = self.alpha if torch.is_tensor(self.alpha) else None
        device = ref.device if ref is not None else "cpu"
        return torch.zeros((), device=device)

    def forward(self, token_list):
        assert len(token_list) == self.num_layers, (
            f"expect {self.num_layers} layers, got {len(token_list)}"
        )
        out = []
        scales = self.current_scales()
        prefix_len = 1 + self.num_register_tokens

        for i, toks in enumerate(token_list):
            if i not in self.apply_set or toks.shape[1] <= prefix_len:
                out.append(toks)
                continue

            prefix = toks[:, :prefix_len, :]      # class token + register tokens
            cls_tok = toks[:, :1, :]              # [B, 1, C]
            patch_tok = toks[:, prefix_len:, :]   # [B, N, C]
            scale = scales[i].view(1, 1, 1)
            patch_tok = patch_tok - scale * cls_tok.expand_as(patch_tok)
            out.append(torch.cat([prefix, patch_tok], dim=1))

        self.last_scales = scales.detach()
        return out


class ViTillCED(nn.Module):
    """
    C3-Net main architecture.

    The model combines:
    - a transformer encoder,
    - a lightweight bottleneck and decoder,
    - context recentering on selected encoder layers,
    - a confusion-aware dual-group router,
    - a grouped expert reconstruction head.

    Throughout the implementation, `g1` and `g2` denote Group-1 and Group-2.
    These names are preserved for state-dict compatibility.
    """

    def __init__(
        self,
        encoder,
        bottleneck,
        decoder,
        router,
        group_output_head,
        target_layers=[2, 3, 4, 5, 6, 7, 8, 9],
        fuse_layer_encoder=[[0, 1, 2, 3], [4, 5, 6, 7]],
        fuse_layer_decoder=[[0, 1, 2, 3], [4, 5, 6, 7]],
        mask_neighbor_size=0,
        remove_class_token=False,
        encoder_require_grad_layer=[],
        router_detach_inputs=True,
        context_recentering=None,
    ):
        super().__init__()
        self.encoder = encoder
        self.bottleneck = bottleneck
        self.decoder = decoder
        self.router = router
        self.group_output_head = group_output_head
        self.target_layers = target_layers
        self.fuse_layer_encoder = fuse_layer_encoder
        self.fuse_layer_decoder = fuse_layer_decoder
        self.remove_class_token = remove_class_token
        self.encoder_require_grad_layer = encoder_require_grad_layer
        self.router_detach_inputs = router_detach_inputs
        self.context_recentering = context_recentering

        if not hasattr(self.encoder, "num_register_tokens"):
            self.encoder.num_register_tokens = 0
        self.mask_neighbor_size = mask_neighbor_size

        self.last_preexpert_tokens = {"g1": None, "g2": None}
        self.last_encoder_group_tokens = {"g1": None, "g2": None}
        self.last_route_inputs = None
        self.last_context_scales = None

    @staticmethod
    def fuse_feature(feat_list):
        """Fuse a list of token features by simple averaging."""
        return torch.stack(feat_list, dim=1).mean(dim=1)

    def generate_mask(self, feature_size, device="cuda"):
        h, w = feature_size, feature_size
        hm, wm = self.mask_neighbor_size, self.mask_neighbor_size
        mask = torch.ones(h, w, h, w, device=device)
        for idx_h1 in range(h):
            for idx_w1 in range(w):
                idx_h2_start = max(idx_h1 - hm // 2, 0)
                idx_h2_end = min(idx_h1 + hm // 2 + 1, h)
                idx_w2_start = max(idx_w1 - wm // 2, 0)
                idx_w2_end = min(idx_w1 + wm // 2 + 1, w)
                mask[idx_h1, idx_w1, idx_h2_start:idx_h2_end, idx_w2_start:idx_w2_end] = 0
        mask = mask.view(h * w, h * w)
        if self.remove_class_token:
            return mask
        mask_all = torch.ones(
            h * w + 1 + self.encoder.num_register_tokens,
            h * w + 1 + self.encoder.num_register_tokens,
            device=device,
        )
        mask_all[1 + self.encoder.num_register_tokens:, 1 + self.encoder.num_register_tokens:] = mask
        return mask_all

    def forward(self, x):
        x = self.encoder.prepare_tokens(x)
        en_list = []
        for i, blk in enumerate(self.encoder.blocks):
            if i <= self.target_layers[-1]:
                if i in self.encoder_require_grad_layer:
                    x = blk(x)
                else:
                    with torch.no_grad():
                        x = blk(x)
            if i in self.target_layers:
                en_list.append(x)

        if self.context_recentering is not None:
            en_list = self.context_recentering(en_list)
            self.last_context_scales = self.context_recentering.current_scales().detach()
        else:
            self.last_context_scales = None

        side = int(math.sqrt(en_list[0].shape[1] - 1 - self.encoder.num_register_tokens))

        # Shared decoding trunk.
        x = self.fuse_feature(en_list)
        for blk in self.bottleneck:
            x = blk(x)

        attn_mask = self.generate_mask(side, x.device) if self.mask_neighbor_size > 0 else None
        de_list = []
        for blk in self.decoder:
            x = blk(x, attn_mask=attn_mask)
            de_list.append(x)
        de_list = de_list[::-1]

        # Group-specific token sets used by the router and expert head.
        en_tok_g1 = self.fuse_feature([en_list[idx] for idx in self.fuse_layer_encoder[0]])
        en_tok_g2 = self.fuse_feature([en_list[idx] for idx in self.fuse_layer_encoder[1]])
        de_tok_g1 = self.fuse_feature([de_list[idx] for idx in self.fuse_layer_decoder[0]])
        de_tok_g2 = self.fuse_feature([de_list[idx] for idx in self.fuse_layer_decoder[1]])

        if not self.remove_class_token:
            start_idx = 1 + self.encoder.num_register_tokens
            en_tok_g1 = en_tok_g1[:, start_idx:, :]
            en_tok_g2 = en_tok_g2[:, start_idx:, :]
            de_tok_g1 = de_tok_g1[:, start_idx:, :]
            de_tok_g2 = de_tok_g2[:, start_idx:, :]

        self.last_encoder_group_tokens = {"g1": en_tok_g1, "g2": en_tok_g2}
        self.last_preexpert_tokens = {"g1": de_tok_g1, "g2": de_tok_g2}

        # The router may operate on detached inputs so that routing supervision
        # does not directly modify the reconstruction pathway.
        if self.router_detach_inputs:
            route_enc = (en_tok_g1.detach(), en_tok_g2.detach())
            route_rec = (de_tok_g1.detach(), de_tok_g2.detach())
        else:
            route_enc = (en_tok_g1, en_tok_g2)
            route_rec = (de_tok_g1, de_tok_g2)

        self.last_route_inputs = {"enc": route_enc, "rec": route_rec}
        route_dict = self.router(route_enc, route_rec)

        # Group-1 and Group-2 are refined independently by their expert banks.
        de_tok_g1, de_tok_g2 = self.group_output_head(de_tok_g1, de_tok_g2, route_dict)

        en_g1 = en_tok_g1.permute(0, 2, 1).reshape([x.shape[0], -1, side, side]).contiguous()
        en_g2 = en_tok_g2.permute(0, 2, 1).reshape([x.shape[0], -1, side, side]).contiguous()
        de_g1 = de_tok_g1.permute(0, 2, 1).reshape([x.shape[0], -1, side, side]).contiguous()
        de_g2 = de_tok_g2.permute(0, 2, 1).reshape([x.shape[0], -1, side, side]).contiguous()

        return [en_g1, en_g2], [de_g1, de_g2]
