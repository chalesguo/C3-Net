import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyTokenMixer(nn.Module):
    """A lightweight token mixer used inside the routing descriptor branch."""

    def __init__(self, dim, hidden_ratio=0.5, num_heads=8, drop=0.1):
        super().__init__()
        hidden_dim = max(int(dim * hidden_ratio), 128)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=drop,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(drop),
        )

    def forward(self, x):
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class GroupRegionRouter(nn.Module):
    """
    Confusion-aware dual-group router.

    The router builds a routing descriptor for each group from:
    - high-confusion tokens,
    - reconstruction residual tokens,
    - pooled group summaries,
    - optional cross-group context.

    It then predicts expert assignment logits separately for Group-1 and Group-2.
    Throughout the implementation, `g1` and `g2` denote Group-1 and Group-2.
    """

    def __init__(
        self,
        dim,
        num_experts=4,
        top_k=2,
        hidden_ratio=0.5,
        pool_size=2,
        drop=0.1,
        num_select_tokens=16,
        score_alpha=1.0,
        score_beta=1.0,
        score_gamma=0.5,
        use_cross_group_context=True,
    ):
        super().__init__()
        assert top_k <= num_experts
        self.dim = dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.pool_size = pool_size
        self.num_select_tokens = num_select_tokens
        self.score_alpha = score_alpha
        self.score_beta = score_beta
        self.score_gamma = score_gamma
        self.use_cross_group_context = use_cross_group_context

        heads = 8 if dim % 8 == 0 else 4
        self.token_mixer_g1 = TinyTokenMixer(dim=dim, hidden_ratio=hidden_ratio, num_heads=heads, drop=drop)
        self.token_mixer_g2 = TinyTokenMixer(dim=dim, hidden_ratio=hidden_ratio, num_heads=heads, drop=drop)

        # Separate routing heads are maintained for the two token groups.
        self.head_g1 = nn.Linear(dim, num_experts)
        self.head_g2 = nn.Linear(dim, num_experts)

        self.temperature = 1.0
        self.noisy_gating_std = 0.02

        self.last_probs_raw = {"g1": None, "g2": None}
        self.last_topk_idx = {"g1": None, "g2": None}
        self.last_topk_val = {"g1": None, "g2": None}
        self.last_logits_raw = {"g1": None, "g2": None}
        self.last_route_embed = {"g1": None, "g2": None}
        self.last_confusion_scores = {"g1": None, "g2": None}
        self.last_selected_idx = {"g1": None, "g2": None}

        self.reset_special_init()

    def reset_special_init(self):
        nn.init.normal_(self.head_g1.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.head_g1.bias)
        nn.init.normal_(self.head_g2.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.head_g2.bias)

    @staticmethod
    def _tokens_to_map(x):
        """Reshape a token sequence into a spatial feature map."""
        B, N, C = x.shape
        side = int(math.sqrt(N))
        assert side * side == N, f"N={N} is not square"
        return x.transpose(1, 2).reshape(B, C, side, side), side

    def _pool_tokens(self, x):
        feat, _ = self._tokens_to_map(x)
        pooled = F.adaptive_avg_pool2d(feat, self.pool_size)
        return pooled.flatten(2).transpose(1, 2)

    def _local_inconsistency(self, x):
        feat, side = self._tokens_to_map(x)
        avg = F.avg_pool2d(feat, kernel_size=3, stride=1, padding=1)
        dev = ((feat - avg) ** 2).mean(dim=1)
        return dev.reshape(feat.shape[0], side * side)

    def _confusion_score(self, enc_tok, rec_tok):
        # Token-level confusion is measured by reconstruction disagreement.
        l2 = torch.norm(enc_tok - rec_tok, p=2, dim=-1)
        cos = 1.0 - F.cosine_similarity(enc_tok, rec_tok, dim=-1).clamp(-1.0, 1.0)
        # Local inconsistency is estimated from both encoder and reconstruction features.
        inc = 0.5 * (self._local_inconsistency(enc_tok) + self._local_inconsistency(rec_tok))
        score = self.score_alpha * l2 + self.score_beta * cos + self.score_gamma * inc
        return score

    def _gather_top_tokens(self, x, score):
        B, N, C = x.shape
        k = min(self.num_select_tokens, N)
        top_idx = torch.topk(score, k=k, dim=1, largest=True, sorted=True).indices
        gather_idx = top_idx.unsqueeze(-1).expand(-1, -1, C)
        selected = torch.gather(x, 1, gather_idx)
        return selected, top_idx

    def _build_group_tokens(self, self_tok, other_tok, self_rec, other_rec, group_name="g1"):
        # High-confusion tokens from the current group drive the routing descriptor.
        score_self = self._confusion_score(self_tok, self_rec)
        sel_self, idx_self = self._gather_top_tokens(self_tok, score_self)
        sel_err, _ = self._gather_top_tokens((self_tok - self_rec).abs(), score_self)

        # Compact group summaries stabilize routing decisions.
        summary_self = self._pool_tokens(self_tok).mean(dim=1, keepdim=True)
        summary_err = self._pool_tokens((self_tok - self_rec).abs()).mean(dim=1, keepdim=True)

        tokens = [sel_self, sel_err, summary_self, summary_err]

        if self.use_cross_group_context and other_tok is not None and other_rec is not None:
            score_other = self._confusion_score(other_tok, other_rec)
            sel_other, _ = self._gather_top_tokens(other_tok, score_other)
            cross_delta = summary_self - self._pool_tokens(other_tok).mean(dim=1, keepdim=True)
            tokens.extend([
                sel_other.mean(dim=1, keepdim=True),
                cross_delta,
            ])

        tokens = torch.cat(tokens, dim=1)
        if group_name == "g1":
            self.last_confusion_scores["g1"] = score_self
            self.last_selected_idx["g1"] = idx_self
        else:
            self.last_confusion_scores["g2"] = score_self
            self.last_selected_idx["g2"] = idx_self
        return tokens

    def extract_descriptor(self, enc_feat, recon_feat=None):
        g1_enc, g2_enc = enc_feat
        if recon_feat is None:
            g1_rec, g2_rec = g1_enc, g2_enc
        else:
            g1_rec, g2_rec = recon_feat

        tokens_g1 = self._build_group_tokens(g1_enc, g2_enc, g1_rec, g2_rec, group_name="g1")
        tokens_g2 = self._build_group_tokens(g2_enc, g1_enc, g2_rec, g1_rec, group_name="g2")

        mix_g1 = self.token_mixer_g1(tokens_g1)
        mix_g2 = self.token_mixer_g2(tokens_g2)

        embed_g1 = mix_g1.mean(dim=1)
        embed_g2 = mix_g2.mean(dim=1)
        return embed_g1, embed_g2

    def _route_one(self, logits):
        if self.training and self.noisy_gating_std > 0:
            logits = logits + self.noisy_gating_std * torch.randn_like(logits)
        probs = F.softmax(logits / self.temperature, dim=-1)
        topk_val, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_val = topk_val / (topk_val.sum(dim=-1, keepdim=True) + 1e-8)
        return probs, topk_idx, topk_val

    def forward(self, enc_feat, recon_feat=None):
        embed_g1, embed_g2 = self.extract_descriptor(enc_feat, recon_feat)

        logits_g1 = self.head_g1(embed_g1)
        logits_g2 = self.head_g2(embed_g2)

        self.last_logits_raw = {"g1": logits_g1, "g2": logits_g2}
        self.last_route_embed = {"g1": embed_g1, "g2": embed_g2}

        probs_g1, topk_idx_g1, topk_val_g1 = self._route_one(logits_g1)
        probs_g2, topk_idx_g2, topk_val_g2 = self._route_one(logits_g2)

        self.last_probs_raw = {"g1": probs_g1, "g2": probs_g2}
        self.last_topk_idx = {"g1": topk_idx_g1, "g2": topk_idx_g2}
        self.last_topk_val = {"g1": topk_val_g1, "g2": topk_val_g2}

        return {
            "probs_g1": probs_g1,
            "topk_idx_g1": topk_idx_g1,
            "topk_val_g1": topk_val_g1,
            "probs_g2": probs_g2,
            "topk_idx_g2": topk_idx_g2,
            "topk_val_g2": topk_val_g2,
        }


class TokenExpertBank(nn.Module):
    """
    Group-specific token expert bank.

    The expert bank applies a lightweight residual correction to decoder tokens.
    The hidden dimension is intentionally compact so that routing remains the
    primary source of specialization.
    """

    def __init__(
        self,
        dim,
        num_experts=4,
        top_k=2,
        expert_scale=0.25,
        mlp_ratio=0.5,
        drop=0.1,
        residual_scale=0.02,
        min_hidden_dim=128,
    ):
        super().__init__()
        assert top_k <= num_experts

        hidden_dim = max(int(dim * mlp_ratio * expert_scale), min_hidden_dim)
        self.num_experts = num_experts
        self.top_k = top_k
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_scale)))

        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Dropout(drop),
                nn.Linear(dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(hidden_dim, dim),
                nn.Dropout(drop),
            )
            for _ in range(num_experts)
        ])

        self.last_sparse_probs = None
        self.last_expert_out = None

        self.reset_special_init()

    def reset_special_init(self):
        for expert in self.experts:
            nn.init.zeros_(expert[4].weight)
            if expert[4].bias is not None:
                nn.init.zeros_(expert[4].bias)

    def forward(self, x, probs, topk_idx, topk_val, routing_mode="soft"):
        all_outs = torch.stack([expert(x) for expert in self.experts], dim=0)

        if self.training and routing_mode == "soft":
            weight = probs.transpose(0, 1)[:, :, None, None]
            expert_out = (weight * all_outs).sum(dim=0)
            self.last_sparse_probs = probs

        elif self.training and routing_mode == "sparse_soft":
            mask = torch.zeros_like(probs)
            mask.scatter_(1, topk_idx, 1.0)
            sparse_probs = probs * mask
            sparse_probs = sparse_probs / (sparse_probs.sum(dim=-1, keepdim=True) + 1e-8)
            weight = sparse_probs.transpose(0, 1)[:, :, None, None]
            expert_out = (weight * all_outs).sum(dim=0)
            self.last_sparse_probs = sparse_probs

        else:
            expert_out = torch.zeros_like(x)
            batch_idx = torch.arange(x.shape[0], device=x.device)
            for k in range(self.top_k):
                idx_k = topk_idx[:, k]
                val_k = topk_val[:, k]
                selected = all_outs[idx_k, batch_idx]
                expert_out = expert_out + val_k[:, None, None] * selected
            self.last_sparse_probs = probs

        self.last_expert_out = expert_out
        return x + self.residual_scale * expert_out


class GroupedExpertOutputHead(nn.Module):
    """Dual-bank expert head for Group-1 and Group-2 reconstruction tokens."""

    def __init__(
        self,
        dim,
        num_experts=4,
        top_k=2,
        expert_scale=0.25,
        mlp_ratio=0.5,
        drop=0.1,
        residual_scale=0.02,
    ):
        super().__init__()
        self.routing_mode = "soft"
        self.bank_g1 = TokenExpertBank(
            dim=dim,
            num_experts=num_experts,
            top_k=top_k,
            expert_scale=expert_scale,
            mlp_ratio=mlp_ratio,
            drop=drop,
            residual_scale=residual_scale,
        )
        self.bank_g2 = TokenExpertBank(
            dim=dim,
            num_experts=num_experts,
            top_k=top_k,
            expert_scale=expert_scale,
            mlp_ratio=mlp_ratio,
            drop=drop,
            residual_scale=residual_scale,
        )

    def reset_special_init(self):
        self.bank_g1.reset_special_init()
        self.bank_g2.reset_special_init()

    def forward(self, de_tok_g1, de_tok_g2, route_dict):
        out_g1 = self.bank_g1(
            de_tok_g1,
            route_dict["probs_g1"],
            route_dict["topk_idx_g1"],
            route_dict["topk_val_g1"],
            routing_mode=self.routing_mode,
        )
        out_g2 = self.bank_g2(
            de_tok_g2,
            route_dict["probs_g2"],
            route_dict["topk_idx_g2"],
            route_dict["topk_val_g2"],
            routing_mode=self.routing_mode,
        )
        return out_g1, out_g2
