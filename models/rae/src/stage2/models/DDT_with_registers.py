from math import sqrt
import torch
import torch.nn as nn

import torch
from torch import nn
from timm.models.vision_transformer import PatchEmbed, Mlp
from .model_utils import VisionRotaryEmbeddingFast, RMSNorm, SwiGLUFFN, GaussianFourierEmbedding, LabelEmbedder, NormAttention, get_2d_sincos_pos_embed, AlphaEmbedder
import torch.nn.functional as F
from typing import *
from einops import rearrange


def build_mlp(hidden_size, projector_dim=2048, z_dim=768):
    return nn.Sequential(
                nn.Linear(hidden_size, projector_dim),
                nn.SiLU(),
                nn.Linear(projector_dim, projector_dim),
                nn.SiLU(),
                nn.Linear(projector_dim, z_dim),
            )

class PrefixTokenRotaryEmbedding(nn.Module):
    def __init__(self, rope: nn.Module, prefix_tokens: int):
        super().__init__()
        self.rope = rope
        self.prefix_tokens = prefix_tokens

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        grid_tokens = self.rope.freqs_cos.shape[0]
        if self.prefix_tokens == 0:
            return self.rope(x)
        # if x.shape[-2] % grid_tokens == 0:
        #     return self.rope(x)
        if x.shape[-2] <= self.prefix_tokens or (x.shape[-2] - self.prefix_tokens) % grid_tokens != 0:
            raise ValueError(
                f"RoPE expected a multiple of {grid_tokens} grid tokens or "
                f"{self.prefix_tokens} prefix tokens plus a grid-token multiple, "
                f"but got {x.shape[-2]}"
            )
        prefix, grid = x[..., :self.prefix_tokens, :], x[..., self.prefix_tokens:, :]
        return torch.cat([prefix, self.rope(grid)], dim=-2)

def DDTModulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """
    Applies per-segment modulation to x.

    Args:
        x: Tensor of shape (B, L_x, D)
        shift: Tensor of shape (B, L, D)
        scale: Tensor of shape (B, L, D)
    Returns:
        Tensor of shape (B, L_x, D): x * (1 + scale) + shift,
        with shift and scale repeated to match L_x if necessary.
    """
    B, Lx, D = x.shape
    _, L, _ = shift.shape
    if Lx % L != 0:
        raise ValueError(f"L_x ({Lx}) must be divisible by L ({L})")
    repeat = Lx // L
    if repeat != 1 and L != 1:
        # repeat each of the L segments 'repeat' times along the length dim
        shift = shift.repeat_interleave(repeat, dim=1)
        scale = scale.repeat_interleave(repeat, dim=1)
    # apply modulation
    return x * (1 + scale) + shift


def DDTGate(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """
    Applies per-segment modulation to x.

    Args:
        x: Tensor of shape (B, L_x, D)
        gate: Tensor of shape (B, L, D)
    Returns:
        Tensor of shape (B, L_x, D): x * gate,
        with gate repeated to match L_x if necessary.
    """
    B, Lx, D = x.shape
    _, L, _ = gate.shape
    if Lx % L != 0:
        raise ValueError(f"L_x ({Lx}) must be divisible by L ({L})")
    repeat = Lx // L
    if repeat != 1 and L != 1:
        # repeat each of the L segments 'repeat' times along the length dim
        gate = gate.repeat_interleave(repeat, dim=1)
    # apply modulation
    return x * gate


class LightningDDTBlock(nn.Module):
    """
    Lightning DiT Block. We add features including:
    - ROPE
    - QKNorm
    - RMSNorm
    - SwiGLU
    - No shift AdaLN.
    Not all of them are used in the final model, please refer to the paper for more details.
    """

    def __init__(
        self,
        hidden_size,
        num_heads,
        mlp_ratio=4.0,
        use_qknorm=False,
        use_swiglu=True,
        use_rmsnorm=True,
        wo_shift=False,
        **block_kwargs
    ):
        super().__init__()

        # Initialize normalization layers
        if not use_rmsnorm:
            self.norm1 = nn.LayerNorm(
                hidden_size, elementwise_affine=False, eps=1e-6)
            self.norm2 = nn.LayerNorm(
                hidden_size, elementwise_affine=False, eps=1e-6)
        else:
            self.norm1 = RMSNorm(hidden_size)
            self.norm2 = RMSNorm(hidden_size)

        # Initialize attention layer
        self.attn = NormAttention(
            hidden_size,
            num_heads=num_heads,
            qkv_bias=True,
            qk_norm=use_qknorm,
            use_rmsnorm=use_rmsnorm,
            **block_kwargs
        )

        # Initialize MLP layer
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        def approx_gelu(): return nn.GELU(approximate="tanh")
        if use_swiglu:
            # here we did not use SwiGLU from xformers because it is not compatible with torch.compile for now.
            self.mlp = SwiGLUFFN(hidden_size, int(2/3 * mlp_hidden_dim))
        else:
            self.mlp = Mlp(
                in_features=hidden_size,
                hidden_features=mlp_hidden_dim,
                act_layer=approx_gelu,
                drop=0
            )

        # Initialize AdaLN modulation
        if wo_shift:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden_size, 4 * hidden_size, bias=True)
            )
        else:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden_size, 6 * hidden_size, bias=True)
            )
        self.wo_shift = wo_shift

    def forward(self, x, c, feat_rope=None):
        if getattr(self, "activation_checkpointing", False) and self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            return checkpoint(lambda a, b: self._forward(a, b, feat_rope), x, c, use_reentrant=False)
        return self._forward(x, c, feat_rope)

    def _forward(self, x, c, feat_rope=None):
        if len(c.shape) < len(x.shape):
            c = c.unsqueeze(1)  # (B, 1, C)
        if self.wo_shift:
            scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaLN_modulation(
                c).chunk(4, dim=-1)
            shift_msa = None
            shift_mlp = None
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(
                c).chunk(6, dim=-1)
        x = x + DDTGate(self.attn(DDTModulate(self.norm1(x),
                        shift_msa, scale_msa), rope=feat_rope), gate_msa)
        x = x + DDTGate(self.mlp(DDTModulate(self.norm2(x),
                        shift_mlp, scale_mlp)), gate_mlp)
        return x


class DDTFinalLayer(nn.Module):
    """
    The final layer of DDT.
    """

    def __init__(self, hidden_size, patch_size, out_channels, use_rmsnorm=False):
        super().__init__()
        if not use_rmsnorm:
            self.norm_final = nn.LayerNorm(
                hidden_size, elementwise_affine=False, eps=1e-6)
        else:
            self.norm_final = RMSNorm(hidden_size)
        self.linear = nn.Linear(
            hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        if len(c.shape) < len(x.shape):
            c = c.unsqueeze(1)
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = DDTModulate(self.norm_final(x), shift, scale)  # no gate
        x = self.linear(x)
        return x


class DiTwDDTHead(nn.Module):
    def __init__(
            self,
            input_size: int = 1,
            patch_size: Union[list, int] = 1,
            in_channels: int = 768,
            hidden_size=[1152, 2048],
            depth=[28, 2],
            num_heads: Union[list[int], int] = [16, 16],
            mlp_ratio=4.0,
            class_dropout_prob=0.1,
            num_classes=1000,
            use_qknorm=False,
            use_swiglu=True,
            use_rope=True,
            use_rmsnorm=True,
            wo_shift=False,
            use_pos_embed: bool = True,
            projector_dim: int=2048,
            extra_tokens: int = 0,

    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.extra_tokens = extra_tokens

        self.encoder_hidden_size = hidden_size[0]
        self.decoder_hidden_size = hidden_size[1]
        self.num_heads = [num_heads, num_heads] if isinstance(
            num_heads, int) else list(num_heads)
        self.num_decoder_blocks = depth[1]
        self.num_encoder_blocks = depth[0]
        self.num_blocks = depth[0] + depth[1]
        self.use_rope = use_rope
        # analyze patch size
        if isinstance(patch_size, int) or isinstance(patch_size, float):
            patch_size = [patch_size, patch_size]  # patch size for s , x embed
        assert len(
            patch_size) == 2, f"patch size should be a list of two numbers, but got {patch_size}"
        if extra_tokens > 0:
            assert patch_size[0] == 1 and patch_size[1] == 1, "DINOv2 prefix tokens require patch_size=1"
        self.patch_size = patch_size
        self.s_patch_size = patch_size[0]
        self.x_patch_size = patch_size[1]
        s_channel_per_token = in_channels * self.s_patch_size * self.s_patch_size
        s_input_size = input_size
        s_patch_size = self.s_patch_size
        x_input_size = input_size
        x_patch_size = self.x_patch_size
        x_channel_per_token = in_channels * self.x_patch_size * self.x_patch_size
        self.x_embedder = PatchEmbed(
            x_input_size, x_patch_size, x_channel_per_token, self.decoder_hidden_size, bias=True)
        self.s_embedder = PatchEmbed(
            s_input_size, s_patch_size, s_channel_per_token, self.encoder_hidden_size, bias=True)
        self.s_channel_per_token = s_channel_per_token
        self.x_channel_per_token = x_channel_per_token
        self.s_projector = nn.Linear(
            self.encoder_hidden_size, self.decoder_hidden_size) if self.encoder_hidden_size != self.decoder_hidden_size else nn.Identity()
        self.t_embedder = GaussianFourierEmbedding(self.encoder_hidden_size)
        self.y_embedder = LabelEmbedder(
            num_classes, self.encoder_hidden_size, class_dropout_prob)
        self.alpha_embedder = AlphaEmbedder(self.encoder_hidden_size)
        self.final_layer = DDTFinalLayer(
            self.decoder_hidden_size, 1, x_channel_per_token, use_rmsnorm=use_rmsnorm)
        self.repa_projector = build_mlp(self.encoder_hidden_size, projector_dim, in_channels)
        # Will use fixed sin-cos embedding:
        if use_pos_embed:
            num_patches = self.s_embedder.num_patches
            self.pos_embed = nn.Parameter(torch.zeros(
                1, num_patches, self.encoder_hidden_size), requires_grad=False)
            self.x_pos_embed = None
        self.use_pos_embed = use_pos_embed
        enc_num_heads = self.num_heads[0]
        dec_num_heads = self.num_heads[1]
        # use rotary position encoding, borrow from EVA
        if self.use_rope:
            enc_half_head_dim = self.encoder_hidden_size // enc_num_heads // 2
            hw_seq_len = int(sqrt(self.s_embedder.num_patches))
            self.enc_feat_rope = PrefixTokenRotaryEmbedding(VisionRotaryEmbeddingFast(
                dim=enc_half_head_dim,
                pt_seq_len=hw_seq_len,
            ), extra_tokens)
            dec_half_head_dim = self.decoder_hidden_size // dec_num_heads // 2
            hw_seq_len = int(sqrt(self.x_embedder.num_patches))
            self.dec_feat_rope = PrefixTokenRotaryEmbedding(VisionRotaryEmbeddingFast(
                dim=dec_half_head_dim,
                pt_seq_len=hw_seq_len,
            ), extra_tokens)
        else:
            self.enc_feat_rope = None
            self.dec_feat_rope = None
        self.blocks = nn.ModuleList([
            LightningDDTBlock(self.encoder_hidden_size if i < self.num_encoder_blocks else self.decoder_hidden_size,
                              enc_num_heads if i < self.num_encoder_blocks else dec_num_heads,
                              mlp_ratio=mlp_ratio,
                              use_qknorm=use_qknorm,
                              use_rmsnorm=use_rmsnorm,
                              use_swiglu=use_swiglu,
                              wo_shift=wo_shift,
                              ) for i in range(self.num_blocks)
        ])
        self.initialize_weights()

    def set_extra_tokens(self, extra_tokens):
        self.extra_tokens = extra_tokens
        if extra_tokens > 0:
            assert self.patch_size[0] == 1 and self.patch_size[1] == 1, "DINOv2 prefix tokens require patch_size=1"
        enc_num_heads = self.num_heads[0]
        dec_num_heads = self.num_heads[1]
        if self.use_rope:
            enc_half_head_dim = self.encoder_hidden_size // enc_num_heads // 2
            hw_seq_len = int(sqrt(self.s_embedder.num_patches))
            self.enc_feat_rope = PrefixTokenRotaryEmbedding(VisionRotaryEmbeddingFast(
                dim=enc_half_head_dim,
                pt_seq_len=hw_seq_len,
            ), extra_tokens)
            dec_half_head_dim = self.decoder_hidden_size // dec_num_heads // 2
            hw_seq_len = int(sqrt(self.x_embedder.num_patches))
            self.dec_feat_rope = PrefixTokenRotaryEmbedding(VisionRotaryEmbeddingFast(
                dim=dec_half_head_dim,
                pt_seq_len=hw_seq_len,
            ), extra_tokens)
        else:
            self.enc_feat_rope = None
            self.dec_feat_rope = None

    def set_repa_projector(self, layer_num, projector_dim: int=2048):
        self.repa_projector = build_mlp(self.encoder_hidden_size*layer_num, projector_dim, self.in_channels)

    def initialize_weights(self, xavier_uniform_init: bool = False):
        if xavier_uniform_init:
            def _basic_init(module):
                if isinstance(module, nn.Linear):
                    torch.nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
            self.apply(_basic_init)
        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.s_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.s_embedder.proj.bias, 0)

        # Initialize label embedding table:
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
        if self.use_pos_embed:
            # Initialize (and freeze) pos_embed by sin-cos embedding:
            pos_embed = get_2d_sincos_pos_embed(
                self.pos_embed.shape[-1], int(self.s_embedder.num_patches ** 0.5))
            self.pos_embed.data.copy_(
                torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Zero-out adaLN modulation layers in LightningDiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def _is_token_sequence(self, x: torch.Tensor) -> bool:
        return x.ndim == 3 and x.shape[-1] in (self.in_channels, self.x_channel_per_token)

    def _tokens_to_nchw(
        self,
        x: torch.Tensor,
        channel_per_token: int,
        expected_grid_tokens: int,
    ) -> tuple[Optional[torch.Tensor], torch.Tensor]:
        if x.shape[1] == expected_grid_tokens:
            prefix = None
            grid = x
        elif x.shape[1] == expected_grid_tokens + self.extra_tokens:
            prefix = x[:, :self.extra_tokens, :]
            grid = x[:, self.extra_tokens:, :]
        else:
            raise ValueError(
                f"Token input expected {expected_grid_tokens} grid tokens or "
                f"{expected_grid_tokens + self.extra_tokens} tokens with prefix, got {x.shape[1]}"
            )
        num_grid_tokens = grid.shape[1]
        h = w = int(num_grid_tokens ** 0.5)
        if h * w != num_grid_tokens:
            raise ValueError(f"Grid token count ({num_grid_tokens}) must be a square")
        grid = grid.transpose(1, 2).reshape(x.shape[0], channel_per_token, h, w)
        return prefix, grid

    def _embed_prefix(self, prefix: Optional[torch.Tensor], embedder: PatchEmbed) -> Optional[torch.Tensor]:
        if prefix is None:
            return None
        weight = embedder.proj.weight
        if weight.shape[-2:] != (1, 1):
            raise ValueError("Prefix tokens can only share PatchEmbed projection when patch_size=1")
        return F.linear(prefix, weight.flatten(1), embedder.proj.bias)

    def _nchw_to_tokens(self, x: torch.Tensor) -> torch.Tensor:
        return x.flatten(2).transpose(1, 2)

    def _patchify(self, x: torch.Tensor, embedder: PatchEmbed) -> tuple[torch.Tensor, Optional[torch.Tensor], str]:
        if self._is_token_sequence(x):
            prefix, grid = self._tokens_to_nchw(x, embedder.proj.in_channels, embedder.num_patches)
            return embedder(grid), self._embed_prefix(prefix, embedder), "tokens"
        if x.ndim == 4 and x.shape[-1] == embedder.proj.in_channels:
            x = x.permute(0, 3, 1, 2)
            return embedder(x), None, "nhwc"
        if x.ndim == 4:
            return embedder(x), None, "nchw"
        raise ValueError(f"Unsupported input shape: {tuple(x.shape)}")

    def _add_grid_pos_embed(self, x: torch.Tensor, pos_embed: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == pos_embed.shape[1]:
            return x + pos_embed
        if x.shape[1] == pos_embed.shape[1] + self.extra_tokens:
            prefix = x[:, :self.extra_tokens, :]
            grid = x[:, self.extra_tokens:, :] + pos_embed
            return torch.cat([prefix, grid], dim=1)
        raise ValueError(
            f"Position embedding expected {pos_embed.shape[1]} grid tokens or "
            f"{pos_embed.shape[1] + self.extra_tokens} tokens with prefix, got {x.shape[1]}"
        )

    def _maybe_cat_prefix(self, prefix: Optional[torch.Tensor], x: torch.Tensor) -> torch.Tensor:
        if prefix is None:
            return x
        return torch.cat([prefix.to(dtype=x.dtype), x], dim=1)

    def _split_output_channels(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
        channel_dim = x.ndim - 1 if x.ndim == 3 else 1
        eps = x.narrow(channel_dim, 0, self.in_channels)
        rest = x.narrow(channel_dim, self.in_channels, x.shape[channel_dim] - self.in_channels)
        return eps, rest, channel_dim

    def unpatchify(self, x, prefix: Optional[torch.Tensor] = None, output_layout: str = "nchw"):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        # c = self.out_channels
        c = self.x_channel_per_token
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        if output_layout == "tokens":
            tokens = self._nchw_to_tokens(imgs)
            if prefix is None:
                return tokens
            return torch.cat([prefix, tokens], dim=1)
        if output_layout == "nhwc":
            return imgs.permute(0, 2, 3, 1)
        return imgs

    def forward(self, x, t, y, alpha, force_drop_ids=None, s=None, mask=None, enable_repa_output=False, repa_layer=[8]):
        x_input = x
        t = self.t_embedder(t)
        y = self.y_embedder(y, self.training, force_drop_ids=force_drop_ids)
        alpha = self.alpha_embedder(alpha).to(t.dtype)
        c = nn.functional.silu(t + y + alpha)
        # add position embedding
        x_prefix = None
        output_layout = "nchw"
        repa_input = None
        if s is None:
            s, s_prefix, _ = self._patchify(x_input, self.s_embedder)
            s = self._maybe_cat_prefix(s_prefix, s)
            if self.use_pos_embed:
                s = self._add_grid_pos_embed(s, self.pos_embed)
            for i in range(self.num_encoder_blocks):
                s = self.blocks[i](s, c, feat_rope=self.enc_feat_rope)
                if enable_repa_output and (i + 1) in repa_layer:
                    intermediete = s[:, self.extra_tokens:, :].detach().clone() if s_prefix is not None else s.detach().clone()
                    if repa_input is None:
                        repa_input = intermediete
                    else:
                        repa_input = torch.cat([repa_input, intermediete], dim=-1)
            if repa_input is not None:
                repa_output = self.repa_projector(repa_input)
            else:
                repa_output = None
            # broadcast t to s
            t = t.unsqueeze(1).repeat(1, s.shape[1], 1)
            s = nn.functional.silu(t + s)
        s = self.s_projector(s)
        x, x_prefix, output_layout = self._patchify(x_input, self.x_embedder)
        x = self._maybe_cat_prefix(x_prefix, x)
        if self.use_pos_embed and self.x_pos_embed is not None:
            x = self._add_grid_pos_embed(x, self.x_pos_embed)
        for i in range(self.num_encoder_blocks, self.num_blocks):
            x = self.blocks[i](x, s, feat_rope=self.dec_feat_rope)
        x = self.final_layer(x, s)
        if x_prefix is not None:
            x_prefix, x = x[:, :self.extra_tokens, :], x[:, self.extra_tokens:, :]
        x = self.unpatchify(x, prefix=x_prefix, output_layout=output_layout)
        if enable_repa_output:
            return x, self.unpatchify(repa_output)
        return x

    def forward_with_cfg(self, x, t, y, cfg_scale, alpha=None, cfg_interval=(0, 1)):
        """
        Forward pass of LightningDiT, but also batches the unconditional forward pass for classifier-free guidance.
        """
        # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        if alpha is None:
            alpha = torch.ones_like(t)
        model_out = self.forward(combined, t, y, alpha)
        # For exact reproducibility reasons, we apply classifier-free guidance on only
        # three channels by default. The standard approach to cfg applies it to all channels.
        # This can be done by uncommenting the following line and commenting-out the line following that.
        # eps, rest = model_out[:, :self.in_channels], model_out[:, self.in_channels:]
        eps, rest, channel_dim = self._split_output_channels(model_out)
        # eps, rest = model_out[:, :3], model_out[:, 3:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        guid_t_min, guid_t_max = cfg_interval
        assert guid_t_min < guid_t_max, "cfg_interval should be (min, max) with min < max"
        t = t[: len(t) // 2] # get t for the conditional half
        half_eps = torch.where(
            ((t >= guid_t_min) & (t <= guid_t_max)
             ).view(-1, *[1] * (len(cond_eps.shape) - 1)),
            uncond_eps + cfg_scale * (cond_eps - uncond_eps), cond_eps
        )
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=channel_dim)

    def forward_with_autoguidance(self, x, t, y, cfg_scale, additional_model_forward, alpha=None, cfg_interval=(0, 1)):
        """
        Forward pass of LightningDiT, but also contain the forward pass for the additional model
        """
        if alpha is None:
            alpha = torch.ones_like(t)
        model_out = self.forward(x, t, y, alpha)
        ag_model_out = additional_model_forward(x, t, y, alpha)
        eps, _, _ = self._split_output_channels(model_out)
        ag_eps, _, _ = self._split_output_channels(ag_model_out)

        guid_t_min, guid_t_max = cfg_interval
        assert guid_t_min < guid_t_max, "cfg_interval should be (min, max) with min < max"
        eps = torch.where(
            ((t >= guid_t_min) & (t <= guid_t_max)
             ).view(-1, *[1] * (len(eps.shape) - 1)),
            ag_eps + cfg_scale * (eps - ag_eps), eps
        )

        return eps
