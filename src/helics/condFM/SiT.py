from __future__ import annotations

import math
from typing import Optional, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Feature-wise RMS normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return (x / rms) * self.weight


def _has_sdpa() -> bool:
    return hasattr(F, "scaled_dot_product_attention")


class Attention(nn.Module):
    """UViT-style multi-head attention with SDPA fast-path fallback."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        proj_bias: bool = True,
    ) -> None:
        super().__init__()
        dim = int(dim)
        num_heads = int(num_heads)
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(float(attn_drop))
        self.attn_drop_p = float(attn_drop)

        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(float(proj_drop))
        self.use_sdpa = _has_sdpa()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x)
        qkv = qkv.view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4).contiguous()
        q, k, v = qkv[0], qkv[1], qkv[2]

        if self.use_sdpa:
            drop_p = self.attn_drop_p if self.training else 0.0
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=drop_p)
        else:
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            out = attn @ v

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class MLP(nn.Module):
    """ViT-style feed-forward MLP."""

    def __init__(self, dim: int, mlp_ratio: float = 4.0, drop: float = 0.0) -> None:
        super().__init__()
        dim = int(dim)
        hidden = int(dim * float(mlp_ratio))
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(float(drop))
        self.fc2 = nn.Linear(hidden, dim)
        self.drop2 = nn.Dropout(float(drop))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """AdaLN-style affine modulation with per-sample shift/scale."""
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class UViTBlock(nn.Module):
    """
    UViT pre-norm block with optional in-block skip fusion.

    If skip is enabled:
      x = skip_linear(cat([x, skip], -1))
    then:
      x = x + attn(norm1(x))
      x = x + mlp(norm2(x))
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        mlp_drop: float = 0.0,
        skip: bool = False,
        use_cond: bool = True,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.use_cond = bool(use_cond)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            proj_bias=True,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim=dim, mlp_ratio=mlp_ratio, drop=mlp_drop)
        self.skip_linear = nn.Linear(2 * dim, dim) if skip else None
        self.adaLN_modulation = None
        if self.use_cond:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(dim, 6 * dim),
            )
            nn.init.zeros_(self.adaLN_modulation[1].weight)
            nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond_vec: Optional[torch.Tensor] = None,
        skip: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.skip_linear is not None:
            if skip is None:
                raise ValueError("UViTBlock configured with skip=True but got skip=None.")
            x = self.skip_linear(torch.cat([x, skip], dim=-1))
        if self.use_cond:
            if cond_vec is None:
                raise ValueError("Conditional UViTBlock requires cond_vec.")
            if cond_vec.dim() != 2 or cond_vec.shape[0] != x.shape[0] or cond_vec.shape[1] != self.dim:
                raise ValueError(
                    f"cond_vec must be {(x.shape[0], self.dim)}, got {tuple(cond_vec.shape)}"
                )
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                self.adaLN_modulation(cond_vec).chunk(6, dim=-1)
            )
            x = x + gate_msa.unsqueeze(1) * self.attn(
                modulate(self.norm1(x), shift_msa, scale_msa)
            )
            x = x + gate_mlp.unsqueeze(1) * self.mlp(
                modulate(self.norm2(x), shift_mlp, scale_mlp)
            )
            return x
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class _PreNormTransformerBlock(nn.Module):
    """PreNorm self-attention + MLP block using UViT components."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
        qkv_bias: bool = False,
        use_cond: bool = True,
    ) -> None:
        super().__init__()
        self.block = UViTBlock(
            dim=dim,
            num_heads=num_heads,
            mlp_ratio=float(mlp_ratio),
            qkv_bias=qkv_bias,
            attn_drop=dropout,
            proj_drop=dropout,
            mlp_drop=dropout,
            skip=False,
            use_cond=use_cond,
        )

    def forward(self, x: torch.Tensor, cond_vec: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.block(x, cond_vec=cond_vec)


class TimeEmbedding(nn.Module):
    """Scalar t -> global embedding of shape (B, D)."""

    def __init__(self, dim: int, fourier_dim: Optional[int] = None) -> None:
        super().__init__()
        self.dim = int(dim)
        self.fourier_dim = int(fourier_dim or dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.fourier_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.dim() != 1:
            raise ValueError(f"Expected 1D timestep tensor (B,), got {tuple(t.shape)}")
        half = self.fourier_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(1, half - 1)
        )
        args = t[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.size(-1) < self.fourier_dim:
            emb = torch.cat([emb, torch.zeros_like(emb[:, : self.fourier_dim - emb.size(-1)])], dim=-1)
        return self.mlp(emb)


class ConditionEmbedding(nn.Module):
    """Covariate vector -> global condition embedding (B, D)."""

    def __init__(self, cond_dim: int, dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cond_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        if c is None:
            raise ValueError("ConditionEmbedding.forward received None.")
        if c.dim() != 2:
            raise ValueError(f"ConditionEmbedding expects shape (B,C), got {tuple(c.shape)}")
        return self.net(c)


class TransformerFMModel(nn.Module):
    """Standard SiT-style transformer over latent tokens."""

    def __init__(
        self,
        token_dim: int,
        latent_length: int,
        hidden_dim: int,
        num_layers: int = 9,
        num_heads: int = 8,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
        qkv_bias: bool = False,
        use_cond_token: bool = True,
        use_cond: bool = True,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.latent_length = int(latent_length)
        self.hidden_dim = int(hidden_dim)
        self.use_cond_token = bool(use_cond_token)
        self.use_cond = bool(use_cond)
        self.max_special = 2
        self.max_seq_len = self.latent_length + self.max_special
        self.pos_embed = nn.Parameter(torch.zeros(1, self.max_seq_len, self.hidden_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList(
            [
                _PreNormTransformerBlock(
                    self.hidden_dim,
                    num_heads,
                    mlp_ratio,
                    dropout,
                    qkv_bias=qkv_bias,
                    use_cond=self.use_cond,
                )
                for _ in range(num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(self.hidden_dim)
        self.out_proj = nn.Linear(self.hidden_dim, self.hidden_dim)

    def _build_input(
        self,
        tokens: torch.Tensor,
        time_emb: torch.Tensor,
        cond_emb: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, int]:
        bsz, n, dim = tokens.shape
        if n != self.latent_length:
            raise ValueError(f"Expected latent_length={self.latent_length}, got {n}")
        if dim != self.hidden_dim:
            raise ValueError(f"Expected tokens last-dim hidden_dim={self.hidden_dim}, got {dim}")
        if time_emb.shape != (bsz, 1, self.hidden_dim):
            raise ValueError(
                f"time_emb must be {(bsz, 1, self.hidden_dim)}, got {tuple(time_emb.shape)}"
            )
        parts: List[torch.Tensor] = [time_emb]
        start = 1
        if cond_emb is not None and self.use_cond_token:
            if cond_emb.shape != (bsz, 1, self.hidden_dim):
                raise ValueError(
                    f"cond_emb must be {(bsz, 1, self.hidden_dim)}, got {tuple(cond_emb.shape)}"
                )
            parts.append(cond_emb)
            start = 2
        parts.append(tokens)
        x = torch.cat(parts, dim=1)
        seq_len = x.shape[1]
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len={self.max_seq_len}")
        x = x + self.pos_embed[:, :seq_len, :]
        return x, start

    def forward(
        self,
        tokens: torch.Tensor,
        time_emb: torch.Tensor,
        cond_emb: Optional[torch.Tensor] = None,
        cond_vec: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x, start = self._build_input(tokens, time_emb, cond_emb)
        for blk in self.blocks:
            x = blk(x, cond_vec=cond_vec)
        x = self.out_proj(self.out_norm(x))
        return x[:, start:, :]


class USiTmodel(nn.Module):
    """UViT/U-SiT style U-shaped transformer backbone."""

    def __init__(
        self,
        hidden_dim: int,
        latent_length: int,
        num_layers: int = 9,
        num_heads: int = 8,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
        qkv_bias: bool = False,
        use_cond_token: bool = True,
        use_cond: bool = True,
    ) -> None:
        super().__init__()
        if num_layers < 3 or (num_layers % 2) != 1:
            raise ValueError(f"USiTmodel requires odd num_layers >= 3, got {num_layers}.")
        self.hidden_dim = int(hidden_dim)
        self.latent_length = int(latent_length)
        self.use_cond_token = bool(use_cond_token)
        self.use_cond = bool(use_cond)
        self.max_special = 2
        self.max_seq_len = self.latent_length + self.max_special
        self.pos_embed = nn.Parameter(torch.zeros(1, self.max_seq_len, self.hidden_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        half = num_layers // 2
        self.in_blocks = nn.ModuleList(
            [
                UViTBlock(
                    dim=self.hidden_dim,
                    num_heads=num_heads,
                    mlp_ratio=float(mlp_ratio),
                    qkv_bias=qkv_bias,
                    attn_drop=dropout,
                    proj_drop=dropout,
                    mlp_drop=dropout,
                    skip=False,
                    use_cond=self.use_cond,
                )
                for _ in range(half)
            ]
        )
        self.mid_block = UViTBlock(
            dim=self.hidden_dim,
            num_heads=num_heads,
            mlp_ratio=float(mlp_ratio),
            qkv_bias=qkv_bias,
            attn_drop=dropout,
            proj_drop=dropout,
            mlp_drop=dropout,
            skip=False,
            use_cond=self.use_cond,
        )
        self.out_blocks = nn.ModuleList(
            [
                UViTBlock(
                    dim=self.hidden_dim,
                    num_heads=num_heads,
                    mlp_ratio=float(mlp_ratio),
                    qkv_bias=qkv_bias,
                    attn_drop=dropout,
                    proj_drop=dropout,
                    mlp_drop=dropout,
                    skip=True,
                    use_cond=self.use_cond,
                )
                for _ in range(half)
            ]
        )
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.out_proj = nn.Linear(self.hidden_dim, self.hidden_dim)

    def _build_input(
        self,
        tokens: torch.Tensor,
        time_emb: torch.Tensor,
        cond_emb: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, int]:
        bsz, n, dim = tokens.shape
        if n != self.latent_length:
            raise ValueError(f"Expected latent_length={self.latent_length}, got {n}")
        if dim != self.hidden_dim:
            raise ValueError(f"Expected tokens last-dim hidden_dim={self.hidden_dim}, got {dim}")
        if time_emb.shape != (bsz, 1, self.hidden_dim):
            raise ValueError(
                f"time_emb must be {(bsz, 1, self.hidden_dim)}, got {tuple(time_emb.shape)}"
            )
        parts: List[torch.Tensor] = [time_emb]
        start = 1
        if cond_emb is not None and self.use_cond_token:
            if cond_emb.shape != (bsz, 1, self.hidden_dim):
                raise ValueError(f"cond_emb must be {(bsz, 1, self.hidden_dim)}, got {tuple(cond_emb.shape)}")
            parts.append(cond_emb)
            start = 2
        parts.append(tokens)
        x = torch.cat(parts, dim=1)
        seq_len = x.shape[1]
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len={self.max_seq_len}")
        x = x + self.pos_embed[:, :seq_len, :]
        return x, start

    def forward(
        self,
        tokens: torch.Tensor,
        time_emb: torch.Tensor,
        cond_emb: Optional[torch.Tensor] = None,
        cond_vec: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x, start = self._build_input(tokens, time_emb, cond_emb)
        skips: List[torch.Tensor] = []
        for blk in self.in_blocks:
            x = blk(x, cond_vec=cond_vec)
            skips.append(x)
        x = self.mid_block(x, cond_vec=cond_vec)
        for blk in self.out_blocks:
            x = blk(x, cond_vec=cond_vec, skip=skips.pop())
        x = self.out_proj(self.norm(x))
        return x[:, start:, :]


class SiTFlowModel(nn.Module):
    """
    Flow-matching SiT/USiT wrapper with a flow-model forward signature.
    Supports either token latents (B,N,D) or 2D latents (B,C,H,W).
    """

    def __init__(
        self,
        token_dim: int,
        latent_length: int,
        hidden_dim: Optional[int] = None,
        cond_dim: Optional[int] = None,
        num_layers: int = 9,
        num_heads: int = 8,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
        qkv_bias: bool = False,
        use_udit: bool = False,
        source_token_ids: Optional[torch.Tensor] = None,
        num_sources: Optional[int] = None,
        use_cond_token: bool = True,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.hidden_dim = int(hidden_dim if hidden_dim is not None else token_dim)
        self.latent_length = int(latent_length)
        self.conditional = cond_dim is not None
        self.use_cond_token = bool(use_cond_token and self.conditional)

        self.time_embed = TimeEmbedding(self.hidden_dim)
        self.cond_embed = (
            ConditionEmbedding(int(cond_dim), self.hidden_dim) if cond_dim is not None else None
        )
        if self.conditional:
            self.null_cond = nn.Parameter(torch.zeros(1, self.hidden_dim))
        else:
            self.register_parameter("null_cond", None)
        self.source_token_ids: Optional[torch.Tensor]
        self.num_sources = 0
        self.in_proj = nn.Linear(self.token_dim, self.hidden_dim, bias=True)
        # self.pre_backbone_norm = RMSNorm(self.hidden_dim)
        self.pre_backbone_norm = nn.Identity()

        if source_token_ids is not None:
            source_ids = source_token_ids.to(dtype=torch.long).view(-1)
            if source_ids.numel() != self.latent_length:
                raise ValueError(
                    f"source_token_ids must have length {self.latent_length}, got {source_ids.numel()}"
                )
            inferred_sources = int(source_ids.max().item()) + 1 if source_ids.numel() > 0 else 0
            if num_sources is None:
                self.num_sources = inferred_sources
            else:
                self.num_sources = int(num_sources)
                if self.num_sources < inferred_sources:
                    raise ValueError(
                        f"num_sources={self.num_sources} cannot cover max source id "
                        f"{inferred_sources - 1}"
                    )
            self.register_buffer("source_token_ids", source_ids, persistent=True)
            self.source_embed = nn.Embedding(self.num_sources, self.hidden_dim)
            self.adapter_norm = nn.LayerNorm(self.hidden_dim)
            self.adapter_weight = nn.Parameter(
                torch.empty(self.num_sources, self.hidden_dim, self.hidden_dim)
            )
            self.adapter_bias = nn.Parameter(torch.zeros(self.num_sources, self.hidden_dim))
            self.adapter_gate = nn.Parameter(torch.zeros(self.num_sources))
            nn.init.xavier_uniform_(self.adapter_weight)
        else:
            self.source_token_ids = None
            self.source_embed = None
            self.adapter_norm = None
            self.adapter_weight = None
            self.adapter_bias = None
            self.adapter_gate = None
        self.backbone: nn.Module
        if use_udit:
            self.backbone = USiTmodel(
                hidden_dim=self.hidden_dim,
                latent_length=self.latent_length,
                num_layers=num_layers,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                qkv_bias=qkv_bias,
                use_cond_token=self.use_cond_token,
                use_cond=self.conditional,
            )
        else:
            self.backbone = TransformerFMModel(
                token_dim=self.token_dim,
                latent_length=self.latent_length,
                hidden_dim=self.hidden_dim,
                num_layers=num_layers,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                qkv_bias=qkv_bias,
                use_cond_token=self.use_cond_token,
                use_cond=self.conditional,
            )
        self.out_proj = nn.Linear(self.hidden_dim, self.token_dim, bias=True)

    def _embed_condition(
        self,
        c: Optional[torch.Tensor],
        batch_size: int,
        drop_mask: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if not self.conditional:
            return None
        if c is not None:
            if c.dim() != 2:
                raise ValueError(f"Conditional SiTFlowModel expects covariates with shape (B,C), got {tuple(c.shape)}")
            if c.shape[0] != batch_size:
                raise ValueError(f"Covariate batch size {c.shape[0]} does not match latent batch size {batch_size}")
            cond_vec = self.cond_embed(c)
        else:
            cond_vec = self.null_cond.expand(batch_size, -1)
        if drop_mask is not None:
            if drop_mask.dim() != 1 or drop_mask.shape[0] != batch_size:
                raise ValueError(f"drop_mask must have shape ({batch_size},), got {tuple(drop_mask.shape)}")
            null_vec = self.null_cond.expand(batch_size, -1).to(device=cond_vec.device, dtype=cond_vec.dtype)
            cond_vec = torch.where(drop_mask.view(-1, 1), null_vec, cond_vec)
        return cond_vec

    def _prepare_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"_prepare_tokens expects last-dim hidden_dim={self.hidden_dim}, got {tokens.shape[-1]}"
            )
        if self.source_token_ids is None:
            return self.pre_backbone_norm(tokens)
        source_ids = self.source_token_ids.to(device=tokens.device)
        if source_ids.numel() != tokens.shape[1]:
            raise ValueError(
                f"Token/source length mismatch: tokens={tokens.shape[1]} vs source ids={source_ids.numel()}"
            )
        x = tokens + self.source_embed(source_ids).unsqueeze(0).to(tokens.dtype)
        y = self.adapter_norm(x)
        weight = self.adapter_weight[source_ids]
        bias = self.adapter_bias[source_ids]
        gate = self.adapter_gate[source_ids].view(1, -1, 1).to(x.dtype)
        delta = torch.einsum("bld,ldh->blh", y, weight) + bias.unsqueeze(0)
        x = x + gate * delta
        return self.pre_backbone_norm(x)

    def _flatten_tokens(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[Tuple[int, int, int]]]:
        if x.dim() == 3:
            bsz, n, d = x.shape
            if n != self.latent_length or d != self.token_dim:
                raise ValueError(
                    f"Expected token input (B,{self.latent_length},{self.token_dim}), got {tuple(x.shape)}"
                )
            return x, None
        if x.dim() == 4:
            bsz, c, h, w = x.shape
            if c != self.token_dim:
                raise ValueError(f"Expected channel dim C={self.token_dim} for 2D input, got C={c}")
            n = h * w
            if n != self.latent_length:
                raise ValueError(
                    f"Expected flattened latent_length={self.latent_length} from H*W, got H*W={n}"
                )
            tokens = x.permute(0, 2, 3, 1).reshape(bsz, n, c).contiguous()
            return tokens, (c, h, w)
        raise ValueError(f"Unsupported latent shape {tuple(x.shape)}. Expected 3D or 4D tensor.")

    def _restore_shape(self, tokens: torch.Tensor, spatial_meta: Optional[Tuple[int, int, int]]) -> torch.Tensor:
        if spatial_meta is None:
            return tokens
        c, h, w = spatial_meta
        bsz = tokens.shape[0]
        return tokens.view(bsz, h, w, c).permute(0, 3, 1, 2).contiguous()

    def _forward_single(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        c: Optional[torch.Tensor],
        cond_drop_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        tokens, spatial_meta = self._flatten_tokens(x)
        tokens = self.in_proj(tokens)
        tokens = self._prepare_tokens(tokens)
        t_emb = self.time_embed(t)
        c_emb = self._embed_condition(c, batch_size=tokens.shape[0], drop_mask=cond_drop_mask)
        cond_vec = t_emb if c_emb is None else (t_emb + c_emb)
        time_token = t_emb.unsqueeze(1)
        cond_token = c_emb.unsqueeze(1) if (c_emb is not None and self.use_cond_token) else None
        v_hidden = self.backbone(tokens, time_token, cond_token, cond_vec)
        v_tokens = self.out_proj(v_hidden)
        return self._restore_shape(v_tokens, spatial_meta)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        c: Optional[torch.Tensor] = None,
        cfg_drop_prob: Optional[float] = None,
        return_pair: bool = False,
        guidance_scale: Optional[float] = None,
    ):
        if return_pair:
            if self.conditional:
                y_uncond = self._forward_single(x, t, None)
                y_cond = self._forward_single(x, t, c) if c is not None else y_uncond
                return y_uncond, y_cond
            y = self._forward_single(x, t, None)
            return y, y

        if self.conditional:
            if guidance_scale is not None and float(guidance_scale) != 1.0:
                if c is None:
                    raise ValueError("CFG guidance requires covariates `c` for the conditional branch.")
                y_uncond, y_cond = self.forward(x, t, c, return_pair=True)
                return y_uncond + float(guidance_scale) * (y_cond - y_uncond)
            drop_mask = None
            if c is not None and cfg_drop_prob is not None and float(cfg_drop_prob) > 0.0:
                drop_mask = torch.rand(c.shape[0], device=c.device) < float(cfg_drop_prob)
            return self._forward_single(x, t, c, cond_drop_mask=drop_mask)
        return self._forward_single(x, t, None)
