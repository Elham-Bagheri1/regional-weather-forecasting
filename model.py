# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, List, Union, Dict, Any
from pathlib import Path
from config import BOUNDING_BOX, SMALL_BOX, CROP_DIVISOR

def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """
    Partition input tensor into non-overlapping windows.
    
    Args:
        x: Input tensor of shape (B, C, H, W)
        window_size: Size of the windows
        
    Returns:
        Tensor of shape (B * num_windows, window_size * window_size, C)
    """
    B, C, H, W = x.shape
    x = x.view(B, C, H // window_size, window_size, W // window_size, window_size)
    windows = x.permute(0, 2, 4, 3, 5, 1).contiguous().view(-1, window_size * window_size, C)
    return windows

def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int, B: int) -> torch.Tensor:
    """
    Reverse window partitioning to reconstruct the original tensor.
    
    Args:
        windows: Windowed tensor of shape (B * num_windows, window_size * window_size, C)
        window_size: Size of the windows
        H: Original height
        W: Original width
        B: Batch size
        
    Returns:
        Reconstructed tensor of shape (B, C, H, W)
    """
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 5, 1, 3, 2, 4).contiguous().view(B, -1, H, W)
    return x

# =============================================================================
# Positional Embedding
# =============================================================================
class SwinBlock(nn.Module):
    def __init__(self, dim, window_size, num_heads, shift=False):
        super().__init__()
        self.window_size = window_size
        self.shift = shift
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim)
        )

    def forward(self, x):
        B, C, H, W = x.shape
        assert H % self.window_size == 0 and W % self.window_size == 0, "H and W must be divisible by window_size"

        # Optional shift
        if self.shift:
            shift_size = self.window_size // 2
            x = torch.roll(x, shifts=(-shift_size, -shift_size), dims=(2, 3))

        windows = window_partition(x, self.window_size)  # [num_windows * B, window_size*window_size, C]
        windows = self.norm1(windows)
        attn_output, _ = self.attn(windows, windows, windows)
        windows = attn_output + windows
        windows = self.norm2(windows)
        windows = self.mlp(windows) + windows

        x = window_reverse(windows, self.window_size, H, W, B)

        if self.shift:
            x = torch.roll(x, shifts=(self.window_size // 2, self.window_size // 2), dims=(2, 3))

        return x



class SwinEncoder(nn.Module):
    def __init__(self, in_channels, embed_dim, depth, window_size, num_heads, patch_size=4, patch_stride=4):
        super().__init__()
        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_stride)
        self.blocks = nn.Sequential(*[
            SwinBlock(embed_dim, window_size, num_heads, shift=(i % 2 == 1)) for i in range(depth)
        ])

    def forward(self, x):
        x = self.patch_embed(x)
        return self.blocks(x)


class ProbSparseAttention(nn.Module):
    def __init__(self, topk_factor=5):
        super().__init__()
        self.topk_factor = topk_factor

    def forward(self, queries, keys, values, attn_mask=None):
        B, L_Q, D = queries.shape
        B, L_K, _ = keys.shape

        # Compute L2-norms to select top-k queries
        scores = torch.mean(queries ** 2, dim=-1)
        k = min(self.topk_factor * int(math.log(L_K)), L_Q)
        topk_indices = torch.topk(scores, k, dim=1).indices  # [B, k]

        # Get topk queries
        batch_indices = torch.arange(B).unsqueeze(1).expand(-1, k)
        Q_topk = queries[batch_indices, topk_indices]  # [B, k, D]

        # Compute scaled dot-product attention for top-k
        scores = torch.matmul(Q_topk, keys.transpose(-2, -1)) / math.sqrt(D)  # [B, k, L_K]
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask[:, None, :], float('-inf'))
        attn = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn, values)  # [B, k, D]

        # Scatter back to full output shape
        full_context = torch.zeros_like(queries)
        full_context[batch_indices, topk_indices] = context
        return full_context

class InformerEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1, topk_factor=5):
        super().__init__()
        self.attn = ProbSparseAttention(topk_factor=topk_factor)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)
        context = self.attn(Q, K, V)
        x = x + self.out_proj(context)
        x = self.norm1(x)
        x = self.norm2(x + self.ffn(x))
        return x

class InformerEncoder(nn.Module):
    def __init__(self, input_dim, depth, n_heads, d_ff, dropout=0.1, distill=True):
        super().__init__()
        self.layers = nn.ModuleList([
            InformerEncoderLayer(input_dim, n_heads, d_ff, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(input_dim)
        self.distill = distill
        if distill:
            self.downsample_layers = nn.ModuleList([
                nn.Conv1d(input_dim, input_dim, kernel_size=3, stride=2, padding=1)
                for _ in range(depth - 1)
            ])

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if self.distill and i < len(self.downsample_layers):
                x = self.downsample_layers[i](x.transpose(1, 2)).transpose(1, 2)
        return self.norm(x)

class LearnableTemporalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        self.pe = nn.Parameter(torch.randn(1, max_len, d_model))  # Learnable PE

    def forward(self, x):
        # x is expected to be shape [B, T, D]
        return self.pe[:, :x.size(1)]


class InformerTemporalModule(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_heads, depth, dropout=0.1, distill=True):
        super().__init__()
        self.temporal_pos_enc = LearnableTemporalPositionalEncoding(input_dim, max_len=1000)

        self.encoder = InformerEncoder(
            input_dim=input_dim,
            depth=depth,
            n_heads=n_heads,
            d_ff=hidden_dim,
            dropout=dropout,
            distill=distill
        )

    def forward(self, x):
        # x: [B * Hs * Ws, T, D]
        x = x + self.temporal_pos_enc(x)  # ✅ Correct usage
        return self.encoder(x)  # output: [B * Hs * Ws, T', D]


import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class TemporalAggregator(nn.Module):
    def __init__(self, mode: str, embed_dim: int, num_steps: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Tanh(),
            nn.Linear(embed_dim, 1),
        )
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.attn(x).squeeze(-1), dim=1)
        agg = torch.sum(x * w.unsqueeze(-1), dim=1)
        return self.proj(agg)

class SwinInformerCrossAttn(nn.Module):
    def __init__(self, spatial_in_channels, temporal_input_steps, embed_dim, swin_depth, swin_window_size,
                 swin_heads, temporal_hidden_dim, temporal_heads, temporal_depth, dropout, forecast_steps,
                 output_channels, pixel_size=None, temporal_aggregation="mean", grid_size=None,
                 patch_size=4, patch_stride=1):
        super().__init__()
        self.temporal_input_steps = temporal_input_steps
        self.embed_dim = embed_dim
        self.temporal_aggregator = TemporalAggregator(
            mode=temporal_aggregation,
            embed_dim=embed_dim,
            num_steps=temporal_input_steps
        )
        self.grid_size = grid_size
        self.spatial_encoder = SwinEncoder(
            in_channels=spatial_in_channels,
            embed_dim=embed_dim,
            depth=swin_depth,
            window_size=swin_window_size,
            num_heads=swin_heads,
            patch_size=patch_size,
            patch_stride=patch_stride
        )
        
        self.temporal_model = InformerTemporalModule(
            input_dim=embed_dim,
            hidden_dim=temporal_hidden_dim,
            n_heads=temporal_heads,
            depth=temporal_depth,
            dropout=dropout,
            distill=True
        )
        
        self.cross_attn = EnhancedCrossAttentionFusion(
            dim=embed_dim,
            num_heads=swin_heads,
            use_bidirectional=True
        )
        
        self.decoder = LearnableUpsampleDecoder(
            embed_dim=embed_dim,
            output_channels=output_channels,
            forecast_steps=forecast_steps,
            target_spatial_size = pixel_size
        )
        
        self.time_proj = nn.Sequential(
            nn.Linear(2, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
        
        self.latlon_proj = nn.Sequential(
            nn.Linear(2, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
        
        # ── compute the *would-be* feature-map size regardless of flag ──
        if grid_size is None:
            raise ValueError("you must pass `grid_size` even if use_grid_encoding=False")
        H_raw, W_raw = grid_size
        self.grid_H = (H_raw - patch_size) // patch_stride + 1
        self.grid_W = (W_raw - patch_size) // patch_stride + 1
        

                        


    def forward(self, x, residual=None, hour_day_context=None, latlon_grid=None):
        B, T, C, H, W = x.shape

        # Encode each timestep spatially
        spatial_feats = [self.spatial_encoder(x[:, t]) for t in range(T)]
        spatial_stack = torch.stack(spatial_feats, dim=1)
        B, T, C, Hs, Ws = spatial_stack.shape

        # Temporal encoding via Informer
        temporal_input = spatial_stack.permute(0, 3, 4, 1, 2).reshape(B * Hs * Ws, T, C)
        temporal_out = self.temporal_model(temporal_input)
        
        # Aggregate temporal output to get per-location tokens
        temporal_tokens = self.temporal_aggregator(temporal_out).view(B, Hs * Ws, self.embed_dim)  # [B, Hs * Ws, C]
        # if temporal_tokens.dim() == 2:
        #     temporal_tokens = temporal_tokens.unsqueeze(1)


        # Optional time encoding
        if hour_day_context is not None:
            time_embed = self.time_proj(hour_day_context).unsqueeze(1).expand(B, Hs * Ws, self.embed_dim)
            temporal_tokens = temporal_tokens + time_embed

        # Get last‐frame spatial tokens
        spatial_tokens = spatial_stack[:, -1].reshape(B, C, Hs * Ws).permute(0, 2, 1)  # [B, Hs*Ws, C]

        # ── optional lat/lon injection ─────────────────────────────────────────────
        if latlon_grid is not None:
            lg = latlon_grid
            # squeeze any extra dims
            if   lg.ndim == 6 and lg.size(1)==1 and lg.size(2)==1: lg = lg.squeeze(1).squeeze(1)
            elif lg.ndim == 5 and lg.size(1)==1:                  lg = lg.squeeze(1)
            if lg.ndim == 4 and lg.size(0)==1 and B>1:            lg = lg.expand(B, -1, -1, -1)

            # down‐sample from [B, H_full, W_full, 2] → [B, Hs, Ws, 2]
            lg = F.interpolate(
                lg.permute(0, 3, 1, 2),
                size=(Hs, Ws),
                mode="bilinear",
                align_corners=False
            ).permute(0, 2, 3, 1)

            latlon_flat = lg.contiguous().view(B, Hs*Ws, 2)
            latlon_embed = self.latlon_proj(latlon_flat)       # → [B, Hs*Ws, C]
            spatial_tokens = spatial_tokens + latlon_embed

        # ── always (optionally) add grid positional‐embedding ────────────────────
        B2, HW, C2 = spatial_tokens.shape

        # ── cross‐attention, decode, etc. ─────────────────────────────────────────
        fused_spatial, _ = self.cross_attn(spatial_tokens, temporal_tokens)
        # Decode
        fused = fused_spatial.permute(0, 2, 1).contiguous().reshape(B, C, Hs, Ws)

        # inside geoformer.py forward, right after your decoder call:
        # out: [B, T_out, C, H_out, W_out]
        out = self.decoder(fused)
        
        if residual is not None:
            # 1) ensure batch dim
            if residual.dim() == 4:
                # got [T_res, C, H_res, W_res], add batch=1
                resid = residual.unsqueeze(0)
            else:
                # got [B, T_res, C, H_res, W_res]
                resid = residual
        
            B, T_res, C_res, H_res, W_res = resid.shape
            T_out = out.shape[1]
        
            # 2) time‐align
            resid = resid[:, -T_out:, :, :, :]  # -> [B, T_out, C_res, H_res, W_res]
        
            # 3) center‐crop spatially if shapes don’t match
            H_out, W_out = out.shape[-2], out.shape[-1]
            if (H_res, W_res) != (H_out, W_out):
                dh, dw = H_res - H_out, W_res - W_out
                top, left = dh // 2, dw // 2
                resid = resid[..., top:top+H_out, left:left+W_out]
        
            # 4) broadcast to out’s exact shape
            #    resid is [B, T_out, C_res, H_out, W_out]
            #    out    is [B, T_out, C,     H_out, W_out]
            # if C_res != C, you’ll still get a runtime error—so make sure your channels match!
            resid = resid.expand_as(out)
        
            # add it in
            out = out + resid
        
        return out


