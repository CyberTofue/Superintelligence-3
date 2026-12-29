from __future__ import annotations
import math
from typing import TYPE_CHECKING
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

if TYPE_CHECKING:
    from config import Config


def _detect_sdpa_gqa() -> bool:
    try:
        t = torch.empty(1, 1, 1, 1, device="cpu")
        F.scaled_dot_product_attention(t, t, t, enable_gqa=True)
        return True
    except TypeError:
        return False


_SDPA_HAS_GQA = _detect_sdpa_gqa()

try:
    from torch.nn.attention.flex_attention import create_block_mask as _create_block_mask
    from torch.nn.attention.flex_attention import flex_attention as _flex_attention
    _HAS_FLEX_ATTENTION = True
except Exception:
    _create_block_mask = None
    _flex_attention = None
    _HAS_FLEX_ATTENTION = False


def build_flex_masks(input_ids: torch.Tensor, cfg: Config, eos_token_id: int | None = None):
    if not _HAS_FLEX_ATTENTION or not input_ids.is_cuda:
        return None
    B, T = input_ids.shape
    if T <= 1:
        return None
    has_local = cfg.sliding_window > 0 and cfg.global_attention_every > 1
    window = cfg.sliding_window
    if eos_token_id is not None and (input_ids[:, :-1] == eos_token_id).any():
        doc_ids = F.pad((input_ids[:, :-1] == eos_token_id).cumsum(dim=1), (1, 0))
        def global_mod(b, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])
        global_bm = _create_block_mask(global_mod, B=B, H=None, Q_LEN=T, KV_LEN=T, device=input_ids.device, _compile=True)
        local_bm = None
        if has_local:
            def local_mod(b, h, q_idx, kv_idx):
                return (q_idx >= kv_idx) & ((q_idx - kv_idx) < window) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])
            local_bm = _create_block_mask(local_mod, B=B, H=None, Q_LEN=T, KV_LEN=T, device=input_ids.device, _compile=True)
        return (global_bm, local_bm)
    if has_local and T > window:
        def local_only_mod(b, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & ((q_idx - kv_idx) < window)
        local_bm = _create_block_mask(local_only_mod, B=None, H=None, Q_LEN=T, KV_LEN=T, device=input_ids.device, _compile=True)
        return (None, local_bm)
    return None


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(dtype=x.dtype)


class RoPE(nn.Module):
    def __init__(self, dim: int, max_seq_len: int, theta: float = 500_000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.theta = float(theta)
        self._needs_init = False
        self._build_cache(None)

    def _build_cache(self, device: torch.device | None, seq_len: int | None = None) -> None:
        cache_len = max(self.max_seq_len, int(seq_len or self.max_seq_len))
        inv_freq = 1.0 / (self.theta ** (torch.arange(0, self.dim, 2, dtype=torch.float32, device=device) / self.dim))
        positions = torch.arange(cache_len, dtype=torch.float32, device=inv_freq.device)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)
        self._needs_init = self.cos.device.type == "meta"

    def forward(self, x: torch.Tensor, pos_offset: int = 0, pos_ids: torch.Tensor | None = None) -> torch.Tensor:
        if self._needs_init and x.device.type != "meta":
            self._build_cache(x.device)
        if pos_ids is not None:
            end = int(pos_ids.max().item()) + 1 if pos_ids.numel() > 0 else 1
            if end > self.cos.shape[0]:
                self._build_cache(x.device, seq_len=end)
            cos = self.cos[pos_ids].to(dtype=x.dtype)
            sin = self.sin[pos_ids].to(dtype=x.dtype)
            if cos.ndim == 2:
                cos = cos.unsqueeze(1).unsqueeze(2)
                sin = sin.unsqueeze(1).unsqueeze(2)
            else:
                cos = cos.unsqueeze(1)
                sin = sin.unsqueeze(1)
        else:
            T = x.shape[-2]
            if pos_offset + T > self.cos.shape[0]:
                self._build_cache(x.device, seq_len=pos_offset + T)
            cos = self.cos[pos_offset : pos_offset + T].to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
            sin = self.sin[pos_offset : pos_offset + T].to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
        half = x.shape[-1] // 2
        rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
        return x * cos + rotated * sin


class Attention(nn.Module):
    def __init__(self, cfg: Config, *, local: bool = False, layer_idx: int = 0):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout
        self.window = cfg.sliding_window if local else 0
        self.layer_idx = layer_idx
        self.use_v_res = bool(getattr(cfg, "value_residual", False)) and layer_idx > 0
        self.use_gate = bool(getattr(cfg, "gated_attention", False))

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)
        if self.use_gate:
            self.g_proj = nn.Linear(cfg.d_model, cfg.n_heads, bias=False)

        self.q_norm = RMSNorm(self.head_dim) if cfg.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if cfg.qk_norm else nn.Identity()
        if self.use_v_res:
            self.v_lambda = nn.Parameter(torch.tensor(-2.0))

    def forward(
        self,
        x: torch.Tensor,
        rope: RoPE,
        *,
        pos_offset: int = 0,
        pos_ids: torch.Tensor | None = None,
        global_mask: torch.Tensor | None = None,
        local_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        block_mask=None,
        v0: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.layer_idx == 0:
            v0 = v
        elif self.use_v_res and v0 is not None:
            lam = torch.sigmoid(self.v_lambda).to(dtype=v.dtype)
            v = (1.0 - lam) * v + lam * v0

        q = rope(self.q_norm(q), pos_offset=pos_offset, pos_ids=pos_ids)
        k = rope(self.k_norm(k), pos_offset=pos_offset, pos_ids=pos_ids)

        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        present_kv = (k, v) if use_cache else None

        drop_p = self.dropout if self.training else 0.0
        if block_mask is not None and _HAS_FLEX_ATTENTION and drop_p == 0.0:
            y = _flex_attention(q, k, v, block_mask=block_mask, enable_gqa=(self.n_rep > 1))
        else:
            k_attn, v_attn = k, v
            if self.window and T == 1 and k.shape[2] > self.window:
                k_attn = k[:, :, -self.window :]
                v_attn = v[:, :, -self.window :]
                attn_mask = key_padding_mask[:, None, None, -self.window :] if key_padding_mask is not None else None
                is_causal = False
            elif T == 1 and past_kv is not None:
                attn_mask = key_padding_mask[:, None, None, :] if key_padding_mask is not None else None
                is_causal = False
            else:
                attn_mask = local_mask if self.window else global_mask
                is_causal = attn_mask is None

            if self.n_rep > 1 and _SDPA_HAS_GQA:
                y = F.scaled_dot_product_attention(
                    q, k_attn, v_attn, attn_mask=attn_mask, is_causal=is_causal, dropout_p=drop_p, enable_gqa=True
                )
            else:
                if self.n_rep > 1:
                    k_attn = k_attn.repeat_interleave(self.n_rep, dim=1)
                    v_attn = v_attn.repeat_interleave(self.n_rep, dim=1)
                y = F.scaled_dot_product_attention(
                    q, k_attn, v_attn, attn_mask=attn_mask, is_causal=is_causal, dropout_p=drop_p
                )

        if self.use_gate:
            gate = torch.sigmoid(self.g_proj(x).transpose(1, 2).unsqueeze(-1))
            y = y * gate

        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(y), v0, present_kv


class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class BlockAttnRes(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.key_norm = RMSNorm(dim)
        self.query = nn.Parameter(torch.zeros(dim))

    def forward(self, blocks: list[torch.Tensor], partial: torch.Tensor | None, block_inv_rms: list[torch.Tensor] | None = None) -> torch.Tensor:
        sources = blocks if partial is None else blocks + [partial]
        if len(sources) == 1:
            if self.training and torch.is_grad_enabled():
                return sources[0] + (self.query.sum() + self.key_norm.weight.sum()).to(dtype=sources[0].dtype) * 0.0
            return sources[0]
        dtype = sources[0].dtype
        w = (self.query.float() * self.key_norm.weight.float()).to(dtype=dtype)
        eps = self.key_norm.eps
        logits_list = []
        for idx, s in enumerate(sources):
            if block_inv_rms is not None and idx < len(block_inv_rms):
                inv_rms = block_inv_rms[idx]
            else:
                inv_rms = torch.rsqrt((s * s).mean(dim=-1, dtype=torch.float32) + eps)
            logits_list.append(torch.matmul(s, w).float() * inv_rms)
        alpha = torch.stack(logits_list, dim=-1).softmax(dim=-1).to(dtype=dtype)
        out = alpha[..., 0:1] * sources[0]
        for idx in range(1, len(sources)):
            out = out + alpha[..., idx : idx + 1] * sources[idx]
        return out


class Block(nn.Module):
    def __init__(self, cfg: Config, *, local: bool = False, layer_idx: int = 0):
        super().__init__()
        self.local = local
        self.use_attn_res = int(getattr(cfg, "attn_res_blocks", 0)) > 0
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg, local=local, layer_idx=layer_idx)
        sandwich = bool(getattr(cfg, "sandwich_norm", False))
        self.post_attn_norm = RMSNorm(cfg.d_model) if sandwich else nn.Identity()
        self.mlp_norm = RMSNorm(cfg.d_model)
        self.mlp = MLP(cfg)
        self.post_mlp_norm = RMSNorm(cfg.d_model) if sandwich else nn.Identity()
        self.drop = nn.Dropout(cfg.dropout)
        if self.use_attn_res:
            self.attn_res_a = BlockAttnRes(cfg.d_model)
            self.attn_res_m = BlockAttnRes(cfg.d_model)

    def forward(
        self,
        x: torch.Tensor | None,
        rope: RoPE,
        *,
        pos_offset: int = 0,
        pos_ids: torch.Tensor | None = None,
        global_mask: torch.Tensor | None = None,
        local_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        block_mask=None,
        v0: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        blocks: list[torch.Tensor] | None = None,
        block_inv_rms: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor] | None]:
        if self.use_attn_res and blocks is not None:
            attn_in = self.attn_res_a(blocks, x, block_inv_rms=block_inv_rms)
            attn_out, v0, present_kv = self.attn(
                self.attn_norm(attn_in),
                rope,
                pos_offset=pos_offset,
                pos_ids=pos_ids,
                global_mask=global_mask,
                local_mask=local_mask,
                key_padding_mask=key_padding_mask,
                block_mask=block_mask,
                v0=v0,
                past_kv=past_kv,
                use_cache=use_cache,
            )
            delta_a = self.drop(self.post_attn_norm(attn_out))
            partial = delta_a if x is None else (x + delta_a)
            mlp_in = self.attn_res_m(blocks, partial, block_inv_rms=block_inv_rms)
            partial = partial + self.drop(self.post_mlp_norm(self.mlp(self.mlp_norm(mlp_in))))
            return partial, v0, present_kv
        attn_out, v0, present_kv = self.attn(
            self.attn_norm(x),
            rope,
            pos_offset=pos_offset,
            pos_ids=pos_ids,
            global_mask=global_mask,
            local_mask=local_mask,
            key_padding_mask=key_padding_mask,
            block_mask=block_mask,
            v0=v0,
            past_kv=past_kv,
            use_cache=use_cache,
        )
        x = x + self.drop(self.post_attn_norm(attn_out))
        x = x + self.drop(self.post_mlp_norm(self.mlp(self.mlp_norm(x))))
        return x, v0, present_kv


class MTPHead(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.h_norm = RMSNorm(cfg.d_model)
        self.e_norm = RMSNorm(cfg.d_model)
        self.proj = nn.Linear(cfg.d_model * 2, cfg.d_model, bias=False)
        self.mlp_norm = RMSNorm(cfg.d_model)
        self.mlp = MLP(cfg)
        sandwich = bool(getattr(cfg, "sandwich_norm", False))
        self.post_mlp_norm = RMSNorm(cfg.d_model) if sandwich else nn.Identity()

    def forward(self, hidden: torch.Tensor, next_emb: torch.Tensor) -> torch.Tensor:
        x = self.proj(torch.cat((self.h_norm(hidden), self.e_norm(next_emb)), dim=-1))
        return x + self.post_mlp_norm(self.mlp(self.mlp_norm(x)))


class Model(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError(f"d_model ({cfg.d_model}) must be divisible by n_heads ({cfg.n_heads})")
        if cfg.n_heads % cfg.n_kv_heads != 0:
            raise ValueError(f"n_heads ({cfg.n_heads}) must be divisible by n_kv_heads ({cfg.n_kv_heads})")
        self.cfg = cfg
        head_dim = cfg.d_model // cfg.n_heads
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embed_drop = nn.Dropout(cfg.dropout)
        local_pattern = cfg.sliding_window > 0 and cfg.global_attention_every > 1
        self.rope_global = RoPE(head_dim, cfg.max_seq_len, theta=cfg.rope_theta)
        local_theta = float(getattr(cfg, "rope_local_theta", cfg.rope_theta))
        self.rope_local = (
            RoPE(head_dim, cfg.max_seq_len, theta=local_theta)
            if local_pattern and local_theta != cfg.rope_theta
            else self.rope_global
        )
        self.layers = nn.ModuleList([
            Block(
                cfg,
                local=local_pattern and ((i + 1) % cfg.global_attention_every != 0) and (i != cfg.n_layers - 1),
                layer_idx=i,
            )
            for i in range(cfg.n_layers)
        ])
        self.grad_checkpointing = bool(getattr(cfg, "grad_checkpointing", False))
        self.attn_res_blocks = max(0, int(getattr(cfg, "attn_res_blocks", 0)))
        self.final_attn_res = BlockAttnRes(cfg.d_model) if self.attn_res_blocks > 0 else None
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.mtp = MTPHead(cfg) if bool(getattr(cfg, "use_mtp", False)) else None

        self._init_weights()
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
        residual_std = 0.02 / math.sqrt(2 * self.cfg.n_layers)
        for name, param in self.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                nn.init.normal_(param, mean=0.0, std=residual_std)

    def _project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(self.norm(hidden))
        cap = self.cfg.logit_softcap
        if cap > 0:
            logits = (torch.tanh(logits.float() / cap) * cap).to(logits.dtype)
        return logits

    def forward(
        self,
        input_ids: torch.Tensor,
        pos_offset: int | None = None,
        *,
        pos_ids: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None,
        use_cache: bool = False,
        eos_token_id: int | None = None,
        block_masks: tuple | None = None,
        return_mtp: bool = False,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple:
        past_len = past_key_values[0][0].shape[2] if past_key_values else 0
        if pos_offset is None:
            pos_offset = past_len
        T = input_ids.shape[1]
        if pos_ids is None and pos_offset + T > self.cfg.max_seq_len:
            raise ValueError(
                f"sequence end {pos_offset + T} exceeds max_seq_len {self.cfg.max_seq_len}"
            )
        emb = self.tok_emb(input_ids)
        x = self.embed_drop(emb)

        kv_len = past_len + T
        global_mask = None
        local_mask = None
        global_bm = block_masks[0] if block_masks is not None else None
        local_bm = block_masks[1] if block_masks is not None else None
        has_local = self.cfg.sliding_window > 0 and self.cfg.global_attention_every > 1
        if T > 1 and block_masks is None:
            if key_padding_mask is not None and not bool(key_padding_mask.all().item()):
                q_pos = torch.arange(past_len, kv_len, device=x.device)
                k_pos = torch.arange(kv_len, device=x.device)
                causal = k_pos[None, :] <= q_pos[:, None]
                k_valid = key_padding_mask[:, None, None, :]
                q_valid = key_padding_mask[:, past_len:kv_len]
                diag = k_pos[None, :] == q_pos[:, None]
                safe_self = (~q_valid[:, None, :, None]) & diag[None, None, :, :]
                global_mask = (causal[None, None, :, :] & k_valid) | safe_self
                if has_local:
                    win = k_pos[None, :] >= q_pos[:, None] - (self.cfg.sliding_window - 1)
                    local_mask = (causal[None, None, :, :] & win[None, None, :, :] & k_valid) | safe_self
            elif past_len > 0:
                q_pos = torch.arange(past_len, kv_len, device=x.device)
                k_pos = torch.arange(kv_len, device=x.device)
                global_mask = k_pos[None, :] <= q_pos[:, None]
                if has_local:
                    local_mask = global_mask & (k_pos[None, :] >= q_pos[:, None] - (self.cfg.sliding_window - 1))
            elif eos_token_id is not None and (input_ids[:, :-1] == eos_token_id).any():
                pos = torch.arange(T, device=x.device)
                causal = pos[None, :] <= pos[:, None]
                doc_ids = F.pad((input_ids[:, :-1] == eos_token_id).cumsum(dim=1), (1, 0))
                same_doc = (doc_ids[:, :, None] == doc_ids[:, None, :]).unsqueeze(1)
                global_mask = causal.unsqueeze(0).unsqueeze(0) & same_doc
                if has_local:
                    win = pos[None, :] >= pos[:, None] - (self.cfg.sliding_window - 1)
                    local_mask = (causal & win).unsqueeze(0).unsqueeze(0) & same_doc
            elif has_local and T > self.cfg.sliding_window:
                pos = torch.arange(T, device=x.device)
                local_mask = (pos[None, :] <= pos[:, None]) & (
                    pos[None, :] >= pos[:, None] - (self.cfg.sliding_window - 1)
                )

        use_ckpt = self.grad_checkpointing and self.training and not use_cache and past_key_values is None
        v0 = None
        present_key_values = [] if use_cache else None
        if self.attn_res_blocks > 0:
            block_size = max(1, math.ceil(self.cfg.n_layers / self.attn_res_blocks))
            ar_eps = self.final_attn_res.key_norm.eps
            blocks = [x]
            block_inv_rms = [torch.rsqrt((x * x).mean(dim=-1, dtype=torch.float32) + ar_eps)]
            partial = None
            for i, layer in enumerate(self.layers):
                rope = self.rope_local if layer.local else self.rope_global
                layer_past = past_key_values[i] if past_key_values is not None else None
                layer_bm = local_bm if layer.local else global_bm
                if use_ckpt:
                    if partial is None:
                        def _run_first(v0_in, *blk_t, lyr=layer, rp=rope, gm=global_mask, lm=local_mask, kpm=key_padding_mask, bm=layer_bm):
                            po, vo, _ = lyr(None, rp, pos_offset=pos_offset, pos_ids=pos_ids, global_mask=gm, local_mask=lm, key_padding_mask=kpm, block_mask=bm, v0=v0_in, past_kv=None, use_cache=False, blocks=list(blk_t), block_inv_rms=None)
                            return po, vo
                        partial, v0 = grad_checkpoint(_run_first, v0, *blocks, use_reentrant=False)
                    else:
                        def _run_next(p_in, v0_in, *blk_t, lyr=layer, rp=rope, gm=global_mask, lm=local_mask, kpm=key_padding_mask, bm=layer_bm):
                            po, vo, _ = lyr(p_in, rp, pos_offset=pos_offset, pos_ids=pos_ids, global_mask=gm, local_mask=lm, key_padding_mask=kpm, block_mask=bm, v0=v0_in, past_kv=None, use_cache=False, blocks=list(blk_t), block_inv_rms=None)
                            return po, vo
                        partial, v0 = grad_checkpoint(_run_next, partial, v0, *blocks, use_reentrant=False)
                    present_kv = None
                else:
                    partial, v0, present_kv = layer(
                        partial,
                        rope,
                        pos_offset=pos_offset,
                        pos_ids=pos_ids,
                        global_mask=global_mask,
                        local_mask=local_mask,
                        key_padding_mask=key_padding_mask,
                        block_mask=layer_bm,
                        v0=v0,
                        past_kv=layer_past,
                        use_cache=use_cache,
                        blocks=blocks,
                        block_inv_rms=block_inv_rms,
                    )
                if use_cache:
                    present_key_values.append(present_kv)
                if (i + 1) % block_size == 0 and (i + 1) < self.cfg.n_layers:
                    blocks.append(partial)
                    block_inv_rms.append(torch.rsqrt((partial * partial).mean(dim=-1, dtype=torch.float32) + ar_eps))
                    partial = None
            x = self.final_attn_res(blocks, partial, block_inv_rms=None if use_ckpt else block_inv_rms)
        else:
            for i, layer in enumerate(self.layers):
                rope = self.rope_local if layer.local else self.rope_global
                layer_past = past_key_values[i] if past_key_values is not None else None
                layer_bm = local_bm if layer.local else global_bm
                if use_ckpt:
                    def _run_std(x_in, v0_in, lyr=layer, rp=rope, gm=global_mask, lm=local_mask, kpm=key_padding_mask, bm=layer_bm):
                        xo, vo, _ = lyr(x_in, rp, pos_offset=pos_offset, pos_ids=pos_ids, global_mask=gm, local_mask=lm, key_padding_mask=kpm, block_mask=bm, v0=v0_in, past_kv=None, use_cache=False)
                        return xo, vo
                    x, v0 = grad_checkpoint(_run_std, x, v0, use_reentrant=False)
                    present_kv = None
                else:
                    x, v0, present_kv = layer(
                        x,
                        rope,
                        pos_offset=pos_offset,
                        pos_ids=pos_ids,
                        global_mask=global_mask,
                        local_mask=local_mask,
                        key_padding_mask=key_padding_mask,
                        block_mask=layer_bm,
                        v0=v0,
                        past_kv=layer_past,
                        use_cache=use_cache,
                    )
                if use_cache:
                    present_key_values.append(present_kv)

        if return_hidden:
            if return_mtp and self.mtp is not None and T > 1:
                mtp_hidden = self.mtp(x[:, :-1, :], emb[:, 1:, :])
                return x, mtp_hidden
            return x

        logits = self._project_logits(x)
        if return_mtp and self.mtp is not None and T > 1:
            mtp_hidden = self.mtp(x[:, :-1, :], emb[:, 1:, :])
            mtp_logits = self._project_logits(mtp_hidden)
            return logits, mtp_logits
        if use_cache:
            return logits, present_key_values
        return logits
