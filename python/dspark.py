import os
import torch
import torch.nn.functional as F
import loopt4_ext
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from safetensors import safe_open
from .config import Inkling2MiniConfig


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype) * weight


def _quantize_int8(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    N, K = w.shape
    w_q = torch.empty((N, K), device=w.device, dtype=torch.int8)
    scales = torch.empty((N,), device=w.device, dtype=torch.float32)
    for i in range(0, N, 8192):
        j = min(i + 8192, N)
        sub = w[i:j].float()
        sc = sub.abs().amax(dim=-1).clamp(min=1e-8) / 127.0
        w_q[i:j] = torch.round(sub / sc.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
        scales[i:j] = sc
    return w_q, scales


def _lin_w8(x: torch.Tensor, w_pair: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    w_q, w_s = w_pair
    if x.size(0) <= 12:
        return loopt4_ext.w8a16_linear(x, w_q, w_s)
    return F.linear(x, w_q.to(torch.float16) * w_s.to(torch.float16).unsqueeze(1))


def _build_cos_sin_cache(max_pos: int, head_dim: int, theta: float, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos().contiguous(), freqs.sin().contiguous()


def _apply_neox_rope(x: torch.Tensor, positions: torch.Tensor, cos_cache: torch.Tensor, sin_cache: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    cos = cos_cache[positions].unsqueeze(1)
    sin = sin_cache[positions].unsqueeze(1)
    x1 = x[..., :half].float()
    x2 = x[..., half:].float()
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


@dataclass
class DraftLayerWeights:
    is_local: bool
    input_ln: torch.Tensor
    post_attn_ln: torch.Tensor
    dflare_norm: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    k_norm_ctx: torch.Tensor
    w_qkv: Tuple[torch.Tensor, torch.Tensor]
    w_kv_ctx: Tuple[torch.Tensor, torch.Tensor]
    w_o: Tuple[torch.Tensor, torch.Tensor]
    w_gu: Tuple[torch.Tensor, torch.Tensor]
    w_dn: Tuple[torch.Tensor, torch.Tensor]


class Inkling2DSparkDrafter:
    def __init__(
        self,
        checkpoint_dir: str,
        cfg: Inkling2MiniConfig,
        target_weights: Dict,
        max_seq_len: Optional[int] = None,
        draft_slice_start: int = 1,
    ):
        self.cfg = cfg
        self.dev = target_weights["io_dev"]
        self.eps = cfg.rms_norm_eps
        self.block_size = cfg.mtp_block_size
        self.rank = cfg.mtp_markov_rank
        self.hidden_size = cfg.hidden_size
        self.draft_slice_start = draft_slice_start
        self.max_seq_len = max_seq_len or (cfg.max_global_seq_len + 16)
        self.local_layers = {0, 2}

        self.embed_tokens = target_weights["embed_tokens"]
        self.embed_norm = target_weights["embed_norm"]
        self.lm_head = target_weights["lm_head"]

        self.cos_cache, self.sin_cache = _build_cos_sin_cache(
            self.max_seq_len + 16, cfg.head_dim, 1000000.0, self.dev
        )

        mtp_path = os.path.join(checkpoint_dir, "mtp.safetensors")
        with safe_open(mtp_path, framework="pt", device="cpu") as f:
            def get_t(key: str, dtype: torch.dtype = torch.float16) -> torch.Tensor:
                return f.get_tensor(key).to(device=self.dev, dtype=dtype).contiguous()

            self.fuse_alpha = torch.softmax(get_t("fuse_weight", torch.float32), dim=-1).contiguous()
            self.mask_embed = get_t("mask_embed", torch.float16)
            self.final_norm = get_t("norm.weight", torch.float16)

            self.layers: List[DraftLayerWeights] = []
            for i in range(cfg.mtp_num_layers):
                p = f"layers.{i}."
                w_qkv = _quantize_int8(torch.cat([
                    get_t(p + "self_attn.q_proj.weight"),
                    get_t(p + "self_attn.k_proj.weight"),
                    get_t(p + "self_attn.v_proj.weight"),
                ], dim=0))
                w_kv_ctx = _quantize_int8(torch.cat([
                    get_t(p + "self_attn.k_proj_ctx.weight"),
                    get_t(p + "self_attn.v_proj_ctx.weight"),
                ], dim=0))
                w_o  = _quantize_int8(get_t(p + "self_attn.o_proj.weight"))
                w_gu = _quantize_int8(torch.cat([
                    get_t(p + "mlp.gate_proj.weight"),
                    get_t(p + "mlp.up_proj.weight"),
                ], dim=0))
                w_dn = _quantize_int8(get_t(p + "mlp.down_proj.weight"))
                self.layers.append(DraftLayerWeights(
                    is_local=(i in self.local_layers),
                    input_ln=get_t(p + "input_layernorm.weight"),
                    post_attn_ln=get_t(p + "post_attention_layernorm.weight"),
                    dflare_norm=get_t(p + "dflare_norm.weight"),
                    q_norm=get_t(p + "self_attn.q_norm.weight"),
                    k_norm=get_t(p + "self_attn.k_norm.weight"),
                    k_norm_ctx=get_t(p + "self_attn.k_norm_ctx.weight"),
                    w_qkv=w_qkv, w_kv_ctx=w_kv_ctx, w_o=w_o, w_gu=w_gu, w_dn=w_dn,
                ))

            self.mh_dflare_norm = get_t("markov_head.dflare_norm.weight", torch.float16)
            self.markov_w1 = get_t("markov_head.markov_w1.weight", torch.float16)
            rnn_w = get_t("markov_head.rnn_proj.weight", torch.float32)
            self.rnn_w_state_prev = rnn_w[:, : 2 * self.rank].contiguous()
            self.rnn_w_ctx = rnn_w[:, 2 * self.rank :].contiguous()
            self.rnn_bias = get_t("markov_head.rnn_proj.bias", torch.float32)

            hidden_out_w = f.get_tensor("markov_head.hidden_out.weight").to(device=self.dev, dtype=torch.float64)
            hidden_out_b = f.get_tensor("markov_head.hidden_out.bias").to(device=self.dev, dtype=torch.float64)

        self._fold_markov_head_w8(checkpoint_dir, hidden_out_w, hidden_out_b)
        del hidden_out_w, hidden_out_b
        torch.cuda.empty_cache()

        self.k_caches = [
            torch.zeros((self.max_seq_len, 8, 128), device=self.dev, dtype=torch.float16)
            for _ in range(cfg.mtp_num_layers)
        ]
        self.v_caches = [
            torch.zeros((self.max_seq_len, 8, 128), device=self.dev, dtype=torch.float16)
            for _ in range(cfg.mtp_num_layers)
        ]
        self._markov_graphs: Dict[int, Tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._block_x_buf = self.mask_embed.unsqueeze(0).expand(self.block_size, -1).contiguous().clone()
        # Fully graphed draft step: keyed by (num_draft, context bucket L, ctx_feats buffer)
        self._step_graphs: Dict[tuple, tuple] = {}
        self._graph_pool = None
        self._ar = torch.arange(self.max_seq_len + 16, device=self.dev, dtype=torch.long)
        self._blk_ok = torch.ones((self.block_size,), device=self.dev, dtype=torch.bool)
        self._ctl_host = torch.zeros((3,), dtype=torch.long).pin_memory()

    @torch.inference_mode()
    def _fold_markov_head_w8(self, checkpoint_dir: str, proj_f64: torch.Tensor, bias_f64: torch.Tensor):
        V = self.cfg.usable_vocab_size
        self.fold_w_q = torch.empty((V, self.rank), device=self.dev, dtype=torch.int8)
        self.fold_w_s = torch.empty((V,), device=self.dev, dtype=torch.float32)
        self.fold_bias = torch.empty((V,), device=self.dev, dtype=torch.float16)

        st_path = os.path.join(checkpoint_dir, "model-00001-of-00001.safetensors")
        if not os.path.exists(st_path):
            st_path = os.path.join(checkpoint_dir, "model.safetensors")

        with safe_open(st_path, framework="pt", device="cpu") as f:
            unembed = f.get_slice("model.llm.unembed.weight")
            for start in range(0, V, 4096):
                end = min(start + 4096, V)
                head = unembed[start:end].to(device=self.dev, dtype=torch.float64)
                fw = (head @ proj_f64).float()
                sc = fw.abs().amax(dim=-1).clamp(min=1e-8) / 127.0
                self.fold_w_q[start:end].copy_(torch.round(fw / sc.unsqueeze(1)).clamp(-127, 127).to(torch.int8))
                self.fold_w_s[start:end].copy_(sc)
                self.fold_bias[start:end].copy_((head @ bias_f64).to(torch.float16))

    def reset_cache(self):
        for kc, vc in zip(self.k_caches, self.v_caches):
            kc.zero_()
            vc.zero_()

    def _mix_rmsnorm(self, features: torch.Tensor, row: int, norm_w: torch.Tensor) -> torch.Tensor:
        alpha = self.fuse_alpha[row]
        mixed = torch.einsum("tnd,n->td", features.float(), alpha)
        inv = torch.rsqrt(mixed.square().mean(-1, keepdim=True) + self.eps)
        return (mixed * inv).to(torch.float16) * norm_w

    @torch.inference_mode()
    def store_context_kv(self, features: torch.Tensor, positions: torch.Tensor):
        T = features.shape[0]
        if T == 0:
            return
        with torch.cuda.device(self.dev):
            for i, lw in enumerate(self.layers):
                ctx = self._mix_rmsnorm(features, i, lw.dflare_norm)
                kv = _lin_w8(ctx, lw.w_kv_ctx)
                k, v = kv.split([1024, 1024], dim=-1)
                k = _rms_norm(k.view(T, 8, 128), lw.k_norm_ctx, self.eps)
                k = _apply_neox_rope(k, positions, self.cos_cache, self.sin_cache)
                self.k_caches[i][positions] = k
                self.v_caches[i][positions] = v.view(T, 8, 128)

    def _run_markov_eager(
        self, hidden_d: torch.Tensor, last_feat: torch.Tensor, anchor_t: torch.Tensor, out_buf: torch.Tensor
    ):
        num_draft = hidden_d.size(0)
        if isinstance(self.lm_head, tuple):
            base_logits = loopt4_ext.w8a16_linear(hidden_d, self.lm_head[0], self.lm_head[1])
        else:
            base_logits = F.linear(hidden_d, self.lm_head)
        base_logits.add_(self.fold_bias.unsqueeze(0))

        f_rnn = self._mix_rmsnorm(last_feat, -1, self.mh_dflare_norm)
        ctx_in = torch.cat([hidden_d.float(), f_rnn.float().expand(num_draft, -1)], dim=-1)
        ctx = F.linear(ctx_in, self.rnn_w_ctx, self.rnn_bias)

        state = torch.zeros((1, self.rank), device=self.dev, dtype=torch.float32)
        prev_t = anchor_t

        for step_i in range(num_draft):
            w1_prev = self.markov_w1[prev_t].float()  # [1, 256]
            raw = ctx[step_i : step_i + 1] + F.linear(torch.cat([state, w1_prev], dim=-1), self.rnn_w_state_prev)
            g_raw, c_raw, o_raw = raw.chunk(3, dim=-1)

            gate = torch.sigmoid(g_raw)
            state = gate * state + (1.0 - gate) * torch.tanh(c_raw)
            latent = torch.tanh(o_raw).to(torch.float16)

            prev_t = loopt4_ext.w8a16_add_argmax(latent, self.fold_w_q, self.fold_w_s, base_logits[step_i])
            out_buf[step_i : step_i + 1].copy_(prev_t)

    def _capture_markov_graph(self, num_draft: int):
        with torch.cuda.device(self.dev):
            s_hid = torch.zeros((num_draft, self.hidden_size), device=self.dev, dtype=torch.float16)
            s_feat = torch.zeros((1, 4, self.hidden_size), device=self.dev, dtype=torch.float32)
            s_anc = torch.zeros((1,), device=self.dev, dtype=torch.long)
            s_out = torch.empty((num_draft,), device=self.dev, dtype=torch.long)

            side = torch.cuda.Stream(device=self.dev)
            side.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(side):
                for _ in range(3):
                    self._run_markov_eager(s_hid, s_feat, s_anc, s_out)
            torch.cuda.current_stream(self.dev).wait_stream(side)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=side):
                self._run_markov_eager(s_hid, s_feat, s_anc, s_out)
            torch.cuda.current_stream(self.dev).wait_stream(side)
            self._markov_graphs[num_draft] = (g, s_hid, s_feat, s_anc, s_out)

    _BUCKET = 256

    def _bucket(self, cur_pos: int) -> int:
        return min(self.max_seq_len, -(-cur_pos // self._BUCKET) * self._BUCKET)

    def _draft_core(self, s_ctl: torch.Tensor, s_feat: torch.Tensor, ctx: Optional[torch.Tensor],
                    num_draft: int, L: int, out_buf: torch.Tensor):
        """Graph-safe draft step. All shapes static; scalars live on device in s_ctl = [anchor, cur_pos, n_commit]."""
        B = self.block_size
        anchor_t, cur_pos_t = s_ctl[0:1], s_ctl[1:2]
        if ctx is not None:
            # Store all M rows at cur_pos-n_commit..: rows past n_commit land at >= cur_pos, are masked
            # below, and get overwritten by the next commit before any step can read them.
            n_c = s_ctl[2:3]
            self.store_context_kv(ctx, cur_pos_t - n_c + self._ar[: ctx.size(0)])
            last_feat = ctx.index_select(0, n_c - 1)
        else:
            last_feat = s_feat

        positions = cur_pos_t + self._ar[:B]
        ar = self._ar[:L]
        valid_g = ar < cur_pos_t
        valid_l = valid_g & (ar >= cur_pos_t - self.cfg.window_size)
        mask_g = torch.cat([valid_g, self._blk_ok]).view(1, 1, 1, L + B)
        mask_l = torch.cat([valid_l, self._blk_ok]).view(1, 1, 1, L + B)

        x = self._block_x_buf.clone()
        raw_a = self.embed_tokens[anchor_t].float()
        inv_a = torch.rsqrt(raw_a.square().mean(-1, keepdim=True) + self.eps)
        x[0:1] = (raw_a * inv_a * self.embed_norm).to(torch.float16)

        residual = None
        for i, lw in enumerate(self.layers):
            if residual is None:
                residual = x
                h = _rms_norm(x, lw.input_ln, self.eps)
            else:
                residual = residual + x
                h = _rms_norm(residual, lw.input_ln, self.eps)

            qkv = _lin_w8(h, lw.w_qkv)
            q, k, v = qkv.split([3072, 1024, 1024], dim=-1)
            q = _apply_neox_rope(_rms_norm(q.view(B, 24, 128), lw.q_norm, self.eps), positions, self.cos_cache, self.sin_cache)
            k = _apply_neox_rope(_rms_norm(k.view(B, 8, 128), lw.k_norm, self.eps), positions, self.cos_cache, self.sin_cache)
            v = v.view(B, 8, 128)

            k_all = torch.cat([self.k_caches[i][:L], k], dim=0)
            v_all = torch.cat([self.v_caches[i][:L], v], dim=0)
            k_rep = k_all.unsqueeze(2).expand(-1, 8, 3, 128).reshape(-1, 24, 128).transpose(0, 1).unsqueeze(0)
            v_rep = v_all.unsqueeze(2).expand(-1, 8, 3, 128).reshape(-1, 24, 128).transpose(0, 1).unsqueeze(0)
            attn_out = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0), k_rep, v_rep, attn_mask=mask_l if lw.is_local else mask_g)
            attn_out = attn_out.squeeze(0).transpose(0, 1).contiguous().view(B, 3072)

            residual = residual + _lin_w8(attn_out, lw.w_o)
            h_mlp = _rms_norm(residual, lw.post_attn_ln, self.eps)
            gu = _lin_w8(h_mlp, lw.w_gu)
            g_m, u_m = gu.chunk(2, dim=-1)
            act = (F.silu(g_m.float()) * u_m.float()).to(torch.float16)
            x = _lin_w8(act, lw.w_dn)

        hidden_block = _rms_norm(residual + x, self.final_norm, self.eps)
        s0 = self.draft_slice_start
        self._run_markov_eager(hidden_block[s0 : s0 + num_draft], last_feat, anchor_t, out_buf)

    def _get_step_graph(self, num_draft: int, L: int, ctx: Optional[torch.Tensor]):
        key = (num_draft, L, None if ctx is None else (ctx.data_ptr(), ctx.size(0)))
        ent = self._step_graphs.get(key)
        if ent is not None:
            return ent
        with torch.cuda.device(self.dev):
            m = 0 if ctx is None else ctx.size(0)
            s_ctl = torch.zeros((3,), device=self.dev, dtype=torch.long)
            s_feat = torch.zeros((1, 4, self.hidden_size), device=self.dev, dtype=torch.float32)
            s_out = torch.empty((num_draft,), device=self.dev, dtype=torch.long)
            # Warmup at the cache tail: its throwaway KV writes hit slots that real commits overwrite before use.
            s_ctl[1] = self.max_seq_len - m - 1
            s_ctl[2] = 1
            if self._graph_pool is None:
                self._graph_pool = torch.cuda.graph_pool_handle()
            side = torch.cuda.Stream(device=self.dev)
            side.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(side):
                for _ in range(2):
                    self._draft_core(s_ctl, s_feat, ctx, num_draft, L, s_out)
            torch.cuda.current_stream(self.dev).wait_stream(side)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._graph_pool, stream=side):
                self._draft_core(s_ctl, s_feat, ctx, num_draft, L, s_out)
            torch.cuda.current_stream(self.dev).wait_stream(side)
        ent = (g, s_ctl, s_feat, s_out)
        self._step_graphs[key] = ent
        return ent

    def warm_step_graphs(self, num_draft: int, ctx_feats: Optional[torch.Tensor], pos_lo: int, pos_hi: int):
        """Capture every context bucket a generation over [pos_lo, pos_hi] can hit (keeps capture out of timed loops)."""
        hi = self._bucket(min(pos_hi, self.max_seq_len - 1))
        for L in range(self._bucket(pos_lo), hi + 1, self._BUCKET):
            self._get_step_graph(num_draft, min(L, self.max_seq_len), ctx_feats)

    @torch.inference_mode()
    def draft_block(
        self, anchor_tok: int, cur_pos: int, last_committed_feat: Optional[torch.Tensor], num_draft: int = 7,
        ctx_feats: Optional[torch.Tensor] = None, n_commit: int = 1,
    ) -> List[int]:
        """One CUDA-Graph replay per step. With ctx_feats (a static [M, 4, D] buffer, e.g. the TP=2 verify aux),
        its first n_commit rows are stored as context KV at cur_pos-n_commit.. inside the same graph and
        row n_commit-1 is used as last_committed_feat."""
        m = 0 if ctx_feats is None else ctx_feats.size(0)
        assert cur_pos + m < self.max_seq_len, "draft context exceeds drafter KV cache"
        with torch.cuda.device(self.dev):
            g, s_ctl, s_feat, s_out = self._get_step_graph(num_draft, self._bucket(cur_pos), ctx_feats)
            self._ctl_host[0] = anchor_tok
            self._ctl_host[1] = cur_pos
            self._ctl_host[2] = n_commit
            s_ctl.copy_(self._ctl_host, non_blocking=True)  # pinned buffer is free again: last call ended in a sync
            if ctx_feats is None:
                s_feat.copy_(last_committed_feat)
            g.replay()
            return s_out.tolist()
