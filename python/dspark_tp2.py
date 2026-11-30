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


def _quantize_int8_gpu(w_cpu: torch.Tensor, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    w = w_cpu.to(device=dev, dtype=torch.float16).contiguous()
    N, K = w.shape
    w_q = torch.empty((N, K), device=dev, dtype=torch.int8)
    scales = torch.empty((N,), device=dev, dtype=torch.float32)
    for i in range(0, N, 8192):
        j = min(i + 8192, N)
        sub = w[i:j].float()
        sc = sub.abs().amax(dim=-1).clamp(min=1e-8) / 127.0
        w_q[i:j] = torch.round(sub / sc.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
        scales[i:j] = sc
    del w
    return w_q, scales


def _lin_w8(x: torch.Tensor, w_pair: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    w_q, w_s = w_pair
    if x.size(0) <= 12:
        return loopt4_ext.w8a16_linear(x, w_q, w_s)
    return F.linear(x, loopt4_ext.dequant_w8_fp16(w_q, w_s))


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
class DraftTP2LayerWeights:
    is_local: bool
    input_ln: torch.Tensor
    post_attn_ln: torch.Tensor
    dflare_norm: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    k_norm_ctx: torch.Tensor
    w_qkv: Tuple[torch.Tensor, torch.Tensor]     # [1536+512+512, 2304]
    w_kv_ctx: Tuple[torch.Tensor, torch.Tensor]  # [512+512, 2304]
    w_o: Tuple[torch.Tensor, torch.Tensor]       # [2304, 1536]
    w_gu: Tuple[torch.Tensor, torch.Tensor]      # [I_half*2, 2304]
    w_dn: Tuple[torch.Tensor, torch.Tensor]      # [2304, I_half]


class Inkling2DSparkTP2Drafter:
    """Full TP=2 Sharded DSpark Drafter across cuda:0 and cuda:1 (DFlare + LM Head + Markov + KV)."""
    def __init__(
        self,
        checkpoint_dir: str,
        cfg: Inkling2MiniConfig,
        tp_weights: Dict,
        streams: Optional[List[torch.cuda.Stream]] = None,
        max_seq_len: Optional[int] = None,
        draft_slice_start: int = 1,
    ):
        assert torch.cuda.device_count() >= 2, "TP=2 DSpark requires 2 GPUs"
        loopt4_ext.enable_p2p_access(0, 1)

        self.cfg = cfg
        self.devs = [torch.device("cuda:0"), torch.device("cuda:1")]
        self.dev = self.devs[1]
        self.streams = streams if streams is not None else [torch.cuda.Stream(device=0), torch.cuda.Stream(device=1)]
        self.eps = cfg.rms_norm_eps
        self.block_size = cfg.mtp_block_size
        self.rank = cfg.mtp_markov_rank
        self.hidden_size = cfg.hidden_size
        self.draft_slice_start = draft_slice_start
        # global layer: absolute positions, v2 attention needs a multiple of 1024 slots; local layers: ring
        self.max_seq_len = -(-(max_seq_len or (cfg.max_global_seq_len + 16)) // 1024) * 1024
        self.RING = 2 * cfg.window_size  # power of 2 >= window + block + commit rows
        self.local_layers = {0, 2}
        self.vocab_split = tp_weights["vocab_split"]  # 100032

        self.ranks_target = tp_weights["ranks"]
        self.embed_tokens = [self.ranks_target[r]["embed_tokens"] for r in range(2)]
        self.embed_norm   = [self.ranks_target[r]["embed_norm"] for r in range(2)]
        self.lm_head      = [self.ranks_target[r]["lm_head"] for r in range(2)]  # sharded!

        self.cos_cache, self.sin_cache = [], []
        for r in range(2):
            c, s = _build_cos_sin_cache(self.max_seq_len + 16, cfg.head_dim, 1000000.0, self.devs[r])
            self.cos_cache.append(c)
            self.sin_cache.append(s)

        self.fuse_alpha, self.mask_embed, self.final_norm = [], [], []
        self.mh_dflare_norm, self.markov_w1 = [], []
        self.rnn_w_state_prev, self.rnn_w_ctx, self.rnn_bias = [], [], []
        self.layers: List[List[DraftTP2LayerWeights]] = [[], []]

        mtp_path = os.path.join(checkpoint_dir, "mtp.safetensors")
        with safe_open(mtp_path, framework="pt", device="cpu") as f:
            fa_cpu = torch.softmax(f.get_tensor("fuse_weight").float(), dim=-1).contiguous()
            me_cpu = f.get_tensor("mask_embed").half().contiguous()
            fn_cpu = f.get_tensor("norm.weight").half().contiguous()
            mhd_cpu = f.get_tensor("markov_head.dflare_norm.weight").half().contiguous()
            mw1_cpu = f.get_tensor("markov_head.markov_w1.weight").half().contiguous()
            rnn_w_cpu = f.get_tensor("markov_head.rnn_proj.weight").float().contiguous()
            rnn_b_cpu = f.get_tensor("markov_head.rnn_proj.bias").float().contiguous()
            hidden_out_w_cpu = f.get_tensor("markov_head.hidden_out.weight").to(torch.float64)
            hidden_out_b_cpu = f.get_tensor("markov_head.hidden_out.bias").to(torch.float64)

            for r in range(2):
                dev = self.devs[r]
                self.fuse_alpha.append(fa_cpu.to(dev))
                self.mask_embed.append(me_cpu.to(dev))
                self.final_norm.append(fn_cpu.to(dev))
                self.mh_dflare_norm.append(mhd_cpu.to(dev))
                self.markov_w1.append(mw1_cpu.to(dev))
                self.rnn_w_state_prev.append(rnn_w_cpu[:, : 2 * self.rank].contiguous().to(dev))
                self.rnn_w_ctx.append(rnn_w_cpu[:, 2 * self.rank :].contiguous().to(dev))
                self.rnn_bias.append(rnn_b_cpu.to(dev))

            for i in range(cfg.mtp_num_layers):
                p = f"layers.{i}."
                in_ln = f.get_tensor(p + "input_layernorm.weight").half()
                pa_ln = f.get_tensor(p + "post_attention_layernorm.weight").half()
                df_ln = f.get_tensor(p + "dflare_norm.weight").half()
                qn = f.get_tensor(p + "self_attn.q_norm.weight").half()
                kn = f.get_tensor(p + "self_attn.k_norm.weight").half()
                knc = f.get_tensor(p + "self_attn.k_norm_ctx.weight").half()

                wq = f.get_tensor(p + "self_attn.q_proj.weight")       # [3072, 2304]
                wk = f.get_tensor(p + "self_attn.k_proj.weight")       # [1024, 2304]
                wv = f.get_tensor(p + "self_attn.v_proj.weight")       # [1024, 2304]
                wkc = f.get_tensor(p + "self_attn.k_proj_ctx.weight")  # [1024, 2304]
                wvc = f.get_tensor(p + "self_attn.v_proj_ctx.weight")  # [1024, 2304]
                wo = f.get_tensor(p + "self_attn.o_proj.weight")       # [2304, 3072]
                wg = f.get_tensor(p + "mlp.gate_proj.weight")          # [I_mtp, 2304]
                wu = f.get_tensor(p + "mlp.up_proj.weight")            # [I_mtp, 2304]
                wd = f.get_tensor(p + "mlp.down_proj.weight")          # [2304, I_mtp]
                I_half = wg.shape[0] // 2

                for r in range(2):
                    dev = self.devs[r]
                    q0, q1 = r * 1536, (r + 1) * 1536
                    k0, k1 = r * 512,  (r + 1) * 512
                    i0, i1 = r * I_half, (r + 1) * I_half
                    self.layers[r].append(DraftTP2LayerWeights(
                        is_local=(i in self.local_layers),
                        input_ln=in_ln.to(dev).contiguous(),
                        post_attn_ln=pa_ln.to(dev).contiguous(),
                        dflare_norm=df_ln.to(dev).contiguous(),
                        q_norm=qn.to(dev).contiguous(),
                        k_norm=kn.to(dev).contiguous(),
                        k_norm_ctx=knc.to(dev).contiguous(),
                        w_qkv=_quantize_int8_gpu(torch.cat([wq[q0:q1], wk[k0:k1], wv[k0:k1]], dim=0), dev),
                        w_kv_ctx=_quantize_int8_gpu(torch.cat([wkc[k0:k1], wvc[k0:k1]], dim=0), dev),
                        w_o=_quantize_int8_gpu(wo[:, q0:q1], dev),
                        w_gu=_quantize_int8_gpu(torch.cat([wg[i0:i1], wu[i0:i1]], dim=0), dev),
                        w_dn=_quantize_int8_gpu(wd[:, i0:i1], dev),
                    ))

        self._fold_markov_head_tp2(checkpoint_dir, hidden_out_w_cpu, hidden_out_b_cpu)
        del hidden_out_w_cpu, hidden_out_b_cpu
        torch.cuda.empty_cache()

        # Sharded KV caches: 4 KV heads per GPU instead of 8!
        # local layers: fp16 rings; the global layer: int8 packed rows like the target's global cache (v3 attention)
        def _kv_alloc(i, r):
            if i in self.local_layers:
                return torch.zeros((self.RING, 4, 128), device=self.devs[r], dtype=torch.float16)
            return torch.zeros((self.max_seq_len, 4 * 132), device=self.devs[r], dtype=torch.int8)
        self.k_caches = [[_kv_alloc(i, r) for i in range(cfg.mtp_num_layers)] for r in range(2)]
        self.v_caches = [[_kv_alloc(i, r) for i in range(cfg.mtp_num_layers)] for r in range(2)]

        # Dedicated double-buffered P2P AllReduce staging & flags for DFlare (independent of target engine)
        D = cfg.hidden_size
        self._p2p_stage = [
            [torch.zeros((self.block_size * D,), device=self.devs[r], dtype=torch.float16) for _ in range(2)]
            for r in range(2)
        ]
        self._p2p_flag = [torch.zeros((1,), device=self.devs[r], dtype=torch.int32) for r in range(2)]
        self._p2p_seq  = [torch.zeros((1,), device=self.devs[r], dtype=torch.int32) for r in range(2)]
        self._p2p_to   = [torch.zeros((1,), device=self.devs[r], dtype=torch.int32) for r in range(2)]

        self._block_x_buf = [
            self.mask_embed[r].unsqueeze(0).expand(self.block_size, -1).contiguous().clone()
            for r in range(2)
        ]

        # Argmax exchange for the sharded Markov head (own flags: lockstep with nothing else)
        self._xg_stage = [torch.zeros((4,), device=self.devs[r], dtype=torch.int32) for r in range(2)]
        self._xg_flag  = [torch.zeros((1,), device=self.devs[r], dtype=torch.int32) for r in range(2)]
        self._xg_seq   = [torch.zeros((1,), device=self.devs[r], dtype=torch.int32) for r in range(2)]
        self._xg_to    = [torch.zeros((1,), device=self.devs[r], dtype=torch.int32) for r in range(2)]

        # Dual-GPU draft-step graphs keyed by (num_draft, ctx buffers)
        self._graphs: Dict[tuple, tuple] = {}
        self._pools = [None, None]
        self._side = [torch.cuda.Stream(device=self.devs[r]) for r in range(2)]  # one capture stream per GPU
        self._ar = [torch.arange(self.max_seq_len + 16, device=self.devs[r], dtype=torch.long) for r in range(2)]
        self._ctl_host = [torch.zeros((3,), dtype=torch.long).pin_memory() for _ in range(2)]
        self._compat_ctx = [torch.zeros((1, 4, D), device=self.devs[r], dtype=torch.float32) for r in range(2)]


    @torch.inference_mode()
    def _fold_markov_head_tp2(self, checkpoint_dir: str, proj_cpu: torch.Tensor, bias_cpu: torch.Tensor):
        V = self.cfg.usable_vocab_size
        V0 = self.vocab_split
        splits = [(0, V0), (V0, V)]
        self.fold_w_q, self.fold_w_s, self.fold_bias = [], [], []

        st_path = os.path.join(checkpoint_dir, "model-00001-of-00001.safetensors")
        if not os.path.exists(st_path):
            st_path = os.path.join(checkpoint_dir, "model.safetensors")

        with safe_open(st_path, framework="pt", device="cpu") as f:
            unembed = f.get_slice("model.llm.unembed.weight")
            for r, (vs, ve) in enumerate(splits):
                dev = self.devs[r]
                Vr = ve - vs
                proj_r = proj_cpu.to(dev)
                bias_r = bias_cpu.to(dev)
                fq = torch.empty((Vr, self.rank), device=dev, dtype=torch.int8)
                fs = torch.empty((Vr,), device=dev, dtype=torch.float32)
                fb = torch.empty((Vr,), device=dev, dtype=torch.float16)
                for off in range(0, Vr, 4096):
                    end = min(off + 4096, Vr)
                    head = unembed[vs + off : vs + end].to(device=dev, dtype=torch.float64)
                    fw = (head @ proj_r).float()
                    sc = fw.abs().amax(dim=-1).clamp(min=1e-8) / 127.0
                    fq[off:end].copy_(torch.round(fw / sc.unsqueeze(1)).clamp(-127, 127).to(torch.int8))
                    fs[off:end].copy_(sc)
                    fb[off:end].copy_((head @ bias_r).to(torch.float16))
                self.fold_w_q.append(fq)
                self.fold_w_s.append(fs)
                self.fold_bias.append(fb)


    def reset_cache(self):
        for r in range(2):
            with torch.cuda.device(self.devs[r]):
                for kc, vc in zip(self.k_caches[r], self.v_caches[r]):
                    kc.zero_()
                    vc.zero_()
                torch.cuda.synchronize(self.devs[r])  # later stores/graphs run on other streams

    def _allreduce(self, r: int, tensor: torch.Tensor, slot: int):
        peer = 1 - r
        N = tensor.numel()
        loopt4_ext.p2p_allreduce_fp16(
            tensor,
            self._p2p_stage[peer][slot][:N],
            self._p2p_stage[r][slot][:N],
            self._p2p_flag[peer],
            self._p2p_flag[r],
            self._p2p_seq[r],
            self._p2p_to[r],
        )

    def _mix_rmsnorm(self, r: int, features: torch.Tensor, row: int, norm_w: torch.Tensor) -> torch.Tensor:
        mixed = torch.einsum("tnd,n->td", features.float(), self.fuse_alpha[r][row])
        inv = torch.rsqrt(mixed.square().mean(-1, keepdim=True) + self.eps)
        return (mixed * inv).to(torch.float16) * norm_w

    def _slots(self, i: int, positions: torch.Tensor) -> torch.Tensor:
        return positions & (self.RING - 1) if i in self.local_layers else positions

    @staticmethod
    def _put(cache: torch.Tensor, sl: torch.Tensor, x: torch.Tensor):
        """Write K or V rows [T, 4, 128] at slots sl. int8 cache: packed [4*128 int8 | 4 fp32 scales] per slot,
        symmetric absmax per (token, head) as in the target's cache-write kernel."""
        if cache.dtype != torch.int8:
            cache[sl] = x
            return
        T = x.size(0)
        xf = x.float().view(T, 4, 128)
        a = xf.abs().amax(-1, keepdim=True)
        q = torch.round(xf * (127.0 / a.clamp_min(1e-30))).clamp(-127, 127).to(torch.int8)
        cache[sl] = torch.cat([q.view(T, 512), (a.view(T, 4) / 127.0).view(torch.int8)], 1)

    def _store_rank(self, r: int, feats: torch.Tensor, positions: torch.Tensor):
        T = feats.shape[0]
        for i, lw in enumerate(self.layers[r]):
            ctx = self._mix_rmsnorm(r, feats, i, lw.dflare_norm)
            kv = _lin_w8(ctx, lw.w_kv_ctx)
            k, v = kv.split([512, 512], dim=-1)
            k = _rms_norm(k.view(T, 4, 128), lw.k_norm_ctx, self.eps)
            k = _apply_neox_rope(k, positions, self.cos_cache[r], self.sin_cache[r])
            sl = self._slots(i, positions)
            self._put(self.k_caches[r][i], sl, k)
            self._put(self.v_caches[r][i], sl, v.view(T, 4, 128))

    @torch.inference_mode()
    def store_context_kv(self, features: torch.Tensor, positions: torch.Tensor):
        """Eager store (prefill). features/positions live on GPU 1."""
        if features.shape[0] == 0:
            return
        torch.cuda.synchronize(self.devs[1])
        for r in range(2):
            with torch.cuda.device(self.devs[r]), torch.cuda.stream(self.streams[r]):
                # copy on streams[r]: a default-stream copy raced the kernels below (garbage rope indices past 256 tokens)
                self._store_rank(r, features.to(self.devs[r]), positions.to(self.devs[r]))
        self.streams[0].synchronize()
        self.streams[1].synchronize()

    def _argmax_xchg(self, r: int, val: torch.Tensor, idx: torch.Tensor, out: torch.Tensor):
        peer = 1 - r
        loopt4_ext.p2p_argmax_exchange(
            val, idx, 0 if r == 0 else self.vocab_split,
            self._xg_stage[peer], self._xg_stage[r],
            self._xg_flag[peer], self._xg_flag[r], self._xg_seq[r], self._xg_to[r], out,
        )

    def _draft_core(self, r: int, s_ctl: torch.Tensor, ctx: torch.Tensor, num_draft: int, out: torch.Tensor, conf: Optional[torch.Tensor] = None):
        """Graph-safe rank-r draft step. s_ctl = [anchor, cur_pos, n_commit] on device; ctx = local [M, 4, D].
        Both ranks hold identical replicated activations; only partial sums cross GPUs."""
        B = self.block_size
        anchor_t, cur_pos_t, n_c = s_ctl[0:1], s_ctl[1:2], s_ctl[2:3]
        # Store all M rows at cur_pos-n_commit..: rows past n_commit land at >= cur_pos, are masked below,
        # and are overwritten by the next commit before any step can read them.
        self._store_rank(r, ctx, cur_pos_t - n_c + self._ar[r][: ctx.size(0)])
        last_feat = ctx.index_select(0, n_c - 1)

        positions = cur_pos_t + self._ar[r][:B]
        # every block row attends at the block's last position: context < cur_pos plus the whole block (both ways)
        p_last = (cur_pos_t + (B - 1)).to(torch.int32)

        x = self._block_x_buf[r].clone()
        raw_a = self.embed_tokens[r][anchor_t].float()
        inv_a = torch.rsqrt(raw_a.square().mean(-1, keepdim=True) + self.eps)
        x[0:1] = (raw_a * inv_a * self.embed_norm[r]).to(torch.float16)

        resid = None
        for i, lw in enumerate(self.layers[r]):
            resid = x if resid is None else resid + x
            h = _rms_norm(resid, lw.input_ln, self.eps)
            qkv = _lin_w8(h, lw.w_qkv)
            q, k, v = qkv.split([1536, 512, 512], dim=-1)
            q = _apply_neox_rope(_rms_norm(q.view(B, 12, 128), lw.q_norm, self.eps), positions, self.cos_cache[r], self.sin_cache[r])
            k = _apply_neox_rope(_rms_norm(k.view(B, 4, 128), lw.k_norm, self.eps), positions, self.cos_cache[r], self.sin_cache[r])
            v = v.view(B, 4, 128)

            # block K/V go in the cache at cur_pos..: slots >= cur_pos are scratch, the next commit overwrites them
            sl = self._slots(i, positions)
            self._put(self.k_caches[r][i], sl, k)
            self._put(self.v_caches[r][i], sl, v)
            # window + B: a local layer sees the 1024 context keys before the block, plus the block
            attn_out = loopt4_ext.attn_v2_shared_pos(q, self.k_caches[r][i], self.v_caches[r][i], p_last,
                                                     i in self.local_layers, self.cfg.window_size + B).view(B, 1536)

            o = _lin_w8(attn_out, lw.w_o)
            self._allreduce(r, o, 0)
            resid = resid + o
            h_mlp = _rms_norm(resid, lw.post_attn_ln, self.eps)
            gu = _lin_w8(h_mlp, lw.w_gu)
            g_m, u_m = gu.chunk(2, dim=-1)
            act = (F.silu(g_m.float()) * u_m.float()).to(torch.float16)
            x = _lin_w8(act, lw.w_dn)
            self._allreduce(r, x, 1)

        s0 = self.draft_slice_start
        hidden_d = _rms_norm(resid + x, self.final_norm[r], self.eps)[s0 : s0 + num_draft].contiguous()
        base = loopt4_ext.w8a16_linear(hidden_d, self.lm_head[r][0], self.lm_head[r][1])  # local vocab shard
        base.add_(self.fold_bias[r].unsqueeze(0))
        f_rnn = self._mix_rmsnorm(r, last_feat, -1, self.mh_dflare_norm[r])
        ctx_in = torch.cat([hidden_d.float(), f_rnn.float().expand(num_draft, -1)], dim=-1)
        ctx_m = F.linear(ctx_in, self.rnn_w_ctx[r], self.rnn_bias[r])

        state = torch.zeros((1, self.rank), device=self.devs[r], dtype=torch.float32)
        prev_t = anchor_t
        for step_i in range(num_draft):
            w1_prev = self.markov_w1[r][prev_t].float()
            raw = ctx_m[step_i : step_i + 1] + F.linear(torch.cat([state, w1_prev], dim=-1), self.rnn_w_state_prev[r])
            g_raw, c_raw, o_raw = raw.chunk(3, dim=-1)
            gate = torch.sigmoid(g_raw)
            state = gate * state + (1.0 - gate) * torch.tanh(c_raw)
            latent = torch.tanh(o_raw).to(torch.float16)
            if conf is None:
                val, idx = loopt4_ext.w8a16_add_max(latent, self.fold_w_q[r], self.fold_w_s[r], base[step_i])
            else:
                logits_s = loopt4_ext.w8a16_linear(latent, self.fold_w_q[r], self.fold_w_s[r]).squeeze(0).float()
                logits_s.add_(base[step_i].float())
                sc = float(getattr(self.cfg, 'logit_softcap', 0.0) or 0.0)
                if sc > 0.0:
                    logits_s = sc * torch.tanh(logits_s / sc)
                val, idx = logits_s.max(dim=-1, keepdim=True)
                conf[step_i, 0] = val[0]
                conf[step_i, 1] = torch.logsumexp(logits_s, dim=-1)
            self._argmax_xchg(r, val, idx, out[step_i : step_i + 1])
            prev_t = out[step_i : step_i + 1]

    def _check_p2p(self, what: str):
        bad = [t.item() for t in (*self._p2p_to, *self._xg_to)]
        assert not any(bad), f"DSpark TP=2 P2P timed out during {what} (flags {bad})"

    def _get_graph(self, num_draft: int, ctx_r: List[torch.Tensor], with_conf: bool = False):
        m = ctx_r[0].size(0)
        key = (num_draft, m, ctx_r[0].data_ptr(), ctx_r[1].data_ptr(), bool(with_conf))
        ent = self._graphs.get(key)
        if ent is not None:
            return ent
        s_ctl, s_out, s_conf, side = [], [], [], []
        for r in range(2):
            with torch.cuda.device(self.devs[r]):
                c = torch.zeros((3,), device=self.devs[r], dtype=torch.long)
                # Warmup at the cache tail: its throwaway KV writes hit slots real commits overwrite before use.
                # shortcut: in the local rings these tail writes land on slots ~2030-2047, which hold live context
                # if a graph is first captured past ~2k tokens (draft quality only, not output); capture earlier if it matters
                c[1] = self.max_seq_len - m - self.block_size - 1
                c[2] = 1
                s_ctl.append(c)
                s_out.append(torch.empty((num_draft,), device=self.devs[r], dtype=torch.long))
                s_conf.append(torch.empty((num_draft, 2), device=self.devs[r], dtype=torch.float32) if with_conf else None)
                st = self._side[r]
                st.wait_stream(torch.cuda.current_stream(self.devs[r]))
                side.append(st)
                if self._pools[r] is None:
                    self._pools[r] = torch.cuda.graph_pool_handle()
        # Eager warmup enqueues rank 0's whole step before rank 1's. Pass 1 may stall past the P2P timeout on
        # first-time allocations while rank 0 spins; seq counters still advance in lockstep, so we clear the
        # timeout flags and require pass 2 (allocator now warm) to be clean.
        for attempt in range(3):
            for r in range(2):
                with torch.cuda.device(self.devs[r]), torch.cuda.stream(side[r]):
                    self._draft_core(r, s_ctl[r], ctx_r[r], num_draft, s_out[r], s_conf[r])
            side[0].synchronize()
            side[1].synchronize()
            if attempt == 0:
                for t in (*self._p2p_to, *self._xg_to):
                    t.zero_()
                torch.cuda.synchronize(self.devs[0]); torch.cuda.synchronize(self.devs[1])
        self._check_p2p("graph warmup")
        graphs = []
        for r in range(2):
            with torch.cuda.device(self.devs[r]):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self._pools[r], stream=side[r]):
                    self._draft_core(r, s_ctl[r], ctx_r[r], num_draft, s_out[r], s_conf[r])
                graphs.append(g)
        ent = (graphs, s_ctl, s_out, s_conf) if with_conf else (graphs, s_ctl, s_out)
        self._graphs[key] = ent
        return ent

    def warm_step_graphs(self, num_draft: int, ctx_r: List[torch.Tensor], pos_lo: int, pos_hi: int, with_conf: bool = False):
        """Capture the step graph before a timed loop (pos_lo/pos_hi kept for callers)."""
        self._get_graph(num_draft, ctx_r, with_conf=with_conf)  # one graph per (num_draft, ctx buffers): attention no longer depends on L

    def launch(self, anchor_tok: int, cur_pos: int, num_draft: int, n_commit: int,
               ctx_r: List[torch.Tensor], streams: List[torch.cuda.Stream]) -> List[torch.Tensor]:
        """Enqueue one draft step on both GPUs (no host sync). Stores ctx_r[r][:n_commit] as context KV at
        cur_pos-n_commit.., returns per-rank device tensors [num_draft] of identical draft tokens.
        The caller must sync `streams` before reusing them or calling launch again."""
        assert cur_pos + max(ctx_r[0].size(0), self.block_size) < self.max_seq_len, "draft context exceeds drafter KV cache"
        graphs, s_ctl, s_out = self._get_graph(num_draft, ctx_r)
        for r in range(2):
            h = self._ctl_host[r]
            h[0], h[1], h[2] = anchor_tok, cur_pos, n_commit
            with torch.cuda.device(self.devs[r]), torch.cuda.stream(streams[r]):
                s_ctl[r].copy_(h, non_blocking=True)
                graphs[r].replay()
        return s_out


    def launch_with_conf(self, anchor_tok: int, cur_pos: int, num_draft: int, n_commit: int,
                         ctx_r: List[torch.Tensor], streams: List[torch.cuda.Stream]) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Like launch(), plus per-rank [num_draft, 2] float32 (local_max_logit, local_logsumexp) for --draft-min-p."""
        assert cur_pos + max(ctx_r[0].size(0), self.block_size) < self.max_seq_len, "draft context exceeds drafter KV cache"
        graphs, s_ctl, s_out, s_conf = self._get_graph(num_draft, ctx_r, with_conf=True)
        for r in range(2):
            h = self._ctl_host[r]
            h[0], h[1], h[2] = anchor_tok, cur_pos, n_commit
            with torch.cuda.device(self.devs[r]), torch.cuda.stream(streams[r]):
                s_ctl[r].copy_(h, non_blocking=True)
                graphs[r].replay()
        return s_out, s_conf

    @torch.inference_mode()
    def draft_block(
        self, anchor_tok: int, cur_pos: int, last_committed_feat: torch.Tensor, num_draft: int = 7, **_,
    ) -> List[int]:
        """Standalone API (tests): re-stores last_committed_feat at cur_pos-1, then drafts."""
        for r in range(2):
            self._compat_ctx[r].copy_(last_committed_feat.to(self.devs[r]).view(1, 4, -1))
        torch.cuda.synchronize(self.devs[0])
        torch.cuda.synchronize(self.devs[1])
        out = self.launch(anchor_tok, cur_pos, num_draft, 1, self._compat_ctx, self.streams)
        self.streams[0].synchronize()
        self.streams[1].synchronize()
        return out[1].tolist()
