import time
import torch
import torch.nn.functional as F
import loopt4_ext
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from .config import Inkling2MiniConfig
from .loader import LayerWeights


@dataclass
class VisitState:
    is_swa: bool
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_sconv_state: torch.Tensor     # zero-copy view into per-GPU slab [1024, 3]
    v_sconv_state: torch.Tensor     # [1024, 3]
    attn_sconv_state: torch.Tensor  # [D, 3]
    mlp_sconv_state: torch.Tensor   # [D, 3]
    hist_k: torch.Tensor            # [max_spec_m, 1024] view
    hist_v: torch.Tensor            # [max_spec_m, 1024] view
    hist_attn: torch.Tensor         # [max_spec_m, D] view
    hist_mlp: torch.Tensor          # [max_spec_m, D] view


def _quantize_rowwise_int8(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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


def _lin(x: torch.Tensor, w_fp16, w_q, w_s) -> torch.Tensor:
    if w_q is not None:
        if x.size(0) <= 12:
            return loopt4_ext.w8a16_linear(x, w_q, w_s)
        return F.linear(x, w_q.to(torch.float16) * w_s.to(torch.float16).unsqueeze(1))
    return F.linear(x, w_fp16)


def _rms_norm_fp16(x_f32: torch.Tensor, w_f16: torch.Tensor, eps: float) -> torch.Tensor:
    inv = torch.rsqrt(x_f32.square().mean(-1, keepdim=True) + eps)
    return (x_f32 * inv).to(torch.float16) * w_f16


class LoopT4Engine:
    def __init__(
        self,
        cfg: Inkling2MiniConfig,
        weights: Dict,
        num_gpus: int = 2,
        quantize_dense: bool = True,
        use_cuda_graph: bool = True,
        max_spec_m: int = 8,
    ):
        self.cfg = cfg
        self.weights = weights
        self.num_gpus = min(num_gpus, torch.cuda.device_count())
        self.dev_core = torch.device("cuda:0")
        self.dev_io   = torch.device("cuda:1" if self.num_gpus >= 2 else "cuda:0")
        self.use_cuda_graph = bool(use_cuda_graph and hasattr(loopt4_ext, "hybrid_gqa_attn_pos_buf"))
        self.max_spec_m = max_spec_m

        use_int8 = bool(quantize_dense and hasattr(loopt4_ext, "w8a16_linear"))
        for lw in weights["layers"].values():
            if lw.ctrl_gf is not None and not hasattr(lw, "ctrl_gf_t"):
                lw.ctrl_gf_t = lw.ctrl_gf.transpose(1, 2).contiguous()
                lw.ctrl_gf = None
            if not hasattr(lw, "w_rs"):
                lw.w_rs = torch.cat([lw.w_r, lw.w_sink.to(torch.float16)], dim=0).contiguous()
            if not hasattr(lw, "w_qg_q"):
                w_qg = torch.cat([lw.w_q, lw.w_gate], dim=0).contiguous()
                lw.w_q = lw.w_gate = None
                if use_int8:
                    lw.w_qg_q, lw.w_qg_s = _quantize_rowwise_int8(w_qg)
                    lw.w_k_q,  lw.w_k_s  = _quantize_rowwise_int8(lw.w_k)
                    lw.w_v_q,  lw.w_v_s  = _quantize_rowwise_int8(lw.w_v)
                    lw.w_o_q,  lw.w_o_s  = _quantize_rowwise_int8(lw.w_o)
                    lw.w_qg = lw.w_k = lw.w_v = lw.w_o = None
                else:
                    lw.w_qg = w_qg
                    lw.w_qg_q = lw.w_qg_s = lw.w_k_q = lw.w_k_s = None
                    lw.w_v_q = lw.w_v_s = lw.w_o_q = lw.w_o_s = None
        if use_int8 and not isinstance(weights["lm_head"], tuple):
            weights["lm_head"] = _quantize_rowwise_int8(weights["lm_head"])
        torch.cuda.empty_cache()

        self.schedule: List[Tuple[int, int, int]] = []
        v = 0
        for l in range(0, cfg.core_start):
            self.schedule.append((v, l, 0)); v += 1
        self.core_visit_start = v
        for p in range(cfg.num_passes):
            for l in range(cfg.core_start, cfg.core_end):
                self.schedule.append((v, l, p)); v += 1
        self.core_visit_end = v
        for l in range(cfg.core_end, cfg.num_hidden_layers):
            self.schedule.append((v, l, 0)); v += 1

        # Allocate ONE contiguous sconv state/snap/hist slab per GPU -> O(1) snapshot & rollback!
        D = cfg.hidden_size
        C_TOT = 1024 + 1024 + D + D  # 6656
        visits_by_dev: Dict[torch.device, List[Tuple[int, int]]] = {}
        for visit_id, l, _ in self.schedule:
            dev = torch.device(cfg.layer_device(l, self.num_gpus))
            visits_by_dev.setdefault(dev, []).append((visit_id, l))

        self._conv_slabs: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.states: Dict[int, VisitState] = {}
        for dev, vlist in visits_by_dev.items():
            n_v = len(vlist)
            slab_state = torch.zeros((n_v, C_TOT, 3), device=dev, dtype=torch.float32)
            slab_snap  = torch.zeros((n_v, C_TOT, 3), device=dev, dtype=torch.float32)
            slab_hist  = torch.zeros((n_v, max_spec_m, C_TOT), device=dev, dtype=torch.float16)
            self._conv_slabs[dev] = (slab_state, slab_snap, slab_hist)
            for idx, (visit_id, l) in enumerate(vlist):
                is_swa = (l not in cfg.global_layer_ids)
                slots = cfg.window_size if is_swa else cfg.max_global_seq_len
                self.states[visit_id] = VisitState(
                    is_swa=is_swa,
                    k_cache=torch.zeros(slots, 8, 128, device=dev, dtype=torch.float16),
                    v_cache=torch.zeros(slots, 8, 128, device=dev, dtype=torch.float16),
                    k_sconv_state=slab_state[idx, 0:1024, :],
                    v_sconv_state=slab_state[idx, 1024:2048, :],
                    attn_sconv_state=slab_state[idx, 2048:2048+D, :],
                    mlp_sconv_state=slab_state[idx, 2048+D:C_TOT, :],
                    hist_k=slab_hist[idx, :, 0:1024],
                    hist_v=slab_hist[idx, :, 1024:2048],
                    hist_attn=slab_hist[idx, :, 2048:2048+D],
                    hist_mlp=slab_hist[idx, :, 2048+D:C_TOT],
                )

        self.pos = 0
        self._io_stacks: Dict[int, torch.Tensor] = {}
        self._core_stacks: Dict[int, torch.Tensor] = {}
        self._core_outs: Dict[int, torch.Tensor] = {}
        self._core_graphs: Dict[int, Tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._io_graphs: Dict[int, Tuple] = {}
        self._ev_io_to_core = torch.cuda.Event()
        self._ev_core_to_io = torch.cuda.Event()

    def reset_cache(self):
        self.pos = 0
        for dev, (slab_state, _, _) in self._conv_slabs.items():
            with torch.cuda.device(dev):
                slab_state.zero_()
        for st in self.states.values():
            st.k_cache.zero_()
            st.v_cache.zero_()

    def snapshot_all_conv(self):
        for dev, (slab_state, slab_snap, _) in self._conv_slabs.items():
            with torch.cuda.device(dev):
                slab_snap.copy_(slab_state)

    def rollback_all_conv(self, n_commit: int):
        for dev, (slab_state, slab_snap, slab_hist) in self._conv_slabs.items():
            with torch.cuda.device(dev):
                if n_commit >= 3:
                    slab_state.copy_(slab_hist[:, n_commit - 3 : n_commit, :].transpose(1, 2))
                elif n_commit == 2:
                    slab_state[:, :, 0].copy_(slab_snap[:, :, 2])
                    slab_state[:, :, 1:3].copy_(slab_hist[:, :2, :].transpose(1, 2))
                elif n_commit == 1:
                    slab_state[:, :, 0:2].copy_(slab_snap[:, :, 1:3])
                    slab_state[:, :, 2].copy_(slab_hist[:, 0, :])
                else:
                    slab_state.copy_(slab_snap)

    def _get_stack(self, cache_dict: Dict[int, torch.Tensor], M: int, dev: torch.device, slots: int = 6) -> torch.Tensor:
        buf = cache_dict.get(M)
        if buf is None:
            buf = torch.empty((slots, M, self.cfg.hidden_size), device=dev, dtype=torch.float32)
            cache_dict[M] = buf
        return buf

    def _blend_streams(
        self, lw: LayerWeights, streams: slice, dest: torch.Tensor, msg: torch.Tensor, norm_w: torch.Tensor
    ) -> torch.Tensor:
        return loopt4_ext.fused_controller_blend(
            dest, msg, lw.ctrl_down[streams], lw.ctrl_gf_t[streams], norm_w, self.cfg.rms_norm_eps
        )

    def _run_layer(
        self, l: int, st: VisitState, stack: torch.Tensor, num_blocks: int,
        inputs: Optional[torch.Tensor], bank: Optional[torch.Tensor],
        next_query: Optional[torch.Tensor], next_norm: Optional[torch.Tensor],
        start_pos_int: Optional[int], pos_buf: Optional[torch.Tensor], arange_m: torch.Tensor,
    ) -> Tuple[int, Optional[torch.Tensor]]:
        lw = self.weights["layers"][l]
        cfg = self.cfg
        M = stack.size(1)
        rec_hist = (1 < M <= self.max_spec_m)

        messages = None
        if bank is not None:
            msg_q = self.weights["message_queries"][l - cfg.core_start]
            messages = loopt4_ext.attn_res_fp32(bank, msg_q, None, cfg.rms_norm_eps)
            attn_inputs = self._blend_streams(lw, slice(0, 3), inputs, messages[:3], lw.attn_norm)
            x_q, x_k, x_v = attn_inputs[0], attn_inputs[1], attn_inputs[2]
        elif inputs is None:
            x_q = _rms_norm_fp16(stack[0], lw.attn_norm, cfg.rms_norm_eps)
            x_k = x_v = x_q
        else:
            if lw.is_global:
                x_q, x_k, x_v = inputs[0], inputs[1], inputs[2]
            else:
                x_q = x_k = x_v = inputs[0]

        qg = _lin(x_q, lw.w_qg, lw.w_qg_q, lw.w_qg_s)
        q_raw, g_raw = qg.split([3072, 3072], dim=-1)
        q = q_raw.contiguous().view(M, 24, 128)
        g = g_raw.contiguous().view(M, 24, 128)

        k_raw = _lin(x_k, lw.w_k, lw.w_k_q, lw.w_k_s)
        v_raw = _lin(x_v, lw.w_v, lw.w_v_q, lw.w_v_s)
        if rec_hist:
            st.hist_k[:M].copy_(k_raw)
            st.hist_v[:M].copy_(v_raw)

        if lw.is_global:
            k_dyn = F.linear(x_k.float(), lw.k_sconv_wproj).view(M, 8, 4).contiguous()
            v_dyn = F.linear(x_v.float(), lw.v_sconv_wproj).view(M, 8, 4).contiguous()
            k = loopt4_ext.dynamic_short_conv4(k_raw, lw.k_sconv_static, k_dyn, st.k_sconv_state).view(M, 8, 128)
            v = loopt4_ext.dynamic_short_conv4(v_raw, lw.v_sconv_static, v_dyn, st.v_sconv_state).view(M, 8, 128)
        else:
            k = loopt4_ext.static_short_conv4(k_raw, lw.k_sconv_w, st.k_sconv_state, False).view(M, 8, 128)
            v = loopt4_ext.static_short_conv4(v_raw, lw.v_sconv_w, st.v_sconv_state, False).view(M, 8, 128)

        rs = F.linear(x_q, lw.w_rs)
        r_clipped = loopt4_ext.rel_l2_clip_scale(
            rs[:, :384], lw.rel_l2_scale,
            0 if start_pos_int is None else start_pos_int, pos_buf,
            lw.is_global, cfg.rel_l2_clip_threshold, cfg.log_scaling_n_floor, cfg.log_scaling_alpha,
        )
        rel_logits = torch.matmul(r_clipped, lw.rel_proj).contiguous()
        attn_sink = rs[:, 384:].float().contiguous()

        if pos_buf is not None:
            attn_out = loopt4_ext.hybrid_gqa_attn_pos_buf(
                q, lw.q_l2_scale, k, v, g, st.k_cache, st.v_cache, rel_logits, attn_sink,
                pos_buf, st.is_swa, cfg.window_size, cfg.qk_l2_clip_threshold,
                cfg.rms_norm_eps, cfg.log_scaling_n_floor, cfg.log_scaling_alpha,
            )
        else:
            attn_out = loopt4_ext.hybrid_gqa_attn(
                q, lw.q_l2_scale, k, v, g, st.k_cache, st.v_cache, rel_logits, attn_sink,
                start_pos_int, st.is_swa, cfg.window_size, cfg.qk_l2_clip_threshold,
                cfg.rms_norm_eps, cfg.log_scaling_n_floor, cfg.log_scaling_alpha,
            )

        attn_proj = _lin(attn_out.view(M, -1), lw.w_o, lw.w_o_q, lw.w_o_s)
        if rec_hist:
            st.hist_attn[:M].copy_(attn_proj)
        attn_sconv_out = loopt4_ext.static_short_conv4(attn_proj, lw.attn_sconv_w, st.attn_sconv_state, True)

        first = (l % cfg.block_size_attnres == 0)
        if first:
            num_blocks += 1
            stack[num_blocks].copy_(attn_sconv_out)
        else:
            stack[num_blocks].add_(attn_sconv_out)

        mlp_q = self.weights["mlp_queries"][l]
        if messages is not None:
            mlp_dest = loopt4_ext.attn_res_fp32(stack[:num_blocks + 1], mlp_q, None, cfg.rms_norm_eps)
            x_mlp = self._blend_streams(lw, slice(3, 4), mlp_dest, messages[3:4], lw.mlp_norm)[0]
        else:
            x_mlp = loopt4_ext.attn_res_fp32(stack[:num_blocks + 1], mlp_q, lw.mlp_norm, cfg.rms_norm_eps)[0]

        router_logits = F.linear(x_mlp.float(), lw.router_w)
        topk_ids, topk_w = loopt4_ext.moe_router_top8(router_logits, lw.router_bias, cfg.route_scale)

        if lw.is_nvfp4:
            moe_out = loopt4_ext.nvfp4_moe_forward(
                x_mlp, lw.w_gate_up, lw.s_gate_up, lw.outer_gu,
                lw.w_down, lw.s_down, lw.outer_down,
                topk_ids, topk_w, cfg.mlp_gate_softcap, cfg.mlp_up_softcap,
            )
        else:
            moe_out = loopt4_ext.mxfp8_moe_forward(
                x_mlp, lw.w_gate_up, lw.s_gate_up,
                lw.w_down, lw.s_down,
                topk_ids, topk_w, cfg.mlp_gate_softcap, cfg.mlp_up_softcap,
            )

        if rec_hist:
            st.hist_mlp[:M].copy_(moe_out)
        mlp_sconv_out = loopt4_ext.static_short_conv4(moe_out, lw.mlp_sconv_w, st.mlp_sconv_state, True)
        stack[num_blocks].add_(mlp_sconv_out)

        next_inputs = None
        if next_query is not None:
            next_inputs = loopt4_ext.attn_res_fp32(stack[:num_blocks + 1], next_query, next_norm, cfg.rms_norm_eps)
        return num_blocks, next_inputs

    def _run_core_eager(
        self, prelude_stack: torch.Tensor, start_pos_int: Optional[int], pos_buf: Optional[torch.Tensor]
    ) -> torch.Tensor:
        cfg = self.cfg
        M = prelude_stack.size(1)
        stack = self._get_stack(self._core_stacks, M, self.dev_core, slots=6)
        core_out = self._get_stack(self._core_outs, M, self.dev_core, slots=4)
        arange_m = torch.arange(M, device=self.dev_core, dtype=torch.int32)

        stack[:2].copy_(prelude_stack)
        prelude_partial = stack[1].clone()
        num_blocks = 1

        q5 = self.weights["attn_queries"][cfg.core_start - 1]
        prelude_dests = loopt4_ext.attn_res_fp32(stack[:2], q5, None, cfg.rms_norm_eps)
        inputs = _rms_norm_fp16(prelude_dests, self.weights["layers"][cfg.core_start].attn_norm, cfg.rms_norm_eps)

        bank = None
        for visit_id in range(self.core_visit_start, self.core_visit_end):
            _, l, pass_idx = self.schedule[visit_id]
            looped = (pass_idx > 0)

            if l == cfg.core_start and looped:
                bank = stack[2:4].clone()
                num_blocks = 1
                stack[1].copy_(prelude_partial)
                inputs = prelude_dests

            if visit_id == 23:
                core_out[2].copy_(stack[num_blocks])
            elif visit_id == 41:
                core_out[3].copy_(stack[num_blocks])

            if visit_id + 1 < self.core_visit_end:
                _, next_l, next_p = self.schedule[visit_id + 1]
                if next_l == cfg.core_start:
                    next_q, next_n = None, None
                else:
                    next_q = self.weights["attn_queries"][next_l - 1]
                    next_n = None if next_p > 0 else self.weights["layers"][next_l].attn_norm
            else:
                next_q, next_n = None, None

            num_blocks, inputs = self._run_layer(
                l, self.states[visit_id], stack, num_blocks, inputs,
                bank if looped else None, next_q, next_n,
                start_pos_int, pos_buf, arange_m,
            )

        core_out[0].copy_(stack[2])
        core_out[1].copy_(stack[3])
        return core_out

    def _capture_core_graph(self, M: int):
        with torch.cuda.device(self.dev_core):
            D = self.cfg.hidden_size
            s_in  = torch.zeros((2, M, D), device=self.dev_core, dtype=torch.float32)
            s_pos = torch.zeros((1,), device=self.dev_core, dtype=torch.int32)

            slab_state, slab_snap, _ = self._conv_slabs[self.dev_core]
            slab_snap.copy_(slab_state)
            saved_kv = []
            for vid in range(self.core_visit_start, self.core_visit_end):
                st = self.states[vid]
                saved_kv.append((st.k_cache[:M].clone(), st.v_cache[:M].clone()))

            side_stream = torch.cuda.Stream(device=self.dev_core)
            side_stream.wait_stream(torch.cuda.current_stream(self.dev_core))
            with torch.cuda.stream(side_stream):
                for _ in range(3):
                    _ = self._run_core_eager(s_in, None, s_pos)
            torch.cuda.current_stream(self.dev_core).wait_stream(side_stream)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side_stream):
                s_out = self._run_core_eager(s_in, None, s_pos)
            torch.cuda.current_stream(self.dev_core).wait_stream(side_stream)

            slab_state.copy_(slab_snap)
            for idx, vid in enumerate(range(self.core_visit_start, self.core_visit_end)):
                st = self.states[vid]
                st.k_cache[:M].copy_(saved_kv[idx][0])
                st.v_cache[:M].copy_(saved_kv[idx][1])

            self._core_graphs[M] = (graph, s_in, s_pos, s_out)

    def _run_core(self, prelude_from_io: torch.Tensor, start_pos: int) -> torch.Tensor:
        M = prelude_from_io.size(1)
        with torch.cuda.device(self.dev_io):
            self._ev_io_to_core.record(torch.cuda.current_stream(self.dev_io))

        with torch.cuda.device(self.dev_core):
            torch.cuda.current_stream(self.dev_core).wait_event(self._ev_io_to_core)
            if self.use_cuda_graph and M <= 16:
                if M not in self._core_graphs:
                    self._capture_core_graph(M)
                graph, s_in, s_pos, s_out = self._core_graphs[M]
                s_in.copy_(prelude_from_io, non_blocking=True)
                s_pos.fill_(start_pos)
                graph.replay()
                out = s_out
            else:
                out = self._run_core_eager(prelude_from_io.to(self.dev_core, non_blocking=True), start_pos, None)
            self._ev_core_to_io.record(torch.cuda.current_stream(self.dev_core))
        return out

    @torch.inference_mode()
    def forward_tokens(self, token_ids: torch.Tensor, start_pos: int, return_aux: bool = False):
        M = int(token_ids.numel())
        assert M <= 256, f"Chunk forward_tokens to M <= 256 (got M={M})"
        cfg = self.cfg

        with torch.cuda.device(self.dev_io):
            toks_io = token_ids.to(self.dev_io, non_blocking=True)
            arange_io = torch.arange(M, device=self.dev_io, dtype=torch.int32)
            stack_io = self._get_stack(self._io_stacks, M, self.dev_io, slots=6)

            raw_emb = self.weights["embed_tokens"][toks_io].float()
            inv_e = torch.rsqrt(raw_emb.square().mean(-1, keepdim=True) + cfg.rms_norm_eps)
            stack_io[0].copy_(raw_emb * inv_e * self.weights["embed_norm"])

            num_io = 0
            inputs = None
            tap_5 = None
            for visit_id in range(0, cfg.core_start):
                if return_aux and visit_id == 5:
                    tap_5 = stack_io[num_io].clone()
                _, l, _ = self.schedule[visit_id]
                if visit_id + 1 < cfg.core_start:
                    next_l = visit_id + 1
                    next_q = self.weights["attn_queries"][next_l - 1]
                    next_n = self.weights["layers"][next_l].attn_norm
                else:
                    next_q, next_n = None, None
                num_io, inputs = self._run_layer(
                    l, self.states[visit_id], stack_io, num_io, inputs,
                    None, next_q, next_n, start_pos, None, arange_io,
                )
            prelude_out = stack_io[:2]

        core_out = self._run_core(prelude_out, start_pos)

        with torch.cuda.device(self.dev_io):
            torch.cuda.current_stream(self.dev_io).wait_event(self._ev_core_to_io)
            core_on_io = core_out.to(self.dev_io, non_blocking=True)
            stack_io[2:4].copy_(core_on_io[:2])
            num_io = 3

            q17 = self.weights["attn_queries"][cfg.core_end - 1]
            inputs = loopt4_ext.attn_res_fp32(
                stack_io[:4], q17, self.weights["layers"][cfg.core_end].attn_norm, cfg.rms_norm_eps
            )

            for visit_id in range(self.core_visit_end, cfg.total_visits):
                _, l, _ = self.schedule[visit_id]
                if visit_id + 1 < cfg.total_visits:
                    next_l = l + 1
                    next_q = self.weights["attn_queries"][next_l - 1]
                    next_n = self.weights["layers"][next_l].attn_norm
                else:
                    next_q = self.weights["output_query"]
                    next_n = self.weights["final_norm"]
                num_io, inputs = self._run_layer(
                    l, self.states[visit_id], stack_io, num_io, inputs,
                    None, next_q, next_n, start_pos, None, arange_io,
                )

            final_normed = inputs[0]
            lm = self.weights["lm_head"]
            logits = (_lin(final_normed, None, lm[0], lm[1]) if isinstance(lm, tuple) else F.linear(final_normed, lm)).float()
            logits = cfg.logit_softcap * torch.tanh(logits / cfg.logit_softcap)

            if return_aux:
                aux = torch.stack([tap_5, core_on_io[2], core_on_io[3], final_normed.float()], dim=1).contiguous()
                return logits, aux
            return logits


    def _run_prelude_eager(
        self, toks_io: torch.Tensor, pos_buf: torch.Tensor, stack_io: torch.Tensor, tap5_buf: torch.Tensor
    ):
        cfg = self.cfg
        M = toks_io.size(0)
        arange_io = torch.arange(M, device=self.dev_io, dtype=torch.int32)
        raw_emb = self.weights["embed_tokens"][toks_io].float()
        inv_e = torch.rsqrt(raw_emb.square().mean(-1, keepdim=True) + cfg.rms_norm_eps)
        stack_io[0].copy_(raw_emb * inv_e * self.weights["embed_norm"])

        num_io = 0
        inputs = None
        for visit_id in range(0, cfg.core_start):
            if visit_id == 5:
                tap5_buf.copy_(stack_io[num_io])
            _, l, _ = self.schedule[visit_id]
            if visit_id + 1 < cfg.core_start:
                next_l = visit_id + 1
                next_q = self.weights["attn_queries"][next_l - 1]
                next_n = self.weights["layers"][next_l].attn_norm
            else:
                next_q, next_n = None, None
            num_io, inputs = self._run_layer(
                l, self.states[visit_id], stack_io, num_io, inputs,
                None, next_q, next_n, None, pos_buf, arange_io,
            )

    def _run_coda_greedy_eager(
        self, core_on_io: torch.Tensor, pos_buf: torch.Tensor, stack_io: torch.Tensor, tap5_buf: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        M = stack_io.size(1)
        arange_io = torch.arange(M, device=self.dev_io, dtype=torch.int32)
        stack_io[2:4].copy_(core_on_io[:2])
        num_io = 3

        q17 = self.weights["attn_queries"][cfg.core_end - 1]
        inputs = loopt4_ext.attn_res_fp32(
            stack_io[:4], q17, self.weights["layers"][cfg.core_end].attn_norm, cfg.rms_norm_eps
        )
        for visit_id in range(self.core_visit_end, cfg.total_visits):
            _, l, _ = self.schedule[visit_id]
            if visit_id + 1 < cfg.total_visits:
                next_l = l + 1
                next_q = self.weights["attn_queries"][next_l - 1]
                next_n = self.weights["layers"][next_l].attn_norm
            else:
                next_q = self.weights["output_query"]
                next_n = self.weights["final_norm"]
            num_io, inputs = self._run_layer(
                l, self.states[visit_id], stack_io, num_io, inputs,
                None, next_q, next_n, None, pos_buf, arange_io,
            )

        final_normed = inputs[0]
        lm = self.weights["lm_head"]
        raw_logits = _lin(final_normed, None, lm[0], lm[1]) if isinstance(lm, tuple) else F.linear(final_normed, lm)
        preds = torch.argmax(raw_logits, dim=-1)
        aux = torch.stack([tap5_buf, core_on_io[2], core_on_io[3], final_normed.float()], dim=1).contiguous()
        return preds, aux

    def _capture_io_graphs(self, M: int):
        with torch.cuda.device(self.dev_io):
            D = self.cfg.hidden_size
            s_toks = torch.zeros((M,), device=self.dev_io, dtype=torch.long)
            s_pos  = torch.zeros((1,), device=self.dev_io, dtype=torch.int32)
            s_stack = self._get_stack(self._io_stacks, M, self.dev_io, slots=6)
            s_tap5 = torch.zeros((M, D), device=self.dev_io, dtype=torch.float32)
            s_core_in = torch.zeros((4, M, D), device=self.dev_io, dtype=torch.float32)

            io_vids = list(range(0, self.cfg.core_start)) + list(range(self.core_visit_end, self.cfg.total_visits))
            slab_state, slab_snap, _ = self._conv_slabs[self.dev_io]
            slab_snap.copy_(slab_state)
            saved_kv = [(self.states[vid].k_cache[:M].clone(), self.states[vid].v_cache[:M].clone()) for vid in io_vids]

            side = torch.cuda.Stream(device=self.dev_io)
            side.wait_stream(torch.cuda.current_stream(self.dev_io))
            with torch.cuda.stream(side):
                for _ in range(3):
                    self._run_prelude_eager(s_toks, s_pos, s_stack, s_tap5)
                    _ = self._run_coda_greedy_eager(s_core_in, s_pos, s_stack, s_tap5)
            torch.cuda.current_stream(self.dev_io).wait_stream(side)

            g_pre = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_pre, stream=side):
                self._run_prelude_eager(s_toks, s_pos, s_stack, s_tap5)

            g_coda = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_coda, stream=side):
                s_preds, s_aux = self._run_coda_greedy_eager(s_core_in, s_pos, s_stack, s_tap5)
            torch.cuda.current_stream(self.dev_io).wait_stream(side)

            slab_state.copy_(slab_snap)
            for idx, vid in enumerate(io_vids):
                self.states[vid].k_cache[:M].copy_(saved_kv[idx][0])
                self.states[vid].v_cache[:M].copy_(saved_kv[idx][1])

            self._io_graphs[M] = (g_pre, g_coda, s_toks, s_pos, s_stack, s_core_in, s_preds, s_aux)

    @torch.inference_mode()
    def forward_greedy_graphed(self, token_ids_list: List[int], start_pos: int) -> Tuple[List[int], torch.Tensor]:
        """Full 3-Graph 2xT4 step (GPU1 Prelude -> GPU0 Core -> GPU1 Coda+Argmax)."""
        M = len(token_ids_list)
        if M not in self._io_graphs:
            self._capture_io_graphs(M)
        g_pre, g_coda, s_toks, s_pos, s_stack, s_core_in, s_preds, s_aux = self._io_graphs[M]

        with torch.cuda.device(self.dev_io):
            if M == 1:
                s_toks.fill_(token_ids_list[0])
            else:
                s_toks.copy_(torch.tensor(token_ids_list, dtype=torch.long), non_blocking=True)
            s_pos.fill_(start_pos)
            g_pre.replay()

        core_out = self._run_core(s_stack[:2], start_pos)

        with torch.cuda.device(self.dev_io):
            torch.cuda.current_stream(self.dev_io).wait_event(self._ev_core_to_io)
            s_core_in.copy_(core_out, non_blocking=True)
            g_coda.replay()
            return s_preds.tolist(), s_aux

    @torch.inference_mode()
    def generate(self, prompt_ids: List[int], max_new_tokens: int = 128) -> Tuple[List[int], float]:
        self.reset_cache()
        prompt_t = torch.tensor(prompt_ids, dtype=torch.long)

        logits = None
        for i in range(0, len(prompt_ids), 256):
            sub = prompt_t[i:i + 256]
            logits = self.forward_tokens(sub, self.pos)
            self.pos += sub.numel()

        next_tok = int(torch.argmax(logits[-1]).item())
        generated = [next_tok]

        if self.use_cuda_graph:
            if 1 not in self._io_graphs:
                self._capture_io_graphs(1)
            if 1 not in self._core_graphs:
                self._capture_core_graph(1)

        if max_new_tokens > 1 and next_tok != self.cfg.eos_token_id:
            if self.use_cuda_graph:
                preds, _ = self.forward_greedy_graphed([next_tok], self.pos)
                next_tok = preds[0]
            else:
                logits = self.forward_tokens(torch.tensor([next_tok], dtype=torch.long), self.pos)
                next_tok = int(torch.argmax(logits[-1]).item())
            self.pos += 1
            generated.append(next_tok)

        for g in range(self.num_gpus):
            torch.cuda.synchronize(g)
        t0 = time.perf_counter()
        timed_toks = 0

        while len(generated) < max_new_tokens and next_tok != self.cfg.eos_token_id:
            if self.use_cuda_graph:
                preds, _ = self.forward_greedy_graphed([next_tok], self.pos)
                next_tok = preds[0]
            else:
                logits = self.forward_tokens(torch.tensor([next_tok], dtype=torch.long), self.pos)
                next_tok = int(torch.argmax(logits[-1]).item())
            self.pos += 1
            generated.append(next_tok)
            timed_toks += 1

        for g in range(self.num_gpus):
            torch.cuda.synchronize(g)
        dt = max(time.perf_counter() - t0, 1e-6)
        return generated, timed_toks / dt

    @torch.inference_mode()
    def generate_dspark(
        self, prompt_ids: List[int], drafter, max_new_tokens: int = 128, num_draft: int = 7,
    ) -> Tuple[List[int], float, float]:
        assert 1 <= num_draft <= self.max_spec_m - 1
        self.reset_cache()
        drafter.reset_cache()

        prompt_t = torch.tensor(prompt_ids, dtype=torch.long)
        logits, last_feat = None, None
        for i in range(0, len(prompt_ids), 256):
            sub = prompt_t[i:i + 256]
            logits, aux = self.forward_tokens(sub, self.pos, return_aux=True)
            pos_t = torch.arange(self.pos, self.pos + sub.numel(), device=self.dev_io, dtype=torch.long)
            drafter.store_context_kv(aux, pos_t)
            last_feat = aux[-1:]
            self.pos += sub.numel()

        anchor_tok = int(torch.argmax(logits[-1]).item())
        generated = [anchor_tok]
        if anchor_tok == self.cfg.eos_token_id or max_new_tokens <= 1:
            return generated, 0.0, 1.0

        M_verify = num_draft + 1
        if self.use_cuda_graph:
            if M_verify not in self._io_graphs:
                self._capture_io_graphs(M_verify)
            if M_verify not in self._core_graphs:
                self._capture_core_graph(M_verify)
            if hasattr(drafter, "_markov_graphs") and num_draft not in drafter._markov_graphs:
                drafter._capture_markov_graph(num_draft)

        for g in range(self.num_gpus):
            torch.cuda.synchronize(g)
        t0 = time.perf_counter()
        timed_toks = 0
        steps = 0

        while len(generated) < max_new_tokens and anchor_tok != self.cfg.eos_token_id:
            draft_toks = drafter.draft_block(anchor_tok, self.pos, last_feat, num_draft=num_draft)

            self.snapshot_all_conv()
            if self.use_cuda_graph:
                target_preds, aux = self.forward_greedy_graphed([anchor_tok, *draft_toks], self.pos)
            else:
                verify_ids = torch.tensor([anchor_tok, *draft_toks], dtype=torch.long)
                logits, aux = self.forward_tokens(verify_ids, self.pos, return_aux=True)
                target_preds = torch.argmax(logits, dim=-1).tolist()

            n_accept = 0
            for i in range(num_draft):
                if target_preds[i] == draft_toks[i]:
                    n_accept += 1
                else:
                    break

            n_commit = n_accept + 1
            if n_commit < M_verify:
                self.rollback_all_conv(n_commit)

            pos_t = torch.arange(self.pos, self.pos + n_commit, device=self.dev_io, dtype=torch.long)
            drafter.store_context_kv(aux[:n_commit], pos_t)
            last_feat = aux[n_commit - 1 : n_commit]
            self.pos += n_commit

            step_emitted = [*draft_toks[:n_accept], target_preds[n_accept]]
            steps += 1
            hit_eos = False
            for tid in step_emitted:
                generated.append(tid)
                timed_toks += 1
                if tid == self.cfg.eos_token_id or len(generated) >= max_new_tokens:
                    hit_eos = True
                    break
            anchor_tok = target_preds[n_accept]
            if hit_eos:
                break

        for g in range(self.num_gpus):
            torch.cuda.synchronize(g)
        dt = max(time.perf_counter() - t0, 1e-6)
        return generated, timed_toks / dt, timed_toks / max(steps, 1)
