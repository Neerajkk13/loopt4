import json
import math
import os
import re
import time
import torch
import torch.nn.functional as F
import loopt4_ext
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from safetensors import safe_open
from .config import Inkling2MiniConfig


@dataclass
class TP2LayerWeights:
    layer_idx: int
    is_nvfp4: bool
    is_global: bool
    attn_norm: torch.Tensor
    mlp_norm: torch.Tensor
    w_qg_q: torch.Tensor
    w_qg_s: torch.Tensor
    w_k_q: torch.Tensor
    w_k_s: torch.Tensor
    w_v_q: torch.Tensor
    w_v_s: torch.Tensor
    w_o_q: torch.Tensor
    w_o_s: torch.Tensor
    w_rs: torch.Tensor             # [204, 2304] fp16 ([w_r_local(192); w_sink_local(12)])
    q_l2_scale: torch.Tensor       # [12, 128] fp16
    rel_l2_scale: torch.Tensor     # [12, 16] fp32
    rel_proj: torch.Tensor         # [16, 1024] fp16
    attn_sconv_w: torch.Tensor     # [2304, 4] fp16
    mlp_sconv_w: torch.Tensor      # [2304, 4] fp16
    router_w: torch.Tensor         # [128, 2304] fp32
    router_bias: torch.Tensor      # [128] fp32
    w_gate_up: torch.Tensor        # [128, 1152, ...] u8
    s_gate_up: torch.Tensor        # [128, 1152, ...] u8
    w_down: torch.Tensor           # [128, 2304, ...] u8
    s_down: torch.Tensor           # [128, 2304, ...] u8
    outer_gu: Optional[torch.Tensor] = None
    outer_down: Optional[torch.Tensor] = None
    k_sconv_w: Optional[torch.Tensor] = None
    v_sconv_w: Optional[torch.Tensor] = None
    k_sconv_static: Optional[torch.Tensor] = None
    k_sconv_wproj: Optional[torch.Tensor] = None
    v_sconv_static: Optional[torch.Tensor] = None
    v_sconv_wproj: Optional[torch.Tensor] = None
    ctrl_down: Optional[torch.Tensor] = None
    ctrl_gf_t: Optional[torch.Tensor] = None
    w_qkv_q: Optional[torch.Tensor] = None   # [4096, 2304] int8 = [w_qg; w_k; w_v] (the w_* fields are row views of it)
    w_qkv_s: Optional[torch.Tensor] = None


@dataclass
class TP2VisitState:
    is_swa: bool
    k_cache: torch.Tensor          # [slots, 4, 128] fp16
    v_cache: torch.Tensor          # [slots, 4, 128] fp16
    k_sconv_state: torch.Tensor    # view [512, 3]
    v_sconv_state: torch.Tensor    # view [512, 3]
    attn_sconv_state: torch.Tensor # view [2304, 3]
    mlp_sconv_state: torch.Tensor  # view [2304, 3]
    hist_k: torch.Tensor           # view [max_m, 512]
    hist_v: torch.Tensor           # view [max_m, 512]
    hist_attn: torch.Tensor        # view [max_m, 2304]
    hist_mlp: torch.Tensor         # view [max_m, 2304]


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


def _lin_w8(x: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
    if x.size(0) <= 12:
        return loopt4_ext.w8a16_linear(x, w_q, w_s)
    return F.linear(x, loopt4_ext.dequant_w8_fp16(w_q, w_s))


def _rms_norm_fp16(x_f32: torch.Tensor, w_f16: torch.Tensor, eps: float) -> torch.Tensor:
    inv = loopt4_ext.row_inv_rms(x_f32, eps)  # torch mean picks kernels by batch size
    return (x_f32 * inv).to(torch.float16) * w_f16



_LORA_ATTN_KEY_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(?:self_attn\.(q_proj|k_proj|v_proj|o_proj)(?:\.linear)?|attn\.(wq_du|wk_dv|wv_dv|wo_ud))\.lora_(A|B)\.weight$"
)
_LORA_PROJ_MAP = {
    "q_proj": "q_proj", "k_proj": "k_proj", "v_proj": "v_proj", "o_proj": "o_proj",
    "wq_du": "q_proj",  "wk_dv": "k_proj",  "wv_dv": "v_proj",  "wo_ud": "o_proj",
}


def _load_lora_state(lora_dir: str, lora_scale: float = 1.0) -> Dict:
    """Loads a PEFT attention LoRA adapter (safetensors + adapter_config.json) on CPU for on-load merge."""
    if os.path.isfile(lora_dir):
        st_path = lora_dir
        cfg_path = os.path.join(os.path.dirname(lora_dir), "adapter_config.json")
    else:
        st_path = os.path.join(lora_dir, "adapter_model.safetensors")
        cfg_path = os.path.join(lora_dir, "adapter_config.json")

    if not os.path.isfile(st_path):
        raise FileNotFoundError(f"LoRA weights not found: {st_path}")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"LoRA adapter_config.json not found: {cfg_path}")

    with open(cfg_path, encoding="utf-8") as cf:
        acfg = json.load(cf)

    if acfg.get("use_dora", False):
        raise NotImplementedError("DoRA adapters are not supported in LoopT4 on-load merge.")
    if acfg.get("modules_to_save"):
        raise NotImplementedError(f"modules_to_save is not supported: {acfg['modules_to_save']}")

    r = int(acfg["r"])
    alpha = float(acfg.get("lora_alpha", r))
    use_rslora = bool(acfg.get("use_rslora", False))
    fan_in_fan_out = bool(acfg.get("fan_in_fan_out", False))
    scale = (alpha / math.sqrt(r) if use_rslora else alpha / float(r)) * float(lora_scale)

    raw_pairs: Dict[Tuple[int, str], Dict[str, torch.Tensor]] = {}
    unmatched: List[str] = []
    with safe_open(st_path, framework="pt", device="cpu") as lf:
        for k in lf.keys():
            m = _LORA_ATTN_KEY_RE.search(k)
            if not m:
                unmatched.append(k)
                continue
            layer_idx = int(m.group(1))
            proj = _LORA_PROJ_MAP[m.group(2) or m.group(3)]
            ab = m.group(4)
            raw_pairs.setdefault((layer_idx, proj), {})[ab] = lf.get_tensor(k)

    if unmatched:
        raise ValueError(f"Unsupported non-attention LoRA tensors ({len(unmatched)}): {unmatched[:5]}")

    pairs: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    for key, d in raw_pairs.items():
        if "A" not in d or "B" not in d:
            raise ValueError(f"Incomplete LoRA A/B pair for layer/proj {key}: {list(d.keys())}")
        pairs[key] = (d["A"], d["B"])

    return {
        "path": lora_dir,
        "r": r,
        "alpha": alpha,
        "scale": scale,
        "fan_in_fan_out": fan_in_fan_out,
        "pairs": pairs,
        "applied": 0,
    }


def _merge_lora_weight(w_cpu: torch.Tensor, lora_state: Dict, layer_idx: int, proj: str) -> torch.Tensor:
    pair = lora_state["pairs"].pop((layer_idx, proj), None)
    if pair is None:
        return w_cpu
    lora_a, lora_b = pair
    delta = torch.matmul(lora_b.float(), lora_a.float())
    if lora_state["fan_in_fan_out"]:
        delta = delta.t()
    if delta.shape != w_cpu.shape:
        raise ValueError(
            f"LoRA shape mismatch at layer {layer_idx} {proj}: delta {tuple(delta.shape)} != base {tuple(w_cpu.shape)}"
        )
    lora_state["applied"] += 1
    return w_cpu.float().add_(delta, alpha=lora_state["scale"])


def load_real_inkling2_tp2(
    checkpoint_dir: str,
    cfg: Inkling2MiniConfig,
    keep_full_lm_head: bool = False,
    lora_dir: Optional[str] = None,
    lora_scale: float = 1.0,
) -> Dict:
    """Loads thinkingmachines/Inkling-2-Mini directly sharded TP=2 across cuda:0 & cuda:1."""
    st_path = os.path.join(checkpoint_dir, "model-00001-of-00001.safetensors")
    if not os.path.exists(st_path):
        st_path = os.path.join(checkpoint_dir, "model.safetensors")

    devs = [torch.device("cuda:0"), torch.device("cuda:1")]
    ranks = [
        {"dev": devs[r], "layers": {}, "attn_queries": {}, "mlp_queries": {}}
        for r in range(2)
    ]
    V = cfg.usable_vocab_size
    V0 = ((V // 2) + 63) // 64 * 64  # 100032 (aligned to 64 rows)
    I_half = cfg.intermediate_size // 2  # 576

    lora_state = _load_lora_state(lora_dir, lora_scale=lora_scale) if lora_dir else None

    with safe_open(st_path, framework="pt", device="cpu") as f:
        def rep(key: str, dtype: torch.dtype):
            t_cpu = f.get_tensor(key)
            for r in range(2):
                ranks[r][key] = t_cpu.to(device=devs[r], dtype=dtype).contiguous()

        emb_cpu = f.get_tensor("model.llm.embed.weight")
        en_cpu  = f.get_tensor("model.llm.embed_norm.weight")
        fn_cpu  = f.get_tensor("model.llm.norm.weight")
        oq_cpu  = f.get_tensor("model.llm.attn_res.output_query")
        for r in range(2):
            ranks[r]["embed_tokens"] = emb_cpu.to(device=devs[r], dtype=torch.float16).contiguous()
            ranks[r]["embed_norm"]   = en_cpu.to(device=devs[r], dtype=torch.float32).contiguous()
            ranks[r]["final_norm"]   = fn_cpu.to(device=devs[r], dtype=torch.float16).contiguous()
            ranks[r]["output_query"] = oq_cpu.to(device=devs[r], dtype=torch.float32).contiguous()
        del emb_cpu, en_cpu, fn_cpu, oq_cpu

        unembed_cpu = f.get_tensor("model.llm.unembed.weight")[:V]
        ranks[0]["lm_head"] = _quantize_int8_gpu(unembed_cpu[:V0], devs[0])
        ranks[1]["lm_head"] = _quantize_int8_gpu(unembed_cpu[V0:], devs[1])
        # Optional full W8A16 lm_head on GPU 1 (not needed for TP=2 DSpark; frees ~440 MiB for 328k KV)
        if keep_full_lm_head:
            full_lm = (
                torch.cat([ranks[0]["lm_head"][0].to(devs[1]), ranks[1]["lm_head"][0]], dim=0).contiguous(),
                torch.cat([ranks[0]["lm_head"][1].to(devs[1]), ranks[1]["lm_head"][1]], dim=0).contiguous(),
            )
        else:
            full_lm = None
        del unembed_cpu

        for q_idx in range(cfg.num_hidden_layers - 1):
            t = f.get_tensor(f"model.llm.attn_res.attn_queries.{q_idx}")
            for r in range(2):
                ranks[r]["attn_queries"][q_idx] = t.to(device=devs[r], dtype=torch.float32).contiguous()
        for l in range(cfg.num_hidden_layers):
            t = f.get_tensor(f"model.llm.attn_res.mlp_queries.{l}")
            for r in range(2):
                ranks[r]["mlp_queries"][l] = t.to(device=devs[r], dtype=torch.float32).contiguous()

        q_am = f.get_tensor("model.llm.middle_cycle_cross_pass_queries").float().view(-1, 2, cfg.hidden_size)
        q_kv = f.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries").float().view(-1, 2, cfg.hidden_size)
        mq_cpu = torch.stack((q_am[:, 0], q_kv[:, 0], q_kv[:, 1], q_am[:, 1]), dim=1).contiguous()
        for r in range(2):
            ranks[r]["message_queries"] = mq_cpu.to(device=devs[r], dtype=torch.float32).contiguous()
        del q_am, q_kv, mq_cpu

        for l in range(cfg.num_hidden_layers):
            lp = f"model.llm.layers.{l}."
            is_nvfp4  = (l < cfg.nvfp4_layer_end)
            is_global = (l in cfg.global_layer_ids)

            if is_global:
                an_cpu = torch.stack([
                    f.get_tensor(lp + "q_input_norm.weight"),
                    f.get_tensor(lp + "k_input_norm.weight"),
                    f.get_tensor(lp + "v_input_norm.weight"),
                ], dim=0)
            else:
                an_cpu = f.get_tensor(lp + "attn_norm.weight")

            mn_cpu  = f.get_tensor(lp + "mlp_norm.weight")
            wq_cpu  = f.get_tensor(lp + "attn.wq_du.weight")       # [3072, 2304]
            wg_cpu  = f.get_tensor(lp + "attn.gate_attn.weight")   # [3072, 2304]
            wk_cpu  = f.get_tensor(lp + "attn.wk_dv.weight")       # [1024, 2304]
            wv_cpu  = f.get_tensor(lp + "attn.wv_dv.weight")       # [1024, 2304]
            wo_cpu  = f.get_tensor(lp + "attn.wo_ud.weight")       # [2304, 3072]
            if lora_state is not None:
                wq_cpu = _merge_lora_weight(wq_cpu, lora_state, l, "q_proj")
                wk_cpu = _merge_lora_weight(wk_cpu, lora_state, l, "k_proj")
                wv_cpu = _merge_lora_weight(wv_cpu, lora_state, l, "v_proj")
                wo_cpu = _merge_lora_weight(wo_cpu, lora_state, l, "o_proj")
            wr_cpu  = f.get_tensor(lp + "attn.wr_du.weight")       # [384, 2304]
            ws_cpu  = f.get_tensor(lp + "attn.attn_sink_proj.weight") # [24, 2304]
            ql2_cpu = f.get_tensor(lp + "attn.q_l2_clip.scale")    # [24, 128]
            rl2_cpu = f.get_tensor(lp + "attn.rel_l2_clip.scale")  # [24, 16]
            rp_cpu  = f.get_tensor(lp + "attn.rel_logits_proj.proj") # [16, 1024]
            as_cpu  = f.get_tensor(lp + "attn_sconv.weight").squeeze(1)
            ms_cpu  = f.get_tensor(lp + "mlp_sconv.weight").squeeze(1)
            rw_cpu  = f.get_tensor(lp + "mlp.gate.weight")
            rb_cpu  = f.get_tensor(lp + "mlp.gate.bias")

            if is_global:
                ks_st_cpu = f.get_tensor(lp + "attn.k_sconv.static_w")    # [4, 1024]
                ks_wp_cpu = f.get_tensor(lp + "attn.k_sconv.weight_proj") # [32, 2304]
                vs_st_cpu = f.get_tensor(lp + "attn.v_sconv.static_w")    # [4, 1024]
                vs_wp_cpu = f.get_tensor(lp + "attn.v_sconv.weight_proj") # [32, 2304]
            else:
                ks_w_cpu = f.get_tensor(lp + "attn.k_sconv.weight").squeeze(1) # [1024, 4]
                vs_w_cpu = f.get_tensor(lp + "attn.v_sconv.weight").squeeze(1) # [1024, 4]

            cd_cpu = cgft_cpu = None
            if cfg.core_start <= l < cfg.core_end:
                streams = ("attn", "k", "v", "mlp")
                cd_cpu = torch.stack([f.get_tensor(lp + f"controllers.{sn}.down_weight") for sn in streams], dim=0)
                cgf_cpu = torch.stack([
                    torch.cat([
                        f.get_tensor(lp + f"controllers.{sn}.gain_weight"),
                        f.get_tensor(lp + f"controllers.{sn}.forget_weight"),
                    ], dim=0) for sn in streams
                ], dim=0)
                cgft_cpu = cgf_cpu.transpose(1, 2).contiguous()
                del cgf_cpu

            # De-interleave w13 on CPU: [128, 2*1152, ...] -> [gate(1152); up(1152)]
            w13_raw = f.get_tensor(lp + "mlp.experts.w13_weight").view(torch.uint8)
            s13_raw = f.get_tensor(lp + "mlp.experts.w13_weight_scale").view(torch.uint8)
            w13_g, w13_u = w13_raw[:, 0::2], w13_raw[:, 1::2]
            s13_g, s13_u = s13_raw[:, 0::2], s13_raw[:, 1::2]

            w2_raw = f.get_tensor(lp + "mlp.experts.w2_weight").view(torch.uint8)
            s2_raw = f.get_tensor(lp + "mlp.experts.w2_weight_scale").view(torch.uint8)

            ogu_cpu = odn_cpu = None
            if is_nvfp4:
                ogu_cpu = (f.get_tensor(lp + "mlp.experts.w13_weight_amax").float() /
                           f.get_tensor(lp + "mlp.experts.w13_weight_outer_scale_denominator").float())
                odn_cpu = (f.get_tensor(lp + "mlp.experts.w2_weight_amax").float() /
                           f.get_tensor(lp + "mlp.experts.w2_weight_outer_scale_denominator").float())

            for r in range(2):
                dev = devs[r]
                q0, q1 = r * 1536, (r + 1) * 1536
                k0, k1 = r * 512,  (r + 1) * 512
                # Row-wise quantization, so one fused [qg; k; v] matrix has bit-identical rows to 3 separate ones.
                w_qkv_q, w_qkv_s = _quantize_int8_gpu(
                    torch.cat([wq_cpu[q0:q1], wg_cpu[q0:q1], wk_cpu[k0:k1], wv_cpu[k0:k1]], dim=0), dev)
                w_qg_q, w_k_q, w_v_q = w_qkv_q.split([3072, 512, 512], dim=0)
                w_qg_s, w_k_s, w_v_s = w_qkv_s.split([3072, 512, 512], dim=0)
                w_o_q,  w_o_s  = _quantize_int8_gpu(wo_cpu[:, q0:q1], dev)
                w_rs = torch.cat([wr_cpu[r*192:(r+1)*192], ws_cpu[r*12:(r+1)*12]], dim=0).to(device=dev, dtype=torch.float16).contiguous()

                i0, i1 = r * I_half, (r + 1) * I_half
                w_gu_r = torch.cat([w13_g[:, i0:i1], w13_u[:, i0:i1]], dim=1).contiguous().to(dev, non_blocking=True)
                s_gu_r = torch.cat([s13_g[:, i0:i1], s13_u[:, i0:i1]], dim=1).contiguous().to(dev, non_blocking=True)

                if is_nvfp4:
                    w_dn_r = w2_raw[:, :, r * (I_half // 2) : (r + 1) * (I_half // 2)].contiguous().to(dev, non_blocking=True)
                    s_dn_r = s2_raw[:, :, r * (I_half // 16) : (r + 1) * (I_half // 16)].contiguous().to(dev, non_blocking=True)
                else:
                    w_dn_r = w2_raw[:, :, i0:i1].contiguous().to(dev, non_blocking=True)
                    s_dn_r = s2_raw[:, :, r * (I_half // 32) : (r + 1) * (I_half // 32)].contiguous().to(dev, non_blocking=True)

                lw = TP2LayerWeights(
                    layer_idx=l, is_nvfp4=is_nvfp4, is_global=is_global,
                    attn_norm=an_cpu.to(device=dev, dtype=torch.float16).contiguous(),
                    mlp_norm=mn_cpu.to(device=dev, dtype=torch.float16).contiguous(),
                    w_qg_q=w_qg_q, w_qg_s=w_qg_s, w_k_q=w_k_q, w_k_s=w_k_s,
                    w_v_q=w_v_q, w_v_s=w_v_s, w_o_q=w_o_q, w_o_s=w_o_s,
                    w_rs=w_rs, w_qkv_q=w_qkv_q, w_qkv_s=w_qkv_s,
                    q_l2_scale=ql2_cpu[r*12:(r+1)*12].to(device=dev, dtype=torch.float16).contiguous(),
                    rel_l2_scale=rl2_cpu[r*12:(r+1)*12].to(device=dev, dtype=torch.float32).contiguous(),
                    rel_proj=rp_cpu.to(device=dev, dtype=torch.float16).contiguous(),
                    attn_sconv_w=as_cpu.to(device=dev, dtype=torch.float16).contiguous(),
                    mlp_sconv_w=ms_cpu.to(device=dev, dtype=torch.float16).contiguous(),
                    router_w=rw_cpu.to(device=dev, dtype=torch.float16).contiguous(),
                    router_bias=rb_cpu.to(device=dev, dtype=torch.float32).contiguous(),
                    w_gate_up=w_gu_r, s_gate_up=s_gu_r, w_down=w_dn_r, s_down=s_dn_r,
                    outer_gu=ogu_cpu.to(device=dev).contiguous() if ogu_cpu is not None else None,
                    outer_down=odn_cpu.to(device=dev).contiguous() if odn_cpu is not None else None,
                    ctrl_down=cd_cpu.to(device=dev, dtype=torch.float16).contiguous() if cd_cpu is not None else None,
                    ctrl_gf_t=cgft_cpu.to(device=dev, dtype=torch.float16).contiguous() if cgft_cpu is not None else None,
                )
                if is_global:
                    lw.k_sconv_static = ks_st_cpu[:, k0:k1].to(device=dev, dtype=torch.float16).contiguous()
                    lw.k_sconv_wproj  = ks_wp_cpu[r*16:(r+1)*16].to(device=dev, dtype=torch.float32).contiguous()
                    lw.v_sconv_static = vs_st_cpu[:, k0:k1].to(device=dev, dtype=torch.float16).contiguous()
                    lw.v_sconv_wproj  = vs_wp_cpu[r*16:(r+1)*16].to(device=dev, dtype=torch.float32).contiguous()
                else:
                    lw.k_sconv_w = ks_w_cpu[k0:k1].to(device=dev, dtype=torch.float16).contiguous()
                    lw.v_sconv_w = vs_w_cpu[k0:k1].to(device=dev, dtype=torch.float16).contiguous()
                ranks[r]["layers"][l] = lw

            del w13_raw, s13_raw, w13_g, w13_u, s13_g, s13_u, w2_raw, s2_raw

    if lora_state is not None:
        if lora_state["pairs"]:
            raise ValueError(f"Unconsumed LoRA tensors remain: {list(lora_state['pairs'].keys())[:5]}")
        print(
            f"[loopt4] Merged LoRA adapter ({lora_state['applied']} projections, "
            f"r={lora_state['r']}, alpha={lora_state['alpha']:g}, scale={lora_state['scale']:.4g}) "
            f"from {lora_state['path']}",
            flush=True,
        )

    return {
        "ranks": ranks,
        "vocab_split": V0,
        # DSpark drafter compatibility keys (hosted on GPU 1)
        "io_dev": devs[1],
        "embed_tokens": ranks[1]["embed_tokens"],
        "embed_norm": ranks[1]["embed_norm"],
        "lm_head": full_lm,
    }


class LoopT4TP2Engine:
    """True 2xT4 Tensor-Parallel Inkling-2-Mini Engine with Dual-GPU CUDA Graphs & P2P AllReduce."""
    def __init__(
        self,
        cfg: Inkling2MiniConfig,
        tp_weights: Dict,
        use_cuda_graph: bool = True,
        max_spec_m: int = 8,
    ):
        assert torch.cuda.device_count() >= 2, "TP=2 requires 2 GPUs"
        p2p_ok = loopt4_ext.enable_p2p_access(0, 1)
        assert p2p_ok, "TP=2 requires CUDA P2P between GPU 0 and GPU 1"

        self.cfg = cfg
        self.tp_weights = tp_weights
        self.ranks = tp_weights["ranks"]
        self.devs = [torch.device("cuda:0"), torch.device("cuda:1")]
        self.dev_io = self.devs[1]  # DSpark host GPU
        self.vocab_split = tp_weights["vocab_split"]
        self.use_cuda_graph = use_cuda_graph
        self.max_spec_m = max_spec_m
        self.streams = [torch.cuda.Stream(device=0), torch.cuda.Stream(device=1)]

        # Full 48-visit schedule (identical on both ranks)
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

        # Contiguous per-GPU sconv slabs (C_TOT = 512 + 512 + 2304 + 2304 = 5632)
        D = cfg.hidden_size
        C_TOT = 512 + 512 + D + D
        self._conv_slabs = []
        self.states: List[List[TP2VisitState]] = [[], []]
        for r in range(2):
            dev = self.devs[r]
            with torch.cuda.device(dev):
                slab_state = torch.zeros((cfg.total_visits, C_TOT, 3), device=dev, dtype=torch.float32)
                slab_snap  = torch.zeros((cfg.total_visits, C_TOT, 3), device=dev, dtype=torch.float32)
                slab_hist  = torch.zeros((cfg.total_visits, max_spec_m, C_TOT), device=dev, dtype=torch.float16)
                self._conv_slabs.append((slab_state, slab_snap, slab_hist))
                for vid, l, _ in self.schedule:
                    is_swa = (l not in cfg.global_layer_ids)
                    # Ring must hold window + (M-1) rows: with exactly `window` slots, the rows of one M>1 launch
                    # overwrite the oldest keys that row 0 still attends to (wrong results past ~1k context).
                    slots = 2 * cfg.window_size if is_swa else cfg.max_global_seq_len
                    self.states[r].append(TP2VisitState(
                        is_swa=is_swa,
                        k_cache=torch.zeros((slots, 4, 128), device=dev, dtype=torch.float16),
                        v_cache=torch.zeros((slots, 4, 128), device=dev, dtype=torch.float16),
                        k_sconv_state=slab_state[vid, 0:512, :],
                        v_sconv_state=slab_state[vid, 512:1024, :],
                        attn_sconv_state=slab_state[vid, 1024:1024+D, :],
                        mlp_sconv_state=slab_state[vid, 1024+D:C_TOT, :],
                        hist_k=slab_hist[vid, :, 0:512],
                        hist_v=slab_hist[vid, :, 512:1024],
                        hist_attn=slab_hist[vid, :, 1024:1024+D],
                        hist_mlp=slab_hist[vid, :, 1024+D:C_TOT],
                    ))

        # Double-buffered P2P AllReduce staging & sync flags (supports up to M=256)
        self._p2p_stage = [
            [torch.zeros((2048 * D,), device=self.devs[r], dtype=torch.float16) for _ in range(2)]
            for r in range(2)
        ]
        # one flag/seq slot per 256-channel block of the fused allreduce (D/256 = 9)
        self._p2p_flag = [torch.zeros((32,), device=self.devs[r], dtype=torch.int32) for r in range(2)]
        self._p2p_seq  = [torch.zeros((32,), device=self.devs[r], dtype=torch.int32) for r in range(2)]
        self._p2p_to   = [torch.zeros((1,), device=self.devs[r], dtype=torch.int32) for r in range(2)]

        self._stacks: List[Dict[int, torch.Tensor]] = [{}, {}]
        self._graphs: Dict[int, Dict] = {}
        self.pos = 0

    def alloc_global_kv(self, int8: bool, slots: int):
        """Re-allocate every global visit's KV cache. int8: packed rows [slots, 4*128 int8 | 4 fp32 scales]
        (v3 attention, ~half the bytes of fp16). Drops the captured graphs: they hold the old cache pointers."""
        assert slots % 1024 == 0, "global cache slots must be a multiple of 1024"
        self._graphs = {}
        for r in range(2):
            for st in self.states[r]:
                if not st.is_swa:
                    st.k_cache = st.v_cache = None
        torch.cuda.empty_cache()
        shape, dt = ((slots, 4 * 132), torch.int8) if int8 else ((slots, 4, 128), torch.float16)
        for r in range(2):
            for st in self.states[r]:
                if not st.is_swa:
                    st.k_cache = torch.zeros(shape, device=self.devs[r], dtype=dt)
                    st.v_cache = torch.zeros(shape, device=self.devs[r], dtype=dt)
        self.cfg.max_global_seq_len = slots

    def reset_cache(self):
        self.pos = 0
        for r in range(2):
            with torch.cuda.device(self.devs[r]), torch.cuda.stream(self.streams[r]):
                self._conv_slabs[r][0].zero_()
                for st in self.states[r]:
                    st.k_cache.zero_()
                    st.v_cache.zero_()

    def snapshot_all_conv(self):
        for r in range(2):
            with torch.cuda.device(self.devs[r]), torch.cuda.stream(self.streams[r]):
                self._conv_slabs[r][1].copy_(self._conv_slabs[r][0])

    def rollback_all_conv(self, n_commit: int):
        for r in range(2):
            with torch.cuda.device(self.devs[r]), torch.cuda.stream(self.streams[r]):
                slab_state, slab_snap, slab_hist = self._conv_slabs[r]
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

    def _get_stack(self, r: int, M: int) -> torch.Tensor:
        if M > self.max_spec_m:
            D = self.cfg.hidden_size
            need = 6 * M * D
            slab = self._stacks[r].get(-1)
            if slab is None or slab.numel() < need:
                slab = torch.empty((max(6 * 1024 * D, need),), device=self.devs[r], dtype=torch.float32)
                self._stacks[r][-1] = slab
            return slab[:need].view(6, M, D)
        buf = self._stacks[r].get(M)
        if buf is None:
            buf = torch.empty((6, M, self.cfg.hidden_size), device=self.devs[r], dtype=torch.float32)
            self._stacks[r][M] = buf
        return buf

    def _allreduce_sconv(self, r: int, partial: torch.Tensor, slot: int, conv_w: torch.Tensor,
                         conv_state: torch.Tensor, out: torch.Tensor, accumulate: bool,
                         hist: Optional[torch.Tensor]):
        """out (residual stack row) = / += short_conv4(allreduce(partial)); also records rollback hist."""
        peer = 1 - r
        N = partial.numel()
        loopt4_ext.p2p_allreduce_sconv(
            partial, self._p2p_stage[peer][slot][:N], self._p2p_stage[r][slot][:N],
            self._p2p_flag[peer], self._p2p_flag[r], self._p2p_seq[r], self._p2p_to[r],
            conv_w, conv_state, out, accumulate, hist=hist,
        )

    def _layer_attn_partial(
        self, r: int, l: int, st: TP2VisitState, stack: torch.Tensor, num_blocks: int,
        inputs: Optional[torch.Tensor], bank: Optional[torch.Tensor],
        start_pos_int: Optional[int], pos_buf: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        rw = self.ranks[r]
        lw: TP2LayerWeights = rw["layers"][l]
        cfg = self.cfg
        M = stack.size(1)
        rec_hist = (1 < M <= self.max_spec_m)

        messages = None
        if bank is not None:
            msg_q = rw["message_queries"][l - cfg.core_start]
            messages = loopt4_ext.attn_res_fp32(bank, msg_q, None, cfg.rms_norm_eps)
            attn_inputs = loopt4_ext.fused_controller_blend(
                inputs, messages[:3], lw.ctrl_down[0:3], lw.ctrl_gf_t[0:3], lw.attn_norm, cfg.rms_norm_eps
            )
            x_q, x_k, x_v = attn_inputs[0], attn_inputs[1], attn_inputs[2]
        elif inputs is None:
            x_q = _rms_norm_fp16(stack[0], lw.attn_norm, cfg.rms_norm_eps)
            x_k = x_v = x_q
        else:
            if lw.is_global:
                x_q, x_k, x_v = inputs[0], inputs[1], inputs[2]
            else:
                x_q = x_k = x_v = inputs[0]

        if not lw.is_global and x_k is x_q and x_v is x_q:
            # one launch reads x once; k/v come back as strided views the conv kernel reads directly
            qg, k_raw, v_raw = _lin_w8(x_q, lw.w_qkv_q, lw.w_qkv_s).split([3072, 512, 512], dim=-1)
        else:
            qg = _lin_w8(x_q, lw.w_qg_q, lw.w_qg_s)
            k_raw = _lin_w8(x_k, lw.w_k_q, lw.w_k_s)
            v_raw = _lin_w8(x_v, lw.w_v_q, lw.w_v_s)
        q_raw, g_raw = qg.split([1536, 1536], dim=-1)
        q = q_raw.view(M, 12, 128)  # row-strided views: the attention kernels take the row stride
        g = g_raw.view(M, 12, 128)

        if lw.is_global:
            if rec_hist:
                st.hist_k[:M].copy_(k_raw)
                st.hist_v[:M].copy_(v_raw)
            k_dyn = loopt4_ext.rows_linear_f32(x_k.float(), lw.k_sconv_wproj).view(M, 4, 4).contiguous()
            v_dyn = loopt4_ext.rows_linear_f32(x_v.float(), lw.v_sconv_wproj).view(M, 4, 4).contiguous()
            k = loopt4_ext.dynamic_short_conv4(k_raw, lw.k_sconv_static, k_dyn, st.k_sconv_state).view(M, 4, 128)
            v = loopt4_ext.dynamic_short_conv4(v_raw, lw.v_sconv_static, v_dyn, st.v_sconv_state).view(M, 4, 128)
        else:
            k = loopt4_ext.static_short_conv4(k_raw, lw.k_sconv_w, st.k_sconv_state, False,
                                              hist=st.hist_k if rec_hist else None).view(M, 4, 128)
            v = loopt4_ext.static_short_conv4(v_raw, lw.v_sconv_w, st.v_sconv_state, False,
                                              hist=st.hist_v if rec_hist else None).view(M, 4, 128)

        sp = 0 if start_pos_int is None else start_pos_int
        if M <= 16:
            # one launch: w_rs GEMV + rel L2-clip/log-scale + rel projection + sink logits
            rel_logits, attn_sink = loopt4_ext.rel_bias_sink_fused(
                x_q, lw.w_rs, lw.rel_l2_scale, lw.rel_proj, sp, pos_buf,
                lw.is_global, cfg.rel_l2_clip_threshold, cfg.log_scaling_n_floor, cfg.log_scaling_alpha,
            )
        else:  # prefill chunks: weight re-reads per token would dominate, keep the GEMM path
            rs = F.linear(x_q, lw.w_rs)
            r_clipped = loopt4_ext.rel_l2_clip_scale(
                rs[:, :192], lw.rel_l2_scale, sp, pos_buf,
                lw.is_global, cfg.rel_l2_clip_threshold, cfg.log_scaling_n_floor, cfg.log_scaling_alpha,
            )
            rel_logits = torch.matmul(r_clipped, lw.rel_proj).contiguous()
            attn_sink = rs[:, 192:].float().contiguous()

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

        attn_proj_partial = _lin_w8(attn_out.view(M, -1), lw.w_o_q, lw.w_o_s)
        return attn_proj_partial, messages

    # The two P2P commits are separate calls so the eager lockstep path can enqueue rank 0's and rank 1's
    # back-to-back: while a rank spins in a P2P kernel the host must not do anything that can block on it.
    def _commit_attn(self, r: int, l: int, st: TP2VisitState, stack: torch.Tensor, num_blocks: int,
                     attn_proj: torch.Tensor) -> int:
        lw: TP2LayerWeights = self.ranks[r]["layers"][l]
        M = stack.size(1)
        # conv writes (new block) or accumulates (same block) straight into the residual stack
        new_block = (l % self.cfg.block_size_attnres == 0)
        if new_block:
            num_blocks += 1
        self._allreduce_sconv(r, attn_proj, 0, lw.attn_sconv_w, st.attn_sconv_state, stack[num_blocks],
                              not new_block, st.hist_attn if 1 < M <= self.max_spec_m else None)
        return num_blocks

    def _commit_moe(self, r: int, l: int, st: TP2VisitState, stack: torch.Tensor, num_blocks: int,
                    moe_out: torch.Tensor):
        lw: TP2LayerWeights = self.ranks[r]["layers"][l]
        M = stack.size(1)
        self._allreduce_sconv(r, moe_out, 1, lw.mlp_sconv_w, st.mlp_sconv_state, stack[num_blocks],
                              True, st.hist_mlp if 1 < M <= self.max_spec_m else None)

    def _layer_mlp_partial(
        self, r: int, l: int, st: TP2VisitState, stack: torch.Tensor, num_blocks: int,
        messages: Optional[torch.Tensor],
    ) -> torch.Tensor:
        rw = self.ranks[r]
        lw: TP2LayerWeights = rw["layers"][l]
        cfg = self.cfg

        mlp_q = rw["mlp_queries"][l]
        if messages is not None:
            mlp_dest = loopt4_ext.attn_res_fp32(stack[:num_blocks + 1], mlp_q, None, cfg.rms_norm_eps)
            x_mlp = loopt4_ext.fused_controller_blend(
                mlp_dest, messages[3:4], lw.ctrl_down[3:4], lw.ctrl_gf_t[3:4], lw.mlp_norm, cfg.rms_norm_eps
            )[0]
        else:
            x_mlp = loopt4_ext.attn_res_fp32(stack[:num_blocks + 1], mlp_q, lw.mlp_norm, cfg.rms_norm_eps)[0]

        topk_ids, topk_w = loopt4_ext.moe_router_fp16_top8(x_mlp, lw.router_w, lw.router_bias, cfg.route_scale)

        if lw.is_nvfp4:
            moe_partial = loopt4_ext.nvfp4_moe_forward(
                x_mlp, lw.w_gate_up, lw.s_gate_up, lw.outer_gu,
                lw.w_down, lw.s_down, lw.outer_down,
                topk_ids, topk_w, cfg.mlp_gate_softcap, cfg.mlp_up_softcap, return_fp32=True,
            )
        else:
            moe_partial = loopt4_ext.mxfp8_moe_forward(
                x_mlp, lw.w_gate_up, lw.s_gate_up,
                lw.w_down, lw.s_down,
                topk_ids, topk_w, cfg.mlp_gate_softcap, cfg.mlp_up_softcap, return_fp32=True,
            )
        return moe_partial  # fp32 for M > 1 (rounded to fp16 inside the fused allreduce)

    def _layer_finish(
        self, r: int, visit_id: int, l: int, st: TP2VisitState, stack: torch.Tensor, num_blocks: int,
    ) -> Optional[torch.Tensor]:
        rw = self.ranks[r]
        cfg = self.cfg

        if visit_id + 1 < cfg.total_visits:
            _, next_l, next_p = self.schedule[visit_id + 1]
            if next_l == cfg.core_start and next_p == 0:
                return None  # prelude_dests computed before core loop
            if next_l == cfg.core_start and next_p > 0:
                return None  # restored from prelude_dests
            next_q = rw["attn_queries"][next_l - 1]
            next_n = None if next_p > 0 else rw["layers"][next_l].attn_norm
            return loopt4_ext.attn_res_fp32(stack[:num_blocks + 1], next_q, next_n, cfg.rms_norm_eps)
        else:
            return loopt4_ext.attn_res_fp32(stack[:num_blocks + 1], rw["output_query"], rw["final_norm"], cfg.rms_norm_eps)

    def _run_rank_for_capture(
        self, r: int, toks: torch.Tensor, pos_buf: torch.Tensor, capture_aux: bool
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Single-rank full 48-visit forward recorded into CUDA Graph g[r]."""
        rw = self.ranks[r]
        cfg = self.cfg
        M = toks.size(0)
        stack = self._get_stack(r, M)

        raw_emb = rw["embed_tokens"][toks].float()
        inv_e = loopt4_ext.row_inv_rms(raw_emb, cfg.rms_norm_eps)
        stack[0].copy_(raw_emb * inv_e * rw["embed_norm"])

        num_blocks = 0
        inputs = None
        bank = None
        prelude_partial = None
        prelude_dests = None
        taps = [None, None, None]

        for visit_id, l, pass_idx in self.schedule:
            looped = (pass_idx > 0)
            if visit_id == self.core_visit_start:
                prelude_partial = stack[1].clone()
                q5 = rw["attn_queries"][cfg.core_start - 1]
                prelude_dests = loopt4_ext.attn_res_fp32(stack[:2], q5, None, cfg.rms_norm_eps)
                inputs = _rms_norm_fp16(prelude_dests, rw["layers"][cfg.core_start].attn_norm, cfg.rms_norm_eps)
            elif l == cfg.core_start and looped:
                bank = stack[2:4].clone()
                num_blocks = 1
                stack[1].copy_(prelude_partial)
                inputs = prelude_dests
            elif visit_id == self.core_visit_end:
                bank = None
                q17 = rw["attn_queries"][cfg.core_end - 1]
                inputs = loopt4_ext.attn_res_fp32(stack[:4], q17, rw["layers"][cfg.core_end].attn_norm, cfg.rms_norm_eps)

            if capture_aux:
                if visit_id == 5:    taps[0] = stack[num_blocks].clone()
                elif visit_id == 23: taps[1] = stack[num_blocks].clone()
                elif visit_id == 41: taps[2] = stack[num_blocks].clone()

            st = self.states[r][visit_id]
            attn_p, messages = self._layer_attn_partial(r, l, st, stack, num_blocks, inputs, bank if looped else None, None, pos_buf)
            num_blocks = self._commit_attn(r, l, st, stack, num_blocks, attn_p)
            moe_p = self._layer_mlp_partial(r, l, st, stack, num_blocks, messages)
            self._commit_moe(r, l, st, stack, num_blocks, moe_p)
            inputs = self._layer_finish(r, visit_id, l, st, stack, num_blocks)

        final_normed = inputs[0]
        lm_q, lm_s = rw["lm_head"]
        logits_local = _lin_w8(final_normed, lm_q, lm_s)
        max_vals, max_idxs = logits_local.max(dim=-1)
        top_vals, top_idxs = torch.topk(logits_local, 64, dim=-1, largest=True, sorted=True)
        aux = torch.stack([taps[0], taps[1], taps[2], final_normed.float()], dim=1).contiguous() if capture_aux else None
        return max_vals, max_idxs, top_vals, top_idxs, aux

    @torch.inference_mode()
    def forward_tokens_eager(
        self, token_ids: torch.Tensor, start_pos: int, return_aux: bool = False, last_logit_only: bool = True
    ):
        """Lockstep dual-stream TP=2 eager forward (prefill & warmup)."""
        M = int(token_ids.numel())
        assert M <= 1024, f"Chunk eager forward to M <= 1024 (got {M})"
        cfg = self.cfg

        stacks = [None, None]
        num_blocks = [0, 0]
        inputs = [None, None]
        banks = [None, None]
        prelude_partial = [None, None]
        prelude_dests = [None, None]
        taps_r1 = [None, None, None]

        for r in range(2):
            with torch.cuda.device(self.devs[r]), torch.cuda.stream(self.streams[r]):
                toks = token_ids.to(self.devs[r], non_blocking=True)
                stacks[r] = self._get_stack(r, M)
                raw_emb = self.ranks[r]["embed_tokens"][toks].float()
                inv_e = loopt4_ext.row_inv_rms(raw_emb, cfg.rms_norm_eps)
                stacks[r][0].copy_(raw_emb * inv_e * self.ranks[r]["embed_norm"])

        for visit_id, l, pass_idx in self.schedule:
            looped = (pass_idx > 0)
            attn_ps = [None, None]
            msgs = [None, None]
            for r in range(2):
                with torch.cuda.device(self.devs[r]), torch.cuda.stream(self.streams[r]):
                    rw = self.ranks[r]
                    if visit_id == self.core_visit_start:
                        prelude_partial[r] = stacks[r][1].clone()
                        q5 = rw["attn_queries"][cfg.core_start - 1]
                        prelude_dests[r] = loopt4_ext.attn_res_fp32(stacks[r][:2], q5, None, cfg.rms_norm_eps)
                        inputs[r] = _rms_norm_fp16(prelude_dests[r], rw["layers"][cfg.core_start].attn_norm, cfg.rms_norm_eps)
                    elif l == cfg.core_start and looped:
                        banks[r] = stacks[r][2:4].clone()
                        num_blocks[r] = 1
                        stacks[r][1].copy_(prelude_partial[r])
                        inputs[r] = prelude_dests[r]
                    elif visit_id == self.core_visit_end:
                        banks[r] = None
                        q17 = rw["attn_queries"][cfg.core_end - 1]
                        inputs[r] = loopt4_ext.attn_res_fp32(stacks[r][:4], q17, rw["layers"][cfg.core_end].attn_norm, cfg.rms_norm_eps)

                    if return_aux and r == 1:
                        if visit_id == 5:    taps_r1[0] = stacks[1][num_blocks[1]].clone()
                        elif visit_id == 23: taps_r1[1] = stacks[1][num_blocks[1]].clone()
                        elif visit_id == 41: taps_r1[2] = stacks[1][num_blocks[1]].clone()

                    attn_ps[r], msgs[r] = self._layer_attn_partial(
                        r, l, self.states[r][visit_id], stacks[r], num_blocks[r],
                        inputs[r], banks[r] if looped else None, start_pos, None
                    )

            # Each P2P commit is enqueued for rank 0 then immediately rank 1 (no host work in between).
            for r in range(2):
                with torch.cuda.device(self.devs[r]), torch.cuda.stream(self.streams[r]):
                    num_blocks[r] = self._commit_attn(r, l, self.states[r][visit_id], stacks[r], num_blocks[r], attn_ps[r])
            moe_ps = [None, None]
            for r in range(2):
                with torch.cuda.device(self.devs[r]), torch.cuda.stream(self.streams[r]):
                    moe_ps[r] = self._layer_mlp_partial(r, l, self.states[r][visit_id], stacks[r], num_blocks[r], msgs[r])
            for r in range(2):
                with torch.cuda.device(self.devs[r]), torch.cuda.stream(self.streams[r]):
                    self._commit_moe(r, l, self.states[r][visit_id], stacks[r], num_blocks[r], moe_ps[r])
            for r in range(2):
                with torch.cuda.device(self.devs[r]), torch.cuda.stream(self.streams[r]):
                    inputs[r] = self._layer_finish(r, visit_id, l, self.states[r][visit_id], stacks[r], num_blocks[r])

        # Compute logits (only last row for prefill if requested, else all M rows)
        local_logits = [None, None]
        for r in range(2):
            with torch.cuda.device(self.devs[r]), torch.cuda.stream(self.streams[r]):
                fn = inputs[r][0]
                h_lm = fn[-1:] if last_logit_only else fn
                lm_q, lm_s = self.ranks[r]["lm_head"]
                local_logits[r] = _lin_w8(h_lm, lm_q, lm_s).float()

        aux = None
        if return_aux:
            with torch.cuda.device(self.devs[1]), torch.cuda.stream(self.streams[1]):
                aux = torch.stack([taps_r1[0], taps_r1[1], taps_r1[2], inputs[1][0].float()], dim=1).contiguous()

        self.streams[0].synchronize()
        self.streams[1].synchronize()
        assert self._p2p_to[0].item() == 0 and self._p2p_to[1].item() == 0, "P2P AllReduce timed out in eager!"

        logits = torch.cat([local_logits[0].to(self.devs[1]), local_logits[1]], dim=-1)
        logits = cfg.logit_softcap * torch.tanh(logits / cfg.logit_softcap)
        if return_aux:
            return logits, aux
        return logits

    @torch.inference_mode()
    def _capture_tp2_graphs(self, M: int):
        # Save live KV & sconv state before warmup
        self.snapshot_all_conv()
        saved_kv = [[], []]
        for r in range(2):
            with torch.cuda.device(self.devs[r]):
                for st in self.states[r]:
                    saved_kv[r].append((st.k_cache[:M].clone(), st.v_cache[:M].clone()))

        # 2 full lockstep warmup passes on self.streams[0/1] so PyTorch allocator pools are primed
        dummy_toks = torch.zeros((M,), dtype=torch.long)
        for _ in range(2):
            self.forward_tokens_eager(dummy_toks, 0, return_aux=True, last_logit_only=False)

        # Restore live KV & sconv state cleanly (P2P seq/flags remain synchronized!)
        for r in range(2):
            with torch.cuda.device(self.devs[r]), torch.cuda.stream(self.streams[r]):
                self._conv_slabs[r][0].copy_(self._conv_slabs[r][1])
                for vid, st in enumerate(self.states[r]):
                    st.k_cache[:M].copy_(saved_kv[r][vid][0])
                    st.v_cache[:M].copy_(saved_kv[r][vid][1])
        self.streams[0].synchronize()
        self.streams[1].synchronize()

        # Allocate static graph I/O buffers & capture g0 then g1 (no GPU execution during capture)
        s_toks = [torch.zeros((M,), device=self.devs[r], dtype=torch.long) for r in range(2)]
        s_pos  = [torch.zeros((1,), device=self.devs[r], dtype=torch.int32) for r in range(2)]
        graphs, vals_out, idxs_out, tvals_out, tidxs_out, aux_r = [None, None], [None, None], [None, None], [None, None], [None, None], [None, None]

        for r in range(2):
            with torch.cuda.device(self.devs[r]):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=self.streams[r]):
                    mv, mi, tv, ti, ax = self._run_rank_for_capture(r, s_toks[r], s_pos[r], capture_aux=(r == 1 or M > 1))  # rank-0 aux only feeds the TP=2 drafter
                graphs[r] = g
                vals_out[r] = mv
                idxs_out[r] = mi
                tvals_out[r] = tv
                tidxs_out[r] = ti
                aux_r[r] = ax

        self._graphs[M] = {
            "g": graphs, "toks": s_toks, "pos": s_pos,
            "vals": vals_out, "idxs": idxs_out,
            "top_vals": tvals_out, "top_idxs": tidxs_out,
            "aux": aux_r[1], "aux_r": aux_r,
        }

    @torch.inference_mode()
    def forward_greedy_tp2(self, token_ids_list: List[int], start_pos: int) -> Tuple[List[int], torch.Tensor]:
        M = len(token_ids_list)
        if M not in self._graphs:
            self._capture_tp2_graphs(M)
        gd = self._graphs[M]

        t_cpu = torch.tensor(token_ids_list, dtype=torch.long) if M > 1 else None
        for r in range(2):
            with torch.cuda.device(self.devs[r]), torch.cuda.stream(self.streams[r]):
                if M == 1:
                    gd["toks"][r].fill_(token_ids_list[0])
                else:
                    gd["toks"][r].copy_(t_cpu, non_blocking=True)
                gd["pos"][r].fill_(start_pos)
                gd["g"][r].replay()

        self.streams[0].synchronize()
        self.streams[1].synchronize()
        return self._merge_preds(gd, M), gd["aux"]

    def _merge_preds(self, gd: Dict, M: int) -> List[int]:
        v0, v1 = gd["vals"][0].tolist(), gd["vals"][1].tolist()
        i0, i1 = gd["idxs"][0].tolist(), gd["idxs"][1].tolist()
        V0 = self.vocab_split
        return [i0[m] if v0[m] >= v1[m] else (i1[m] + V0) for m in range(M)]


    def _sample_from_sharded_topk(
        self,
        gd: Dict,
        row: int,
        seen_ids: List[int],
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        min_p: float = 0.05,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        generator: Optional[torch.Generator] = None,
        reject_tok: Optional[int] = None,
        prefetched=None,
    ) -> Tuple[int, float]:
        """Exact top-128 (64/rank) sharded vocabulary sampling with logit_softcap, penalties, top_k, min_p, top_p."""
        if prefetched is not None:
            v0, i0, v1, i1 = prefetched[0][row], prefetched[1][row], prefetched[2][row], prefetched[3][row]
        else:
            v0 = gd['top_vals'][0][row].cpu().float()
            i0 = gd['top_idxs'][0][row].cpu().long()
            v1 = gd['top_vals'][1][row].cpu().float()
            i1 = gd['top_idxs'][1][row].cpu().long() + self.vocab_split

        vals = torch.cat([v0, v1], dim=0)
        idxs = torch.cat([i0, i1], dim=0)
        sc = float(getattr(self.cfg, "logit_softcap", 0.0) or 0.0)
        if sc > 0.0:
            vals = sc * torch.tanh(vals / sc)

        if seen_ids and (repetition_penalty != 1.0 or presence_penalty != 0.0):
            seen_set = seen_ids if isinstance(seen_ids, set) else set(seen_ids)
            mask = torch.tensor([int(t) in seen_set for t in idxs.tolist()], dtype=torch.bool)
            if mask.any():
                if repetition_penalty != 1.0:
                    rp = float(repetition_penalty)
                    v_sel = vals[mask]
                    vals[mask] = torch.where(v_sel > 0.0, v_sel / rp, v_sel * rp)
                if presence_penalty != 0.0:
                    vals[mask] = vals[mask] - float(presence_penalty)

        # Sort descending across merged 128 candidates
        vals, order = torch.sort(vals, descending=True)
        idxs = idxs[order]

        if temperature <= 0.0:
            return int(idxs[0].item()), 1.0

        k_eff = int(top_k) if (top_k is not None and int(top_k) > 0) else vals.numel()
        k_eff = max(1, min(k_eff, vals.numel()))
        vals = vals[:k_eff]
        idxs = idxs[:k_eff]

        scaled = vals / max(float(temperature), 1e-5)
        probs = torch.softmax(scaled - scaled[0], dim=-1)

        if min_p is not None and float(min_p) > 0.0:
            thresh = float(min_p) * float(probs[0].item())
            keep = probs >= thresh
            keep[0] = True
            probs = probs[keep]
            idxs = idxs[keep]

        if top_p is not None and 0.0 < float(top_p) < 1.0 and probs.numel() > 1:
            csum = torch.cumsum(probs, dim=-1)
            keep = (csum - probs) < float(top_p)
            keep[0] = True
            probs = probs[keep]
            idxs = idxs[keep]

        probs = probs / probs.sum().clamp(min=1e-12)
        p_reject_tok = 0.0
        if reject_tok is not None:
            hit = (idxs == int(reject_tok)).nonzero(as_tuple=False)
            if hit.numel() > 0:
                pos_r = int(hit[0].item())
                p_reject_tok = float(probs[pos_r].item())
                probs = probs.clone()
                probs[pos_r] = 0.0
                s = float(probs.sum().item())
                if s <= 1e-12:
                    # Target distribution puts ~100% mass on the rejected token
                    return int(reject_tok), p_reject_tok
                probs = probs / s

        choice = int(torch.multinomial(probs, 1, generator=generator).item())
        return int(idxs[choice].item()), p_reject_tok

    @torch.inference_mode()
    def prefill(self, prompt_ids: List[int], drafter=None, chunk_size: int = 1024) -> Tuple[int, Optional[torch.Tensor]]:
        """Reset, then run the prompt in 256-token chunks (with a drafter: also store its context KV).
        Returns (first generated token, last feature row for DSpark or None)."""
        self.reset_cache()
        if drafter is not None:
            drafter.reset_cache()
        prompt_t = torch.tensor(prompt_ids, dtype=torch.long)
        logits, last_feat = None, None
        for i in range(0, len(prompt_ids), chunk_size):
            sub = prompt_t[i:i + chunk_size]
            if drafter is None:
                logits = self.forward_tokens_eager(sub, self.pos, return_aux=False, last_logit_only=True)
            else:
                logits, aux = self.forward_tokens_eager(sub, self.pos, return_aux=True, last_logit_only=True)
                pos_t = torch.arange(self.pos, self.pos + sub.numel(), device=self.dev_io, dtype=torch.long)
                drafter.store_context_kv(aux, pos_t)
                last_feat = aux[-1:]
            self.pos += sub.numel()
        return int(torch.argmax(logits[-1]).item()), last_feat

    def _prefix_tensors(self, drafter):
        """Every tensor that carries a prefilled prefix, with the number of leading rows that matter (None = all)."""
        out = []
        for r in range(2):
            out.append((self._conv_slabs[r][0], None))
            for st in self.states[r]:
                n = None if st.is_swa else self.pos
                out += [(st.k_cache, n), (st.v_cache, n)]
            if drafter is not None:
                for i, (kc, vc) in enumerate(zip(drafter.k_caches[r], drafter.v_caches[r])):
                    n = None if i in drafter.local_layers else self.pos
                    out += [(kc, n), (vc, n)]
        return out

    @torch.inference_mode()
    def save_prefix(self, path: str, first_tok: int, last_feat: Optional[torch.Tensor] = None, drafter=None):
        """Write the state left by prefill() to one file, so the same prefix can be restored without re-running it.
        shortcut: one torch.save of CPU copies (about 5 GB of host RAM at 262k); stream per tensor if RAM gets tight."""
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        torch.save({"pos": self.pos, "first_tok": first_tok,
                    "last_feat": None if last_feat is None else last_feat.cpu(),
                    "t": [(t if n is None else t[:n]).cpu() for t, n in self._prefix_tensors(drafter)]}, path)

    @torch.inference_mode()
    def load_prefix(self, path: str, drafter=None) -> Tuple[int, Optional[torch.Tensor]]:
        """Restore a save_prefix() file into the existing cache tensors (captured graphs keep their pointers).
        Returns the `resume` argument for generate() / generate_dspark(). Same model, config and drafter as the save."""
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        d = torch.load(path, mmap=True)
        self.pos = int(d["pos"])
        dst = self._prefix_tensors(drafter)
        assert len(dst) == len(d["t"]), "prefix file was saved with a different engine/drafter layout"
        for (t, n), src in zip(dst, d["t"]):
            (t if n is None else t[:n]).copy_(src)
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        lf = d["last_feat"]
        return int(d["first_tok"]), None if lf is None else lf.to(self.dev_io)


    def snapshot_prefix(self, first_tok: int, last_feat: Optional[torch.Tensor], drafter=None) -> Dict:
        """In-memory CPU snapshot of current KV + sconv + drafter state for fast multi-turn prefix reuse."""
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        tensors = []
        for t, n in self._prefix_tensors(drafter):
            src = t if n is None else t[:n]
            tensors.append(src.detach().cpu().clone())
        return {
            "pos": int(self.pos),
            "first_tok": int(first_tok),
            "last_feat": None if last_feat is None else last_feat.detach().cpu().clone(),
            "t": tensors,
        }

    def restore_prefix(self, snap: Dict, drafter=None) -> Tuple[int, Optional[torch.Tensor]]:
        """Restore an in-memory snapshot_prefix() dict into existing cache tensors (preserves graph pointers)."""
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        self.pos = int(snap["pos"])
        dst = self._prefix_tensors(drafter)
        assert len(dst) == len(snap["t"]), "prefix snapshot layout mismatch"
        for (t, n), src in zip(dst, snap["t"]):
            (t if n is None else t[:n]).copy_(src, non_blocking=True)
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        lf = snap["last_feat"]
        return int(snap["first_tok"]), None if lf is None else lf.to(self.dev_io)

    @torch.inference_mode()
    def generate(self, prompt_ids: List[int], max_new_tokens: int = 128, resume=None, on_tokens=None) -> Tuple[List[int], float]:
        """resume: the tuple from load_prefix() / prefill(); the prompt is then not run again."""
        next_tok = resume[0] if resume is not None else self.prefill(prompt_ids)[0]
        generated = [next_tok]
        if on_tokens is not None:
            on_tokens([next_tok])

        if self.use_cuda_graph and 1 not in self._graphs:
            self._capture_tp2_graphs(1)

        if max_new_tokens > 1 and next_tok != self.cfg.eos_token_id:
            preds, _ = self.forward_greedy_tp2([next_tok], self.pos)
            self.pos += 1
            next_tok = preds[0]
            generated.append(next_tok)
            if on_tokens is not None:
                on_tokens([next_tok])

        t0 = time.perf_counter()
        timed_toks = 0
        while len(generated) < max_new_tokens and next_tok != self.cfg.eos_token_id:
            preds, _ = self.forward_greedy_tp2([next_tok], self.pos)
            self.pos += 1
            next_tok = preds[0]
            generated.append(next_tok)
            if on_tokens is not None:
                on_tokens([next_tok])
            timed_toks += 1

        dt = max(time.perf_counter() - t0, 1e-6)
        return generated, timed_toks / dt

    @torch.inference_mode()
    def generate_dspark(
        self, prompt_ids: List[int], drafter, max_new_tokens: int = 128, num_draft: int = 5, resume=None, on_tokens=None
    ) -> Tuple[List[int], float, float]:
        assert 1 <= num_draft <= self.max_spec_m - 1
        anchor_tok, last_feat = resume if resume is not None else self.prefill(prompt_ids, drafter)
        generated = [anchor_tok]
        if on_tokens is not None:
            on_tokens([anchor_tok])
        if anchor_tok == self.cfg.eos_token_id or max_new_tokens <= 1:
            return generated, 0.0, 1.0

        M_verify = num_draft + 1
        if M_verify not in self._graphs:
            self._capture_tp2_graphs(M_verify)
        gd = self._graphs[M_verify]
        tp2_draft = hasattr(drafter, "launch")  # Inkling2DSparkTP2Drafter: sharded, dual-GPU graphs
        aux_buf = gd["aux"]  # static [M_verify, 4, D] verify output, read in-graph by the drafter
        # Seed row 0 with the last prompt feature: step 1 (n_commit=1) re-stores it and uses it as last_feat.
        for r in (range(2) if tp2_draft else [1]):
            with torch.cuda.device(self.devs[r]):
                gd["aux_r"][r][0].copy_(last_feat[0].to(self.devs[r]))
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        drafter.warm_step_graphs(num_draft, gd["aux_r"] if tp2_draft else aux_buf,
                                 self.pos, self.pos + max_new_tokens + M_verify)
        n_commit = 1

        # Synchronize default stream on GPU 1 with drafter before timing
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        t0 = time.perf_counter()
        timed_toks = 0
        steps = 0

        while len(generated) < max_new_tokens and anchor_tok != self.cfg.eos_token_id:
            if tp2_draft:
                # draft graphs and verify graphs share self.streams: tokens move device-to-device, one sync per step
                d_out = drafter.launch(anchor_tok, self.pos, num_draft, n_commit, gd["aux_r"], self.streams)
                self.snapshot_all_conv()
                for r in range(2):
                    with torch.cuda.device(self.devs[r]), torch.cuda.stream(self.streams[r]):
                        gd["toks"][r][0:1].fill_(anchor_tok)
                        gd["toks"][r][1:].copy_(d_out[r])
                        gd["pos"][r].fill_(self.pos)
                        gd["g"][r].replay()
                self.streams[0].synchronize()
                self.streams[1].synchronize()
                draft_toks = d_out[1].tolist()
                target_preds = self._merge_preds(gd, M_verify)
            else:
                draft_toks = drafter.draft_block(anchor_tok, self.pos, None, num_draft=num_draft,
                                                 ctx_feats=aux_buf, n_commit=n_commit)
                self.snapshot_all_conv()
                target_preds, _ = self.forward_greedy_tp2([anchor_tok, *draft_toks], self.pos)

            n_accept = 0
            for i in range(num_draft):
                if target_preds[i] == draft_toks[i]:
                    n_accept += 1
                else:
                    break

            n_commit = n_accept + 1
            if n_commit < M_verify:
                self.rollback_all_conv(n_commit)
            self.pos += n_commit  # context KV for these rows is stored by the next draft_block graph

            step_emitted = [*draft_toks[:n_accept], target_preds[n_accept]]
            steps += 1
            hit_eos = False
            emitted_now = []
            for tid in step_emitted:
                generated.append(tid)
                emitted_now.append(tid)
                timed_toks += 1
                if tid == self.cfg.eos_token_id or len(generated) >= max_new_tokens:
                    hit_eos = True
                    break
            if on_tokens is not None and emitted_now:
                on_tokens(emitted_now)
            anchor_tok = target_preds[n_accept]
            if hit_eos:
                break

        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        dt = max(time.perf_counter() - t0, 1e-6)
        return generated, timed_toks / dt, timed_toks / max(steps, 1)


    @torch.inference_mode()
    def forward_sample_tp2(
        self,
        token_ids_list: List[int],
        start_pos: int,
        seen_ids: List[int],
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        min_p: float = 0.05,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[List[int], torch.Tensor]:
        M = len(token_ids_list)
        if M not in self._graphs:
            self._capture_tp2_graphs(M)
        gd = self._graphs[M]

        t_cpu = torch.tensor(token_ids_list, dtype=torch.long) if M > 1 else None
        for r in range(2):
            with torch.cuda.device(self.devs[r]), torch.cuda.stream(self.streams[r]):
                if M == 1:
                    gd["toks"][r].fill_(token_ids_list[0])
                else:
                    gd["toks"][r].copy_(t_cpu, non_blocking=True)
                gd["pos"][r].fill_(start_pos)
                gd["g"][r].replay()

        self.streams[0].synchronize()
        self.streams[1].synchronize()
        if temperature <= 0.0 and repetition_penalty == 1.0 and presence_penalty == 0.0:
            return self._merge_preds(gd, M), gd["aux"]
        out = []
        hist = set(seen_ids) if seen_ids else None
        for m in range(M):
            tok, _ = self._sample_from_sharded_topk(
                gd, m, hist, temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
                repetition_penalty=repetition_penalty, presence_penalty=presence_penalty, generator=generator,
            )
            out.append(tok)
            if hist is not None:
                hist.add(tok)
        return out, gd["aux"]

    @torch.inference_mode()
    def generate_sampled(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 128,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        min_p: float = 0.05,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        seed: Optional[int] = None,
        resume=None,
        on_tokens=None,
        stop_ids=None,
    ) -> Tuple[List[int], float]:
        if temperature <= 0.0 and repetition_penalty == 1.0 and presence_penalty == 0.0 and stop_ids is None:
            return self.generate(prompt_ids, max_new_tokens=max_new_tokens, resume=resume, on_tokens=on_tokens)

        stops = set(stop_ids) if stop_ids is not None else {self.cfg.eos_token_id}
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(int(seed))

        seen = list(prompt_ids)
        if resume is not None:
            next_tok = int(resume[0])
        else:
            # Run prefill and sample first token from the full softcapped logits
            self.reset_cache()
            prompt_t = torch.tensor(prompt_ids, dtype=torch.long)
            logits = None
            for i in range(0, len(prompt_ids), 1024):
                sub = prompt_t[i:i + 1024]
                logits = self.forward_tokens_eager(sub, self.pos, return_aux=False, last_logit_only=True)
                self.pos += sub.numel()
            row_l = logits[-1].float().cpu()
            if seen and (repetition_penalty != 1.0 or presence_penalty != 0.0):
                s_set = set(seen)
                for tid_s in s_set:
                    if 0 <= tid_s < row_l.numel():
                        if repetition_penalty != 1.0:
                            rp = float(repetition_penalty)
                            row_l[tid_s] = row_l[tid_s] / rp if row_l[tid_s] > 0.0 else row_l[tid_s] * rp
                        if presence_penalty != 0.0:
                            row_l[tid_s] = row_l[tid_s] - float(presence_penalty)
            if temperature <= 0.0:
                next_tok = int(row_l.argmax().item())
            else:
                tv, ti = torch.topk(row_l, max(1, min(int(top_k) if top_k and top_k > 0 else 128, 128)))
                sc_v = tv / max(float(temperature), 1e-5)
                pr = torch.softmax(sc_v - sc_v[0], dim=-1)
                if min_p and float(min_p) > 0.0:
                    kp = pr >= (float(min_p) * float(pr[0].item()))
                    kp[0] = True
                    pr, ti = pr[kp], ti[kp]
                if top_p and 0.0 < float(top_p) < 1.0 and pr.numel() > 1:
                    cs = torch.cumsum(pr, dim=-1)
                    kp = (cs - pr) < float(top_p)
                    kp[0] = True
                    pr, ti = pr[kp], ti[kp]
                pr = pr / pr.sum().clamp(min=1e-12)
                next_tok = int(ti[int(torch.multinomial(pr, 1, generator=gen).item())].item())

        generated = [next_tok]
        seen.append(next_tok)
        if on_tokens is not None:
            on_tokens([next_tok])

        if self.use_cuda_graph and 1 not in self._graphs:
            self._capture_tp2_graphs(1)

        t0 = time.perf_counter()
        timed_toks = 0
        while len(generated) < max_new_tokens and next_tok not in stops:
            preds, _ = self.forward_sample_tp2(
                [next_tok], self.pos, seen,
                temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
                repetition_penalty=repetition_penalty, presence_penalty=presence_penalty, generator=gen,
            )
            self.pos += 1
            next_tok = preds[0]
            generated.append(next_tok)
            seen.append(next_tok)
            if on_tokens is not None:
                on_tokens([next_tok])
            timed_toks += 1

        dt = max(time.perf_counter() - t0, 1e-6)
        return generated, timed_toks / dt

    @torch.inference_mode()
    def generate_dspark_sampled(
        self,
        prompt_ids: List[int],
        drafter,
        max_new_tokens: int = 128,
        num_draft: int = 6,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        min_p: float = 0.05,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        seed: Optional[int] = None,
        resume=None,
        on_tokens=None,
        stop_ids=None,
    ) -> Tuple[List[int], float, float]:
        """Speculative DSpark with exact stochastic rejection sampling (T > 0) or bit-exact greedy (T <= 0)."""
        if temperature <= 0.0 and repetition_penalty == 1.0 and presence_penalty == 0.0 and stop_ids is None:
            return self.generate_dspark(
                prompt_ids, drafter, max_new_tokens=max_new_tokens, num_draft=num_draft, resume=resume, on_tokens=on_tokens
            )

        assert 1 <= num_draft <= self.max_spec_m - 1
        stops = set(stop_ids) if stop_ids is not None else {self.cfg.eos_token_id}
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(int(seed))

        anchor_tok, last_feat = resume if resume is not None else self.prefill(prompt_ids, drafter)
        anchor_tok = int(anchor_tok)
        generated = [anchor_tok]
        seen = list(prompt_ids) + [anchor_tok]
        if on_tokens is not None:
            on_tokens([anchor_tok])
        if anchor_tok in stops or max_new_tokens <= 1:
            return generated, 0.0, 1.0

        M_verify = num_draft + 1
        if M_verify not in self._graphs:
            self._capture_tp2_graphs(M_verify)
        gd = self._graphs[M_verify]
        tp2_draft = hasattr(drafter, "launch")
        aux_buf = gd["aux"]
        for r in (range(2) if tp2_draft else [1]):
            with torch.cuda.device(self.devs[r]):
                gd["aux_r"][r][0].copy_(last_feat[0].to(self.devs[r]))
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        drafter.warm_step_graphs(
            num_draft, gd["aux_r"] if tp2_draft else aux_buf, self.pos, self.pos + max_new_tokens + M_verify
        )
        n_commit = 1

        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        t0 = time.perf_counter()
        timed_toks = 0
        steps = 0

        while len(generated) < max_new_tokens and anchor_tok not in stops:
            if tp2_draft:
                d_out = drafter.launch(anchor_tok, self.pos, num_draft, n_commit, gd["aux_r"], self.streams)
                self.snapshot_all_conv()
                for r in range(2):
                    with torch.cuda.device(self.devs[r]), torch.cuda.stream(self.streams[r]):
                        gd["toks"][r][0:1].fill_(anchor_tok)
                        gd["toks"][r][1:].copy_(d_out[r])
                        gd["pos"][r].fill_(self.pos)
                        gd["g"][r].replay()
                self.streams[0].synchronize()
                self.streams[1].synchronize()
                draft_toks = d_out[1].tolist()
            else:
                draft_toks = drafter.draft_block(
                    anchor_tok, self.pos, None, num_draft=num_draft, ctx_feats=aux_buf, n_commit=n_commit
                )
                self.snapshot_all_conv()
                if M_verify not in self._graphs:
                    self._capture_tp2_graphs(M_verify)
                gd = self._graphs[M_verify]
                t_cpu = torch.tensor([anchor_tok, *draft_toks], dtype=torch.long)
                for r in range(2):
                    with torch.cuda.device(self.devs[r]), torch.cuda.stream(self.streams[r]):
                        gd["toks"][r].copy_(t_cpu, non_blocking=True)
                        gd["pos"][r].fill_(self.pos)
                        gd["g"][r].replay()
                self.streams[0].synchronize()
                self.streams[1].synchronize()

            # Exact speculative rejection sampling against target top-128 distribution
            n_accept = 0
            bonus_tok = None
            hist_step = list(seen)
            for i in range(num_draft):
                dtok = int(draft_toks[i])
                cand_tok, p_dtok = self._sample_from_sharded_topk(
                    gd, i, hist_step,
                    temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
                    repetition_penalty=repetition_penalty, presence_penalty=presence_penalty,
                    generator=gen, reject_tok=dtok,
                )
                u = float(torch.rand((), generator=gen).item()) if temperature > 0.0 else (1.0 if cand_tok == dtok else 2.0)
                if p_dtok >= 1.0 or u < p_dtok:
                    n_accept += 1
                    hist_step.append(dtok)
                else:
                    bonus_tok = cand_tok
                    break

            if bonus_tok is None:
                # All num_draft tokens accepted -> sample bonus token from row num_draft
                bonus_tok, _ = self._sample_from_sharded_topk(
                    gd, num_draft, hist_step,
                    temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
                    repetition_penalty=repetition_penalty, presence_penalty=presence_penalty,
                    generator=gen,
                )

            n_commit = n_accept + 1
            if n_commit < M_verify:
                self.rollback_all_conv(n_commit)
            self.pos += n_commit

            step_emitted = [*[int(x) for x in draft_toks[:n_accept]], int(bonus_tok)]
            steps += 1
            hit_eos = False
            emitted_now = []
            for tid in step_emitted:
                generated.append(tid)
                seen.append(tid)
                emitted_now.append(tid)
                timed_toks += 1
                if tid in stops or len(generated) >= max_new_tokens:
                    hit_eos = True
                    break
            if on_tokens is not None and emitted_now:
                on_tokens(emitted_now)
            anchor_tok = int(bonus_tok)
            if hit_eos:
                break

        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        dt = max(time.perf_counter() - t0, 1e-6)
        return generated, timed_toks / dt, timed_toks / max(steps, 1)
