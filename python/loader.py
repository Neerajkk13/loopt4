import os
import torch
from dataclasses import dataclass
from typing import Dict, Optional
from .config import Inkling2MiniConfig

@dataclass
class LayerWeights:
    layer_idx: int
    device: torch.device
    is_nvfp4: bool
    is_global: bool

    attn_norm: torch.Tensor
    mlp_norm: torch.Tensor

    w_q: torch.Tensor
    w_k: torch.Tensor
    w_v: torch.Tensor
    w_gate: torch.Tensor
    w_o: torch.Tensor
    w_r: torch.Tensor
    w_sink: torch.Tensor
    q_l2_scale: torch.Tensor
    rel_l2_scale: torch.Tensor
    rel_proj: torch.Tensor

    attn_sconv_w: torch.Tensor
    mlp_sconv_w: torch.Tensor
    k_sconv_w: Optional[torch.Tensor] = None
    v_sconv_w: Optional[torch.Tensor] = None
    k_sconv_static: Optional[torch.Tensor] = None
    k_sconv_wproj: Optional[torch.Tensor] = None
    v_sconv_static: Optional[torch.Tensor] = None
    v_sconv_wproj: Optional[torch.Tensor] = None

    ctrl_down: Optional[torch.Tensor] = None
    ctrl_gf: Optional[torch.Tensor] = None

    router_w: torch.Tensor = None
    router_bias: Optional[torch.Tensor] = None

    w_gate_up: torch.Tensor = None
    s_gate_up: torch.Tensor = None
    outer_gu: Optional[torch.Tensor] = None
    w_down: torch.Tensor = None
    s_down: torch.Tensor = None
    outer_down: Optional[torch.Tensor] = None


def load_real_inkling2_safetensors(
    checkpoint_dir: str,
    cfg: Inkling2MiniConfig,
    num_gpus: int = 2,
    w13_layout: str = "interleaved",
) -> Dict:
    from safetensors import safe_open

    st_path = os.path.join(checkpoint_dir, "model-00001-of-00001.safetensors")
    if not os.path.exists(st_path):
        st_path = os.path.join(checkpoint_dir, "model.safetensors")

    io_dev   = torch.device("cuda:1" if num_gpus >= 2 else "cuda:0")
    core_dev = torch.device("cuda:0")
    weights: Dict = {
        "io_dev": io_dev,
        "core_dev": core_dev,
        "layers": {},
        "attn_queries": {},
        "mlp_queries": {},
    }

    with safe_open(st_path, framework="pt", device="cpu") as f:
        def get_t(key: str, dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
            return f.get_tensor(key).to(device=dev, dtype=dtype).contiguous()

        def get_u8(key: str, dev: torch.device) -> torch.Tensor:
            return f.get_tensor(key).view(torch.uint8).to(device=dev).contiguous()

        weights["embed_tokens"] = get_t("model.llm.embed.weight", io_dev, torch.float16)
        weights["embed_norm"]   = get_t("model.llm.embed_norm.weight", io_dev, torch.float32)
        weights["final_norm"]   = get_t("model.llm.norm.weight", io_dev, torch.float16)
        weights["lm_head"]      = f.get_tensor("model.llm.unembed.weight")[:cfg.usable_vocab_size].to(
            device=io_dev, dtype=torch.float16
        ).contiguous()
        weights["output_query"] = get_t("model.llm.attn_res.output_query", io_dev, torch.float32)

        for q_idx in range(cfg.num_hidden_layers - 1):
            dev = torch.device(cfg.layer_device(q_idx + 1, num_gpus))
            weights["attn_queries"][q_idx] = get_t(f"model.llm.attn_res.attn_queries.{q_idx}", dev, torch.float32)

        for l in range(cfg.num_hidden_layers):
            dev = torch.device(cfg.layer_device(l, num_gpus))
            weights["mlp_queries"][l] = get_t(f"model.llm.attn_res.mlp_queries.{l}", dev, torch.float32)

        q_am = get_t("model.llm.middle_cycle_cross_pass_queries", core_dev, torch.float32).view(-1, 2, cfg.hidden_size)
        q_kv = get_t("model.llm.middle_cycle_cross_pass_kv_queries", core_dev, torch.float32).view(-1, 2, cfg.hidden_size)
        weights["message_queries"] = torch.stack(
            (q_am[:, 0], q_kv[:, 0], q_kv[:, 1], q_am[:, 1]), dim=1
        ).contiguous()

        for l in range(cfg.num_hidden_layers):
            dev = torch.device(cfg.layer_device(l, num_gpus))
            lp = f"model.llm.layers.{l}."
            is_nvfp4  = (l < cfg.nvfp4_layer_end)
            is_global = (l in cfg.global_layer_ids)

            if is_global:
                attn_norm = torch.stack([
                    get_t(lp + "q_input_norm.weight", dev, torch.float16),
                    get_t(lp + "k_input_norm.weight", dev, torch.float16),
                    get_t(lp + "v_input_norm.weight", dev, torch.float16),
                ], dim=0).contiguous()
            else:
                attn_norm = get_t(lp + "attn_norm.weight", dev, torch.float16)

            lw = LayerWeights(
                layer_idx=l,
                device=dev,
                is_nvfp4=is_nvfp4,
                is_global=is_global,
                attn_norm=attn_norm,
                mlp_norm=get_t(lp + "mlp_norm.weight", dev, torch.float16),
                w_q=get_t(lp + "attn.wq_du.weight", dev, torch.float16),
                w_k=get_t(lp + "attn.wk_dv.weight", dev, torch.float16),
                w_v=get_t(lp + "attn.wv_dv.weight", dev, torch.float16),
                w_gate=get_t(lp + "attn.gate_attn.weight", dev, torch.float16),
                w_o=get_t(lp + "attn.wo_ud.weight", dev, torch.float16),
                w_r=get_t(lp + "attn.wr_du.weight", dev, torch.float16),
                w_sink=get_t(lp + "attn.attn_sink_proj.weight", dev, torch.float32),
                q_l2_scale=get_t(lp + "attn.q_l2_clip.scale", dev, torch.float16),
                rel_l2_scale=get_t(lp + "attn.rel_l2_clip.scale", dev, torch.float32),
                rel_proj=get_t(lp + "attn.rel_logits_proj.proj", dev, torch.float16),
                attn_sconv_w=get_t(lp + "attn_sconv.weight", dev, torch.float16).squeeze(1).contiguous(),
                mlp_sconv_w=get_t(lp + "mlp_sconv.weight", dev, torch.float16).squeeze(1).contiguous(),
                router_w=get_t(lp + "mlp.gate.weight", dev, torch.float32),
                router_bias=get_t(lp + "mlp.gate.bias", dev, torch.float32),
            )

            if is_global:
                lw.k_sconv_static = get_t(lp + "attn.k_sconv.static_w", dev, torch.float16)
                lw.k_sconv_wproj  = get_t(lp + "attn.k_sconv.weight_proj", dev, torch.float32)
                lw.v_sconv_static = get_t(lp + "attn.v_sconv.static_w", dev, torch.float16)
                lw.v_sconv_wproj  = get_t(lp + "attn.v_sconv.weight_proj", dev, torch.float32)
            else:
                lw.k_sconv_w = get_t(lp + "attn.k_sconv.weight", dev, torch.float16).squeeze(1).contiguous()
                lw.v_sconv_w = get_t(lp + "attn.v_sconv.weight", dev, torch.float16).squeeze(1).contiguous()

            if cfg.core_start <= l < cfg.core_end:
                streams = ("attn", "k", "v", "mlp")
                lw.ctrl_down = torch.stack([
                    get_t(lp + f"controllers.{sn}.down_weight", dev, torch.float16) for sn in streams
                ], dim=0).contiguous()
                lw.ctrl_gf = torch.stack([
                    torch.cat([
                        get_t(lp + f"controllers.{sn}.gain_weight", dev, torch.float16),
                        get_t(lp + f"controllers.{sn}.forget_weight", dev, torch.float16),
                    ], dim=0) for sn in streams
                ], dim=0).contiguous()

            w13_cpu = f.get_tensor(lp + "mlp.experts.w13_weight").view(torch.uint8).contiguous()
            s13_cpu = f.get_tensor(lp + "mlp.experts.w13_weight_scale").view(torch.uint8).contiguous()
            if w13_layout == "interleaved":
                w13_cpu = torch.cat([w13_cpu[:, 0::2], w13_cpu[:, 1::2]], dim=1).contiguous()
                s13_cpu = torch.cat([s13_cpu[:, 0::2], s13_cpu[:, 1::2]], dim=1).contiguous()
            elif w13_layout == "swap":
                I = cfg.intermediate_size
                w13_cpu = torch.cat([w13_cpu[:, I:], w13_cpu[:, :I]], dim=1).contiguous()
                s13_cpu = torch.cat([s13_cpu[:, I:], s13_cpu[:, :I]], dim=1).contiguous()

            lw.w_gate_up = w13_cpu.to(dev, non_blocking=True)
            lw.s_gate_up = s13_cpu.to(dev, non_blocking=True)
            del w13_cpu, s13_cpu
            lw.w_down    = get_u8(lp + "mlp.experts.w2_weight", dev)
            lw.s_down    = get_u8(lp + "mlp.experts.w2_weight_scale", dev)

            if is_nvfp4:
                amax13 = get_t(lp + "mlp.experts.w13_weight_amax", dev, torch.float32)
                den13  = get_t(lp + "mlp.experts.w13_weight_outer_scale_denominator", dev, torch.float32)
                lw.outer_gu = (amax13 / den13).contiguous()
                amax2  = get_t(lp + "mlp.experts.w2_weight_amax", dev, torch.float32)
                den2   = get_t(lp + "mlp.experts.w2_weight_outer_scale_denominator", dev, torch.float32)
                lw.outer_down = (amax2 / den2).contiguous()

            weights["layers"][l] = lw

    return weights
