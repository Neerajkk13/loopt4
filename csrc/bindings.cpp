#include <torch/extension.h>
#include <cuda_runtime.h>

namespace loopt4 {

std::tuple<torch::Tensor, torch::Tensor> launch_moe_router_top8(
    torch::Tensor logits, c10::optional<torch::Tensor> gate_bias, double route_scale);

std::tuple<torch::Tensor, torch::Tensor> launch_moe_router_fp16_top8(
    torch::Tensor x_fp16, torch::Tensor w_fp16, c10::optional<torch::Tensor> gate_bias, double route_scale);

torch::Tensor launch_nvfp4_moe_forward(
    torch::Tensor x, torch::Tensor w_gate_up, torch::Tensor s_gate_up, torch::Tensor outer_gu,
    torch::Tensor w_down, torch::Tensor s_down, torch::Tensor outer_down,
    torch::Tensor topk_ids, torch::Tensor topk_weights, double gate_softcap, double up_softcap,
    bool return_fp32);

torch::Tensor launch_mxfp8_moe_forward(
    torch::Tensor x, torch::Tensor w_gate_up, torch::Tensor s_gate_up,
    torch::Tensor w_down, torch::Tensor s_down,
    torch::Tensor topk_ids, torch::Tensor topk_weights, double gate_softcap, double up_softcap,
    bool return_fp32);

torch::Tensor launch_w8a16_linear(
    torch::Tensor x, torch::Tensor w_int8, torch::Tensor w_scale);

torch::Tensor launch_dequant_w8_fp16(
    torch::Tensor w_int8, torch::Tensor w_scale);

torch::Tensor launch_w8a16_add_argmax(
    torch::Tensor x, torch::Tensor w_int8, torch::Tensor w_scale, torch::Tensor base_row);

std::tuple<torch::Tensor, torch::Tensor> launch_w8a16_add_max(
    torch::Tensor x, torch::Tensor w_int8, torch::Tensor w_scale, torch::Tensor base_row);

torch::Tensor launch_attn_res_fp32(
    torch::Tensor block_sums, torch::Tensor queries,
    c10::optional<torch::Tensor> rms_weight, double eps);

torch::Tensor launch_fused_controller_blend(
    torch::Tensor dest, torch::Tensor msg,
    torch::Tensor ctrl_down, torch::Tensor ctrl_gf_t,
    torch::Tensor norm_weight, double eps);

torch::Tensor launch_row_inv_rms(torch::Tensor x, double eps);
torch::Tensor launch_rows_linear_f32(torch::Tensor x, torch::Tensor w);
torch::Tensor launch_rel_l2_clip_scale(
    torch::Tensor r_raw, torch::Tensor rel_scale,
    int64_t start_pos, c10::optional<torch::Tensor> pos_buf,
    bool is_global, double clip_thresh, double log_n_floor, double log_alpha);

torch::Tensor launch_blend_rmsnorm(
    torch::Tensor dest, torch::Tensor msg, torch::Tensor gain_forget,
    torch::Tensor norm_weight, double eps);

torch::Tensor launch_static_short_conv4(
    torch::Tensor x, torch::Tensor weight, torch::Tensor state, bool out_fp32,
    c10::optional<torch::Tensor> out, bool accumulate, c10::optional<torch::Tensor> hist);

torch::Tensor launch_dynamic_short_conv4(
    torch::Tensor x, torch::Tensor static_w, torch::Tensor dyn_w, torch::Tensor state);

torch::Tensor launch_attn_v2_shared_pos(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
                                        torch::Tensor pos_buf, bool is_swa, int64_t window_size);
torch::Tensor launch_hybrid_gqa_attn(
    torch::Tensor q, c10::optional<torch::Tensor> q_scale,
    torch::Tensor k, torch::Tensor v, c10::optional<torch::Tensor> gate,
    torch::Tensor k_cache, torch::Tensor v_cache,
    c10::optional<torch::Tensor> rel_logits, torch::Tensor attn_sink,
    int64_t start_pos, bool is_swa, int64_t window_size,
    double qk_clip_thresh, double rms_eps, double log_n_floor, double log_alpha);

torch::Tensor launch_hybrid_gqa_attn_pos_buf(
    torch::Tensor q, c10::optional<torch::Tensor> q_scale,
    torch::Tensor k, torch::Tensor v, c10::optional<torch::Tensor> gate,
    torch::Tensor k_cache, torch::Tensor v_cache,
    c10::optional<torch::Tensor> rel_logits, torch::Tensor attn_sink,
    torch::Tensor pos_buf, bool is_swa, int64_t window_size,
    double qk_clip_thresh, double rms_eps, double log_n_floor, double log_alpha);

void launch_p2p_allreduce_sconv(
    torch::Tensor local_in, torch::Tensor peer_stage, torch::Tensor local_stage,
    torch::Tensor peer_flag, torch::Tensor local_flag, torch::Tensor local_seq, torch::Tensor timeout_flag,
    torch::Tensor weight, torch::Tensor state, torch::Tensor out, bool accumulate, c10::optional<torch::Tensor> hist);

void launch_p2p_argmax_exchange(
    torch::Tensor val, torch::Tensor idx, int64_t offset,
    torch::Tensor peer_stage, torch::Tensor local_stage,
    torch::Tensor peer_flag, torch::Tensor local_flag, torch::Tensor local_seq, torch::Tensor timeout_flag,
    torch::Tensor out_idx);

std::tuple<torch::Tensor, torch::Tensor> launch_rel_bias_sink_fused(
    torch::Tensor x, torch::Tensor w_rs, torch::Tensor rel_scale, torch::Tensor rel_proj,
    int64_t start_pos, c10::optional<torch::Tensor> pos_buf,
    bool is_global, double clip_thresh, double log_n_floor, double log_alpha);

void launch_p2p_allreduce_fp16(
    torch::Tensor local_data, torch::Tensor peer_stage, torch::Tensor local_stage,
    torch::Tensor peer_flag, torch::Tensor local_flag, torch::Tensor local_seq,
    torch::Tensor timeout_flag);

bool enable_p2p_access(int dev0, int dev1) {
    int can01 = 0, can10 = 0;
    cudaDeviceCanAccessPeer(&can01, dev0, dev1);
    cudaDeviceCanAccessPeer(&can10, dev1, dev0);
    if (can01 && can10) {
        cudaSetDevice(dev0);
        if (cudaDeviceEnablePeerAccess(dev1, 0) == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        cudaSetDevice(dev1);
        if (cudaDeviceEnablePeerAccess(dev0, 0) == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        return true;
    }
    return false;
}

} // namespace loopt4

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("moe_router_fp16_top8",    &loopt4::launch_moe_router_fp16_top8, "Fused FP16-in FP32-accum Top-8 router");
    m.def("moe_router_top8",         &loopt4::launch_moe_router_top8, "FP32 Top-8 sigmoid MoE router");
    m.def("nvfp4_moe_forward",       &loopt4::launch_nvfp4_moe_forward, "Turing TC NVFP4 W4A16 MoE",
          py::arg("x"), py::arg("w_gate_up"), py::arg("s_gate_up"), py::arg("outer_gu"), py::arg("w_down"), py::arg("s_down"), py::arg("outer_down"), py::arg("topk_ids"), py::arg("topk_weights"), py::arg("gate_softcap"), py::arg("up_softcap"), py::arg("return_fp32") = false);
    m.def("mxfp8_moe_forward",       &loopt4::launch_mxfp8_moe_forward, "Turing TC MXFP8 W8A16 MoE",
          py::arg("x"), py::arg("w_gate_up"), py::arg("s_gate_up"), py::arg("w_down"), py::arg("s_down"), py::arg("topk_ids"), py::arg("topk_weights"), py::arg("gate_softcap"), py::arg("up_softcap"), py::arg("return_fp32") = false);
    m.def("w8a16_add_max",           &loopt4::launch_w8a16_add_max, "Fused W8A16 + base add + (max_val, argmax)");
    m.def("w8a16_add_argmax",        &loopt4::launch_w8a16_add_argmax, "Fused W8A16 + base add + argmax");
    m.def("dequant_w8_fp16",         &loopt4::launch_dequant_w8_fp16, "1-pass INT8->FP16 weight dequant");
    m.def("w8a16_linear",            &loopt4::launch_w8a16_linear, "Turing TC W8A16 INT8 linear");
    m.def("attn_res_fp32",           &loopt4::launch_attn_res_fp32, "FP32 Block Attention Residuals");
    m.def("fused_controller_blend",  &loopt4::launch_fused_controller_blend, "Fused MessageController + RMSNorm");
    m.def("row_inv_rms",             &loopt4::launch_row_inv_rms, "Per-row 1/rms, fixed order (batch-size invariant)");
    m.def("rows_linear_f32",         &loopt4::launch_rows_linear_f32, "Per-row fp32 x @ w.T, fixed order");
    m.def("rel_l2_clip_scale",       &loopt4::launch_rel_l2_clip_scale, "Fused RelBias L2-clip + LogScale");
    m.def("blend_rmsnorm",           &loopt4::launch_blend_rmsnorm, "Legacy blend + RMSNorm");
    m.def("static_short_conv4",      &loopt4::launch_static_short_conv4, "Exact Inkling2 static short-conv1d (+fused residual-accumulate / rollback-hist write)",
          py::arg("x"), py::arg("weight"), py::arg("state"), py::arg("out_fp32"),
          py::arg("out") = py::none(), py::arg("accumulate") = false, py::arg("hist") = py::none());
    m.def("dynamic_short_conv4",     &loopt4::launch_dynamic_short_conv4, "Exact Inkling2 dynamic short-conv1d");
    m.def("attn_v2_shared_pos",      &loopt4::launch_attn_v2_shared_pos, "v2 attention, all rows at one position (drafter block)");
    m.def("hybrid_gqa_attn",         &loopt4::launch_hybrid_gqa_attn, "Exact Hybrid SWA-1024 / Global GQA");
    m.def("hybrid_gqa_attn_pos_buf", &loopt4::launch_hybrid_gqa_attn_pos_buf, "CUDA-Graph-safe Hybrid GQA");
    m.def("p2p_allreduce_fp16",      &loopt4::launch_p2p_allreduce_fp16, "CUDA-Graph-safe 2-GPU P2P AllReduce");
    m.def("p2p_allreduce_sconv",     &loopt4::launch_p2p_allreduce_sconv, "Fused P2P AllReduce + short-conv4 + residual + hist",
          py::arg("local_in"), py::arg("peer_stage"), py::arg("local_stage"), py::arg("peer_flag"), py::arg("local_flag"),
          py::arg("local_seq"), py::arg("timeout_flag"), py::arg("weight"), py::arg("state"), py::arg("out"),
          py::arg("accumulate"), py::arg("hist") = py::none());
    m.def("p2p_argmax_exchange",     &loopt4::launch_p2p_argmax_exchange, "CUDA-Graph-safe 2-GPU argmax exchange");
    m.def("rel_bias_sink_fused",     &loopt4::launch_rel_bias_sink_fused, "Fused w_rs GEMV + rel L2-clip + rel proj + sink");
    m.def("enable_p2p_access",       &loopt4::enable_p2p_access, "Enable CUDA P2P between 2xT4");
}
