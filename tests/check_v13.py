"""v13 kernel gate (2x T4). Run after rebuilding: python check_v13.py
Bit-exact vs the v12 composition where the math is unchanged; tolerance where rounding moved (rel, attn_res)."""
import torch
import torch.nn.functional as F
import loopt4_ext

torch.manual_seed(0)
assert loopt4_ext.enable_p2p_access(0, 1)
d0, d1 = torch.device("cuda:0"), torch.device("cuda:1")
D = 2304

# 1. fused p2p allreduce + short-conv + residual accumulate + hist  ==  fp16 sum -> static_short_conv4 -> stack.add_
for M, src_dt in ((1, torch.float16), (7, torch.float32), (7, torch.float16), (256, torch.float32)):
    parts = [torch.randn(M, D, device=d, dtype=src_dt) for d in (d0, d1)]
    w = torch.randn(D, 4, dtype=torch.float16)
    st0 = torch.randn(D, 3)
    stack0 = torch.randn(M, D)
    stage = [torch.zeros(256 * D, device=d, dtype=torch.float16) for d in (d0, d1)]
    flag = [torch.zeros(16, device=d, dtype=torch.int32) for d in (d0, d1)]
    seq = [torch.zeros(16, device=d, dtype=torch.int32) for d in (d0, d1)]
    to = [torch.zeros(1, device=d, dtype=torch.int32) for d in (d0, d1)]
    outs, states, hists = [], [], []
    for d in (d0, d1):
        outs.append(stack0.to(d))
        states.append(st0.to(d))
        hists.append(torch.zeros(8, 3000, device=d, dtype=torch.float16)[:, :D] if 1 < M <= 8 else None)
    for r, d in enumerate((d0, d1)):  # rank 0 spins on-GPU until rank 1 is enqueued
        with torch.cuda.device(d):
            loopt4_ext.p2p_allreduce_sconv(parts[r], stage[1 - r][: M * D], stage[r][: M * D], flag[1 - r], flag[r],
                                           seq[r], to[r], w.to(d), states[r], outs[r], True, hist=hists[r])
    torch.cuda.synchronize(d0); torch.cuda.synchronize(d1)
    assert to[0].item() == 0 and to[1].item() == 0, "p2p timeout"
    with torch.cuda.device(d1):
        summed = parts[0].to(d1).half() + parts[1].half()
        ref_state = st0.to(d1)
        ref = stack0.to(d1)
        ref.add_(loopt4_ext.static_short_conv4(summed, w.to(d1), ref_state, True))
    for r in range(2):
        assert torch.equal(outs[r].to(d1), ref), f"allreduce_sconv out mismatch M={M} {src_dt} rank {r}"
        assert torch.equal(states[r].to(d1), ref_state), f"allreduce_sconv state mismatch M={M} rank {r}"
        if hists[r] is not None:
            assert torch.equal(hists[r][:M].to(d1), summed), f"allreduce_sconv hist mismatch M={M}"

# 2. argmax exchange: both ranks agree on (val desc, idx asc)
stage = [torch.zeros(4, device=d, dtype=torch.int32) for d in (d0, d1)]
flag = [torch.zeros(1, device=d, dtype=torch.int32) for d in (d0, d1)]
seq = [torch.zeros(1, device=d, dtype=torch.int32) for d in (d0, d1)]
to = [torch.zeros(1, device=d, dtype=torch.int32) for d in (d0, d1)]
for v0, v1, want in ((1.0, 2.0, 1000 + 7), (3.0, 2.0, 5), (2.0, 2.0, 5)):
    outs = [torch.zeros(1, device=d, dtype=torch.long) for d in (d0, d1)]
    for r, (d, v) in enumerate(((d0, v0), (d1, v1))):
        with torch.cuda.device(d):
            loopt4_ext.p2p_argmax_exchange(torch.tensor([v], device=d), torch.tensor([5 if r == 0 else 7], device=d),
                                           0 if r == 0 else 1000, stage[1 - r], stage[r], flag[1 - r], flag[r],
                                           seq[r], to[r], outs[r])
    torch.cuda.synchronize(d0); torch.cuda.synchronize(d1)
    assert outs[0].item() == outs[1].item() == want, (v0, v1, outs[0].item(), outs[1].item())

# 3. router top-8 == serial reference (sigmoid, +bias, first strict max)
dev = d0
for M in (1, 7):
    logits = torch.randn(M, 128, device=dev)
    bias = torch.randn(128, device=dev) * 0.1
    logits[:, 3] = logits[:, 9]; bias[3] = bias[9]  # force an exact tie
    ids, wts = loopt4_ext.moe_router_top8(logits, bias, 8.0)
    s = (torch.sigmoid(logits) + bias).cpu()
    for m in range(M):
        sc = s[m].clone(); ref = []
        for _ in range(8):
            i = int(torch.argmax(sc)); ref.append(i); sc[i] = -1e30  # torch.argmax returns the first max
        assert ids[m].tolist() == ref, f"router top8 mismatch M={M} row {m}: {ids[m].tolist()} vs {ref}"
    assert torch.isfinite(wts).all()

# 4. fused rel/sink vs the GEMM path (tolerance: rounding moved off cuBLAS)
for M, is_global in ((1, False), (7, True)):
    x = torch.randn(M, D, device=dev, dtype=torch.float16)
    w_rs = torch.randn(204, D, device=dev, dtype=torch.float16) * 0.02
    scale = torch.rand(12, 16, device=dev) + 0.5
    proj = torch.randn(16, 1024, device=dev, dtype=torch.float16) * 0.1
    rel, sink = loopt4_ext.rel_bias_sink_fused(x, w_rs, scale, proj, 9000, None, is_global, 8.0, 8192.0, 0.1)
    rs = F.linear(x, w_rs)
    rc = loopt4_ext.rel_l2_clip_scale(rs[:, :192], scale, 9000, None, is_global, 8.0, 8192.0, 0.1)
    ref_rel = torch.matmul(rc, proj)
    assert (rel.float() - ref_rel.float()).abs().max().item() < 2e-2, "rel_bias_sink_fused rel mismatch"
    assert (sink - rs[:, 192:].float()).abs().max().item() < 1e-2, "rel_bias_sink_fused sink mismatch"

# 5. attn_res single-pass vs torch reference
for M, nb in ((1, 1), (7, 5), (7, 6)):
    bs = torch.randn(nb, M, D, device=dev)
    q = torch.randn(D, device=dev)
    nw = torch.rand(D, device=dev, dtype=torch.float16) + 0.5
    got = loopt4_ext.attn_res_fp32(bs, q, nw, 1e-6)
    inv = torch.rsqrt(bs.square().mean(-1, keepdim=True) + 1e-6)
    alpha = torch.softmax(((bs * q).sum(-1, keepdim=True) * inv) / 48.0, dim=0)
    xr = (alpha * bs * inv).sum(0)
    ref = (xr * torch.rsqrt(xr.square().mean(-1, keepdim=True) + 1e-6)).half() * nw
    assert (got[0].float() - ref.float()).abs().max().item() < 2e-2, f"attn_res mismatch M={M} nb={nb}"

print("v13 kernel gate: PASS")
