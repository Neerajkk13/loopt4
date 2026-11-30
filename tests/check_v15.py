"""v15 attention gate (1 GPU): python check_v15.py
v2 attention (M <= 8) vs an fp32 torch reference, and row i of an M-row launch bitwise equal to the M=1 launch."""
import math
import torch
import loopt4_ext

torch.manual_seed(0)
dev = torch.device("cuda:0")
NQ, NKV, W = 12, 4, 1024
CLIP, EPS, LFLOOR, LALPHA = 22.627, 1e-6, 8192.0, 0.1


def call(q, k, v, gate, kc, vc, rel, sink, start, is_swa):
    return loopt4_ext.hybrid_gqa_attn(q, None, k, v, gate, kc, vc, rel, sink, start, is_swa, W, CLIP, EPS, LFLOOR, LALPHA)


def reference(qn, kc, vc, rel, sink, gate, start, M, is_swa):
    S, outs = kc.size(0), []
    for m in range(M):
        p = start + m
        pos = torch.arange(max(0, p - W + 1) if is_swa else 0, p + 1, device=dev)
        slots = (pos & (S - 1)) if is_swa else pos
        K = kc[slots].float().repeat_interleave(3, dim=1)  # [L, 12, 128]
        V = vc[slots].float().repeat_interleave(3, dim=1)
        s = torch.einsum("hd,lhd->hl", qn[m].float(), K) / math.sqrt(128)
        dist = p - pos
        if rel is not None:
            s = s + torch.where(dist < 1024, rel[m].float()[:, dist.clamp(max=1023)], torch.zeros_like(s))
        w = torch.softmax(torch.cat([sink[m][:, None], s], 1), -1)[:, 1:]
        o = torch.einsum("hl,lhd->hd", w, V)
        if gate is not None:
            o = o * torch.sigmoid(gate[m].float())
        outs.append(o)
    return torch.stack(outs)


cases = [  # (is_swa, slots, start, M)
    (True, 2048, 5, 7), (True, 2048, 1020, 8), (True, 2048, 3000, 7), (True, 2048, 2040, 4),
    (False, 8192, 5, 7), (False, 8192, 250, 7), (False, 8192, 5000, 6), (False, 8192, 1500, 1),
    (False, 65536, 40000, 7),
    (True, 2048, 3000, 20), (True, 2048, 1500, 200), (False, 8192, 5000, 20),  # prefill: 8-row slices, 128-row launches
]
worst = 0.0
for is_swa, slots, start, M in cases:
    for use_rel in (True, False):
        kc = (torch.randn(slots, NKV, 128, device=dev) * 0.6).half()
        vc = torch.randn(slots, NKV, 128, device=dev).half()
        q0 = torch.randn(M, NQ, 128, device=dev).half()
        k0 = (torch.randn(M, NKV, 128, device=dev) * 0.6).half()
        v0 = torch.randn(M, NKV, 128, device=dev).half()
        gate = torch.randn(M, NQ, 128, device=dev).half()
        rel = (torch.randn(M, NQ, 1024, device=dev) * 0.5).half() if use_rel else None
        sink = torch.randn(M, NQ, device=dev)
        qM = q0.clone()
        outM = call(qM, k0, v0, gate, kc, vc, rel, sink, start, is_swa)  # normalizes qM in place, writes the M keys
        ref = reference(qM, kc, vc, rel, sink, gate, start, M, is_swa)
        err = (outM.float() - ref).abs().max().item()
        worst = max(worst, err)
        assert err < 5e-3, f"v2 vs reference: {err:.2e} (swa={is_swa} start={start} M={M} rel={use_rel})"
        if is_swa and M > 8:  # v16.2 single-pass SWA prefill: deterministic, <5e-3 vs fp32 ref
            assert torch.equal(call(q0.clone(), k0, v0, gate, kc, vc, rel, sink, start, is_swa), outM), f"swa prefill M={M} not repeatable"
            continue
        for i in range(M):  # same cache (the M=1 call rewrites slot start+i with the same values)
            r1 = None if rel is None else rel[i:i + 1].contiguous()
            out1 = call(q0[i:i + 1].clone(), k0[i:i + 1].contiguous(), v0[i:i + 1].contiguous(), gate[i:i + 1],
                        kc, vc, r1, sink[i:i + 1].contiguous(), start + i, is_swa)
            assert torch.equal(out1[0], outM[i]), \
                f"row {i} of M={M} != M=1 (swa={is_swa} start={start} rel={use_rel}): {(out1[0].float() - outM[i].float()).abs().max().item():.2e}"
# drafter mode: all 8 rows at position p (block sees itself both ways), no sink/gate/rel, window + 8 for local rings
for is_swa, slots, p in [(True, 2048, 500), (True, 2048, 3000), (True, 2048, 2047), (False, 8192, 5000), (False, 65536, 40000)]:
    kc = (torch.randn(slots, NKV, 128, device=dev) * 0.6).half()
    vc = torch.randn(slots, NKV, 128, device=dev).half()
    q = torch.randn(8, NQ, 128, device=dev).half()
    out = loopt4_ext.attn_v2_shared_pos(q, kc, vc, torch.tensor([p], device=dev, dtype=torch.int32), is_swa, W + 8)
    pos = torch.arange(max(0, p - (W + 8) + 1) if is_swa else 0, p + 1, device=dev)
    sl = (pos & (slots - 1)) if is_swa else pos
    K = kc[sl].float().repeat_interleave(3, dim=1)
    V = vc[sl].float().repeat_interleave(3, dim=1)
    w = torch.softmax(torch.einsum("mhd,lhd->mhl", q.float(), K) / math.sqrt(128), -1)
    err = (out.float() - torch.einsum("mhl,lhd->mhd", w, V)).abs().max().item()
    worst = max(worst, err)
    assert err < 5e-3, f"shared-pos v2 vs reference: {err:.2e} (swa={is_swa} p={p})"


# int8 global KV (v3): packed rows [S, 4*128 int8 | 4 fp32 scales]; reference reads the dequantized cache after the call
def pack8(x):
    S = x.size(0); a = x.float().abs().amax(-1, keepdim=True)
    qv = torch.where(a > 0, torch.round(x.float() * (127.0 / a)), torch.zeros_like(a)).clamp(-127, 127).to(torch.int8)
    return torch.cat([qv.view(S, 512), (a[..., 0] / 127.0).contiguous().view(torch.int8).view(S, 16)], 1).contiguous()
def unpack8(p):
    S = p.size(0)
    return p[:, :512].float().view(S, NKV, 128) * p[:, 512:].contiguous().view(torch.float32).view(S, NKV, 1)
for slots, start, M in [(8192, 5, 7), (8192, 1500, 1), (8192, 5000, 6), (8192, 1023, 8), (8192, 3580, 8), (65536, 40000, 7), (8192, 3000, 20), (65536, 40000, 200), (131072, 70000, 40)]:
    for use_rel in (True, False):
        kc8 = pack8(torch.randn(slots, NKV, 128, device=dev) * 0.6)
        vc8 = pack8(torch.randn(slots, NKV, 128, device=dev))
        q0 = torch.randn(M, NQ, 128, device=dev).half()
        k0 = (torch.randn(M, NKV, 128, device=dev) * 0.6).half()
        v0 = torch.randn(M, NKV, 128, device=dev).half()
        gate = torch.randn(M, NQ, 128, device=dev).half()
        rel = (torch.randn(M, NQ, 1024, device=dev) * 0.5).half() if use_rel else None
        sink = torch.randn(M, NQ, device=dev)
        qM = q0.clone()
        outM = call(qM, k0, v0, gate, kc8, vc8, rel, sink, start, False)
        ref = reference(qM, unpack8(kc8), unpack8(vc8), rel, sink, gate, start, M, False)
        err = (outM.float() - ref).abs().max().item()
        worst = max(worst, err)
        assert err < 5e-3, f"v3 int8 vs reference: {err:.2e} (start={start} M={M} rel={use_rel})"
        if M > 8:  # prefill kernel: deterministic, not bitwise == M=1 (prefill only fills the cache both decode paths share)
            assert torch.equal(call(q0.clone(), k0, v0, gate, kc8, vc8, rel, sink, start, False), outM), f"v3 prefill M={M} not repeatable"
            continue
        for i in range(M):
            r1 = None if rel is None else rel[i:i + 1].contiguous()
            out1 = call(q0[i:i + 1].clone(), k0[i:i + 1].contiguous(), v0[i:i + 1].contiguous(), gate[i:i + 1],
                        kc8, vc8, r1, sink[i:i + 1].contiguous(), start + i, False)
            assert torch.equal(out1[0], outM[i]), f"v3 row {i} of M={M} != M=1 (start={start} rel={use_rel})"
for slots, p in [(8192, 5000), (65536, 40000)]:  # drafter mode on an int8 cache
    kc8 = pack8(torch.randn(slots, NKV, 128, device=dev) * 0.6)
    vc8 = pack8(torch.randn(slots, NKV, 128, device=dev))
    q = torch.randn(8, NQ, 128, device=dev).half()
    out = loopt4_ext.attn_v2_shared_pos(q, kc8, vc8, torch.tensor([p], device=dev, dtype=torch.int32), False, W + 8)
    K = unpack8(kc8)[:p + 1].repeat_interleave(3, dim=1)
    V = unpack8(vc8)[:p + 1].repeat_interleave(3, dim=1)
    w = torch.softmax(torch.einsum("mhd,lhd->mhl", q.float(), K) / math.sqrt(128), -1)
    err = (out.float() - torch.einsum("mhl,lhd->mhd", w, V)).abs().max().item()
    worst = max(worst, err)
    assert err < 5e-3, f"shared-pos v3 int8 vs reference: {err:.2e} (p={p})"
# step 5c: MoE large kernels batch 4 x 8 pairs per weight pass when M > 8; each pair's result must be bitwise the
# same as in 8-row calls (one batch per pass). Synthetic weights: finite e2m1/e4m3 bytes, moderate scales, hot experts.
E, Dm, Im, Mm = 128, 1024, 576, 256
u8 = lambda *sh, lo=0, hi=256: torch.randint(lo, hi, sh, device=dev, dtype=torch.uint8)
xm = (torch.randn(Mm, Dm, device=dev) * 0.5).half()
pick = torch.multinomial(torch.linspace(4.0, 0.05, E, device=dev).expand(Mm, E), 8)  # skewed: some experts get > 32 pairs
ids, tw = pick.to(torch.int32).contiguous(), torch.rand(Mm, 8, device=dev).contiguous()
e4 = lambda *sh: (u8(*sh, hi=0x7F) | (u8(*sh, hi=2) << 7))  # e4m3 without NaN (0x7F / 0xFF)
moe = {
    "nvfp4": lambda a, i, w: loopt4_ext.nvfp4_moe_forward(a, n_gu, n_sgu, n_ogu, n_dn, n_sdn, n_odn, i, w, 30.0, 30.0, return_fp32=True),
    "mxfp8": lambda a, i, w: loopt4_ext.mxfp8_moe_forward(a, m_gu, m_sgu, m_dn, m_sdn, i, w, 30.0, 30.0, return_fp32=True),
}
n_gu, n_sgu, n_ogu = u8(E, 2 * Im, Dm // 2), u8(E, 2 * Im, Dm // 16, lo=0x28, hi=0x38), torch.rand(E, device=dev) + 0.5
n_dn, n_sdn, n_odn = u8(E, Dm, Im // 2), u8(E, Dm, Im // 16, lo=0x28, hi=0x38), torch.rand(E, device=dev) + 0.5
m_gu, m_sgu = e4(E, 2 * Im, Dm), u8(E, 2 * Im, Dm // 32, lo=118, hi=122)
m_dn, m_sdn = e4(E, Dm, Im), u8(E, Dm, Im // 32, lo=118, hi=122)
print(f"  max pairs per expert: {torch.bincount(ids.flatten().long(), minlength=E).max().item()}")
for name, f in moe.items():
    full = f(xm, ids, tw)
    parts = torch.cat([f(xm[i:i + 8].contiguous(), ids[i:i + 8].contiguous(), tw[i:i + 8].contiguous()) for i in range(0, Mm, 8)])
    assert torch.equal(full, parts), f"{name} MoE M={Mm} != 8-row calls: {(full - parts).abs().max().item():.2e}"
# step 6: W8A16 split-K (4 warps share the K range of 16 output rows). A row must not depend on M, on its batch
# position (rows 8..11 take the second batch) or on which output rows share the launch, and must match fp32.
for Nw, Kw in ((4096, 2304), (2304, 1536), (512, 2304), (40, 96)):
    xw = torch.randn(12, Kw, device=dev).half()
    ww = torch.randint(-127, 128, (Nw, Kw), device=dev, dtype=torch.int8)
    sw = torch.rand(Nw, device=dev) * 1e-2 + 1e-3
    full = loopt4_ext.w8a16_linear(xw, ww, sw)
    rows = torch.cat([loopt4_ext.w8a16_linear(xw[i:i + 1].contiguous(), ww, sw) for i in range(12)])
    assert torch.equal(full, rows), f"W8A16 M=12 rows != M=1 calls (N={Nw}, K={Kw})"
    h = Nw // 2 // 8 * 8 + 8  # split point that is not on a 16-row block edge
    halves = torch.cat([loopt4_ext.w8a16_linear(xw, ww[a:b].contiguous(), sw[a:b].contiguous()) for a, b in ((0, h), (h, Nw))], dim=-1)
    assert torch.equal(full, halves), f"W8A16 depends on the launch's row range (N={Nw}, K={Kw})"
    ref = xw.float() @ (ww.float() * sw[:, None]).T
    errw = ((full.float() - ref).abs() / (ref.abs() + 1.0)).max().item()
    assert errw < 1e-2, f"W8A16 vs fp32 reference: {errw:.2e} (N={Nw}, K={Kw})"
print(f"  W8A16 split-K: rows == M=1 calls, row-range independent, rel err vs fp32 {errw:.1e}")
torch.cuda.synchronize()
print(f"v15 attention gate: PASS (max err vs fp32 reference {worst:.2e}, M<=8 rows bitwise == M=1, int8 prefill repeatable, MoE M=256 == 8-row calls, W8A16 rows == M=1 calls)")
