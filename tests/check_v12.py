"""v12 kernel gate: fused paths must be bit-identical to the v11.1 unfused paths. Run on a T4: python check_v12.py"""
import torch
import loopt4_ext

torch.manual_seed(0)
dev = "cuda:0"
for M in (1, 3, 7, 8):
    # fused [qg; k; v] W8A16 == three separate launches (row-wise int8 weights)
    x = torch.randn(M, 2304, device=dev, dtype=torch.float16)
    w = torch.randint(-127, 128, (4096, 2304), device=dev, dtype=torch.int8)
    s = torch.rand(4096, device=dev) * 1e-2
    fused = loopt4_ext.w8a16_linear(x, w, s)
    sep = torch.cat([loopt4_ext.w8a16_linear(x, w[a:b].contiguous(), s[a:b].contiguous())
                     for a, b in ((0, 3072), (3072, 3584), (3584, 4096))], dim=-1)
    assert torch.equal(fused, sep), f"fused qkv mismatch M={M}"

    # strided-x conv with hist write == contiguous conv + separate hist copy
    kv = fused[:, 3072:3584]
    wc = torch.randn(512, 4, device=dev, dtype=torch.float16)
    st0 = torch.randn(512, 3, device=dev)
    st_a, st_b = st0.clone(), st0.clone()
    hist = torch.zeros(8, 600, device=dev, dtype=torch.float16)[:, :512]
    ref = loopt4_ext.static_short_conv4(kv.contiguous(), wc, st_a, False)
    got = loopt4_ext.static_short_conv4(kv, wc, st_b, False, hist=hist)
    assert torch.equal(ref, got) and torch.equal(st_a, st_b), f"strided conv mismatch M={M}"
    assert torch.equal(hist[:M], kv), f"hist mismatch M={M}"

    # fp32 conv accumulating into the residual stack == conv then stack.add_
    xa = torch.randn(M, 2304, device=dev, dtype=torch.float16)
    wa = torch.randn(2304, 4, device=dev, dtype=torch.float16)
    sa0 = torch.randn(2304, 3, device=dev)
    stack = torch.randn(M, 2304, device=dev)
    ref_stack = stack.clone()
    ref_stack.add_(loopt4_ext.static_short_conv4(xa, wa, sa0.clone(), True))
    loopt4_ext.static_short_conv4(xa, wa, sa0.clone(), True, out=stack, accumulate=True)
    assert torch.equal(ref_stack, stack), f"accumulate mismatch M={M}"
print("v12 kernel gate: PASS (bit-identical)")
