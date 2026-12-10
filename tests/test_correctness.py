import pytest
import torch
import torch.nn.functional as F
from k4v4_attention import quantize_and_append_kv_kernel, paged_k4v4_forward

@pytest.mark.parametrize("seq_lens", [[1, 15], [16, 17], [32, 33], [1025, 513]])
@pytest.mark.parametrize("BLK", [16, 32, 64])
@pytest.mark.parametrize("Hq,Hkv", [(32, 8), (28, 4)])
def test_end_to_end_paged_k4v4(seq_lens, BLK, Hq, Hkv):
    torch.manual_seed(42)
    B, D = len(seq_lens), 128
    max_len = max(seq_lens)
    max_blks = (max_len + BLK - 1) // BLK
    total_pages = B * max_blks + 8
    k_in = torch.randn((B, Hkv, max_len, D), dtype=torch.float16, device="cuda")
    v_in = torch.randn((B, Hkv, max_len, D), dtype=torch.float16, device="cuda")
    Lens = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
    Kp = torch.zeros((total_pages, Hkv, BLK, D // 2), dtype=torch.uint8, device="cuda")
    Ksc = torch.zeros((total_pages, Hkv, D), dtype=torch.float16, device="cuda")
    Kzr = torch.zeros((total_pages, Hkv, D), dtype=torch.float16, device="cuda")
    Vp = torch.zeros((total_pages, Hkv, BLK, D // 2), dtype=torch.uint8, device="cuda")
    Vsc = torch.zeros((total_pages, Hkv, BLK, D // 32), dtype=torch.float16, device="cuda")
    Vzr = torch.zeros((total_pages, Hkv, BLK, D // 32), dtype=torch.float16, device="cuda")
    Kmean = torch.zeros((total_pages, Hkv, D), dtype=torch.float16, device="cuda")
    Krad = torch.zeros((total_pages, Hkv, D), dtype=torch.float16, device="cuda")
    BT = torch.randperm(total_pages, dtype=torch.int32, device="cuda")[: B * max_blks].view(B, max_blks)

    quantize_and_append_kv_kernel[(B, Hkv, max_blks)](
        k_in, v_in, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens,
        Kmean, Krad,
        k_in.stride(0), k_in.stride(1), k_in.stride(2), k_in.stride(3),
        v_in.stride(0), v_in.stride(1), v_in.stride(2), v_in.stride(3),
        Kp.stride(0), Kp.stride(1), Kp.stride(2), Kp.stride(3),
        Ksc.stride(0), Ksc.stride(1), Ksc.stride(2),
        Vp.stride(0), Vp.stride(1), Vp.stride(2), Vp.stride(3),
        Vsc.stride(0), Vsc.stride(1), Vsc.stride(2), Vsc.stride(3),
        BT.stride(0), BT.stride(1),
        Kmean.stride(0), Kmean.stride(1), Kmean.stride(2),
        D=D, BLK=BLK, STORE_REP=True,
    )

    q = torch.randn((B, Hq, D), dtype=torch.float16, device="cuda")
    out = paged_k4v4_forward(q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens)

    for b, L in enumerate(seq_lens):
        ref = F.scaled_dot_product_attention(q[b:b+1].unsqueeze(2), k_in[b:b+1, :, :L], v_in[b:b+1, :, :L], enable_gqa=True).squeeze(2)
        cos = F.cosine_similarity(out[b].flatten(), ref.flatten(), dim=0).item()
        rel_rmse = (torch.norm(out[b].float() - ref.float()) / torch.norm(ref.float()).clamp(min=1e-6)).item()
        assert cos > 0.990
        assert rel_rmse < 0.15
