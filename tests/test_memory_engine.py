import torch
from k4v4_attention.memory_engine import (
    AdaptivePageSelector,
    DynamicKVMemoryManager,
    MultiGPUKVCacheRouter,
    StreamingCompressor,
)

def test_dynamic_memory_and_prefix_sharing():
    mgr = DynamicKVMemoryManager(total_pages=100, block_size=4)
    system_prompt = list(range(10, 90, 10))

    pages_a, reused_a = mgr.allocate_sequence("agent_A", system_prompt + list((101, 102)))
    assert reused_a == 0
    assert len(pages_a) == 3

    pages_b, reused_b = mgr.allocate_sequence("agent_B", system_prompt + list((201, 202)))
    assert reused_b == 2
    assert pages_b[:2] == pages_a[:2]
    assert pages_b[2] != pages_a[2]

    mgr.free_sequence("agent_A")
    assert mgr.ref_counts[pages_a[0]] == 1
    mgr.free_sequence("agent_B")
    assert len(mgr.free_pages) == 100

def test_adaptive_page_selection_and_quality_pruning():
    B, Hq, Hkv, D, total_pages, max_blks = 2, 8, 2, 16, 32, 10
    q = torch.randn((B, Hq, D))
    k_mean = torch.randn((total_pages, Hkv, D))
    bt = torch.arange(B * max_blks, dtype=torch.int32).view(B, max_blks)

    selected = AdaptivePageSelector.select_top_pages(q, k_mean, bt, top_k_pages=5, sink_pages=1, recent_pages=2)
    assert selected.shape == (B, 5)
    assert torch.equal(selected[:, 0], bt[:, 0])
    assert torch.equal(selected[:, -2:], bt[:, -2:])

def test_streaming_compression():
    comp = StreamingCompressor(block_size=4)
    for _ in range(3):
        assert comp.push_token(torch.zeros((1, 2, 1, 8)), torch.zeros((1, 2, 1, 8))) is None
    block = comp.push_token(torch.zeros((1, 2, 1, 8)), torch.zeros((1, 2, 1, 8)))
    assert block is not None
    assert block[0].shape == (1, 2, 4, 8)
    assert comp.compressed_pages_count == 1

def test_multi_gpu_router():
    router = MultiGPUKVCacheRouter(num_gpus=4)
    assert router.assign_device_for_head(0) in ("cuda:0", "cpu")
    if torch.cuda.is_available():
        assert router.assign_device_for_head(5) == "cuda:1"
