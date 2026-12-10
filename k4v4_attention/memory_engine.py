import hashlib
from typing import Dict, List, Optional, Tuple
import torch

class DynamicKVMemoryManager:
    def __init__(self, total_pages: int, block_size: int = 16):
        self.total_pages = total_pages
        self.block_size = block_size
        self.free_pages: List[int] = list(range(total_pages - 1, -1, -1))
        self.ref_counts: Dict[int, int] = {}
        self.prefix_cache: Dict[str, int] = {}
        self.seq_tables: Dict[str, List[int]] = {}

    def _hash_block(self, parent_hash: str, token_ids: Tuple[int, ...]) -> str:
        payload = f"{parent_hash}:{token_ids}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def allocate_sequence(self, seq_id: str, token_ids: List[int]) -> Tuple[List[int], int]:
        pages: List[int] = []
        reused_pages = 0
        parent_hash = "ROOT"

        for start in range(0, len(token_ids), self.block_size):
            chunk = tuple(token_ids[start : start + self.block_size])
            is_full_block = len(chunk) == self.block_size
            block_hash = self._hash_block(parent_hash, chunk) if is_full_block else None

            if block_hash and block_hash in self.prefix_cache:
                phys_page = self.prefix_cache[block_hash]
                self.ref_counts[phys_page] = self.ref_counts.get(phys_page, 0) + 1
                pages.append(phys_page)
                reused_pages += 1
                parent_hash = block_hash
            else:
                if not self.free_pages:
                    raise MemoryError("[DynamicKVMemoryManager] Brak wolnych stron KV-Cache w VRAM!")
                phys_page = self.free_pages.pop()
                self.ref_counts[phys_page] = 1
                pages.append(phys_page)
                if block_hash:
                    self.prefix_cache[block_hash] = phys_page
                    parent_hash = block_hash

        self.seq_tables[seq_id] = pages
        return pages, reused_pages

    def free_sequence(self, seq_id: str) -> None:
        pages = self.seq_tables.pop(seq_id, [])
        for p in pages:
            self.ref_counts[p] -= 1
            if self.ref_counts[p] <= 0:
                self.ref_counts.pop(p, None)
                self.free_pages.append(p)
                dead_keys = [k for k, v in self.prefix_cache.items() if v == p]
                for k in dead_keys:
                    self.prefix_cache.pop(k, None)


class AdaptivePageSelector:
    @staticmethod
    def select_top_pages(
        q: torch.Tensor,
        k_mean: torch.Tensor,
        block_table: torch.Tensor,
        top_k_pages: int,
        sink_pages: int = 1,
        recent_pages: int = 2,
    ) -> torch.Tensor:
        B, max_blks = block_table.shape
        if max_blks <= top_k_pages:
            return block_table

        Hkv = k_mean.shape[1]
        D = q.shape[-1]
        q_grouped = q.view(B, Hkv, -1, D).mean(dim=2)
        page_centroids = k_mean[block_table.long()]
        scores = torch.einsum("bhd,bmhd->bm", q_grouped, page_centroids)

        scores[:, :sink_pages] = float("inf")
        if recent_pages > 0:
            scores[:, -recent_pages:] = float("inf")

        _, top_indices = torch.topk(scores, k=top_k_pages, dim=-1, largest=True)
        top_indices_sorted, _ = torch.sort(top_indices, dim=-1)
        return torch.gather(block_table, dim=1, index=top_indices_sorted)


class StreamingCompressor:
    def __init__(self, block_size: int = 16):
        self.block_size = block_size
        self.k_buffer: List[torch.Tensor] = []
        self.v_buffer: List[torch.Tensor] = []
        self.compressed_pages_count = 0

    def push_token(self, k_tok: torch.Tensor, v_tok: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        self.k_buffer.append(k_tok)
        self.v_buffer.append(v_tok)
        if len(self.k_buffer) == self.block_size:
            k_block = torch.cat(self.k_buffer, dim=2)
            v_block = torch.cat(self.v_buffer, dim=2)
            self.k_buffer.clear()
            self.v_buffer.clear()
            self.compressed_pages_count += 1
            return k_block, v_block
        return None


class MultiGPUKVCacheRouter:
    def __init__(self, num_gpus: Optional[int] = None):
        self.num_gpus = num_gpus or max(1, torch.cuda.device_count())

    def assign_device_for_head(self, head_idx: int) -> str:
        if not torch.cuda.is_available() or self.num_gpus <= 1:
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        gpu_id = head_idx % self.num_gpus
        return f"cuda:{gpu_id}"
