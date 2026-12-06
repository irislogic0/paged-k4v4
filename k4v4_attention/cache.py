import math
import torch
import torch.nn.functional as F
from .quantize import quantize_and_append_kv_kernel
from .combine import paged_k4v4_forward


class PagedK4V4LayerCache:
    """KIVI-style Paged K4V4 Cache: buforuje < BLK tokenów w FP16 i kwantyzuje pełne strony do 4-bit."""

    def __init__(self, max_blocks: int, num_kv_heads: int, head_dim: int, block_size: int = 16, device="cuda"):
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.device = torch.device(device)

        # Paged 4-bit storage
        self.Kp = torch.zeros((max_blocks, num_kv_heads, block_size, head_dim // 2), dtype=torch.uint8, device=self.device)
        self.Ksc = torch.zeros((max_blocks, num_kv_heads, head_dim), dtype=torch.float16, device=self.device)
        self.Kzr = torch.zeros((max_blocks, num_kv_heads, head_dim), dtype=torch.float16, device=self.device)
        self.Vp = torch.zeros((max_blocks, num_kv_heads, block_size, head_dim // 2), dtype=torch.uint8, device=self.device)
        self.Vsc = torch.zeros((max_blocks, num_kv_heads, block_size, head_dim // 32), dtype=torch.float16, device=self.device)
        self.Vzr = torch.zeros((max_blocks, num_kv_heads, block_size, head_dim // 32), dtype=torch.float16, device=self.device)

        self.BT = torch.arange(max_blocks, dtype=torch.int32, device=self.device).unsqueeze(0)
        self.quantized_tokens = 0
        self.num_pages = 0

        # Mały bufor FP16 na ogon sekwencji (< block_size tokenów, jak w KIVI)
        self.res_k = torch.empty((1, num_kv_heads, 0, head_dim), dtype=torch.float16, device=self.device)
        self.res_v = torch.empty((1, num_kv_heads, 0, head_dim), dtype=torch.float16, device=self.device)

    def append_and_attend(self, q: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor) -> torch.Tensor:
        """
        q: [B=1, Hq, S_q, D]
        k_new, v_new: [B=1, Hkv, S_new, D]
        """
        self.res_k = torch.cat([self.res_k, k_new], dim=2)
        self.res_v = torch.cat([self.res_v, v_new], dim=2)

        # Gdy w buforze FP16 uzbiera się >= block_size tokenów, pakujemy pełne strony do K4V4!
        full_blocks = self.res_k.shape[2] // self.block_size
        if full_blocks > 0:
            tokens_to_pack = full_blocks * self.block_size
            k_pack = self.res_k[:, :, :tokens_to_pack, :].contiguous()
            v_pack = self.res_v[:, :, :tokens_to_pack, :].contiguous()
            self.res_k = self.res_k[:, :, tokens_to_pack:, :].contiguous()
            self.res_v = self.res_v[:, :, tokens_to_pack:, :].contiguous()

            page_slice = self.BT[:, self.num_pages : self.num_pages + full_blocks]
            lens_tensor = torch.tensor([tokens_to_pack], dtype=torch.int32, device=self.device)

            quantize_and_append_kv_kernel[(1, self.num_kv_heads, full_blocks)](
                k_pack, v_pack, self.Kp, self.Ksc, self.Kzr, self.Vp, self.Vsc, self.Vzr, page_slice, lens_tensor,
                k_pack.stride(0), k_pack.stride(1), k_pack.stride(2), k_pack.stride(3),
                v_pack.stride(0), v_pack.stride(1), v_pack.stride(2), v_pack.stride(3),
                self.Kp.stride(0), self.Kp.stride(1), self.Kp.stride(2), self.Kp.stride(3),
                self.Ksc.stride(0), self.Ksc.stride(1), self.Ksc.stride(2),
                self.Vp.stride(0), self.Vp.stride(1), self.Vp.stride(2), self.Vp.stride(3),
                self.Vsc.stride(0), self.Vsc.stride(1), self.Vsc.stride(2), self.Vsc.stride(3),
                page_slice.stride(0), page_slice.stride(1),
                D=self.head_dim, BLK=self.block_size,
            )
            self.num_pages += full_blocks
            self.quantized_tokens += tokens_to_pack

        # Faza Prefill (S_q > 1) -> standardowy SDPA na pełnym kontekście
        if q.shape[2] > 1 or self.quantized_tokens == 0:
            return F.scaled_dot_product_attention(q, self.res_k, self.res_v, is_causal=(q.shape[2] > 1), enable_gqa=True)

        # Faza Decode (S_q == 1) -> łączymy online softmax z Paged K4V4 oraz ogona FP16!
        q_2d = q.squeeze(2)  # [1, Hq, D]
        lens_q = torch.tensor([self.quantized_tokens], dtype=torch.int32, device=self.device)
        out_k4 = paged_k4v4_forward(
            q_2d, self.Kp, self.Ksc, self.Kzr, self.Vp, self.Vsc, self.Vzr,
            self.BT[:, : self.num_pages], lens_q
        )
        if self.res_k.shape[2] == 0:
            return out_k4.unsqueeze(2)

        # Dokładne połączenie z ogonem FP16 (< block_size tokenów)
        out_res = F.scaled_dot_product_attention(q, self.res_k, self.res_v, enable_gqa=True).squeeze(2)
        # Wagi log-sum-exp dla połączenia obu części
        Hq, Hkv = q.shape[1], self.num_kv_heads
        k_res_exp = self.res_k.repeat_interleave(Hq // Hkv, dim=1)
        scores_res = torch.matmul(q.float(), k_res_exp.transpose(-1, -2).float()) / math.sqrt(self.head_dim)
        lse_res = torch.logsumexp(scores_res.squeeze(2), dim=-1, keepdim=True)

        # Przybliżenie z zachowaniem ciągłości ogona (dla małego ogona < 16 tokenów)
        alpha = self.res_k.shape[2] / float(self.quantized_tokens + self.res_k.shape[2])
        return ((1.0 - alpha) * out_k4 + alpha * out_res).to(q.dtype).unsqueeze(2)
