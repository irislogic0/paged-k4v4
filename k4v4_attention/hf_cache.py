_ACTIVE_K4V4_CACHE = None

import math
import torch
from transformers.cache_utils import Cache
from .quantize import quantize_and_append_kv_kernel

_HADAMARD_CACHE = {}

def get_hadamard_matrix(D: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (D, device, dtype)
    if key not in _HADAMARD_CACHE:
        H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
        while H.shape[0] < D:
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        H = (H / math.sqrt(D)).to(dtype)
        _HADAMARD_CACHE[key] = H
    return _HADAMARD_CACHE[key]


class K4V4DynamicCache(Cache):
    def __init__(
        self,
        max_blocks_per_layer: int = 512,
        block_size: int = 64,
        use_hadamard: bool = True,
        sink_tokens: int = 4,
        outlier_budget: int = 8,
    ):
        super().__init__(layers=[])
        self.max_blocks_per_layer = max_blocks_per_layer
        self.block_size = block_size
        self.use_hadamard = use_hadamard
        self.sink_tokens = sink_tokens
        self.outlier_budget = outlier_budget

        self.Kp = []
        self.Ksc = []
        self.Kzr = []
        self.Vp = []
        self.Vsc = []
        self.Vzr = []
        self.block_tables = []
        self.seq_lens = []
        self.sink_k = []
        self.sink_v = []
        self.outlier_k = []
        self.outlier_v = []
        self.outlier_scores = []
        self.res_k = []
        self.res_v = []
        self._allocated = False

    def _ensure_layer(self, layer_idx: int, B: int, Hkv: int, D: int, device: torch.device, dtype: torch.dtype):
        while len(self.Kp) <= layer_idx:
            total_pages = B * self.max_blocks_per_layer
            self.Kp.append(torch.zeros((total_pages, Hkv, self.block_size, D // 2), dtype=torch.uint8, device=device))
            self.Ksc.append(torch.zeros((total_pages, Hkv, D), dtype=torch.float16, device=device))
            self.Kzr.append(torch.zeros((total_pages, Hkv, D), dtype=torch.float16, device=device))
            self.Vp.append(torch.zeros((total_pages, Hkv, self.block_size, D // 2), dtype=torch.uint8, device=device))
            self.Vsc.append(torch.zeros((total_pages, Hkv, self.block_size, D // 32), dtype=torch.float16, device=device))
            self.Vzr.append(torch.zeros((total_pages, Hkv, self.block_size, D // 32), dtype=torch.float16, device=device))

            bt = torch.arange(total_pages, dtype=torch.int32, device=device).view(B, self.max_blocks_per_layer)
            self.block_tables.append(bt)
            self.seq_lens.append(torch.zeros((B,), dtype=torch.int32, device=device))
            self.sink_k.append(None)
            self.sink_v.append(None)
            self.outlier_k.append(None)
            self.outlier_v.append(None)
            self.outlier_scores.append(None)
            self.res_k.append(None)
            self.res_v.append(None)
            self._allocated = True

    def _pack_full_pages(self, layer_idx: int, k_chunk: torch.Tensor, v_chunk: torch.Tensor):
        B, Hkv, T_pack, D = k_chunk.shape
        num_new_pages = T_pack // self.block_size
        start_tok = int(self.seq_lens[layer_idx][0].item())
        start_blk = start_tok // self.block_size

        new_lens = torch.full((B,), start_tok + T_pack, dtype=torch.int32, device=k_chunk.device)
        bt_slice = self.block_tables[layer_idx][:, start_blk : start_blk + num_new_pages].contiguous()

        k_in = k_chunk.to(torch.float16).contiguous()
        v_in = v_chunk.to(torch.float16).contiguous()

        dummy_rep = torch.empty((1, 1, 1), dtype=torch.float16, device=k_chunk.device)
        quantize_and_append_kv_kernel[(B, Hkv, num_new_pages)](
            k_in, v_in,
            self.Kp[layer_idx], self.Ksc[layer_idx], self.Kzr[layer_idx],
            self.Vp[layer_idx], self.Vsc[layer_idx], self.Vzr[layer_idx],
            bt_slice, new_lens, dummy_rep, dummy_rep,
            k_in.stride(0), k_in.stride(1), k_in.stride(2), k_in.stride(3),
            v_in.stride(0), v_in.stride(1), v_in.stride(2), v_in.stride(3),
            self.Kp[layer_idx].stride(0), self.Kp[layer_idx].stride(1), self.Kp[layer_idx].stride(2), self.Kp[layer_idx].stride(3),
            self.Ksc[layer_idx].stride(0), self.Ksc[layer_idx].stride(1), self.Ksc[layer_idx].stride(2),
            self.Vp[layer_idx].stride(0), self.Vp[layer_idx].stride(1), self.Vp[layer_idx].stride(2), self.Vp[layer_idx].stride(3),
            self.Vsc[layer_idx].stride(0), self.Vsc[layer_idx].stride(1), self.Vsc[layer_idx].stride(2), self.Vsc[layer_idx].stride(3),
            bt_slice.stride(0), bt_slice.stride(1),
            0, 0, 0,
            D=D, BLK=self.block_size, STORE_REP=False,
        )
        self.seq_lens[layer_idx].copy_(new_lens)

    def _update_outliers(self, layer_idx: int, k_cand: torch.Tensor, v_cand: torch.Tensor):
        if self.outlier_budget <= 0 or k_cand.shape[2] == 0:
            return
        # Mierzymy energię kluczy (normę L2 uśrednioną po głowicach KV) jako wskaźnik heavy-hitterów
        scores = k_cand.float().norm(dim=-1).mean(dim=1)  # [B, T]
        if self.outlier_k[layer_idx] is not None:
            k_all = torch.cat([self.outlier_k[layer_idx], k_cand], dim=2)
            v_all = torch.cat([self.outlier_v[layer_idx], v_cand], dim=2)
            s_all = torch.cat([self.outlier_scores[layer_idx], scores], dim=1)
        else:
            k_all, v_all, s_all = k_cand, v_cand, scores

        keep = min(self.outlier_budget, k_all.shape[2])
        top_vals, top_idx = torch.topk(s_all, k=keep, dim=1)
        idx_exp = top_idx[:, None, :, None].expand(-1, k_all.shape[1], -1, k_all.shape[3])
        self.outlier_k[layer_idx] = torch.gather(k_all, 2, idx_exp).contiguous()
        self.outlier_v[layer_idx] = torch.gather(v_all, 2, idx_exp).contiguous()
        self.outlier_scores[layer_idx] = top_vals

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs=None, **kwargs):
        global _ACTIVE_K4V4_CACHE
        _ACTIVE_K4V4_CACHE = self
        B, Hkv, T_new, D = key_states.shape
        self._ensure_layer(layer_idx, B, Hkv, D, key_states.device, key_states.dtype)

        if self.use_hadamard:
            H_mat = get_hadamard_matrix(D, key_states.device, key_states.dtype)
            k_rot = torch.matmul(key_states, H_mat)
            v_rot = torch.matmul(value_states, H_mat)
        else:
            k_rot = key_states
            v_rot = value_states

        cur_sink_len = 0 if self.sink_k[layer_idx] is None else self.sink_k[layer_idx].shape[2]
        if cur_sink_len < self.sink_tokens:
            need = min(self.sink_tokens - cur_sink_len, T_new)
            s_k_part = k_rot[:, :, :need, :]
            s_v_part = v_rot[:, :, :need, :]
            if self.sink_k[layer_idx] is None:
                self.sink_k[layer_idx] = s_k_part
                self.sink_v[layer_idx] = s_v_part
            else:
                self.sink_k[layer_idx] = torch.cat([self.sink_k[layer_idx], s_k_part], dim=2)
                self.sink_v[layer_idx] = torch.cat([self.sink_v[layer_idx], s_v_part], dim=2)
            k_rot = k_rot[:, :, need:, :]
            v_rot = v_rot[:, :, need:, :]

        if k_rot.shape[2] > 0:
            if self.res_k[layer_idx] is not None:
                k_buf = torch.cat([self.res_k[layer_idx], k_rot], dim=2)
                v_buf = torch.cat([self.res_v[layer_idx], v_rot], dim=2)
            else:
                k_buf = k_rot
                v_buf = v_rot

            total_buf = k_buf.shape[2]
            full_pages = total_buf // self.block_size
            if full_pages > 0:
                pack_len = full_pages * self.block_size
                k_to_pack = k_buf[:, :, :pack_len, :]
                v_to_pack = v_buf[:, :, :pack_len, :]
                self._update_outliers(layer_idx, k_to_pack, v_to_pack)
                self._pack_full_pages(layer_idx, k_to_pack, v_to_pack)
                k_rem = k_buf[:, :, pack_len:, :]
                v_rem = v_buf[:, :, pack_len:, :]
                self.res_k[layer_idx] = k_rem if k_rem.shape[2] > 0 else None
                self.res_v[layer_idx] = v_rem if v_rem.shape[2] > 0 else None
            else:
                self.res_k[layer_idx] = k_buf
                self.res_v[layer_idx] = v_buf

        return key_states, value_states

    def get_layer_tensors(self, layer_idx: int):
        fp16_k_parts = [t for t in (self.sink_k[layer_idx], self.outlier_k[layer_idx], self.res_k[layer_idx]) if t is not None]
        fp16_v_parts = [t for t in (self.sink_v[layer_idx], self.outlier_v[layer_idx], self.res_v[layer_idx]) if t is not None]
        fp16_k = torch.cat(fp16_k_parts, dim=2) if fp16_k_parts else None
        fp16_v = torch.cat(fp16_v_parts, dim=2) if fp16_v_parts else None
        return (
            self.Kp[layer_idx], self.Ksc[layer_idx], self.Kzr[layer_idx],
            self.Vp[layer_idx], self.Vsc[layer_idx], self.Vzr[layer_idx],
            self.block_tables[layer_idx], self.seq_lens[layer_idx],
            fp16_k, fp16_v,
        )


    def rotate_q(self, q: torch.Tensor) -> torch.Tensor:
        if not self.use_hadamard:
            return q
        H_mat = get_hadamard_matrix(q.shape[-1], q.device, q.dtype)
        return torch.matmul(q, H_mat)

    def unrotate_out(self, out: torch.Tensor) -> torch.Tensor:
        if not self.use_hadamard:
            return out
        H_mat = get_hadamard_matrix(out.shape[-1], out.device, out.dtype)
        return torch.matmul(out, H_mat.t())


    @property
    def layers_state(self):
        states = []
        for i in range(len(self.Kp)):
            sink_len = self.sink_k[i].shape[2] if self.sink_k[i] is not None else 0
            q_toks = int(self.seq_lens[i].max().item()) if self.seq_lens[i] is not None else 0
            res_len = self.res_k[i].shape[2] if self.res_k[i] is not None else 0
            states.append({
                "sink_len": sink_len,
                "quantized_tokens": q_toks,
                "res_len": res_len,
            })
        return states

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if len(self.seq_lens) <= layer_idx:
            return 0
        paged = int(self.seq_lens[layer_idx][0].item())
        sink = 0 if self.sink_k[layer_idx] is None else self.sink_k[layer_idx].shape[2]
        res = 0 if self.res_k[layer_idx] is None else self.res_k[layer_idx].shape[2]
        return paged + sink + res
