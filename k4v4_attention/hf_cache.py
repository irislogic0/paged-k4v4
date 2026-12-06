import torch
from transformers.cache_utils import Cache
from .quantize import quantize_and_append_kv_kernel

class K4V4DynamicCache(Cache):
	def __init__(self, max_blocks_per_layer: int = 2048, block_size: int = 64):
		super().__init__()
		self.max_blocks = max_blocks_per_layer
		self.block_size = block_size
		self.layers_state = {}
	def _init_layer(self, layer_idx: int, num_kv_heads: int, head_dim: int, device: torch.device):
		BLK, M = self.block_size, self.max_blocks
		self.layers_state[layer_idx] = {
			'Kp': torch.zeros((M, num_kv_heads, BLK, head_dim // 2), dtype=torch.uint8, device=device),
			'Ksc': torch.zeros((M, num_kv_heads, head_dim), dtype=torch.float16, device=device),
			'Kzr': torch.zeros((M, num_kv_heads, head_dim), dtype=torch.float16, device=device),
			'Vp': torch.zeros((M, num_kv_heads, BLK, head_dim // 2), dtype=torch.uint8, device=device),
			'Vsc': torch.zeros((M, num_kv_heads, head_dim // 32), dtype=torch.float16, device=device),
			'Vzr': torch.zeros((M, num_kv_heads, head_dim // 32), dtype=torch.float16, device=device),
			'BT': torch.arange(M, dtype=torch.int32, device=device).unsqueeze(0),
			'res_k': torch.empty((1, num_kv_heads, 0, head_dim), dtype=torch.float16, device=device),
			'res_v': torch.empty((1, num_kv_heads, 0, head_dim), dtype=torch.float16, device=device),
			'num_pages': 0, 'quantized_tokens': 0,
		}
	def get_seq_length(self, layer_idx: int = 0) -> int:
		if layer_idx not in self.layers_state: return 0
		st = self.layers_state[layer_idx]
		return st['quantized_tokens'] + st['res_k'].shape[2]
	def get_max_cache_shape(self):
		return self.max_blocks * self.block_size
	def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs=None):
		B, Hkv, S_new, D = key_states.shape
		if layer_idx not in self.layers_state: self._init_layer(layer_idx, Hkv, D, key_states.device)
		st = self.layers_state[layer_idx]
		st['res_k'] = torch.cat([st['res_k'], key_states], dim=2)
		st['res_v'] = torch.cat([st['res_v'], value_states], dim=2)
		BLK = self.block_size
		full_blocks = st['res_k'].shape[2] // BLK
		if full_blocks > 0:
			tokens_to_pack = full_blocks * BLK
			k_pack, v_pack = st['res_k'][:, :, :tokens_to_pack, :].contiguous(), st['res_v'][:, :, :tokens_to_pack, :].contiguous()
			st['res_k'], st['res_v'] = st['res_k'][:, :, tokens_to_pack:, :].contiguous(), st['res_v'][:, :, tokens_to_pack:, :].contiguous()
			page_slice = st['BT'][:, st['num_pages'] : st['num_pages'] + full_blocks]
			quantize_and_append_kv_kernel[(B, Hkv, full_blocks)](
				k_pack, v_pack, st['Kp'], st['Ksc'], st['Kzr'], st['Vp'], st['Vsc'], st['Vzr'], page_slice,
				torch.tensor([tokens_to_pack], dtype=torch.int32, device=key_states.device),
				k_pack.stride(0), k_pack.stride(1), k_pack.stride(2), k_pack.stride(3),
				v_pack.stride(0), v_pack.stride(1), v_pack.stride(2), v_pack.stride(3),
				st['Kp'].stride(0), st['Kp'].stride(1), st['Kp'].stride(2), st['Kp'].stride(3),
				st['Ksc'].stride(0), st['Ksc'].stride(1), st['Ksc'].stride(2),
				st['Vp'].stride(0), st['Vp'].stride(1), st['Vp'].stride(2), st['Vp'].stride(3),
				st['Vsc'].stride(0), st['Vsc'].stride(1), st['Vsc'].stride(2),
				page_slice.stride(0), page_slice.stride(1), D=D, BLK=BLK,
			)
			st['num_pages'] += full_blocks
			st['quantized_tokens'] += tokens_to_pack
		return st['res_k'], st['res_v']