import time
import gc
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from k4v4_attention import (
	quantize_and_append_kv_kernel,
	paged_k4v4_forward,
	K4V4DynamicCache,
	register_paged_k4v4,
)

def bench_kernel_h100():
	print("\n" + "=" * 75)
	print("1. MIKRO-BENCHMARK KERNELA: Latencja Decode & VRAM (Batch=16)")
	print("=" * 75)
	B, Hq, Hkv, D, BLK = 16, 32, 8, 128, 64
	seq_lens = [4096, 8192, 16384, 32768]
	q = torch.randn((B, Hq, D), dtype=torch.float16, device="cuda")

	print(f"{'SeqLen':>8} | {'FP16 SDPA (ms)':>14} | {'K4V4 v3.1 (ms)':>14} | {'Speedup':>8} | {'VRAM FP16':>10} | {'VRAM K4V4':>10}")
	print("-" * 75)

	for L in seq_lens:
		num_pages = B * (L // BLK)
		Lens = torch.full((B,), L, dtype=torch.int32, device="cuda")
		BT = torch.arange(num_pages, dtype=torch.int32, device="cuda").view(B, L // BLK)

		k_fp16 = torch.randn((B, Hkv, L, D), dtype=torch.float16, device="cuda")
		v_fp16 = torch.randn((B, Hkv, L, D), dtype=torch.float16, device="cuda")
		vram_fp16_mb = (k_fp16.numel() + v_fp16.numel()) * 2 / (1024 ** 2)

		Kp = torch.zeros((num_pages, Hkv, BLK, D // 2), dtype=torch.uint8, device="cuda")
		Ksc = torch.zeros((num_pages, Hkv, D), dtype=torch.float16, device="cuda")
		Kzr = torch.zeros((num_pages, Hkv, D), dtype=torch.float16, device="cuda")
		Vp = torch.zeros((num_pages, Hkv, BLK, D // 2), dtype=torch.uint8, device="cuda")
		Vsc = torch.zeros((num_pages, Hkv, BLK, D // 32), dtype=torch.float16, device="cuda")
		Vzr = torch.zeros((num_pages, Hkv, BLK, D // 32), dtype=torch.float16, device="cuda")
		Kmean = torch.zeros((num_pages, Hkv, D), dtype=torch.float16, device="cuda")
		Krad = torch.zeros((num_pages, Hkv, D), dtype=torch.float16, device="cuda")
		
		vram_k4v4_mb = (Kp.numel() + Vp.numel() + (Ksc.numel() + Kzr.numel() + Vsc.numel() + Vzr.numel() + Kmean.numel() + Krad.numel()) * 2) / (1024 ** 2)

		quantize_and_append_kv_kernel[(B, Hkv, L // BLK)](
			k_fp16, v_fp16, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens, Kmean, Krad,
			k_fp16.stride(0), k_fp16.stride(1), k_fp16.stride(2), k_fp16.stride(3),
			v_fp16.stride(0), v_fp16.stride(1), v_fp16.stride(2), v_fp16.stride(3),
			Kp.stride(0), Kp.stride(1), Kp.stride(2), Kp.stride(3),
			Ksc.stride(0), Ksc.stride(1), Ksc.stride(2),
			Vp.stride(0), Vp.stride(1), Vp.stride(2), Vp.stride(3),
			Vsc.stride(0), Vsc.stride(1), Vsc.stride(2), Vsc.stride(3),
			BT.stride(0), BT.stride(1),
			Kmean.stride(0), Kmean.stride(1), Kmean.stride(2),
			D, BLK, 1
		)

		for _ in range(10):
			_ = F.scaled_dot_product_attention(q.unsqueeze(2), k_fp16, v_fp16, enable_gqa=True)
			_ = paged_k4v4_forward(q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens)
		torch.cuda.synchronize()

		iters = 50
		t0 = time.perf_counter()
		for _ in range(iters):
			_ = F.scaled_dot_product_attention(q.unsqueeze(2), k_fp16, v_fp16, enable_gqa=True)
		torch.cuda.synchronize()
		ms_fp16 = (time.perf_counter() - t0) * 1000 / iters

		t0 = time.perf_counter()
		for _ in range(iters):
			_ = paged_k4v4_forward(q, Kp, Ksc, Kzr, Vp, Vsc, Vzr, BT, Lens)
		torch.cuda.synchronize()
		ms_k4v4 = (time.perf_counter() - t0) * 1000 / iters

		speedup = ms_fp16 / ms_k4v4
		print(f"{L:8d} | {ms_fp16:11.3f} ms | {ms_k4v4:11.3f} ms | {speedup:7.2f}x | {vram_fp16_mb:7.0f} MB | {vram_k4v4_mb:7.0f} MB")

		del k_fp16, v_fp16, Kp, Ksc, Kzr, Vp, Vsc, Vzr, Kmean, Krad
		gc.collect()
		torch.cuda.empty_cache()


def bench_end_to_end_llm(model_id: str = "Qwen/Qwen2.5-3B-Instruct"):
	print("\n" + "=" * 75)
	print(f"2. END-TO-END LLM BENCHMARK & NIAH ({model_id})")
	print("=" * 75)
	register_paged_k4v4()
	tokenizer = AutoTokenizer.from_pretrained(model_id)
	model = AutoModelForCausalLM.from_pretrained(
		model_id,
		torch_dtype=torch.float16,
		device_map="cuda",
		attn_implementation="paged_k4v4",
	)

	filler = "The quick brown fox jumps over the lazy dog while distributed systems process tensor blocks efficiently. "
	for ctx_len in [4096, 8192]:
		for depth in [0.1, 0.5, 0.9]:
			secret = f"ALPHA-{ctx_len}-{int(depth*100)}"
			needle = f"\n[IMPORTANT SECRET CODE: {secret}]\n"
			base_text = filler * (ctx_len // 20)
			split_idx = int(len(base_text) * depth)
			prompt_text = base_text[:split_idx] + needle + base_text[split_idx:] + "\nWhat is the IMPORTANT SECRET CODE mentioned in the text above? Reply with the code only."

			messages = [{"role": "user", "content": prompt_text}]
			formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
			inputs = tokenizer(formatted, return_tensors="pt", truncation=False).to("cuda")
			actual_len = inputs["input_ids"].shape[1]

			cache = K4V4DynamicCache(max_blocks_per_layer=(actual_len // 64) + 16, block_size=64, use_hadamard=True, sink_tokens=4)
			torch.cuda.reset_peak_memory_stats()
			t0 = time.perf_counter()

			with torch.no_grad():
				out = model(input_ids=inputs["input_ids"], past_key_values=cache, cache_position=torch.arange(actual_len, device="cuda"), use_cache=True)
				next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
				gen_ids = [next_tok.clone()]
				for step in range(25):
					out = model(input_ids=next_tok, past_key_values=cache, cache_position=torch.tensor([actual_len + step], device="cuda"), use_cache=True)
					next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
					if (next_tok == tokenizer.eos_token_id).all():
						break
					gen_ids.append(next_tok.clone())

			dt = time.perf_counter() - t0
			peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
			
			final_ids = torch.cat(gen_ids, dim=-1).view(-1)
			ans = tokenizer.decode(final_ids, skip_special_tokens=True).strip()
			passed = "PASS" if secret in ans else f"FAIL ({ans})"
			print(f"Ctx={actual_len:5d} | Depth={int(depth*100):2d}% | Peak VRAM={peak_gb:5.2f} GB | Time={dt:5.2f}s | {passed}")

			del cache
			gc.collect()
			torch.cuda.empty_cache()


if __name__ == "__main__":
	print(f"GPU: {torch.cuda.get_device_name(0)}")
	bench_kernel_h100()
	bench_end_to_end_llm("Qwen/Qwen2.5-7B-Instruct")